"""Bridge between Binary Ninja objects and the pure-Python core.

Everything that touches the Binary Ninja API lives here: reading an instruction and
its tokens, reading and setting integer display types, defining the boolean
enumeration, writing edited bytes and following variable references.  Each operation
converts Binary Ninja objects into core models, lets the core decide, and applies the
result back to the view.  Prompts are passed in as callbacks, so the module can be
exercised with the fake API in ``tests/``.

What the user is looking at arrives as a :class:`Cursor`: the function shown, the kind
of view (disassembly or an IL), the IL instruction of the cursor line and the token
under the cursor.  The UI bridge fills it in when Binary Ninja runs with its UI; without
one (or when a command is started from a script) every field is empty and the commands
fall back to asking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Callable, Optional, Sequence

import binaryninja as bn

from .core.bitfield import plan_bitfield_edit
from .core.bool_enum import BOOL_ENUM_TYPE_NAME, BOOL_ENUM_WIDTH, bool_members, is_bool_value, matches_bool_enum
from .core.display_cycle import (
    DISPLAY_ORDER,
    bn_display_type_name,
    display_applies,
    display_from_bn_name,
    plan_display_step,
)
from .core.errors import ParseError, QuickActionsError, UnsupportedArchitectureError
from .core.expression import is_hex_word
from .core.immediate import (
    MAX_INSTRUCTION_LENGTH,
    VALID_WIDTHS,
    ImmediateField,
    changed_span,
    find_immediate_fields,
    nop_pad,
    plan_immediate_edit,
    validate_edit,
)
from .core.literals import format_hex
from .core.operands import (
    MAX_TOKENS,
    TOKEN_BEGIN_MEMORY,
    TOKEN_END_MEMORY,
    TOKEN_INTEGER,
    TOKEN_SEPARATOR,
    TOKEN_TEXT,
    IntOperand,
    Token,
    changed_integer_value,
    describe_operand,
    edit_preserves_instruction,
    integer_operands,
    operand_size,
    render_tokens,
    render_with_value,
    values_equivalent,
)
from .core.var_nav import KEY_MAX, KEY_MIN, Use, step_use

__all__ = [
    "EDIT_IN_PLACE",
    "EDIT_REASSEMBLED",
    "EDIT_UNCHANGED",
    "IL_LEVELS",
    "LOGGER_NAME",
    "VIEW_LEVELS",
    "ActionError",
    "Cancelled",
    "Cursor",
    "DeferredLookup",
    "DisplayChange",
    "EditResult",
    "InstructionSite",
    "NavigationResult",
    "NavigationTarget",
    "VariableChoice",
    "choose_constant_at",
    "choose_variable_at",
    "choose_variable_to_follow",
    "convert_token",
    "current_display",
    "cycle_display_at",
    "disassemble",
    "display_as_bool_at",
    "edit_constant_at",
    "ensure_bool_enum",
    "ensure_il",
    "evaluate_symbolic",
    "forget_operand_choice",
    "function_at",
    "functions_containing",
    "il_available",
    "instruction_site",
    "line_positions_cached",
    "navigate_to",
    "navigate_variable_use",
    "nop_padding",
    "relocation_in",
    "reset_display_at",
    "symbol_exists",
    "variable_name",
    "variable_uses",
    "variables_at",
    "write_patch",
]

LOGGER_NAME = "Quick Actions"
IL_LEVELS = ("mlil", "hlil")
VIEW_LEVELS = ("disassembly", "llil", "mlil", "hlil")
EDIT_IN_PLACE = "in place"
EDIT_REASSEMBLED = "re-assembled"
EDIT_UNCHANGED = "unchanged"

_OPERAND_MEMORY_KEY = "quick_actions.operand"
_VARIABLE_MEMORY_KEY = "quick_actions.variable"
_INVALID_EXPR = 0xFFFFFFFFFFFFFFFF
_MAX_IL_LINES = 100_000
"""Most HLIL lines read to order the uses of a variable."""
_MAX_DATA_USES = 100_000
"""Most uses of a global data variable in one function that the navigation follows."""

Chooser = Callable[[str, Sequence[str]], Optional[int]]
"""``choose(prompt, labels)`` returns the index of the picked label, or None."""

ValuePrompt = Callable[[IntOperand], int]
"""``ask(operand)`` returns the new value for ``operand`` or raises :class:`Cancelled`."""


class ActionError(QuickActionsError):
    """The command cannot be carried out here; the message says why."""


class Cancelled(Exception):
    """The user dismissed a prompt."""


def log_info(text: str) -> None:
    bn.log_info(text, LOGGER_NAME)


def log_warn(text: str) -> None:
    bn.log_warn(text, LOGGER_NAME)


def log_error(text: str) -> None:
    bn.log_error(text, LOGGER_NAME)


# ------------------------------------------------------------- conversions


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _enum_name(value: Any, enum_class: Any) -> str:
    """The member name of a Binary Ninja enum value (also when given as a plain int or name)."""
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    if isinstance(value, str):
        return value if value in enum_class.__members__ else ""
    try:
        return enum_class(int(value)).name
    except (TypeError, ValueError, OverflowError):
        return ""


def _int_field(obj: Any, name: str, default: int = 0) -> int:
    value = getattr(obj, name, default)
    if _is_int(value):
        return value
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


_TOKEN_KINDS = {
    "IntegerToken": TOKEN_INTEGER,
    "PossibleAddressToken": TOKEN_INTEGER,
    "CodeRelativeAddressToken": TOKEN_INTEGER,
    "OperandSeparatorToken": TOKEN_SEPARATOR,
    "BeginMemoryOperandToken": TOKEN_BEGIN_MEMORY,
    "EndMemoryOperandToken": TOKEN_END_MEMORY,
}
_DATA_TOKENS = ("DataSymbolToken", "ExternalSymbolToken", "ImportToken")


def _token_kind(token: Any) -> str:
    """The core token kind of a Binary Ninja ``InstructionTextToken``, without reading its text."""
    return _TOKEN_KINDS.get(_enum_name(getattr(token, "type", None), bn.InstructionTextTokenType), TOKEN_TEXT)


def convert_token(token: Any) -> Token:
    """A core :class:`Token` for a Binary Ninja ``InstructionTextToken``."""
    kind = _token_kind(token)
    text = getattr(token, "text", "")
    if not isinstance(text, str):
        text = str(text)
    if kind == TOKEN_INTEGER:
        return Token(kind, text, _int_field(token, "value"), _int_field(token, "size"))
    return Token(kind, text)


def disassemble(arch: Any, data: bytes, address: int) -> tuple[tuple[Token, ...], int]:
    """Tokens and length of the first instruction in ``data``; ``((), 0)`` when it does not decode."""
    try:
        result = arch.get_instruction_text(data, address)
    except Exception:
        return (), 0
    if not result:
        return (), 0
    try:
        raw_tokens, length = result
        length = int(length)
        items = list(islice(raw_tokens or (), MAX_TOKENS + 1))
    except (TypeError, ValueError, OverflowError):
        return (), 0
    if len(items) > MAX_TOKENS:
        raise ParseError(f"the instruction at {address:#x} has more than {MAX_TOKENS} tokens")
    return tuple(convert_token(token) for token in items), length


def _byteorder(arch: Any) -> str:
    return "big" if _enum_name(getattr(arch, "endianness", None), bn.Endianness) == "BigEndian" else "little"


# ------------------------------------------------------------------ cursor


@dataclass(frozen=True)
class Cursor:
    """What the UI shows at the cursor.  Every field is optional."""

    function: Any = None
    """The function shown in the view."""
    view: Optional[str] = None
    """One of :data:`VIEW_LEVELS`, or None when unknown."""
    instr_index: Optional[int] = None
    """Index of the IL instruction of the cursor line, in IL views."""
    token: Any = None
    """The ``InstructionTextToken`` under the cursor."""
    local_var: Any = None
    """The variable of the token under the cursor (a ``CoreVariable`` or ``Variable``)."""
    own_numbers: bool = False
    """True in IL views numbered apart from ``function.llil/mlil/hlil`` (Lifted IL, SSA
    forms, Mapped MLIL): their instruction and expression indices are not used."""

    @property
    def token_kind(self) -> str:
        """``"integer"``, ``"data"`` (a data symbol), ``"other"`` or ``""`` without a token."""
        if self.token is None:
            return ""
        name = _enum_name(getattr(self.token, "type", None), bn.InstructionTextTokenType)
        if _TOKEN_KINDS.get(name) == TOKEN_INTEGER:
            return "integer"
        return "data" if name in _DATA_TOKENS else "other"

    @property
    def in_il(self) -> bool:
        return self.view in ("llil", "mlil", "hlil")

    @property
    def expr_index(self) -> Optional[int]:
        if self.own_numbers:
            return None
        index = getattr(self.token, "il_expr_index", None)
        return index if _is_int(index) and 0 <= index < _INVALID_EXPR else None


NO_CURSOR = Cursor()


# ------------------------------------------------------- instruction sites


@dataclass(frozen=True)
class InstructionSite:
    """One decoded instruction and the objects needed to change it."""

    view: Any
    function: Any
    arch: Any
    address: int
    data: bytes
    tokens: tuple[Token, ...]
    operands: tuple[IntOperand, ...]

    @property
    def length(self) -> int:
        return len(self.data)

    @property
    def text(self) -> str:
        return " ".join(render_tokens(self.tokens).split())


def _function_start(function: Any) -> int:
    start = getattr(function, "start", 0)
    return start if _is_int(start) else 0


def functions_containing(bv: Any, address: int) -> list[Any]:
    """The functions containing ``address``, lowest start first."""
    try:
        functions = list(bv.get_functions_containing(address) or ())
    except Exception as exc:
        raise ActionError(f"the functions at {address:#x} cannot be looked up: {exc}") from None
    if not functions:
        raise ActionError(f"no function contains {address:#x}")
    return sorted(functions, key=_function_start)


def _same_function(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def function_at(bv: Any, address: int, cursor: Cursor = NO_CURSOR) -> Any:
    """The function containing ``address``: the one the view shows, else the lowest-starting one."""
    functions = functions_containing(bv, address)
    if cursor.function is not None:
        for function in functions:
            if _same_function(function, cursor.function):
                return function
    return functions[0]


def _block_at(bv: Any, function: Any, address: int) -> Any:
    """The basic block of ``function`` containing ``address``, in whatever architecture it has."""
    try:
        blocks = list(bv.get_basic_blocks_at(address) or ())
    except Exception:
        blocks = []
    for block in blocks:
        if _same_function(getattr(block, "function", None), function):
            return block
    try:
        return function.get_basic_block_at(address)
    except Exception:
        return None


def _instruction_start(block: Any, address: int) -> int:
    """``address`` moved back to the start of the instruction containing it."""
    try:
        found, start = block.get_instruction_containing_address(address)
    except Exception:
        return address
    return start if found and _is_int(start) and 0 <= address - start < MAX_INSTRUCTION_LENGTH else address


def instruction_site(bv: Any, address: int, function: Any = None) -> InstructionSite:
    """Read and decode the instruction containing ``address`` (a cursor inside it is fine)."""
    function = function if function is not None else function_at(bv, address)
    block = _block_at(bv, function, address)
    arch = getattr(block, "arch", None) or getattr(function, "arch", None) or getattr(bv, "arch", None)
    if arch is None:
        raise ActionError(f"the function at {address:#x} has no architecture")
    if block is not None:
        address = _instruction_start(block, address)
    try:
        length = int(bv.get_instruction_length(address, arch) or 0)
    except Exception:
        length = 0
    if length <= 0:
        raise ActionError(f"there is no valid instruction at {address:#x}")
    if length > MAX_INSTRUCTION_LENGTH:
        raise ActionError(
            f"the {length}-byte instruction at {address:#x} is longer than {MAX_INSTRUCTION_LENGTH} bytes"
        )
    try:
        data = bytes(bv.read(address, length) or b"")
    except Exception:
        data = b""
    if len(data) != length:
        raise ActionError(f"the {length} bytes at {address:#x} cannot be read")
    tokens, decoded = disassemble(arch, data, address)
    if not tokens or decoded != length:
        raise ActionError(f"the instruction at {address:#x} cannot be disassembled")
    return InstructionSite(bv, function, arch, address, data, tokens, integer_operands(tokens))


def relocation_in(bv: Any, address: int, length: int) -> bool:
    """True when a relocation covers any byte of ``[address, address + length)``."""
    try:
        return bool(bv.range_contains_relocation(address, length))
    except Exception:
        return False


# ---------------------------------------------------------------- prompts


def _session(bv: Any) -> Any:
    try:
        store = bv.session_data
    except Exception:
        return None
    return store if hasattr(store, "get") and hasattr(store, "__setitem__") else None


def _recall(bv: Any, key: str) -> Any:
    store = _session(bv)
    if store is None:
        return None
    try:
        return store.get(key)
    except Exception:
        return None


def _remember(bv: Any, key: str, value: Any) -> None:
    store = _session(bv)
    if store is not None:
        try:
            store[key] = value
        except Exception:
            pass


def _ask(choose: Chooser, prompt: str, labels: Sequence[str]) -> int:
    index = choose(prompt, list(labels))
    if not _is_int(index) or not 0 <= index < len(labels):
        raise Cancelled()
    return index


def _operand_prompt(site: InstructionSite, purpose: str) -> str:
    return f"Choose the constant to {purpose} in '{site.text}' at {site.address:#x} (disassembly operands):"


def forget_operand_choice(bv: Any) -> None:
    """Forget the constant chosen by the last display command (another command ran since)."""
    _remember(bv, _OPERAND_MEMORY_KEY, None)


def _remembered_operand(site: InstructionSite, options: Sequence[IntOperand]) -> Optional[IntOperand]:
    memo = _recall(site.view, _OPERAND_MEMORY_KEY)
    if not (isinstance(memo, tuple) and len(memo) == 3 and memo[0] == site.address):
        return None
    for option in options:
        if (option.token_index, option.value) == memo[1:]:
            return option
    return None


def _store_operand(site: InstructionSite, operand: IntOperand) -> None:
    _remember(site.view, _OPERAND_MEMORY_KEY, (site.address, operand.token_index, operand.value))


def _token_matches(site: InstructionSite, options: Sequence[IntOperand], token: Any) -> list[IntOperand]:
    """The operands of ``options`` that the integer token under the cursor shows."""
    value = _int_field(token, "value")
    exact = [option for option in options if option.value == value]
    if exact:
        return exact
    return [
        option
        for option in options
        if values_equivalent(option.effective_value, value, operand_size(option))
        or values_equivalent(option.value, value, operand_size(option))
    ]


def _token_text(token: Any) -> str:
    text = getattr(token, "text", "")
    return (text if isinstance(text, str) else str(text))[:64]


def _choose_operand(
    site: InstructionSite,
    choose: Chooser,
    purpose: str,
    candidates: Optional[Sequence[IntOperand]] = None,
    *,
    cursor: Cursor = NO_CURSOR,
    remember: bool = False,
    force_prompt: bool = False,
    note: str = "",
) -> IntOperand:
    """The operand to act on: the one under the cursor, the only one, the remembered one, or the user's pick.

    When the cursor is on an integer this instruction does not show, no operand is
    picked silently: the list is shown, even for a single operand, and says why.
    """
    options = tuple(site.operands if candidates is None else candidates)
    if not options:
        raise ActionError(f"the instruction at {site.address:#x} has no integer constant")
    ask_always = force_prompt
    if not force_prompt and cursor.token_kind == "integer":
        matches = _token_matches(site, options, cursor.token)
        if len(matches) == 1:
            return matches[0]
        if matches:
            options = tuple(matches)
        else:
            ask_always = True
            note = note or f"{_token_text(cursor.token)} under the cursor is not a constant of this instruction"
    if len(options) == 1 and not ask_always:
        return options[0]
    if remember and not ask_always:
        remembered = _remembered_operand(site, options)
        if remembered is not None:
            return remembered
    labels = [describe_operand(option) for option in options]
    prompt = _operand_prompt(site, purpose)
    if note:
        prompt = f"{note[:1].upper()}{note[1:]}. {prompt}"
    chosen = options[_ask(choose, prompt, labels)]
    if remember:
        _store_operand(site, chosen)
    return chosen


# --------------------------------------------------------- integer display


@dataclass(frozen=True)
class DisplayTarget:
    """Where a display type is read and written: one constant of one instruction or IL line."""

    view: Any
    functions: tuple[Any, ...]
    arch: Any
    address: int
    operand: IntOperand
    shown: str
    """The text the constant shows with the default display."""
    il: Optional[str] = None
    """The IL level of an IL-only constant, else None (a disassembly operand)."""

    @property
    def function(self) -> Any:
        return self.functions[0]


@dataclass(frozen=True)
class DisplayChange:
    address: int
    operand: IntOperand
    previous: Optional[str]
    current: Optional[str]
    """The display now applied; None is Binary Ninja's default display."""
    il: Optional[str] = None
    """Set when the constant was an IL constant (``"mlil"``, ...), else None."""
    defined_type: bool = False
    """True when the ``QA_BOOL`` type was defined for this change."""
    replaced_enum: str = ""
    """The name of a different enumeration the constant was shown with, now replaced."""
    enum_name: str = ""
    """For ``enum``: the name of the constant's own enumeration the cycle brought back (else QA_BOOL)."""


def _display_of(function: Any, address: int, operand: IntOperand, arch: Any) -> tuple[Optional[str], str]:
    """(display, enumeration type id) of the constant; (None, "") for the default or on failure."""
    try:
        display_type = function.get_int_display_type(address, operand.value, operand.operand, arch)
    except Exception:
        return None, ""
    display = display_from_bn_name(_enum_name(display_type, bn.IntegerDisplayType))
    type_id = ""
    if display == "enum":
        try:
            found = function.get_int_enum_display_typeid(address, operand.value, operand.operand, arch)
        except Exception:
            found = ""
        type_id = found if isinstance(found, str) else ""
    return display, type_id


def current_display(site: Any, operand: IntOperand) -> Optional[str]:
    """The display the operand is shown with, or None for the default (or an unknown) display."""
    return _display_of(site.function, site.address, operand, site.arch)[0]


def _block_arch(bv: Any, function: Any, address: int, fallback: Any) -> Any:
    block = _block_at(bv, function, address)
    return getattr(block, "arch", None) or fallback


def _il_function(function: Any, level: str) -> Any:
    for attribute in (f"{level}_if_available", level):
        try:
            il = getattr(function, attribute, None)
        except Exception:
            il = None
        if il is not None:
            return il
    return None


def _il_instruction(function: Any, level: str, index: Optional[int]) -> Any:
    il = _il_function(function, level)
    if il is None or index is None:
        return None
    try:
        return il[index]
    except Exception:
        return None


def _line_token_lists(instruction: Any, level: str) -> list[list[Any]]:
    try:
        if level == "hlil":
            return [list(getattr(line, "tokens", ()) or ()) for line in instruction.lines]
        return [list(instruction.tokens or ())]
    except Exception:
        return []


def _il_constant(bv: Any, function: Any, cursor: Cursor, address: int) -> Optional[DisplayTarget]:
    """The IL constant under the cursor as a display target, numbered as in its IL line."""
    instruction = _il_instruction(function, cursor.view or "", cursor.instr_index)
    if instruction is None:
        return None
    token = cursor.token
    value = _int_field(token, "value")
    text = str(getattr(token, "text", ""))
    expr = cursor.expr_index
    for tokens in _line_token_lists(instruction, cursor.view or ""):
        for index, candidate in enumerate(tokens[:MAX_TOKENS]):
            if _int_field(candidate, "value") != value or str(getattr(candidate, "text", "")) != text:
                continue
            if expr is not None and _int_field(candidate, "il_expr_index", -1) not in (expr, _INVALID_EXPR, -1):
                continue
            # Only the kinds matter here: a long string or symbol earlier on the line must not
            # stop the constant from being found (core tokens refuse texts that long).
            kinds = [_token_kind(item) for item in tokens[: index + 1]]
            if kinds[-1] != TOKEN_INTEGER:
                continue
            operand = kinds.count(TOKEN_SEPARATOR)
            line_address = _int_field(instruction, "address", address)
            arch = _block_arch(bv, function, line_address, getattr(function, "arch", None))
            int_operand = IntOperand(index, operand, value, text, _int_field(token, "size"))
            return DisplayTarget(bv, (function,), arch, line_address, int_operand, text, cursor.view)
    return None


def _display_target(
    bv: Any,
    address: int,
    choose: Chooser,
    purpose: str,
    cursor: Cursor,
    *,
    candidates: Optional[Callable[[IntOperand], bool]] = None,
    requirement: str = "",
    force_prompt: bool = False,
) -> DisplayTarget:
    """The constant a display command changes.

    With the cursor on an integer token, that constant and no other: its IL line in an
    IL view, else the disassembly operand showing it.  An IL constant that can be found
    neither on its IL line nor in the instruction is refused, as is one that does not
    meet ``candidates`` (``requirement`` says what it must be, e.g. "equal to 0 or 1").
    """
    function = function_at(bv, address, cursor)
    pointed = cursor.token_kind == "integer" and not force_prompt
    shown = _token_text(cursor.token)
    if pointed and cursor.in_il:
        target = _il_constant(bv, function, cursor, address)
        if target is not None:
            if candidates is None or candidates(target.operand):
                return target
            raise ActionError(f"the constant {shown} under the cursor at {target.address:#x} is not {requirement}")
    site = instruction_site(bv, address, function)
    matches = _token_matches(site, site.operands, cursor.token) if pointed else []
    if pointed and cursor.in_il and not matches:
        level = (cursor.view or "il").upper()
        raise ActionError(
            f"the constant {shown} under the cursor cannot be found on its {level} line, and the instruction "
            f"'{site.text}' at {site.address:#x} does not have it; nothing was changed"
        )
    if candidates is not None and matches and not any(candidates(operand) for operand in matches):
        raise ActionError(f"the constant {shown} under the cursor at {site.address:#x} is not {requirement}")
    options = [operand for operand in site.operands if candidates is None or candidates(operand)]
    if candidates is not None and not options:
        raise ActionError(f"the instruction at {site.address:#x} has no constant {requirement}")
    operand = _choose_operand(site, choose, purpose, options, cursor=cursor, remember=True, force_prompt=force_prompt)
    _store_operand(site, operand)
    others = [item for item in functions_containing(bv, site.address) if not _same_function(item, function)]
    return DisplayTarget(bv, (function, *others), site.arch, site.address, operand, operand.display_text)


def _is_bool_enum_type(type_obj: Any) -> bool:
    if _enum_name(getattr(type_obj, "type_class", None), bn.TypeClass) != "EnumerationTypeClass":
        return False
    try:
        entries = list(islice(getattr(type_obj, "members", None) or (), 3))
    except (TypeError, ValueError):
        return False  # no readable member list: not the enumeration Quick Actions defines
    members = []
    for member in entries:
        if isinstance(member, tuple) and len(member) == 2:
            members.append(member)
        else:
            members.append((getattr(member, "name", None), getattr(member, "value", None)))
    return matches_bool_enum(members)


def _ensure_bool_enum(bv: Any) -> tuple[str, bool]:
    existing = bv.get_type_by_name(BOOL_ENUM_TYPE_NAME)
    created = False
    if existing is None:
        enumeration = bn.Type.enumeration(members=list(bool_members()), width=BOOL_ENUM_WIDTH)
        bv.define_user_type(BOOL_ENUM_TYPE_NAME, enumeration)
        created = True
    elif not _is_bool_enum_type(existing):
        raise ActionError(
            f"a type named {BOOL_ENUM_TYPE_NAME} already exists and is not the FALSE/TRUE enumeration "
            "Quick Actions defines; rename that type to display constants as booleans"
        )
    type_id = bv.get_type_id(BOOL_ENUM_TYPE_NAME)
    if not isinstance(type_id, str) or not type_id:
        raise ActionError(f"the type {BOOL_ENUM_TYPE_NAME} could not be defined")
    return type_id, created


def ensure_bool_enum(bv: Any) -> str:
    """Define the ``QA_BOOL`` enumeration in ``bv`` if needed and return its type id."""
    return _ensure_bool_enum(bv)[0]


def _type_name(bv: Any, type_id: str) -> str:
    try:
        name = bv.get_type_name_by_id(type_id)
    except Exception:
        name = None
    return str(name) if name else "another enumeration"


def _apply_display(target: DisplayTarget, display: Optional[str], type_id: Optional[str] = None) -> bool:
    """Apply ``display`` to the target in every function; True when ``QA_BOOL`` was defined."""
    display_type = bn.IntegerDisplayType[bn_display_type_name(display)]
    created = False
    with target.view.undoable_transaction():
        if display == "enum" and type_id is None:
            type_id, created = _ensure_bool_enum(target.view)
        for function in target.functions:
            arch = _block_arch(target.view, function, target.address, target.arch)
            function.set_int_display_type(
                target.address,
                target.operand.value,
                target.operand.operand,
                display_type,
                arch,
                type_id if display == "enum" else None,
            )
    return created


def _change(target: DisplayTarget, previous: Optional[str], current: Optional[str], created: bool, replaced: str) -> DisplayChange:
    return DisplayChange(target.address, target.operand, previous, current, target.il, created, replaced)


def _foreign_enum(target: DisplayTarget, previous: Optional[str], type_id: str) -> str:
    if previous != "enum" or not type_id:
        return ""
    own = ""
    try:
        own = target.view.get_type_id(BOOL_ENUM_TYPE_NAME) or ""
    except Exception:
        pass
    return "" if type_id == own else _type_name(target.view, type_id)


def cycle_display_at(
    bv: Any,
    address: int,
    choose: Chooser,
    *,
    forward: bool = True,
    cursor: Cursor = NO_CURSOR,
    order: Sequence[str] = DISPLAY_ORDER,
) -> DisplayChange:
    """Show the constant at ``address`` in the next (or previous) display of the cycle.

    Displays that do not apply to the value, or would not change what is shown, are
    stepped over (see :func:`~.core.display_cycle.plan_display_step`).  ``enum`` shows 0
    and 1 as ``FALSE`` and ``TRUE``.
    """
    target = _display_target(bv, address, choose, "cycle", cursor)
    previous, type_id = _display_of(target.function, target.address, target.operand, target.arch)
    size = operand_size(target.operand) or _guess_size(target.operand.value)
    replaced = _foreign_enum(target, previous, type_id)
    if replaced:
        _store_enum(target, type_id)
    own = _recalled_enum(target)
    following = plan_display_step(
        previous, target.operand.value, size, shown=target.shown, forward=forward, order=order, enum_any=bool(own)
    )
    if following is None:
        raise ActionError(f"no display of the cycle changes how {target.operand.display_text} at {target.address:#x} reads")
    if following == "enum" and own:
        _apply_display(target, "enum", own)
        return DisplayChange(target.address, target.operand, previous, "enum", target.il, False, "", _type_name(bv, own))
    created = _apply_display(target, following)
    return _change(target, previous, following, created, replaced)


_ENUM_MEMORY_KEY = "quick_actions.enums"
ENUM_MEMORY_LIMIT = 256
"""Constants per view whose own enumeration the cycle remembers; the oldest are forgotten first."""


def _enum_slot(target: DisplayTarget) -> tuple[int, int, int]:
    return (target.address, target.operand.value, target.operand.operand)


def _store_enum(target: DisplayTarget, type_id: str) -> None:
    """Remember the enumeration a constant had, so the cycle's ``enum`` step can bring it back."""
    memo = _recall(target.view, _ENUM_MEMORY_KEY)
    table = memo if isinstance(memo, dict) else {}
    table.pop(_enum_slot(target), None)
    table[_enum_slot(target)] = type_id
    while len(table) > ENUM_MEMORY_LIMIT:
        del table[next(iter(table))]
    _remember(target.view, _ENUM_MEMORY_KEY, table)


def _recalled_enum(target: DisplayTarget) -> str:
    memo = _recall(target.view, _ENUM_MEMORY_KEY)
    type_id = memo.get(_enum_slot(target)) if isinstance(memo, dict) else None
    if not isinstance(type_id, str) or not type_id:
        return ""
    try:
        exists = target.view.get_type_by_id(type_id) is not None
    except Exception:
        exists = False
    return type_id if exists else ""


def _guess_size(value: int) -> int:
    """The size to render a constant of unknown size with: 4 bytes when it fits, else 8."""
    return 4 if 0 <= value < 1 << 32 else 8


def display_as_bool_at(bv: Any, address: int, choose: Chooser, *, cursor: Cursor = NO_CURSOR) -> DisplayChange:
    """Show a constant equal to 0 or 1 at ``address`` as ``FALSE`` or ``TRUE``."""
    target = _display_target(
        bv,
        address,
        choose,
        "display as BOOL",
        cursor,
        candidates=lambda op: is_bool_value(op.value),
        requirement="equal to 0 or 1",
    )
    previous, type_id = _display_of(target.function, target.address, target.operand, target.arch)
    replaced = _foreign_enum(target, previous, type_id)
    if replaced:
        _store_enum(target, type_id)
    created = _apply_display(target, "enum")
    return _change(target, previous, "enum", created, replaced)


def reset_display_at(bv: Any, address: int, choose: Chooser, *, cursor: Cursor = NO_CURSOR) -> DisplayChange:
    """Give the constant at ``address`` Binary Ninja's default display again."""
    target = _display_target(bv, address, choose, "reset", cursor)
    previous, _ = _display_of(target.function, target.address, target.operand, target.arch)
    _apply_display(target, None)
    return _change(target, previous, None, False, "")


def choose_constant_at(bv: Any, address: int, choose: Chooser, *, cursor: Cursor = NO_CURSOR) -> IntOperand:
    """Ask which constant the display commands use at ``address`` from now on."""
    function = function_at(bv, address, cursor)
    site = instruction_site(bv, address, function)
    if not site.operands:
        raise ActionError(f"the instruction at {site.address:#x} has no integer constant")
    if len(site.operands) == 1:
        operand = site.operands[0]
        _store_operand(site, operand)
        return operand
    return _choose_operand(site, choose, "cycle, reset or show as BOOL", remember=True, force_prompt=True)


# ---------------------------------------------------------- constant editing


@dataclass(frozen=True)
class EditResult:
    address: int
    operand: IntOperand
    new_value: int
    old_bytes: bytes
    new_bytes: bytes
    method: str
    """:data:`EDIT_IN_PLACE`, :data:`EDIT_REASSEMBLED` or :data:`EDIT_UNCHANGED`."""
    padding: int = 0
    """Number of NOP bytes after a re-assembled instruction."""
    kept_display: Optional[str] = None
    """The display type carried over to the new value, if the constant had one."""


Confirm = Callable[[InstructionSite, bytes, int, str], bool]
"""``confirm(site, new_bytes, padding, new_text)``: True to write a re-assembled instruction."""


def _decode_value(site: InstructionSite, operand: IntOperand, candidate: bytes) -> Optional[int]:
    """The constant's value in ``candidate`` when it decodes like the instruction otherwise."""
    try:
        tokens, decoded = disassemble(site.arch, candidate, site.address)
    except QuickActionsError:
        return None
    if not tokens or decoded != len(candidate):
        return None
    try:
        return changed_integer_value(site.tokens, tokens, operand.token_index)
    except QuickActionsError:
        return None


def _new_token(site: InstructionSite, operand: IntOperand, candidate: bytes, length: int) -> Optional[Token]:
    tokens, _ = disassemble(site.arch, candidate[:length], site.address)
    old = integer_operands(site.tokens)
    new = integer_operands(tokens)
    if len(old) != len(new):
        return None
    for before, after in zip(old, new):
        if before.token_index == operand.token_index:
            return tokens[after.token_index]
    return None


def _verify(site: InstructionSite, candidate: bytes, operand: IntOperand, new_value: int, length: int) -> bool:
    """True when ``candidate`` decodes as the original instruction with the new constant."""
    try:
        tokens, decoded = disassemble(site.arch, candidate, site.address)
    except QuickActionsError:
        return False
    if not tokens or decoded != length:
        return False
    return any(
        edit_preserves_instruction(site.tokens, tokens, operand.token_index, new_value, width)
        for width in _edit_widths(operand, site.arch)
    )


def _arch_widths(arch: Any) -> tuple[int, ...]:
    """The architecture's integer and address sizes (those that are 1, 2, 4 or 8 bytes)."""
    widths = []
    for name in ("default_int_size", "address_size"):
        try:
            size = getattr(arch, name, None)
        except Exception:
            size = None
        if _is_int(size) and size in VALID_WIDTHS and size not in widths:
            widths.append(size)
    return tuple(widths)


def _edit_widths(operand: IntOperand, arch: Any) -> tuple[int, ...]:
    """The widths a new value is compared in.

    The operand's own size when its token has one.  Otherwise the architecture's integer
    and address sizes (4 and 8 bytes when it reports neither), and every wider width.
    Narrower widths are not guessed: ``0xff`` and ``-1`` (or ``0x80`` and ``-0x80``) are
    the same byte, but not the same value of a 32-bit constant, while on an 8-bit
    architecture they are.
    """
    size = operand_size(operand)
    if size:
        return (size,)
    native = _arch_widths(arch) or (4, 8)
    return native + tuple(width for width in VALID_WIDTHS if width > max(native))


def _same_edit_value(a: int, b: int, operand: IntOperand, arch: Any) -> bool:
    return any(values_equivalent(a, b, width) for width in _edit_widths(operand, arch))


def nop_padding(arch: Any, original: bytes, new_len: int, address: int) -> bytes:
    """NOPs replacing ``original[new_len:]``, which starts at ``address``.

    Uses the core table first and falls back to the architecture's own
    ``convert_to_nop`` for architectures the table does not know.
    """
    name = getattr(arch, "name", "")
    try:
        return nop_pad(len(original), new_len, name if isinstance(name, str) else "")
    except UnsupportedArchitectureError:
        pass
    gap = original[new_len:]
    try:
        nops = arch.convert_to_nop(gap, address)
    except Exception:
        nops = None
    if not isinstance(nops, (bytes, bytearray)) or len(nops) != len(gap):
        raise ActionError(f"no NOP encoding is known for the {name} architecture")
    return bytes(nops)


def _reassemble(site: InstructionSite, operand: IntOperand, new_value: int) -> tuple[bytes, int, str]:
    text = render_with_value(site.tokens, operand.token_index, new_value)
    value = format_hex(new_value)
    try:
        assembled = site.arch.assemble(text, site.address)
    except Exception as exc:
        raise ActionError(
            f"{value} does not fit the encoding of the instruction at {site.address:#x}, "
            f"and re-assembling '{text}' failed ({exc})"
        ) from None
    code = bytes(assembled) if isinstance(assembled, (bytes, bytearray)) else b""
    if not code:
        raise ActionError(f"assembling '{text}' produced no bytes")
    if len(code) > site.length:
        raise ActionError(
            f"{value} does not fit the encoding of the instruction at {site.address:#x}, and '{text}' "
            f"needs {len(code)} bytes where the instruction has {site.length}; nothing was changed"
        )
    padding = nop_padding(site.arch, site.data, len(code), site.address + len(code))
    candidate = code + padding
    if not validate_edit(site.data, candidate):
        raise ActionError(f"the re-assembled instruction at {site.address:#x} does not fill the original bytes")
    if not _verify(site, candidate, operand, new_value, len(code)):
        raise ActionError(
            f"'{text}' assembled to bytes that do not disassemble to that instruction; nothing was changed"
        )
    return candidate, len(padding), text


def write_patch(
    bv: Any,
    address: int,
    original: bytes,
    data: bytes,
    after: Optional[Callable[[], None]] = None,
    *,
    span: Optional[tuple[int, int]] = None,
) -> None:
    """Replace ``original`` at ``address`` with ``data`` in one undoable transaction.

    Nothing is written when the bytes at ``address`` are no longer ``original`` (changed
    by something else since they were read).  The write is read back; a short or
    mismatching write is reverted.  ``after`` runs inside the same transaction (it
    carries the display type over to the new value).  With ``span`` (``(offset,
    length)`` inside ``data``) only those bytes are written, for an instruction whose
    other bytes are relocated; the whole of ``original`` is still checked first and the
    whole of ``data`` read back.
    """
    if not validate_edit(original, data):
        raise ActionError(f"refusing to replace {len(original)} bytes with {len(data)} at {address:#x}")
    offset, length = (0, len(data)) if span is None else span
    if not (_is_int(offset) and _is_int(length) and 0 <= offset and 0 < length and offset + length <= len(data)):
        raise ActionError(f"refusing to write {length} bytes at offset {offset} of a {len(data)}-byte patch")
    try:
        with bv.undoable_transaction():
            if bytes(bv.read(address, len(original)) or b"") != bytes(original):
                raise ActionError(
                    f"the bytes at {address:#x} changed while Edit Constant was running; nothing was written"
                )
            written = bv.write(address + offset, bytes(data[offset : offset + length]))
            if written != length:
                raise ActionError(f"only {written} of {length} bytes could be written at {address + offset:#x}")
            if bytes(bv.read(address, len(data)) or b"") != data:
                raise ActionError(f"the bytes at {address:#x} did not change as written")
            if after is not None:
                after()
    except ActionError:
        raise
    except Exception as exc:
        raise ActionError(f"writing {len(data)} bytes at {address:#x} failed: {exc}") from None


def _carry_display(site: InstructionSite, operand: IntOperand, new_token: Optional[Token]) -> Callable[[], None]:
    """Move the constant's display type from its old value to its new one (if it still applies)."""
    kept: list[Optional[str]] = [None]

    def carry() -> None:
        if new_token is None:
            return
        for function in functions_containing(site.view, site.address):
            arch = _block_arch(site.view, function, site.address, site.arch)
            display, type_id = _display_of(function, site.address, operand, arch)
            if display is None:
                continue
            function.set_int_display_type(
                site.address, operand.value, operand.operand, bn.IntegerDisplayType.DefaultIntegerDisplayType, arch, None
            )
            size = operand_size(operand) or new_token.size
            own = site.view.get_type_id(BOOL_ENUM_TYPE_NAME) if display == "enum" else ""
            applies = display_applies(display, new_token.value, size) if display != "enum" or type_id == own else True
            if not applies:
                continue
            function.set_int_display_type(
                site.address,
                new_token.value,
                operand.operand,
                bn.IntegerDisplayType[bn_display_type_name(display)],
                arch,
                type_id if display == "enum" else None,
            )
            kept[0] = display

    carry.kept = kept  # type: ignore[attr-defined]
    return carry


def _write_edit(
    site: InstructionSite,
    operand: IntOperand,
    candidate: bytes,
    code_length: int,
    span: Optional[tuple[int, int]] = None,
) -> Optional[str]:
    carry = _carry_display(site, operand, _new_token(site, operand, candidate, code_length))
    write_patch(site.view, site.address, site.data, candidate, carry, span=span)
    return carry.kept[0]  # type: ignore[attr-defined]


def _relocation_message(site: InstructionSite) -> str:
    return (
        f"a relocation covers the instruction at {site.address:#x}; Binary Ninja does not write over "
        "relocated bytes, so its constants cannot be edited"
    )


def _encodes_operand(site: InstructionSite, operand: IntOperand, item: ImmediateField) -> bool:
    """True when ``item`` encodes ``operand``: changing its lowest bit changes that constant and nothing else.

    Another field (a displacement, say) may hold the same value without encoding it.
    """
    probe = bytearray(site.data)
    probe[item.offset if item.byteorder == "little" else item.end - 1] ^= 1
    changed = _decode_value(site, operand, bytes(probe))
    return changed is not None and changed != _decode_value(site, operand, site.data)


def _operand_clear_of_relocations(site: InstructionSite, operand: IntOperand) -> bool:
    """True when a byte-aligned field encoding the operand is free of relocations.

    A constant whose bytes cannot be located (one stored in a bit field, or whose field
    is relocated) counts as relocated, so it is refused before a value is asked for.
    """
    order = _byteorder(site.arch)
    fields = set()
    for value in dict.fromkeys((operand.effective_value, operand.value)):
        try:
            fields.update(find_immediate_fields(site.data, value, byteorder=order))
        except QuickActionsError:
            continue
    return any(
        not relocation_in(site.view, site.address + item.offset, item.width) and _encodes_operand(site, operand, item)
        for item in fields
    )


def _write_span(site: InstructionSite, candidate: bytes, relocated: bool) -> Optional[tuple[int, int]]:
    """The bytes of ``candidate`` to write: all of them (None) unless the instruction is relocated.

    In a relocated instruction only the run of changed bytes is written, and it must not
    touch a relocation; :class:`_RelocatedBytes` is raised when it does.
    """
    if not relocated:
        return None
    span = changed_span(site.data, candidate)
    if span is None or relocation_in(site.view, site.address + span[0], span[1]):
        raise _RelocatedBytes()
    return span


class _RelocatedBytes(Exception):
    """A candidate encoding would change relocated bytes."""


def edit_constant_at(
    bv: Any,
    address: int,
    choose: Chooser,
    ask_value: ValuePrompt,
    *,
    allow_reassembly: bool = True,
    confirm: Optional[Confirm] = None,
    cursor: Cursor = NO_CURSOR,
    note: Optional[Callable[[str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> EditResult:
    """Change the value of a constant in the instruction at ``address``.

    With the cursor on an IL constant the instruction does not have, ``note(text)`` is
    told so before anything is asked (the plugin shows it in the status bar and in the
    value prompt), and the instruction's own constants are offered instead.

    Probing the bit fields can disassemble the instruction a few thousand times, so the
    plugin runs this in a background task: ``progress(text)`` is told when the probing
    starts, and once ``should_stop()`` is true the next probe raises :class:`Cancelled`
    (before anything is written).

    The new value is stored in the instruction's existing encoding when possible: first
    in a byte-aligned field holding the value, then in a bit field found by probing the
    disassembler (which also covers PC-relative and scaled operands).  When neither works
    and ``allow_reassembly`` is true, the instruction is re-assembled with the new value
    and padded with NOPs, after ``confirm`` agrees; a longer result is refused.  Every
    candidate must disassemble to the original instruction with only the constant
    changed, and the constant's display type moves to the new value.
    """
    function = function_at(bv, address, cursor)
    site = instruction_site(bv, address, function)
    if not site.operands:
        raise ActionError(f"the instruction at {site.address:#x} has no integer constant")
    relocated = relocation_in(bv, site.address, site.length)
    if relocated and not any(_operand_clear_of_relocations(site, operand) for operand in site.operands):
        raise ActionError(_relocation_message(site))
    options = site.operands
    il_note = ""
    if cursor.token_kind == "integer" and cursor.in_il and not _token_matches(site, options, cursor.token):
        level = (cursor.view or "il").upper()
        il_note = (
            f"{_token_text(cursor.token)} exists only in the {level}; Edit Constant changes the disassembly "
            f"instruction '{site.text}' at {site.address:#x}"
        )
        log_info(il_note)
        if note is not None:
            note(il_note)
        cursor = Cursor(cursor.function, cursor.view)
    operand = _choose_operand(site, choose, "edit", options, cursor=cursor, note=il_note)
    if relocated and not _operand_clear_of_relocations(site, operand):
        raise ActionError(
            f"a relocation covers the constant {operand.display_text} of the instruction at {site.address:#x}; "
            "Binary Ninja does not write over relocated bytes, so it cannot be edited"
        )
    new_value = ask_value(operand)
    if not _is_int(new_value):
        raise ActionError("the new value must be an integer")
    size = operand_size(operand)
    old_value = operand.effective_value
    if _same_edit_value(old_value, new_value, operand, site.arch) or _same_edit_value(
        operand.value, new_value, operand, site.arch
    ):
        return EditResult(site.address, operand, new_value, site.data, site.data, EDIT_UNCHANGED)
    order = _byteorder(site.arch)
    blocked = False
    for old in dict.fromkeys((old_value, operand.value)):
        for candidate in plan_immediate_edit(site.data, old, new_value, byteorder=order):
            if _verify(site, candidate, operand, new_value, len(candidate)):
                try:
                    span = _write_span(site, candidate, relocated)
                except _RelocatedBytes:
                    blocked = True
                    continue
                kept = _write_edit(site, operand, candidate, len(candidate), span)
                return EditResult(site.address, operand, new_value, site.data, candidate, EDIT_IN_PLACE, 0, kept)
    bits = 8 * (size or 8)

    def probe(candidate: bytes) -> Optional[int]:
        # Cancelled is not a ParseError, so the planner does not swallow it: it ends the search.
        if should_stop is not None and should_stop():
            raise Cancelled()
        return _decode_value(site, operand, candidate)

    if progress is not None:
        progress("searching encodings")
    for candidate in plan_bitfield_edit(site.data, old_value, new_value, probe, value_bits=bits):
        if _verify(site, candidate, operand, new_value, len(candidate)):
            try:
                span = _write_span(site, candidate, relocated)
            except _RelocatedBytes:
                blocked = True
                continue
            kept = _write_edit(site, operand, candidate, len(candidate), span)
            return EditResult(site.address, operand, new_value, site.data, candidate, EDIT_IN_PLACE, 0, kept)
    if blocked:
        raise ActionError(
            f"storing {format_hex(new_value)} would change relocated bytes of the instruction at {site.address:#x}; "
            "Binary Ninja does not write over relocated bytes, so nothing was changed"
        )
    if not allow_reassembly:
        raise ActionError(
            f"{format_hex(new_value)} does not fit the encoding of the instruction at {site.address:#x} "
            "(re-assembly is turned off in the settings)"
        )
    if relocated:
        raise ActionError(
            f"{format_hex(new_value)} does not fit the encoding of the instruction at {site.address:#x}, and a "
            "relocation covers the instruction, so it is not re-assembled; nothing was changed"
        )
    candidate, padding, text = _reassemble(site, operand, new_value)
    if confirm is not None and not confirm(site, candidate, padding, text):
        raise Cancelled()
    kept = _write_edit(site, operand, candidate, len(candidate) - padding)
    return EditResult(site.address, operand, new_value, site.data, candidate, EDIT_REASSEMBLED, padding, kept)


def symbol_exists(bv: Any, name: str) -> bool:
    """True when ``bv`` has a symbol (by name or raw name) or a section called ``name``."""
    lookups = (
        lambda: bv.get_symbols_by_name(name),
        lambda: bv.get_symbol_by_raw_name(name),
        lambda: bv.get_section_by_name(name),
    )
    for lookup in lookups:
        try:
            found = lookup()
        except Exception:
            continue
        if isinstance(found, (list, tuple)):
            if found:
                return True
        elif found is not None:
            return True
    return False


def evaluate_symbolic(bv: Any, expression: str, here: int, names: Sequence[str] = (), shown: str = "") -> int:
    """Evaluate an expression naming symbols with Binary Ninja's expression parser.

    ``names`` are the names the expression uses and ``shown`` the text as the user
    typed it (for messages; default: ``expression``).  Binary Ninja reads a bare word made
    only of hex digits (``add``, ``beef``) as a hexadecimal number when no symbol has
    that name, although the prompt reads unprefixed numbers as decimal; such a word is
    therefore refused unless a symbol or section of that name exists.
    """
    for name in names:
        if is_hex_word(name) and not symbol_exists(bv, name):
            decimal = f" ({int(name, 16)} in decimal)" if len(name) <= 16 else ""
            raise ActionError(
                f"'{name[:64]}' is not a symbol in this file; write 0x{name[:64]} for the hexadecimal number{decimal}"
            )
    text = (shown or expression)[:64]
    try:
        value = bv.parse_expression(expression, here)
    except Exception as exc:
        raise ActionError(f"'{text}' cannot be evaluated: {exc}") from None
    if not _is_int(value):
        raise ActionError(f"'{text}' did not evaluate to an integer")
    return value


# --------------------------------------------------------- variable navigation


@dataclass(frozen=True)
class NavigationTarget:
    """Where navigation goes: an address and, in IL views, the IL instruction there."""

    address: int
    il: str = "mlil"
    instr_index: Optional[int] = None


Navigator = Callable[[Any, NavigationTarget], bool]


@dataclass(frozen=True)
class NavigationResult:
    variable: str
    source: int
    target: int
    position: Optional[int]
    """1-based index of the target among the variable's uses."""
    total: int
    wrapped: bool = False
    """True when the step went past the last use to the first one (or the other way)."""
    truncated: bool = False
    """True when the variable has more uses than are followed: ``total`` is then a lower bound."""


class DeferredLookup(Exception):
    """The uses of a heavily referenced global data variable are not known yet.

    Raised only when navigation is asked to stay quick (on the UI thread): collecting
    them reads every code reference to the variable in the whole file, which is left
    to a background task.  ``variable`` is the variable that was picked, so the task
    follows it without asking again.
    """

    def __init__(self, variable: Any) -> None:
        super().__init__(f"the uses of {variable_name(variable)} are looked up in the background")
        self.variable = variable


def _il_level(il: str) -> str:
    return il if il in IL_LEVELS else "mlil"


def _variable_key(var: Any) -> tuple[Any, ...]:
    if isinstance(var, _DataVariable):
        return ("data", var.address)
    try:
        return ("var", int(var.source_type), int(var.index), int(var.storage))
    except Exception:
        return ("object", id(var))


def variable_name(var: Any) -> str:
    """The variable's name, falling back to its string form."""
    try:
        name = var.name
    except Exception:
        name = None
    if isinstance(name, str) and name:
        return name
    try:
        return str(var)
    except Exception:
        return "<variable>"


@dataclass(frozen=True)
class _DataVariable:
    """A global data variable referenced by the function."""

    address: int
    name: str
    width: int = 1
    """Size of the variable's type in bytes (at least 1): uses of any of its bytes count."""
    target: Optional[int] = field(default=None, compare=False)
    """The address inside the variable that the instruction or cursor referenced, if known."""


def variables_at(function: Any, address: int, il: str = "mlil") -> list[Any]:
    """The distinct variables the IL references at ``address``, in reference order."""
    level = _il_level(il)
    getter = function.get_hlil_var_refs_from if level == "hlil" else function.get_mlil_var_refs_from
    found: list[Any] = []
    seen: set[tuple[Any, ...]] = set()
    for ref in getter(address) or ():
        var = getattr(ref, "var", None)
        if var is None:
            continue
        key = _variable_key(var)
        if key not in seen:
            seen.add(key)
            found.append(var)
    return found


def _references(function: Any, var: Any, level: str) -> list[tuple[int, int]]:
    getter = function.get_hlil_var_refs if level == "hlil" else function.get_mlil_var_refs
    refs = []
    for ref in getter(var) or ():
        address = getattr(ref, "address", None)
        if _is_int(address):
            expr = getattr(ref, "expr_id", -1)
            refs.append((address, expr if _is_int(expr) and 0 <= expr < _INVALID_EXPR else -1))
    return refs


def variable_uses(function: Any, var: Any, il: str = "mlil") -> list[int]:
    """The sorted, distinct addresses where the IL references ``var``."""
    return sorted({address for address, _ in _references(function, var, _il_level(il))})


def _data_name(bv: Any, address: int) -> str:
    try:
        symbol = bv.get_symbol_at(address)
    except Exception:
        symbol = None
    name = getattr(symbol, "short_name", None) or getattr(symbol, "name", None)
    return name if isinstance(name, str) and name else f"data_{address:x}"


_MAX_DATA_WIDTH = 1 << 20
"""Most bytes of one global data variable whose references are looked up (1 MiB), around the referenced one."""
_MAX_DATA_TARGETS = 4096
"""Most outgoing references of one instruction that are checked for global data variables."""
_MAX_DATA_CANDIDATES = 64
"""Most global data variables offered for one instruction."""
_DATA_REF_QUICK_LIMIT = 4096
"""Code references to a global (in the whole file) that are read on the UI thread; more go to a task."""
_DATA_REF_CACHE_KEY = "quick_actions.data_refs"
DATA_REF_CACHE_LIMIT = 16
"""Global data variables per view whose in-function uses are kept; the least recently used go first."""


def _data_width(found: Any) -> int:
    """The size of a data variable's type in bytes, or 0 when it is unknown."""
    try:
        width = getattr(getattr(found, "type", None), "width", None)
    except Exception:
        return 0
    return width if _is_int(width) and width > 0 else 0


def _data_variable(bv: Any, address: int) -> Optional[_DataVariable]:
    """The global data variable starting at ``address``, else the one whose bytes contain it.

    The second covers a field of a structure (``g_ctx+0x18``): Binary Ninja only finds a
    data variable at its start.
    """
    try:
        found = bv.get_data_var_at(address)
    except Exception:
        found = None
    if found is not None:
        return _DataVariable(address, _data_name(bv, address), max(1, _data_width(found)), address)
    try:
        found = bv.get_previous_data_var_before(address)
        start = getattr(found, "address", None)
    except Exception:
        return None
    width = _data_width(found)
    if found is None or not _is_int(start) or not width or not start <= address < start + width:
        return None
    return _DataVariable(start, _data_name(bv, start), width, address)


def _data_variables_at(bv: Any, function: Any, address: int) -> list[_DataVariable]:
    try:
        targets = list(islice(bv.get_code_refs_from(address, function) or (), _MAX_DATA_TARGETS + 1))
    except Exception:
        return []
    if len(targets) > _MAX_DATA_TARGETS:
        del targets[_MAX_DATA_TARGETS:]
        log_warn(
            f"the instruction at {address:#x} references at least {_MAX_DATA_TARGETS + 1} addresses; only the"
            f" first {_MAX_DATA_TARGETS} are checked for global data variables"
        )
    found: list[_DataVariable] = []
    for target in dict.fromkeys(target for target in targets if _is_int(target)):
        data = _data_variable(bv, target)
        if data is None or data in found:
            continue
        if len(found) == _MAX_DATA_CANDIDATES:
            log_warn(
                f"the instruction at {address:#x} references at least {_MAX_DATA_CANDIDATES + 1} global data"
                f" variables; only the first {_MAX_DATA_CANDIDATES} are offered"
            )
            break
        found.append(data)
    return found


def _analysis_identity(function: Any) -> Any:
    """An object that stays the same while the function is not analysed again (its MLIL), or None."""
    try:
        return getattr(function, "mlil_if_available", None)
    except Exception:
        return None


def _data_window(data: _DataVariable) -> tuple[int, int]:
    """``(address, length)`` of the bytes of ``data`` whose references are looked up.

    All of them up to :data:`_MAX_DATA_WIDTH`; for a longer variable that many bytes
    around the referenced address (kept inside the variable), so the use there counts.
    """
    if data.width <= _MAX_DATA_WIDTH:
        return data.address, data.width
    end = data.address + data.width
    target = data.target if _is_int(data.target) and data.address <= data.target < end else data.address
    return min(max(data.address, target - _MAX_DATA_WIDTH // 2), end - _MAX_DATA_WIDTH), _MAX_DATA_WIDTH


def _data_key(data: _DataVariable, window: tuple[int, int]) -> tuple[int, ...]:
    """The cache key of the uses of ``data`` read over ``window``."""
    whole = (data.address, data.width)
    return whole if window == whole else (*whole, window[0])


def _cached_data_refs(bv: Any, function: Any, identity: Any, key: tuple[int, ...]) -> Any:
    memo = _recall(bv, _DATA_REF_CACHE_KEY)
    if identity is None or not isinstance(memo, list):
        return None
    for number, entry in enumerate(memo):
        if (
            isinstance(entry, tuple)
            and len(entry) == 5
            and entry[2] == key
            and _same_function(entry[0], function)
            and _same_il(entry[1], identity)
        ):
            memo.append(memo.pop(number))  # most recently used last
            return entry[3], entry[4]
    return None


def _store_data_refs(
    bv: Any, function: Any, identity: Any, key: tuple[int, ...], refs: list[tuple[int, int]], truncated: bool
) -> None:
    if identity is None:
        return
    memo = _recall(bv, _DATA_REF_CACHE_KEY)
    entries = [
        entry
        for entry in (memo if isinstance(memo, list) else [])
        if not (
            isinstance(entry, tuple)
            and len(entry) == 5
            and entry[2] == key
            and _same_function(entry[0], function)
        )
    ]
    entries.append((function, identity, key, tuple(refs), truncated))
    del entries[:-DATA_REF_CACHE_LIMIT]
    _remember(bv, _DATA_REF_CACHE_KEY, entries)


def _data_references(
    bv: Any, function: Any, data: _DataVariable, *, quick: bool = False
) -> tuple[list[tuple[int, int]], bool]:
    """The uses of ``data`` in ``function`` (as ``(address, -1)``) and whether more were left out.

    Binary Ninja hands over the code references to the variable from the whole file, so
    the result is kept per function, variable and analysis in the view's session data
    (for the :data:`DATA_REF_CACHE_LIMIT` most recently used).  Uncached, at most
    :data:`_DATA_REF_QUICK_LIMIT` references are read first; with ``quick`` a variable
    that has more raises :class:`DeferredLookup` instead of reading them all.
    """
    identity = _analysis_identity(function)
    start, width = _data_window(data)
    key = _data_key(data, (start, width))
    cached = _cached_data_refs(bv, function, identity, key)
    if cached is not None:
        return list(cached[0]), cached[1]
    if width < data.width:
        offset = start - data.address
        which = f"first {width} bytes" if offset == 0 else f"{width} bytes from offset {offset:#x}"
        log_warn(f"{data.name} is {data.width} bytes long; only the references to its {which} are followed")
    try:
        first = bv.get_code_refs(start, length=width, max_items=_DATA_REF_QUICK_LIMIT + 1)
        refs = list(islice(first or (), _DATA_REF_QUICK_LIMIT + 1))
        if len(refs) > _DATA_REF_QUICK_LIMIT:
            if quick:
                raise DeferredLookup(data)
            refs = bv.get_code_refs(start, length=width) or ()
        seen: set[int] = set()
        in_function = []
        for ref in refs:
            address = getattr(ref, "address", None)
            if _is_int(address) and address not in seen and _same_function(getattr(ref, "function", None), function):
                seen.add(address)
                in_function.append((address, -1))
                if len(in_function) > _MAX_DATA_USES:
                    break
    except DeferredLookup:
        raise
    except Exception as exc:
        raise ActionError(f"the references to {data.name} are not available: {exc}") from None
    truncated = len(in_function) > _MAX_DATA_USES
    if truncated:
        del in_function[_MAX_DATA_USES:]
        log_warn(
            f"{data.name} has at least {_MAX_DATA_USES + 1} uses in this function;"
            f" only the first {_MAX_DATA_USES} are followed"
        )
    _store_data_refs(bv, function, identity, key, in_function, truncated)
    return in_function, truncated


@dataclass(frozen=True)
class _LinePositions:
    """Where the lines, instructions and expressions of one HLIL sit in its text."""

    expr_positions: dict[int, tuple[int, int]]
    instr_lines: dict[int, int]
    address_lines: dict[int, int]
    line_instr: dict[int, int]


_LINE_CACHE_KEY = "quick_actions.hlil_lines"
LINE_CACHE_LIMIT = 8
"""HLIL functions per view whose line positions are kept; the least recently used go first."""


def _same_il(a: Any, b: Any) -> bool:
    """True for the same IL function (Binary Ninja compares the core objects)."""
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def _cache_entry_for(entry: Any, function: Any, il: Any) -> bool:
    """True when a line cache entry describes ``il`` of ``function``."""
    return isinstance(entry, tuple) and len(entry) == 3 and _same_function(entry[0], function) and _same_il(entry[1], il)


def line_positions_cached(view: Any, function: Any) -> bool:
    """True when the positions of the function's current HLIL lines are kept for ``view``.

    The navigation commands can then order HLIL uses without rendering the HLIL text, so
    they run on the UI thread; otherwise the text is read in a background task first.
    Only the HLIL that already exists is looked at (this never generates it).
    """
    try:
        memo = _recall(view, _LINE_CACHE_KEY)
        il = getattr(function, "hlil_if_available", None)
        if not isinstance(memo, list) or il is None:
            return False
        return any(_cache_entry_for(entry, function, il) for entry in memo)
    except Exception:
        return False


_LINE_CHECK_INTERVAL = 1024
"""HLIL lines read between two checks for cancellation (and progress reports)."""

_STOPPED: Any = object()
"""Returned by :func:`_read_line_positions` when ``should_stop`` ended the reading."""


def _read_line_positions(
    il: Any,
    should_stop: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int], None]] = None,
) -> Any:
    """Render the HLIL text once and note where everything is; None when it cannot be read.

    Every :data:`_LINE_CHECK_INTERVAL` lines (starting with the first, which arrives
    once the whole text has been rendered) ``should_stop()`` is asked, and the reading
    ends with :data:`_STOPPED` when it is true; otherwise ``progress(lines read so far)``
    is told.
    """
    positions = _LinePositions({}, {}, {}, {})
    truncated = False
    try:
        for number, line in enumerate(islice(il.root.lines, _MAX_IL_LINES + 1)):
            if number == _MAX_IL_LINES:
                truncated = True
                break
            if number % _LINE_CHECK_INTERVAL == 0:
                if should_stop is not None and should_stop():
                    return _STOPPED
                if progress is not None:
                    try:
                        progress(number)
                    except Exception:
                        pass  # a progress report must never spoil the positions
            instruction = getattr(line, "il_instruction", None)
            index = getattr(instruction, "instr_index", None)
            if _is_int(index):
                positions.instr_lines.setdefault(index, number)
                positions.line_instr.setdefault(number, index)
            address = getattr(line, "address", None)
            if _is_int(address):
                positions.address_lines.setdefault(address, number)
            for position, token in enumerate(getattr(line, "tokens", ()) or ()):
                expr = getattr(token, "il_expr_index", None)
                if _is_int(expr) and 0 <= expr < _INVALID_EXPR:
                    positions.expr_positions.setdefault(expr, (number, position))
    except Exception:
        return None
    if truncated:
        log_warn(
            f"the HLIL text has more than {_MAX_IL_LINES} lines; only the first {_MAX_IL_LINES} are read,"
            " and the uses of a variable used on later lines are followed in address order"
        )
    return positions if positions.address_lines or positions.instr_lines else None


def _line_positions(
    view: Any,
    function: Any,
    il: Any,
    *,
    should_stop: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int], None]] = None,
) -> Optional[_LinePositions]:
    """The line positions of ``il``, rendered once per HLIL function and view.

    Rendering the whole HLIL text can take a while for a large function, so it is done
    in a background task (see :func:`ensure_il`) and the positions are kept in the view's
    session data for the :data:`LINE_CACHE_LIMIT` most recently used functions, for as
    long as the function's HLIL is the same object (Binary Ninja makes a new one when the
    function is analysed again).  The navigation commands then run on the UI thread
    without rendering anything.  The cache keeps a reference to the HLIL it describes, so
    an entry can never be mistaken for a newer HLIL that happens to reuse the same memory.
    A reading stopped by ``should_stop`` gives None and is not kept, so the next command
    reads the text again rather than settling for an incomplete result.
    """
    memo = _recall(view, _LINE_CACHE_KEY) if view is not None else None
    entries = memo if isinstance(memo, list) else []
    for number, entry in enumerate(entries):
        if _cache_entry_for(entry, function, il):
            entries.append(entries.pop(number))  # most recently used last
            return entry[2]
    positions = _read_line_positions(il, should_stop, progress)
    if positions is _STOPPED:
        return None
    if view is not None:
        entries = [
            entry for entry in entries if not (isinstance(entry, tuple) and len(entry) == 3 and _same_function(entry[0], function))
        ]
        entries.append((function, il, positions))
        del entries[:-LINE_CACHE_LIMIT]
        _remember(view, _LINE_CACHE_KEY, entries)
    return positions


_UNPLACED = 1 << 64
"""Added to the expression index of a use whose token position on its line is unknown.

Such a use then sorts after every placed use of its line (token positions are small),
and among the unplaced ones by expression index, so it can neither come before a use
that precedes it nor share a key with one (which would drop it from the ordering).  The
sum stays below :data:`~.core.var_nav.KEY_MAX`, so the cursor's edge keys still bracket it.
"""


class _Ordering:
    """Positions of uses in the text of one IL, so that next and previous follow the text."""

    def __init__(self, function: Any, level: str, *, by_address: bool = False, view: Any = None) -> None:
        self.level = level
        self.il = None if by_address else _il_function(function, level)
        self.expr_positions: dict[int, tuple[int, int]] = {}
        self.instr_lines: dict[int, int] = {}
        self.address_lines: dict[int, int] = {}
        self.line_instr: dict[int, int] = {}
        self.token_cache: dict[int, list[Any]] = {}
        self.mode = "address"
        if self.il is not None:
            if level == "hlil":
                positions = _line_positions(view, function, self.il)
                if positions is not None:
                    self.expr_positions = positions.expr_positions
                    self.instr_lines = positions.instr_lines
                    self.address_lines = positions.address_lines
                    self.line_instr = positions.line_instr
                    self.mode = "lines"
            elif level == "mlil":
                self.mode = "index"

    def _expr_instruction(self, expr: int) -> Optional[int]:
        if expr < 0:
            return None
        try:
            index = self.il.get_expr(expr).instr_index
        except Exception:
            return None
        return index if _is_int(index) else None

    def _token_position(self, index: int, expr: int) -> int:
        if index not in self.token_cache:
            try:
                self.token_cache[index] = list(self.il[index].tokens or ())[:MAX_TOKENS]
            except Exception:
                self.token_cache[index] = []
        for position, token in enumerate(self.token_cache[index]):
            if getattr(token, "il_expr_index", None) == expr:
                return position
        return _UNPLACED + expr

    def key(self, address: int, expr: int) -> Optional[tuple[int, int]]:
        if self.mode == "lines":
            if expr in self.expr_positions:
                return self.expr_positions[expr]
            index = self._expr_instruction(expr)
            line = self.instr_lines.get(index) if index is not None else None
            line = line if line is not None else self.address_lines.get(address)
            return (line, _UNPLACED + max(expr, 0)) if line is not None else None
        if self.mode == "index":
            index = self._expr_instruction(expr)
            return (index, self._token_position(index, expr)) if index is not None else None
        return (address, max(expr, 0))

    def cursor_key(self, address: int, cursor: Cursor, forward: bool) -> Optional[tuple[int, int]]:
        edge = KEY_MAX if forward else KEY_MIN
        if self.mode == "lines":
            line = None
            if cursor.view == "hlil" and cursor.instr_index is not None:
                line = self.instr_lines.get(cursor.instr_index)
            line = line if line is not None else self.address_lines.get(address)
            return (line, edge) if line is not None else None
        if self.mode == "index":
            index = cursor.instr_index if cursor.view == "mlil" else None
            if index is None:
                try:
                    index = self.il.get_instruction_start(address)
                except Exception:
                    index = None
            return (index, edge) if _is_int(index) else None
        return (address, edge)

    def instruction(self, use: Use) -> Optional[int]:
        if self.mode == "lines":
            return self.line_instr.get(use.key[0])
        if self.mode == "index":
            return use.key[0]
        return None


def _positions(ordering: _Ordering, refs: list[tuple[int, int]]) -> Optional[list[Use]]:
    uses = []
    for address, expr in refs:
        key = ordering.key(address, expr)
        if key is None:
            return None
        uses.append(Use(key, address, expr))
    return uses


def _pick_variable(
    bv: Any, function: Any, address: int, candidates: list[Any], choose: Chooser, *, force_prompt: bool = False
) -> Any:
    memo = _recall(bv, _VARIABLE_MEMORY_KEY)
    if not force_prompt and isinstance(memo, tuple) and len(memo) >= 3:
        if memo[0] == _function_start(function) and memo[2] == address:
            for var in candidates:
                if _variable_key(var) == memo[1]:
                    return var
    if len(candidates) == 1 and not force_prompt:
        return candidates[0]
    labels = [
        f"{var.name} (global data at {var.address:#x})" if isinstance(var, _DataVariable) else variable_name(var)
        for var in candidates
    ]
    prompt = f"Several variables are used at {address:#x}. Choose the one to follow:"
    return candidates[_ask(choose, prompt, labels)]


def _cursor_variable(bv: Any, function: Any, cursor: Cursor) -> Any:
    var = cursor.local_var
    if var is not None:
        if hasattr(var, "name") and hasattr(var, "function"):
            return var
        try:
            return bn.Variable.from_core_variable(function, var)
        except Exception:
            return None
    if cursor.token_kind == "data":
        address = _int_field(cursor.token, "value", -1)
        if address >= 0:
            return _data_variable(bv, address)
    return None


def _candidates(bv: Any, function: Any, address: int, level: str, label: str) -> list[Any]:
    try:
        candidates = variables_at(function, address, level)
    except Exception as exc:
        raise ActionError(f"the {label} variables at {address:#x} are not available: {exc}") from None
    return candidates + [data for data in _data_variables_at(bv, function, address) if data not in candidates]


def il_available(function: Any, il: str = "mlil") -> bool:
    """True when the function's MLIL (or HLIL) exists already, so using it cannot block."""
    attribute = "hlil_if_available" if _il_level(il) == "hlil" else "mlil_if_available"
    try:
        return getattr(function, attribute, None) is not None
    except Exception:
        return False


def ensure_il(
    function: Any,
    il: str = "mlil",
    view: Any = None,
    *,
    should_stop: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int], None]] = None,
) -> bool:
    """Generate the function's MLIL (or HLIL), waiting for it; False when that fails.

    This can take a while for a large function, so callers run it in a background task.
    With ``view``, the positions of the HLIL lines are worked out there too (and kept in
    the view's session data), so the navigation that follows never renders the HLIL text
    on the UI thread.  ``should_stop`` and ``progress`` are polled and told while the HLIL
    lines are read (see :func:`_read_line_positions`); the native rendering of the text
    itself cannot be interrupted.
    """
    level = _il_level(il)
    try:
        generated = getattr(function, level, None)
    except Exception:
        return False
    if generated is None:
        return False
    if level == "hlil" and view is not None:
        _line_positions(view, function, generated, should_stop=should_stop, progress=progress)
    return True


def navigate_to(bv: Any, target: Any) -> bool:
    """Move the UI to ``target`` (an address or :class:`NavigationTarget`) in the current view."""
    address = target.address if isinstance(target, NavigationTarget) else target
    try:
        return bool(bv.navigate(bv.view, address))
    except Exception:
        return False


@dataclass
class _Followed:
    function: Any
    var: Any
    name: str
    uses: list[Use] = field(default_factory=list)
    ordering: Optional[_Ordering] = None
    truncated: bool = False


def _follow(
    bv: Any,
    address: int,
    choose: Chooser,
    level: str,
    cursor: Cursor,
    *,
    force_prompt: bool = False,
    variable: Any = None,
    quick: bool = False,
) -> _Followed:
    function = function_at(bv, address, cursor)
    label = level.upper()
    var = variable if variable is not None else None if force_prompt else _cursor_variable(bv, function, cursor)
    if var is None:
        candidates = _candidates(bv, function, address, level, label)
        if not candidates:
            raise ActionError(f"no {label} variable or global data variable is used at {address:#x}")
        var = _pick_variable(bv, function, address, candidates, choose, force_prompt=force_prompt)
    name = variable_name(var)
    truncated = False
    try:
        if isinstance(var, _DataVariable):
            refs, truncated = _data_references(bv, function, var, quick=quick)
        else:
            refs = _references(function, var, level)
    except (ActionError, DeferredLookup):
        raise
    except Exception as exc:
        raise ActionError(f"the {label} uses of {name} are not available: {exc}") from None
    if not refs:
        raise ActionError(f"{name} has no {label} use in this function")
    ordering = _Ordering(function, level, by_address=isinstance(var, _DataVariable) and level != "hlil", view=bv)
    uses = _positions(ordering, refs)
    if uses is None:
        ordering = _Ordering(function, level, by_address=True)
        uses = _positions(ordering, refs) or []
    return _Followed(function, var, name, uses, ordering, truncated)


def _current_key(followed: _Followed, bv: Any, address: int, cursor: Cursor, forward: bool) -> tuple[int, ...]:
    expr = cursor.expr_index
    if expr is not None:
        for use in followed.uses:
            if use.expr == expr:
                return use.key
    memo = _recall(bv, _VARIABLE_MEMORY_KEY)
    if isinstance(memo, tuple) and len(memo) == 5:
        start, key, target, use_key, level = memo
        if (start, key, target, level) == (
            _function_start(followed.function),
            _variable_key(followed.var),
            address,
            followed.ordering.level if followed.ordering else "",
        ) and any(use.key == use_key for use in followed.uses):
            return use_key
    assert followed.ordering is not None
    key = followed.ordering.cursor_key(address, cursor, forward)
    if key is None:
        followed.ordering = _Ordering(followed.function, followed.ordering.level, by_address=True)
        followed.uses = [Use((use.address, max(use.expr, 0)), use.address, use.expr) for use in followed.uses]
        key = (address, KEY_MAX if forward else KEY_MIN)
    return key


def navigate_variable_use(
    bv: Any,
    address: int,
    choose: Chooser,
    *,
    forward: bool = True,
    wrap: bool = True,
    il: str = "mlil",
    navigate: Optional[Navigator] = None,
    cursor: Cursor = NO_CURSOR,
    variable: Any = None,
    quick: bool = False,
) -> NavigationResult:
    """Move the cursor to the next (or previous) use of the variable at ``address``.

    The variable is ``variable`` when given, else the one under the cursor when the UI
    says so.  Otherwise the variables (and global data variables) the IL references at
    ``address`` are offered; the one followed last time is kept only while the cursor is
    still where the last step put it.  Uses are ordered as the IL text reads, and several
    uses at one address are visited one by one.  ``navigate(bv, target)`` moves the
    cursor (default :func:`navigate_to`); a background task passes one that runs on the
    main thread.  With ``quick``, a global data variable whose uses are not known yet and
    that has many references in the file raises :class:`DeferredLookup`.
    """
    level = _il_level(il)
    label = level.upper()
    followed = _follow(bv, address, choose, level, cursor, variable=variable, quick=quick)
    current = _current_key(followed, bv, address, cursor, forward)
    step = step_use(followed.uses, current, forward, wrap=wrap)
    if step is not None and step.total == 1 and step.use.key[0] == current[0]:
        step = None  # the only use is on the cursor line: there is nowhere else to go
    if step is None:
        if len(followed.uses) > 1 and not wrap:
            direction = "later" if forward else "earlier"
            raise ActionError(f"{followed.name} has no {direction} {label} use (wrap-around is turned off)")
        raise ActionError(f"{followed.name} has no other {label} use")
    assert followed.ordering is not None
    use = step.use
    _remember(
        bv,
        _VARIABLE_MEMORY_KEY,
        (_function_start(followed.function), _variable_key(followed.var), use.address, use.key, followed.ordering.level),
    )
    target = NavigationTarget(use.address, level, followed.ordering.instruction(use))
    if not (navigate or navigate_to)(bv, target):
        raise ActionError(f"could not navigate to {use.address:#x}")
    return NavigationResult(
        followed.name, address, use.address, step.position, step.total, step.wrapped, followed.truncated
    )


@dataclass(frozen=True)
class VariableChoice:
    """The variable Next and Previous Variable Use follow, as :func:`choose_variable_to_follow` set it."""

    name: str
    total: int
    """Number of its uses in the function."""
    truncated: bool = False
    """True when it has more uses than are followed: ``total`` is then a lower bound."""


def choose_variable_at(bv: Any, address: int, choose: Chooser, *, il: str = "mlil", cursor: Cursor = NO_CURSOR) -> tuple[str, int]:
    """Ask which variable Next and Previous Variable Use follow from ``address``.

    Returns the chosen name and its number of uses (see :func:`choose_variable_to_follow`
    for whether that number is a lower bound).  The choice holds while the cursor
    stays at ``address`` or at the uses the navigation commands step to.
    """
    choice = choose_variable_to_follow(bv, address, choose, il=il, cursor=cursor)
    return choice.name, choice.total


def choose_variable_to_follow(
    bv: Any,
    address: int,
    choose: Chooser,
    *,
    il: str = "mlil",
    cursor: Cursor = NO_CURSOR,
    variable: Any = None,
    quick: bool = False,
) -> VariableChoice:
    """Like :func:`choose_variable_at`, but says whether the number of uses is a lower bound.

    With ``quick`` (on the UI thread), a global data variable whose uses are not known
    yet and that has many references in the file raises :class:`DeferredLookup` once it
    is picked; a background task then passes it back as ``variable``, which is followed
    without asking again.
    """
    level = _il_level(il)
    followed = _follow(bv, address, choose, level, cursor, force_prompt=True, variable=variable, quick=quick)
    assert followed.ordering is not None
    here = [use for use in followed.uses if use.address == address]
    key = here[0].key if here else (followed.ordering.cursor_key(address, cursor, True) or (address, KEY_MIN))
    _remember(
        bv,
        _VARIABLE_MEMORY_KEY,
        (_function_start(followed.function), _variable_key(followed.var), address, key, followed.ordering.level),
    )
    return VariableChoice(followed.name, len(followed.uses), followed.truncated)

