"""A small, inspectable stand-in for the Binary Ninja Python API.

Only what Quick Actions touches is modelled.  Function signatures, dataclass fields
and enum values follow the real ``binaryninja`` package; ``tests/test_api_conformance.py``
compares them with an installed copy when one is found.  Every call is recorded so
tests can assert on it, and nothing here needs the native Binary Ninja core.

The fake architectures decode (and only decode) a handful of real encodings:

* x86 / x86-64: ``nop``, ``ret``, ``ret imm16``, ``mov r, imm``, ``add eax, imm32``,
  the ``83``/``81`` immediate group on registers, ``push imm8/imm32``,
  ``mov dword [rbp+disp8], imm32``, ``mov r64, simm32``, ``mov byte [rax], imm8``,
  ``call rel32``, ``jmp rel32`` and ``jmp rel8``;
* MIPS32 (big-endian): ``nop``, ``addiu`` and ``ori``;
* AArch64: ``nop`` and ``movz wN, #imm16``.

Their assemblers return whatever a test scripted in ``FakeArchitecture.assembly``.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import functools
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

FAKE = True

# ======================================================================= enums


class InstructionTextTokenType(enum.IntEnum):
    TextToken = 0
    InstructionToken = 1
    OperandSeparatorToken = 2
    RegisterToken = 3
    IntegerToken = 4
    PossibleAddressToken = 5
    BeginMemoryOperandToken = 6
    EndMemoryOperandToken = 7
    FloatingPointToken = 8
    AnnotationToken = 9
    CodeRelativeAddressToken = 10
    ArgumentNameToken = 11
    HexDumpByteValueToken = 12
    HexDumpSkippedByteToken = 13
    HexDumpInvalidByteToken = 14
    HexDumpTextToken = 15
    OpcodeToken = 16
    StringToken = 17
    CharacterConstantToken = 18
    KeywordToken = 19
    TypeNameToken = 20
    FieldNameToken = 21
    NameSpaceToken = 22
    NameSpaceSeparatorToken = 23
    TagToken = 24
    StructOffsetToken = 25
    StructOffsetByteValueToken = 26
    StructureHexDumpTextToken = 27
    GotoLabelToken = 28
    CommentToken = 29
    PossibleValueToken = 30
    PossibleValueTypeToken = 31
    ArrayIndexToken = 32
    IndentationToken = 33
    UnknownMemoryToken = 34
    EnumerationMemberToken = 35
    OperationToken = 36
    BaseStructureNameToken = 37
    BaseStructureSeparatorToken = 38
    BraceToken = 39
    ValueLocationToken = 40
    CodeSymbolToken = 64
    DataSymbolToken = 65
    LocalVariableToken = 66
    ImportToken = 67
    AddressDisplayToken = 68
    IndirectImportToken = 69
    ExternalSymbolToken = 70
    StackVariableToken = 71
    AddressSeparatorToken = 72
    CollapsedInformationToken = 73
    CollapseStateIndicatorToken = 74
    NewLineToken = 75


class InstructionTextTokenContext(enum.IntEnum):
    NoTokenContext = 0
    LocalVariableTokenContext = 1
    DataVariableTokenContext = 2
    FunctionReturnTokenContext = 3
    InstructionAddressTokenContext = 4
    ILInstructionIndexTokenContext = 5
    ConstDataTokenContext = 6
    ConstStringDataTokenContext = 7
    StringReferenceTokenContext = 8
    StringDataVariableTokenContext = 9
    StringDisplayTokenContext = 10
    ContentCollapsedContext = 11
    ContentExpandedContext = 12
    ContentCollapsiblePadding = 13
    DerivedStringReferenceTokenContext = 14


class IntegerDisplayType(enum.IntEnum):
    DefaultIntegerDisplayType = 0
    BinaryDisplayType = 1
    SignedOctalDisplayType = 2
    UnsignedOctalDisplayType = 3
    SignedDecimalDisplayType = 4
    UnsignedDecimalDisplayType = 5
    SignedHexadecimalDisplayType = 6
    UnsignedHexadecimalDisplayType = 7
    CharacterConstantDisplayType = 8
    PointerDisplayType = 9
    FloatDisplayType = 10
    DoubleDisplayType = 11
    EnumerationDisplayType = 12
    InvertedCharacterConstantDisplayType = 13
    UnsignedComplementDecimalDisplayType = 14
    UnsignedComplementHexadecimalDisplayType = 15


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12
    FragmentTypeClass = 13


class VariableSourceType(enum.IntEnum):
    StackVariableSourceType = 0
    RegisterVariableSourceType = 1
    FlagVariableSourceType = 2
    CompositeReturnValueSourceType = 3
    CompositeParameterSourceType = 4


class FunctionGraphType(enum.IntEnum):
    InvalidILViewType = -1
    NormalFunctionGraph = 0
    LowLevelILFunctionGraph = 1
    LiftedILFunctionGraph = 2
    LowLevelILSSAFormFunctionGraph = 3
    MediumLevelILFunctionGraph = 4
    MediumLevelILSSAFormFunctionGraph = 5
    MappedMediumLevelILFunctionGraph = 6
    MappedMediumLevelILSSAFormFunctionGraph = 7
    HighLevelILFunctionGraph = 8
    HighLevelILSSAFormFunctionGraph = 9
    HighLevelLanguageRepresentationFunctionGraph = 10


class RelocationWriteException(Exception):
    pass


# ===================================================================== logging

log_messages: list[tuple[str, str, str]] = []
"""``(level, logger name, text)`` of every message logged."""


def _log(level: str, text: Any, logger: str) -> None:
    log_messages.append((level, str(logger), str(text)))


def log_debug(text: Any, logger: str = "") -> None:
    _log("debug", text, logger)


def log_info(text: Any, logger: str = "") -> None:
    _log("info", text, logger)


def log_warn(text: Any, logger: str = "") -> None:
    _log("warn", text, logger)


def log_error(text: Any, logger: str = "") -> None:
    _log("error", text, logger)


def log_alert(text: Any, logger: str = "") -> None:
    _log("alert", text, logger)


def logs(level: Optional[str] = None, contains: str = "") -> list[str]:
    """Texts of the logged messages, filtered by level and substring."""
    return [text for lvl, _, text in log_messages if (level is None or lvl == level) and contains in text]


# ============================================================ UI and threads

_ui = {"enabled": True}
main_thread_calls: list[Callable[[], Any]] = []


def core_ui_enabled() -> bool:
    return _ui["enabled"]


def set_ui_enabled(value: bool) -> None:
    _ui["enabled"] = bool(value)


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    main_thread_calls.append(func)
    func()


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    main_thread_calls.append(func)
    func()


def is_main_thread() -> bool:
    return True


# ============================================================== PluginCommand


class PluginCommand:
    """Records every registration in ``PluginCommand.registered``."""

    registered: list[dict[str, Any]] = []

    @classmethod
    def _record(cls, kind: str, name: str, description: str, action: Any, is_valid: Any) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("name must be a non-empty str")
        if not isinstance(description, str):
            raise TypeError("description must be a str")
        if not callable(action):
            raise TypeError("action must be callable")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable or None")
        cls.registered.append(
            {"kind": kind, "name": name, "description": description, "action": action, "is_valid": is_valid}
        )

    @classmethod
    def register(cls, name: str, description: str, action: Callable[..., Any], is_valid: Any = None) -> None:
        cls._record("global", name, description, action, is_valid)

    @classmethod
    def register_for_address(
        cls, name: str, description: str, action: Callable[..., Any], is_valid: Any = None
    ) -> None:
        cls._record("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(
        cls, name: str, description: str, action: Callable[..., Any], is_valid: Any = None
    ) -> None:
        cls._record("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(
        cls, name: str, description: str, action: Callable[..., Any], is_valid: Any = None
    ) -> None:
        cls._record("function", name, description, action, is_valid)

    @classmethod
    def names(cls) -> list[str]:
        return [entry["name"] for entry in cls.registered]

    @classmethod
    def find(cls, name: str) -> dict[str, Any]:
        for entry in cls.registered:
            if entry["name"] == name:
                return entry
        raise KeyError(name)

    @classmethod
    def reset(cls) -> None:
        cls.registered.clear()


# =================================================================== Settings


class Settings:
    """Dict-backed settings shared by every instance, like the default schema."""

    groups: dict[str, str] = {}
    schema: dict[str, dict[str, Any]] = {}
    values: dict[str, Any] = {}
    _types = {"array", "boolean", "number", "string", "object"}

    def __init__(self, instance_id: Optional[str] = None, handle: Any = None) -> None:
        self.instance_id = instance_id or "default"

    def register_group(self, group: str, title: str) -> bool:
        if not isinstance(group, str) or not group or not isinstance(title, str):
            return False
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if not isinstance(key, str) or "." not in key or key in Settings.schema:
            return False
        if key.split(".", 1)[0] not in Settings.groups:
            return False
        try:
            parsed = json.loads(properties)
        except (TypeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
        if not all(isinstance(parsed.get(name), str) for name in ("title", "type", "description")):
            return False
        if parsed["type"] not in self._types:
            return False
        if "enum" in parsed and parsed.get("default") not in parsed["enum"]:
            return False
        Settings.schema[key] = parsed
        return True

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str, fallback: Any) -> Any:
        if key in Settings.values:
            return Settings.values[key]
        if key in Settings.schema:
            return Settings.schema[key].get("default", fallback)
        return fallback

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, False))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, 0))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, ""))

    def get_string_list(self, key: str, resource: Any = None) -> list[str]:
        value = self._get(key, [])
        return [str(item) for item in value] if isinstance(value, (list, tuple)) else []

    def set_string_list(
        self, key: str, value: list[str], resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope
    ) -> bool:
        return self._set(key, list(value))

    def _set(self, key: str, value: Any) -> bool:
        if key not in Settings.schema:
            return False
        Settings.values[key] = value
        return True

    def set_bool(
        self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope
    ) -> bool:
        return self._set(key, bool(value))

    def set_integer(
        self, key: str, value: int, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope
    ) -> bool:
        return self._set(key, int(value))

    def set_string(
        self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope
    ) -> bool:
        return self._set(key, str(value))

    @classmethod
    def reset(cls) -> None:
        cls.groups.clear()
        cls.schema.clear()
        cls.values.clear()


# ============================================================ background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False

    def cancel(self) -> None:
        self.cancelled = True

    def finish(self) -> None:
        self.finished = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously, so tests stay deterministic."""

    started: list[BackgroundTaskThread] = []

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


# ================================================================ interaction

_answers: dict[str, list[Any]] = {}
interaction_calls: list[tuple[str, tuple[Any, ...]]] = []
message_boxes: list[dict[str, Any]] = []
reports: list[dict[str, Any]] = []


def queue_answers(function_name: str, *values: Any) -> None:
    """Script the next return values of an interaction function."""
    _answers.setdefault(function_name, []).extend(values)


def _answer(function_name: str, default: Any = None) -> Any:
    queue = _answers.get(function_name)
    if queue:
        return queue.pop(0)
    return default


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    interaction_calls.append(("get_text_line_input", (prompt, title)))
    value = _answer("get_text_line_input")
    if isinstance(value, str):
        return value.encode("utf-8")  # the real function returns c_char_p.value: bytes
    return value


class TextLineField:
    """``result`` is filled in by :func:`get_form_input` (with ``str``, as the real field's ``_get_result``)."""

    def __init__(self, prompt: str, default: Optional[str] = None):
        self.prompt = prompt
        self.default = default
        self.result: Any = None


def get_form_input(fields: list[Any], title: str) -> bool:
    """Scripted with ``queue_answers("get_form_input", text, ...)``: each answer fills the text field.

    An answer of None cancels the form (returns False), like dismissing the dialog.
    """
    labels = [item if isinstance(item, str) else getattr(item, "prompt", "") for item in fields]
    defaults = [getattr(item, "default", None) for item in fields if isinstance(item, TextLineField)]
    interaction_calls.append(("get_form_input", (labels, title, defaults)))
    answer = _answer("get_form_input")
    if answer is None:
        return False
    for item in fields:
        if isinstance(item, TextLineField):
            item.result = answer
    return True


def get_int_input(prompt: str, title: str) -> Optional[int]:
    interaction_calls.append(("get_int_input", (prompt, title)))
    return _answer("get_int_input")


def get_choice_input(prompt: str, title: str, choices: list[str]) -> Optional[int]:
    for choice in choices:
        str(choice).encode("charmap")  # what the real function does; it raises the same way
    interaction_calls.append(("get_choice_input", (prompt, title, list(choices))))
    return _answer("get_choice_input")


def show_message_box(
    title: str,
    text: str,
    buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
    icon: MessageBoxIcon = MessageBoxIcon.InformationIcon,
) -> MessageBoxButtonResult:
    message_boxes.append({"title": title, "text": text, "buttons": buttons, "icon": icon})
    default = MessageBoxButtonResult.OKButton if buttons == MessageBoxButtonSet.OKButtonSet else MessageBoxButtonResult.NoButton
    return _answer("show_message_box", default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext})


def show_plain_text_report(title: str, contents: str) -> None:
    reports.append({"kind": "text", "title": title, "contents": contents})


# ======================================================== tokens and types


@dataclass
class InstructionTextToken:
    type: Any
    text: str
    value: int = 0
    size: int = 0
    operand: int = 0xFFFFFFFF
    context: InstructionTextTokenContext = InstructionTextTokenContext.NoTokenContext
    address: int = 0
    confidence: int = 255
    typeNames: list[str] = field(default_factory=list)
    width: int = 0
    il_expr_index: int = 0xFFFFFFFFFFFFFFFF

    def __post_init__(self) -> None:
        if self.width == 0:
            self.width = len(self.text)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return repr(self.text)


@dataclass(frozen=True)
class EnumerationMember:
    name: str
    value: Optional[int] = None


class Type:
    """Just enough of ``binaryninja.types.Type`` for enumerations (and plain stand-ins)."""

    def __init__(self, type_class: TypeClass, width: int = 0) -> None:
        self.type_class = type_class
        self.width = width

    @staticmethod
    def enumeration(
        arch: Any = None, members: Any = None, width: Optional[int] = None, sign: bool = False
    ) -> EnumerationType:
        return EnumerationType(members or [], width or 4, sign)

    def __repr__(self) -> str:
        return f"<type: {self.type_class.name} {self.width}>"


class EnumerationType(Type):
    def __init__(self, members: Any, width: int, sign: bool = False) -> None:
        super().__init__(TypeClass.EnumerationTypeClass, width)
        parsed = []
        for index, member in enumerate(members):
            if isinstance(member, EnumerationMember):
                parsed.append(member)
            elif isinstance(member, str):
                parsed.append(EnumerationMember(member, index))
            else:
                name, value = member
                parsed.append(EnumerationMember(name, value))
        self._members = parsed
        self.signed = sign

    @property
    def members(self) -> list[EnumerationMember]:
        return list(self._members)


@dataclass(frozen=True, order=True)
class CoreVariable:
    """What the UI's token state carries as ``localVar``: a variable without a function."""

    _source_type: int
    index: int
    storage: int

    @property
    def source_type(self) -> VariableSourceType:
        return VariableSourceType(self._source_type)


class Variable:
    """``binaryninja.variable.Variable(func, source_type, index, storage)``, with a fixed name."""

    def __init__(self, func: Any, source_type: Any, index: int, storage: int, name: Optional[str] = None) -> None:
        self._function = func
        self._source_type = int(source_type)
        self.index = index
        self.storage = storage
        self._name = name if name is not None else f"var_{storage:x}"

    @classmethod
    def from_core_variable(cls, func: Any, var: Any) -> Variable:
        made = cls(func, var.source_type, var.index, var.storage)
        for table in getattr(func, "_uses", {}).values():
            for known in table:
                if known == made:
                    return known  # the registered variable, with its name
        return made

    @property
    def source_type(self) -> VariableSourceType:
        return VariableSourceType(self._source_type)

    @property
    def name(self) -> str:
        return self._name

    @property
    def function(self) -> Any:
        return self._function

    def _key(self) -> tuple[int, int, int, int]:
        return (id(self._function), self._source_type, self.index, self.storage)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Variable):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"<var {self._name}>"


@dataclass
class ILReferenceSource:
    func: Any
    arch: Any
    address: int
    il_type: FunctionGraphType
    expr_id: int


@dataclass
class VariableReferenceSource:
    var: Variable
    src: ILReferenceSource


@dataclass
class ReferenceSource:
    function: Any
    arch: Any
    address: int


class FakeDataVariable:
    """``binaryninja.binaryview.DataVariable``: ``address``, ``type`` (with ``width``) and ``len()``."""

    def __init__(self, view: Any, address: int, type: Type) -> None:
        self.view = view
        self.address = address
        self.type = type

    def __len__(self) -> int:
        return self.type.width

    def __repr__(self) -> str:
        return f"<var {self.address:#x}: {self.type}>"



@dataclass(frozen=True)
class ConstantReference:
    value: int
    size: int
    pointer: bool
    intermediate: bool


class Symbol:
    def __init__(
        self,
        sym_type: Any,
        addr: int,
        short_name: str,
        full_name: Optional[str] = None,
        raw_name: Optional[str] = None,
        binding: Any = None,
        namespace: Any = None,
        ordinal: int = 0,
    ) -> None:
        self.type = SymbolType[sym_type] if isinstance(sym_type, str) else SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = short_name if full_name is None else full_name
        self.raw_name = self.full_name if raw_name is None else raw_name
        self.name = self.full_name
        self.binding = binding
        self.namespace = namespace
        self.ordinal = ordinal

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.full_name} @ {self.address:#x}>"


# ============================================================ architectures

_T = InstructionTextTokenType
_REG8 = ("al", "cl", "dl", "bl", "ah", "ch", "dh", "bh")
_REG16 = ("ax", "cx", "dx", "bx", "sp", "bp", "si", "di")
_REG32 = ("eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi")
_REG64 = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi")
_GROUP1 = ("add", "or", "adc", "sbb", "and", "sub", "xor", "cmp")
_MIPS_REGS = (
    "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3",
    "$t0", "$t1", "$t2", "$t3", "$t4", "$t5", "$t6", "$t7",
    "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7",
    "$t8", "$t9", "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
)  # fmt: skip


def _token(kind: InstructionTextTokenType, text: str, value: int = 0, size: int = 0) -> InstructionTextToken:
    return InstructionTextToken(kind, text, value, size)


def _imm(value: int, size: int, *, kind: InstructionTextTokenType = _T.IntegerToken) -> list[InstructionTextToken]:
    return [_token(kind, f"{value:#x}", value, size)]


def _reg(name: str) -> list[InstructionTextToken]:
    return [_token(_T.RegisterToken, name)]


def _memory(word: str, base: str, displacement: int = 0) -> list[InstructionTextToken]:
    tokens = [_token(_T.TextToken, f"{word} "), _token(_T.BeginMemoryOperandToken, "["), _token(_T.RegisterToken, base)]
    if displacement < 0:
        tokens.append(_token(_T.IntegerToken, f"-{-displacement:#x}", displacement & (2**64 - 1), 8))
    elif displacement > 0:
        tokens.append(_token(_T.TextToken, "+"))
        tokens.append(_token(_T.IntegerToken, f"{displacement:#x}", displacement, 8))
    tokens.append(_token(_T.EndMemoryOperandToken, "]"))
    return tokens


def _line(mnemonic: str, *operands: list[InstructionTextToken]) -> list[InstructionTextToken]:
    tokens = [_token(_T.InstructionToken, mnemonic)]
    if operands:
        tokens.append(_token(_T.TextToken, " " * max(1, 8 - len(mnemonic))))
    for index, operand in enumerate(operands):
        if index:
            tokens.append(_token(_T.OperandSeparatorToken, ", "))
        tokens.extend(operand)
    return tokens


def _sext(value: int, width: int) -> int:
    bits = 8 * width
    return value - (1 << bits) if value >> (bits - 1) else value


def decode_x86(data: bytes, addr: int, bits: int = 64) -> Optional[tuple[list[InstructionTextToken], int]]:
    """Decode one instruction of the supported x86 subset, or return None."""
    pointer = bits // 8
    pointer_mask = (1 << bits) - 1
    pos = 0
    opsize16 = rex_w = False
    if data[pos:pos + 1] == b"\x66":
        opsize16, pos = True, pos + 1
    if bits == 64 and data[pos:pos + 1] == b"\x48":
        rex_w, pos = True, pos + 1

    def take(count: int) -> int:
        nonlocal pos
        chunk = data[pos:pos + count]
        if len(chunk) != count:
            raise IndexError("truncated")
        pos += count
        return int.from_bytes(chunk, "little")

    try:
        opcode = take(1)
        size = 8 if rex_w else 2 if opsize16 else 4
        regs = _REG64 if rex_w else _REG16 if opsize16 else _REG32
        mask = (1 << (8 * size)) - 1
        if opcode == 0x90 and not (rex_w or opsize16):
            return _line("nop"), pos
        if opcode == 0xC3:
            return _line("retn"), pos
        if opcode == 0xC2:
            return _line("retn", _imm(take(2), 2)), pos
        if 0xB8 <= opcode <= 0xBF:
            return _line("mov", _reg(regs[opcode - 0xB8]), _imm(take(size), size)), pos
        if 0xB0 <= opcode <= 0xB7 and not (rex_w or opsize16):
            return _line("mov", _reg(_REG8[opcode - 0xB0]), _imm(take(1), 1)), pos
        if opcode == 0x05:
            width = 2 if opsize16 else 4
            return _line("add", _reg(regs[0]), _imm(_sext(take(width), width) & mask, size)), pos
        if opcode in (0x81, 0x83):
            modrm = take(1)
            if modrm >> 6 != 3:
                return None
            width = 1 if opcode == 0x83 else (2 if opsize16 else 4)
            value = _sext(take(width), width) & mask
            return _line(_GROUP1[(modrm >> 3) & 7], _reg(regs[modrm & 7]), _imm(value, size)), pos
        if opcode == 0x6A:
            return _line("push", _imm(_sext(take(1), 1) & pointer_mask, pointer)), pos
        if opcode == 0x68:
            return _line("push", _imm(_sext(take(4), 4) & pointer_mask, pointer)), pos
        if opcode == 0xC7:
            modrm = take(1)
            word = "qword" if rex_w else "dword"
            if modrm == 0x45:
                displacement = _sext(take(1), 1)
                base = "rbp" if bits == 64 else "ebp"
                value = _sext(take(4), 4) & mask
                return _line("mov", _memory(word, base, displacement), _imm(value, size)), pos
            if modrm >> 6 == 3 and (modrm >> 3) & 7 == 0:
                return _line("mov", _reg(regs[modrm & 7]), _imm(_sext(take(4), 4) & mask, size)), pos
            return None
        if opcode == 0xC6:
            if take(1) != 0x00:
                return None
            base = "rax" if bits == 64 else "eax"
            return _line("mov", _memory("byte", base), _imm(take(1), 1)), pos
        if opcode in (0xE8, 0xE9, 0xEB):
            displacement = _sext(take(1), 1) if opcode == 0xEB else _sext(take(4), 4)
            target = (addr + pos + displacement) & pointer_mask
            mnemonic = "call" if opcode == 0xE8 else "jmp"
            return _line(mnemonic, _imm(target, pointer, kind=_T.PossibleAddressToken)), pos
    except IndexError:
        return None
    return None


def decode_mips32(data: bytes, addr: int) -> Optional[tuple[list[InstructionTextToken], int]]:
    """Big-endian MIPS32: ``nop``, ``addiu`` (sign-extended) and ``ori`` (zero-extended)."""
    if len(data) < 4:
        return None
    word = int.from_bytes(data[:4], "big")
    if word == 0:
        return _line("nop"), 4
    opcode, rs, rt, imm = word >> 26, (word >> 21) & 31, (word >> 16) & 31, word & 0xFFFF
    if opcode == 0x09:
        return _line("addiu", _reg(_MIPS_REGS[rt]), _reg(_MIPS_REGS[rs]), _imm(_sext(imm, 2) & 0xFFFFFFFF, 4)), 4
    if opcode == 0x0D:
        return _line("ori", _reg(_MIPS_REGS[rt]), _reg(_MIPS_REGS[rs]), _imm(imm, 4)), 4
    return None


def decode_aarch64(data: bytes, addr: int) -> Optional[tuple[list[InstructionTextToken], int]]:
    """AArch64: ``nop`` and ``movz wN, #imm16`` (shown as ``mov``)."""
    if len(data) < 4:
        return None
    word = int.from_bytes(data[:4], "little")
    if word == 0xD503201F:
        return _line("nop"), 4
    if word & 0xFFE00000 == 0x52800000:
        imm = (word >> 5) & 0xFFFF
        operand = [_token(_T.TextToken, "#"), *_imm(imm, 4)]
        return _line("mov", _reg(f"w{word & 31}"), operand), 4
    return None


class FakeArchitecture:
    """An architecture whose disassembler is a Python function and whose assembler is a dict."""

    def __init__(
        self,
        name: str,
        decoder: Callable[[bytes, int], Optional[tuple[list[InstructionTextToken], int]]],
        *,
        address_size: int = 8,
        endianness: Endianness = Endianness.LittleEndian,
        max_instr_length: int = 15,
        nop: Optional[bytes] = None,
    ) -> None:
        self.name = name
        self.address_size = address_size
        self.default_int_size = 4
        self.endianness = endianness
        self.max_instr_length = max_instr_length
        self.instr_alignment = 1
        self._decoder = decoder
        self.nop = nop
        self.assembly: dict[str, bytes] = {}
        """Scripted assembler output, keyed by the instruction text with collapsed spaces."""
        self.assemble_calls: list[tuple[str, int]] = []
        self.convert_to_nop_calls: list[tuple[bytes, int]] = []

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"

    def get_instruction_text(self, data: bytes, addr: int) -> Optional[tuple[list[InstructionTextToken], int]]:
        result = self._decoder(bytes(data), addr)
        if result is None:
            return [], 0
        return result

    def assemble(self, code: str, addr: int = 0) -> bytes:
        self.assemble_calls.append((code, addr))
        key = " ".join(code.split())
        if key not in self.assembly:
            raise ValueError(f"Could not assemble: {code}")
        return self.assembly[key]

    def convert_to_nop(self, data: bytes, addr: int = 0) -> Optional[bytes]:
        self.convert_to_nop_calls.append((bytes(data), addr))
        if not self.nop or len(data) % len(self.nop):
            return None
        return self.nop * (len(data) // len(self.nop))


Architecture = FakeArchitecture


def x86_arch() -> FakeArchitecture:
    return FakeArchitecture("x86", functools.partial(decode_x86, bits=32), address_size=4, nop=b"\x90")


def x86_64_arch() -> FakeArchitecture:
    return FakeArchitecture("x86_64", functools.partial(decode_x86, bits=64), address_size=8, nop=b"\x90")


def mips32_arch() -> FakeArchitecture:
    return FakeArchitecture(
        "mips32", decode_mips32, address_size=4, endianness=Endianness.BigEndian, max_instr_length=4, nop=bytes(4)
    )


def aarch64_arch() -> FakeArchitecture:
    return FakeArchitecture(
        "aarch64", decode_aarch64, address_size=8, max_instr_length=4, nop=bytes.fromhex("1f2003d5")
    )


# ================================================================ functions

_IL_GRAPHS = {
    "mlil": FunctionGraphType.MediumLevelILFunctionGraph,
    "hlil": FunctionGraphType.HighLevelILFunctionGraph,
}
INVALID_EXPR_INDEX = 0xFFFFFFFFFFFFFFFF


class FakeBasicBlock:
    """``start``/``end``/``arch``/``function``, and instruction boundaries found by decoding from ``start``."""

    def __init__(self, function: Any, start: int, end: int, arch: Any) -> None:
        self.function = function
        self.start = start
        self.end = end
        self.arch = arch

    def __repr__(self) -> str:
        return f"<block: {getattr(self.arch, 'name', '?')}@{self.start:#x}-{self.end:#x}>"

    def get_instruction_containing_address(self, addr: int) -> tuple[bool, int]:
        position = self.start
        while position < self.end:
            length = self.function.view.get_instruction_length(position, self.arch)
            if length <= 0:
                return False, 0
            if position <= addr < position + length:
                return True, position
            position += length
        return False, 0


@dataclass
class FakeDisassemblyTextLine:
    tokens: list[InstructionTextToken]
    address: int
    il_instruction: Any


class FakeILInstruction:
    """An IL instruction (statement) at one address; ``expr_index`` is the expression it was looked up by."""

    def __init__(self, il: FakeILFunction, instr_index: int, address: int, expr_index: int) -> None:
        self.il = il
        self.instr_index = instr_index
        self.address = address
        self.expr_index = expr_index

    def __repr__(self) -> str:
        return f"<il {self.il.level}[{self.instr_index}] @ {self.address:#x}>"

    @property
    def tokens(self) -> list[InstructionTextToken]:
        return self.il.line_tokens(self.address)

    @property
    def lines(self) -> list[FakeDisassemblyTextLine]:
        return [FakeDisassemblyTextLine(self.tokens, self.address, self)]


class _FakeRoot:
    def __init__(self, il: FakeILFunction) -> None:
        self.il = il

    @property
    def lines(self) -> list[FakeDisassemblyTextLine]:
        self.il.function.root_renders.append(self.il.level)
        result = []
        for index in range(len(self.il)):
            instruction = self.il[index]
            result.extend(instruction.lines)
        return result


class FakeILFunction:
    """MLIL/HLIL/LLIL of a fake function: one instruction (and line) per address that has uses or a line.

    Instruction indices follow ``FakeFunction.il_order`` (the text order) or, by default,
    the addresses.  The variable tokens of a line carry the expression index of their use.
    """

    def __init__(self, function: FakeFunction, level: str) -> None:
        self.function = function
        self.level = level
        addresses = {address for _, address in function._exprs.get(level, [])} | set(function.il_lines.get(level, {}))
        ordered = [address for address in function.il_order.get(level, []) if address in addresses]
        self.addresses = ordered + sorted(addresses - set(ordered))

    def __len__(self) -> int:
        return len(self.addresses)

    def __repr__(self) -> str:
        return f"<{self.level} of {self.function!r}>"

    def __getitem__(self, index: int) -> FakeILInstruction:
        if not isinstance(index, int) or not 0 <= index < len(self.addresses):
            raise IndexError("index out of range")
        return FakeILInstruction(self, index, self.addresses[index], INVALID_EXPR_INDEX)

    def get_expr(self, index: int, as_ast: bool = True) -> Optional[FakeILInstruction]:
        exprs = self.function._exprs.get(self.level, [])
        if not 0 <= index < len(exprs):
            return None
        address = exprs[index][1]
        return FakeILInstruction(self, self.addresses.index(address), address, index)

    def get_instruction_start(self, addr: int, arch: Any = None) -> Optional[int]:
        return self.addresses.index(addr) if addr in self.addresses else None

    @property
    def root(self) -> _FakeRoot:
        return _FakeRoot(self)

    def line_tokens(self, address: int) -> list[InstructionTextToken]:
        custom = self.function.il_lines.get(self.level, {}).get(address)
        if custom is not None:
            return list(custom)
        tokens = []
        for expr, (var, used_at) in enumerate(self.function._exprs.get(self.level, [])):
            if used_at == address:
                if tokens:
                    tokens.append(InstructionTextToken(InstructionTextTokenType.TextToken, " "))
                token = InstructionTextToken(InstructionTextTokenType.LocalVariableToken, var.name)
                token.il_expr_index = expr
                tokens.append(token)
        return tokens


class FakeFunction:
    """A function with integer display types and IL variable references."""

    def __init__(self, view: FakeBinaryView, start: int, size: int, arch: Any = None, name: Optional[str] = None) -> None:
        self.view = view
        self.start = start
        self.size = size
        self.arch = arch if arch is not None else view.arch
        self.name = name or f"sub_{start:x}"
        self.display_types: dict[tuple[str, int, int, int], tuple[IntegerDisplayType, Optional[str]]] = {}
        self.display_calls: list[tuple[int, int, int, IntegerDisplayType, Optional[str]]] = []
        self._uses: dict[str, dict[Variable, list[int]]] = {"mlil": {}, "hlil": {}}
        self.ref_queries: list[tuple[str, Any]] = []
        self.il_ready = {"mlil": True, "hlil": True}
        """Test hook: whether each IL is already generated (``*_if_available`` returns it)."""
        self.il_failures: set[str] = set()
        """Test hook: ILs that cannot be generated at all."""
        self.il_requests: list[str] = []
        self._exprs: dict[str, list[tuple[Variable, int]]] = {"mlil": [], "hlil": []}
        """Every IL variable reference as (variable, address); its index is the expression index."""
        self.il_order: dict[str, list[int]] = {"mlil": [], "hlil": []}
        """Test hook: addresses in the order the IL text shows them (default: address order)."""
        self.il_lines: dict[str, dict[int, list[InstructionTextToken]]] = {"mlil": {}, "hlil": {}, "llil": {}}
        """Test hook: the tokens of the IL line at an address (default: one token per variable use)."""
        self.blocks: list[FakeBasicBlock] = []
        """Test hook: basic blocks (default: one block covering the function in its architecture)."""
        self.root_renders: list[str] = []
        """Every rendering of a whole IL text (``il.root.lines``), by level."""
        self._il_objects: dict[str, tuple[Any, FakeILFunction]] = {}

    def __repr__(self) -> str:
        return f"<func: {self.name}@{self.start:#x}>"

    # -- basic blocks --------------------------------------------------------------

    def _blocks(self) -> list[FakeBasicBlock]:
        return self.blocks or [FakeBasicBlock(self, self.start, self.start + self.size, self.arch)]

    def get_basic_block_at(self, addr: int, arch: Any = None) -> Optional[FakeBasicBlock]:
        wanted = arch if arch is not None else self.arch
        return next(
            (block for block in self._blocks() if block.start <= addr < block.end and block.arch is wanted), None
        )

    @property
    def llil_if_available(self) -> Any:
        return self._il("llil")

    @property
    def llil(self) -> Any:
        return self._il("llil")

    # -- IL availability ---------------------------------------------------------

    def _il_signature(self, level: str) -> tuple[Any, ...]:
        lines = self.il_lines.get(level, {})
        return (
            tuple(self.il_order.get(level, [])),
            tuple((id(var), address) for var, address in self._exprs.get(level, [])),
            tuple((address, id(tokens), len(tokens)) for address, tokens in lines.items()),
        )

    def _il(self, level: str) -> Any:
        """The IL of ``level``: the same object until its content changes (as Binary Ninja keeps one
        IL function per analysis), so code may cache what it read from it."""
        if level in self.il_failures:
            return None
        signature = self._il_signature(level)
        cached = self._il_objects.get(level)
        if cached is not None and cached[0] == signature:
            return cached[1]
        il = FakeILFunction(self, level)
        self._il_objects[level] = (signature, il)
        return il

    def reanalyze(self) -> None:
        """Test hook: forget the IL objects, as a new analysis of the function would."""
        self._il_objects.clear()

    def _generate(self, level: str) -> Any:
        self.il_requests.append(level)
        result = self._il(level)
        if result is not None:
            self.il_ready[level] = True
        return result

    @property
    def mlil_if_available(self) -> Any:
        return self._il("mlil") if self.il_ready["mlil"] else None

    @property
    def hlil_if_available(self) -> Any:
        return self._il("hlil") if self.il_ready["hlil"] else None

    @property
    def mlil(self) -> Any:
        return self._generate("mlil")

    @property
    def hlil(self) -> Any:
        return self._generate("hlil")

    @property
    def lowest_address(self) -> int:
        return self.start

    @property
    def highest_address(self) -> int:
        return self.start + self.size - 1

    def contains(self, addr: int) -> bool:
        return self.start <= addr < self.start + self.size

    # -- integer display --------------------------------------------------------

    def _display_key(self, instr_addr: int, value: int, operand: int, arch: Any) -> tuple[str, int, int, int]:
        return ((arch or self.arch).name, instr_addr, value, operand)

    def get_int_display_type(self, instr_addr: int, value: int, operand: int, arch: Any = None) -> IntegerDisplayType:
        entry = self.display_types.get(self._display_key(instr_addr, value, operand, arch))
        return entry[0] if entry else IntegerDisplayType.DefaultIntegerDisplayType

    def get_int_enum_display_typeid(self, instr_addr: int, value: int, operand: int, arch: Any = None) -> str:
        entry = self.display_types.get(self._display_key(instr_addr, value, operand, arch))
        return (entry[1] or "") if entry else ""

    def set_int_display_type(
        self,
        instr_addr: int,
        value: int,
        operand: int,
        display_type: Any,
        arch: Any = None,
        enum_display_typeid: Any = None,
    ) -> None:
        if isinstance(display_type, str):
            display_type = IntegerDisplayType[display_type]
        display_type = IntegerDisplayType(display_type)
        if enum_display_typeid is not None:
            target = self.view.get_type_by_id(enum_display_typeid)
            if not isinstance(target, EnumerationType):
                raise ValueError("enum_display_typeid must resolve to an enumeration type")
        self.display_calls.append((instr_addr, value, operand, display_type, enum_display_typeid))
        key = self._display_key(instr_addr, value, operand, arch)
        if display_type == IntegerDisplayType.DefaultIntegerDisplayType:
            self.display_types.pop(key, None)
        else:
            self.display_types[key] = (display_type, enum_display_typeid)

    # -- IL variable references ------------------------------------------------

    def add_variable(self, name: str, uses: list[int], *, il: str = "mlil", storage: Optional[int] = None) -> Variable:
        """Create a variable used at ``uses`` (an address twice means two uses there, as in ``x = x + 1``)."""
        index = sum(len(table) for table in self._uses.values())
        var = Variable(self, VariableSourceType.RegisterVariableSourceType, index, storage if storage is not None else index, name)
        self._uses[il][var] = list(uses)
        self._exprs[il].extend((var, address) for address in uses)
        return var

    def _refs(self, il: str, var: Variable) -> list[ILReferenceSource]:
        self.ref_queries.append((il, var))
        return [
            ILReferenceSource(self, self.arch, address, _IL_GRAPHS[il], expr)
            for expr, (owner, address) in enumerate(self._exprs[il])
            if owner == var
        ]

    def _refs_from(self, il: str, addr: int, length: Optional[int]) -> list[VariableReferenceSource]:
        end = addr + (length or 1)
        return [
            VariableReferenceSource(var, ILReferenceSource(self, self.arch, address, _IL_GRAPHS[il], expr))
            for expr, (var, address) in enumerate(self._exprs[il])
            if addr <= address < end
        ]

    def get_mlil_var_refs(self, var: Variable) -> list[ILReferenceSource]:
        return self._refs("mlil", var)

    def get_mlil_var_refs_from(self, addr: int, length: Optional[int] = None, arch: Any = None) -> list[VariableReferenceSource]:
        return self._refs_from("mlil", addr, length)

    def get_hlil_var_refs(self, var: Variable) -> list[ILReferenceSource]:
        return self._refs("hlil", var)

    def get_hlil_var_refs_from(self, addr: int, length: Optional[int] = None, arch: Any = None) -> list[VariableReferenceSource]:
        return self._refs_from("hlil", addr, length)


Function = FakeFunction


# ============================================================== binary views


class FakeSegment:
    def __init__(
        self,
        start: int,
        length: int,
        data_offset: int = 0,
        data_length: Optional[int] = None,
        *,
        readable: bool = True,
        writable: bool = False,
        executable: bool = False,
    ) -> None:
        self.start = start
        self.length = length
        self.end = start + length
        self.data_offset = data_offset
        self.data_length = length if data_length is None else data_length
        self.readable = readable
        self.writable = writable
        self.executable = executable

    def __contains__(self, addr: int) -> bool:
        return self.start <= addr < self.end

    def __repr__(self) -> str:
        return f"<segment: {self.start:#x}-{self.end:#x}>"


class FakeSection:
    def __init__(self, name: str, start: int, length: int, semantics: str = "ReadOnlyCodeSectionSemantics") -> None:
        self.name = name
        self.start = start
        self.length = length
        self.end = start + length
        self.semantics = semantics

    def __contains__(self, addr: int) -> bool:
        return self.start <= addr < self.end

    def __repr__(self) -> str:
        return f"<section {self.name}: {self.start:#x}-{self.end:#x}>"


class FakeFileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "sample.bin") -> None:
        self.filename = filename
        self.original_filename = filename
        self.session_id = FakeFileMetadata._next_session[0]
        FakeFileMetadata._next_session[0] += 1


class FakeBinaryView:
    """A bytearray-backed view mapped at ``start``, with functions, types and an undo journal."""

    def __init__(
        self,
        data: bytes = b"",
        *,
        start: int = 0x401000,
        arch: Any = None,
        file: Optional[FakeFileMetadata] = None,
        segments: Optional[list[FakeSegment]] = None,
        sections: Optional[list[FakeSection]] = None,
        view_type: str = "Fake",
    ) -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch
        self.platform = None
        self.file = file or FakeFileMetadata()
        self.view_type = view_type
        if segments is None:
            segments = [FakeSegment(start, len(data), 0, len(data), executable=True)]
        self._segments = list(segments)
        if sections is None:
            sections = [FakeSection(".text", start, len(data))]
        self._sections = {section.name: section for section in sections}
        self._functions: list[FakeFunction] = []
        self._symbols: list[Symbol] = []
        self._types: dict[str, tuple[str, Any]] = {}
        self.metadata_store: dict[str, Any] = {}
        self.comments: dict[int, str] = {}
        self.session_data: dict[str, Any] = {}
        self.relocations: set[int] = set()
        self.data_vars: set[int] = set()
        self.data_var_widths: dict[int, int] = {}
        self.code_ref_queries: list[tuple[int, Optional[int], Optional[int]]] = []
        """Every ``get_code_refs`` call as (address, length, max_items)."""
        self.code_refs: list[tuple[FakeFunction, int, int]] = []
        self.expressions: dict[str, int] = {}
        self.parsed_expressions: list[tuple[str, int]] = []
        self.writes: list[tuple[int, bytes]] = []
        self.write_limit: Optional[int] = None
        """Test hook: write at most this many bytes per call."""
        self.navigations: list[tuple[str, int]] = []
        self.navigate_result = True
        self._view_name = f"Linear:{view_type}"
        self.undo_stack: list[tuple[Any, ...]] = []
        self.redo_stack: list[tuple[Any, ...]] = []
        self.transactions: list[str] = []

    def __repr__(self) -> str:
        return f"<FakeBinaryView {self.view_type} {self.start:#x}-{self.end:#x}>"

    # -- geometry ----------------------------------------------------------------

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    @property
    def entry_point(self) -> int:
        return self._start

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    @property
    def segments(self) -> list[FakeSegment]:
        return list(self._segments)

    @property
    def sections(self) -> dict[str, FakeSection]:
        return dict(self._sections)

    def get_segment_at(self, addr: int) -> Optional[FakeSegment]:
        return next((segment for segment in self._segments if addr in segment), None)

    def get_sections_at(self, addr: int) -> list[FakeSection]:
        return [section for section in self._sections.values() if addr in section]

    # -- data ----------------------------------------------------------------------

    def read(self, addr: int, length: int) -> bytes:
        if addr < 0 or length < 0:
            raise ValueError("length and address must both be positive")
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data):
            return b""
        return bytes(self._data[offset : offset + length])

    def write(self, addr: int, data: bytes, except_on_relocation: bool = True) -> int:
        if not isinstance(data, (bytes, bytearray, str)):
            raise TypeError("Must be bytes, bytearray, or str")
        payload = data.encode("charmap") if isinstance(data, str) else bytes(data)
        if except_on_relocation and any(addr <= reloc < addr + len(payload) for reloc in self.relocations):
            raise RelocationWriteException("Attempting to write to a location which has a relocation")
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data):
            return 0
        count = min(len(payload), len(self._data) - offset)
        if self.write_limit is not None:
            count = min(count, self.write_limit)
        self._data[offset : offset + count] = payload[:count]
        if count:
            self.writes.append((addr, payload[:count]))
        return count

    def is_valid_offset(self, addr: int) -> bool:
        return self._start <= addr < self.end

    def get_instruction_length(self, addr: int, arch: Any = None) -> int:
        arch = arch if arch is not None else self.arch
        result = arch.get_instruction_text(self.read(addr, arch.max_instr_length), addr)
        return result[1] if result else 0

    # -- functions -----------------------------------------------------------------

    @property
    def functions(self) -> list[FakeFunction]:
        return list(self._functions)

    def add_function(self, start: int, size: int = 0x100, *, arch: Any = None, name: Optional[str] = None) -> FakeFunction:
        function = FakeFunction(self, start, size, arch, name)
        self._functions.append(function)
        return function

    def get_functions_containing(self, addr: int, plat: Any = None) -> list[FakeFunction]:
        return [function for function in self._functions if function.contains(addr)]

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[FakeFunction]:
        return next((function for function in self._functions if function.start == addr), None)

    def get_functions_at(self, addr: int) -> list[FakeFunction]:
        return [function for function in self._functions if function.start == addr]

    def get_basic_blocks_at(self, addr: int) -> list[FakeBasicBlock]:
        return [
            block
            for function in self._functions
            for block in function._blocks()
            if block.start <= addr < block.end
        ]

    def range_contains_relocation(self, addr: int, size: int) -> bool:
        return any(addr <= reloc < addr + size for reloc in self.relocations)

    # -- references and data variables ---------------------------------------------

    def add_data_var(self, addr: int, name: Optional[str] = None, width: int = 1) -> None:
        """Test hook: define a data variable of ``width`` bytes (and a symbol when ``name`` is given)."""
        self.data_vars.add(addr)
        self.data_var_widths[addr] = width
        if name:
            self.define_user_symbol(Symbol(SymbolType.DataSymbol, addr, name))

    def add_code_ref(self, function: FakeFunction, source: int, target: int) -> None:
        """Test hook: the instruction at ``source`` in ``function`` references ``target``.

        Binary Ninja analyses a function again when its references change, so the
        function's IL objects are renewed (as :meth:`FakeFunction.reanalyze` does).
        """
        self.code_refs.append((function, source, target))
        function.reanalyze()

    def _data_var(self, addr: int) -> Optional[FakeDataVariable]:
        if addr not in self.data_vars:
            return None
        width = self.data_var_widths.get(addr, 1)
        type_class = TypeClass.IntegerTypeClass if width <= 8 else TypeClass.StructureTypeClass
        return FakeDataVariable(self, addr, Type(type_class, width))

    def get_data_var_at(self, addr: int) -> Optional[FakeDataVariable]:
        return self._data_var(addr)

    def get_previous_data_var_before(self, addr: int) -> Optional[FakeDataVariable]:
        earlier = [start for start in self.data_vars if start < addr]
        return self._data_var(max(earlier)) if earlier else None

    def get_code_refs(self, addr: int, length: Optional[int] = None, max_items: Optional[int] = None) -> Iterator[ReferenceSource]:
        self.code_ref_queries.append((addr, length, max_items))
        end = addr + (length or 1)
        count = 0
        for function, source, target in self.code_refs:
            if addr <= target < end:
                if max_items is not None and count >= max_items:
                    return
                count += 1
                yield ReferenceSource(function, function.arch, source)

    def get_code_refs_from(self, addr: int, func: Any = None, arch: Any = None, length: Optional[int] = None) -> list[int]:
        end = addr + (length or 1)
        return [
            target
            for function, source, target in self.code_refs
            if addr <= source < end and (func is None or function is func)
        ]

    def parse_expression(self, expression: str, here: int = 0) -> int:
        """Scripted: ``expressions`` maps an expression (spaces collapsed) to its value."""
        self.parsed_expressions.append((expression, here))
        key = " ".join(expression.split())
        if key not in self.expressions:
            raise ValueError(f"Failed to parse expression: {expression}")
        return self.expressions[key]

    # -- symbols ---------------------------------------------------------------------

    def define_user_symbol(self, sym: Symbol) -> None:
        self._symbols = [existing for existing in self._symbols if existing.address != sym.address]
        self._symbols.append(sym)

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[Symbol]:
        return next((sym for sym in self._symbols if sym.address == addr), None)

    def get_symbol_by_raw_name(self, name: str, namespace: Any = None) -> Optional[Symbol]:
        return next((sym for sym in self._symbols if sym.raw_name == name), None)

    def get_symbols_by_name(self, name: str, namespace: Any = None, ordered_filter: Optional[list[Any]] = None) -> list[Symbol]:
        return [sym for sym in self._symbols if name in (sym.short_name, sym.full_name, sym.raw_name)]

    def get_section_by_name(self, name: str) -> Optional[FakeSection]:
        return self._sections.get(name)

    def get_symbols(self, start: Optional[int] = None, length: Optional[int] = None, namespace: Any = None) -> list[Symbol]:
        if start is None:
            return list(self._symbols)
        end = start + (length if length is not None else 1)
        return [sym for sym in self._symbols if start <= sym.address < end]

    # -- types -----------------------------------------------------------------------

    def define_user_type(self, name: Optional[str], type_obj: Any) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("the fake needs an explicit type name")
        if isinstance(type_obj, str):
            raise NotImplementedError("the fake cannot parse type strings")
        type_id = self._types[name][0] if name in self._types else f"fake-type-id:{name}"
        self._types[name] = (type_id, type_obj)

    def get_type_by_name(self, name: str) -> Any:
        entry = self._types.get(str(name))
        return entry[1] if entry else None

    def get_type_id(self, name: str) -> str:
        entry = self._types.get(str(name))
        return entry[0] if entry else ""

    def get_type_by_id(self, id: str) -> Any:
        return next((type_obj for type_id, type_obj in self._types.values() if type_id == id), None)

    def get_type_name_by_id(self, id: str) -> Optional[str]:
        return next((name for name, (type_id, _) in self._types.items() if type_id == id), None)

    # -- comments and metadata ----------------------------------------------------

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Any = None) -> None:
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        if not isinstance(md, (str, int, float, bool, bytes, list, dict)):
            raise TypeError(f"cannot store {type(md).__name__} as metadata")
        self.metadata_store[key] = copy.deepcopy(md)

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata_store:
            raise KeyError(key)
        return copy.deepcopy(self.metadata_store[key])

    def remove_metadata(self, key: str) -> None:
        self.metadata_store.pop(key, None)

    # -- navigation ----------------------------------------------------------------

    @property
    def view(self) -> str:
        return self._view_name

    @view.setter
    def view(self, value: str) -> None:
        self._view_name = value

    def navigate(self, view_name: str, offset: int) -> bool:
        self.navigations.append((view_name, offset))
        return self.navigate_result

    # -- undo ----------------------------------------------------------------------

    def _snapshot(self) -> tuple[Any, ...]:
        return (
            bytes(self._data),
            dict(self._types),
            dict(self.comments),
            tuple(dict(function.display_types) for function in self._functions),
        )

    def _restore(self, snapshot: tuple[Any, ...]) -> None:
        data, types, comments, displays = snapshot
        self._data[:] = data
        self._types = dict(types)
        self.comments = dict(comments)
        for function, table in zip(self._functions, displays):
            function.display_types = dict(table)

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        before = self._snapshot()
        self.transactions.append("begin")
        try:
            yield
        except BaseException:
            self._restore(before)
            self.transactions.append("revert")
            raise
        if self._snapshot() != before:
            self.undo_stack.append(before)
            self.redo_stack.clear()
        self.transactions.append("commit")

    def undo(self) -> None:
        if self.undo_stack:
            self.redo_stack.append(self._snapshot())
            self._restore(self.undo_stack.pop())

    def redo(self) -> None:
        if self.redo_stack:
            self.undo_stack.append(self._snapshot())
            self._restore(self.redo_stack.pop())


BinaryView = FakeBinaryView
FileMetadata = FakeFileMetadata
Segment = FakeSegment
Section = FakeSection


def reset() -> None:
    """Forget every registration, scripted answer, prompt, report and log message."""
    PluginCommand.reset()
    Settings.reset()
    BackgroundTaskThread.started.clear()
    _answers.clear()
    interaction_calls.clear()
    message_boxes.clear()
    reports.clear()
    log_messages.clear()
    main_thread_calls.clear()
    set_ui_enabled(True)
