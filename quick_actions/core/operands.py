"""A Binary Ninja-independent model of the text tokens of one instruction.

The adapter converts Binary Ninja's ``InstructionTextToken`` objects into
:class:`Token` values.  This module finds the integer constants among them, numbers
their operands the way Binary Ninja's integer display API expects (the count of
operand separators before the token) and checks that an edited instruction still reads
like the original one apart from the edited constant.

Memory displacements are compared by the signed quantity they show: an architecture
may render ``[rbp-0x8]`` with the sign inside the integer token (``-0x8``) or as a
separate ``-`` token, and an edit can flip it (``[rbp-0x8]`` becoming ``[rbp+0x20]``,
where the ``+`` is a token of its own).  :func:`fold_signs` merges such a lone sign
into the integer after it, so both spellings compare equal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from .errors import ParseError
from .immediate import VALID_WIDTHS
from .literals import format_hex

__all__ = (
    "MAX_TOKENS",
    "MAX_TOKEN_TEXT",
    "TOKEN_BEGIN_MEMORY",
    "TOKEN_END_MEMORY",
    "TOKEN_INTEGER",
    "TOKEN_KINDS",
    "TOKEN_SEPARATOR",
    "TOKEN_TEXT",
    "IntOperand",
    "Token",
    "changed_integer_value",
    "check_tokens",
    "describe_operand",
    "edit_preserves_instruction",
    "fold_signs",
    "integer_operands",
    "operand_size",
    "render_tokens",
    "render_with_value",
    "replace_number",
    "values_equivalent",
)

TOKEN_INTEGER = "integer"
TOKEN_SEPARATOR = "separator"
TOKEN_BEGIN_MEMORY = "begin_memory"
TOKEN_END_MEMORY = "end_memory"
TOKEN_TEXT = "text"
TOKEN_KINDS = (TOKEN_INTEGER, TOKEN_SEPARATOR, TOKEN_BEGIN_MEMORY, TOKEN_END_MEMORY, TOKEN_TEXT)

MAX_TOKENS = 512
"""Most tokens accepted for one instruction."""

MAX_TOKEN_TEXT = 1024
"""Longest token text accepted, in characters."""

_VALUE_LIMIT = 1 << 64
_NUMBER_IN_TEXT = re.compile(r"[-+]?(?:0[xX][0-9a-fA-F]+|[0-9]+)")
_SIGNS = ("+", "-")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Token:
    """One text token: its kind (one of :data:`TOKEN_KINDS`), text, and for integers the value and size."""

    kind: str
    text: str
    value: int = 0
    size: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in TOKEN_KINDS:
            raise ParseError(f"unknown token kind {self.kind!r}")
        if not isinstance(self.text, str):
            raise ParseError(f"token text must be a str, not {type(self.text).__name__}")
        if len(self.text) > MAX_TOKEN_TEXT:
            raise ParseError(f"token text longer than {MAX_TOKEN_TEXT} characters")
        if not _is_int(self.value) or not -_VALUE_LIMIT < self.value < _VALUE_LIMIT:
            raise ParseError(f"token value must be an int within 64 bits, not {self.value!r}")
        if not _is_int(self.size) or not 0 <= self.size < _VALUE_LIMIT:
            raise ParseError(f"token size must be a non-negative int, not {self.size!r}")


def _width(size: int) -> int:
    return size if _is_int(size) and size in VALID_WIDTHS else 8


def _to_signed(value: int, size: int) -> int:
    bits = 8 * _width(size)
    if value < 0 or value >= 1 << bits:
        return value
    return value - (1 << bits) if value >> (bits - 1) else value


def _shows_negative(text: str) -> bool:
    match = _NUMBER_IN_TEXT.search(text)
    return match is not None and match.group().startswith("-")


def _effective(value: int, text: str, size: int, sign: str) -> int:
    """The signed quantity a token shows: ``-0x8`` is -8 whether its value is -8 or 2**64 - 8."""
    if sign:
        magnitude = abs(_to_signed(value, size)) if _shows_negative(text) else value
        return -magnitude if sign == "-" else magnitude
    return _to_signed(value, size) if _shows_negative(text) else value


@dataclass(frozen=True)
class IntOperand:
    """An integer constant in an instruction.

    ``token_index`` is its position in the token list and ``operand`` the number of
    operand separators before it.  ``in_memory`` is true inside ``[...]``.  ``sign`` is
    ``"+"`` or ``"-"`` when a separate sign token directly precedes the constant inside
    a memory operand (``[rbp`` ``-`` ``0x8]``), else empty.
    """

    token_index: int
    operand: int
    value: int
    text: str
    size: int = 0
    in_memory: bool = False
    sign: str = ""

    @property
    def effective_value(self) -> int:
        """The signed value the constant reads as, including a separate sign token."""
        return _effective(self.value, self.text, self.size, self.sign)

    @property
    def display_text(self) -> str:
        """The constant as shown, with its separate sign token if it has one."""
        return self.sign + (self.text.strip() or format_hex(self.value))


def check_tokens(tokens: Iterable[Token]) -> tuple[Token, ...]:
    """``tokens`` as a tuple, after checking the item types and the :data:`MAX_TOKENS` cap."""
    if isinstance(tokens, (str, bytes, bytearray)):
        raise ParseError("expected a sequence of tokens, not text")
    try:
        iterator = iter(tokens)
    except TypeError:
        raise ParseError(f"expected a sequence of tokens, not {type(tokens).__name__}") from None
    result: list[Token] = []
    for token in iterator:
        if not isinstance(token, Token):
            raise ParseError(f"expected Token objects, not {type(token).__name__}")
        if len(result) == MAX_TOKENS:
            raise ParseError(f"an instruction has more than {MAX_TOKENS} tokens")
        result.append(token)
    return tuple(result)


def _depths(items: tuple[Token, ...]) -> list[int]:
    """The memory-operand nesting depth at every token."""
    depth = 0
    result = []
    for token in items:
        if token.kind == TOKEN_BEGIN_MEMORY:
            depth += 1
        elif token.kind == TOKEN_END_MEMORY:
            depth = max(0, depth - 1)
        result.append(depth)
    return result


def _sign_token(items: tuple[Token, ...], index: int, depth: int) -> str:
    """``"+"``/``"-"`` when the token before ``index`` is a lone sign inside a memory operand."""
    if depth <= 0 or index == 0:
        return ""
    before = items[index - 1]
    stripped = before.text.strip()
    return stripped if before.kind == TOKEN_TEXT and stripped in _SIGNS else ""


def integer_operands(tokens: Iterable[Token]) -> tuple[IntOperand, ...]:
    """The integer constants of an instruction, in text order."""
    items = check_tokens(tokens)
    operand = 0
    found: list[IntOperand] = []
    for index, (token, depth) in enumerate(zip(items, _depths(items))):
        if token.kind == TOKEN_SEPARATOR:
            operand += 1
        elif token.kind == TOKEN_INTEGER:
            sign = _sign_token(items, index, depth)
            found.append(IntOperand(index, operand, token.value, token.text, token.size, depth > 0, sign))
    return tuple(found)


def fold_signs(tokens: Iterable[Token]) -> tuple[tuple[Token, ...], tuple[int, ...]]:
    """The tokens with every lone sign inside a memory operand merged into the integer after it.

    Integers carry their effective signed value (see :attr:`IntOperand.effective_value`),
    so ``[rbp-0x8]`` and ``[rbp`` ``-`` ``0x8]`` fold to the same sequence.  The second
    item maps every original token index to its index in the folded sequence.
    """
    items = check_tokens(tokens)
    folded: list[Token] = []
    positions: list[int] = []
    for index, (token, depth) in enumerate(zip(items, _depths(items))):
        if token.kind != TOKEN_INTEGER:
            folded.append(token)
            positions.append(len(folded) - 1)
            continue
        sign = _sign_token(items, index, depth)
        if sign:
            folded.pop()
        value = _effective(token.value, token.text, token.size, sign)
        folded.append(Token(TOKEN_INTEGER, (sign + token.text.strip())[:MAX_TOKEN_TEXT], value, token.size))
        if sign:
            positions[-1] = len(folded) - 1
        positions.append(len(folded) - 1)
    return tuple(folded), tuple(positions)


def operand_size(operand: IntOperand) -> int:
    """The size of ``operand`` in bytes when it is 1, 2, 4 or 8, else 0 (unknown)."""
    size = operand.size
    return size if _is_int(size) and size in VALID_WIDTHS else 0


def values_equivalent(a: int, b: int, size: int = 0) -> bool:
    """True when ``a`` and ``b`` denote the same ``size``-byte quantity.

    Two values are equivalent when they are equal, or congruent modulo ``2**(8*size)``
    while both fit in ``size`` bytes (signed or unsigned).  ``0xffffffff`` and ``-1``
    are equivalent for size 4, ``0xff`` and ``-1`` are not.  With an unknown size (0),
    any width of 1, 2, 4 or 8 bytes may be used.
    """
    if not _is_int(a) or not _is_int(b):
        raise TypeError("values_equivalent compares ints")
    if a == b:
        return True
    widths = (size,) if _is_int(size) and size in VALID_WIDTHS else VALID_WIDTHS
    for width in widths:
        bits = 8 * width
        low, high = -(1 << (bits - 1)), (1 << bits) - 1
        if low <= a <= high and low <= b <= high and (a - b) % (1 << bits) == 0:
            return True
    return False


def changed_integer_value(old_tokens: Iterable[Token], new_tokens: Iterable[Token], token_index: int) -> Optional[int]:
    """The effective value of the integer at ``token_index`` in ``new_tokens``, if nothing else changed.

    Both sequences are compared after :func:`fold_signs`, so a displacement whose sign
    flips still compares equal.  Every token must keep its kind; every non-integer token
    (mnemonic, registers, punctuation) its text; every other integer its value.  Returns
    None when anything else differs or ``token_index`` is not an integer of ``old_tokens``.
    """
    old_items = check_tokens(old_tokens)
    new_items = check_tokens(new_tokens)
    if not _is_int(token_index) or not 0 <= token_index < len(old_items):
        return None
    if old_items[token_index].kind != TOKEN_INTEGER:
        return None
    old, old_positions = fold_signs(old_items)
    new, _ = fold_signs(new_items)
    if len(old) != len(new):
        return None
    target = old_positions[token_index]
    for index, (before, after) in enumerate(zip(old, new)):
        if before.kind != after.kind:
            return None
        if before.kind != TOKEN_INTEGER:
            if before.text != after.text:
                return None
        elif index != target and before.value != after.value:
            return None
    return new[target].value


def edit_preserves_instruction(
    old_tokens: Iterable[Token],
    new_tokens: Iterable[Token],
    token_index: int,
    new_value: int,
    size: int = 0,
) -> bool:
    """True when ``new_tokens`` read like ``old_tokens`` with one constant changed.

    See :func:`changed_integer_value`; the changed integer must be equivalent to
    ``new_value`` (see :func:`values_equivalent`).
    """
    value = changed_integer_value(old_tokens, new_tokens, token_index)
    return value is not None and values_equivalent(value, new_value, size)


def render_tokens(tokens: Iterable[Token]) -> str:
    """The text of an instruction."""
    return "".join(token.text for token in check_tokens(tokens))


def replace_number(text: str, new_value: int, *, explicit_sign: bool = False) -> str:
    """``text`` with its first number replaced by ``new_value`` in hexadecimal.

    Prefixes and suffixes around the number survive, so ``#0x10`` becomes ``#0x20``.
    Text without a number is replaced as a whole.  With ``explicit_sign`` a value that
    is not negative gets a ``+`` (for a displacement written right after its base).
    """
    if not isinstance(text, str):
        raise ParseError(f"token text must be a str, not {type(text).__name__}")
    replacement = format_hex(new_value)
    if explicit_sign and new_value >= 0:
        replacement = "+" + replacement
    match = _NUMBER_IN_TEXT.search(text)
    if match is None:
        return replacement
    return text[: match.start()] + replacement + text[match.end() :]


def render_with_value(tokens: Iterable[Token], token_index: int, new_value: int) -> str:
    """The text of the instruction with the integer at ``token_index`` set to ``new_value``.

    Runs of whitespace (such as the padding after a mnemonic) collapse to one space.
    This is what the adapter hands to an assembler when the new value does not fit
    the existing encoding.

    Signs of memory displacements stay valid in both directions: a separate sign token
    before the constant becomes ``+`` or ``-`` followed by the magnitude, and a signed
    displacement written right after its base register (``[rbp-0x8]``) keeps an explicit
    sign, so ``0x20`` gives ``[rbp+0x20]`` rather than ``[rbp0x20]``.
    """
    items = check_tokens(tokens)
    if not _is_int(token_index) or not 0 <= token_index < len(items):
        raise ParseError(f"token index {token_index!r} is outside the instruction")
    token = items[token_index]
    if token.kind != TOKEN_INTEGER:
        raise ParseError(f"token {token_index} is not an integer")
    depth = _depths(items)[token_index]
    parts = [item.text for item in items]
    sign = _sign_token(items, token_index, depth)
    if sign:
        parts[token_index - 1] = parts[token_index - 1].replace(sign, "-" if new_value < 0 else "+", 1)
        parts[token_index] = replace_number(token.text, abs(new_value))
    else:
        match = _NUMBER_IN_TEXT.search(token.text)
        signed_start = match is not None and match.start() == 0 and match.group()[0] in _SIGNS
        before = items[token_index - 1] if token_index else None
        follows_base = before is not None and before.kind == TOKEN_TEXT and before.text[-1:].isalnum()
        explicit = depth > 0 and signed_start and follows_base
        parts[token_index] = replace_number(token.text, new_value, explicit_sign=explicit)
    return " ".join("".join(parts).split())


def describe_operand(operand: IntOperand) -> str:
    """A label such as ``0x10 (operand 2)`` for choosing between several constants."""
    where = "memory operand" if operand.in_memory else "operand"
    return f"{operand.display_text} ({where} {operand.operand + 1})"
