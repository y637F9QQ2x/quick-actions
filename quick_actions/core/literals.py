"""Parsing and formatting the integer literals a user types for a new constant.

Accepted forms (surrounding ASCII whitespace is ignored):

* decimal ``42``, hexadecimal ``0x2a``, binary ``0b101010`` and octal ``0o52``, each with
  an optional ``+`` or ``-`` sign and with single underscores between digits, exactly
  as in Python's integer literal grammar;
* a character constant of one to eight characters in single quotes (``'A'``,
  ``'RIFF'``, ``'\\x7fELF'``).  Characters are printable ASCII or one of the C escapes
  ``\\a \\b \\t \\n \\v \\f \\r \\" \\' \\? \\\\``, ``\\xHH`` and the octal ``\\N``,
  ``\\NN``, ``\\NNN`` (at most ``\\377``; ``\\0`` is NUL).  Several characters pack
  big-endian, as C multi-character constants do: ``'AB'`` is ``0x4142``.  With the
  prefix ``le`` they pack in little-endian memory order instead: ``le'AB'`` is
  ``0x4241``, and ``le'\\x7fELF'`` is ``0x464c457f``, the value an x86 instruction
  compares against the first four bytes of an ELF file.

Values must lie between -2**63 and 2**64 - 1, the union of the signed and unsigned
64-bit ranges.  Every rejected input raises :class:`~.errors.ParseError`.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Mapping, Optional, Union

from .errors import EncodingError, ParseError

__all__ = (
    "FORMAT_STYLES",
    "MAX_CHARACTERS",
    "MAX_LITERAL_LENGTH",
    "MAX_VALUE",
    "MIN_VALUE",
    "format_hex",
    "format_int_literal",
    "parse_character_constant",
    "parse_int_literal",
)

MAX_LITERAL_LENGTH = 256
"""Longest input (in characters, before stripping whitespace) that is parsed."""

MAX_CHARACTERS = 8
"""Most characters in one character constant (they must fit in 64 bits)."""

MIN_VALUE = -(1 << 63)
MAX_VALUE = (1 << 64) - 1

_SPACE = " \t\r\n\x0b\x0c"

_NUMBER = re.compile(
    r"""
    (?P<sign>[+-]?)
    (?:
        0[xX](?P<hex>(?:_?[0-9a-fA-F])+)
      | 0[bB](?P<bin>(?:_?[01])+)
      | 0[oO](?P<oct>(?:_?[0-7])+)
      | (?P<dec>0(?:_?0)*|[1-9](?:_?[0-9])*)
    )
    """,
    re.VERBOSE,
)
_LEADING_ZERO = re.compile(r"[+-]?0[0-9_]*[1-9][0-9_]*")
# An octal escape takes up to three digits, as in C, so a body splits into items in only
# one way and matching stays linear in the input length.
_CHAR_ITEM = r"(?:[\x20-\x26\x28-\x5b\x5d-\x7e]|\\(?:[0-7]{3}|[0-7]{1,2}(?![0-7])|[abtnrvf\"'?\\]|x[0-9a-fA-F]{2}))"
_CHARACTER = re.compile(r"(?P<prefix>le)?'(?P<body>" + _CHAR_ITEM + r"+)'")
_ITEM = re.compile(_CHAR_ITEM)

_ESCAPES: Mapping[str, int] = MappingProxyType(
    {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "'": 39, "?": 63, "\\": 92}
)
_BASES: Mapping[str, int] = MappingProxyType({"hex": 16, "bin": 2, "oct": 8, "dec": 10})

FORMAT_STYLES = ("hex", "dec", "bin", "oct")
_PREFIXES: Mapping[str, str] = MappingProxyType({"hex": "0x", "dec": "", "bin": "0b", "oct": "0o"})
_SPECS: Mapping[str, str] = MappingProxyType({"hex": "x", "dec": "d", "bin": "b", "oct": "o"})


def _preview(text: str) -> str:
    return repr(text if len(text) <= 32 else text[:32] + "...")


def _character_value(item: str) -> int:
    if not item.startswith("\\"):
        return ord(item)
    escape = item[1:]
    if escape.startswith("x"):
        return int(escape[1:], 16)
    if escape[0] in "01234567":
        value = int(escape, 8)
        if value > 0xFF:
            raise ParseError(f"the octal escape \\{escape} is larger than \\377")
        return value
    return _ESCAPES[escape]


def parse_character_constant(text: str) -> Optional[int]:
    """The value of the character constant ``text`` (exactly, no spaces), or None if it is not one."""
    match = _CHARACTER.fullmatch(text)
    if match is None:
        return None
    items = _ITEM.findall(match.group("body"))
    if len(items) > MAX_CHARACTERS:
        raise ParseError(f"a character constant holds at most {MAX_CHARACTERS} characters")
    data = bytes(_character_value(item) for item in items)
    return int.from_bytes(data, "little" if match.group("prefix") else "big")


def _decode_input(text: Union[str, bytes, bytearray]) -> str:
    if isinstance(text, (bytes, bytearray)):
        if len(text) > MAX_LITERAL_LENGTH:
            raise ParseError(f"input longer than {MAX_LITERAL_LENGTH} characters")
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ParseError("only ASCII characters can appear in a number") from None
    if not isinstance(text, str):
        raise ParseError(f"expected text, not {type(text).__name__}")
    if len(text) > MAX_LITERAL_LENGTH:
        raise ParseError(f"input longer than {MAX_LITERAL_LENGTH} characters")
    return text


def parse_int_literal(text: Union[str, bytes, bytearray]) -> int:
    """The integer written in ``text`` (see the module documentation for the syntax)."""
    stripped = _decode_input(text).strip(_SPACE)
    if not stripped:
        raise ParseError("no value was entered")
    character = parse_character_constant(stripped)
    if character is not None:
        return character
    match = _NUMBER.fullmatch(stripped)
    if match is None:
        if _LEADING_ZERO.fullmatch(stripped):
            raise ParseError(f"{_preview(stripped)} has leading zeros; write octal numbers as 0o...")
        raise ParseError(f"{_preview(stripped)} is not an integer literal")
    kind = next(name for name in _BASES if match.group(name) is not None)
    value = int(match.group(kind).replace("_", ""), _BASES[kind])
    if match.group("sign") == "-":
        value = -value
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise ParseError(f"{_preview(stripped)} is outside the 64-bit range")
    return value


def format_int_literal(value: int, style: str = "hex") -> str:
    """``value`` written so that :func:`parse_int_literal` reads it back unchanged.

    ``style`` is ``"hex"`` (``0x2a``, ``-0x10``), ``"dec"``, ``"bin"`` or ``"oct"``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"value must be an int, not {type(value).__name__}")
    if not isinstance(style, str) or style not in _SPECS:
        raise EncodingError(f"unknown number style {style!r}; use one of {', '.join(FORMAT_STYLES)}")
    sign = "-" if value < 0 else ""
    return f"{sign}{_PREFIXES[style]}{format(abs(value), _SPECS[style])}"


def format_hex(value: int) -> str:
    """``value`` in hexadecimal with a ``0x`` prefix and a leading ``-`` when negative."""
    return format_int_literal(value, "hex")
