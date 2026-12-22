"""The integer displays a constant can be cycled through, and how each one renders.

Displays are named with short strings such as ``hex``, ``signed`` or ``char``.
:data:`BN_DISPLAY_TYPE_NAMES` maps every one of them to a distinct member of Binary
Ninja's ``IntegerDisplayType`` enumeration (and :func:`display_from_bn_name` maps every
member back), so the adapter can turn names into enum members while this module stays
free of Binary Ninja.

:func:`render_display` predicts the text a display produces for a value of a given
size.  :func:`plan_display_step` uses those predictions to step over displays that do
not apply to the value (``char`` for bytes that are not characters, the complement
displays for values whose top bit is clear, ``float`` for operands that are not 4 bytes,
...) and over displays that would show exactly the text already on screen, so every
step of the cycle visibly changes the constant.
"""

from __future__ import annotations

import math
import struct
from itertools import islice
from types import MappingProxyType
from typing import Iterable, Mapping, Optional, Sequence

from .errors import ParseError

__all__ = (
    "ALL_DISPLAYS",
    "BN_DEFAULT_DISPLAY_TYPE_NAME",
    "BN_DISPLAY_TYPE_NAMES",
    "DEFAULT_DISPLAY",
    "DISPLAY_LABELS",
    "DISPLAY_ORDER",
    "MAX_DISPLAY_ORDER_ENTRIES",
    "bn_display_type_name",
    "char_bytes",
    "cycle_display",
    "describe_display",
    "display_applies",
    "display_from_bn_name",
    "next_display",
    "normalize_display",
    "parse_display_order",
    "plan_display_step",
    "prev_display",
    "render_display",
)

ALL_DISPLAYS: tuple[str, ...] = (
    "hex",
    "signed_hex",
    "signed",
    "unsigned",
    "complement_hex",
    "complement_dec",
    "char",
    "inverted_char",
    "binary",
    "octal",
    "signed_octal",
    "float",
    "double",
    "pointer",
    "enum",
)
"""Every display, one per non-default ``IntegerDisplayType`` member."""

DISPLAY_ORDER: tuple[str, ...] = (
    "hex",
    "signed_hex",
    "signed",
    "unsigned",
    "complement_hex",
    "complement_dec",
    "char",
    "inverted_char",
    "binary",
    "octal",
    "float",
    "double",
    "enum",
)
"""The default cycle in forward order.  It is a tuple so that it cannot change at run time."""

DEFAULT_DISPLAY = "default"
"""Binary Ninja's default rendering.  It is not part of the cycle."""

BN_DEFAULT_DISPLAY_TYPE_NAME = "DefaultIntegerDisplayType"

BN_DISPLAY_TYPE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "hex": "UnsignedHexadecimalDisplayType",
        "signed_hex": "SignedHexadecimalDisplayType",
        "signed": "SignedDecimalDisplayType",
        "unsigned": "UnsignedDecimalDisplayType",
        "complement_hex": "UnsignedComplementHexadecimalDisplayType",
        "complement_dec": "UnsignedComplementDecimalDisplayType",
        "char": "CharacterConstantDisplayType",
        "inverted_char": "InvertedCharacterConstantDisplayType",
        "binary": "BinaryDisplayType",
        "octal": "UnsignedOctalDisplayType",
        "signed_octal": "SignedOctalDisplayType",
        "float": "FloatDisplayType",
        "double": "DoubleDisplayType",
        "pointer": "PointerDisplayType",
        "enum": "EnumerationDisplayType",
    }
)
"""The ``IntegerDisplayType`` member that each display applies."""

_FROM_BN: Mapping[str, str] = MappingProxyType({member: name for name, member in BN_DISPLAY_TYPE_NAMES.items()})

DISPLAY_LABELS: Mapping[str, str] = MappingProxyType(
    {
        DEFAULT_DISPLAY: "the default display",
        "hex": "unsigned hexadecimal",
        "signed_hex": "signed hexadecimal",
        "signed": "signed decimal",
        "unsigned": "unsigned decimal",
        "complement_hex": "a bitwise complement in hexadecimal (~0x...)",
        "complement_dec": "a bitwise complement in decimal (~...)",
        "char": "a character constant",
        "inverted_char": "a byte-swapped character constant",
        "binary": "binary",
        "octal": "unsigned octal",
        "signed_octal": "signed octal",
        "float": "a 32-bit float",
        "double": "a 64-bit double",
        "pointer": "a pointer",
        "enum": "an enumeration member",
    }
)
"""Human-readable descriptions used in log and status messages."""

_WIDTHS = (1, 2, 4, 8)
_PRINTABLE = range(0x20, 0x7F)
_ESCAPES: Mapping[int, str] = MappingProxyType(
    {0: "\\0", 7: "\\a", 8: "\\b", 9: "\\t", 10: "\\n", 11: "\\v", 12: "\\f", 13: "\\r", 0x27: "\\'", 0x5C: "\\\\"}
)
_FLOAT_RANGE = (1e-6, 1e9)
"""Magnitudes for which a bit pattern is offered as a float or double."""


def normalize_display(name: str) -> Optional[str]:
    """``name`` as an entry of :data:`ALL_DISPLAYS`, ignoring case and surrounding spaces.

    Returns None for ``"default"`` and for names that are not a display.
    """
    if not isinstance(name, str):
        raise TypeError(f"a display name must be a str, not {type(name).__name__}")
    key = name.strip().lower()
    return key if key in ALL_DISPLAYS else None


MAX_DISPLAY_ORDER_ENTRIES = 4 * len(ALL_DISPLAYS)
"""How many entries of a display-cycle setting :func:`parse_display_order` reads; callers warn about the rest."""


def parse_display_order(names: Iterable[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """A cycle from user-supplied display names: ``(cycle, ignored)``.

    Names are normalised; unknown names, non-strings and repeats are left out and
    returned in ``ignored`` (repeats are not reported).  Only the first
    :data:`MAX_DISPLAY_ORDER_ENTRIES` entries are read.  An empty cycle raises
    :class:`ParseError`.
    """
    if isinstance(names, (str, bytes, bytearray)):
        raise ParseError("a display cycle is a list of display names, not one string")
    try:
        items = list(islice(names, MAX_DISPLAY_ORDER_ENTRIES))
    except TypeError:
        raise ParseError(f"a display cycle is a list of display names, not {type(names).__name__}") from None
    order: list[str] = []
    ignored: list[str] = []
    for item in items:
        key = normalize_display(item) if isinstance(item, str) else None
        if key is None:
            ignored.append(item[:32] if isinstance(item, str) else repr(item)[:32])
        elif key not in order:
            order.append(key)
    if not order:
        raise ParseError("the display cycle names no known display")
    return tuple(order), tuple(ignored)


def _check_order(order: Sequence[str]) -> tuple[str, ...]:
    if isinstance(order, str) or not all(isinstance(name, str) and name in ALL_DISPLAYS for name in order):
        raise ParseError("a display order must list known display names")
    return tuple(order)


def _start_index(current: Optional[str], forward: bool, order: Sequence[str] = DISPLAY_ORDER) -> int:
    """Index of ``current``; outside the cycle, a virtual slot just before the first entry
    (going forward) or just after the last one (going backward)."""
    position = None if current is None else normalize_display(current)
    if position is None or position not in order:
        return -1 if forward else len(order)
    return list(order).index(position)


def next_display(current: str) -> str:
    """The display that follows ``current`` in :data:`DISPLAY_ORDER`, wrapping around.

    ``"default"``, None and names outside the cycle lead to the first entry, ``"hex"``.
    """
    return DISPLAY_ORDER[(_start_index(current, True) + 1) % len(DISPLAY_ORDER)]


def prev_display(current: str) -> str:
    """The display that precedes ``current`` in :data:`DISPLAY_ORDER`, wrapping around.

    ``"default"``, None and names outside the cycle lead to the last entry, ``"enum"``.
    """
    return DISPLAY_ORDER[(_start_index(current, False) - 1) % len(DISPLAY_ORDER)]


def cycle_display(
    current: Optional[str], *, forward: bool = True, skip: Iterable[str] = (), order: Sequence[str] = DISPLAY_ORDER
) -> Optional[str]:
    """Like :func:`next_display` / :func:`prev_display` over ``order``, stepping over ``skip``.

    The result is None only when ``skip`` covers every entry of the cycle.
    """
    cycle = _check_order(order)
    names = (skip,) if isinstance(skip, str) else skip
    skipped = {normalize_display(name) for name in names}
    start = _start_index(current, forward, cycle)
    step = 1 if forward else -1
    count = len(cycle)
    for distance in range(1, count + 1):
        candidate = cycle[(start + step * distance) % count]
        if candidate not in skipped:
            return candidate
    return None


# ------------------------------------------------------------------ rendering


def _width(size: int) -> int:
    return size if isinstance(size, int) and not isinstance(size, bool) and size in _WIDTHS else 8


def _unsigned(value: int, width: int) -> int:
    return value & ((1 << (8 * width)) - 1)


def _signed(value: int, width: int) -> int:
    bits = 8 * width
    unsigned = _unsigned(value, width)
    return unsigned - (1 << bits) if unsigned >> (bits - 1) else unsigned


def _significant(value: int, width: int) -> bytes:
    """The big-endian bytes of the value without leading zero bytes (at least one byte)."""
    unsigned = _unsigned(value, width)
    length = max(1, (unsigned.bit_length() + 7) // 8)
    return unsigned.to_bytes(length, "big")


def _char_like(data: bytes) -> bool:
    """True when ``data`` reads as a character constant rather than as a number.

    Every byte must be printable ASCII or have a C escape.  Longer constants may have
    one other byte at either end, as file magics do (``'\\x7fELF'``, ``'\\x89PNG'``),
    as long as it is 0x7f or above.
    """
    if len(data) > 1 and not any(byte in _PRINTABLE for byte in data):
        return False
    odd = [index for index, byte in enumerate(data) if byte not in _PRINTABLE and byte not in _ESCAPES]
    if not odd:
        return True
    return len(data) >= 4 and len(odd) == 1 and odd[0] in (0, len(data) - 1) and data[odd[0]] >= 0x7F


def char_bytes(value: int, size: int = 0, *, inverted: bool = False) -> Optional[bytes]:
    """The bytes a character display shows for ``value``, or None when it does not apply.

    The normal display reads the value big-endian, like a C multi-character constant
    (``0x41424344`` is ``'ABCD'``); the inverted one reads it in little-endian memory
    order (``0x464c457f`` is ``'\\x7fELF'``) and applies only to values of two bytes or more.
    """
    data = _significant(value, _width(size))
    if inverted:
        if len(data) < 2:
            return None
        data = data[::-1]
    return data if _char_like(data) else None


def _quote(data: bytes) -> str:
    parts = []
    for byte in data:
        if byte in _ESCAPES:
            parts.append(_ESCAPES[byte])
        elif byte in _PRINTABLE:
            parts.append(chr(byte))
        else:
            parts.append(f"\\x{byte:02x}")
    return "'" + "".join(parts) + "'"


def _float_text(value: int, width: int) -> Optional[str]:
    if width not in (4, 8):
        return None
    code = ">f" if width == 4 else ">d"
    number = struct.unpack(code, _unsigned(value, width).to_bytes(width, "big"))[0]
    if not math.isfinite(number) or not _FLOAT_RANGE[0] <= abs(number) <= _FLOAT_RANGE[1]:
        return None
    return repr(number)


def render_display(display: Optional[str], value: int, size: int = 0) -> Optional[str]:
    """The text ``display`` shows for a ``size``-byte constant, or None when it does not apply.

    Hexadecimal and decimal renderings follow Binary Ninja's own (``0x10``, ``-0x8``, ``16``,
    ``~0xf``).  The others are close approximations used only to tell displays apart:
    ``binary`` (``0b...``), ``octal`` (``0o...``), ``char`` (``'A'``), ``float``.
    ``pointer`` renders as hexadecimal plus a marker, so it never matches another display.
    ``enum`` applies to 0 and 1 (``FALSE`` and ``TRUE``).  An unknown size counts as 8 bytes.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"value must be an int, not {type(value).__name__}")
    key = DEFAULT_DISPLAY if display is None else (normalize_display(display) or display.strip().lower())
    width = _width(size)
    unsigned = _unsigned(value, width)
    signed = _signed(value, width)
    top_bit = bool(unsigned >> (8 * width - 1))
    complement = _unsigned(~unsigned, width)
    if key in ("hex", DEFAULT_DISPLAY):
        return f"{unsigned:#x}"
    if key == "signed_hex":
        return f"-{-signed:#x}" if signed < 0 else f"{signed:#x}"
    if key == "signed":
        return str(signed)
    if key == "unsigned":
        return str(unsigned)
    if key == "complement_hex":
        return f"~{complement:#x}" if top_bit else None
    if key == "complement_dec":
        return f"~{complement}" if top_bit else None
    if key in ("char", "inverted_char"):
        data = char_bytes(value, width, inverted=key == "inverted_char")
        return None if data is None else _quote(data)
    if key == "binary":
        return f"{unsigned:#b}"
    if key == "octal":
        return f"{unsigned:#o}"
    if key == "signed_octal":
        return f"-{-signed:#o}" if signed < 0 else f"{signed:#o}"
    if key == "float":
        return _float_text(value, width) if width == 4 else None
    if key == "double":
        return _float_text(value, width) if width == 8 else None
    if key == "pointer":
        return f"pointer {unsigned:#x}"
    if key == "enum":
        return {0: "FALSE", 1: "TRUE"}.get(unsigned)
    raise ParseError(f"unknown display {display[:64]!r}")


def display_applies(display: Optional[str], value: int, size: int = 0) -> bool:
    """True when :func:`render_display` gives a rendering (the default always applies)."""
    return render_display(display, value, size) is not None


def plan_display_step(
    current: Optional[str],
    value: int,
    size: int = 0,
    *,
    shown: str = "",
    forward: bool = True,
    order: Sequence[str] = DISPLAY_ORDER,
    skip: Iterable[str] = (),
    enum_any: bool = False,
) -> Optional[str]:
    """The display the cycle moves to from ``current`` for this constant, or None.

    ``enum_any`` makes ``enum`` apply to any value: the constant has an enumeration of
    its own (not just FALSE/TRUE) for the ``enum`` step to show.

    Displays in ``skip`` and displays that do not apply to the value are left out.  When
    two displays render the same text (``signed`` and ``unsigned`` for a value whose top
    bit is clear, ``hex`` and ``signed_hex``), only the first one in ``order`` is kept.
    Finally every display that would render the text currently on screen is stepped over.

    ``shown`` is the text Binary Ninja currently shows for the constant; it is used when
    ``current`` is None (the default display) or a display outside the cycle.  When it
    matches an entry of the cycle, stepping starts from that entry, so a default ``0x10``
    moves on to ``signed`` and a default ``-0x8`` displacement to the entry after
    ``signed_hex``.  None means no display of the cycle would change what is shown.
    """
    cycle = _check_order(order)
    names = (skip,) if isinstance(skip, str) else skip
    skipped = {normalize_display(name) for name in names}
    entries: list[tuple[int, str, str]] = []
    texts: set[str] = set()
    for index, name in enumerate(cycle):
        if name in skipped:
            continue
        text = "<enumeration>" if name == "enum" and enum_any else render_display(name, value, size)
        if text is None or text in texts:
            continue
        texts.add(text)
        entries.append((index, name, text))
    if not entries:
        return None
    key = None if current is None else normalize_display(current)
    current_text = render_display(key, value, size) if key is not None else None
    if key == "enum" and enum_any:
        current_text = "<enumeration>"
    on_screen = current_text if current_text is not None else " ".join(str(shown).split())
    if key is not None and key in cycle:
        position = cycle.index(key)
    else:
        matches = [index for index, _, text in entries if text == on_screen]
        position = matches[0] if matches else (-1 if forward else len(cycle))
    if forward:
        ordered = [entry for entry in entries if entry[0] > position] + [entry for entry in entries if entry[0] <= position]
    else:
        ordered = [entry for entry in reversed(entries) if entry[0] < position]
        ordered += [entry for entry in reversed(entries) if entry[0] >= position]
    for _, name, text in ordered:
        if name != key and text != on_screen:
            return name
    return None


def bn_display_type_name(display: Optional[str]) -> str:
    """The ``IntegerDisplayType`` member name for ``display``.

    None and ``"default"`` give ``DefaultIntegerDisplayType``; any other unknown name
    raises :class:`ParseError`.
    """
    if display is None:
        return BN_DEFAULT_DISPLAY_TYPE_NAME
    key = normalize_display(display)
    if key is None:
        if display.strip().lower() == DEFAULT_DISPLAY:
            return BN_DEFAULT_DISPLAY_TYPE_NAME
        raise ParseError(f"unknown display {display[:64]!r}")
    return BN_DISPLAY_TYPE_NAMES[key]


def display_from_bn_name(name: str) -> Optional[str]:
    """The display an ``IntegerDisplayType`` member name corresponds to, if any.

    Every member except the default maps to its own display; the default and anything
    unknown give None.
    """
    if not isinstance(name, str):
        return None
    return _FROM_BN.get(name.strip())


def describe_display(display: Optional[str]) -> str:
    """A short description such as ``"signed decimal"`` for log messages."""
    key = None if display is None else normalize_display(display)
    return DISPLAY_LABELS[key or DEFAULT_DISPLAY]
