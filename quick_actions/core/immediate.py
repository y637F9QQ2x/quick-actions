"""Immediate operands: encoding, locating and rewriting them, and NOP padding.

Everything here works on plain ``bytes`` and ``int`` values.  The module knows no
instruction set beyond the NOP encodings in :data:`NOP_ENCODINGS`; whether a rewritten
instruction really means what was asked for must be checked by the caller (the Binary
Ninja adapter re-disassembles every candidate before writing it).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional

from .errors import EncodingError, ParseError, UnsupportedArchitectureError
from .reader import BYTE_ORDERS, INT_WIDTHS, ByteReader, check_byteorder

__all__ = (
    "MAX_INSTRUCTION_LENGTH",
    "MAX_PAD_LENGTH",
    "NOP_ENCODINGS",
    "VALID_WIDTHS",
    "ImmediateField",
    "NopEncoding",
    "changed_span",
    "decode_immediate",
    "encode_immediate",
    "encodes_value",
    "field_pattern",
    "find_immediate_fields",
    "fits_immediate",
    "immediate_range",
    "nop_encoding",
    "nop_pad",
    "patch_immediate",
    "plan_immediate_edit",
    "validate_edit",
)

VALID_WIDTHS = INT_WIDTHS
"""Immediate widths in bytes that can be encoded, decoded and searched for."""

MAX_INSTRUCTION_LENGTH = 64
"""Longest instruction (in bytes) that :func:`find_immediate_fields` accepts."""

MAX_PAD_LENGTH = 4096
"""Largest gap (in bytes) that :func:`nop_pad` fills."""


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _require_width(width: object) -> int:
    if isinstance(width, bool) or not isinstance(width, int) or width not in VALID_WIDTHS:
        raise EncodingError(f"immediate width must be 1, 2, 4 or 8 bytes, not {width!r}")
    return width


def _require_byteorder(byteorder: object) -> str:
    if not isinstance(byteorder, str) or byteorder not in BYTE_ORDERS:
        raise EncodingError(f"byte order must be 'little' or 'big', not {byteorder!r}")
    return byteorder


def _require_length(value: object, name: str) -> int:
    length = _require_int(value, name)
    if length < 0:
        raise EncodingError(f"{name} must not be negative ({length})")
    return length


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


# ----------------------------------------------------------------- encoding


def immediate_range(width: int) -> tuple[int, int]:
    """Smallest and largest value a ``width``-byte immediate can hold.

    The range covers both readings of the bits, from the most negative two's
    complement value to the largest unsigned one: ``(-128, 255)`` for one byte.
    """
    bits = 8 * _require_width(width)
    return -(1 << (bits - 1)), (1 << bits) - 1


def fits_immediate(value: int, width: int) -> bool:
    """True when :func:`encode_immediate` accepts ``value`` for ``width``."""
    low, high = immediate_range(width)
    return low <= _require_int(value, "value") <= high


def encode_immediate(value: int, width: int, *, byteorder: str = "little") -> bytes:
    """Encode ``value`` as ``width`` bytes, little-endian unless ``byteorder`` is ``"big"``.

    Negative values are stored in two's complement.  :class:`EncodingError` is raised
    when ``width`` is not 1, 2, 4 or 8, or when ``value`` is outside
    :func:`immediate_range`.
    """
    number = _require_int(value, "value")
    size = _require_width(width)
    order = _require_byteorder(byteorder)
    low, high = immediate_range(size)
    if not low <= number <= high:
        raise EncodingError(
            f"{number:#x} does not fit in {_plural(size, 'byte')} (the range is {low:#x} to {high:#x})"
        )
    return (number & high).to_bytes(size, order)


def _decode_both(data: bytes, byteorder: str) -> tuple[int, int, int]:
    """(width, unsigned value, signed value) of a 1, 2, 4 or 8-byte field."""
    reader = ByteReader(data)
    width = reader.size
    if width not in VALID_WIDTHS:
        raise ParseError(f"an immediate is 1, 2, 4 or 8 bytes long, not {width}")
    order = check_byteorder(byteorder)
    unsigned = reader.read_uint(width, order)
    signed = unsigned - (1 << (8 * width)) if unsigned >> (8 * width - 1) else unsigned
    return width, unsigned, signed


def decode_immediate(data: bytes, *, signed: bool = False, byteorder: str = "little") -> int:
    """Decode a 1, 2, 4 or 8-byte immediate (the inverse of :func:`encode_immediate`).

    Buffers of any other length, and bad byte orders, raise :class:`ParseError`.
    """
    _, unsigned, signed_value = _decode_both(data, byteorder)
    return signed_value if signed else unsigned


def encodes_value(raw: bytes, value: int, *, byteorder: str = "little") -> bool:
    """True when the field bytes ``raw`` can represent ``value``.

    An instruction may zero-extend a field, sign-extend it, or sign-extend it to an
    operand size and display the result as an unsigned number of that size.  For the
    one-byte field ``f0`` this accepts ``0xf0``, ``-0x10``, ``0xfff0``, ``0xfffffff0``
    and ``0xfffffffffffffff0``.
    """
    width, unsigned, signed_value = _decode_both(raw, byteorder)
    number = _require_int(value, "value")
    if number in (unsigned, signed_value):
        return True
    return signed_value < 0 and any(
        number == signed_value + (1 << (8 * size)) for size in VALID_WIDTHS if size > width
    )


def field_pattern(value: int, width: int) -> Optional[int]:
    """The unsigned ``width``-byte bit pattern that represents ``value``, or None.

    This is the inverse of :func:`encodes_value`: the returned pattern ``p`` satisfies
    ``encodes_value(encode_immediate(p, width), value)``.
    """
    number = _require_int(value, "value")
    size = _require_width(width)
    bits = 8 * size
    if 0 <= number < (1 << bits):
        return number
    if -(1 << (bits - 1)) <= number < 0:
        return number + (1 << bits)
    for wider in VALID_WIDTHS:
        if wider <= size:
            continue
        top = 1 << (8 * wider)
        if top - (1 << (bits - 1)) <= number < top:
            return number - top + (1 << bits)
    return None


# ---------------------------------------------------------- in-place edits


@dataclass(frozen=True)
class ImmediateField:
    """A run of ``width`` bytes at ``offset`` inside an instruction."""

    offset: int
    width: int
    byteorder: str = "little"

    @property
    def end(self) -> int:
        return self.offset + self.width


def _instruction_reader(instruction: bytes) -> ByteReader:
    reader = ByteReader(instruction)
    if reader.size == 0:
        raise ParseError("the instruction is empty")
    if reader.size > MAX_INSTRUCTION_LENGTH:
        raise ParseError(
            f"an instruction of {reader.size} bytes exceeds the {MAX_INSTRUCTION_LENGTH}-byte limit"
        )
    return reader


def _preference(field: ImmediateField) -> tuple[int, int, int]:
    # Immediates usually end the encoding (x86, and the low half of big-endian RISC
    # words), and a wider field is a better explanation of a value than a narrower one.
    return (-field.end, -field.width, -field.offset)


def find_immediate_fields(
    instruction: bytes, value: int, *, byteorder: str = "little"
) -> tuple[ImmediateField, ...]:
    """Every byte-aligned 1, 2, 4 or 8-byte field of ``instruction`` that encodes ``value``.

    Fields are ordered from the most to the least likely: those ending last first,
    then wider before narrower.  The result is empty when the value is not stored as a
    whole field (for example ARM immediates split into bit fields).
    """
    reader = _instruction_reader(instruction)
    number = _require_int(value, "value")
    order = check_byteorder(byteorder)
    found = []
    for width in VALID_WIDTHS:
        for offset in range(reader.size - width + 1):
            reader.seek(offset)
            if encodes_value(reader.read_bytes(width), number, byteorder=order):
                found.append(ImmediateField(offset, width, order))
    found.sort(key=_preference)
    return tuple(found)


def patch_immediate(instruction: bytes, field: ImmediateField, new_value: int) -> bytes:
    """``instruction`` with ``field`` rewritten to hold ``new_value`` (same length)."""
    reader = _instruction_reader(instruction)
    if not isinstance(field, ImmediateField):
        raise TypeError(f"field must be an ImmediateField, not {type(field).__name__}")
    width = _require_width(field.width)
    offset = _require_int(field.offset, "field.offset")
    if offset < 0 or offset + width > reader.size:
        raise EncodingError(
            f"a {width}-byte field at offset {offset} lies outside the {reader.size}-byte instruction"
        )
    pattern = field_pattern(new_value, width)
    if pattern is None:
        raise EncodingError(f"{new_value:#x} cannot be stored in a {width}-byte immediate")
    encoded = encode_immediate(pattern, width, byteorder=field.byteorder)
    data = bytearray(reader.read_bytes(reader.size))
    data[offset : offset + width] = encoded
    return bytes(data)


def plan_immediate_edit(
    instruction: bytes, old_value: int, new_value: int, *, byteorder: str = "little"
) -> tuple[bytes, ...]:
    """Candidate encodings of ``instruction`` with ``old_value`` replaced by ``new_value``.

    Candidates follow the order of :func:`find_immediate_fields`; each has the length
    of ``instruction``, differs from it and appears once.  Fields too narrow for the new
    value are skipped, so the result may be empty.
    """
    reader = _instruction_reader(instruction)
    original = reader.read_bytes(reader.size)
    _require_int(new_value, "new_value")
    candidates: list[bytes] = []
    for field in find_immediate_fields(original, old_value, byteorder=byteorder):
        if field_pattern(new_value, field.width) is None:
            continue
        patched = patch_immediate(original, field, new_value)
        if patched != original and patched not in candidates:
            candidates.append(patched)
    return tuple(candidates)


def changed_span(old_bytes: bytes, new_bytes: bytes) -> Optional[tuple[int, int]]:
    """``(offset, length)`` of the smallest run of bytes covering every difference.

    ``None`` when the two are equal.  Both must be equally long (see :func:`validate_edit`).
    """
    if not validate_edit(old_bytes, new_bytes):
        raise EncodingError("the old and new bytes must be non-empty and equally long")
    old, new = bytes(old_bytes), bytes(new_bytes)
    differing = [index for index in range(len(old)) if old[index] != new[index]]
    if not differing:
        return None
    return differing[0], differing[-1] - differing[0] + 1


def validate_edit(old_bytes: bytes, new_bytes: bytes) -> bool:
    """True when ``new_bytes`` can replace ``old_bytes`` in place: both non-empty and equally long."""
    sizes = []
    for data in (old_bytes, new_bytes):
        if not isinstance(data, (bytes, bytearray, memoryview)):
            return False
        try:
            sizes.append(data.nbytes if isinstance(data, memoryview) else len(data))
        except ValueError:  # a released memoryview
            return False
    return sizes[0] > 0 and sizes[0] == sizes[1]


# ---------------------------------------------------------------- NOP padding


@dataclass(frozen=True)
class NopEncoding:
    """The canonical NOP of an architecture, as stored in memory."""

    unit: bytes
    short: bytes = b""
    """A shorter NOP used only for a remainder the unit cannot fill (RISC-V C.NOP)."""
    reference: str = ""
    multibyte: tuple[bytes, ...] = ()
    """Single NOP instructions of 1, 2, 3, ... bytes; a gap is filled with as few as possible."""


_X86_MULTIBYTE = tuple(
    bytes.fromhex(encoding)
    for encoding in (
        "90",
        "6690",
        "0f1f00",
        "0f1f4000",
        "0f1f440000",
        "660f1f440000",
        "0f1f8000000000",
        "0f1f840000000000",
        "660f1f840000000000",
    )
)
_X86 = NopEncoding(
    b"\x90",
    reference="Intel SDM Vol. 2B, NOP: Table 4-12, the recommended multi-byte sequences (one instruction each)",
    multibyte=_X86_MULTIBYTE,
)
_X86_16 = NopEncoding(b"\x90", reference="Intel SDM Vol. 2B, NOP: one-byte opcode 90 (16-bit addressing has no SIB byte)")
_A64 = NopEncoding(bytes.fromhex("1f2003d5"), reference="Arm ARM DDI 0487, A64 NOP: 0xD503201F")
_A32 = NopEncoding(bytes.fromhex("00f020e3"), reference="Arm ARM DDI 0406C A8.8.119, NOP encoding A1: 0xE320F000")
_T16 = NopEncoding(bytes.fromhex("00bf"), reference="Arm ARM DDI 0406C A8.8.119, NOP encoding T1: 0xBF00")
_A32_BE = NopEncoding(bytes.fromhex("e320f000"), reference="Arm ARM DDI 0406C A8.8.119, NOP encoding A1, big-endian")
_T16_BE = NopEncoding(bytes.fromhex("bf00"), reference="Arm ARM DDI 0406C A8.8.119, NOP encoding T1, big-endian")
_MIPS = NopEncoding(bytes(4), reference="MIPS32 ISA Vol. II, NOP (SLL r0, r0, 0): 0x00000000")
_PPC_BE = NopEncoding(bytes.fromhex("60000000"), reference="Power ISA Book I, nop (ori 0,0,0): 0x60000000")
_PPC_LE = NopEncoding(bytes.fromhex("00000060"), reference="Power ISA Book I, nop (ori 0,0,0): 0x60000000")
_RISCV = NopEncoding(
    bytes.fromhex("13000000"),
    short=bytes.fromhex("0100"),
    reference="RISC-V Unprivileged ISA: NOP (ADDI x0, x0, 0) 0x00000013; C.NOP 0x0001",
)

NOP_ENCODINGS: Mapping[str, NopEncoding] = MappingProxyType(
    {
        "x86": _X86,
        "x86_16": _X86_16,
        "x86_64": _X86,
        "aarch64": _A64,
        "armv7": _A32,
        "thumb2": _T16,
        "armv7eb": _A32_BE,
        "thumb2eb": _T16_BE,
        "mips32": _MIPS,
        "mipsel32": _MIPS,
        "mips64": _MIPS,
        "mipsel64": _MIPS,
        "ppc": _PPC_BE,
        "ppc64": _PPC_BE,
        "ppc_le": _PPC_LE,
        "ppc64_le": _PPC_LE,
        "rv32gc": _RISCV,
        "rv64gc": _RISCV,
    }
)
"""NOP encodings by Binary Ninja architecture name."""

_ALIASES: Mapping[str, str] = MappingProxyType(
    {"amd64": "x86_64", "x64": "x86_64", "x86-64": "x86_64", "i386": "x86", "i686": "x86", "arm64": "aarch64"}
)


def nop_encoding(arch: str) -> NopEncoding:
    """The NOP of ``arch`` (case-insensitive; a few common aliases such as ``amd64`` work)."""
    if not isinstance(arch, str):
        raise UnsupportedArchitectureError(f"an architecture name must be a str, not {type(arch).__name__}")
    key = arch.strip().lower()
    encoding = NOP_ENCODINGS.get(_ALIASES.get(key, key))
    if encoding is None:
        raise UnsupportedArchitectureError(f"no NOP encoding is known for architecture {arch[:64]!r}")
    return encoding


def nop_pad(original_len: int, new_len: int, arch: str) -> bytes:
    """NOPs that fill the gap when an ``original_len``-byte instruction becomes ``new_len`` bytes.

    The result is ``original_len - new_len`` bytes long.  On 32- and 64-bit x86 it is the
    fewest of Intel's recommended multi-byte NOPs (a 5-byte gap is the one instruction
    ``0f 1f 44 00 00``, not five ``90``), so the listing shows one ``nop`` per 9 bytes at
    most; elsewhere it is the architecture's NOP instruction repeated.  Nothing has to be looked up
    when the lengths are equal, so that case returns ``b""`` for any ``arch``.

    Raises :class:`EncodingError` when the new encoding is longer, when the gap exceeds
    :data:`MAX_PAD_LENGTH` or is not a multiple of the NOP size, and
    :class:`UnsupportedArchitectureError` for an unknown architecture.
    """
    old = _require_length(original_len, "original_len")
    new = _require_length(new_len, "new_len")
    if new > old:
        raise EncodingError(
            f"the new encoding ({_plural(new, 'byte')}) is longer than the original ({_plural(old, 'byte')})"
        )
    gap = old - new
    if gap > MAX_PAD_LENGTH:
        raise EncodingError(f"a gap of {gap} bytes exceeds the {MAX_PAD_LENGTH}-byte padding limit")
    if gap == 0:
        return b""
    encoding = nop_encoding(arch)
    if encoding.multibyte:
        longest = encoding.multibyte[-1]
        count, rest = divmod(gap, len(longest))
        return longest * count + (encoding.multibyte[rest - 1] if rest else b"")
    count, rest = divmod(gap, len(encoding.unit))
    if rest == 0:
        return encoding.unit * count
    if encoding.short and rest % len(encoding.short) == 0:
        return encoding.unit * count + encoding.short * (rest // len(encoding.short))
    raise EncodingError(
        f"{_plural(gap, 'byte')} cannot be filled with {len(encoding.unit)}-byte NOPs of {arch.strip()}"
    )
