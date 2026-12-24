"""Finding and rewriting an immediate that is not a byte-aligned field, by probing bits.

Many encodings keep an immediate in bits that are not whole bytes: AArch64 ``MOVZ``
(bits 5-20) and ``ADD`` (bits 10-21), RISC-V I/S/B/J/U types (split and scaled), Thumb-2
``i:imm3:imm8``, MIPS and ARM branch offsets (scaled by 4 or 2), and every PC-relative
operand, whose token shows the absolute target while the bits hold ``target - pc``.

:func:`plan_bitfield_edit` learns the field from the disassembler itself.  It flips each
bit of the instruction in turn and asks a ``probe`` callback what the instruction
decodes to; the callback returns the new value of the constant when nothing but that
constant changed, and None otherwise.  A bit whose flip changes only the constant is a
field bit, and ``value(bit set) - value(bit clear)`` is its weight.  When the weights
are ``+/-scale * 2**k`` (one bit per ``k``, only the top one negative, as in a two's
complement field) the field is linear: ``value = bias + scale * field`` with the bias
covering the PC and any fixed bits.  The new field value is then solved for directly.
Bits whose weight does not fit that pattern (a shift selector, a rotation) are kept as
they are, or enumerated when there are few of them.  Fields that are not linear at all
(ARM modified immediates) are searched exhaustively when they have at most
:data:`MAX_ENUMERATION_BITS` bits.

Every candidate returned has been confirmed by the probe to decode to the new value;
the caller still verifies it in full before writing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Optional

from .errors import ParseError
from .reader import ByteReader

__all__ = (
    "MAX_ENUMERATION_BITS",
    "MAX_NONLINEAR_BITS",
    "MAX_PROBE_LENGTH",
    "FieldBit",
    "LinearField",
    "linear_field",
    "plan_bitfield_edit",
    "probe_field_bits",
)

MAX_PROBE_LENGTH = 16
"""Longest instruction (in bytes) whose bits are probed: 128 probes at most."""

MAX_ENUMERATION_BITS = 12
"""Most field bits searched exhaustively (4096 probes) when the field is not linear."""

MAX_NONLINEAR_BITS = 4
"""Most non-linear field bits whose combinations are tried around a linear field."""

Probe = Callable[[bytes], Optional[int]]
"""``probe(candidate)`` is the constant's value in ``candidate``, or None if anything else changed."""


@dataclass(frozen=True)
class FieldBit:
    """Bit ``bit`` of the instruction (``bit // 8`` is the byte, ``bit % 8`` the bit in it)."""

    bit: int
    weight: int
    """``value(bit set) - value(bit clear)``, as a signed number modulo the value width."""


@dataclass(frozen=True)
class LinearField:
    """``value = bias + scale * field`` over the bits in ``bits``, ``bits[k]`` weighing ``2**k``."""

    scale: int
    bits: tuple[Optional[int], ...]
    """Instruction bit of each power of two (None where no bit has that weight)."""
    signed: bool
    """True when the top bit has a negative weight (a two's complement field)."""
    others: tuple[int, ...]
    """Field bits that are not part of the linear field."""


def _bit(data: bytes, bit: int) -> int:
    return (data[bit // 8] >> (bit % 8)) & 1


def _with_bits(data: bytes, values: dict[int, int]) -> bytes:
    result = bytearray(data)
    for bit, value in values.items():
        if value:
            result[bit // 8] |= 1 << (bit % 8)
        else:
            result[bit // 8] &= ~(1 << (bit % 8)) & 0xFF
    return bytes(result)


def _signed(value: int, modulus: int) -> int:
    value %= modulus
    return value - modulus if value >= modulus // 2 else value


def _instruction(instruction: bytes) -> bytes:
    reader = ByteReader(instruction)
    if reader.size == 0:
        raise ParseError("the instruction is empty")
    return reader.read_bytes(reader.size)


def _value_bits(value_bits: int) -> int:
    if isinstance(value_bits, bool) or not isinstance(value_bits, int) or value_bits not in (8, 16, 32, 64):
        raise ParseError(f"the value width must be 8, 16, 32 or 64 bits, not {value_bits!r}")
    return value_bits


def _call(probe: Probe, candidate: bytes) -> Optional[int]:
    try:
        result = probe(candidate)
    except ParseError:
        return None
    return result if isinstance(result, int) and not isinstance(result, bool) else None


def probe_field_bits(instruction: bytes, old_value: int, probe: Probe, *, value_bits: int = 64) -> tuple[FieldBit, ...]:
    """Every bit whose flip changes only the constant, with its weight.

    Instructions longer than :data:`MAX_PROBE_LENGTH` give no bits.
    """
    data = _instruction(instruction)
    modulus = 1 << _value_bits(value_bits)
    if len(data) > MAX_PROBE_LENGTH:
        return ()
    old = old_value % modulus
    found = []
    for bit in range(8 * len(data)):
        was_set = _bit(data, bit)
        value = _call(probe, _with_bits(data, {bit: 1 - was_set}))
        if value is None:
            continue
        delta = (value - old) % modulus
        if delta == 0:
            continue
        found.append(FieldBit(bit, _signed(-delta if was_set else delta, modulus)))
    return tuple(found)


def linear_field(bits: tuple[FieldBit, ...]) -> Optional[LinearField]:
    """The linear field the weights describe, or None when no bit has a power-of-two weight."""
    if not bits:
        return None
    scale = min(abs(item.weight) for item in bits)
    powers: dict[int, FieldBit] = {}
    others = []
    for item in bits:
        magnitude = abs(item.weight)
        ratio, rest = divmod(magnitude, scale)
        if rest or ratio & (ratio - 1) or ratio.bit_length() - 1 in powers:
            others.append(item.bit)
            continue
        powers[ratio.bit_length() - 1] = item
    top = max(powers)
    for power, item in sorted(powers.items()):
        if item.weight < 0 and power != top:
            others.append(item.bit)
            del powers[power]
    if not powers:
        return None
    top = max(powers)
    signed = powers[top].weight < 0
    layout = tuple(powers[power].bit if power in powers else None for power in range(top + 1))
    return LinearField(scale, layout, signed, tuple(sorted(others)))


def _solve(field: LinearField, base: bytes, base_value: int, new_value: int, modulus: int) -> Optional[bytes]:
    """``base`` with the linear field rewritten so that the constant becomes ``new_value``."""
    width = len(field.bits)
    current = sum(_bit(base, bit) << power for power, bit in enumerate(field.bits) if bit is not None)
    if field.signed and current >> (width - 1):
        current -= 1 << width
    bias = (base_value - field.scale * current) % modulus
    target = (new_value - bias) % modulus
    low, high = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if field.signed else (0, (1 << width) - 1)
    for distance in (target, target - modulus):
        quotient, rest = divmod(distance, field.scale)
        if rest or not low <= quotient <= high:
            continue
        pattern = quotient & ((1 << width) - 1)
        if any(pattern >> power & 1 for power, bit in enumerate(field.bits) if bit is None):
            continue
        return _with_bits(base, {bit: pattern >> power & 1 for power, bit in enumerate(field.bits) if bit is not None})
    return None


def plan_bitfield_edit(
    instruction: bytes, old_value: int, new_value: int, probe: Probe, *, value_bits: int = 64
) -> tuple[bytes, ...]:
    """Encodings of ``instruction`` whose constant is ``new_value``, best first (see the module docs).

    ``old_value`` is the constant's current value and ``value_bits`` the width in which
    values compare (``0xfffffff0`` and ``-0x10`` are the same 32-bit value).  The result is
    empty when no bit field holding the constant is found or the new value does not fit it.
    """
    data = _instruction(instruction)
    bits = _value_bits(value_bits)
    modulus = 1 << bits
    for name, number in (("old_value", old_value), ("new_value", new_value)):
        if isinstance(number, bool) or not isinstance(number, int):
            raise TypeError(f"{name} must be an int, not {type(number).__name__}")
    if not -(1 << (bits - 1)) <= new_value < modulus:
        return ()
    target = new_value % modulus
    field_bits = probe_field_bits(data, old_value, probe, value_bits=bits)
    if not field_bits:
        return ()
    found: list[bytes] = []

    def accept(candidate: Optional[bytes]) -> None:
        if candidate is None or candidate == data or candidate in found:
            return
        value = _call(probe, candidate)
        if value is not None and value % modulus == target:
            found.append(candidate)

    field = linear_field(field_bits)
    if field is not None:
        accept(_solve(field, data, old_value, target, modulus))
        others = field.others
        if not found and 0 < len(others) <= MAX_NONLINEAR_BITS:
            current = tuple(_bit(data, bit) for bit in others)
            for combo in product((0, 1), repeat=len(others)):
                if combo == current:
                    continue
                base = _with_bits(data, dict(zip(others, combo)))
                base_value = _call(probe, base)
                if base_value is None:
                    continue
                # The other bits may change the weights (a shift or rotation): learn them again.
                local = linear_field(probe_field_bits(base, base_value, probe, value_bits=bits))
                if local is not None:
                    accept(_solve(local, base, base_value, target, modulus))
                if found:
                    break
    if not found and (field is None or field.others) and len(field_bits) <= MAX_ENUMERATION_BITS:
        positions = [item.bit for item in field_bits]
        candidates = sorted(
            product((0, 1), repeat=len(positions)),
            key=lambda combo: sum(value != _bit(data, bit) for bit, value in zip(positions, combo)),
        )
        for combo in candidates:
            accept(_with_bits(data, dict(zip(positions, combo))))
            if len(found) >= 4:
                break
    return tuple(found)
