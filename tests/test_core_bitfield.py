"""The bit-probing planner against reference decoders of real encodings.

Each decoder below implements one real instruction format from its architecture manual
and plays the role of the disassembler: it returns the constant when only the constant
differs from the original instruction, and None otherwise.
"""

from __future__ import annotations

import random

import pytest

from quick_actions.core.bitfield import (
    MAX_ENUMERATION_BITS,
    MAX_PROBE_LENGTH,
    FieldBit,
    linear_field,
    plan_bitfield_edit,
    probe_field_bits,
)
from quick_actions.core.errors import ParseError

M32 = 0xFFFFFFFF
M64 = 2**64 - 1


def word(value: int) -> bytes:
    return (value & M32).to_bytes(4, "little")


# Arm ARM DDI 0487, MOVZ (32-bit): 0x52800000 | hw << 21 | imm16 << 5 | Rd
def movz(imm: int, rd: int = 0) -> bytes:
    return word(0x52800000 | (imm << 5) | rd)


def movz_probe(rd: int = 0):
    def probe(data: bytes):
        w = int.from_bytes(data, "little")
        if w & 0xFFE0001F != 0x52800000 | rd:
            return None
        return (w >> 5) & 0xFFFF

    return probe


# Arm ARM DDI 0487, ADD (immediate, 32-bit): 0x11000000 | sh << 22 | imm12 << 10 | Rn << 5 | Rd
def add_imm(imm12: int, shift: int = 0) -> bytes:
    return word(0x11000000 | (shift << 22) | (imm12 << 10) | (1 << 5))


def add_probe(data: bytes):
    w = int.from_bytes(data, "little")
    if w & 0xFF8003FF != 0x11000000 | (1 << 5):
        return None
    imm = (w >> 10) & 0xFFF
    return imm << 12 if w >> 22 & 1 else imm


# Arm ARM DDI 0487, B: 0x14000000 | imm26, target = pc + sext(imm26) * 4
def branch(pc: int, target: int) -> bytes:
    return word(0x14000000 | (((target - pc) >> 2) & 0x3FFFFFF))


def branch_probe(pc: int):
    def probe(data: bytes):
        w = int.from_bytes(data, "little")
        if w >> 26 != 0x05:
            return None
        offset = w & 0x3FFFFFF
        offset -= (1 << 26) if offset >> 25 else 0
        return (pc + 4 * offset) & M64

    return probe


# RISC-V Unprivileged ISA, SW (S-type): imm[11:5] at 31..25, imm[4:0] at 11..7
def sw(imm: int) -> bytes:
    imm &= 0xFFF
    return word(((imm >> 5) << 25) | (2 << 20) | (1 << 15) | (2 << 12) | ((imm & 31) << 7) | 0x23)


def sw_probe(data: bytes):
    w = int.from_bytes(data, "little")
    if w & 0x01FFF07F != (2 << 20) | (1 << 15) | (2 << 12) | 0x23:
        return None
    imm = ((w >> 25) << 5) | ((w >> 7) & 31)
    return (imm - 4096 if imm & 0x800 else imm) & M32


# Arm ARM DDI 0406C, MOV (immediate) A1: 0xE3A00000 | rotate << 8 | imm8, value = imm8 ROR (2 * rotate)
def arm_mov(rotate: int, imm8: int) -> bytes:
    return word(0xE3A00000 | (rotate << 8) | imm8)


def arm_probe(data: bytes):
    w = int.from_bytes(data, "little")
    if w & 0xFFFFF000 != 0xE3A00000:
        return None
    amount, imm = 2 * ((w >> 8) & 15), w & 0xFF
    return ((imm >> amount) | (imm << (32 - amount))) & M32 if amount else imm


# Intel SDM, CALL rel32 (E8 cd): target = next instruction + sext(rel32)
def call(pc: int, target: int) -> bytes:
    return b"\xe8" + ((target - pc - 5) & M32).to_bytes(4, "little")


def call_probe(pc: int):
    def probe(data: bytes):
        if data[0] != 0xE8:
            return None
        return (pc + 5 + int.from_bytes(data[1:5], "little", signed=True)) & M64

    return probe


def test_aarch64_movz_imm16_is_found_and_rewritten():
    bits = probe_field_bits(movz(0x10), 0x10, movz_probe(), value_bits=32)
    assert sorted(item.bit for item in bits) == list(range(5, 21))
    assert {item.weight for item in bits} == {1 << k for k in range(16)}
    assert plan_bitfield_edit(movz(0x10), 0x10, 0x1234, movz_probe(), value_bits=32)[0] == movz(0x1234)
    assert plan_bitfield_edit(movz(0x10), 0x10, 0xFFFF, movz_probe(), value_bits=32)[0] == movz(0xFFFF)
    assert plan_bitfield_edit(movz(0x10), 0x10, 0x10000, movz_probe(), value_bits=32) == ()
    assert plan_bitfield_edit(movz(0x10), 0x10, -1, movz_probe(), value_bits=32) == ()


def test_aarch64_branch_offsets_are_scaled_and_pc_relative():
    pc = 0x10000000
    probe = branch_probe(pc)
    original = branch(pc, pc + 0x100)
    field = linear_field(probe_field_bits(original, pc + 0x100, probe))
    assert field is not None and field.scale == 4 and field.signed and len(field.bits) == 26
    for target in (pc + 0x2000, pc - 0x40, pc, pc + 4 * ((1 << 25) - 1), pc - 4 * (1 << 25)):
        (candidate, *_) = plan_bitfield_edit(original, pc + 0x100, target, probe)
        assert probe(candidate) == target and candidate == branch(pc, target)
    assert plan_bitfield_edit(original, pc + 0x100, pc + 2, probe) == ()  # not a multiple of 4
    assert plan_bitfield_edit(original, pc + 0x100, pc + 4 * (1 << 25), probe) == ()  # out of range


def test_riscv_split_store_offsets():
    assert plan_bitfield_edit(sw(8), 8, -100, sw_probe, value_bits=32)[0] == sw(-100)
    assert plan_bitfield_edit(sw(8), 8, 2047, sw_probe, value_bits=32)[0] == sw(2047)
    assert plan_bitfield_edit(sw(8), 8, 0xFFFFF800, sw_probe, value_bits=32)[0] == sw(-2048)
    assert plan_bitfield_edit(sw(8), 8, 2048, sw_probe, value_bits=32) == ()


def test_x86_call_targets_are_pc_relative():
    pc = 0x401000
    original = call(pc, 0x402000)
    (candidate, *_) = plan_bitfield_edit(original, 0x402000, 0x400000, call_probe(pc))
    assert candidate == call(pc, 0x400000)
    assert plan_bitfield_edit(original, 0x402000, pc + 5 + 2**31, call_probe(pc)) == ()


def test_shift_selectors_are_tried_around_the_linear_field():
    # ADD w0, w1, #0x10: 0x1000 needs the LSL #12 form (imm12 = 1, sh = 1).
    original = add_imm(0x10)
    (candidate, *_) = plan_bitfield_edit(original, 0x10, 0x1000, add_probe, value_bits=32)
    assert candidate == add_imm(1, shift=1)
    assert plan_bitfield_edit(original, 0x10, 0xFFF, add_probe, value_bits=32)[0] == add_imm(0xFFF)
    assert plan_bitfield_edit(original, 0x10, 0x1001, add_probe, value_bits=32) == ()


def test_arm_modified_immediates_are_searched():
    original = arm_mov(0, 0x10)
    for value in (0xFF000000, 0x3FC, 0xFF, 0x10000):
        (candidate, *_) = plan_bitfield_edit(original, 0x10, value, arm_probe, value_bits=32)
        assert arm_probe(candidate) == value
    assert plan_bitfield_edit(original, 0x10, 0x12345, arm_probe, value_bits=32) == ()


def test_a_purely_non_linear_field_is_enumerated():
    # A 4-bit field holding a value through a lookup table: no weight is a power of two.
    table = [3, 10, 17, 29, 41, 55, 60, 77, 91, 99, 105, 111, 123, 130, 141, 150]

    def probe(data: bytes):
        if data[1] != 0xAB or data[0] >> 4:
            return None
        return table[data[0] & 15]

    original = bytes([5, 0xAB])
    assert plan_bitfield_edit(original, table[5], 123, probe, value_bits=8)[0] == bytes([12, 0xAB])
    assert plan_bitfield_edit(original, table[5], 4, probe, value_bits=8) == ()


def test_nothing_is_found_without_field_bits():
    assert plan_bitfield_edit(b"\x90", 0, 1, lambda data: None) == ()
    assert plan_bitfield_edit(b"\x90", 0, 1, lambda data: 0) == ()  # flips change nothing
    assert probe_field_bits(bytes(MAX_PROBE_LENGTH + 1), 0, lambda data: 1) == ()


def test_probes_that_raise_parse_errors_or_return_junk_are_ignored():
    def probe(data: bytes):
        if data[0] & 1:
            raise ParseError("undecodable")
        return True if data[0] & 2 else "x" if data[0] & 4 else None

    assert probe_field_bits(b"\x00", 0, probe) == ()


def test_linear_field_rules():
    assert linear_field(()) is None
    field = linear_field((FieldBit(3, 1), FieldBit(4, 2), FieldBit(5, -4)))
    assert field is not None and field.bits == (3, 4, 5) and field.signed and field.others == ()
    gappy = linear_field((FieldBit(0, 2), FieldBit(1, 8)))
    assert gappy is not None and gappy.scale == 2 and gappy.bits == (0, None, 1)
    odd = linear_field((FieldBit(0, 1), FieldBit(1, 3), FieldBit(2, 1), FieldBit(3, -2), FieldBit(4, 4)))
    assert odd is not None and odd.others == (1, 2, 3) and odd.bits == (0, None, 4)


def test_a_field_with_a_missing_weight_only_reaches_representable_values():
    # Bits weighing 2 and 8: only 0, 2, 8 and 10 can be encoded (plus the bias).
    def probe(data: bytes):
        if data[0] & ~0b11 & 0xFF:
            return None
        return 2 * (data[0] & 1) + 8 * (data[0] >> 1 & 1)

    assert plan_bitfield_edit(b"\x00", 0, 10, probe, value_bits=8)[0] == b"\x03"
    assert plan_bitfield_edit(b"\x00", 0, 4, probe, value_bits=8) == ()


def test_input_checks():
    with pytest.raises(ParseError):
        plan_bitfield_edit(b"", 0, 1, movz_probe())
    with pytest.raises(ParseError):
        plan_bitfield_edit("90", 0, 1, movz_probe())
    with pytest.raises(ParseError):
        plan_bitfield_edit(b"\x90", 0, 1, movz_probe(), value_bits=12)
    with pytest.raises(ParseError):
        probe_field_bits(b"\x90", 0, movz_probe(), value_bits=True)
    with pytest.raises(TypeError):
        plan_bitfield_edit(b"\x90", 0, 1.0, movz_probe())
    with pytest.raises(TypeError):
        plan_bitfield_edit(b"\x90", None, 1, movz_probe())
    assert plan_bitfield_edit(movz(1), 1, 2**32, movz_probe(), value_bits=32) == ()  # outside the width
    assert plan_bitfield_edit(movz(1), 1, -(2**31) - 1, movz_probe(), value_bits=32) == ()


def test_enumeration_is_bounded():
    calls = []

    def probe(data: bytes):
        calls.append(data)
        return None if data[2] else int.from_bytes(data[:2], "little") * 7 % 65521

    plan_bitfield_edit(b"\x01\x00\x00", 7, 5, probe, value_bits=16)
    assert len(calls) <= 24 + 2 ** min(16, MAX_ENUMERATION_BITS) + 16


def test_fuzz_movz_round_trips():
    r = random.Random(7)
    for _ in range(200):
        old, new, rd = r.randrange(1 << 16), r.randrange(1 << 16), r.randrange(31)
        result = plan_bitfield_edit(movz(old, rd), old, new, movz_probe(rd), value_bits=32)
        if new == old:
            assert result == ()
        else:
            assert result[0] == movz(new, rd)
