"""Immediate encoding, field search, in-place patching, NOP padding and edit validation.

Known-answer vectors:

* x86 encodings are taken from the opcode tables of the Intel 64 and IA-32
  Architectures Software Developer's Manual, Volume 2 (for example ``B8+rd id`` for
  ``MOV r32, imm32``, ``83 /0 ib`` for ``ADD r/m32, imm8`` and ``C2 iw`` for ``RET imm16``).
* Byte-order vectors are the ``int.to_bytes`` / ``int.from_bytes`` examples of the
  Python standard library documentation.
* NOP encodings are those named in each architecture manual (see ``NOP_VECTORS``).
"""

from __future__ import annotations

import pytest

from quick_actions.core.errors import EncodingError, ParseError, QuickActionsError, UnsupportedArchitectureError
from quick_actions.core.immediate import (
    MAX_INSTRUCTION_LENGTH,
    MAX_PAD_LENGTH,
    NOP_ENCODINGS,
    VALID_WIDTHS,
    ImmediateField,
    changed_span,
    decode_immediate,
    encode_immediate,
    encodes_value,
    field_pattern,
    find_immediate_fields,
    fits_immediate,
    immediate_range,
    nop_encoding,
    nop_pad,
    patch_immediate,
    plan_immediate_edit,
    validate_edit,
)

# ------------------------------------------------------------------ encoding

ENCODE_VECTORS = [
    # width 1
    (0, 1, "00"),
    (0x7F, 1, "7f"),
    (0x80, 1, "80"),
    (0xFF, 1, "ff"),
    (-1, 1, "ff"),
    (-128, 1, "80"),
    # width 2
    (0x1234, 2, "3412"),
    (0xFFFF, 2, "ffff"),
    (-2, 2, "feff"),
    (-0x8000, 2, "0080"),
    # width 4: MOV EAX, 12345678H is B8 78 56 34 12 (Intel SDM)
    (0x12345678, 4, "78563412"),
    (0xFFFFFFFF, 4, "ffffffff"),
    (-1, 4, "ffffffff"),
    (-(2**31), 4, "00000080"),
    # width 8: MOV RAX, imm64 stores the immediate little-endian
    (0x1122334455667788, 8, "8877665544332211"),
    (2**64 - 1, 8, "ffffffffffffffff"),
    (-1, 8, "ffffffffffffffff"),
    (-(2**63), 8, "0000000000000080"),
]


@pytest.mark.parametrize("value, width, expected", ENCODE_VECTORS)
def test_encode_immediate_known_answers(value, width, expected):
    assert encode_immediate(value, width) == bytes.fromhex(expected)
    assert encode_immediate(value, width, byteorder="little") == bytes.fromhex(expected)
    assert encode_immediate(value, width, byteorder="big") == bytes.fromhex(expected)[::-1]


def test_python_documentation_byte_order_vectors():
    # (1024).to_bytes(2, byteorder='big') == b'\x04\x00'
    assert encode_immediate(1024, 2, byteorder="big") == b"\x04\x00"
    # int.from_bytes(b'\x00\x10', byteorder='big') == 16; ... 'little' == 4096
    assert decode_immediate(b"\x00\x10", byteorder="big") == 16
    assert decode_immediate(b"\x00\x10", byteorder="little") == 4096
    # int.from_bytes(b'\xfc\x00', byteorder='big', signed=True) == -1024
    assert decode_immediate(b"\xfc\x00", byteorder="big", signed=True) == -1024
    assert encode_immediate(-1024, 2, byteorder="big") == b"\xfc\x00"


@pytest.mark.parametrize("width", VALID_WIDTHS)
def test_ranges_cover_signed_and_unsigned_values(width):
    low, high = immediate_range(width)
    bits = 8 * width
    assert (low, high) == (-(2 ** (bits - 1)), 2**bits - 1)
    assert encode_immediate(low, width) == bytes(width - 1) + b"\x80"
    assert encode_immediate(high, width) == b"\xff" * width
    for value in (low - 1, high + 1):
        assert not fits_immediate(value, width)
        with pytest.raises(EncodingError):
            encode_immediate(value, width)
    assert fits_immediate(low, width) and fits_immediate(high, width) and fits_immediate(0, width)


@pytest.mark.parametrize("width", [0, 3, 5, 6, 7, 9, 16, -1, True, 2.0, "4", None])
def test_invalid_widths(width):
    with pytest.raises(EncodingError):
        encode_immediate(1, width)
    with pytest.raises(EncodingError):
        immediate_range(width)


@pytest.mark.parametrize("value", [1.5, "1", None, True, b"\x01"])
def test_invalid_values(value):
    with pytest.raises(TypeError):
        encode_immediate(value, 4)


@pytest.mark.parametrize("byteorder", ["middle", "LITTLE", None, b"little", 0])
def test_invalid_byte_orders(byteorder):
    with pytest.raises(EncodingError):
        encode_immediate(1, 4, byteorder=byteorder)
    with pytest.raises(ParseError):
        decode_immediate(b"\x01\x00\x00\x00", byteorder=byteorder)


@pytest.mark.parametrize("width", VALID_WIDTHS)
def test_encode_decode_round_trip(width):
    low, high = immediate_range(width)
    for value in (low, -1, 0, 1, 0x5A, high // 2, high):
        raw = encode_immediate(value, width)
        assert len(raw) == width
        if value >= 0:
            assert decode_immediate(raw) == value
        else:
            assert decode_immediate(raw, signed=True) == value
        assert decode_immediate(raw) == value % (1 << (8 * width))
        assert decode_immediate(encode_immediate(value, width, byteorder="big"), byteorder="big") == value % (1 << (8 * width))


@pytest.mark.parametrize("length", [0, 3, 5, 6, 7, 9, 16])
def test_decode_rejects_other_lengths(length):
    with pytest.raises(ParseError):
        decode_immediate(bytes(length))


def test_decode_accepts_bytes_like_objects():
    assert decode_immediate(bytearray(b"\x34\x12")) == 0x1234
    assert decode_immediate(memoryview(b"\xff\xff"), signed=True) == -1
    with pytest.raises(ParseError):
        decode_immediate("1234")
    with pytest.raises(ParseError):
        decode_immediate(None)


# ------------------------------------------------------------ field encodings


@pytest.mark.parametrize("value", [0xF0, -0x10, 0xFFF0, 0xFFFFFFF0, 0xFFFFFFFFFFFFFFF0])
def test_a_negative_byte_field_encodes_its_extensions(value):
    assert encodes_value(b"\xf0", value)


@pytest.mark.parametrize("value", [0x10, 0xF0F0, -0xF0, 0xFFFFFFF1, 0x1F0])
def test_a_negative_byte_field_rejects_other_values(value):
    assert not encodes_value(b"\xf0", value)


def test_a_positive_field_only_encodes_itself():
    assert encodes_value(b"\x10", 0x10)
    assert not encodes_value(b"\x10", 0xFFFFFF10)
    assert not encodes_value(b"\x10", -0xF0)


def test_wide_fields_only_extend_to_wider_sizes():
    raw = bytes.fromhex("f0ffffff")
    assert encodes_value(raw, 0xFFFFFFF0)
    assert encodes_value(raw, -16)
    assert encodes_value(raw, 0xFFFFFFFFFFFFFFF0)
    assert not encodes_value(raw, 0xFFF0)
    assert encodes_value(bytes.fromhex("ffffffff"), -1, byteorder="big")


def test_encodes_value_checks_its_inputs():
    with pytest.raises(ParseError):
        encodes_value(b"\x01\x02\x03", 1)
    with pytest.raises(TypeError):
        encodes_value(b"\x01", "1")


FIELD_PATTERNS = [
    (0x10, 1, 0x10),
    (0x80, 1, 0x80),
    (0xFF, 1, 0xFF),
    (-1, 1, 0xFF),
    (-128, 1, 0x80),
    (0xFF80, 1, 0x80),
    (0xFFFFFF80, 1, 0x80),
    (0xFFFFFFFFFFFFFF80, 1, 0x80),
    (0x100, 1, None),
    (-129, 1, None),
    (0xFFFFFF7F, 1, None),
    (0x7FFF, 2, 0x7FFF),
    (0xFFFF8000, 2, 0x8000),
    (0x10000, 2, None),
    (0x80000000, 4, 0x80000000),
    (0xFFFFFFFF80000000, 4, 0x80000000),
    (0x100000000, 4, None),
    (2**64 - 1, 8, 2**64 - 1),
    (-(2**63), 8, 2**63),
    (2**64, 8, None),
]


@pytest.mark.parametrize("value, width, expected", FIELD_PATTERNS)
def test_field_pattern(value, width, expected):
    assert field_pattern(value, width) == expected
    if expected is not None:
        assert encodes_value(encode_immediate(expected, width), value)


def test_field_pattern_checks_its_inputs():
    with pytest.raises(EncodingError):
        field_pattern(1, 3)
    with pytest.raises(TypeError):
        field_pattern(None, 1)


# ------------------------------------------------------------- field search

X86_VECTORS = [
    # (instruction, encoding, immediate as displayed, offset, width)
    ("mov eax, 0x12345678", "b878563412", 0x12345678, 1, 4),
    ("add esp, 0x10", "83c410", 0x10, 2, 1),
    ("sub rsp, 0x28", "4883ec28", 0x28, 3, 1),
    ("add eax, 0x1000", "0500100000", 0x1000, 1, 4),
    ("add esp, 0x1000", "81c400100000", 0x1000, 2, 4),
    ("mov ax, 0x1234", "66b83412", 0x1234, 2, 2),
    ("ret 0x8", "c20800", 0x8, 1, 2),
    ("enter 0x10, 0x0", "c8100000", 0x10, 1, 2),
    ("mov rax, 0x1122334455667788", "48b88877665544332211", 0x1122334455667788, 2, 8),
    ("push -0x1 (as 32 bits)", "6aff", 0xFFFFFFFF, 1, 1),
    ("push -0x1 (as 64 bits)", "6aff", 0xFFFFFFFFFFFFFFFF, 1, 1),
    ("push -0x1 (signed)", "6aff", -1, 1, 1),
    ("mov dword [rbp-0x8], 0x10", "c745f810000000", 0x10, 3, 4),
    ("mov dword [rbp-0x8] (displacement)", "c745f810000000", -8, 2, 1),
    ("mov byte [rax], 0x41", "c60041", 0x41, 2, 1),
]


@pytest.mark.parametrize(
    "encoding, value, offset, width",
    [vector[1:] for vector in X86_VECTORS],
    ids=[vector[0] for vector in X86_VECTORS],
)
def test_the_best_field_is_the_real_immediate(encoding, value, offset, width):
    instruction = bytes.fromhex(encoding)
    fields = find_immediate_fields(instruction, value)
    assert fields, "the immediate was not found"
    assert fields[0] == ImmediateField(offset, width, "little")
    assert encodes_value(instruction[offset : offset + width], value)


def test_big_endian_mips_immediate():
    # addiu $v0, $zero, 0x1234 is 0x24021234 (MIPS32 Vol. II: opcode 001001, rs 0, rt 2)
    instruction = bytes.fromhex("24021234")
    assert find_immediate_fields(instruction, 0x1234, byteorder="big")[0] == ImmediateField(2, 2, "big")
    assert find_immediate_fields(instruction, 0x1234) == ()  # read little-endian the bytes are 0x3412
    assert find_immediate_fields(instruction, 0x3412) == (ImmediateField(2, 2, "little"),)


def test_fields_are_ordered_by_end_then_width():
    fields = find_immediate_fields(bytes.fromhex("b800000000"), 0)
    assert fields[0] == ImmediateField(1, 4)
    keys = [(-field.end, -field.width, -field.offset) for field in fields]
    assert keys == sorted(keys)
    assert {(field.offset, field.width) for field in fields} == {
        (1, 4), (1, 2), (2, 2), (3, 2), (1, 1), (2, 1), (3, 1), (4, 1),
    }  # fmt: skip


def test_values_that_are_not_stored_find_nothing():
    assert find_immediate_fields(bytes.fromhex("83c410"), 0x20) == ()
    # A call stores a displacement, not the target address.
    assert find_immediate_fields(bytes.fromhex("e8e0ffffff"), 0x401000) == ()


def test_field_search_limits():
    assert find_immediate_fields(b"\x10", 0x10) == (ImmediateField(0, 1),)
    assert len(find_immediate_fields(b"\x00" * MAX_INSTRUCTION_LENGTH, 0)) > 0
    with pytest.raises(ParseError):
        find_immediate_fields(b"", 0)
    with pytest.raises(ParseError):
        find_immediate_fields(b"\x00" * (MAX_INSTRUCTION_LENGTH + 1), 0)
    with pytest.raises(ParseError):
        find_immediate_fields("b810", 0x10)
    with pytest.raises(ParseError):
        find_immediate_fields(b"\x10", 0x10, byteorder="native")
    with pytest.raises(TypeError):
        find_immediate_fields(b"\x10", "0x10")


def test_field_end():
    assert ImmediateField(3, 4).end == 7


# ----------------------------------------------------------------- patching


def test_patch_immediate():
    instruction = bytes.fromhex("b810000000")
    assert patch_immediate(instruction, ImmediateField(1, 4), 0x12345678) == bytes.fromhex("b878563412")
    assert patch_immediate(instruction, ImmediateField(1, 4), -1) == bytes.fromhex("b8ffffffff")
    assert patch_immediate(bytes.fromhex("83c410"), ImmediateField(2, 1), 0xFFFFFFF0) == bytes.fromhex("83c4f0")
    assert patch_immediate(bytes.fromhex("24021234"), ImmediateField(2, 2, "big"), 0xBEEF) == bytes.fromhex("2402beef")


def test_patch_immediate_rejects_bad_fields_and_values():
    instruction = bytes.fromhex("83c410")
    with pytest.raises(EncodingError):
        patch_immediate(instruction, ImmediateField(2, 2), 1)
    with pytest.raises(EncodingError):
        patch_immediate(instruction, ImmediateField(-1, 1), 1)
    with pytest.raises(EncodingError):
        patch_immediate(instruction, ImmediateField(0, 3), 1)
    with pytest.raises(EncodingError):
        patch_immediate(instruction, ImmediateField(2, 1), 0x100)
    with pytest.raises(EncodingError):
        patch_immediate(instruction, ImmediateField(2, 1, "middle"), 1)
    with pytest.raises(TypeError):
        patch_immediate(instruction, (2, 1), 1)
    with pytest.raises(TypeError):
        patch_immediate(instruction, ImmediateField("2", 1), 1)
    with pytest.raises(ParseError):
        patch_immediate(b"", ImmediateField(0, 1), 1)


def test_plan_immediate_edit_prefers_the_real_field():
    plans = plan_immediate_edit(bytes.fromhex("b810000000"), 0x10, 0x20)
    assert plans[0] == bytes.fromhex("b820000000")
    assert len(set(plans)) == len(plans)
    assert all(len(plan) == 5 and plan != bytes.fromhex("b810000000") for plan in plans)


def test_plan_immediate_edit_skips_fields_too_narrow_for_the_new_value():
    plans = plan_immediate_edit(bytes.fromhex("c745f810000000"), 0x10, 0x12345678)
    assert plans == (bytes.fromhex("c745f878563412"),)
    assert plan_immediate_edit(bytes.fromhex("83c410"), 0x10, 0x1000) == ()


def test_plan_immediate_edit_round_trip_through_find():
    for new_value in (0, 1, 0x7F, -1, -0x80, 0xFFFFFF80):
        plans = plan_immediate_edit(bytes.fromhex("83c410"), 0x10, new_value)
        assert plans and find_immediate_fields(plans[0], new_value)


def test_plan_immediate_edit_without_a_matching_field():
    assert plan_immediate_edit(bytes.fromhex("e8e0ffffff"), 0x401000, 0x402000) == ()
    assert plan_immediate_edit(bytes.fromhex("90"), 0x10, 0x20) == ()


def test_plan_immediate_edit_big_endian():
    plans = plan_immediate_edit(bytes.fromhex("24021234"), 0x1234, 0x10, byteorder="big")
    assert plans[0] == bytes.fromhex("24020010")


def test_plan_immediate_edit_checks_its_inputs():
    with pytest.raises(TypeError):
        plan_immediate_edit(bytes.fromhex("83c410"), 0x10, None)
    with pytest.raises(ParseError):
        plan_immediate_edit(b"", 0, 1)


# ------------------------------------------------------------------ NOP pads

NOP_VECTORS = [
    # (architecture, unit; manual)
    ("x86", "90"),  # Intel SDM Vol. 2B, NOP: 90
    ("x86_16", "90"),
    ("x86_64", "90"),
    ("aarch64", "1f2003d5"),  # Arm ARM DDI 0487, NOP: 0xD503201F
    ("armv7", "00f020e3"),  # Arm ARM DDI 0406C A8.8.119, NOP A1: 0xE320F000
    ("thumb2", "00bf"),  # Arm ARM DDI 0406C A8.8.119, NOP T1: 0xBF00
    ("armv7eb", "e320f000"),  # the same A1 encoding, stored big-endian
    ("thumb2eb", "bf00"),  # the same T1 encoding, stored big-endian
    ("mips32", "00000000"),  # MIPS32 Vol. II: NOP is SLL r0, r0, 0
    ("mipsel32", "00000000"),
    ("mips64", "00000000"),
    ("mipsel64", "00000000"),
    ("ppc", "60000000"),  # Power ISA Book I: nop is ori 0,0,0 = 0x60000000
    ("ppc64", "60000000"),
    ("ppc_le", "00000060"),
    ("ppc64_le", "00000060"),
    ("rv32gc", "13000000"),  # RISC-V Unprivileged ISA: NOP is ADDI x0, x0, 0 = 0x00000013
    ("rv64gc", "13000000"),
]


@pytest.mark.parametrize("arch, unit", NOP_VECTORS)
def test_nop_units(arch, unit):
    raw = bytes.fromhex(unit)
    assert nop_encoding(arch).unit == raw
    if nop_encoding(arch).multibyte:
        return  # see test_x86_fills_gaps_with_the_fewest_multi_byte_nops
    assert nop_pad(len(raw) * 3, 0, arch) == raw * 3
    assert nop_pad(len(raw) * 3 + 8, 8, arch) == raw * 3


# Intel SDM Vol. 2B, NOP, Table 4-12 "Recommended Multi-Byte Sequence of NOP Instruction".
INTEL_MULTIBYTE_NOPS = [
    "90",
    "66 90",
    "0f 1f 00",
    "0f 1f 40 00",
    "0f 1f 44 00 00",
    "66 0f 1f 44 00 00",
    "0f 1f 80 00 00 00 00",
    "0f 1f 84 00 00 00 00 00",
    "66 0f 1f 84 00 00 00 00 00",
]


@pytest.mark.parametrize("length", range(1, 10))
def test_x86_fills_gaps_with_the_fewest_multi_byte_nops(length):
    expected = bytes.fromhex(INTEL_MULTIBYTE_NOPS[length - 1])
    assert nop_pad(length, 0, "x86") == expected
    assert nop_pad(length + 5, 5, "x86_64") == expected
    assert nop_encoding("x86_64").multibyte[length - 1] == expected


def test_x86_gaps_longer_than_nine_bytes_use_nine_byte_nops_first():
    nine = bytes.fromhex(INTEL_MULTIBYTE_NOPS[8])
    assert nop_pad(15, 0, "x86_64") == nine + bytes.fromhex(INTEL_MULTIBYTE_NOPS[5])
    assert nop_pad(18, 0, "x86") == nine * 2
    assert nop_pad(5, 2, "x86") == bytes.fromhex("0f1f00")


def test_x86_16_keeps_one_byte_nops():
    # 16-bit addressing has no SIB byte, so the multi-byte sequences would decode differently.
    assert nop_pad(5, 0, "x86_16") == b"\x90" * 5
    assert not nop_encoding("x86_16").multibyte


ALIASES = [
    ("X86_64", "x86_64"),
    ("amd64", "x86_64"),
    ("x64", "x86_64"),
    ("x86-64", "x86_64"),
    ("i386", "x86"),
    ("i686", "x86"),
    ("arm64", "aarch64"),
    (" ARMv7 ", "armv7"),
]


@pytest.mark.parametrize("alias, canonical", ALIASES)
def test_architecture_aliases(alias, canonical):
    assert nop_encoding(alias) == NOP_ENCODINGS[canonical]


def test_equal_lengths_need_no_padding_for_any_architecture():
    assert nop_pad(4, 4, "x86") == b""
    assert nop_pad(4, 4, "some-unknown-arch") == b""
    assert nop_pad(0, 0, "x86") == b""


def test_riscv_fills_two_byte_remainders_with_c_nop():
    # RISC-V C extension: C.NOP is 0x0001
    assert nop_pad(6, 0, "rv64gc") == bytes.fromhex("13000000") + bytes.fromhex("0100")
    assert nop_pad(2, 0, "rv32gc") == bytes.fromhex("0100")
    with pytest.raises(EncodingError):
        nop_pad(3, 0, "rv64gc")


def test_gaps_that_are_not_a_multiple_of_the_nop_size():
    with pytest.raises(EncodingError) as info:
        nop_pad(5, 2, "aarch64")
    assert not isinstance(info.value, UnsupportedArchitectureError)
    with pytest.raises(EncodingError):
        nop_pad(3, 0, "thumb2")


def test_nop_pad_rejects_growth_and_bad_lengths():
    with pytest.raises(EncodingError):
        nop_pad(2, 5, "x86")
    with pytest.raises(EncodingError):
        nop_pad(-1, 0, "x86")
    with pytest.raises(EncodingError):
        nop_pad(5, -1, "x86")
    with pytest.raises(TypeError):
        nop_pad(5.0, 2, "x86")
    with pytest.raises(TypeError):
        nop_pad(5, True, "x86")
    with pytest.raises(EncodingError):
        nop_pad(MAX_PAD_LENGTH + 1, 0, "x86")
    assert len(nop_pad(MAX_PAD_LENGTH, 0, "x86")) == MAX_PAD_LENGTH


@pytest.mark.parametrize("arch", ["", "z80", "armv7be", "mips", None, 64, b"x86"])
def test_unknown_architectures(arch):
    with pytest.raises(UnsupportedArchitectureError):
        nop_pad(4, 0, arch)
    with pytest.raises(UnsupportedArchitectureError):
        nop_encoding(arch)


def test_unsupported_architecture_is_an_encoding_error():
    assert issubclass(UnsupportedArchitectureError, EncodingError)
    assert issubclass(EncodingError, QuickActionsError) and issubclass(EncodingError, ValueError)


def test_nop_units_decode_as_nops_in_the_fake_architectures(bn):
    for arch, name in ((bn.x86_64_arch(), "x86_64"), (bn.aarch64_arch(), "aarch64"), (bn.mips32_arch(), "mips32")):
        tokens, length = arch.get_instruction_text(nop_encoding(name).unit, 0)
        assert [token.text for token in tokens] == ["nop"] and length == len(nop_encoding(name).unit)


def test_nop_table_is_read_only_and_documented():
    with pytest.raises(TypeError):
        NOP_ENCODINGS["x86"] = None  # type: ignore[index]
    assert all(encoding.reference for encoding in NOP_ENCODINGS.values())


# ------------------------------------------------------------------ editing


def test_validate_edit():
    assert validate_edit(b"\x83\xc4\x10", b"\x83\xc4\x20") is True
    assert validate_edit(bytearray(b"\x90"), memoryview(b"\xcc")) is True
    assert validate_edit(b"\x90", b"\x90") is True
    assert validate_edit(b"\x83\xc4\x10", b"\x83\xc4") is False
    assert validate_edit(b"\x90", b"\x90\x90") is False
    assert validate_edit(b"", b"") is False
    assert validate_edit("abc", b"abc") is False
    assert validate_edit(b"abc", None) is False
    assert validate_edit([1, 2], [1, 2]) is False


def test_validate_edit_with_a_released_memoryview():
    view = memoryview(b"\x90")
    view.release()
    assert validate_edit(view, b"\x90") is False


# ------------------------------------------------------------- changed bytes


@pytest.mark.parametrize(
    "old, new, span",
    [
        ("c745f810000000", "c745f810000000", None),
        ("c745f810000000", "c745f820000000", (3, 1)),
        ("b801000000", "b878563412", (1, 4)),
        ("b801000000", "b901000001", (0, 5)),
        ("90", "c3", (0, 1)),
    ],
)
def test_changed_span_covers_every_difference(old, new, span):
    assert changed_span(bytes.fromhex(old), bytes.fromhex(new)) == span


@pytest.mark.parametrize("old, new", [(b"", b""), (b"\x90", b"\x90\x90"), (b"\x90", "x")])
def test_changed_span_needs_equally_long_bytes(old, new):
    with pytest.raises(EncodingError):
        changed_span(old, new)
