"""The display cycle: order, wrap-around, skipping, rendering and the Binary Ninja name mapping."""

from __future__ import annotations

import itertools

import pytest

from quick_actions.core.display_cycle import (
    ALL_DISPLAYS,
    BN_DEFAULT_DISPLAY_TYPE_NAME,
    BN_DISPLAY_TYPE_NAMES,
    DEFAULT_DISPLAY,
    DISPLAY_LABELS,
    DISPLAY_ORDER,
    MAX_DISPLAY_ORDER_ENTRIES,
    bn_display_type_name,
    char_bytes,
    cycle_display,
    describe_display,
    display_applies,
    display_from_bn_name,
    next_display,
    normalize_display,
    parse_display_order,
    plan_display_step,
    prev_display,
    render_display,
)
from quick_actions.core.errors import ParseError, QuickActionsError

SPEC_ORDER = [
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
]


def test_order_is_the_specified_cycle():
    assert list(DISPLAY_ORDER) == SPEC_ORDER
    assert isinstance(DISPLAY_ORDER, tuple)  # immutable: no global mutable state
    assert len(set(DISPLAY_ORDER)) == len(DISPLAY_ORDER)
    assert set(DISPLAY_ORDER) < set(ALL_DISPLAYS)
    assert set(ALL_DISPLAYS) - set(DISPLAY_ORDER) == {"signed_octal", "pointer"}


FORWARD = list(zip(SPEC_ORDER, SPEC_ORDER[1:] + SPEC_ORDER[:1]))


@pytest.mark.parametrize("current, expected", FORWARD)
def test_next_display(current, expected):
    assert next_display(current) == expected


@pytest.mark.parametrize("expected, current", FORWARD)
def test_prev_display(current, expected):
    assert prev_display(current) == expected


def test_cycle_wraps_around_in_both_directions():
    assert next_display("enum") == "hex"
    assert prev_display("hex") == "enum"


@pytest.mark.parametrize("start", SPEC_ORDER)
def test_a_full_cycle_visits_every_display_once(start):
    for step in (next_display, prev_display):
        seen = []
        current = start
        for _ in SPEC_ORDER:
            current = step(current)
            seen.append(current)
        assert current == start
        assert sorted(seen) == sorted(SPEC_ORDER)


@pytest.mark.parametrize("name", SPEC_ORDER)
def test_next_and_prev_are_inverses(name):
    assert prev_display(next_display(name)) == name
    assert next_display(prev_display(name)) == name


@pytest.mark.parametrize("outside", [DEFAULT_DISPLAY, "pointer", "signed_octal", "", "  ", "hexadecimal", None])
def test_names_outside_the_cycle_enter_it_at_its_ends(outside):
    assert next_display(outside) == "hex"
    assert prev_display(outside) == "enum"


def test_names_ignore_case_and_surrounding_space():
    assert next_display(" HEX ") == "signed_hex"
    assert prev_display("Enum") == "double"
    assert normalize_display("\tChar\n") == "char"
    assert normalize_display("Default") is None
    assert normalize_display("POINTER") == "pointer"


@pytest.mark.parametrize("bad", [3, 1.5, b"hex", ["hex"], object()])
def test_non_string_names_raise_type_error(bad):
    with pytest.raises(TypeError):
        next_display(bad)
    with pytest.raises(TypeError):
        prev_display(bad)
    with pytest.raises(TypeError):
        normalize_display(bad)


def test_cycle_display_without_skip_matches_next_and_prev():
    for name in SPEC_ORDER + [None, "default"]:
        assert cycle_display(name) == next_display(name)
        assert cycle_display(name, forward=False) == prev_display(name)


def test_cycle_display_steps_over_skipped_entries():
    assert cycle_display("double", skip=("enum",)) == "hex"
    assert cycle_display("hex", forward=False, skip=["enum"]) == "double"
    assert cycle_display(None, skip={"hex"}) == "signed_hex"
    assert cycle_display(None, forward=False, skip=["enum", "double"]) == "float"
    assert cycle_display("signed", skip=["unsigned", "complement_hex", "complement_dec"]) == "char"


def test_a_skipped_current_entry_still_has_neighbours():
    assert cycle_display("enum", skip=["enum"]) == "hex"
    assert cycle_display("enum", forward=False, skip=["enum"]) == "double"


def test_a_lone_string_skip_is_one_name_not_its_letters():
    assert cycle_display("double", skip="enum") == "hex"
    assert cycle_display("hex", skip="signed_hex") == "signed"


def test_skip_names_are_normalised_and_unknown_ones_ignored():
    assert cycle_display("double", skip=[" ENUM "]) == "hex"
    assert cycle_display("hex", skip=["bogus", "default"]) == "signed_hex"


def test_skipping_everything_returns_none():
    assert cycle_display("hex", skip=SPEC_ORDER) is None
    assert cycle_display(None, forward=False, skip=SPEC_ORDER) is None


def test_skipping_all_but_the_current_entry_returns_it():
    others = [name for name in SPEC_ORDER if name != "char"]
    assert cycle_display("char", skip=others) == "char"


def test_cycle_display_rejects_non_string_skip_entries():
    with pytest.raises(TypeError):
        cycle_display("hex", skip=[1])


def test_cycle_display_with_a_custom_order():
    assert cycle_display("hex", order=("hex", "signed")) == "signed"
    assert cycle_display("signed", order=("hex", "signed")) == "hex"
    assert cycle_display("char", order=("hex", "signed")) == "hex"  # outside the order: enters at the start
    with pytest.raises(ParseError):
        cycle_display("hex", order=("hex", "bogus"))
    with pytest.raises(ParseError):
        cycle_display("hex", order="hex")


# ---------------------------------------------------------------- BN mapping


def test_every_display_maps_to_a_distinct_bn_member():
    assert set(BN_DISPLAY_TYPE_NAMES) == set(ALL_DISPLAYS)
    assert len(set(BN_DISPLAY_TYPE_NAMES.values())) == len(ALL_DISPLAYS)
    assert BN_DISPLAY_TYPE_NAMES["hex"] == "UnsignedHexadecimalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["signed_hex"] == "SignedHexadecimalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["signed"] == "SignedDecimalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["unsigned"] == "UnsignedDecimalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["complement_hex"] == "UnsignedComplementHexadecimalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["complement_dec"] == "UnsignedComplementDecimalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["char"] == "CharacterConstantDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["inverted_char"] == "InvertedCharacterConstantDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["binary"] == "BinaryDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["octal"] == "UnsignedOctalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["signed_octal"] == "SignedOctalDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["float"] == "FloatDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["double"] == "DoubleDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["pointer"] == "PointerDisplayType"
    assert BN_DISPLAY_TYPE_NAMES["enum"] == "EnumerationDisplayType"


def test_bn_names_exist_in_the_integer_display_type_enum(bn):
    for name in list(BN_DISPLAY_TYPE_NAMES.values()) + [BN_DEFAULT_DISPLAY_TYPE_NAME]:
        assert name in bn.IntegerDisplayType.__members__


def test_bn_display_type_name():
    assert bn_display_type_name(None) == BN_DEFAULT_DISPLAY_TYPE_NAME == "DefaultIntegerDisplayType"
    assert bn_display_type_name("default") == BN_DEFAULT_DISPLAY_TYPE_NAME
    assert bn_display_type_name(" Default ") == BN_DEFAULT_DISPLAY_TYPE_NAME
    assert bn_display_type_name("Hex") == "UnsignedHexadecimalDisplayType"
    assert bn_display_type_name("pointer") == "PointerDisplayType"
    with pytest.raises(ParseError):
        bn_display_type_name("hexadecimal")
    with pytest.raises(QuickActionsError):
        bn_display_type_name("x" * 1000)
    with pytest.raises(TypeError):
        bn_display_type_name(7)


@pytest.mark.parametrize("name", ALL_DISPLAYS)
def test_bn_name_round_trip(name):
    assert display_from_bn_name(bn_display_type_name(name)) == name


def test_signed_and_unsigned_variants_keep_their_own_entry():
    assert display_from_bn_name("SignedHexadecimalDisplayType") == "signed_hex"
    assert display_from_bn_name("SignedOctalDisplayType") == "signed_octal"
    assert display_from_bn_name("InvertedCharacterConstantDisplayType") == "inverted_char"
    assert display_from_bn_name("UnsignedComplementHexadecimalDisplayType") == "complement_hex"
    assert display_from_bn_name(" FloatDisplayType ") == "float"


@pytest.mark.parametrize("name", ["DefaultIntegerDisplayType", "", "hex", "NoSuchDisplayType", 7, None])
def test_names_that_are_not_displays_map_to_none(name):
    assert display_from_bn_name(name) is None


def test_every_bn_member_is_mapped_one_to_one(bn):
    seen = set()
    for member in bn.IntegerDisplayType:
        result = display_from_bn_name(member.name)
        if member.name == BN_DEFAULT_DISPLAY_TYPE_NAME:
            assert result is None
        else:
            assert result in ALL_DISPLAYS and result not in seen
            seen.add(result)
    assert seen == set(ALL_DISPLAYS)


def test_describe_display():
    assert describe_display(None) == "the default display"
    assert describe_display("default") == "the default display"
    assert describe_display("hex") == "unsigned hexadecimal"
    assert describe_display("SIGNED") == "signed decimal"
    assert describe_display("signed_hex") == "signed hexadecimal"
    assert describe_display("bogus") == "the default display"
    assert set(DISPLAY_LABELS) == set(ALL_DISPLAYS) | {DEFAULT_DISPLAY}


def test_mappings_are_read_only():
    with pytest.raises(TypeError):
        BN_DISPLAY_TYPE_NAMES["hex"] = "PointerDisplayType"  # type: ignore[index]
    with pytest.raises(TypeError):
        DISPLAY_LABELS["hex"] = "?"  # type: ignore[index]


# ------------------------------------------------------------------ rendering

RENDERINGS = [
    ("hex", 0x10, 4, "0x10"),
    ("hex", -8, 8, "0xfffffffffffffff8"),
    ("signed_hex", 0xFFFFFFF8, 4, "-0x8"),
    ("signed_hex", 0x10, 4, "0x10"),
    ("signed", 0xFFFFFFF8, 4, "-8"),
    ("signed", 0xF8, 1, "-8"),
    ("signed", 0xF8, 2, "248"),
    ("unsigned", -1, 2, "65535"),
    ("complement_hex", 0xFFFFFFF0, 4, "~0xf"),
    ("complement_dec", 0xFFFFFFF0, 4, "~15"),
    ("char", 0x41, 1, "'A'"),
    ("char", 0x41424344, 4, "'ABCD'"),
    ("char", 0x0A, 4, "'\\n'"),
    ("char", 0, 4, "'\\0'"),
    ("char", 0x7F454C46, 4, "'\\x7fELF'"),
    ("inverted_char", 0x464C457F, 4, "'\\x7fELF'"),
    ("inverted_char", 0x4142, 4, "'BA'"),
    ("binary", 5, 1, "0b101"),
    ("octal", 8, 4, "0o10"),
    ("signed_octal", 0xF8, 1, "-0o10"),
    ("signed_octal", 8, 1, "0o10"),
    ("float", 0x3F800000, 4, "1.0"),
    ("double", 0x4000000000000000, 8, "2.0"),
    ("pointer", 0x401000, 8, "pointer 0x401000"),
    ("enum", 0, 4, "FALSE"),
    ("enum", 1, 4, "TRUE"),
    (None, 0x10, 4, "0x10"),
    ("default", 0x10, 4, "0x10"),
]


@pytest.mark.parametrize("display, value, size, text", RENDERINGS)
def test_render_display(display, value, size, text):
    assert render_display(display, value, size) == text
    assert display_applies(display, value, size)


NOT_APPLICABLE = [
    ("complement_hex", 0x10, 4),  # the top bit is clear
    ("complement_dec", 0x7FFFFFFF, 4),
    ("char", 0x10, 4),  # not a character
    ("char", 0x12345678, 4),  # only one odd byte, but not at an end or not >= 0x7f
    ("char", 0x7F, 1),
    ("inverted_char", 0x41, 4),  # a single byte reads the same either way
    ("float", 0x10, 4),  # a denormal: not offered as a float
    ("float", 0x3F800000, 8),  # floats are 4 bytes
    ("float", 0x7F800000, 4),  # infinity
    ("double", 0x3F800000, 4),
    ("double", 0x7FF8000000000000, 8),  # NaN
    ("enum", 2, 4),
]


@pytest.mark.parametrize("display, value, size", NOT_APPLICABLE)
def test_displays_that_do_not_apply(display, value, size):
    assert render_display(display, value, size) is None
    assert not display_applies(display, value, size)


def test_unknown_sizes_render_as_eight_bytes():
    assert render_display("signed", 2**64 - 1, 0) == "-1"
    assert render_display("signed", 2**64 - 1, 3) == "-1"


def test_render_display_rejects_bad_input():
    with pytest.raises(TypeError):
        render_display("hex", "0x10")
    with pytest.raises(TypeError):
        render_display("hex", True)
    with pytest.raises(ParseError):
        render_display("hexadecimal", 1)


def test_char_bytes():
    assert char_bytes(0x41424344, 4) == b"ABCD"
    assert char_bytes(0x41424344, 4, inverted=True) == b"DCBA"
    assert char_bytes(0x89504E47, 4) == b"\x89PNG"
    assert char_bytes(0x0102, 2) is None  # nothing printable at all
    assert char_bytes(0x41, 1, inverted=True) is None


# ------------------------------------------------------------- step planning


def test_the_first_forward_step_from_a_default_hex_constant_changes_it():
    # The default display of 0x10 already reads 0x10: hex (and signed_hex, the same text) are skipped,
    # and unsigned decimal is dropped because it reads like signed decimal.
    assert plan_display_step(None, 0x10, 4, shown="0x10") == "signed"
    assert plan_display_step("signed", 0x10, 4, shown="0x10") == "binary"
    assert plan_display_step("binary", 0x10, 4, shown="0x10") == "octal"
    assert plan_display_step("octal", 0x10, 4, shown="0x10") == "hex"
    assert plan_display_step(None, 0x10, 4, shown="0x10", forward=False) == "octal"


def test_a_default_negative_displacement_starts_after_signed_hex():
    value = 2**64 - 8  # [rbp-0x8]
    assert plan_display_step(None, value, 8, shown="-0x8") == "signed"
    assert plan_display_step(None, value, 8, shown="-0x8", forward=False) == "hex"
    assert plan_display_step("signed", value, 8, shown="-0x8") == "unsigned"
    assert plan_display_step("unsigned", value, 8, shown="-0x8") == "complement_hex"
    assert plan_display_step("complement_dec", value, 8, shown="-0x8") == "binary"


def test_every_step_of_a_full_cycle_changes_the_text():
    for value, size, shown in ((0x10, 4, "0x10"), (0xFFFFFFF0, 4, "0xfffffff0"), (1, 4, "0x1"), (0x41424344, 4, "0x41424344")):
        current, text = None, shown
        seen = []
        for _ in range(len(SPEC_ORDER) + 1):
            following = plan_display_step(current, value, size, shown=shown)
            assert following is not None
            new_text = render_display(following, value, size)
            assert new_text != text
            seen.append(following)
            current, text = following, new_text
        assert len(set(seen)) < len(seen)  # it came round again


def test_bool_values_reach_the_enum_step():
    seen = []
    current = None
    for _ in range(6):
        current = plan_display_step(current, 1, 4, shown="0x1")
        seen.append(current)
    assert seen == ["signed", "binary", "octal", "enum", "hex", "signed"]


def test_a_display_set_elsewhere_keeps_its_position():
    assert plan_display_step("signed_octal", 0xF8, 1, shown="0xf8") == "hex"  # not in the cycle: from its text
    assert plan_display_step("unsigned", 0x10, 4, shown="0x10") == "binary"  # deduplicated, but its slot is known
    assert plan_display_step("char", 0x10, 4, shown="0x10") == "binary"  # does not apply, but its slot is known


def test_plan_display_step_with_skip_and_order():
    # Skipped displays drop out before duplicates are removed: unsigned now stands for decimal.
    assert plan_display_step(None, 1, 4, shown="0x1", skip=("signed", "binary")) == "unsigned"
    assert plan_display_step(None, 1, 4, shown="0x1", skip=("signed", "unsigned", "binary")) == "octal"
    assert plan_display_step(None, 0x41, 4, shown="0x41", skip="signed") == "unsigned"
    assert plan_display_step(None, 0x10, 4, shown="0x10", order=("hex", "signed")) == "signed"
    assert plan_display_step("signed", 0x10, 4, shown="0x10", order=("hex", "signed")) == "hex"


def test_plan_display_step_when_nothing_changes():
    assert plan_display_step(None, 0x10, 4, shown="0x10", order=("hex",)) is None
    assert plan_display_step(None, 0x10, 4, shown="0x10", order=("complement_hex",)) is None
    assert plan_display_step(None, 0x10, 4, shown="0x10", skip=SPEC_ORDER) is None


def test_plan_display_step_with_unknown_text_starts_at_the_ends():
    assert plan_display_step(None, 0x10, 4, shown="sub_10") == "hex"
    assert plan_display_step(None, 0x10, 4, shown="sub_10", forward=False) == "octal"
    assert plan_display_step(None, 0x10, 4, shown="  0x10 ") == "signed"  # spacing is ignored


def test_plan_display_step_rejects_bad_orders():
    with pytest.raises(ParseError):
        plan_display_step(None, 1, 4, order=("hex", "nope"))


# ------------------------------------------------------------- custom orders


def test_parse_display_order():
    assert parse_display_order(["hex", " Signed ", "hex", "char"]) == (("hex", "signed", "char"), ())
    assert parse_display_order(["hex", "bogus", 7, "pointer"]) == (("hex", "pointer"), ("bogus", "7"))
    assert parse_display_order(iter(["enum"])) == (("enum",), ())


@pytest.mark.parametrize("bad", [[], ["bogus"], "hex", b"hex", 5, None])
def test_parse_display_order_rejects_unusable_input(bad):
    with pytest.raises(ParseError):
        parse_display_order(bad)


def test_parse_display_order_is_bounded():
    order, ignored = parse_display_order(["hex"] + ["x" * 100] * 10_000)
    assert order == ("hex",)
    assert len(ignored) == 4 * len(ALL_DISPLAYS) - 1 and all(len(name) == 32 for name in ignored)
    with pytest.raises(ParseError):
        parse_display_order(["x"] * 10_000 + ["hex"])  # only the first entries are read


def test_parse_display_order_reads_exactly_its_documented_cap():
    assert MAX_DISPLAY_ORDER_ENTRIES == 4 * len(ALL_DISPLAYS)
    names = ["x"] * (MAX_DISPLAY_ORDER_ENTRIES - 1) + ["hex"]
    assert parse_display_order(names) == (("hex",), ("x",) * (MAX_DISPLAY_ORDER_ENTRIES - 1))
    with pytest.raises(ParseError):
        parse_display_order(["x"] * MAX_DISPLAY_ORDER_ENTRIES + ["hex"])


def test_parse_display_order_never_reads_past_its_cap():
    # An endless iterable must not be read to the end: only the first entries count.
    order, ignored = parse_display_order(itertools.cycle(["hex", "bogus"]))
    assert order == ("hex",)
    assert ignored == ("bogus",) * (2 * len(ALL_DISPLAYS))
    with pytest.raises(ParseError):
        parse_display_order(5)


def test_enum_any_lets_the_enum_step_apply_to_any_value():
    assert plan_display_step("octal", 0x10, 4, shown="0x10", enum_any=True) == "enum"
    assert plan_display_step("octal", 0x10, 4, shown="0x10") == "hex"
    assert plan_display_step("enum", 0x10, 4, shown="0x10", enum_any=True) == "hex"
    assert plan_display_step("enum", 0x10, 4, shown="0x10", enum_any=True, forward=False) == "octal"
