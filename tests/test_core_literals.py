"""Parsing and formatting integer literals.

The numeric syntax is Python's integer literal grammar (Python Language Reference,
"Integer literals"), so Python's own ``int(text, 0)`` is the reference implementation
for the known-answer vectors.  Character escapes follow the C standard's simple escape
sequences (ISO/IEC 9899, 6.4.4.4) with ASCII values.
"""

from __future__ import annotations

import os
import re
import time

import pytest

from quick_actions.core import literals
from quick_actions.core.errors import EncodingError, ParseError
from quick_actions.core.expression import parse_int_expression
from quick_actions.core.literals import (
    FORMAT_STYLES,
    MAX_LITERAL_LENGTH,
    MAX_VALUE,
    MIN_VALUE,
    format_hex,
    format_int_literal,
    parse_character_constant,
    parse_int_literal,
)

PYTHON_LITERALS = [
    "0",
    "00",
    "0_0",
    "7",
    "42",
    "1_000_000",
    "+7",
    "-7",
    "-0",
    "0x2a",
    "0X2A",
    "0xdead_beef",
    "0x_2a",
    "-0x10",
    "+0x10",
    "0b101010",
    "0B1",
    "0b_1",
    "0o52",
    "0O7",
    "0o_7",
    " 0x10 ",
    "\t42\n",
    "18446744073709551615",
    "0xffffffffffffffff",
    "-9223372036854775808",
    "-0x8000000000000000",
]


@pytest.mark.parametrize("text", PYTHON_LITERALS)
def test_numbers_match_python_int_literals(text):
    assert parse_int_literal(text) == int(text, 0)


INVALID = [
    "",
    "   ",
    "0x",
    "0b",
    "0o",
    "0b2",
    "0o8",
    "0xg",
    "08",
    "010",
    "0_1",
    "1__0",
    "_1",
    "1_",
    "0x__1",
    "0x1_",
    "--1",
    "+-1",
    "- 1",
    "1 2",
    "1e3",
    "1.0",
    "0x1.8",
    "x10",
    "10h",
    "１２",  # fullwidth digits, which int() would accept
    "٣",  # ARABIC-INDIC DIGIT THREE, which int() would accept
    "1 ",
]


@pytest.mark.parametrize("text", INVALID)
def test_invalid_numbers(text):
    with pytest.raises(ParseError):
        parse_int_literal(text)


def test_leading_zeros_get_a_helpful_message():
    with pytest.raises(ParseError, match="0o"):
        parse_int_literal("0755")


@pytest.mark.parametrize("text", ["18446744073709551616", "0x10000000000000000", "-9223372036854775809", "-0xffffffffffffffff"])
def test_values_outside_the_64_bit_range(text):
    with pytest.raises(ParseError, match="64-bit"):
        parse_int_literal(text)


def test_range_limits():
    assert MIN_VALUE == -(2**63) and MAX_VALUE == 2**64 - 1
    assert parse_int_literal(str(MAX_VALUE)) == MAX_VALUE
    assert parse_int_literal(str(MIN_VALUE)) == MIN_VALUE


CHARACTERS = [
    ("'A'", 65),
    ("'a'", 97),
    ("' '", 32),
    ("'~'", 126),
    ("'\"'", 34),
    ("'0'", 48),
    ("'\\0'", 0),
    ("'\\a'", 7),
    ("'\\b'", 8),
    ("'\\t'", 9),
    ("'\\n'", 10),
    ("'\\r'", 13),
    ("'\\\"'", 34),
    ("'\\''", 39),
    ("'\\\\'", 92),
    ("'\\x41'", 0x41),
    ("'\\xff'", 0xFF),
    ("'\\xFf'", 0xFF),
    ("  'Z'  ", 90),
]


@pytest.mark.parametrize("text, expected", CHARACTERS)
def test_character_constants(text, expected):
    assert parse_int_literal(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "'",
        "''",
        "'''",
        "'\\'",
        "'\\q'",
        "'\\x4'",
        "'\\x4g'",
        "-'A'",
        "'é'",
        "'\x7f'",
        "'\t'",
        "\"A\"",
        "'A",
        "'\\8'",  # not an octal digit
        "'\\400'",  # octal escapes stop at \377
        "'ABCDEFGHI'",  # nine characters do not fit in 64 bits
        "le'ABCDEFGHI'",
        "be'AB'",
        "LE'AB'",
        "le 'A'",
    ],
)
def test_invalid_character_constants(text):
    with pytest.raises(ParseError):
        parse_int_literal(text)


MORE_CHARACTERS = [
    ("'ab'", 0x6162),  # C multi-character constants pack big-endian
    ("'RIFF'", 0x52494646),
    ("'\\x7fELF'", 0x7F454C46),
    ("le'\\x7fELF'", 0x464C457F),  # memory order: what an x86 dword compare uses
    ("le'AB'", 0x4241),
    ("'ABCDEFGH'", 0x4142434445464748),
    ("le'ABCDEFGH'", 0x4847464544434241),
    ("'\\v'", 11),
    ("'\\f'", 12),
    ("'\\?'", 63),
    ("'\\0'", 0),
    ("'\\012'", 10),
    ("'\\101\\102'", 0x4142),
    ("'\\377'", 0xFF),
    ("'\\7'", 7),
    ("'\\0x'", 0x0078),  # \0 then the character x
]


@pytest.mark.parametrize("text, expected", MORE_CHARACTERS)
def test_multi_character_constants_and_c_escapes(text, expected):
    assert parse_int_literal(text) == expected


def test_an_octal_escape_splits_into_items_in_only_one_way():
    # C reads up to three octal digits greedily, so "\101" is one item and never "\10" + "1"
    # or "\1" + "0" + "1"; the old pattern matched it as two and as three items.
    assert re.fullmatch("(?:" + literals._CHAR_ITEM + "){2,3}", "\\101") is None
    assert re.fullmatch("(?:" + literals._CHAR_ITEM + ")", "\\101") is not None
    assert literals._ITEM.findall("\\1011") == ["\\101", "1"]
    assert literals._ITEM.findall("\\18") == ["\\1", "8"]
    assert literals._ITEM.findall("\\1234") == ["\\123", "4"]
    assert literals._ITEM.findall("\\377\\07") == ["\\377", "\\07"]


def test_unmatched_escape_heavy_character_constants_fail_quickly():
    # The old pattern tried every way of splitting the octal escapes (3 ** escapes) before
    # giving up.  17 escapes took tens of seconds; the bound only catches that algorithmic
    # regression.  Do not raise the count: on a regression a larger one would hang CI.
    unterminated = "'" + "\\101" * 17
    bad_escape = "1+'" + "\\377" * 17 + "\\q'"
    start = time.perf_counter()
    with pytest.raises(ParseError):
        parse_int_literal(unterminated)
    with pytest.raises(ParseError):
        parse_int_expression(unterminated)
    with pytest.raises(ParseError):
        parse_int_expression(bad_escape)
    if os.environ.get("QUICK_ACTIONS_PERF"):
        assert time.perf_counter() - start < 5


def test_parse_character_constant_needs_the_exact_text():
    assert parse_character_constant("'A'") == 65
    assert parse_character_constant(" 'A'") is None
    assert parse_character_constant("0x41") is None


def test_bytes_input():
    assert parse_int_literal(b"0x10") == 16
    assert parse_int_literal(bytearray(b" -5 ")) == -5
    with pytest.raises(ParseError):
        parse_int_literal(b"\xff")
    with pytest.raises(ParseError):
        parse_int_literal(b"1" * (MAX_LITERAL_LENGTH + 1))


@pytest.mark.parametrize("value", [None, 16, 1.5, ["1"], object()])
def test_non_text_input(value):
    with pytest.raises(ParseError):
        parse_int_literal(value)


def test_input_length_limit():
    padded = " " * (MAX_LITERAL_LENGTH - 2) + "42"
    assert parse_int_literal(padded) == 42
    with pytest.raises(ParseError):
        parse_int_literal(" " * (MAX_LITERAL_LENGTH - 1) + "42")


def test_error_messages_are_bounded():
    with pytest.raises(ParseError) as info:
        parse_int_literal("z" * MAX_LITERAL_LENGTH)
    assert len(str(info.value)) < 100


FORMATS = [
    (42, "hex", "0x2a"),
    (42, "dec", "42"),
    (42, "bin", "0b101010"),
    (42, "oct", "0o52"),
    (0, "hex", "0x0"),
    (0, "dec", "0"),
    (-16, "hex", "-0x10"),
    (-16, "bin", "-0b10000"),
    (-16, "oct", "-0o20"),
    (2**64 - 1, "hex", "0xffffffffffffffff"),
]


@pytest.mark.parametrize("value, style, expected", FORMATS)
def test_format_int_literal(value, style, expected):
    assert format_int_literal(value, style) == expected
    assert parse_int_literal(expected) == value


def test_format_hex_is_the_default_style():
    assert format_int_literal(255) == format_hex(255) == "0xff"
    assert format_hex(-1) == "-0x1"


@pytest.mark.parametrize("style", ["HEX", "decimal", "", None, 16])
def test_unknown_styles(style):
    with pytest.raises(EncodingError):
        format_int_literal(1, style)


@pytest.mark.parametrize("value", ["1", 1.0, None, True])
def test_format_rejects_non_integers(value):
    with pytest.raises(TypeError):
        format_int_literal(value)


@pytest.mark.parametrize("style", FORMAT_STYLES)
def test_round_trip_across_the_range(style):
    for value in (MIN_VALUE, -(2**31), -1, 0, 1, 0x7F, 0x80, 2**32 - 1, 2**63, MAX_VALUE):
        assert parse_int_literal(format_int_literal(value, style)) == value
