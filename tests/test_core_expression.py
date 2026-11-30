"""Integer expressions for Edit Constant: C semantics, bounds, symbols and errors."""

from __future__ import annotations

import pytest

from quick_actions.core.errors import ParseError, QuickActionsError
from quick_actions.core.expression import (
    MAX_DEPTH,
    MAX_SHIFT,
    SymbolicExpression,
    is_hex_word,
    parse_int_expression,
)
from quick_actions.core.literals import MAX_LITERAL_LENGTH, MAX_VALUE, MIN_VALUE

VALUES = [
    ("42", 42),
    (" 0x2a ", 42),
    ("-16", -16),
    ("- 16", -16),
    ("--1", 1),
    ("+-1", -1),
    ("0x1000+0x20", 0x1020),
    ("0x1000 - 0x20", 0xFE0),
    ("1<<12", 4096),
    ("0x100 >> 4", 0x10),
    ("~0xf", -16),
    ("~0", -1),
    ("-(0x80)", -0x80),
    ("2*(3+4)", 14),
    ("2*3+4", 10),
    ("2+3*4", 14),
    ("1|2^3&1", 1 | (2 ^ (3 & 1))),
    ("1 << 2 + 1", 8),  # shifts bind looser than sums, as in C
    ("7/2", 3),
    ("-7/2", -3),  # division truncates toward zero, as in C
    ("7/-2", -3),
    ("-7%3", -1),
    ("7%-3", 1),
    ("'A'+1", 66),
    ("'AB'|0x20", 0x4162),
    ("le'\\x7fELF'", 0x464C457F),
    ("0b1010 & 0o7", 2),
    ("0xffff_ffff", 0xFFFFFFFF),
    ("(((1)))", 1),
    ("0xffffffffffffffff", MAX_VALUE),
    ("-0x8000000000000000", MIN_VALUE),
    ("(1<<64)-1", MAX_VALUE),
]


@pytest.mark.parametrize("text, expected", VALUES)
def test_expressions(text, expected):
    assert parse_int_expression(text) == expected


def test_bytes_input():
    assert parse_int_expression(b"1+1") == 2
    assert parse_int_expression(bytearray(b" 0x10 ")) == 16
    with pytest.raises(ParseError):
        parse_int_expression(b"\xff")
    with pytest.raises(ParseError):
        parse_int_expression(b"1" * (MAX_LITERAL_LENGTH + 1))


ERRORS = [
    ("", "no value"),
    ("   ", "no value"),
    ("1/0", "division by zero"),
    ("1%0", "division by zero"),
    ("(1", "no matching"),
    ("1)", "unexpected"),
    ("1 2", "unexpected"),
    ("1+", "ends too early"),
    ("*1", "unexpected"),
    ("0x1g", "not an integer literal"),
    ("010", "leading zeros"),
    ("1<<200", "shift counts"),
    ("1<<-1", "shift counts"),
    ("1.5", "unexpected '.5'"),
    ("1 # 2", "unexpected character"),
    ("'unterminated", "unexpected character"),
    ("'\\q'", "not a valid character constant"),
    ("1<<127<<127", "too large"),
    ("(1<<64)", "64-bit"),
    ("-(1<<63)-1", "64-bit"),
]


@pytest.mark.parametrize("text, message", ERRORS)
def test_errors(text, message):
    with pytest.raises(ParseError, match=message):
        parse_int_expression(text)


@pytest.mark.parametrize("value", [None, 16, 1.5, ["1"], object()])
def test_non_text_input(value):
    with pytest.raises(ParseError):
        parse_int_expression(value)


def test_too_long_text():
    with pytest.raises(ParseError):
        parse_int_expression("1" * (MAX_LITERAL_LENGTH + 1))


def test_nesting_is_bounded():
    assert parse_int_expression("(" * MAX_DEPTH + "1" + ")" * MAX_DEPTH) == 1
    with pytest.raises(ParseError, match="nested"):
        parse_int_expression("(" * (MAX_DEPTH + 1) + "1" + ")" * (MAX_DEPTH + 1))
    with pytest.raises(ParseError, match="nested"):
        parse_int_expression("-" * (MAX_DEPTH + 1) + "1")


def test_the_largest_shift():
    assert parse_int_expression(f"(1<<{MAX_SHIFT})>>{MAX_SHIFT}") == 1


SYMBOLIC = [
    ("memcpy", "memcpy", ("memcpy",)),
    ("memcpy+4", "memcpy + 0x4", ("memcpy",)),
    ("sub_401000 + 10", "sub_401000 + 0xa", ("sub_401000",)),
    ("data_4010 - 'A'", "data_4010 - 0x41", ("data_4010",)),
    ("(start & ~0xfff)", "( start & ~ 0xfff )", ("start",)),
    ("std::foo", "std::foo", ("std::foo",)),
    ("x/0", '"x" / 0x0', ("x",)),  # never evaluated here; one letter is no bare symbol for Binary Ninja
    ("ab + b - ab", 'ab + "b" - ab', ("ab", "b")),  # each name once, in order
    ("$here + 4", "$here + 0x4", ("$here",)),  # Binary Ninja's own values
    ("add", "add", ("add",)),  # a hex word: the adapter checks that such a symbol exists
    # C++ template arguments belong to the name; a shift never opens them.
    ("std::vector<int>::push_back+8", '"std::vector<int>::push_back" + 0x8', ("std::vector<int>::push_back",)),
    ("map<int, vector<char>>::find", '"map<int, vector<char>>::find"', ("map<int, vector<char>>::find",)),
    ("Foo<Bar*, 4>", '"Foo<Bar*, 4>"', ("Foo<Bar*, 4>",)),
    # Names Binary Ninja cannot read bare are quoted; so is anything typed in quotes that needs it.
    (".text+0x10", '".text" + 0x10', (".text",)),
    ('"operator<<" + 1', '"operator<<" + 0x1', ("operator<<",)),
    ('"?Foo@@YAXXZ"', '"?Foo@@YAXXZ"', ("?Foo@@YAXXZ",)),
    ("?Foo@@YAXXZ", '"?Foo@@YAXXZ"', ("?Foo@@YAXXZ",)),
    ('"a b"-"cd"', '"a b" - cd', ("a b", "cd")),
]


@pytest.mark.parametrize("text, expression, names", SYMBOLIC)
def test_symbols_are_handed_to_binary_ninja(text, expression, names):
    with pytest.raises(SymbolicExpression) as info:
        parse_int_expression(text)
    assert info.value.expression == expression
    assert info.value.names == names
    assert isinstance(info.value, ParseError) and isinstance(info.value, QuickActionsError)


@pytest.mark.parametrize(
    "text, message",
    [
        ('"memcpy', "has no closing"),
        ('""', "cannot be empty"),
        ('"  " + 1', "cannot be empty"),
        ("vector<int", "unexpected"),  # unbalanced: not a template, and '<' is no operator
        ("vector<int>>", "unexpected"),  # one '>' too many
        ("f<a;b>", "unexpected"),  # characters templates never hold
        ("memcpy<<1", "<< cannot be combined"),
        ("foo<1> << 1", "<< cannot be combined"),
    ],
)
def test_malformed_names_are_refused(text, message):
    with pytest.raises(ParseError, match=message) as info:
        parse_int_expression(text)
    assert not isinstance(info.value, SymbolicExpression)


def test_numbers_are_still_numbers_next_to_templates():
    assert parse_int_expression("1<<4") == 16
    assert parse_int_expression("0x10>>2") == 4


@pytest.mark.parametrize("word", ["add", "beef", "FACE", "cafe", "a", "f00", "0", "123"])
def test_hex_words(word):
    assert is_hex_word(word)


@pytest.mark.parametrize("word", ["", "memcpy", "add_1", "0x10", "$here", "beefy", "dead beef", None, 7])
def test_words_that_are_not_hex(word):
    assert not is_hex_word(word)


def test_symbols_cannot_be_shifted():
    with pytest.raises(ParseError, match="<< cannot be combined") as info:
        parse_int_expression("memcpy << 1")
    assert not isinstance(info.value, SymbolicExpression)


def test_symbolic_expressions_still_need_valid_syntax():
    with pytest.raises(ParseError, match="unexpected") as info:
        parse_int_expression("memcpy memset")
    assert not isinstance(info.value, SymbolicExpression)


@pytest.mark.parametrize("text", ["(", "+", "~", "<<"])
def test_a_lone_operator_is_not_a_value(text):
    with pytest.raises(ParseError) as info:
        parse_int_expression(text)
    assert not isinstance(info.value, SymbolicExpression)
