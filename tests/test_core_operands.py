"""The token model: integer operands, value equivalence and edit verification."""

from __future__ import annotations

import pytest

from quick_actions.core.errors import ParseError
from quick_actions.core.operands import (
    MAX_TOKEN_TEXT,
    MAX_TOKENS,
    TOKEN_BEGIN_MEMORY,
    TOKEN_END_MEMORY,
    TOKEN_INTEGER,
    TOKEN_KINDS,
    TOKEN_SEPARATOR,
    TOKEN_TEXT,
    IntOperand,
    Token,
    changed_integer_value,
    check_tokens,
    describe_operand,
    edit_preserves_instruction,
    fold_signs,
    integer_operands,
    operand_size,
    render_tokens,
    render_with_value,
    replace_number,
    values_equivalent,
)


def text(value: str) -> Token:
    return Token(TOKEN_TEXT, value)


def integer(value: int, size: int = 4, label: str = "") -> Token:
    return Token(TOKEN_INTEGER, label or f"{value:#x}", value, size)


SEP = Token(TOKEN_SEPARATOR, ", ")
BEGIN = Token(TOKEN_BEGIN_MEMORY, "[")
END = Token(TOKEN_END_MEMORY, "]")

# mov     dword [rbp-0x8], 0x10
MOV_MEM = (
    text("mov"),
    text("     "),
    text("dword "),
    BEGIN,
    text("rbp"),
    integer(2**64 - 8, 8, "-0x8"),
    END,
    SEP,
    integer(0x10),
)


def with_value(tokens: tuple, index: int, value: int) -> tuple:
    changed = list(tokens)
    old = changed[index]
    changed[index] = Token(old.kind, f"{value:#x}", value, old.size)
    return tuple(changed)


# -------------------------------------------------------------------- Token


def test_token_kinds():
    assert TOKEN_KINDS == ("integer", "separator", "begin_memory", "end_memory", "text")
    for kind in TOKEN_KINDS:
        assert Token(kind, "x").kind == kind


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "number", "text": "1"},
        {"kind": None, "text": "1"},
        {"kind": ["integer"], "text": "1"},
        {"kind": TOKEN_TEXT, "text": b"mov"},
        {"kind": TOKEN_TEXT, "text": "x" * (MAX_TOKEN_TEXT + 1)},
        {"kind": TOKEN_INTEGER, "text": "1", "value": 2**64},
        {"kind": TOKEN_INTEGER, "text": "1", "value": -(2**64)},
        {"kind": TOKEN_INTEGER, "text": "1", "value": True},
        {"kind": TOKEN_INTEGER, "text": "1", "value": 1.0},
        {"kind": TOKEN_INTEGER, "text": "1", "size": -1},
        {"kind": TOKEN_INTEGER, "text": "1", "size": None},
        {"kind": TOKEN_INTEGER, "text": "1", "size": 2**64},
    ],
)
def test_invalid_tokens(kwargs):
    with pytest.raises(ParseError):
        Token(**kwargs)


def test_token_limits_are_inclusive():
    assert Token(TOKEN_TEXT, "x" * MAX_TOKEN_TEXT).text
    assert Token(TOKEN_INTEGER, "x", 2**64 - 1, 2**64 - 1).value == 2**64 - 1
    assert Token(TOKEN_INTEGER, "x", -(2**64) + 1).value == -(2**64) + 1


# ------------------------------------------------------------- check_tokens


def test_check_tokens_accepts_iterables():
    assert check_tokens(MOV_MEM) == MOV_MEM
    assert check_tokens(list(MOV_MEM)) == MOV_MEM
    assert check_tokens(token for token in MOV_MEM) == MOV_MEM
    assert check_tokens([]) == ()


@pytest.mark.parametrize("bad", ["mov eax", b"\x90", None, 5, [text("mov"), "eax"], [object()]])
def test_check_tokens_rejects_other_input(bad):
    with pytest.raises(ParseError):
        check_tokens(bad)


def test_check_tokens_caps_the_count():
    assert len(check_tokens([text("x")] * MAX_TOKENS)) == MAX_TOKENS
    with pytest.raises(ParseError):
        check_tokens([text("x")] * (MAX_TOKENS + 1))

    def endless():
        while True:
            yield text("x")

    with pytest.raises(ParseError):
        check_tokens(endless())


# ---------------------------------------------------------- integer operands


def test_operands_are_numbered_by_separators():
    operands = integer_operands(MOV_MEM)
    assert operands == (
        IntOperand(5, 0, 2**64 - 8, "-0x8", 8, True),
        IntOperand(8, 1, 0x10, "0x10", 4, False),
    )


def test_operands_of_a_three_operand_instruction():
    tokens = (text("addiu"), text(" "), text("$v0"), SEP, text("$zero"), SEP, integer(0x1234))
    (operand,) = integer_operands(tokens)
    assert (operand.token_index, operand.operand, operand.in_memory) == (6, 2, False)


def test_unbalanced_memory_brackets_are_tolerated():
    tokens = (END, integer(1), BEGIN, BEGIN, integer(2), END, integer(3), END, END, integer(4))
    assert [operand.in_memory for operand in integer_operands(tokens)] == [False, True, True, False]


def test_no_integers():
    assert integer_operands((text("nop"),)) == ()
    assert integer_operands(()) == ()


def test_integer_operands_validate_the_tokens():
    with pytest.raises(ParseError):
        integer_operands(["mov"])


def test_operand_size():
    for size in (1, 2, 4, 8):
        assert operand_size(IntOperand(0, 0, 1, "1", size)) == size
    for size in (0, 3, 16, -1):
        assert operand_size(IntOperand(0, 0, 1, "1", size)) == 0


# ------------------------------------------------------------- equivalence

EQUIVALENT = [
    (1, 1, 0),
    (0xFFFFFFFF, -1, 4),
    (0xFFFFFFFF, -1, 0),
    (0xFF, -1, 0),
    (0xFF, -1, 1),
    (0xFFFFFF80, -128, 0),
    (0xFFFFFFFFFFFFFFF0, -16, 8),
    (0xFFFFFFF0, -16, 4),
    (0x8000, -0x8000, 2),
]
NOT_EQUIVALENT = [
    (1, 2, 0),
    (0xFFFFFFFF, 0xFF, 0),
    (0xFFFFFF80, 0x80, 0),
    (0xFFFFFFF0, -16, 8),
    (0x100, 0, 1),
    (0xFF, -1, 4),
    (2**64, 0, 0),
]


@pytest.mark.parametrize("a, b, size", EQUIVALENT)
def test_equivalent_values(a, b, size):
    assert values_equivalent(a, b, size)
    assert values_equivalent(b, a, size)


@pytest.mark.parametrize("a, b, size", NOT_EQUIVALENT)
def test_values_that_differ(a, b, size):
    assert not values_equivalent(a, b, size)
    assert not values_equivalent(b, a, size)


def test_unknown_sizes_mean_any_width():
    assert values_equivalent(0xFF, -1, 3)
    assert values_equivalent(0xFF, -1, True)
    with pytest.raises(TypeError):
        values_equivalent("1", 1)
    with pytest.raises(TypeError):
        values_equivalent(1, None)


# -------------------------------------------------------------- verification


def test_an_edit_of_the_chosen_constant_is_accepted():
    assert edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0x20), 8, 0x20)
    assert edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 5, 2**64 - 16), 5, -16, 8)


def test_equivalent_renderings_of_the_new_value_are_accepted():
    assert edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0xFFFFFFFF), 8, -1, 4)
    assert not edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0xFFFFFFFF), 8, 0xFF, 4)


def test_the_wrong_value_is_rejected():
    assert not edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0x21), 8, 0x20)


def test_other_constants_must_not_change():
    changed = with_value(with_value(MOV_MEM, 8, 0x20), 5, 0)
    assert not edit_preserves_instruction(MOV_MEM, changed, 8, 0x20)


@pytest.mark.parametrize(
    "index, replacement",
    [(0, text("add")), (4, text("rsp")), (2, text("qword ")), (7, Token(TOKEN_SEPARATOR, ","))],
)
def test_mnemonics_registers_and_punctuation_must_not_change(index, replacement):
    changed = list(with_value(MOV_MEM, 8, 0x20))
    changed[index] = replacement
    assert not edit_preserves_instruction(MOV_MEM, changed, 8, 0x20)


def test_kinds_and_lengths_must_not_change():
    changed = list(with_value(MOV_MEM, 8, 0x20))
    changed[3] = text("[")
    assert not edit_preserves_instruction(MOV_MEM, changed, 8, 0x20)
    assert not edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0x20)[:-1], 8, 0x20)
    assert not edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0x20) + (text(" "),), 8, 0x20)


@pytest.mark.parametrize("index", [-1, 9, 100, 0, 3, "8", None, True])
def test_bad_token_indexes_are_rejected(index):
    assert not edit_preserves_instruction(MOV_MEM, with_value(MOV_MEM, 8, 0x20), index, 0x20)


def test_verification_validates_tokens():
    with pytest.raises(ParseError):
        edit_preserves_instruction(MOV_MEM, ["mov"], 8, 0x20)


# ----------------------------------------------------------------- rendering


def test_render_tokens():
    assert render_tokens(MOV_MEM) == "mov     dword [rbp-0x8], 0x10"
    assert render_tokens(()) == ""


@pytest.mark.parametrize(
    "original, value, expected",
    [
        ("0x10", 0x20, "0x20"),
        ("#0x10", 0x20, "#0x20"),
        ("#-0x10", 0x20, "#0x20"),
        ("$16", 0x20, "$0x20"),
        ("-0x8", -16, "-0x10"),
        ("16", 255, "0xff"),
        ("loc_10", 1, "loc_0x1"),
        ("abc", 0x20, "0x20"),
        ("", 1, "0x1"),
    ],
)
def test_replace_number(original, value, expected):
    assert replace_number(original, value) == expected


def test_replace_number_validates_text():
    with pytest.raises(ParseError):
        replace_number(None, 1)


def test_render_with_value_collapses_padding():
    assert render_with_value(MOV_MEM, 8, 0x1234) == "mov dword [rbp-0x8], 0x1234"
    assert render_with_value(MOV_MEM, 5, -16) == "mov dword [rbp-0x10], 0x10"


@pytest.mark.parametrize("index", [-1, 9, 0, "8", None])
def test_render_with_value_needs_an_integer_token(index):
    with pytest.raises(ParseError):
        render_with_value(MOV_MEM, index, 1)


def test_describe_operand():
    first, second = integer_operands(MOV_MEM)
    assert describe_operand(first) == "-0x8 (memory operand 1)"
    assert describe_operand(second) == "0x10 (operand 2)"
    assert describe_operand(IntOperand(0, 0, 255, "  ", 1)) == "0xff (operand 1)"


# ------------------------------------------------------------- signed displacements

# mov     dword [rbp+0x20], 0x10, with the sign as a token of its own
MOV_MEM_PLUS = (
    text("mov"),
    text("     "),
    text("dword "),
    BEGIN,
    text("rbp"),
    text("+"),
    integer(0x20, 8),
    END,
    SEP,
    integer(0x10),
)
# ldr     x0, [x1, -0x8] with a separate minus token and a positive value
LDR_MINUS = (text("ldr"), text(" "), text("x0"), SEP, BEGIN, text("x1"), SEP, text("-"), integer(8, 8), END)


def test_separate_sign_tokens_are_part_of_the_operand():
    first, second = integer_operands(MOV_MEM_PLUS)
    assert (first.sign, first.effective_value, first.display_text) == ("+", 0x20, "+0x20")
    assert (second.sign, second.effective_value) == ("", 0x10)
    (minus,) = integer_operands(LDR_MINUS)
    assert (minus.sign, minus.value, minus.effective_value, minus.display_text) == ("-", 8, -8, "-0x8")
    assert describe_operand(minus) == "-0x8 (memory operand 3)"


def test_signs_outside_memory_operands_are_ordinary_text():
    tokens = (text("add"), text(" "), text("x"), SEP, text("-"), integer(8))
    (operand,) = integer_operands(tokens)
    assert operand.sign == "" and operand.effective_value == 8


def test_effective_values_of_signed_texts():
    (first, _) = integer_operands(MOV_MEM)
    assert first.effective_value == -8 and first.display_text == "-0x8"
    assert IntOperand(0, 0, -8, "-0x8", 8, True).effective_value == -8
    assert IntOperand(0, 0, 0xF8, "-0x8", 1, True).effective_value == -8
    assert IntOperand(0, 0, 8, "0x8", 8, True, "-").effective_value == -8
    assert IntOperand(0, 0, 2**64 - 8, "-0x8", 8, True, "-").effective_value == -8  # a sign on both: magnitude kept
    assert IntOperand(0, 0, 2**64 - 8, "-0x8", 0, True).effective_value == -8  # unknown size: 8 bytes
    assert IntOperand(0, 0, 2**70, "-0x8", 8, True).effective_value == 2**70  # not a sized value: unchanged


def test_fold_signs():
    folded, positions = fold_signs(MOV_MEM_PLUS)
    assert len(folded) == len(MOV_MEM_PLUS) - 1
    assert folded[5] == Token(TOKEN_INTEGER, "+0x20", 0x20, 8)
    assert positions[5] == positions[6] == 5 and positions[9] == 8
    plain, _ = fold_signs(MOV_MEM)
    assert plain[5] == Token(TOKEN_INTEGER, "-0x8", -8, 8)


def test_a_displacement_whose_sign_flips_still_verifies():
    # [rbp-0x8] edited to +0x20 decodes with a separate "+" token, and back again.
    assert changed_integer_value(MOV_MEM, MOV_MEM_PLUS, 5) == 0x20
    assert edit_preserves_instruction(MOV_MEM, MOV_MEM_PLUS, 5, 0x20, 8)
    assert edit_preserves_instruction(MOV_MEM_PLUS, MOV_MEM, 6, -8, 8)
    assert not edit_preserves_instruction(MOV_MEM_PLUS, MOV_MEM, 6, 8, 8)
    assert changed_integer_value(MOV_MEM_PLUS, MOV_MEM, 9) is None  # the displacement changed as well


def test_changed_integer_value_rejects_other_changes():
    assert changed_integer_value(MOV_MEM, with_value(MOV_MEM, 8, 0x20), 8) == 0x20
    assert changed_integer_value(MOV_MEM, MOV_MEM, 8) == 0x10
    assert changed_integer_value(MOV_MEM, MOV_MEM, 0) is None
    assert changed_integer_value(MOV_MEM, MOV_MEM, 99) is None
    assert changed_integer_value(MOV_MEM, MOV_MEM[:-1], 5) is None
    changed = list(MOV_MEM)
    changed[4] = text("rsp")
    assert changed_integer_value(MOV_MEM, changed, 8) is None
    changed = list(MOV_MEM)
    changed[3] = text("[")
    assert changed_integer_value(MOV_MEM, changed, 8) is None


def test_rendering_flips_signs_validly():
    assert render_with_value(MOV_MEM, 5, 0x20) == "mov dword [rbp+0x20], 0x10"
    assert render_with_value(MOV_MEM, 5, -0x20) == "mov dword [rbp-0x20], 0x10"
    assert render_with_value(MOV_MEM_PLUS, 6, -0x8) == "mov dword [rbp-0x8], 0x10"
    assert render_with_value(MOV_MEM_PLUS, 6, 0x40) == "mov dword [rbp+0x40], 0x10"
    assert render_with_value(LDR_MINUS, 8, 0x10) == "ldr x0, [x1, +0x10]"
    assert render_with_value(LDR_MINUS, 8, -0x10) == "ldr x0, [x1, -0x10]"


def test_rendering_keeps_signs_that_follow_punctuation_implicit():
    arm = (text("ldr"), text(" "), text("r0"), SEP, BEGIN, text("r1"), SEP, integer(2**32 - 4, 4, "#-0x4"), END)
    assert render_with_value(arm, 7, 8) == "ldr r0, [r1, #0x8]"
    assert render_with_value(arm, 7, -8) == "ldr r0, [r1, #-0x8]"
    first = (text("mov"), text(" "), BEGIN, integer(2**64 - 8, 8, "-0x8"), END)
    assert render_with_value(first, 3, 8) == "mov [0x8]"


def test_replace_number_with_an_explicit_sign():
    assert replace_number("-0x8", 0x20, explicit_sign=True) == "+0x20"
    assert replace_number("-0x8", -0x20, explicit_sign=True) == "-0x20"
    assert replace_number("-0x8", 0x20) == "0x20"
