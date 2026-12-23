"""bn_adapter against the fake Binary Ninja API."""

from __future__ import annotations

import random

import binaryninja as bn
import pytest
from qa_testkit import (
    ADD_ESP,
    CALL,
    JMP,
    MOV_EAX,
    MOV_MEM,
    MOV_RAX,
    NOP,
    PUSH_0,
    RETN,
    RETN_8,
    X64_BASE,
    X64_CODE,
    Prompts,
    make_program,
    never_choose,
)

from quick_actions import bn_adapter as adapter
from quick_actions.core.errors import ParseError, QuickActionsError
from quick_actions.core.immediate import ImmediateField
from quick_actions.core.operands import MAX_TOKENS, render_tokens

T = bn.InstructionTextTokenType
D = bn.IntegerDisplayType


def displays(program, address, value, operand):
    return program.func.get_int_display_type(address, value, operand, program.arch)


# ------------------------------------------------------------ token conversion


@pytest.mark.parametrize(
    "token_type, kind",
    [
        (T.IntegerToken, "integer"),
        (T.PossibleAddressToken, "integer"),
        (T.CodeRelativeAddressToken, "integer"),
        (T.OperandSeparatorToken, "separator"),
        (T.BeginMemoryOperandToken, "begin_memory"),
        (T.EndMemoryOperandToken, "end_memory"),
        (T.InstructionToken, "text"),
        (T.RegisterToken, "text"),
        (T.TextToken, "text"),
        (T.FloatingPointToken, "text"),
        (T.CharacterConstantToken, "text"),
    ],
)
def test_convert_token_kinds(token_type, kind):
    token = adapter.convert_token(bn.InstructionTextToken(token_type, "0x10", 0x10, 4))
    assert (token.kind, token.text) == (kind, "0x10")
    assert (token.value, token.size) == ((0x10, 4) if kind == "integer" else (0, 0))


def test_convert_token_accepts_raw_type_numbers_and_names():
    assert adapter.convert_token(bn.InstructionTextToken(int(T.IntegerToken), "1", 1)).kind == "integer"
    assert adapter.convert_token(bn.InstructionTextToken("PossibleAddressToken", "1", 1)).kind == "integer"
    assert adapter.convert_token(bn.InstructionTextToken("OperandSeparatorToken", ", ")).kind == "separator"
    assert adapter.convert_token(bn.InstructionTextToken("NoSuchToken", "?", 1)).kind == "text"
    assert adapter.convert_token(bn.InstructionTextToken(9999, "?", 1)).kind == "text"
    assert adapter.convert_token(bn.InstructionTextToken(2**80, "?", 1)).kind == "text"
    assert adapter.convert_token(bn.InstructionTextToken(None, "?", 1)).kind == "text"


def test_convert_token_tolerates_odd_attributes():
    class Odd:
        type = T.IntegerToken
        text = 5
        value = "x"
        size = None

    assert adapter.convert_token(Odd()) == adapter.Token("integer", "5", 0, 0)
    assert adapter.convert_token(object()).kind == "text"


def test_convert_token_rejects_values_beyond_64_bits():
    with pytest.raises(ParseError):
        adapter.convert_token(bn.InstructionTextToken(T.IntegerToken, "big", 2**64))


# ----------------------------------------------------------------- disassembly


def test_disassemble_decodes_the_first_instruction():
    tokens, length = adapter.disassemble(bn.x86_64_arch(), bytes.fromhex("83c41090"), X64_BASE)
    assert length == 3
    assert render_tokens(tokens) == "add     esp, 0x10"


class _Arch:
    name = "odd"

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def get_instruction_text(self, data, addr):
        if self.error:
            raise self.error
        return self.result


@pytest.mark.parametrize(
    "arch",
    [
        bn.x86_64_arch(),
        _Arch(error=RuntimeError("broken plugin")),
        _Arch(None),
        _Arch(5),
        _Arch(("only one",)),
        _Arch(([], "x")),
        _Arch(([bn.InstructionTextToken(T.TextToken, "x")], None)),
        _Arch((5, 1)),  # the token list is not iterable
        _Arch(([bn.InstructionTextToken(T.TextToken, "x")], float("inf"))),  # int() raises OverflowError
    ],
)
def test_disassemble_failures_give_no_tokens(arch):
    assert adapter.disassemble(arch, bytes.fromhex("0f0b"), X64_BASE) == ((), 0)


def test_disassemble_caps_the_token_count():
    arch = _Arch(([bn.InstructionTextToken(T.TextToken, "x")] * (MAX_TOKENS + 1), 1))
    with pytest.raises(ParseError):
        adapter.disassemble(arch, b"\x90", X64_BASE)


# ------------------------------------------------------- functions and sites


def test_function_at_prefers_the_lowest_start(x64):
    outer = x64.bv.add_function(X64_BASE - 0x100, 0x110)  # 0x400f00 up to 0x401010
    assert adapter.function_at(x64.bv, MOV_EAX) is outer
    assert adapter.function_at(x64.bv, RETN) is x64.func


def test_function_at_without_a_function(x64):
    with pytest.raises(adapter.ActionError, match="no function contains 0x500000"):
        adapter.function_at(x64.bv, 0x500000)


def test_function_at_when_the_lookup_fails():
    class Broken:
        def get_functions_containing(self, address):
            raise RuntimeError("database closed")

    with pytest.raises(adapter.ActionError, match="database closed"):
        adapter.function_at(Broken(), 0)


def test_instruction_site(x64):
    site = adapter.instruction_site(x64.bv, MOV_MEM)
    assert site.data == bytes.fromhex("c745f810000000") and site.length == 7
    assert site.function is x64.func and site.arch is x64.arch and site.view is x64.bv
    assert render_tokens(site.tokens) == "mov     dword [rbp-0x8], 0x10"
    assert [(op.value, op.operand, op.in_memory) for op in site.operands] == [(2**64 - 8, 0, True), (0x10, 1, False)]


def test_instruction_site_needs_a_valid_instruction():
    program = make_program(bytes.fromhex("0f0b90"))
    with pytest.raises(adapter.ActionError, match="no valid instruction"):
        adapter.instruction_site(program.bv, X64_BASE)


def test_instruction_site_needs_an_architecture(x64):
    x64.func.arch = None
    x64.bv.arch = None
    with pytest.raises(adapter.ActionError, match="no architecture"):
        adapter.instruction_site(x64.bv, MOV_EAX)


def test_instruction_site_falls_back_to_the_view_architecture(x64):
    x64.func.arch = None
    assert adapter.instruction_site(x64.bv, MOV_EAX).arch is x64.arch


def test_instruction_site_with_unreadable_bytes(x64, monkeypatch):
    monkeypatch.setattr(x64.bv, "get_instruction_length", lambda address, arch=None: 5)
    monkeypatch.setattr(x64.bv, "read", lambda address, length: b"\xb8")
    with pytest.raises(adapter.ActionError, match="cannot be read"):
        adapter.instruction_site(x64.bv, MOV_EAX)
    monkeypatch.setattr(x64.bv, "read", lambda address, length: None)
    with pytest.raises(adapter.ActionError, match="cannot be read"):
        adapter.instruction_site(x64.bv, MOV_EAX)
    monkeypatch.setattr(x64.bv, "read", lambda address, length: "b801000000")
    with pytest.raises(adapter.ActionError, match="cannot be read"):
        adapter.instruction_site(x64.bv, MOV_EAX)

    def boom(address, length):
        raise RuntimeError("unmapped")

    monkeypatch.setattr(x64.bv, "read", boom)
    with pytest.raises(adapter.ActionError, match="cannot be read"):
        adapter.instruction_site(x64.bv, MOV_EAX)


def test_instruction_site_when_the_length_lookup_fails(x64, monkeypatch):
    def boom(address, arch=None):
        raise RuntimeError("no analysis")

    monkeypatch.setattr(x64.bv, "get_instruction_length", boom)
    with pytest.raises(adapter.ActionError, match="no valid instruction"):
        adapter.instruction_site(x64.bv, MOV_EAX)


def test_instruction_site_rejects_absurd_lengths(x64, monkeypatch):
    monkeypatch.setattr(x64.bv, "get_instruction_length", lambda address, arch=None: 65)
    with pytest.raises(adapter.ActionError, match="longer than 64"):
        adapter.instruction_site(x64.bv, MOV_EAX)


def test_instruction_site_needs_a_consistent_disassembly(x64, monkeypatch):
    original = x64.arch.get_instruction_text
    monkeypatch.setattr(x64.bv, "get_instruction_length", lambda address, arch=None: 5)
    monkeypatch.setattr(x64.arch, "get_instruction_text", lambda data, addr: (original(data, addr)[0], 4))
    with pytest.raises(adapter.ActionError, match="cannot be disassembled"):
        adapter.instruction_site(x64.bv, MOV_EAX)
    monkeypatch.setattr(x64.arch, "get_instruction_text", lambda data, addr: ([], 5))
    with pytest.raises(adapter.ActionError, match="cannot be disassembled"):
        adapter.instruction_site(x64.bv, MOV_EAX)


# ---------------------------------------------------------- display cycling

# 0x1 (4 bytes): hex is what the default shows, signed_hex reads the same, unsigned like signed,
# and it is neither a character nor a float.
BOOL_CYCLE = ["signed", "binary", "octal", "enum", "hex", "signed"]


def test_cycle_forward_through_every_display_of_a_bool_constant(x64):
    seen = [adapter.cycle_display_at(x64.bv, MOV_EAX, never_choose).current for _ in BOOL_CYCLE]
    assert seen == BOOL_CYCLE
    calls = x64.func.display_calls
    assert {call[:3] for call in calls} == {(MOV_EAX, 1, 1)}
    assert [call[3] for call in calls] == [
        D.SignedDecimalDisplayType,
        D.BinaryDisplayType,
        D.UnsignedOctalDisplayType,
        D.EnumerationDisplayType,
        D.UnsignedHexadecimalDisplayType,
        D.SignedDecimalDisplayType,
    ]
    type_id = x64.bv.get_type_id("QA_BOOL")
    assert type_id and calls[3][4] == type_id
    assert all(call[4] is None for index, call in enumerate(calls) if index != 3)


def test_cycle_backward(x64):
    seen = [adapter.cycle_display_at(x64.bv, MOV_EAX, never_choose, forward=False).current for _ in BOOL_CYCLE]
    assert seen == ["enum", "octal", "binary", "signed", "hex", "enum"]


def test_cycle_steps_over_enum_for_other_values(x64):
    seen = [adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current for _ in range(5)]
    assert seen == ["signed", "binary", "octal", "hex", "signed"]
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose, forward=False).current == "hex"
    assert x64.bv.get_type_by_name("QA_BOOL") is None


def test_every_step_changes_what_the_constant_shows(x64):
    from quick_actions.core.display_cycle import render_display

    shown = "0x10"
    for _ in range(8):
        change = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
        text = render_display(change.current, 0x10, 4)
        assert text != shown
        shown = text


def test_a_negative_displacement_starts_after_its_default_signed_hex(x64):
    first = adapter.cycle_display_at(x64.bv, MOV_MEM, Prompts(choices=[0]).choose)
    assert first.operand.in_memory and (first.previous, first.current) == (None, "signed")
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, never_choose).current == "unsigned"
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, never_choose).current == "complement_hex"


def test_cycle_reports_the_previous_display(x64):
    first = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    second = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert (first.previous, first.current) == (None, "signed")
    assert (second.previous, second.current) == ("signed", "binary")
    assert second.address == ADD_ESP and second.operand.value == 0x10 and second.il is None


def test_cycle_continues_from_a_display_chosen_elsewhere(x64):
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.SignedHexadecimalDisplayType, x64.arch)
    change = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert (change.previous, change.current) == ("signed_hex", "signed")
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.PointerDisplayType, x64.arch)
    change = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert (change.previous, change.current) == ("pointer", "hex")
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.UnsignedComplementHexadecimalDisplayType, x64.arch)
    change = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert (change.previous, change.current) == ("complement_hex", "binary")


def test_cycle_follows_a_custom_order(x64):
    order = ("hex", "signed")
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose, order=order).current == "signed"
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose, order=order).current == "hex"
    with pytest.raises(adapter.ActionError, match="no display of the cycle changes how 0x10"):
        adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose, order=("hex", "signed_hex"))


def test_cycle_offers_char_and_float_only_where_they_apply():
    # mov eax, 0x41424344 ('ABCD') ; mov eax, 0x3f800000 (1.0f)
    program = make_program(bytes.fromhex("b844434241" "b80000803f"))
    seen = [adapter.cycle_display_at(program.bv, X64_BASE, never_choose).current for _ in range(4)]
    assert seen == ["signed", "char", "inverted_char", "binary"]
    order = ("hex", "float")
    assert adapter.cycle_display_at(program.bv, X64_BASE + 5, never_choose, order=order).current == "float"


def test_cycle_tolerates_a_failing_display_lookup(x64, monkeypatch):
    def boom(*args):
        raise RuntimeError("stale function")

    monkeypatch.setattr(x64.func, "get_int_display_type", boom)
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current == "signed"


def test_cycle_understands_raw_display_numbers(x64, monkeypatch):
    monkeypatch.setattr(x64.func, "get_int_display_type", lambda *args: int(D.BinaryDisplayType))
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current == "octal"
    monkeypatch.setattr(x64.func, "get_int_display_type", lambda *args: 999)
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current == "signed"


def test_an_enumeration_lookup_that_fails_is_ignored(x64, monkeypatch):
    x64.func.set_int_display_type(MOV_EAX, 1, 1, D.EnumerationDisplayType, x64.arch)

    def boom(*args):
        raise RuntimeError("no type")

    monkeypatch.setattr(x64.func, "get_int_enum_display_typeid", boom)
    change = adapter.cycle_display_at(x64.bv, MOV_EAX, never_choose)
    assert (change.previous, change.current, change.replaced_enum) == ("enum", "hex", "")


def test_the_prompt_names_the_instruction_and_the_disassembly_operands(x64):
    prompts = Prompts(choices=[1])
    first = adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    prompt, labels = prompts.asked[0]
    assert labels == ["-0x8 (memory operand 1)", "0x10 (operand 2)"]
    assert "'mov dword [rbp-0x8], 0x10' at 0x401008" in prompt and "disassembly" in prompt
    assert (first.operand.value, first.operand.operand) == (0x10, 1)


def test_repeated_presses_at_one_instruction_keep_the_chosen_constant(x64):
    prompts = Prompts(choices=[1])
    first = adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    second = adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    reset = adapter.reset_display_at(x64.bv, MOV_MEM, prompts.choose)
    assert len(prompts.asked) == 1
    assert second.operand == first.operand == reset.operand and second.current == "binary"


def test_the_choice_is_forgotten_once_another_instruction_is_used(x64):
    # The memory holds only the constant of the display command just before, at the same address.
    prompts = Prompts(choices=[1, 0])
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    adapter.cycle_display_at(x64.bv, MOV_EAX, prompts.choose)
    again = adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    assert len(prompts.asked) == 2 and again.operand.in_memory


def test_the_choice_is_forgotten_after_other_commands(x64):
    prompts = Prompts(choices=[1, 0])
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    adapter.forget_operand_choice(x64.bv)
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose).operand.in_memory
    assert len(prompts.asked) == 2


def test_choose_constant_switches_the_remembered_constant(x64):
    prompts = Prompts(choices=[1, 0])
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    chosen = adapter.choose_constant_at(x64.bv, MOV_MEM, prompts.choose)
    assert chosen.in_memory and len(prompts.asked) == 2
    assert "show as BOOL" in prompts.asked[1][0]
    assert adapter.reset_display_at(x64.bv, MOV_MEM, prompts.choose).operand.in_memory
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose).operand.in_memory
    assert len(prompts.asked) == 2


def test_choose_constant_with_one_or_no_constant(x64):
    assert adapter.choose_constant_at(x64.bv, ADD_ESP, never_choose).value == 0x10
    assert x64.bv.session_data["quick_actions.operand"] == (ADD_ESP, 4, 0x10)
    with pytest.raises(adapter.ActionError, match="no integer constant"):
        adapter.choose_constant_at(x64.bv, NOP, never_choose)
    with pytest.raises(adapter.Cancelled):
        adapter.choose_constant_at(x64.bv, MOV_MEM, Prompts(choices=[None]).choose)


def test_a_corrupted_choice_memory_is_ignored(x64):
    for junk in ("corrupted", (MOV_MEM, 1), (MOV_MEM, "x", 2), {MOV_MEM: (8, 0x10)}):
        x64.bv.session_data["quick_actions.operand"] = junk
        prompts = Prompts(choices=[0])
        adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
        assert len(prompts.asked) == 1
        assert x64.bv.session_data["quick_actions.operand"] == (MOV_MEM, 5, 2**64 - 8)


@pytest.mark.parametrize("answer", [None, 2, -1, True, "0"])
def test_dismissed_or_invalid_choices_cancel(x64, answer):
    with pytest.raises(adapter.Cancelled):
        adapter.cycle_display_at(x64.bv, MOV_MEM, Prompts(choices=[answer]).choose)
    assert x64.func.display_calls == []


def test_without_session_data_the_choice_is_not_remembered(x64):
    x64.bv.session_data = None
    prompts = Prompts(choices=[0, 0])
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    assert len(prompts.asked) == 2


def test_a_broken_session_store_is_ignored(x64):
    class Store:
        def get(self, key):
            raise RuntimeError("closed")

        def __setitem__(self, key, value):
            raise RuntimeError("closed")

    x64.bv.session_data = Store()
    prompts = Prompts(choices=[0])
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose).operand.in_memory


def test_display_changes_are_undoable(x64):
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert displays(x64, ADD_ESP, 0x10, 1) == D.BinaryDisplayType
    x64.bv.undo()
    assert displays(x64, ADD_ESP, 0x10, 1) == D.SignedDecimalDisplayType
    x64.bv.undo()
    assert displays(x64, ADD_ESP, 0x10, 1) == D.DefaultIntegerDisplayType
    assert x64.bv.transactions == ["begin", "commit", "begin", "commit"]


def test_a_failing_display_change_is_reverted(x64, monkeypatch):
    def boom(*args):
        raise RuntimeError("core refused")

    monkeypatch.setattr(x64.func, "set_int_display_type", boom)
    with pytest.raises(RuntimeError):
        adapter.cycle_display_at(x64.bv, MOV_EAX, never_choose, forward=False)
    assert x64.bv.transactions[-1] == "revert"
    assert x64.bv.get_type_by_name("QA_BOOL") is None


# ---------------------------------------------- the cursor, functions and blocks


def integer_token(value, text=None, size=4, expr=None, kind=T.IntegerToken):
    token = bn.InstructionTextToken(kind, text or f"{value:#x}", value, size)
    if expr is not None:
        token.il_expr_index = expr
    return token


def test_the_integer_under_the_cursor_is_used_without_asking(x64):
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(0x10))
    change = adapter.cycle_display_at(x64.bv, MOV_MEM, never_choose, cursor=cursor)
    assert change.operand.value == 0x10 and not change.operand.in_memory
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(2**64 - 8, "-0x8", 8))
    assert adapter.reset_display_at(x64.bv, MOV_MEM, never_choose, cursor=cursor).operand.in_memory
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(-8, "-0x8", 8))  # a signed token value
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, never_choose, cursor=cursor).operand.in_memory


def test_a_cursor_token_that_matches_no_constant_falls_back_to_asking(x64):
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(0x99))
    prompts = Prompts(choices=[1])
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose, cursor=cursor).operand.value == 0x10
    assert len(prompts.asked) == 1
    assert prompts.asked[0][0].startswith("0x99 under the cursor is not a constant of this instruction. Choose")
    other = adapter.Cursor(x64.func, "disassembly", token=bn.InstructionTextToken(T.RegisterToken, "rbp"))
    assert other.token_kind == "other"
    prompts = Prompts(choices=[0])
    assert adapter.cycle_display_at(x64.bv, MOV_EAX, prompts.choose, cursor=other).operand.value == 1


def test_a_mismatching_cursor_token_never_picks_the_only_constant_silently(x64):
    # 'mov eax, 0x1' has one constant; the cursor says 0x99, so the user is asked instead of 0x1 being changed.
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(0x99))
    prompts = Prompts(choices=[0])
    change = adapter.cycle_display_at(x64.bv, MOV_EAX, prompts.choose, cursor=cursor)
    assert change.operand.value == 1 and prompts.asked[0][1] == ["0x1 (operand 2)"]
    with pytest.raises(adapter.Cancelled):
        adapter.reset_display_at(x64.bv, MOV_EAX, Prompts(choices=[None]).choose, cursor=cursor)
    # A remembered choice does not override what the cursor points at either.
    adapter.choose_constant_at(x64.bv, MOV_MEM, Prompts(choices=[1]).choose)
    prompts = Prompts(choices=[0])
    assert adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose, cursor=cursor).operand.in_memory
    assert len(prompts.asked) == 1


def test_a_cursor_token_with_a_repeated_value_asks_between_the_matches():
    # mov dword [rbp+0x10], 0x10: both constants are 0x10.
    program = make_program(bytes.fromhex("c7451010000000"))
    prompts = Prompts(choices=[1])
    cursor = adapter.Cursor(program.func, "disassembly", token=integer_token(0x10))
    change = adapter.cycle_display_at(program.bv, X64_BASE, prompts.choose, cursor=cursor)
    assert len(prompts.asked[0][1]) == 2 and not change.operand.in_memory


def il_program(level="mlil", tokens=None, address=MOV_EAX):
    program = make_program()
    line = tokens or [
        bn.InstructionTextToken(T.LocalVariableToken, "x"),
        bn.InstructionTextToken(T.TextToken, " = foo("),
        integer_token(0x1, expr=3),
        bn.InstructionTextToken(T.OperandSeparatorToken, ", "),
        integer_token(0x2A, expr=4),
        bn.InstructionTextToken(T.TextToken, ")"),
    ]
    program.func.il_lines[level][address] = line
    return program


@pytest.mark.parametrize("level", ["llil", "mlil", "hlil"])
def test_il_constants_are_cycled_on_their_il_line(level):
    program = il_program(level)
    cursor = adapter.Cursor(program.func, level, instr_index=0, token=integer_token(0x2A, expr=4))
    change = adapter.cycle_display_at(program.bv, MOV_EAX, never_choose, cursor=cursor)
    assert change.il == level and change.operand.operand == 1 and change.operand.value == 0x2A
    assert program.func.display_calls == [(MOV_EAX, 0x2A, 1, D.SignedDecimalDisplayType, None)]
    first = adapter.Cursor(program.func, level, instr_index=0, token=integer_token(0x1, expr=3))
    change = adapter.display_as_bool_at(program.bv, MOV_EAX, never_choose, cursor=first)
    assert change.il == level and change.operand.operand == 0
    reset = adapter.reset_display_at(program.bv, MOV_EAX, never_choose, cursor=cursor)
    assert reset.previous == "signed" and reset.current is None


UNLOCATABLE = [
    dict(instr_index=7, token=(0x2A, 4)),  # no such IL instruction
    dict(instr_index=0, token=(0x55, 4)),  # not on the IL line
    dict(instr_index=0, token=(0x2A, 9)),  # another expression of the line
    dict(instr_index=None, token=(0x2A, None)),  # no IL line known
]


@pytest.mark.parametrize("where", UNLOCATABLE, ids=["no-instruction", "not-on-line", "other-expr", "no-line"])
@pytest.mark.parametrize("command", ["cycle", "reset", "bool"])
def test_il_constants_that_cannot_be_located_are_refused_not_retargeted(where, command):
    # The cursor is on an IL integer that is neither on its IL line nor in 'mov eax, 0x1':
    # changing 0x1 instead would change a constant the user is not looking at.
    program = il_program()
    value, expr = where["token"]
    cursor = adapter.Cursor(program.func, "mlil", instr_index=where["instr_index"], token=integer_token(value, expr=expr))
    action = {
        "cycle": adapter.cycle_display_at,
        "reset": adapter.reset_display_at,
        "bool": adapter.display_as_bool_at,
    }[command]
    with pytest.raises(adapter.ActionError) as info:
        action(program.bv, MOV_EAX, never_choose, cursor=cursor)
    message = str(info.value)
    assert f"the constant {value:#x} under the cursor cannot be found on its MLIL line" in message
    assert "'mov eax, 0x1' at 0x401000 does not have it; nothing was changed" in message
    assert program.func.display_calls == []


def test_a_long_token_before_an_il_constant_does_not_hide_it():
    # printf("<2000 characters>", 5): only the token kinds before the constant matter, so a
    # string longer than core tokens accept does not stop the display commands.
    program = il_program(
        "hlil",
        tokens=[
            bn.InstructionTextToken(T.TextToken, "printf("),
            bn.InstructionTextToken(T.StringToken, '"' + "A" * 2000 + '"'),
            bn.InstructionTextToken(T.OperandSeparatorToken, ", "),
            integer_token(5, expr=4),
            bn.InstructionTextToken(T.TextToken, ")"),
        ],
    )
    cursor = adapter.Cursor(program.func, "hlil", instr_index=0, token=integer_token(5, expr=4))
    change = adapter.cycle_display_at(program.bv, MOV_EAX, never_choose, cursor=cursor)
    assert change.il == "hlil" and change.operand.operand == 1 and change.operand.value == 5
    assert program.func.display_calls == [(MOV_EAX, 5, 1, D.SignedDecimalDisplayType, None)]


def test_an_unlocated_il_constant_shown_by_the_instruction_uses_that_operand():
    # 0x1 is not found on the IL line (no line index), but the instruction has it: that is the constant meant.
    program = il_program()
    cursor = adapter.Cursor(program.func, "mlil", instr_index=None, token=integer_token(0x1))
    change = adapter.cycle_display_at(program.bv, MOV_EAX, never_choose, cursor=cursor)
    assert change.il is None and change.operand.value == 1
    assert program.func.display_calls == [(MOV_EAX, 1, 1, D.SignedDecimalDisplayType, None)]


def test_il_lines_that_cannot_be_read_use_the_disassembly_only_for_its_own_constants(monkeypatch):
    program = il_program("hlil")

    class Broken:
        @property
        def lines(self):
            raise RuntimeError("stale")

    class IL:
        def __getitem__(self, index):
            return Broken()

    monkeypatch.setattr(type(program.func), "hlil_if_available", property(lambda self: IL()))
    cursor = adapter.Cursor(program.func, "hlil", instr_index=0, token=integer_token(0x1, expr=3))
    assert adapter.cycle_display_at(program.bv, MOV_EAX, never_choose, cursor=cursor).il is None
    cursor = adapter.Cursor(program.func, "hlil", instr_index=0, token=integer_token(0x2A, expr=4))
    with pytest.raises(adapter.ActionError, match="cannot be found on its HLIL line"):
        adapter.cycle_display_at(program.bv, MOV_EAX, never_choose, cursor=cursor)


def test_an_il_constant_that_is_not_bool_is_refused():
    program = il_program()
    cursor = adapter.Cursor(program.func, "mlil", instr_index=0, token=integer_token(0x2A, expr=4))
    with pytest.raises(adapter.ActionError, match=r"the constant 0x2a under the cursor at 0x401000 is not equal to 0 or 1"):
        adapter.display_as_bool_at(program.bv, MOV_EAX, never_choose, cursor=cursor)
    assert program.func.display_calls == [] and program.bv.get_type_by_name("QA_BOOL") is None


def test_a_disassembly_constant_that_is_not_bool_is_refused(x64):
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(0x10))
    with pytest.raises(adapter.ActionError, match=r"the constant 0x10 under the cursor at 0x401008 is not equal to 0 or 1"):
        adapter.display_as_bool_at(x64.bv, MOV_MEM, never_choose, cursor=cursor)
    # mov dword [rbp-0x8], 0x1: the cursor is on -0x8, not on the 0x1 that could be shown as TRUE.
    program = make_program(bytes.fromhex("c745f801000000"))
    cursor = adapter.Cursor(program.func, "disassembly", token=integer_token(2**64 - 8, "-0x8", 8))
    with pytest.raises(adapter.ActionError, match=r"the constant -0x8 under the cursor at 0x401000 is not equal to 0 or 1"):
        adapter.display_as_bool_at(program.bv, X64_BASE, never_choose, cursor=cursor)
    assert program.func.display_calls == []
    on_one = adapter.Cursor(program.func, "disassembly", token=integer_token(1))
    assert adapter.display_as_bool_at(program.bv, X64_BASE, never_choose, cursor=on_one).operand.value == 1


def test_display_changes_reach_every_function_containing_the_instruction(x64):
    outer = x64.bv.add_function(X64_BASE - 0x100, 0x110)  # 0x400f00 up to 0x401010
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert displays(x64, ADD_ESP, 0x10, 1) == D.SignedDecimalDisplayType
    assert outer.get_int_display_type(ADD_ESP, 0x10, 1, x64.arch) == D.SignedDecimalDisplayType
    x64.bv.undo()
    assert outer.display_types == {} and x64.func.display_types == {}


def test_the_function_shown_in_the_view_is_read_first(x64):
    outer = x64.bv.add_function(X64_BASE - 0x100, 0x110)
    outer.set_int_display_type(ADD_ESP, 0x10, 1, D.BinaryDisplayType, x64.arch)
    cursor = adapter.Cursor(x64.func, "disassembly")
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose, cursor=cursor).previous is None
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).previous == "signed"
    assert adapter.function_at(x64.bv, MOV_EAX) is outer
    assert adapter.function_at(x64.bv, MOV_EAX, cursor) is x64.func
    assert adapter.function_at(x64.bv, MOV_EAX, adapter.Cursor(object())) is outer


def test_function_comparison_never_raises(x64):
    class Odd:
        def __eq__(self, other):
            raise RuntimeError("no handle")

    assert adapter.function_at(x64.bv, MOV_EAX, adapter.Cursor(Odd())) is x64.func


def test_a_cursor_inside_an_instruction_uses_that_instruction(x64):
    site = adapter.instruction_site(x64.bv, MOV_MEM + 3)
    assert site.address == MOV_MEM and site.length == 7
    change = adapter.cycle_display_at(x64.bv, ADD_ESP + 2, never_choose)
    assert change.address == ADD_ESP


def test_the_basic_block_architecture_decodes_the_instruction(x64):
    # An AArch64 block inside an x86-64 function, as with ARM/Thumb interworking.
    a64 = bn.aarch64_arch()
    code = (0x52800000 | (0x10 << 5)).to_bytes(4, "little")
    program = make_program(X64_CODE + code)
    program.func.blocks = [
        bn.FakeBasicBlock(program.func, X64_BASE, X64_BASE + 0x27, program.arch),
        bn.FakeBasicBlock(program.func, X64_BASE + 0x27, X64_BASE + 0x2B, a64),
    ]
    site = adapter.instruction_site(program.bv, X64_BASE + 0x27)
    assert site.arch is a64 and site.text == "mov w0, #0x10"
    adapter.cycle_display_at(program.bv, X64_BASE + 0x27, never_choose)
    assert ("aarch64", X64_BASE + 0x27, 0x10, 1) in program.func.display_types


def test_block_lookups_that_fail_fall_back_to_the_function(x64, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("no blocks")

    monkeypatch.setattr(x64.bv, "get_basic_blocks_at", boom)
    assert adapter.instruction_site(x64.bv, MOV_MEM + 3).address == MOV_MEM
    monkeypatch.setattr(x64.func, "get_basic_block_at", boom)
    assert adapter.instruction_site(x64.bv, MOV_MEM).address == MOV_MEM
    assert adapter.instruction_site(x64.bv, MOV_MEM).arch is x64.arch


def test_an_instruction_start_lookup_that_fails_keeps_the_address(x64, monkeypatch):
    class Block:
        function = x64.func
        arch = x64.arch

        def get_instruction_containing_address(self, address):
            raise RuntimeError("no")

    monkeypatch.setattr(x64.bv, "get_basic_blocks_at", lambda address: [Block()])
    assert adapter.instruction_site(x64.bv, MOV_MEM).address == MOV_MEM


def test_cursor_properties():
    assert adapter.Cursor().token_kind == "" and not adapter.Cursor().in_il
    assert adapter.Cursor(view="hlil").in_il and not adapter.Cursor(view="disassembly").in_il
    assert adapter.Cursor(token=integer_token(1, kind=T.PossibleAddressToken)).token_kind == "integer"
    assert adapter.Cursor(token=bn.InstructionTextToken(T.DataSymbolToken, "data_10", 0x10)).token_kind == "data"
    assert adapter.Cursor(token=integer_token(1)).expr_index is None
    assert adapter.Cursor(token=integer_token(1, expr=5)).expr_index == 5


# ------------------------------------------------------------ boolean display


def test_display_as_bool(x64):
    change = adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert (change.previous, change.current) == (None, "enum")
    type_id = x64.bv.get_type_id("QA_BOOL")
    assert x64.func.display_types[("x86_64", MOV_EAX, 1, 1)] == (D.EnumerationDisplayType, type_id)
    qa_bool = x64.bv.get_type_by_name("QA_BOOL")
    assert isinstance(qa_bool, bn.EnumerationType) and qa_bool.width == 4
    assert [(member.name, member.value) for member in qa_bool.members] == [("FALSE", 0), ("TRUE", 1)]


def test_display_as_bool_defines_the_type_once(x64, monkeypatch):
    defined = []
    original = x64.bv.define_user_type
    monkeypatch.setattr(x64.bv, "define_user_type", lambda name, t: (defined.append(name), original(name, t)))
    adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    adapter.display_as_bool_at(x64.bv, PUSH_0, never_choose)
    assert defined == ["QA_BOOL"]
    assert x64.func.display_types[("x86_64", PUSH_0, 0, 0)][1] == x64.bv.get_type_id("QA_BOOL")


def test_display_as_bool_needs_a_0_or_1_constant(x64):
    with pytest.raises(adapter.ActionError, match="no constant equal to 0 or 1"):
        adapter.display_as_bool_at(x64.bv, ADD_ESP, never_choose)
    with pytest.raises(adapter.ActionError, match="0x401025 has no constant equal to 0 or 1"):
        adapter.display_as_bool_at(x64.bv, NOP, never_choose)


def test_display_as_bool_only_offers_bool_constants():
    program = make_program(bytes.fromhex("c745f801000000"))  # mov dword [rbp-0x8], 0x1
    change = adapter.display_as_bool_at(program.bv, X64_BASE, never_choose)
    assert change.operand.value == 1 and not change.operand.in_memory


@pytest.mark.parametrize(
    "existing",
    [
        bn.Type.enumeration(members=[("NO", 0), ("YES", 1)]),
        bn.Type.enumeration(members=[("FALSE", 0), ("TRUE", 1), ("FILE_NOT_FOUND", 2)]),
        bn.Type(bn.TypeClass.IntegerTypeClass, 4),
    ],
)
def test_display_as_bool_leaves_a_foreign_qa_bool_alone(x64, existing):
    x64.bv.define_user_type("QA_BOOL", existing)
    with pytest.raises(adapter.ActionError, match="already exists"):
        adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert x64.bv.get_type_by_name("QA_BOOL") is existing
    assert x64.func.display_types == {}


def test_display_as_bool_reuses_an_equivalent_type(x64):
    existing = bn.Type.enumeration(members=[bn.EnumerationMember("TRUE", 1), bn.EnumerationMember("FALSE", 0)])
    x64.bv.define_user_type("QA_BOOL", existing)
    type_id = x64.bv.get_type_id("QA_BOOL")
    adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert x64.bv.get_type_by_name("QA_BOOL") is existing
    assert x64.func.display_types[("x86_64", MOV_EAX, 1, 1)][1] == type_id


def test_tuple_members_and_raw_type_classes_are_understood():
    class Existing:
        type_class = int(bn.TypeClass.EnumerationTypeClass)
        members = [("FALSE", 0), ("TRUE", 1)]

    class View:
        def get_type_by_name(self, name):
            return Existing()

        def get_type_id(self, name):
            return "id-1"

    assert adapter.ensure_bool_enum(View()) == "id-1"


@pytest.mark.parametrize("members", [5, object()])
def test_an_enumeration_with_unreadable_members_is_foreign(members):
    class Existing:
        type_class = bn.TypeClass.EnumerationTypeClass

    Existing.members = members

    class View:
        def get_type_by_name(self, name):
            return Existing()

    with pytest.raises(adapter.ActionError, match="already exists"):
        adapter.ensure_bool_enum(View())


def test_display_as_bool_without_a_type_id(x64, monkeypatch):
    monkeypatch.setattr(x64.bv, "get_type_id", lambda name: "")
    with pytest.raises(adapter.ActionError, match="could not be defined"):
        adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert x64.bv.get_type_by_name("QA_BOOL") is None  # the transaction was reverted


def test_reset_display(x64):
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    change = adapter.reset_display_at(x64.bv, ADD_ESP, never_choose)
    assert (change.previous, change.current) == ("binary", None)
    assert x64.func.display_calls[-1][3] == D.DefaultIntegerDisplayType
    assert displays(x64, ADD_ESP, 0x10, 1) == D.DefaultIntegerDisplayType


def test_the_first_bool_display_reports_the_new_type(x64):
    first = adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    second = adapter.display_as_bool_at(x64.bv, PUSH_0, never_choose)
    assert first.defined_type and not second.defined_type
    cycled = adapter.cycle_display_at(x64.bv, PUSH_0, never_choose)
    assert not cycled.defined_type


def test_replacing_another_enumeration_is_reported(x64):
    x64.bv.define_user_type("Mode", bn.Type.enumeration(members=[("OFF", 0), ("ON", 1)]))
    mode = x64.bv.get_type_id("Mode")
    x64.func.set_int_display_type(MOV_EAX, 1, 1, D.EnumerationDisplayType, x64.arch, mode)
    change = adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert change.replaced_enum == "Mode" and change.previous == "enum"
    again = adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert again.replaced_enum == ""  # QA_BOOL replacing itself is not worth a note
    x64.func.set_int_display_type(MOV_EAX, 1, 1, D.EnumerationDisplayType, x64.arch, mode)
    cycled = adapter.cycle_display_at(x64.bv, MOV_EAX, never_choose)
    assert cycled.replaced_enum == "Mode" and cycled.current == "hex"


def test_an_unnamed_enumeration_is_described_generically(x64, monkeypatch):
    x64.bv.define_user_type("Mode", bn.Type.enumeration(members=[("OFF", 0), ("ON", 1)]))
    x64.func.set_int_display_type(MOV_EAX, 1, 1, D.EnumerationDisplayType, x64.arch, x64.bv.get_type_id("Mode"))

    def boom(type_id):
        raise RuntimeError("gone")

    monkeypatch.setattr(x64.bv, "get_type_name_by_id", boom)
    monkeypatch.setattr(x64.bv, "get_type_id", lambda name: (_ for _ in ()).throw(RuntimeError("no")))
    assert adapter.reset_display_at(x64.bv, MOV_EAX, never_choose).previous == "enum"
    with pytest.raises(RuntimeError):
        adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)


def test_bool_display_with_several_bool_constants_asks():
    program = make_program(bytes.fromhex("c745010100000000")[:7])  # mov dword [rbp+0x1], 0x1
    prompts = Prompts(choices=[0])
    change = adapter.display_as_bool_at(program.bv, X64_BASE, prompts.choose)
    assert change.operand.in_memory and prompts.asked[0][1] == ["+0x1 (memory operand 1)", "0x1 (operand 2)"]


# ------------------------------------------------------------ constant editing


def edit(program, address, value, choose=never_choose, **options):
    return adapter.edit_constant_at(program.bv, address, choose, lambda operand: value, **options)


def test_edit_in_place(x64):
    result = edit(x64, MOV_EAX, 0x12345678)
    assert result.method == adapter.EDIT_IN_PLACE and result.padding == 0
    assert (result.old_bytes, result.new_bytes) == (bytes.fromhex("b801000000"), bytes.fromhex("b878563412"))
    assert result.new_value == 0x12345678 and result.address == MOV_EAX and result.operand.value == 1
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b878563412")
    assert x64.bv.writes == [(MOV_EAX, bytes.fromhex("b878563412"))]
    x64.bv.undo()
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b801000000")


@pytest.mark.parametrize(
    "address, value, encoding",
    [
        (ADD_ESP, 0x7F, "83c47f"),
        (ADD_ESP, -0x10, "83c4f0"),
        (ADD_ESP, 0xFFFFFF80, "83c480"),
        (MOV_RAX, -1, "48c7c0ffffffff"),
        (MOV_RAX, 0x7FFFFFFF, "48c7c0ffffff7f"),
        (PUSH_0, 0x7F, "6a7f"),
        (PUSH_0, -0x80, "6a80"),
        (RETN_8, 0x10, "c21000"),
        (RETN_8, 0xFFFF, "c2ffff"),
    ],
)
def test_edits_that_fit_in_place(x64, address, value, encoding):
    raw = bytes.fromhex(encoding)
    assert edit(x64, address, value).new_bytes == raw
    assert x64.read(address, len(raw)) == raw


def test_an_equivalent_value_writes_nothing():
    program = make_program(bytes.fromhex("6aff"))  # push -0x1 (0xffffffffffffffff)
    result = edit(program, X64_BASE, -1)
    assert result.method == adapter.EDIT_UNCHANGED and result.new_bytes == result.old_bytes
    assert program.bv.writes == [] and program.bv.transactions == []


def test_sign_extension_mismatches_fall_back_to_reassembly(x64):
    with pytest.raises(adapter.ActionError, match=r"re-assembling 'add esp, 0x80' failed"):
        edit(x64, ADD_ESP, 0x80)
    assert x64.arch.assemble_calls == [("add esp, 0x80", ADD_ESP)]
    assert x64.read(ADD_ESP, 3) == bytes.fromhex("83c410") and x64.bv.writes == []


def test_a_longer_reassembly_is_refused(x64):
    x64.arch.assembly["add esp, 0x80"] = bytes.fromhex("81c480000000")
    with pytest.raises(adapter.ActionError, match="needs 6 bytes where the instruction has 3"):
        edit(x64, ADD_ESP, 0x80)
    assert x64.read(ADD_ESP, 3) == bytes.fromhex("83c410")


@pytest.fixture
def no_bit_fields(monkeypatch):
    """Pretend the bit prober finds nothing, so the re-assembly path is used."""
    monkeypatch.setattr(adapter, "plan_bitfield_edit", lambda *args, **kwargs: ())


def test_pc_relative_targets_are_rewritten_in_place(x64):
    # jmp rel32 holds target - (pc + 5); the bit prober finds the field and its PC bias.
    result = edit(x64, JMP, 0x401030)
    assert result.method == adapter.EDIT_IN_PLACE and result.new_bytes == bytes.fromhex("e90b000000")
    result = edit(x64, CALL, 0x401026)
    assert result.method == adapter.EDIT_IN_PLACE and result.new_bytes == bytes.fromhex("e806000000")
    assert edit(x64, CALL, 0x400000).new_bytes == bytes.fromhex("e8e0efffff")
    assert x64.arch.assemble_calls == []


def test_a_rel8_jump_out_of_range_is_refused():
    program = make_program(bytes.fromhex("eb10" "90" * 0x20))  # jmp 0x401012
    assert edit(program, X64_BASE, X64_BASE + 0x40).new_bytes == bytes.fromhex("eb3e")
    with pytest.raises(adapter.ActionError, match="re-assembling 'jmp 0x401200' failed"):
        edit(program, X64_BASE, X64_BASE + 0x200)


def test_a_shorter_reassembly_is_padded_with_nops(x64, no_bit_fields):
    x64.arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")  # 0x401020 + 2 + 0x0e
    result = edit(x64, JMP, 0x401030)
    assert result.method == adapter.EDIT_REASSEMBLED and result.padding == 3
    assert result.new_bytes == bytes.fromhex("eb0e0f1f00")  # one 3-byte NOP, not three 0x90
    assert x64.read(JMP, 5) == bytes.fromhex("eb0e0f1f00")
    assert x64.read(NOP, 2) == bytes.fromhex("90c3")  # the next instructions are untouched
    assert x64.arch.convert_to_nop_calls == []


def test_a_reassembly_of_the_same_length(x64, no_bit_fields):
    x64.arch.assembly["call 0x401026"] = bytes.fromhex("e806000000")
    result = edit(x64, CALL, 0x401026)
    assert result.method == adapter.EDIT_REASSEMBLED and result.padding == 0
    assert x64.read(CALL, 5) == bytes.fromhex("e806000000")


def test_a_reassembly_is_written_only_after_confirmation(x64, no_bit_fields):
    x64.arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")
    asked = []

    def refuse(site, candidate, padding, text):
        asked.append((site.address, candidate, padding, text))
        return False

    with pytest.raises(adapter.Cancelled):
        edit(x64, JMP, 0x401030, confirm=refuse)
    assert asked == [(JMP, bytes.fromhex("eb0e0f1f00"), 3, "jmp 0x401030")]
    assert x64.bv.writes == []
    result = edit(x64, JMP, 0x401030, confirm=lambda *args: True)
    assert result.method == adapter.EDIT_REASSEMBLED


def test_in_place_edits_are_never_confirmed(x64):
    def explode(*args):
        raise AssertionError("asked")

    assert edit(x64, MOV_EAX, 0x20, confirm=explode).method == adapter.EDIT_IN_PLACE


def test_a_reassembly_that_decodes_differently_is_refused(x64):
    # mov rax, 0x80000000 cannot use the sign-extended imm32; "mov eax" is a different instruction.
    x64.arch.assembly["mov rax, 0x80000000"] = bytes.fromhex("b800000080")
    with pytest.raises(adapter.ActionError, match="do not disassemble to that instruction"):
        edit(x64, MOV_RAX, 0x80000000)
    assert x64.read(MOV_RAX, 7) == bytes.fromhex("48c7c010000000")


def test_reassembly_can_be_turned_off(x64):
    with pytest.raises(adapter.ActionError, match="turned off in the settings"):
        edit(x64, ADD_ESP, 0x80, allow_reassembly=False)
    assert x64.arch.assemble_calls == []


@pytest.mark.parametrize("output", [b"", "83c480", None])
def test_an_assembler_that_returns_no_bytes(x64, monkeypatch, output):
    monkeypatch.setattr(x64.arch, "assemble", lambda code, addr=0: output)
    with pytest.raises(adapter.ActionError, match="produced no bytes"):
        edit(x64, ADD_ESP, 0x80)


def test_unknown_architectures_pad_with_convert_to_nop(no_bit_fields):
    arch = bn.FakeArchitecture("toy64", bn.decode_x86, nop=b"\x90")
    program = make_program(arch=arch)
    arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")
    result = edit(program, JMP, 0x401030)
    assert result.new_bytes == bytes.fromhex("eb0e909090")
    assert arch.convert_to_nop_calls == [(bytes.fromhex("010000"), JMP + 2)]


def test_unknown_architectures_without_nops_are_refused(no_bit_fields):
    arch = bn.FakeArchitecture("toy64", bn.decode_x86, nop=None)
    program = make_program(arch=arch)
    arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")
    with pytest.raises(adapter.ActionError, match="no NOP encoding is known for the toy64"):
        edit(program, JMP, 0x401030)
    assert program.bv.writes == []


def test_nop_padding_prefers_the_core_table():
    arch = bn.x86_64_arch()
    assert adapter.nop_padding(arch, bytes(5), 2, 0x1000) == bytes.fromhex("0f1f00")
    assert adapter.nop_padding(bn.FakeArchitecture("x86_16", bn.decode_x86), bytes(5), 2, 0) == b"\x90" * 3
    assert arch.convert_to_nop_calls == []


def test_nop_padding_with_a_failing_or_wrong_fallback():
    class Arch:
        name = None

        def __init__(self, result):
            self.result = result

        def convert_to_nop(self, data, addr):
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    for result in (RuntimeError("no"), None, b"\x90", "\x90\x90\x90"):
        with pytest.raises(adapter.ActionError, match="no NOP encoding"):
            adapter.nop_padding(Arch(result), bytes(5), 2, 0)
    assert adapter.nop_padding(Arch(b"\xcc\xcc\xcc"), bytes(5), 2, 0) == b"\xcc\xcc\xcc"


def test_big_endian_mips_edits_in_place():
    program = make_program(bytes.fromhex("24020010" "34020010"), arch=bn.mips32_arch())
    assert edit(program, X64_BASE, 0x1234).new_bytes == bytes.fromhex("24021234")
    assert edit(program, X64_BASE + 4, 0xFFFF).new_bytes == bytes.fromhex("3402ffff")
    assert edit(program, X64_BASE, -2).new_bytes == bytes.fromhex("2402fffe")
    with pytest.raises(adapter.ActionError):
        edit(program, X64_BASE, 0x8000)  # addiu sign-extends its 16-bit immediate
    assert program.read(X64_BASE, 4) == bytes.fromhex("2402fffe")


def movz(imm: int) -> bytes:
    return (0x52800000 | (imm << 5)).to_bytes(4, "little")


def test_aarch64_bit_field_immediates_are_edited_in_place():
    # MOVZ keeps imm16 at bits 5-20: not a byte-aligned field, found by probing the bits.
    program = make_program(movz(0x10), arch=bn.aarch64_arch())
    result = edit(program, X64_BASE, 0x1234)
    assert result.method == adapter.EDIT_IN_PLACE and program.read(X64_BASE, 4) == movz(0x1234)
    assert program.arch.assemble_calls == []
    with pytest.raises(adapter.ActionError, match="re-assembling 'mov w0, #0x10000' failed"):
        edit(program, X64_BASE, 0x10000)


def _without_sizes(decoder):
    # A Python-defined architecture may emit IntegerToken without a size (BN defaults it to 0).
    def decode(data, address):
        decoded = decoder(data, address)
        if decoded is None:
            return None
        tokens, length = decoded
        return [bn.InstructionTextToken(t.type, t.text, t.value, 0) for t in tokens], length

    return decode


def sizeless_aarch64_arch():
    return bn.FakeArchitecture(
        "aarch64", _without_sizes(bn.decode_aarch64), address_size=8, max_instr_length=4, nop=bytes.fromhex("1f2003d5")
    )


def sizeless_8bit_arch():
    # An 8-bit target (8-bit integers, 16-bit addresses) whose decoder knows the x86 subset.
    arch = bn.FakeArchitecture("tiny8", _without_sizes(bn.decode_x86), address_size=2, nop=b"\x90")
    arch.default_int_size = 1
    return arch


def test_a_sizeless_constant_is_not_narrowed_to_one_or_two_bytes():
    # 'mov w0, #0xff' with an unknown token size on a 64-bit architecture: -1 is not the
    # byte 0xff of a 32-bit move, and its 16-bit field cannot hold -0x10 of one either.
    for shown, asked in ((0xFF, -1), (0xFFFF, -1), (0x80, -0x80), (0x10, -0x10)):
        program = make_program(movz(shown), arch=sizeless_aarch64_arch())
        with pytest.raises(adapter.ActionError, match=r"re-assembling 'mov w0, #-0x[0-9a-f]+' failed"):
            edit(program, X64_BASE, asked)
        assert program.bv.writes == [] and program.read(X64_BASE, 4) == movz(shown)
    # The register-sized readings still are the same value.
    program = make_program(movz(0x10), arch=sizeless_aarch64_arch())
    assert edit(program, X64_BASE, 0x10).method == adapter.EDIT_UNCHANGED
    assert edit(program, X64_BASE, 0x1234).method == adapter.EDIT_IN_PLACE
    assert program.read(X64_BASE, 4) == movz(0x1234)


@pytest.mark.parametrize(
    "code, value, method, encoding",
    [
        ("b010", -0x10, adapter.EDIT_IN_PLACE, "b0f0"),  # mov al, 0x10
        ("c20200", -2, adapter.EDIT_IN_PLACE, "c2feff"),  # retn 0x2
        ("b0ff", -1, adapter.EDIT_UNCHANGED, "b0ff"),  # mov al, 0xff
        ("b010", 0x20, adapter.EDIT_IN_PLACE, "b020"),
        ("c20200", 0xFFFF, adapter.EDIT_IN_PLACE, "c2ffff"),
    ],
)
def test_a_sizeless_constant_takes_the_widths_of_a_narrow_architecture(code, value, method, encoding):
    # On an 8/16-bit architecture 0xf0 and -0x10 are the same byte, and 0xfffe and -2 the same word.
    program = make_program(bytes.fromhex(code), arch=sizeless_8bit_arch())
    result = edit(program, X64_BASE, value)
    assert result.method == method and result.new_bytes == bytes.fromhex(encoding)
    assert program.read(X64_BASE, len(result.new_bytes)) == bytes.fromhex(encoding)
    assert program.arch.assemble_calls == []


def test_the_edit_widths_of_a_sizeless_constant_come_from_the_architecture():
    sizeless = adapter.IntOperand(0, 0, 0x10, "0x10")
    assert adapter._edit_widths(sizeless, sizeless_8bit_arch()) == (1, 2, 4, 8)
    assert adapter._edit_widths(sizeless, bn.x86_arch()) == (4, 8)
    assert adapter._edit_widths(sizeless, bn.aarch64_arch()) == (4, 8)

    class Odd:
        default_int_size = 3
        address_size = True

    class Raising:
        @property
        def default_int_size(self):
            raise RuntimeError("no architecture")

        address_size = 2

    assert adapter._edit_widths(sizeless, object()) == (4, 8)
    assert adapter._edit_widths(sizeless, Odd()) == (4, 8)
    assert adapter._edit_widths(sizeless, Raising()) == (2, 4, 8)
    sized = adapter.IntOperand(0, 0, 0x10, "0x10", size=1)
    assert adapter._edit_widths(sized, bn.aarch64_arch()) == (1,)


def test_aarch64_bit_field_immediates_can_still_be_reassembled(no_bit_fields):
    program = make_program(movz(0x10), arch=bn.aarch64_arch())
    program.arch.assembly["mov w0, #0x1234"] = movz(0x1234)
    result = edit(program, X64_BASE, 0x1234)
    assert result.method == adapter.EDIT_REASSEMBLED and result.padding == 0
    assert program.read(X64_BASE, 4) == movz(0x1234)


def test_a_negative_displacement_can_become_positive_and_back(x64):
    prompts = Prompts(choices=[0], values=[0x20])
    result = adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert result.method == adapter.EDIT_IN_PLACE and result.new_bytes == bytes.fromhex("c7452010000000")
    site = adapter.instruction_site(x64.bv, MOV_MEM)
    assert site.text == "mov dword [rbp+0x20], 0x10" and site.operands[0].sign == "+"
    prompts = Prompts(choices=[0], values=[-0x30])
    result = adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert result.new_bytes == bytes.fromhex("c745d010000000")
    assert prompts.value_prompts[0].display_text == "+0x20"


def test_a_displacement_that_does_not_fit_is_reassembled_with_a_valid_sign(x64):
    prompts = Prompts(choices=[0], values=[0x1000])
    with pytest.raises(adapter.ActionError, match=r"re-assembling 'mov dword \[rbp\+0x1000\], 0x10' failed"):
        adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)


def test_the_display_type_moves_to_the_new_value(x64):
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.SignedDecimalDisplayType, x64.arch)
    result = edit(x64, ADD_ESP, 0x20)
    assert result.kept_display == "signed"
    assert displays(x64, ADD_ESP, 0x20, 1) == D.SignedDecimalDisplayType
    assert displays(x64, ADD_ESP, 0x10, 1) == D.DefaultIntegerDisplayType
    x64.bv.undo()
    assert displays(x64, ADD_ESP, 0x10, 1) == D.SignedDecimalDisplayType
    assert x64.read(ADD_ESP, 3) == bytes.fromhex("83c410")


def test_a_display_that_no_longer_applies_is_dropped(x64):
    adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose)
    assert edit(x64, MOV_EAX, 0).kept_display == "enum"  # 0 is still FALSE
    assert displays(x64, MOV_EAX, 0, 1) == D.EnumerationDisplayType
    result = edit(x64, MOV_EAX, 5)
    assert result.kept_display is None
    assert x64.func.display_types == {}


def test_another_enumeration_is_kept_for_any_value(x64):
    x64.bv.define_user_type("Mode", bn.Type.enumeration(members=[("OFF", 0), ("ON", 1), ("AUTO", 5)]))
    x64.func.set_int_display_type(MOV_EAX, 1, 1, D.EnumerationDisplayType, x64.arch, x64.bv.get_type_id("Mode"))
    assert edit(x64, MOV_EAX, 5).kept_display == "enum"
    assert x64.func.get_int_enum_display_typeid(MOV_EAX, 5, 1, x64.arch) == x64.bv.get_type_id("Mode")


def test_every_function_keeps_its_display_after_an_edit(x64):
    outer = x64.bv.add_function(X64_BASE - 0x100, 0x110)
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    edit(x64, ADD_ESP, 0x20)
    assert outer.get_int_display_type(ADD_ESP, 0x20, 1, x64.arch) == D.SignedDecimalDisplayType
    assert displays(x64, ADD_ESP, 0x20, 1) == D.SignedDecimalDisplayType


def test_the_integer_under_the_cursor_is_edited_without_asking(x64):
    cursor = adapter.Cursor(x64.func, "disassembly", token=integer_token(0x10))
    prompts = Prompts(values=[0x99])
    adapter.edit_constant_at(x64.bv, MOV_MEM, never_choose, prompts.ask_value, cursor=cursor)
    assert x64.read(MOV_MEM, 7) == bytes.fromhex("c745f899000000")


def test_an_il_only_constant_says_so_and_asks_for_a_disassembly_one():
    program = il_program()
    cursor = adapter.Cursor(program.func, "mlil", instr_index=0, token=integer_token(0x2A, expr=4))
    prompts = Prompts(values=[2])
    notes = []
    adapter.edit_constant_at(program.bv, MOV_EAX, never_choose, prompts.ask_value, cursor=cursor, note=notes.append)
    assert program.read(MOV_EAX, 5) == bytes.fromhex("b802000000")
    expected = "0x2a exists only in the MLIL; Edit Constant changes the disassembly instruction 'mov eax, 0x1' at 0x401000"
    assert notes == [expected]  # told before the value is asked for
    assert bn.logs("info") == [expected]
    matching = adapter.Cursor(program.func, "mlil", instr_index=0, token=integer_token(0x2, expr=3))
    notes.clear()
    adapter.edit_constant_at(program.bv, MOV_EAX, never_choose, lambda operand: 3, cursor=matching, note=notes.append)
    assert program.read(MOV_EAX, 5) == bytes.fromhex("b803000000") and notes == []


def test_the_il_only_note_is_part_of_the_constant_list():
    program = make_program()
    program.func.il_lines["hlil"][MOV_MEM] = [bn.InstructionTextToken(T.TextToken, "*x = "), integer_token(0x99, expr=2)]
    cursor = adapter.Cursor(program.func, "hlil", instr_index=0, token=integer_token(0x99, expr=2))
    prompts = Prompts(choices=[1], values=[0x20])
    adapter.edit_constant_at(program.bv, MOV_MEM, prompts.choose, prompts.ask_value, cursor=cursor)  # no note callback: fine
    prompt, labels = prompts.asked[0]
    assert prompt.startswith("0x99 exists only in the HLIL; Edit Constant changes the disassembly instruction")
    assert labels == ["-0x8 (memory operand 1)", "0x10 (operand 2)"]
    assert program.read(MOV_MEM, 7) == bytes.fromhex("c745f820000000")


def test_the_value_prompt_gets_the_operand_as_shown(x64):
    prompts = Prompts(choices=[0], values=[1])
    adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    (operand,) = prompts.value_prompts
    assert operand.display_text == "-0x8" and operand.effective_value == -8 and operand.size == 8


def test_an_edit_inside_an_instruction_patches_that_instruction(x64):
    result = edit(x64, MOV_EAX + 2, 0x7)
    assert result.address == MOV_EAX and x64.read(MOV_EAX, 5) == bytes.fromhex("b807000000")


def test_symbolic_values_are_evaluated_by_binary_ninja(x64):
    x64.bv.expressions['"memcpy" + 0x4'] = 0x402004
    assert adapter.evaluate_symbolic(x64.bv, '"memcpy" + 0x4', MOV_EAX, ("memcpy",)) == 0x402004
    assert x64.bv.parsed_expressions == [('"memcpy" + 0x4', MOV_EAX)]
    with pytest.raises(adapter.ActionError, match="'nothing' cannot be evaluated"):
        adapter.evaluate_symbolic(x64.bv, "nothing", MOV_EAX)
    x64.bv.expressions["odd"] = "0x10"
    with pytest.raises(adapter.ActionError, match="did not evaluate to an integer"):
        adapter.evaluate_symbolic(x64.bv, "odd", MOV_EAX)


@pytest.mark.parametrize("word, decimal", [("add", 2781), ("beef", 48879), ("face", 64206), ("CAFE", 51966), ("f", 15)])
def test_hex_words_that_are_not_symbols_are_refused(x64, word, decimal):
    # Binary Ninja would read the bare word as the hexadecimal number 0x<word>.
    x64.bv.expressions[f'"{word}"'] = int(word, 16)
    with pytest.raises(adapter.ActionError) as info:
        adapter.evaluate_symbolic(x64.bv, f'"{word}"', MOV_EAX, (word,))
    assert str(info.value) == (
        f"'{word}' is not a symbol in this file; write 0x{word} for the hexadecimal number ({decimal} in decimal)"
    )
    assert x64.bv.parsed_expressions == []  # refused before Binary Ninja is asked


def test_long_hex_words_are_refused_without_a_decimal_value(x64):
    word = "abcdef" * 3
    with pytest.raises(adapter.ActionError, match=r"write 0xabcdef\w+ for the hexadecimal number$"):
        adapter.evaluate_symbolic(x64.bv, f'"{word}"', MOV_EAX, (word,))


def test_hex_words_that_are_symbols_or_sections_are_evaluated(x64):
    x64.bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x401005, "add"))
    x64.bv.expressions['"add" + 0x1'] = 0x401006
    assert adapter.evaluate_symbolic(x64.bv, '"add" + 0x1', MOV_EAX, ("add",)) == 0x401006
    x64.bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x401010, "short", raw_name="beef"))
    x64.bv.expressions['"beef"'] = 0x401010
    assert adapter.evaluate_symbolic(x64.bv, '"beef"', MOV_EAX, ("beef",)) == 0x401010
    x64.bv._sections["fade"] = bn.FakeSection("fade", 0x401000, 0x10)
    x64.bv.expressions['"fade"'] = 0x401000
    assert adapter.evaluate_symbolic(x64.bv, '"fade"', MOV_EAX, ("fade",)) == 0x401000


def test_symbol_lookups_that_fail_count_as_missing(x64, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("no symbols")

    for name in ("get_symbols_by_name", "get_symbol_by_raw_name", "get_section_by_name"):
        monkeypatch.setattr(x64.bv, name, boom)
    assert adapter.symbol_exists(x64.bv, "memcpy") is False
    with pytest.raises(adapter.ActionError, match="'dead' is not a symbol"):
        adapter.evaluate_symbolic(x64.bv, '"dead"', MOV_EAX, ("dead",))
    monkeypatch.setattr(x64.bv, "get_symbols_by_name", lambda name: ())
    assert adapter.symbol_exists(x64.bv, "memcpy") is False


def test_names_that_are_not_hex_words_go_straight_to_binary_ninja(x64):
    name = "std::vector<int>::size"
    x64.bv.expressions[f'"{name}" + 0x2'] = 0x401022
    assert adapter.evaluate_symbolic(x64.bv, f'"{name}" + 0x2', MOV_EAX, (name,)) == 0x401022
    x64.bv.expressions["$here"] = MOV_EAX
    assert adapter.evaluate_symbolic(x64.bv, "$here", MOV_EAX, ("$here",)) == MOV_EAX


def test_the_user_picks_which_constant_to_edit(x64):
    prompts = Prompts(choices=[0], values=[-0x10])
    result = adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert prompts.asked[0][1] == ["-0x8 (memory operand 1)", "0x10 (operand 2)"]
    assert prompts.value_prompts[0].in_memory
    assert result.new_bytes == bytes.fromhex("c745f010000000")
    prompts = Prompts(choices=[1], values=[0x1234])
    adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert x64.read(MOV_MEM, 7) == bytes.fromhex("c745f034120000")


def test_edit_choices_are_not_remembered(x64):
    prompts = Prompts(choices=[1, 1], values=[0x20, 0x30])
    adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert len(prompts.asked) == 2


def test_cancelling_an_edit(x64):
    with pytest.raises(adapter.Cancelled):
        adapter.edit_constant_at(x64.bv, MOV_MEM, Prompts(choices=[None]).choose, lambda operand: 1)

    def cancel(operand):
        raise adapter.Cancelled()

    with pytest.raises(adapter.Cancelled):
        adapter.edit_constant_at(x64.bv, MOV_EAX, never_choose, cancel)
    assert x64.bv.writes == []


def test_a_stopped_edit_ends_the_encoding_search_before_writing(x64):
    # add esp, 0x10 -> 0x80 fits no byte-aligned field, so the bits would be probed.
    told = []
    with pytest.raises(adapter.Cancelled):
        edit(x64, ADD_ESP, 0x80, should_stop=lambda: True, progress=told.append)
    assert told == ["searching encodings"]
    assert x64.bv.writes == [] and x64.arch.assemble_calls == []
    assert x64.read(ADD_ESP, 3) == bytes.fromhex("83c410")


def test_should_stop_is_asked_before_every_probe(x64, monkeypatch):
    probes = []
    decode = adapter._decode_value

    def counting(site, operand, candidate):
        probes.append(candidate)
        return decode(site, operand, candidate)

    monkeypatch.setattr(adapter, "_decode_value", counting)
    with pytest.raises(adapter.Cancelled):
        edit(x64, ADD_ESP, 0x80, should_stop=lambda: len(probes) >= 3)
    assert len(probes) == 3 and x64.bv.writes == []


@pytest.mark.parametrize("value", ["0x10", None, True, 1.0])
def test_the_new_value_must_be_an_integer(x64, value):
    with pytest.raises(adapter.ActionError, match="must be an integer"):
        edit(x64, MOV_EAX, value)


def test_edits_need_a_constant(x64):
    with pytest.raises(adapter.ActionError, match="no integer constant"):
        edit(x64, NOP, 1)


def test_a_short_write_is_reverted(x64):
    x64.bv.write_limit = 2
    with pytest.raises(adapter.ActionError, match="only 2 of 5 bytes"):
        edit(x64, MOV_EAX, 0x20)
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b801000000")
    assert x64.bv.transactions[-1] == "revert"


def test_a_relocated_instruction_is_refused_before_asking(x64):
    x64.bv.relocations = {MOV_EAX + 1}
    with pytest.raises(adapter.ActionError, match="a relocation covers the instruction at 0x401000"):
        adapter.edit_constant_at(x64.bv, MOV_EAX, never_choose, Prompts().ask_value)
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b801000000")
    assert adapter.relocation_in(x64.bv, MOV_EAX, 5) and not adapter.relocation_in(x64.bv, ADD_ESP, 3)


def test_a_relocation_check_that_fails_counts_as_none(x64, monkeypatch):
    def boom(address, size):
        raise RuntimeError("no relocation info")

    monkeypatch.setattr(x64.bv, "range_contains_relocation", boom)
    assert not adapter.relocation_in(x64.bv, MOV_EAX, 5)


def test_a_write_over_a_relocation_is_reported(x64, monkeypatch):
    x64.bv.relocations = {MOV_EAX + 1}
    monkeypatch.setattr(adapter, "relocation_in", lambda bv, address, length: False)
    with pytest.raises(adapter.ActionError, match="failed: Attempting to write"):
        edit(x64, MOV_EAX, 0x20)
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b801000000")


def test_a_write_that_does_not_stick_is_reverted(x64, monkeypatch):
    original = x64.bv.read
    state = {"written": False}

    def write(address, data, except_on_relocation=True):
        state["written"] = True
        return len(data)

    monkeypatch.setattr(x64.bv, "write", write)
    monkeypatch.setattr(x64.bv, "read", lambda address, length: original(address, length))
    with pytest.raises(adapter.ActionError, match="did not change as written"):
        edit(x64, MOV_EAX, 0x20)
    assert state["written"] and x64.bv.transactions[-1] == "revert"


@pytest.mark.parametrize("bad_result", ["nothing", "too many tokens"])
def test_candidates_that_do_not_decode_are_never_written(x64, monkeypatch, bad_result):
    original = x64.arch.get_instruction_text
    instruction = x64.read(MOV_EAX, 5)

    def decode(data, addr):
        if bytes(data).startswith(instruction):
            return original(data, addr)
        if bad_result == "nothing":
            return [], 0
        return [bn.InstructionTextToken(T.TextToken, "x")] * (MAX_TOKENS + 1), len(data)

    monkeypatch.setattr(x64.arch, "get_instruction_text", decode)
    with pytest.raises(adapter.ActionError, match="re-assembling 'mov eax, 0x20' failed"):
        edit(x64, MOV_EAX, 0x20)
    assert x64.bv.writes == []


def test_a_padding_of_the_wrong_size_is_refused(x64, monkeypatch, no_bit_fields):
    x64.arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")
    monkeypatch.setattr(adapter, "nop_padding", lambda arch, original, new_len, address: b"\x90")
    with pytest.raises(adapter.ActionError, match="does not fill the original bytes"):
        edit(x64, JMP, 0x401030)
    assert x64.bv.writes == []


def test_a_view_whose_session_data_cannot_be_read(x64):
    class NoSession(type(x64.bv)):
        @property
        def session_data(self):
            raise RuntimeError("not available")

        @session_data.setter
        def session_data(self, value):
            pass

    x64.bv.__class__ = NoSession
    prompts = Prompts(choices=[1, 1])
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    adapter.cycle_display_at(x64.bv, MOV_MEM, prompts.choose)
    assert len(prompts.asked) == 2


def test_write_patch_checks_the_lengths(x64):
    with pytest.raises(adapter.ActionError, match="refusing"):
        adapter.write_patch(x64.bv, MOV_EAX, b"\x90", b"\x90\x90")
    with pytest.raises(adapter.ActionError):
        adapter.write_patch(x64.bv, MOV_EAX, b"", b"")


def test_bytes_changed_while_editing_are_not_overwritten(x64):
    # Something else rewrites the instruction while the value prompt (or the probing) runs.
    def ask_value(operand):
        x64.bv.write(MOV_EAX, bytes.fromhex("b8aaaaaaaa"))
        return 2

    with pytest.raises(adapter.ActionError, match="changed while Edit Constant was running"):
        adapter.edit_constant_at(x64.bv, MOV_EAX, never_choose, ask_value)
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b8aaaaaaaa")


# --------------------------------------------------------- variable navigation


@pytest.fixture
def variables(x64):
    rax = x64.func.add_variable("rax_1", [MOV_EAX, MOV_RAX, MOV_RAX, JMP])
    var = x64.func.add_variable("var_10", [MOV_MEM, MOV_RAX, NOP])
    high = x64.func.add_variable("result", [MOV_EAX, RETN], il="hlil")
    once = x64.func.add_variable("once", [PUSH_0])
    return {"rax": rax, "var": var, "high": high, "once": once}


def go(program, address, choose=never_choose, **options):
    return adapter.navigate_variable_use(program.bv, address, choose, **options)


def test_next_variable_use(x64, variables):
    result = go(x64, MOV_EAX)
    assert result == adapter.NavigationResult("rax_1", MOV_EAX, MOV_RAX, 2, 4, False)
    assert x64.bv.navigations == [("Linear:Fake", MOV_RAX)]


def test_a_custom_navigator_moves_the_cursor(x64, variables):
    targets = []
    result = go(x64, MOV_EAX, navigate=lambda bv, target: targets.append(target) or True)
    # MLIL instruction 2 holds the uses at MOV_RAX (instructions follow the used addresses).
    assert targets == [adapter.NavigationTarget(MOV_RAX, "mlil", 2)]
    assert result.target == MOV_RAX and x64.bv.navigations == []
    with pytest.raises(adapter.ActionError, match="could not navigate"):
        go(x64, MOV_EAX, navigate=lambda bv, target: False)


def test_il_availability(x64):
    assert adapter.il_available(x64.func) and adapter.il_available(x64.func, "hlil")
    x64.func.il_ready["hlil"] = False
    assert not adapter.il_available(x64.func, "hlil") and adapter.il_available(x64.func, "bogus")
    assert adapter.ensure_il(x64.func, "hlil") and adapter.il_available(x64.func, "hlil")
    x64.func.il_failures.add("mlil")
    assert not adapter.ensure_il(x64.func) and not adapter.il_available(x64.func)
    assert x64.func.il_requests == ["hlil", "mlil"]


def test_il_checks_never_raise():
    class Broken:
        @property
        def mlil_if_available(self):
            raise RuntimeError("closed")

        @property
        def mlil(self):
            raise RuntimeError("closed")

    assert adapter.il_available(Broken()) is False and adapter.ensure_il(Broken()) is False
    assert adapter.il_available(object(), "hlil") is False and adapter.ensure_il(object(), "hlil") is False


def test_navigate_to_never_raises(x64):
    class NoView(type(x64.bv)):
        @property
        def view(self):
            raise RuntimeError("headless")

    assert adapter.navigate_to(x64.bv, MOV_EAX) is True
    assert adapter.navigate_to(x64.bv, adapter.NavigationTarget(MOV_RAX, "hlil", 3)) is True
    assert x64.bv.navigations[-1] == ("Linear:Fake", MOV_RAX)
    x64.bv.__class__ = NoView
    assert adapter.navigate_to(x64.bv, MOV_EAX) is False


def test_previous_variable_use_wraps_around(x64, variables):
    back = go(x64, MOV_EAX, forward=False)
    assert (back.target, back.position, back.wrapped) == (JMP, 4, True)
    again = go(x64, JMP)
    assert (again.target, again.position, again.wrapped) == (MOV_EAX, 1, True)
    assert go(x64, MOV_EAX).wrapped is False


def test_several_uses_at_one_address_are_visited_one_by_one(x64, variables):
    first = go(x64, MOV_EAX)
    second = go(x64, MOV_RAX)  # the cursor is where the last step put it: the first use at MOV_RAX
    third = go(x64, MOV_RAX)
    assert [(r.target, r.position) for r in (first, second, third)] == [(MOV_RAX, 2), (MOV_RAX, 3), (JMP, 4)]
    back = go(x64, JMP, forward=False)
    assert (back.target, back.position) == (MOV_RAX, 3)
    assert (go(x64, MOV_RAX, forward=False).position) == 2


def test_navigation_without_wrap_stops_at_the_ends(x64, variables):
    with pytest.raises(adapter.ActionError, match="no later MLIL use .wrap-around is turned off"):
        go(x64, JMP, wrap=False)
    with pytest.raises(adapter.ActionError, match="no earlier MLIL use"):
        go(x64, MOV_EAX, forward=False, wrap=False)
    assert go(x64, MOV_EAX, wrap=False).target == MOV_RAX


def test_a_variable_used_once_has_nowhere_to_go(x64, variables):
    with pytest.raises(adapter.ActionError, match="once has no other MLIL use"):
        go(x64, PUSH_0)
    assert x64.bv.navigations == []


def test_the_followed_variable_is_remembered_along_its_uses(x64, variables):
    prompts = Prompts(choices=[1])
    assert go(x64, MOV_RAX, prompts.choose).target == NOP
    assert prompts.asked[0][1] == ["rax_1", "var_10"]
    assert go(x64, NOP, prompts.choose).target == MOV_MEM
    assert go(x64, MOV_MEM, prompts.choose).target == MOV_RAX
    assert go(x64, MOV_RAX, prompts.choose).target == NOP
    assert len(prompts.asked) == 1


def test_another_variable_can_be_chosen_away_from_the_last_target(x64, variables):
    # After following var_10 to MOV_RAX, starting at MOV_RAX again keeps var_10; anywhere else asks.
    first = go(x64, MOV_MEM)  # only var_10 is used there
    assert (first.variable, first.target) == ("var_10", MOV_RAX)
    second = go(x64, MOV_RAX)  # at the last target: var_10 again, without asking
    assert (second.variable, second.target) == ("var_10", NOP)
    prompts = Prompts(choices=[0])
    third = go(x64, MOV_RAX, prompts.choose)  # not at the last target (NOP): asked again
    assert (third.variable, third.target) == ("rax_1", JMP)
    assert prompts.asked[0][1] == ["rax_1", "var_10"]


def test_the_memory_belongs_to_one_function(x64, variables):
    prompts = Prompts(choices=[1, 0])
    go(x64, MOV_RAX, prompts.choose)
    x64.bv.session_data["quick_actions.variable"] = (0x12345, ("var", 1, 1, 1), NOP, (0, 0), "mlil")
    assert go(x64, MOV_RAX, prompts.choose).variable == "rax_1"
    assert len(prompts.asked) == 2


def test_choose_variable_to_follow_always_asks(x64, variables):
    prompts = Prompts(choices=[1, 0])
    assert adapter.choose_variable_at(x64.bv, MOV_RAX, prompts.choose) == ("var_10", 3)
    assert go(x64, MOV_RAX, never_choose).target == NOP  # follows the chosen one without asking
    assert adapter.choose_variable_at(x64.bv, PUSH_0, Prompts(choices=[0]).choose) == ("once", 1)
    with pytest.raises(adapter.Cancelled):
        adapter.choose_variable_at(x64.bv, MOV_RAX, Prompts(choices=[None]).choose)


def test_a_chosen_variable_not_used_at_the_cursor_is_still_followed(x64, variables, monkeypatch):
    # The cursor line has no use of the chosen variable: navigation starts from the line itself.
    prompts = Prompts(choices=[0])
    adapter.choose_variable_at(x64.bv, MOV_EAX, prompts.choose)
    assert go(x64, MOV_EAX, never_choose).variable == "rax_1"


def test_the_variable_under_the_cursor_is_followed_without_asking(x64, variables):
    var = variables["var"]
    core = bn.CoreVariable(int(var.source_type), var.index, var.storage)
    cursor = adapter.Cursor(x64.func, "mlil", token=bn.InstructionTextToken(T.LocalVariableToken, "var_10"), local_var=core)
    assert go(x64, MOV_RAX, never_choose, cursor=cursor).target == NOP
    cursor = adapter.Cursor(x64.func, "mlil", local_var=variables["rax"])  # a full Variable works too
    assert go(x64, MOV_RAX, never_choose, cursor=cursor).variable == "rax_1"


def test_a_cursor_variable_without_uses_in_this_il_is_reported(x64, variables):
    cursor = adapter.Cursor(x64.func, "hlil", local_var=variables["var"])
    with pytest.raises(adapter.ActionError, match="var_10 has no HLIL use in this function"):
        go(x64, MOV_MEM, never_choose, il="hlil", cursor=cursor)


def test_a_cursor_variable_that_cannot_be_resolved_falls_back_to_asking(x64, variables, monkeypatch):
    def boom(func, var):
        raise RuntimeError("stale")

    monkeypatch.setattr(bn.Variable, "from_core_variable", boom)
    cursor = adapter.Cursor(x64.func, "mlil", local_var=bn.CoreVariable(1, 0, 0))
    assert go(x64, MOV_EAX, never_choose, cursor=cursor).variable == "rax_1"


def test_the_token_under_the_cursor_selects_one_of_several_uses_at_an_address(x64, variables):
    rax = variables["rax"]
    exprs = [expr for expr, (var, _) in enumerate(x64.func._exprs["mlil"]) if var == rax]
    second_use = exprs[2]  # the second use at MOV_RAX
    token = bn.InstructionTextToken(T.LocalVariableToken, "rax_1")
    token.il_expr_index = second_use
    cursor = adapter.Cursor(x64.func, "mlil", instr_index=2, token=token, local_var=rax)
    assert go(x64, MOV_RAX, never_choose, cursor=cursor).target == JMP
    assert go(x64, MOV_RAX, never_choose, forward=False, cursor=cursor).position == 2


def test_the_mlil_line_of_the_cursor_is_used(x64, variables):
    # MLIL instruction 0 is the line at MOV_EAX.
    assert go(x64, MOV_EAX, never_choose, cursor=adapter.Cursor(x64.func, "mlil", instr_index=0)).target == MOV_RAX
    back = go(x64, MOV_EAX, never_choose, forward=False, cursor=adapter.Cursor(x64.func, "mlil", instr_index=0))
    assert back.target == JMP and back.wrapped


def test_hlil_uses_follow_the_text_order(x64):
    x64.func.il_order["hlil"] = [RETN, MOV_EAX, JMP, ADD_ESP]
    x64.func.add_variable("x", [MOV_EAX, ADD_ESP, JMP, RETN], il="hlil")
    targets = []
    current = RETN
    for _ in range(4):
        result = go(x64, current, il="hlil")
        targets.append(result.target)
        current = result.target
    assert targets == [MOV_EAX, JMP, ADD_ESP, RETN]
    assert go(x64, RETN, il="hlil", forward=False).target == ADD_ESP


def test_hlil_navigation_targets_name_the_hlil_instruction(x64):
    x64.func.il_order["hlil"] = [RETN, MOV_EAX]
    x64.func.add_variable("x", [MOV_EAX, RETN], il="hlil")
    seen = []
    go(x64, RETN, il="hlil", navigate=lambda bv, target: seen.append(target) or True)
    assert seen == [adapter.NavigationTarget(MOV_EAX, "hlil", 1)]
    cursor = adapter.Cursor(x64.func, "hlil", instr_index=1)
    assert go(x64, MOV_EAX, il="hlil", cursor=cursor).target == RETN


def test_the_hlil_text_is_rendered_once_per_hlil_function(x64):
    x64.func.il_order["hlil"] = [RETN, MOV_EAX, JMP, ADD_ESP]
    x64.func.add_variable("x", [MOV_EAX, ADD_ESP, JMP, RETN], il="hlil")
    current = RETN
    for _ in range(6):  # key presses on the UI thread
        current = go(x64, current, il="hlil").target
    assert x64.func.root_renders == ["hlil"]
    assert current == JMP and go(x64, current, il="hlil", forward=False).target == MOV_EAX  # text order, from the cache
    x64.func.reanalyze()  # a new analysis makes a new HLIL function: its text is read again
    assert go(x64, JMP, il="hlil").target == ADD_ESP
    assert x64.func.root_renders == ["hlil", "hlil"]
    x64.func.il_order["hlil"] = [ADD_ESP, JMP, MOV_EAX, RETN]  # new content: a new HLIL object
    assert go(x64, MOV_EAX, il="hlil").target == RETN
    assert len(x64.func.root_renders) == 3


def test_mlil_navigation_never_renders_the_function_text(x64, variables):
    go(x64, MOV_EAX)
    go(x64, MOV_RAX)
    assert x64.func.root_renders == []


def test_ensure_il_prepares_the_hlil_positions_for_the_navigation(x64):
    x64.func.add_variable("x", [MOV_EAX, JMP], il="hlil")
    x64.func.il_ready["hlil"] = False
    assert adapter.ensure_il(x64.func, "hlil", view=x64.bv) is True
    assert x64.func.root_renders == ["hlil"]
    assert go(x64, MOV_EAX, il="hlil").target == JMP
    assert x64.func.root_renders == ["hlil"]  # the navigation reused what the background task read
    assert adapter.ensure_il(x64.func, "mlil", view=x64.bv) is True and x64.func.root_renders == ["hlil"]
    assert adapter.ensure_il(x64.func, "hlil") is True and x64.func.root_renders == ["hlil"]  # no view: no cache to fill


def test_line_positions_cached_follows_the_line_cache(x64):
    x64.func.add_variable("x", [MOV_EAX, JMP], il="hlil")
    assert adapter.line_positions_cached(x64.bv, x64.func) is False
    adapter._line_positions(x64.bv, x64.func, x64.func.hlil_if_available)
    assert adapter.line_positions_cached(x64.bv, x64.func) is True
    x64.func.reanalyze()  # a new HLIL object: the cached positions describe the old one
    assert adapter.line_positions_cached(x64.bv, x64.func) is False
    adapter._line_positions(x64.bv, x64.func, x64.func.hlil_if_available)
    assert adapter.line_positions_cached(x64.bv, x64.func) is True
    x64.func.il_ready["hlil"] = False  # without an HLIL nothing is generated to compare with
    assert adapter.line_positions_cached(x64.bv, x64.func) is False and x64.func.il_requests == []
    x64.func.il_ready["hlil"] = True
    for number in range(adapter.LINE_CACHE_LIMIT):  # other functions push the entry out
        function = x64.bv.add_function(0x500000 + 0x100 * number, 0x10)
        function.add_variable("y", [0x500000 + 0x100 * number], il="hlil")
        adapter._line_positions(x64.bv, function, function.hlil_if_available)
    assert adapter.line_positions_cached(x64.bv, x64.func) is False
    assert adapter.line_positions_cached(None, x64.func) is False
    x64.bv.session_data[adapter._LINE_CACHE_KEY] = "junk"
    assert adapter.line_positions_cached(x64.bv, x64.func) is False


def test_a_stopped_hlil_reading_is_not_cached(x64):
    x64.func.add_variable("x", [MOV_EAX, JMP], il="hlil")
    il = x64.func.hlil_if_available
    assert adapter._read_line_positions(il, should_stop=lambda: True) is adapter._STOPPED
    assert adapter._line_positions(x64.bv, x64.func, il, should_stop=lambda: True) is None
    assert adapter._LINE_CACHE_KEY not in x64.bv.session_data
    assert adapter.ensure_il(x64.func, "hlil", view=x64.bv, should_stop=lambda: True) is True
    assert adapter._LINE_CACHE_KEY not in x64.bv.session_data
    assert not adapter.line_positions_cached(x64.bv, x64.func)
    seen = []
    assert adapter._line_positions(x64.bv, x64.func, il, should_stop=lambda: False, progress=seen.append) is not None
    assert seen == [0] and adapter.line_positions_cached(x64.bv, x64.func)  # a complete reading is kept


def test_long_hlil_texts_are_checked_for_cancellation_while_they_are_read(x64, monkeypatch):
    x64.func.add_variable("x", [MOV_EAX, JMP], il="hlil")
    count = 3 * adapter._LINE_CHECK_INTERVAL + 5
    read = []

    class Root:
        @property
        def lines(self):
            for number in range(count):
                read.append(number)
                yield bn.FakeDisassemblyTextLine([], X64_BASE + number, None)

    monkeypatch.setattr(bn.FakeILFunction, "root", property(lambda self: Root()))
    checks = []
    stopped = adapter._read_line_positions(
        x64.func.hlil_if_available, should_stop=lambda: len(checks) >= 2, progress=checks.append
    )
    assert stopped is adapter._STOPPED and checks == [0, adapter._LINE_CHECK_INTERVAL]
    assert len(read) == 2 * adapter._LINE_CHECK_INTERVAL + 1  # stopped at the next check
    checks.clear()
    positions = adapter._read_line_positions(x64.func.hlil_if_available, should_stop=lambda: False, progress=checks.append)
    assert positions is not None and len(positions.address_lines) == count
    assert checks == [0, 1024, 2048, 3072]

    def broken_progress(number):
        raise RuntimeError("task gone")

    assert adapter._read_line_positions(x64.func.hlil_if_available, progress=broken_progress) is not None


def test_hlil_texts_past_the_line_cap_are_reported(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_IL_LINES", 4)

    class Root:
        def __init__(self, count):
            self.count = count

        @property
        def lines(self):
            for number in range(self.count):
                yield bn.FakeDisassemblyTextLine([], X64_BASE + number, None)

    class IL:
        def __init__(self, count):
            self.root = Root(count)

    positions = adapter._read_line_positions(IL(4))
    assert positions is not None and len(positions.address_lines) == 4
    assert bn.logs("warn") == []  # exactly at the cap: nothing was left out
    positions = adapter._read_line_positions(IL(9))
    assert positions is not None and len(positions.address_lines) == 4
    assert bn.logs("warn") == [
        "the HLIL text has more than 4 lines; only the first 4 are read,"
        " and the uses of a variable used on later lines are followed in address order"
    ]


def test_uses_without_a_token_position_sort_after_the_placed_ones_mlil(x64):
    # Two uses of v on one MLIL line: expression 3 on token position 2, expression 2 on no
    # token.  Ordering the unplaced one by its raw id (2) would give both the key (0, 2),
    # and one of them would be dropped.
    x64.func.add_variable("w", [ADD_ESP, ADD_ESP])  # expressions 0 and 1
    v = x64.func.add_variable("v", [MOV_EAX, MOV_EAX])  # expressions 2 and 3
    placed = bn.InstructionTextToken(T.LocalVariableToken, "v")
    placed.il_expr_index = 3
    x64.func.il_lines["mlil"][MOV_EAX] = [
        bn.InstructionTextToken(T.TextToken, "x"),
        bn.InstructionTextToken(T.TextToken, " = "),
        placed,
    ]
    cursor = adapter.Cursor(x64.func, "mlil", instr_index=0, token=placed, local_var=v)
    result = go(x64, MOV_EAX, cursor=cursor)
    assert (result.target, result.position, result.total, result.wrapped) == (MOV_EAX, 2, 2, False)
    back = go(x64, MOV_EAX, cursor=cursor, forward=False)
    assert (back.position, back.total, back.wrapped) == (2, 2, True)  # the placed use comes first


def test_uses_without_a_token_position_sort_after_the_placed_ones_hlil(x64):
    # The same in HLIL lines: expression 2 is found at (line, 1), expression 1 is on no token.
    x64.func.add_variable("w", [ADD_ESP], il="hlil")  # expression 0
    v = x64.func.add_variable("v", [MOV_EAX, MOV_EAX], il="hlil")  # expressions 1 and 2
    placed = bn.InstructionTextToken(T.LocalVariableToken, "v")
    placed.il_expr_index = 2
    x64.func.il_lines["hlil"][MOV_EAX] = [bn.InstructionTextToken(T.TextToken, "return "), placed]
    cursor = adapter.Cursor(x64.func, "hlil", instr_index=0, token=placed, local_var=v)
    result = go(x64, MOV_EAX, il="hlil", cursor=cursor)
    assert (result.target, result.position, result.total, result.wrapped) == (MOV_EAX, 2, 2, False)
    back = go(x64, MOV_EAX, il="hlil", cursor=cursor, forward=False)
    assert (back.position, back.total, back.wrapped) == (2, 2, True)


def test_the_line_cache_is_bounded_and_per_function(x64):
    functions = []
    for number in range(adapter.LINE_CACHE_LIMIT + 3):
        function = x64.bv.add_function(0x500000 + 0x100 * number, 0x10)
        function.add_variable("x", [0x500000 + 0x100 * number], il="hlil")
        functions.append(function)
        il = function.hlil_if_available
        assert adapter._line_positions(x64.bv, function, il) is not None
    entries = x64.bv.session_data[adapter._LINE_CACHE_KEY]
    assert len(entries) == adapter.LINE_CACHE_LIMIT
    assert [entry[0] for entry in entries] == functions[-adapter.LINE_CACHE_LIMIT :]
    # A hit moves the entry to the end; a new HLIL of a cached function replaces its entry.
    oldest = functions[-adapter.LINE_CACHE_LIMIT]
    adapter._line_positions(x64.bv, oldest, oldest.hlil_if_available)
    assert x64.bv.session_data[adapter._LINE_CACHE_KEY][-1][0] is oldest
    oldest.reanalyze()
    adapter._line_positions(x64.bv, oldest, oldest.hlil_if_available)
    entries = x64.bv.session_data[adapter._LINE_CACHE_KEY]
    assert [entry[0] for entry in entries].count(oldest) == 1 and len(entries) == adapter.LINE_CACHE_LIMIT
    assert len(oldest.root_renders) == 2


def test_a_corrupted_or_missing_line_cache_is_harmless(x64):
    x64.func.add_variable("x", [MOV_EAX, JMP], il="hlil")
    x64.bv.session_data[adapter._LINE_CACHE_KEY] = ["junk", (1, 2), None]
    assert go(x64, MOV_EAX, il="hlil").target == JMP
    assert go(x64, MOV_EAX, il="hlil").target == JMP
    assert x64.func.root_renders == ["hlil"]
    x64.bv.session_data = None  # no session store: the text is read on every press, nothing breaks
    assert go(x64, MOV_EAX, il="hlil").target == JMP
    assert adapter._line_positions(None, x64.func, x64.func.hlil_if_available) is not None


def test_hlil_comparisons_that_raise_are_cache_misses(x64):
    class Odd:
        def __eq__(self, other):
            raise RuntimeError("stale handle")

        __hash__ = object.__hash__

    assert adapter._same_il(Odd(), Odd()) is False
    odd = Odd()
    assert adapter._same_il(odd, odd) is True


def test_an_unreadable_hlil_text_is_remembered_as_such(x64, monkeypatch):
    x64.func.add_variable("x", [JMP, MOV_EAX], il="hlil")
    reads = []

    class Root:
        @property
        def lines(self):
            reads.append(1)
            raise RuntimeError("no lines")

    monkeypatch.setattr(bn.FakeILFunction, "root", property(lambda self: Root()))
    assert go(x64, MOV_EAX, il="hlil").target == JMP
    assert go(x64, MOV_EAX, il="hlil").target == JMP
    assert reads == [1]  # the failure is not retried for the same HLIL


def test_hlil_without_readable_lines_falls_back_to_addresses(x64, monkeypatch):
    x64.func.add_variable("x", [JMP, MOV_EAX], il="hlil")

    class Root:
        @property
        def lines(self):
            raise RuntimeError("no lines")

    monkeypatch.setattr(bn.FakeILFunction, "root", property(lambda self: Root()))
    assert go(x64, MOV_EAX, il="hlil").target == JMP


def test_mlil_without_expressions_falls_back_to_addresses(x64, variables, monkeypatch):
    monkeypatch.setattr(bn.FakeILFunction, "get_expr", lambda self, index, as_ast=True: None)
    result = go(x64, MOV_EAX)
    assert (result.target, result.total) == (MOV_RAX, 4)


def test_a_cursor_line_that_cannot_be_placed_falls_back_to_addresses(x64, variables, monkeypatch):
    monkeypatch.setattr(bn.FakeILFunction, "get_instruction_start", lambda self, addr, arch=None: None)
    assert go(x64, MOV_EAX).target == MOV_RAX
    assert go(x64, NOP, forward=False).target == MOV_RAX


def test_global_data_variables_are_followed_within_the_function(x64):
    x64.bv.add_data_var(0x403000, "g_count")
    for source in (MOV_EAX, MOV_MEM, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
    other = x64.bv.add_function(0x500000, 0x10)
    x64.bv.add_code_ref(other, 0x500000, 0x403000)
    result = go(x64, MOV_EAX)
    assert (result.variable, result.target, result.total) == ("g_count", MOV_MEM, 3)
    token = bn.InstructionTextToken(T.DataSymbolToken, "g_count", 0x403000)
    cursor = adapter.Cursor(x64.func, "disassembly", token=token)
    assert go(x64, JMP, cursor=cursor).target == MOV_EAX


def test_references_from_other_functions_never_hide_the_uses_in_this_one(x64, monkeypatch):
    # The cap counts the uses in the followed function only: references from other
    # functions listed first must not push the in-function ones past it.
    monkeypatch.setattr(adapter, "_MAX_DATA_USES", 3)
    x64.bv.add_data_var(0x403000, "g_count")
    other = x64.bv.add_function(0x500000, 0x10)
    for _ in range(10):
        x64.bv.add_code_ref(other, 0x500000, 0x403000)
    for source in (MOV_EAX, MOV_MEM, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
    result = go(x64, MOV_EAX)
    assert (result.variable, result.target, result.total) == ("g_count", MOV_MEM, 3)
    assert bn.logs("warn") == []


def test_global_uses_past_the_cap_are_reported(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_USES", 2)
    x64.bv.add_data_var(0x403000, "g_count")
    for source in (MOV_EAX, MOV_MEM, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
    result = go(x64, MOV_EAX)
    assert (result.target, result.total) == (MOV_MEM, 2)
    assert bn.logs("warn") == ["g_count has at least 3 uses in this function; only the first 2 are followed"]


def test_globals_are_offered_next_to_local_variables(x64, variables):
    x64.bv.add_data_var(0x403000)
    x64.bv.add_code_ref(x64.func, MOV_RAX, 0x403000)
    x64.bv.add_code_ref(x64.func, NOP, 0x403000)
    x64.bv.add_code_ref(x64.func, MOV_RAX, 0x404000)  # not a data variable
    prompts = Prompts(choices=[2])
    assert go(x64, MOV_RAX, prompts.choose).variable == "data_403000"
    assert prompts.asked[0][1] == ["rax_1", "var_10", "data_403000 (global data at 0x403000)"]


def test_global_reference_lookups_that_fail(x64, monkeypatch):
    x64.bv.add_data_var(0x403000, "g")
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403000)

    def boom(*args, **kwargs):
        raise RuntimeError("no refs")

    monkeypatch.setattr(x64.bv, "get_code_refs", boom)
    with pytest.raises(adapter.ActionError, match="references to g are not available"):
        go(x64, MOV_EAX)
    monkeypatch.setattr(x64.bv, "get_code_refs_from", boom)
    with pytest.raises(adapter.ActionError, match="no MLIL variable or global data variable"):
        go(x64, MOV_EAX)
    monkeypatch.setattr(x64.bv, "get_data_var_at", boom)
    token = bn.InstructionTextToken(T.DataSymbolToken, "g", 0x403000)
    with pytest.raises(adapter.ActionError, match="no MLIL variable"):
        go(x64, MOV_EAX, cursor=adapter.Cursor(x64.func, token=token))


def test_global_names_fall_back_to_their_address(x64, monkeypatch):
    x64.bv.add_data_var(0x403000)
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403000)
    x64.bv.add_code_ref(x64.func, JMP, 0x403000)

    def boom(address):
        raise RuntimeError("no symbols")

    monkeypatch.setattr(x64.bv, "get_symbol_at", boom)
    assert go(x64, MOV_EAX).variable == "data_403000"


def test_cancelling_the_variable_choice(x64, variables):
    with pytest.raises(adapter.Cancelled):
        go(x64, MOV_RAX, Prompts(choices=[None]).choose)


def test_hlil_navigation(x64, variables):
    assert go(x64, MOV_EAX, il="hlil") == adapter.NavigationResult("result", MOV_EAX, RETN, 2, 2)
    assert go(x64, MOV_EAX, il="bogus").variable == "rax_1"
    assert x64.func.ref_queries[0][0] == "hlil"


def test_navigation_errors(x64, variables):
    with pytest.raises(adapter.ActionError, match="no MLIL variable or global data variable is used at 0x401018"):
        go(x64, RETN_8)
    with pytest.raises(adapter.ActionError, match="no HLIL variable"):
        go(x64, MOV_MEM, il="hlil")
    with pytest.raises(adapter.ActionError, match="no function"):
        go(x64, 0x500000)


def test_a_refused_navigation_is_reported(x64, variables):
    x64.bv.navigate_result = False
    with pytest.raises(adapter.ActionError, match="could not navigate to 0x40100f"):
        go(x64, MOV_EAX)


def test_a_view_without_a_current_view_name(variables, x64):
    class NoView(type(x64.bv)):
        @property
        def view(self):
            raise RuntimeError("headless")

    x64.bv.__class__ = NoView
    with pytest.raises(adapter.ActionError, match="could not navigate"):
        go(x64, MOV_EAX)


def test_failing_reference_lookups(x64, variables, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("IL not generated")

    monkeypatch.setattr(x64.func, "get_mlil_var_refs", boom)
    with pytest.raises(adapter.ActionError, match="uses of rax_1 are not available: IL not generated"):
        go(x64, MOV_EAX)
    monkeypatch.setattr(x64.func, "get_mlil_var_refs_from", boom)
    with pytest.raises(adapter.ActionError, match="variables at 0x401000 are not available"):
        go(x64, MOV_EAX)


def test_odd_reference_entries_are_ignored(x64, variables, monkeypatch):
    rax = variables["rax"]

    class Ref:
        def __init__(self, var=None, address=None):
            self.var = var
            self.address = address

    monkeypatch.setattr(x64.func, "get_mlil_var_refs_from", lambda address: [Ref(), Ref(rax), Ref(rax), None])
    monkeypatch.setattr(
        x64.func, "get_mlil_var_refs", lambda var: [Ref(address=None), Ref(address=True), Ref(address=JMP), Ref(address=RETN)]
    )
    assert adapter.variables_at(x64.func, MOV_EAX) == [rax]
    assert adapter.variable_uses(x64.func, rax) == [JMP, RETN]
    assert go(x64, MOV_EAX).target == JMP
    assert go(x64, MOV_EAX).total == 2


def test_variable_names():
    class Named:
        name = "arg1"

    class Nameless:
        name = ""

        def __str__(self):
            return "<var 1>"

    class Broken:
        @property
        def name(self):
            raise RuntimeError("gone")

        def __str__(self):
            raise RuntimeError("gone")

    assert adapter.variable_name(Named()) == "arg1"
    assert adapter.variable_name(Nameless()) == "<var 1>"
    assert adapter.variable_name(Broken()) == "<variable>"


def test_variables_without_identity_fields_are_still_distinct(x64, monkeypatch):
    class Plain:
        def __init__(self, name):
            self.name = name

    first, second = Plain("a"), Plain("b")

    class Ref:
        def __init__(self, var):
            self.var = var

    monkeypatch.setattr(x64.func, "get_mlil_var_refs_from", lambda address: [Ref(first), Ref(second), Ref(first)])
    assert adapter.variables_at(x64.func, MOV_EAX) == [first, second]


# ------------------------------------------------------------------------ fuzz

_INTERESTING = [0x90, 0xC3, 0xC2, 0xB8, 0xB0, 0x05, 0x83, 0x81, 0x6A, 0x68, 0xC7, 0xC6, 0xE8, 0xE9, 0xEB, 0x48, 0x66]


def test_fuzz_the_adapter_on_random_code():
    """2000 random instructions: only the documented errors escape, and every edit is verified."""
    r = random.Random(42)
    edits = 0
    for _ in range(2000):
        prefix = [r.choice(_INTERESTING) for _ in range(r.randint(0, 2))]
        code = bytes(prefix + [r.getrandbits(8) for _ in range(r.randint(1, 14))])
        program = make_program(code)
        choose = lambda prompt, labels: r.choice((None, 0, len(labels) - 1, len(labels)))  # noqa: E731
        try:
            adapter.cycle_display_at(program.bv, X64_BASE, choose, forward=r.random() < 0.5)
        except (QuickActionsError, adapter.Cancelled):
            pass
        value = r.choice((0, 1, -1, 0x7F, 0x80, 0xFFFF, 0x7FFFFFFF, 0x80000000, 2**64 - 1, r.getrandbits(64)))
        if r.random() < 0.3:
            program.arch.assembly[r.choice(("nop", "retn"))] = b"\x90"
        try:
            result = adapter.edit_constant_at(program.bv, X64_BASE, choose, lambda operand: value)
        except (QuickActionsError, adapter.Cancelled):
            assert program.read(X64_BASE, len(code)) == code  # a failed edit changes nothing
            continue
        assert len(result.new_bytes) == len(result.old_bytes)
        assert program.read(X64_BASE, len(result.new_bytes)) == result.new_bytes
        if result.method != adapter.EDIT_UNCHANGED:
            edits += 1
            tokens, length = adapter.disassemble(program.arch, result.new_bytes, X64_BASE)
            assert tokens and length == len(result.new_bytes) - result.padding
    assert edits > 50


# --------------------------------------------------------- own enumerations


def mode_enum(x64, members=(("OFF", 0), ("ON", 1), ("AUTO", 0x10))):
    x64.bv.define_user_type("Mode", bn.Type.enumeration(members=list(members)))
    return x64.bv.get_type_id("Mode")


def test_the_enum_step_brings_back_the_constants_own_enumeration(x64):
    mode = mode_enum(x64)
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.EnumerationDisplayType, x64.arch, mode)
    away = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert (away.previous, away.current, away.replaced_enum) == ("enum", "hex", "Mode")
    back = adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose, forward=False)
    assert (back.current, back.enum_name) == ("enum", "Mode")
    assert x64.func.display_types[("x86_64", ADD_ESP, 0x10, 1)] == (D.EnumerationDisplayType, mode)
    assert x64.bv.get_type_by_name("QA_BOOL") is None  # 0x10 is no boolean: QA_BOOL was never involved
    seen = [adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current for _ in range(5)]
    assert seen == ["hex", "signed", "binary", "octal", "enum"]


def test_bool_display_over_an_own_enumeration_can_be_undone_by_the_cycle(x64):
    mode = mode_enum(x64)
    x64.func.set_int_display_type(MOV_EAX, 1, 1, D.EnumerationDisplayType, x64.arch, mode)
    assert adapter.display_as_bool_at(x64.bv, MOV_EAX, never_choose).replaced_enum == "Mode"
    seen = [adapter.cycle_display_at(x64.bv, MOV_EAX, never_choose) for _ in range(5)]
    assert [change.current for change in seen] == ["hex", "signed", "binary", "octal", "enum"]
    assert seen[-1].enum_name == "Mode" and not seen[-1].defined_type


def test_a_deleted_own_enumeration_is_not_brought_back(x64, monkeypatch):
    mode = mode_enum(x64)
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.EnumerationDisplayType, x64.arch, mode)
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    monkeypatch.setattr(x64.bv, "get_type_by_id", lambda type_id: None)
    seen = {adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current for _ in range(6)}
    assert "enum" not in seen

    def boom(type_id):
        raise RuntimeError("closed")

    monkeypatch.setattr(x64.bv, "get_type_by_id", boom)
    assert adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose).current != "enum"


def test_the_enumeration_memory_is_bounded(x64):
    mode = mode_enum(x64)
    x64.bv.session_data["quick_actions.enums"] = {(n, 0, 0): mode for n in range(adapter.ENUM_MEMORY_LIMIT)}
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.EnumerationDisplayType, x64.arch, mode)
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    table = x64.bv.session_data["quick_actions.enums"]
    assert len(table) == adapter.ENUM_MEMORY_LIMIT and (0, 0, 0) not in table and table[(ADD_ESP, 0x10, 1)] == mode
    x64.bv.session_data["quick_actions.enums"] = "junk"
    x64.func.set_int_display_type(ADD_ESP, 0x10, 1, D.EnumerationDisplayType, x64.arch, mode)
    adapter.cycle_display_at(x64.bv, ADD_ESP, never_choose)
    assert x64.bv.session_data["quick_actions.enums"] == {(ADD_ESP, 0x10, 1): mode}


# ------------------------------------------------- relocations next to the constant

MOV_DISP_IMM = bytes.fromhex("c745f810000000")  # mov dword [rbp-0x8], 0x10
MOV_SAME = bytes.fromhex("c7451010000000")  # mov dword [rbp+0x10], 0x10


def test_a_constant_beside_a_relocated_field_is_edited(x64):
    # A 32-bit PE: the address operand is relocated, the immediate after it is not.
    x64.bv.relocations = {MOV_MEM + 2}
    prompts = Prompts(choices=[1], values=[0x20])
    result = adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert result.method == adapter.EDIT_IN_PLACE and result.new_bytes == bytes.fromhex("c745f820000000")
    assert x64.bv.writes == [(MOV_MEM + 3, b"\x20")]  # only the changed byte
    assert x64.read(MOV_MEM, 7) == bytes.fromhex("c745f820000000")
    x64.bv.undo()
    assert x64.read(MOV_MEM, 7) == MOV_DISP_IMM


def test_a_relocated_constant_is_refused_before_asking_for_a_value(x64):
    x64.bv.relocations = {MOV_MEM + 2}
    prompts = Prompts(choices=[0])
    with pytest.raises(adapter.ActionError, match="a relocation covers the constant -0x8 of the instruction at 0x401008"):
        adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert prompts.value_prompts == [] and x64.bv.writes == []


def test_an_instruction_with_every_constant_relocated_is_refused_before_choosing(x64):
    x64.bv.relocations = {MOV_MEM + 2, MOV_MEM + 3}
    with pytest.raises(adapter.ActionError, match="a relocation covers the instruction at 0x401008"):
        adapter.edit_constant_at(x64.bv, MOV_MEM, never_choose, Prompts().ask_value)
    assert x64.bv.writes == []


def test_a_constant_in_no_located_field_counts_as_relocated(x64):
    # The target of a jmp is stored PC-relative: no byte field holds it, so a relocation
    # anywhere in the instruction refuses it as before.
    x64.bv.relocations = {JMP}
    with pytest.raises(adapter.ActionError, match="a relocation covers the instruction at 0x401020"):
        adapter.edit_constant_at(x64.bv, JMP, never_choose, Prompts().ask_value)


def test_an_edit_that_would_change_relocated_bytes_is_refused(monkeypatch):
    # Only the top byte of the immediate is relocated: its low byte is free, so a value is
    # asked for, but a value that changes the top byte is refused.
    program = make_program(MOV_SAME + b"\xc3")
    program.bv.relocations = {X64_BASE + 6}
    prompts = Prompts(choices=[1], values=[0x01000010])
    with pytest.raises(adapter.ActionError, match="would change relocated bytes of the instruction at 0x401000"):
        adapter.edit_constant_at(program.bv, X64_BASE, prompts.choose, prompts.ask_value)
    assert program.bv.writes == [] and program.read(X64_BASE, 7) == MOV_SAME


def test_a_relocated_instruction_is_never_reassembled(x64):
    x64.bv.relocations = {ADD_ESP}
    x64.arch.assembly["add esp, 0x80"] = bytes.fromhex("81c480000000")
    with pytest.raises(adapter.ActionError, match="a relocation covers the instruction, so it is not re-assembled"):
        edit(x64, ADD_ESP, 0x80)
    assert x64.arch.assemble_calls == [] and x64.bv.writes == []


def test_the_reassembly_setting_is_reported_first_for_a_relocated_instruction(x64):
    x64.bv.relocations = {ADD_ESP}
    with pytest.raises(adapter.ActionError, match="turned off in the settings"):
        edit(x64, ADD_ESP, 0x80, allow_reassembly=False)


def test_write_patch_writes_only_the_given_span(x64):
    adapter.write_patch(x64.bv, MOV_EAX, bytes.fromhex("b801000000"), bytes.fromhex("b802000000"), span=(1, 1))
    assert x64.bv.writes == [(MOV_EAX + 1, b"\x02")]


@pytest.mark.parametrize("span", [(0, 0), (-1, 2), (4, 2), (0, 6), (1.0, 1), (None, 1)])
def test_write_patch_refuses_a_span_outside_the_patch(x64, span):
    with pytest.raises(adapter.ActionError, match="refusing to write"):
        adapter.write_patch(x64.bv, MOV_EAX, bytes.fromhex("b801000000"), bytes.fromhex("b802000000"), span=span)
    assert x64.bv.writes == []


def test_a_short_span_write_is_reverted(x64):
    x64.bv.relocations = {MOV_MEM + 2}
    x64.bv.write_limit = 0
    prompts = Prompts(choices=[1], values=[0x1234])
    with pytest.raises(adapter.ActionError, match="only 0 of 2 bytes could be written at 0x40100b"):
        adapter.edit_constant_at(x64.bv, MOV_MEM, prompts.choose, prompts.ask_value)
    assert x64.read(MOV_MEM, 7) == MOV_DISP_IMM


# ------------------------------------------------- global data: cache, fields, caps


def _global_uses(program, name="g_count", width=1, targets=(0x403000, 0x403000, 0x403000)):
    program.bv.add_data_var(0x403000, name, width)
    for source, target in zip((MOV_EAX, MOV_MEM, JMP), targets):
        program.bv.add_code_ref(program.func, source, target)


def test_global_uses_are_looked_up_once_per_analysis(x64):
    _global_uses(x64)
    assert go(x64, MOV_EAX).target == MOV_MEM
    assert go(x64, MOV_MEM).target == JMP
    assert len(x64.bv.code_ref_queries) == 1
    x64.func.reanalyze()
    assert go(x64, JMP).target == MOV_EAX
    assert len(x64.bv.code_ref_queries) == 2


def test_a_new_reference_is_seen_after_the_function_is_analysed_again(x64):
    _global_uses(x64)
    assert go(x64, MOV_EAX).total == 3
    x64.bv.add_code_ref(x64.func, NOP, 0x403000)
    assert go(x64, MOV_EAX).total == 4


def test_global_uses_are_not_cached_without_an_analysis_identity(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_analysis_identity", lambda function: None)
    _global_uses(x64)
    go(x64, MOV_EAX)
    go(x64, MOV_MEM)
    assert len(x64.bv.code_ref_queries) == 2
    assert "quick_actions.data_refs" not in x64.bv.session_data


def test_the_analysis_identity_of_an_odd_function():
    class Odd:
        @property
        def mlil_if_available(self):
            raise RuntimeError("closed")

    assert adapter._analysis_identity(Odd()) is None
    assert adapter._analysis_identity(object()) is None


def test_the_global_use_cache_keeps_the_most_recent_variables(x64, monkeypatch):
    monkeypatch.setattr(adapter, "DATA_REF_CACHE_LIMIT", 1)
    x64.bv.add_data_var(0x403000, "g_a")
    x64.bv.add_data_var(0x403100, "g_b")
    for source in (MOV_EAX, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
        x64.bv.add_code_ref(x64.func, source, 0x403100)
    prompts = Prompts(choices=[0, 1, 0])
    assert go(x64, MOV_EAX, prompts.choose).variable == "g_a"
    x64.bv.session_data.pop("quick_actions.variable")
    assert go(x64, MOV_EAX, prompts.choose).variable == "g_b"
    (entry,) = x64.bv.session_data["quick_actions.data_refs"]
    assert entry[2] == (0x403100, 1)
    x64.bv.session_data.pop("quick_actions.variable")
    assert go(x64, MOV_EAX, prompts.choose).variable == "g_a"
    assert len(x64.bv.code_ref_queries) == 3


def test_a_cached_entry_is_found_among_others(x64):
    x64.bv.add_data_var(0x403000, "g_a")
    x64.bv.add_data_var(0x403100, "g_b")
    for source in (MOV_EAX, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
        x64.bv.add_code_ref(x64.func, source, 0x403100)
    x64.bv.session_data["quick_actions.data_refs"] = ["junk"]
    for name in ("g_a", "g_b"):
        token = bn.InstructionTextToken(T.DataSymbolToken, name, 0x403000 if name == "g_a" else 0x403100)
        go(x64, MOV_EAX, cursor=adapter.Cursor(x64.func, token=token))
    token = bn.InstructionTextToken(T.DataSymbolToken, "g_a", 0x403000)
    go(x64, MOV_EAX, cursor=adapter.Cursor(x64.func, token=token))
    assert len(x64.bv.code_ref_queries) == 2
    assert [entry[2] for entry in x64.bv.session_data["quick_actions.data_refs"][-2:]] == [(0x403100, 1), (0x403000, 1)]


def test_a_heavily_referenced_global_is_deferred_when_quick(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_DATA_REF_QUICK_LIMIT", 2)
    _global_uses(x64)
    other = x64.bv.add_function(0x500000, 0x10)
    for _ in range(3):
        x64.bv.add_code_ref(other, 0x500000, 0x403000)
    with pytest.raises(adapter.DeferredLookup) as raised:
        go(x64, MOV_EAX, quick=True)
    assert raised.value.variable.name == "g_count"
    assert x64.bv.code_ref_queries == [(0x403000, 1, 3)]
    result = go(x64, MOV_EAX, variable=raised.value.variable)
    assert (result.target, result.total) == (MOV_MEM, 3)
    assert x64.bv.code_ref_queries[1:] == [(0x403000, 1, 3), (0x403000, 1, None)]
    assert go(x64, MOV_MEM, quick=True).target == JMP  # now cached
    assert len(x64.bv.code_ref_queries) == 3


def test_a_lightly_referenced_global_is_read_at_once_when_quick(x64):
    _global_uses(x64)
    assert go(x64, MOV_EAX, quick=True).target == MOV_MEM
    assert x64.bv.code_ref_queries == [(0x403000, 1, adapter._DATA_REF_QUICK_LIMIT + 1)]


def test_a_reference_listed_twice_counts_once(x64):
    _global_uses(x64)
    x64.bv.add_code_ref(x64.func, MOV_MEM, 0x403000)
    assert go(x64, MOV_EAX).total == 3


def test_uses_of_the_fields_of_a_structure_count(x64):
    _global_uses(x64, "g_ctx", 0x20, (0x403000, 0x403018, 0x403008))
    x64.bv.add_code_ref(x64.func, NOP, 0x403020)  # just past the structure
    result = go(x64, MOV_EAX)
    assert (result.variable, result.target, result.total) == ("g_ctx", MOV_MEM, 3)
    assert x64.bv.code_ref_queries[0][:2] == (0x403000, 0x20)


def test_a_field_under_the_cursor_follows_its_structure(x64):
    _global_uses(x64, "g_ctx", 0x20, (0x403000, 0x403018, 0x403008))
    token = bn.InstructionTextToken(T.DataSymbolToken, "g_ctx+0x18", 0x403018)
    result = go(x64, MOV_MEM, cursor=adapter.Cursor(x64.func, "disassembly", token=token))
    assert (result.variable, result.target) == ("g_ctx", JMP)


def test_a_field_reference_is_offered_as_its_structure(x64):
    x64.bv.add_data_var(0x403000, "g_ctx", 0x20)
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403010)
    x64.bv.add_code_ref(x64.func, JMP, 0x403000)
    result = go(x64, MOV_EAX)
    assert (result.variable, result.target, result.total) == ("g_ctx", JMP, 2)


def test_an_address_past_the_previous_variable_is_not_a_field(x64):
    x64.bv.add_data_var(0x403000, "g_small", 4)
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403004)
    with pytest.raises(adapter.ActionError, match="no MLIL variable or global data variable is used"):
        go(x64, MOV_EAX)


def test_a_previous_variable_of_unknown_size_is_not_a_container(x64, monkeypatch):
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403004)

    class Untyped:
        address = 0x403000
        type = None

    monkeypatch.setattr(x64.bv, "get_previous_data_var_before", lambda addr: Untyped())
    assert adapter._data_variable(x64.bv, 0x403004) is None

    class NoAddress:
        type = bn.Type(bn.TypeClass.StructureTypeClass, 0x10)

    monkeypatch.setattr(x64.bv, "get_previous_data_var_before", lambda addr: NoAddress())
    assert adapter._data_variable(x64.bv, 0x403004) is None

    def boom(addr):
        raise RuntimeError("no data variables")

    monkeypatch.setattr(x64.bv, "get_previous_data_var_before", boom)
    assert adapter._data_variable(x64.bv, 0x403004) is None
    monkeypatch.setattr(x64.bv, "get_previous_data_var_before", lambda addr: None)
    assert adapter._data_variable(x64.bv, 0x403004) is None


def test_the_width_of_an_odd_data_variable(monkeypatch):
    class Hostile:
        @property
        def type(self):
            raise RuntimeError("gone")

    class Sized:
        type = bn.Type(bn.TypeClass.IntegerTypeClass, 0)

    assert adapter._data_width(Hostile()) == 0
    assert adapter._data_width(Sized()) == 0
    assert adapter._data_width(None) == 0


def test_a_huge_global_is_looked_up_over_its_first_bytes_only(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_WIDTH", 0x10)
    _global_uses(x64, "g_big", 0x20, (0x403000, 0x403018, 0x403008))
    result = go(x64, MOV_EAX)
    assert (result.target, result.total) == (JMP, 2)
    assert x64.bv.code_ref_queries[0][:2] == (0x403000, 0x10)
    assert bn.logs("warn") == ["g_big is 32 bytes long; only the references to its first 16 bytes are followed"]


def test_the_globals_offered_for_one_instruction_are_capped_with_a_warning(x64, variables, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_CANDIDATES", 2)
    for target in (0x403000, 0x403100, 0x403200):
        x64.bv.add_data_var(target)
        x64.bv.add_code_ref(x64.func, MOV_RAX, target)
    x64.bv.add_code_ref(x64.func, MOV_RAX, 0x403000)  # the same variable again
    prompts = Prompts(choices=[None])
    with pytest.raises(adapter.Cancelled):
        go(x64, MOV_RAX, prompts.choose)
    assert prompts.asked[0][1][2:] == [
        "data_403000 (global data at 0x403000)",
        "data_403100 (global data at 0x403100)",
    ]
    assert bn.logs("warn") == [
        "the instruction at 0x40100f references at least 3 global data variables; only the first 2 are offered"
    ]


def test_many_outgoing_references_are_all_resolved(x64, variables):
    # More than 64 code targets (a jump table): a data variable after them is still offered.
    for index in range(80):
        x64.bv.add_code_ref(x64.func, MOV_RAX, 0x402000 + index)
    x64.bv.add_data_var(0x403000, "g_late")
    x64.bv.add_code_ref(x64.func, MOV_RAX, 0x403000)
    prompts = Prompts(choices=[None])
    with pytest.raises(adapter.Cancelled):
        go(x64, MOV_RAX, prompts.choose)
    assert prompts.asked[0][1][-1] == "g_late (global data at 0x403000)"
    assert bn.logs("warn") == []


def test_truncated_global_uses_are_flagged(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_USES", 2)
    _global_uses(x64)
    result = go(x64, MOV_EAX)
    assert result.truncated and result.total == 2
    assert go(x64, MOV_MEM).truncated  # also when the uses come from the cache
    x64.func.add_variable("rax_1", [MOV_EAX, MOV_RAX])
    x64.bv.session_data.pop("quick_actions.variable")
    assert not go(x64, MOV_EAX, Prompts(choices=[0]).choose).truncated


def test_a_bit_field_edit_that_would_change_relocated_bytes_is_refused(monkeypatch):
    program = make_program(MOV_SAME + b"\xc3")
    program.bv.relocations = {X64_BASE + 6}
    monkeypatch.setattr(adapter, "plan_immediate_edit", lambda *args, **kwargs: ())
    monkeypatch.setattr(adapter, "plan_bitfield_edit", lambda *args, **kwargs: (bytes.fromhex("c7451010000001"),))
    prompts = Prompts(choices=[1], values=[0x01000010])
    with pytest.raises(adapter.ActionError, match="would change relocated bytes"):
        adapter.edit_constant_at(program.bv, X64_BASE, prompts.choose, prompts.ask_value)
    assert program.bv.writes == []


def test_a_constant_whose_fields_cannot_be_searched_counts_as_relocated(x64, monkeypatch):
    def boom(*args, **kwargs):
        raise ParseError("too long")

    monkeypatch.setattr(adapter, "find_immediate_fields", boom)
    x64.bv.relocations = {MOV_MEM + 2}
    with pytest.raises(adapter.ActionError, match="a relocation covers the instruction at 0x401008"):
        adapter.edit_constant_at(x64.bv, MOV_MEM, never_choose, Prompts().ask_value)


def test_targets_that_are_not_addresses_are_skipped(x64, monkeypatch):
    x64.bv.add_data_var(0x403000, "g")
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403000)
    x64.bv.add_code_ref(x64.func, JMP, 0x403000)
    monkeypatch.setattr(x64.bv, "get_code_refs_from", lambda addr, func=None: ["odd", None, 0x403000])
    assert go(x64, MOV_EAX).variable == "g"


# ------------------------------------------------- regression: windows, target cap, choice


def test_a_field_past_the_width_cap_is_followed_around_it(x64, monkeypatch):
    # A global longer than the cap: the bytes looked up surround the referenced field,
    # so the use under the cursor stays among the uses.
    monkeypatch.setattr(adapter, "_MAX_DATA_WIDTH", 0x10)
    _global_uses(x64, "g_big", 0x40, (0x403000, 0x403030, 0x403034))
    result = go(x64, MOV_MEM)
    assert (result.variable, result.target, result.total) == ("g_big", JMP, 2)
    assert x64.bv.code_ref_queries[0][:2] == (0x403028, 0x10)
    assert bn.logs("warn") == ["g_big is 64 bytes long; only the references to its 16 bytes from offset 0x28 are followed"]


def test_the_window_of_a_huge_global_stays_inside_it_and_is_kept_per_window(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_WIDTH", 0x10)
    _global_uses(x64, "g_big", 0x40, (0x403000, 0x403034, 0x40303C))
    token = bn.InstructionTextToken(T.DataSymbolToken, "g_big+0x3c", 0x40303C)
    cursor = adapter.Cursor(x64.func, "disassembly", token=token)
    result = go(x64, JMP, cursor=cursor)
    assert (result.target, result.total, result.wrapped) == (MOV_MEM, 2, True)
    assert x64.bv.code_ref_queries[0][:2] == (0x403030, 0x10)
    (entry,) = x64.bv.session_data["quick_actions.data_refs"]
    assert entry[2] == (0x403000, 0x40, 0x403030)
    go(x64, JMP, cursor=cursor)
    assert len(x64.bv.code_ref_queries) == 1  # the same window comes from the cache


def test_the_outgoing_references_checked_for_globals_are_capped_with_a_warning(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_TARGETS", 3)
    for index in range(4):
        x64.bv.add_code_ref(x64.func, MOV_EAX, 0x402000 + index)
    x64.bv.add_data_var(0x403000, "g_late")
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403000)
    looked_up = []
    lookup = x64.bv.get_data_var_at
    monkeypatch.setattr(x64.bv, "get_data_var_at", lambda addr: looked_up.append(addr) or lookup(addr))
    with pytest.raises(adapter.ActionError, match="no MLIL variable or global data variable is used"):
        go(x64, MOV_EAX)
    assert looked_up == [0x402000, 0x402001, 0x402002]
    assert bn.logs("warn") == [
        "the instruction at 0x401000 references at least 4 addresses; only the first 3 are checked for"
        " global data variables"
    ]


def test_the_same_outgoing_target_is_looked_up_once(x64, monkeypatch):
    x64.bv.add_data_var(0x403000, "g")
    for _ in range(3):
        x64.bv.add_code_ref(x64.func, MOV_EAX, 0x402000)
    x64.bv.add_code_ref(x64.func, MOV_EAX, 0x403000)
    x64.bv.add_code_ref(x64.func, JMP, 0x403000)
    looked_up = []
    lookup = x64.bv.get_data_var_at
    monkeypatch.setattr(x64.bv, "get_data_var_at", lambda addr: looked_up.append(addr) or lookup(addr))
    assert go(x64, MOV_EAX).variable == "g"
    assert looked_up == [0x402000, 0x403000]


def _heavy(program, monkeypatch):
    monkeypatch.setattr(adapter, "_DATA_REF_QUICK_LIMIT", 2)
    _global_uses(program)
    other = program.bv.add_function(0x500000, 0x10)
    for _ in range(3):
        program.bv.add_code_ref(other, 0x500000, 0x403000)


def test_choosing_a_heavily_referenced_global_defers_its_lookup_when_quick(x64, monkeypatch):
    _heavy(x64, monkeypatch)
    prompts = Prompts(choices=[0])
    with pytest.raises(adapter.DeferredLookup) as raised:
        adapter.choose_variable_to_follow(x64.bv, MOV_EAX, prompts.choose, quick=True)
    assert len(prompts.asked) == 1 and x64.bv.code_ref_queries == [(0x403000, 1, 3)]
    assert "quick_actions.variable" not in x64.bv.session_data
    choice = adapter.choose_variable_to_follow(x64.bv, MOV_EAX, never_choose, variable=raised.value.variable)
    assert choice == adapter.VariableChoice("g_count", 3, False)
    assert x64.bv.code_ref_queries[1:] == [(0x403000, 1, 3), (0x403000, 1, None)]
    assert go(x64, MOV_EAX, quick=True).target == MOV_MEM  # the choice holds and the uses are cached


def test_choosing_a_global_past_the_use_cap_says_the_count_is_a_lower_bound(x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_USES", 2)
    _global_uses(x64)
    choice = adapter.choose_variable_to_follow(x64.bv, MOV_EAX, Prompts(choices=[0]).choose)
    assert choice == adapter.VariableChoice("g_count", 2, True)
    assert adapter.choose_variable_at(x64.bv, MOV_EAX, Prompts(choices=[0]).choose) == ("g_count", 2)


def test_a_constant_whose_own_field_is_relocated_is_refused_before_asking(monkeypatch):
    # The displacement and the immediate both read 0x10; the displacement is relocated.
    # The immediate's bytes hold the same value but do not encode the displacement.
    program = make_program(MOV_SAME + b"\xc3")
    program.bv.relocations = {X64_BASE + 2}
    prompts = Prompts(choices=[0], values=[0x20])
    with pytest.raises(adapter.ActionError, match=r"a relocation covers the constant \+0x10 of the instruction at 0x401000"):
        adapter.edit_constant_at(program.bv, X64_BASE, prompts.choose, prompts.ask_value)
    assert prompts.value_prompts == [] and program.bv.writes == []


def test_the_unrelocated_operand_beside_an_equal_relocated_one_is_still_editable():
    program = make_program(MOV_SAME + b"\xc3")
    program.bv.relocations = {X64_BASE + 2}
    prompts = Prompts(choices=[1], values=[0x20])
    result = adapter.edit_constant_at(program.bv, X64_BASE, prompts.choose, prompts.ask_value)
    assert result.new_bytes == bytes.fromhex("c7451020000000")
    assert program.bv.writes == [(X64_BASE + 3, b"\x20")]


def test_a_field_is_probed_in_the_byte_order_of_the_architecture(monkeypatch):
    class Site:
        data = bytes.fromhex("00000010")

    decoded = []
    monkeypatch.setattr(adapter, "_decode_value", lambda site, operand, candidate: decoded.append(candidate))
    assert not adapter._encodes_operand(Site(), None, ImmediateField(0, 4, "big"))
    assert decoded == [bytes.fromhex("00000011")]  # the lowest bit of a big-endian field is in its last byte
