"""The fake Binary Ninja API itself: the other tests are only as good as this stand-in."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest
from qa_testkit import X64_BASE, X64_PROGRAM, make_program

from quick_actions.bn_adapter import convert_token
from quick_actions.core.operands import render_tokens

T = bn.InstructionTextTokenType


def text_of(arch, encoding: str, address: int = X64_BASE) -> tuple[str, int]:
    tokens, length = arch.get_instruction_text(bytes.fromhex(encoding), address)
    return " ".join("".join(token.text for token in tokens).split()), length


@pytest.mark.parametrize("address, encoding, text", X64_PROGRAM)
def test_the_test_program_decodes_as_documented(address, encoding, text):
    assert text_of(bn.x86_64_arch(), encoding, address) == (text, len(encoding) // 2)


@pytest.mark.parametrize(
    "encoding, text",
    [
        ("b878563412", "mov eax, 0x12345678"),
        ("b0ff", "mov al, 0xff"),
        ("6a80", "push 0xffffff80"),
        ("68ffffffff", "push 0xffffffff"),
        ("83c4f0", "add esp, 0xfffffff0"),
        ("81ec00100000", "sub esp, 0x1000"),
        ("c745fc01000000", "mov dword [ebp-0x4], 0x1"),
        ("c60041", "mov byte [eax], 0x41"),
        ("66b83412", "mov ax, 0x1234"),
        ("eb00", "jmp 0x401002"),
    ],
)
def test_x86_32_decoding(encoding, text):
    assert text_of(bn.x86_arch(), encoding)[0] == text


@pytest.mark.parametrize(
    "encoding, text",
    [
        ("48b88877665544332211", "mov rax, 0x1122334455667788"),
        ("4883ec28", "sub rsp, 0x28"),
        ("6aff", "push 0xffffffffffffffff"),
        ("c745080a000000", "mov dword [rbp+0x8], 0xa"),
        ("48c745f8ffffffff", "mov qword [rbp-0x8], 0xffffffffffffffff"),
        ("4805f0ffffff", "add rax, 0xfffffffffffffff0"),
        ("660510 00".replace(" ", ""), "add ax, 0x10"),
    ],
)
def test_x86_64_decoding(encoding, text):
    assert text_of(bn.x86_64_arch(), encoding)[0] == text


@pytest.mark.parametrize("encoding", ["", "0f0b", "b8", "83", "8300", "c7", "c74500", "c60110", "c701", "48", "e8000000", "6690"])
def test_x86_undecodable_input(encoding):
    assert bn.x86_64_arch().get_instruction_text(bytes.fromhex(encoding), X64_BASE) == ([], 0)


def test_mips_and_aarch64_decoding():
    mips = bn.mips32_arch()
    assert text_of(mips, "24021234") == ("addiu $v0, $zero, 0x1234", 4)
    assert text_of(mips, "2402ffff") == ("addiu $v0, $zero, 0xffffffff", 4)
    assert text_of(mips, "3402ffff") == ("ori $v0, $zero, 0xffff", 4)
    assert text_of(mips, "00000000") == ("nop", 4)
    assert mips.get_instruction_text(bytes.fromhex("8c020000"), 0) == ([], 0)
    assert mips.get_instruction_text(b"\x24\x02", 0) == ([], 0)
    arm = bn.aarch64_arch()
    assert text_of(arm, (0x52800000 | (0x1234 << 5) | 3).to_bytes(4, "little").hex()) == ("mov w3, #0x1234", 4)
    assert text_of(arm, "1f2003d5") == ("nop", 4)
    assert arm.get_instruction_text(bytes(4), 0) == ([], 0)
    assert arm.get_instruction_text(b"\x1f", 0) == ([], 0)


def test_tokens_have_the_real_types_and_operands():
    tokens, _ = bn.x86_64_arch().get_instruction_text(bytes.fromhex("c745f810000000"), X64_BASE)
    assert [token.type for token in tokens] == [
        T.InstructionToken,
        T.TextToken,
        T.TextToken,
        T.BeginMemoryOperandToken,
        T.RegisterToken,
        T.IntegerToken,
        T.EndMemoryOperandToken,
        T.OperandSeparatorToken,
        T.IntegerToken,
    ]
    assert render_tokens(convert_token(token) for token in tokens) == "mov     dword [rbp-0x8], 0x10"
    assert str(tokens[0]) == "mov" and repr(tokens[0]) == "'mov'" and tokens[0].width == 3


def test_scripted_assembler_and_nops():
    arch = bn.x86_64_arch()
    arch.assembly["nop"] = b"\x90"
    assert arch.assemble("  nop ", 0x10) == b"\x90"
    with pytest.raises(ValueError, match="Could not assemble"):
        arch.assemble("hlt")
    assert arch.assemble_calls == [("  nop ", 0x10), ("hlt", 0)]
    assert arch.convert_to_nop(b"\x00\x00", 0) == b"\x90\x90"
    assert bn.aarch64_arch().convert_to_nop(b"\x00\x00", 0) is None
    assert bn.FakeArchitecture("none", bn.decode_aarch64).convert_to_nop(b"\x00" * 4) is None
    assert repr(arch) == "<arch: x86_64>"


# ---------------------------------------------------------------- binary view


def test_view_geometry_and_data():
    bv = bn.FakeBinaryView(b"\x01\x02\x03\x04", start=0x1000, arch=bn.x86_arch())
    assert (bv.start, bv.end, bv.length, bv.entry_point) == (0x1000, 0x1004, 4, 0x1000)
    assert bv.address_size == 4 and bv.endianness == bn.Endianness.LittleEndian
    assert bv.read(0x1001, 2) == b"\x02\x03" and bv.read(0x1003, 5) == b"\x04"
    assert bv.read(0x0FFF, 2) == b"" and bv.read(0x2000, 1) == b""
    with pytest.raises(ValueError):
        bv.read(-1, 1)
    assert bv.write(0x1002, b"\xaa\xbb\xcc") == 2 and bv.read(0x1000, 4) == b"\x01\x02\xaa\xbb"
    assert bv.write(0x2000, b"\x00") == 0 and bv.write(0x1000, "A") == 1
    with pytest.raises(TypeError):
        bv.write(0x1000, [1])
    assert bv.writes == [(0x1002, b"\xaa\xbb"), (0x1000, b"A")]
    assert bv.is_valid_offset(0x1003) and not bv.is_valid_offset(0x1004)
    assert "FakeBinaryView" in repr(bv)
    archless = bn.FakeBinaryView(b"")
    assert archless.address_size == 8 and archless.endianness == bn.Endianness.LittleEndian


def test_segments_and_sections():
    bv = bn.FakeBinaryView(bytes(0x20), start=0x1000)
    (segment,) = bv.segments
    assert (segment.start, segment.end, segment.data_length, segment.executable) == (0x1000, 0x1020, 0x20, True)
    assert bv.get_segment_at(0x101F) is segment and bv.get_segment_at(0x1020) is None
    assert list(bv.sections) == [".text"] and bv.get_sections_at(0x1000) == [bv.sections[".text"]]
    assert bv.get_sections_at(0x5000) == []
    assert "segment" in repr(segment) and ".text" in repr(bv.sections[".text"])
    custom = bn.FakeBinaryView(
        bytes(8), segments=[bn.FakeSegment(0, 8, writable=True)], sections=[bn.FakeSection(".data", 0, 8, "ReadWriteDataSectionSemantics")]
    )
    assert custom.segments[0].writable and 3 in custom.sections[".data"]


def test_functions():
    program = make_program()
    other = program.bv.add_function(0x500000, 0x10, name="other")
    assert program.bv.functions == [program.func, other]
    assert program.bv.get_functions_containing(0x500005) == [other]
    assert program.bv.get_function_at(X64_BASE) is program.func and program.bv.get_function_at(X64_BASE + 1) is None
    assert program.bv.get_functions_at(0x500000) == [other]
    assert (program.func.lowest_address, other.highest_address) == (X64_BASE, 0x50000F)
    assert repr(other) == "<func: other@0x500000>" and program.func.name == "sub_401000"


def test_instruction_length():
    program = make_program()
    assert program.bv.get_instruction_length(X64_BASE) == 5
    assert program.bv.get_instruction_length(X64_BASE + 5, program.arch) == 3
    assert make_program(bytes.fromhex("0f0b")).bv.get_instruction_length(X64_BASE) == 0


def test_symbols():
    bv = bn.FakeBinaryView(bytes(16), start=0x1000)
    main = bn.Symbol(bn.SymbolType.FunctionSymbol, 0x1000, "main")
    data = bn.Symbol("DataSymbol", 0x1008, "g_flag", raw_name="_g_flag")
    bv.define_user_symbol(main)
    bv.define_user_symbol(data)
    assert bv.get_symbol_at(0x1000) is main and bv.get_symbol_at(0x1004) is None
    assert bv.get_symbol_by_raw_name("_g_flag") is data and bv.get_symbol_by_raw_name("x") is None
    assert bv.get_symbols() == [main, data] and bv.get_symbols(0x1004, 8) == [data] and bv.get_symbols(0x1000) == [main]
    renamed = bn.Symbol(bn.SymbolType.FunctionSymbol, 0x1000, "start")
    bv.define_user_symbol(renamed)
    assert bv.get_symbol_at(0x1000) is renamed and len(bv.get_symbols()) == 2
    assert (data.type, data.full_name, data.name, main.raw_name) == (bn.SymbolType.DataSymbol, "g_flag", "g_flag", "main")
    assert "main" in repr(main)


def test_metadata_and_comments():
    bv = bn.FakeBinaryView(bytes(4))
    value = {"a": [1, 2]}
    bv.store_metadata("key", value)
    value["a"].append(3)
    assert bv.query_metadata("key") == {"a": [1, 2]}
    with pytest.raises(KeyError):
        bv.query_metadata("missing")
    with pytest.raises(TypeError):
        bv.store_metadata("key", object())
    with pytest.raises(TypeError):
        bv.store_metadata(1, "x")
    bv.remove_metadata("key")
    bv.remove_metadata("key")
    assert bv.metadata_store == {}
    bv.set_comment_at(0x10, "note")
    assert bv.get_comment_at(0x10) == "note" and bv.get_comment_at(0x11) == ""
    bv.set_comment_at(0x10, "")
    assert bv.comments == {}


def test_types():
    bv = bn.FakeBinaryView(bytes(4))
    enumeration = bn.Type.enumeration(members=["A", ("B", 5), bn.EnumerationMember("C", 7)])
    bv.define_user_type("E", enumeration)
    type_id = bv.get_type_id("E")
    assert bv.get_type_by_name("E") is enumeration and bv.get_type_by_id(type_id) is enumeration
    assert [(m.name, m.value) for m in enumeration.members] == [("A", 0), ("B", 5), ("C", 7)]
    replacement = bn.Type.enumeration(members=[("X", 1)], width=2)
    bv.define_user_type("E", replacement)
    assert bv.get_type_id("E") == type_id and bv.get_type_by_name("E") is replacement and replacement.width == 2
    assert bv.get_type_by_name("missing") is None and bv.get_type_id("missing") == "" and bv.get_type_by_id("x") is None
    with pytest.raises(NotImplementedError):
        bv.define_user_type("F", "enum F { A }")
    with pytest.raises(ValueError):
        bv.define_user_type(None, enumeration)
    assert "EnumerationTypeClass" in repr(enumeration)


def test_undoable_transactions():
    program = make_program()
    bv = program.bv
    with bv.undoable_transaction():
        bv.write(X64_BASE, b"\x90")
        program.func.set_int_display_type(X64_BASE, 1, 1, bn.IntegerDisplayType.BinaryDisplayType)
    with pytest.raises(RuntimeError):
        with bv.undoable_transaction():
            bv.write(X64_BASE + 1, b"\x90")
            raise RuntimeError("abort")
    with bv.undoable_transaction():
        pass  # no change, no undo entry
    assert bv.transactions == ["begin", "commit", "begin", "revert", "begin", "commit"]
    assert bv.read(X64_BASE, 2) == b"\x90\x01" and len(bv.undo_stack) == 1
    bv.undo()
    assert bv.read(X64_BASE, 1) == b"\xb8" and program.func.display_types == {}
    bv.undo()  # nothing left: no error
    bv.redo()
    assert bv.read(X64_BASE, 1) == b"\x90" and program.func.display_types
    bv.redo()


def test_relocations_and_write_limits():
    bv = bn.FakeBinaryView(bytes(8))
    bv.relocations = {bv.start + 2}
    with pytest.raises(bn.RelocationWriteException):
        bv.write(bv.start, b"\x01\x02\x03")
    assert bv.write(bv.start, b"\x01\x02\x03", except_on_relocation=False) == 3
    bv.write_limit = 1
    assert bv.write(bv.start + 4, b"\x01\x02") == 1


def test_navigation_and_session_data():
    bv = bn.FakeBinaryView(bytes(4))
    assert bv.view == "Linear:Fake" and bv.navigate(bv.view, 2) is True
    bv.view = "Graph:Fake"
    bv.navigate_result = False
    assert bv.navigate(bv.view, 3) is False
    assert bv.navigations == [("Linear:Fake", 2), ("Graph:Fake", 3)]
    bv.session_data["x"] = 1
    assert bn.FakeBinaryView(bytes(4)).session_data == {}
    assert bv.file.session_id != bn.FakeBinaryView().file.session_id


# ------------------------------------------------------------------ functions


def test_integer_display_types():
    program = make_program()
    func = program.func
    assert func.get_int_display_type(X64_BASE, 1, 1) == bn.IntegerDisplayType.DefaultIntegerDisplayType
    func.set_int_display_type(X64_BASE, 1, 1, "SignedDecimalDisplayType")
    assert func.get_int_display_type(X64_BASE, 1, 1, program.arch) == bn.IntegerDisplayType.SignedDecimalDisplayType
    assert func.get_int_enum_display_typeid(X64_BASE, 1, 1) == ""
    with pytest.raises(ValueError):
        func.set_int_display_type(X64_BASE, 1, 1, bn.IntegerDisplayType.EnumerationDisplayType, None, "missing-id")
    program.bv.define_user_type("E", bn.Type.enumeration(members=[("A", 1)]))
    type_id = program.bv.get_type_id("E")
    func.set_int_display_type(X64_BASE, 1, 1, bn.IntegerDisplayType.EnumerationDisplayType, None, type_id)
    assert func.get_int_enum_display_typeid(X64_BASE, 1, 1) == type_id
    assert func.get_int_enum_display_typeid(X64_BASE, 2, 1) == ""
    func.set_int_display_type(X64_BASE, 1, 1, 0)
    assert func.display_types == {} and len(func.display_calls) == 3


def test_variable_references():
    program = make_program()
    func = program.func
    var = func.add_variable("x", [X64_BASE, X64_BASE + 5, X64_BASE + 5])
    high = func.add_variable("y", [X64_BASE + 8], il="hlil", storage=-8)
    assert [ref.address for ref in func.get_mlil_var_refs(var)] == [X64_BASE, X64_BASE + 5, X64_BASE + 5]
    assert func.get_mlil_var_refs(high) == []
    refs = func.get_mlil_var_refs_from(X64_BASE + 5)
    assert [ref.var for ref in refs] == [var, var] and refs[0].src.il_type == bn.FunctionGraphType.MediumLevelILFunctionGraph
    assert [ref.var for ref in func.get_mlil_var_refs_from(X64_BASE, 8)] == [var, var, var]
    assert func.get_hlil_var_refs_from(X64_BASE + 8)[0].var is high
    assert func.get_hlil_var_refs(high)[0].il_type == bn.FunctionGraphType.HighLevelILFunctionGraph
    assert (var.name, str(var), repr(var), high.storage, var.function) == ("x", "x", "<var x>", -8, func)
    assert var.source_type == bn.VariableSourceType.RegisterVariableSourceType
    assert var == bn.Variable(func, 1, var.index, var.storage) and var != high and len({var, high}) == 2
    assert (var == "x") is False
    assert bn.Variable(func, 0, 0, 0x10).name == "var_10"


# ------------------------------------------------------------ module services


def test_plugin_command_registry():
    action = lambda bv: None  # noqa: E731
    bn.PluginCommand.register("A", "a", action)
    bn.PluginCommand.register_for_address("B", "b", action, lambda bv, addr: True)
    bn.PluginCommand.register_for_range("C", "c", action)
    bn.PluginCommand.register_for_function("D", "d", action)
    assert bn.PluginCommand.names() == ["A", "B", "C", "D"]
    assert [entry["kind"] for entry in bn.PluginCommand.registered] == ["global", "address", "range", "function"]
    assert bn.PluginCommand.find("B")["is_valid"](None, 0) is True
    with pytest.raises(KeyError):
        bn.PluginCommand.find("Z")
    for bad in (("", "x", action, None), ("x", None, action, None), ("x", "x", None, None), ("x", "x", action, 5)):
        with pytest.raises(TypeError):
            bn.PluginCommand.register(*bad)


def test_settings():
    settings = bn.Settings()
    assert settings.register_group("g", "Group") and not settings.register_group("", "x")
    good = {"title": "T", "type": "boolean", "default": True, "description": "d"}
    assert settings.register_setting("g.flag", json.dumps(good))
    assert not settings.register_setting("g.flag", json.dumps(good))  # already registered
    assert not settings.register_setting("other.flag", json.dumps(good))  # unknown group
    assert not settings.register_setting("noperiod", json.dumps(good))
    assert not settings.register_setting("g.bad", "{not json")
    assert not settings.register_setting("g.list", "[]")
    assert not settings.register_setting("g.type", json.dumps(dict(good, type="color")))
    assert not settings.register_setting("g.title", json.dumps({"type": "boolean", "description": "d"}))
    choice = {"title": "C", "type": "string", "default": "z", "enum": ["a", "b"], "description": "d"}
    assert not settings.register_setting("g.choice", json.dumps(choice))
    assert settings.register_setting("g.choice", json.dumps(dict(choice, default="a")))
    number = {"title": "N", "type": "number", "default": 3, "description": "d"}
    assert settings.register_setting("g.number", json.dumps(number))
    assert settings.contains("g.flag") and not settings.contains("g.none")
    assert settings.get_bool("g.flag") is True and settings.get_string("g.choice") == "a" and settings.get_integer("g.number") == 3
    assert settings.set_bool("g.flag", False) and settings.set_string("g.choice", "b") and settings.set_integer("g.number", 9)
    assert not settings.set_bool("g.none", True)
    assert (bn.Settings().get_bool("g.flag"), bn.Settings().get_string("g.choice"), bn.Settings().get_integer("g.number")) == (False, "b", 9)
    assert settings.get_bool("g.unknown") is False and settings.get_string("g.unknown") == ""


def test_background_tasks_run_synchronously():
    class Task(bn.BackgroundTaskThread):
        def __init__(self):
            super().__init__("working", can_cancel=True)
            self.ran = False

        def run(self):
            self.ran = True
            self.progress = "done"

    task = Task()
    task.start()
    task.join()
    assert task.ran and task.finished and task.progress == "done" and task.can_cancel
    assert bn.BackgroundTaskThread.started == [task]
    task.cancel()
    assert task.cancelled
    plain = bn.BackgroundTaskThread()
    plain.start()
    assert plain.finished


def test_interaction_stubs():
    assert bn.get_text_line_input("p", "t") is None
    bn.queue_answers("get_text_line_input", "abc", b"raw")
    assert bn.get_text_line_input("p", "t") == b"abc" and bn.get_text_line_input("p", "t") == b"raw"
    bn.queue_answers("get_int_input", 5)
    assert bn.get_int_input("p", "t") == 5 and bn.get_int_input("p", "t") is None
    bn.queue_answers("get_choice_input", 1)
    assert bn.get_choice_input("p", "t", ["a", "é"]) == 1
    with pytest.raises(UnicodeEncodeError):
        bn.get_choice_input("p", "t", ["☃"])
    assert bn.show_message_box("t", "x") == bn.MessageBoxButtonResult.OKButton
    assert bn.show_message_box("t", "x", bn.MessageBoxButtonSet.YesNoButtonSet) == bn.MessageBoxButtonResult.NoButton
    bn.show_markdown_report("r", "# md", "md")
    bn.show_plain_text_report("r", "text")
    assert [report["kind"] for report in bn.reports] == ["markdown", "text"]
    assert len(bn.message_boxes) == 2
    assert len(bn.interaction_calls) == 6  # the choice that could not be encoded never reached the UI


def test_logging_and_threads():
    bn.log_debug("d")
    bn.log_info("i", "L")
    bn.log_warn("w")
    bn.log_error("e")
    bn.log_alert("a")
    assert bn.logs() == ["d", "i", "w", "e", "a"] and bn.logs("info") == ["i"] and bn.logs(contains="w") == ["w"]
    assert bn.log_messages[1] == ("info", "L", "i")
    calls = []
    bn.execute_on_main_thread(lambda: calls.append(1))
    bn.execute_on_main_thread_and_wait(lambda: calls.append(2))
    assert calls == [1, 2] and bn.is_main_thread() and len(bn.main_thread_calls) == 2
    assert bn.core_ui_enabled() is True
    bn.set_ui_enabled(False)
    assert bn.core_ui_enabled() is False


def test_reset_clears_everything():
    bn.log_info("x")
    bn.queue_answers("get_int_input", 1)
    bn.Settings().register_group("g", "G")
    bn.set_ui_enabled(False)
    bn.reset()
    assert not bn.log_messages and not bn.Settings.groups and bn.get_int_input("p", "t") is None
    assert bn.core_ui_enabled() is True


def test_enum_spot_values():
    """A few values from Binary Ninja's enums.py (the full comparison is in test_api_conformance.py)."""
    assert bn.IntegerDisplayType.EnumerationDisplayType == 12
    assert bn.InstructionTextTokenType.PossibleAddressToken == 5
    assert bn.SymbolType.DataSymbol == 3
    assert bn.HighlightStandardColor.OrangeHighlightColor == 7
    assert bn.TypeClass.EnumerationTypeClass == 5
    assert bn.FunctionGraphType.InvalidILViewType == -1
    assert bn.SettingsScope.SettingsResourceScope == 16
    assert bn.ConstantReference(1, 4, False, False).size == 4
