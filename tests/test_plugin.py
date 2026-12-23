"""plugin.py: commands, prompts, settings and registration, through the fake API."""

from __future__ import annotations

import json

import binaryninja as bn
import binaryninjaui as ui
import pytest
from qa_testkit import ADD_ESP, CALL, JMP, MOV_EAX, MOV_MEM, MOV_RAX, NOP, PUSH_0, RETN, make_program

from quick_actions import bn_adapter as adapter
from quick_actions import plugin
from quick_actions.core.display_cycle import DISPLAY_ORDER, MAX_DISPLAY_ORDER_ENTRIES

NAMES = [
    "Cycle Constant Display Forward",
    "Cycle Constant Display Backward",
    "Display Constant as BOOL",
    "Reset Constant Display",
    "Choose Constant...",
    "Edit Constant...",
    "Next Variable Use",
    "Previous Variable Use",
    "Choose Variable to Follow...",
]
SETTING_KEYS = {
    "quick_actions.allowReassembly",
    "quick_actions.confirmReassembly",
    "quick_actions.wrapNavigation",
    "quick_actions.navigationIL",
    "quick_actions.displayCycle",
}
YES = bn.MessageBoxButtonResult.YesButton
T = bn.InstructionTextTokenType


@pytest.fixture
def commands(monkeypatch):
    """Register the plugin (again) and return its commands by short name."""
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register() is True
    return {entry["name"][len(plugin.MENU) :]: entry for entry in bn.PluginCommand.registered}


@pytest.fixture
def variables(x64):
    x64.func.add_variable("rax_1", [MOV_EAX, MOV_RAX, JMP])
    x64.func.add_variable("result", [MOV_EAX, RETN], il="hlil")
    return x64


@pytest.fixture
def no_bit_fields(monkeypatch):
    monkeypatch.setattr(adapter, "plan_bitfield_edit", lambda *args, **kwargs: ())


def run(commands, name, program, address):
    commands[name]["action"](program.bv, address)


def edit_with(commands, program, address, *answers):
    bn.queue_answers("get_form_input", *answers)
    run(commands, "Edit Constant...", program, address)


def statuses():
    return [text for text, _ in ui.status_messages]


# ----------------------------------------------------------------- registration


def test_command_table():
    table = plugin.command_table()
    assert [name for name, *_ in table] == [plugin.MENU + name for name in NAMES]
    for name, description, action, is_valid in table:
        assert name.startswith("Quick Actions\\") and description
        assert hasattr(action, "__wrapped__") and hasattr(is_valid, "__wrapped__")


def test_command_names_say_what_they_change():
    for name in NAMES[:6]:
        assert "Constant" in name, name
    descriptions = {name: description for name, description, *_ in plugin.command_table()}
    assert "disassembly instruction" in descriptions[plugin.MENU + "Edit Constant..."]
    assert "QA_BOOL" in descriptions[plugin.MENU + "Display Constant as BOOL"]


def test_register_adds_settings_and_address_commands(commands):
    assert list(commands) == NAMES
    assert {entry["kind"] for entry in bn.PluginCommand.registered} == {"address"}
    assert bn.Settings.groups == {"quick_actions": "Quick Actions"}
    assert set(bn.Settings.schema) == SETTING_KEYS
    settings = bn.Settings()
    assert settings.get_bool("quick_actions.allowReassembly") is True
    assert settings.get_bool("quick_actions.confirmReassembly") is True
    assert settings.get_bool("quick_actions.wrapNavigation") is True
    assert settings.get_string("quick_actions.navigationIL") == "auto"
    assert settings.get_string_list("quick_actions.displayCycle") == list(DISPLAY_ORDER)
    assert bn.Settings.schema["quick_actions.navigationIL"]["enum"] == ["auto", "mlil", "hlil"]
    assert len(bn.Settings.schema["quick_actions.navigationIL"]["enumDescriptions"]) == 3
    assert bn.Settings.schema["quick_actions.displayCycle"]["type"] == "array"
    for key, properties in plugin.SETTINGS:
        assert json.loads(json.dumps(properties)) == bn.Settings.schema[key]
        assert properties["ignore"] == ["SettingsProjectScope", "SettingsResourceScope"]
    assert not bn.logs("warn")


def test_the_display_cycle_setting_names_every_display():
    description = dict(plugin.SETTINGS)["quick_actions.displayCycle"]["description"]
    from quick_actions.core.display_cycle import ALL_DISPLAYS

    for name in ALL_DISPLAYS:
        assert name in description
    assert "QA_BOOL" in description


def test_register_runs_once(commands):
    before = list(bn.PluginCommand.registered)
    assert plugin.register() is False
    assert bn.PluginCommand.registered == before


def test_settings_that_cannot_be_registered_are_reported(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin.register()
    assert len(bn.logs("warn", "could not register the setting")) == len(SETTING_KEYS)


def test_registering_again_in_the_same_process_does_not_warn(monkeypatch):
    # A second copy of the plugin (or a reload) finds every key registered already:
    # register_setting returns False for them, but each setting exists and works.
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register() is True
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register() is True
    assert set(bn.Settings.schema) == SETTING_KEYS
    assert not bn.logs("warn", "could not register the setting")


# --------------------------------------------------------------- display


def test_cycle_display_forward(commands, x64):
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    assert bn.logs("info") == ["0x401000: 0x1 is now shown as signed decimal"]
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    assert bn.logs("info")[-1] == "0x401000: 0x1 is now shown as binary"


def test_cycle_display_backward_reports_the_new_type(commands, x64):
    run(commands, "Cycle Constant Display Backward", x64, MOV_EAX)
    assert bn.logs("info") == [
        "0x401000: 0x1 is now shown as QA_BOOL (FALSE/TRUE); defined the type QA_BOOL (FALSE = 0, TRUE = 1) in this file"
    ]
    assert x64.bv.get_type_by_name("QA_BOOL") is not None


def test_the_cycle_setting_is_honoured(commands, x64):
    bn.Settings().set_string_list("quick_actions.displayCycle", ["hex", "unsigned"])
    run(commands, "Cycle Constant Display Forward", x64, ADD_ESP)
    assert bn.logs("info") == ["0x401005: 0x10 is now shown as unsigned decimal"]


def test_a_cycle_setting_with_unknown_names_warns_and_uses_the_rest(commands, x64):
    bn.Settings().set_string_list("quick_actions.displayCycle", ["bogus", "signed"])
    run(commands, "Cycle Constant Display Forward", x64, ADD_ESP)
    assert bn.logs("warn") == ["the setting quick_actions.displayCycle has unknown displays, which are ignored: bogus"]
    assert bn.logs("info") == ["0x401005: 0x10 is now shown as signed decimal"]


def test_cycle_setting_entries_past_the_cap_are_reported(commands, x64):
    # 60 unknown names and then a known one: the known one is past the cap, and the
    # warning must say so instead of only claiming the setting names no display.
    names = ["bogus"] * MAX_DISPLAY_ORDER_ENTRIES + ["hex"]
    bn.Settings().set_string_list("quick_actions.displayCycle", names)
    assert plugin._display_order() == DISPLAY_ORDER
    assert bn.logs("warn")[0] == (
        f"the setting quick_actions.displayCycle has {MAX_DISPLAY_ORDER_ENTRIES + 1} entries; only the first"
        f" {MAX_DISPLAY_ORDER_ENTRIES} are read and the other 1 are ignored"
    )
    assert "names no known display" in bn.logs("warn")[1]


def test_cycle_setting_at_the_cap_is_read_whole(commands, x64):
    names = ["bogus"] * (MAX_DISPLAY_ORDER_ENTRIES - 1) + ["hex"]
    bn.Settings().set_string_list("quick_actions.displayCycle", names)
    assert plugin._display_order() == ("hex",)
    assert not bn.logs("warn", contains="entries; only the first")


def test_an_unusable_cycle_setting_falls_back_to_the_default(commands, x64, monkeypatch):
    bn.Settings().set_string_list("quick_actions.displayCycle", ["bogus"])
    run(commands, "Cycle Constant Display Forward", x64, ADD_ESP)
    assert "names no known display" in bn.logs("warn")[0]
    assert bn.logs("info") == ["0x401005: 0x10 is now shown as signed decimal"]

    def boom(self, key):
        raise RuntimeError("no list settings")

    monkeypatch.setattr(bn.Settings, "get_string_list", boom)
    assert plugin._display_order() == DISPLAY_ORDER


def test_display_as_bool(commands, x64):
    run(commands, "Display Constant as BOOL", x64, PUSH_0)
    run(commands, "Display Constant as BOOL", x64, MOV_EAX)
    assert bn.logs("info") == [
        "0x401016: 0x0 is now shown as FALSE (QA_BOOL); defined the type QA_BOOL (FALSE = 0, TRUE = 1) in this file",
        "0x401000: 0x1 is now shown as TRUE (QA_BOOL)",
    ]


def test_replacing_another_enumeration_is_mentioned(commands, x64):
    x64.bv.define_user_type("Mode", bn.Type.enumeration(members=[("OFF", 0), ("ON", 1)]))
    mode = x64.bv.get_type_id("Mode")
    x64.func.set_int_display_type(MOV_EAX, 1, 1, bn.IntegerDisplayType.EnumerationDisplayType, x64.arch, mode)
    run(commands, "Display Constant as BOOL", x64, MOV_EAX)
    assert bn.logs("info")[0].endswith("; it was shown with Mode before, which the enum step of the cycle brings back")
    x64.func.set_int_display_type(MOV_EAX, 1, 1, bn.IntegerDisplayType.EnumerationDisplayType, x64.arch, mode)
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    assert bn.logs("info")[1] == (
        "0x401000: 0x1 is now shown as unsigned hexadecimal; "
        "it was shown with Mode before, which the enum step of the cycle brings back"
    )
    run(commands, "Cycle Constant Display Backward", x64, MOV_EAX)
    assert bn.logs("info")[2] == "0x401000: 0x1 is now shown as Mode"


def test_reset_display(commands, x64):
    run(commands, "Cycle Constant Display Forward", x64, ADD_ESP)
    run(commands, "Reset Constant Display", x64, ADD_ESP)
    assert bn.logs("info")[-1] == "0x401005: 0x10 is now shown as the default display"


def test_several_constants_are_offered_in_a_choice_prompt(commands, x64):
    bn.queue_answers("get_choice_input", 1)
    run(commands, "Cycle Constant Display Forward", x64, MOV_MEM)
    name, (prompt, title, choices) = bn.interaction_calls[0]
    assert name == "get_choice_input" and title == "Quick Actions"
    assert choices == ["-0x8 (memory operand 1)", "0x10 (operand 2)"]
    assert "mov dword [rbp-0x8], 0x10" in prompt
    assert bn.logs("info") == ["0x401008: 0x10 is now shown as signed decimal"]


def test_the_choice_is_kept_for_repeated_presses_and_forgotten_by_other_commands(commands, x64):
    bn.queue_answers("get_choice_input", 1, 0)
    bn.queue_answers("get_form_input", None)
    run(commands, "Cycle Constant Display Forward", x64, MOV_MEM)
    run(commands, "Cycle Constant Display Forward", x64, MOV_MEM)
    assert len([call for call in bn.interaction_calls if call[0] == "get_choice_input"]) == 1
    run(commands, "Edit Constant...", x64, MOV_MEM)  # another command: the choice is forgotten
    run(commands, "Reset Constant Display", x64, MOV_MEM)
    assert len([call for call in bn.interaction_calls if call[0] == "get_choice_input"]) == 3


def test_choose_constant(commands, x64):
    bn.queue_answers("get_choice_input", 0)
    run(commands, "Choose Constant...", x64, MOV_MEM)
    assert bn.logs("info") == [
        "0x401008: the display commands now use -0x8 (memory operand 1) while the cursor stays on this instruction"
    ]
    run(commands, "Cycle Constant Display Forward", x64, MOV_MEM)
    assert bn.logs("info")[-1] == "0x401008: -0x8 is now shown as signed decimal"


def test_choose_constant_failures_open_a_message_box(commands, x64):
    run(commands, "Choose Constant...", x64, NOP)
    (box,) = bn.message_boxes
    assert box["title"] == "Quick Actions: Choose Constant" and "no integer constant" in box["text"]


def test_a_dismissed_choice_does_nothing(commands, x64):
    run(commands, "Cycle Constant Display Forward", x64, MOV_MEM)  # no queued answer: the prompt returns None
    assert not bn.log_messages and not bn.message_boxes and x64.func.display_calls == []


def test_key_commands_only_log_their_failures(commands, x64):
    run(commands, "Cycle Constant Display Forward", x64, NOP)
    run(commands, "Display Constant as BOOL", x64, ADD_ESP)
    run(commands, "Reset Constant Display", x64, 0x500000)
    assert bn.logs("warn") == [
        "Cycle Constant Display Forward: the instruction at 0x401025 has no integer constant",
        "Display Constant as BOOL: the instruction at 0x401005 has no constant equal to 0 or 1",
        "Reset Constant Display: no function contains 0x500000",
    ]
    assert bn.message_boxes == []


def test_results_and_failures_reach_the_status_bar(commands, x64):
    ui.show(x64.bv, NOP, function=x64.func)
    run(commands, "Cycle Constant Display Forward", x64, NOP)
    ui.show(x64.bv, ADD_ESP, function=x64.func)
    run(commands, "Cycle Constant Display Forward", x64, ADD_ESP)
    assert statuses() == [
        "Quick Actions: Cycle Constant Display Forward: the instruction at 0x401025 has no integer constant",
        "Quick Actions: 0x401005: 0x10 is now shown as signed decimal",
    ]
    assert bn.message_boxes == []


def test_the_constant_under_the_cursor_is_used(commands, x64):
    token = bn.InstructionTextToken(T.IntegerToken, "-0x8", 2**64 - 8, 8)
    ui.show(x64.bv, MOV_MEM, function=x64.func, token=token)
    run(commands, "Cycle Constant Display Forward", x64, MOV_MEM)
    assert bn.interaction_calls == []
    assert bn.logs("info") == ["0x401008: -0x8 is now shown as signed decimal"]


def test_il_constants_are_reported_as_such(commands, x64):
    token = bn.InstructionTextToken(T.IntegerToken, "0x2a", 0x2A, 4)
    token.il_expr_index = 4
    x64.func.il_lines["hlil"][MOV_EAX] = [bn.InstructionTextToken(T.TextToken, "return "), token]
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="hlil", instr_index=0, token=token)
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    assert bn.logs("info") == ["0x401000: 0x2a (HLIL constant) is now shown as signed decimal"]


def test_choice_labels_are_made_latin1_safe(monkeypatch):
    seen = {}

    def fake_choice(prompt, title, choices):
        seen["choices"] = choices
        seen["prompt"] = prompt
        return 0

    monkeypatch.setattr(bn, "get_choice_input", fake_choice)
    assert plugin._choose("pick ✓", ["café", "☃ snow"]) == 0
    assert seen == {"choices": ["café", "? snow"], "prompt": "pick ?"}


# ---------------------------------------------------------------- editing


def test_edit_constant(commands, x64):
    edit_with(commands, x64, MOV_EAX, "0x20")
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b820000000")
    name, (labels, title, defaults) = bn.interaction_calls[0]
    assert name == "get_form_input" and title == "Quick Actions: Edit Constant"
    assert labels[0] == "Constant 0x1 at 0x401000 (4-byte operand: -0x80000000 to 0xffffffff (signed or unsigned))"
    assert "'A' or 'RIFF'" in labels[1] and "0x1000+0x20" in labels[1] and "memcpy" in labels[1]
    assert labels[2] == "New value:" and defaults == ["0x1"]
    assert bn.logs("info") == ["0x401000: 0x1 -> 0x20 (in place): b8 01 00 00 00 -> b8 20 00 00 00"]


def test_edit_constant_runs_in_a_cancellable_background_task(commands, x64):
    edit_with(commands, x64, MOV_EAX, "0x20")
    (task,) = bn.BackgroundTaskThread.started
    assert task.can_cancel is True and task.finished and not task.cancelled
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b820000000")
    lock = plugin._edit_lock(x64.bv)
    assert lock.acquire(blocking=False)  # released when the task ended
    lock.release()


def test_only_one_edit_runs_per_file(commands, x64):
    lock = plugin._edit_lock(x64.bv)
    assert lock.acquire(blocking=False)
    try:
        edit_with(commands, x64, MOV_EAX, "0x20")
    finally:
        lock.release()
    assert bn.BackgroundTaskThread.started == [] and x64.bv.writes == []
    (box,) = bn.message_boxes
    assert "an earlier Edit Constant in this file is still running" in box["text"]
    assert plugin._edit_lock(x64.bv) is not plugin._navigation_lock(x64.bv)


def test_cancelling_edit_constant_stops_the_encoding_search(commands, x64, monkeypatch):
    probes = []
    decode = adapter._decode_value

    def counting(site, operand, candidate):
        probes.append(candidate)
        if len(probes) == 5:
            bn.BackgroundTaskThread.started[-1].cancel()  # the user cancels the running task
        return decode(site, operand, candidate)

    monkeypatch.setattr(adapter, "_decode_value", counting)
    edit_with(commands, x64, ADD_ESP, "0x80")  # fits no byte-aligned field: the bits are probed
    (task,) = bn.BackgroundTaskThread.started
    assert task.can_cancel and task.cancelled and task.finished
    assert task.progress == "Quick Actions: Edit Constant: searching encodings"
    assert 5 <= len(probes) < 5 + 2
    assert x64.bv.writes == [] and x64.arch.assemble_calls == [] and bn.message_boxes == []
    assert not bn.logs("info") and not bn.logs("warn") and not bn.logs("error")
    lock = plugin._edit_lock(x64.bv)
    assert lock.acquire(blocking=False)
    lock.release()


def test_an_edit_task_that_cannot_start_releases_the_lock(commands, x64, monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(bn.BackgroundTaskThread, "start", refuse)
    edit_with(commands, x64, MOV_EAX, "0x20")
    assert "can't start new thread" in bn.logs("error")[0] and x64.bv.writes == []
    lock = plugin._edit_lock(x64.bv)
    assert lock.acquire(blocking=False)
    lock.release()


@pytest.mark.parametrize(
    "text, encoding",
    [
        ("-16", "83c4f0"),
        ("0b101", "83c405"),
        ("0o17", "83c40f"),
        ("'A'", "83c441"),
        ("0x10+0x20", "83c430"),
        ("1<<6", "83c440"),
        ("~0xf", "83c4f0"),
        ("'\\n'", "83c40a"),
    ],
)
def test_edit_constant_accepts_literals_and_expressions(commands, x64, text, encoding):
    edit_with(commands, x64, ADD_ESP, text)
    assert x64.read(ADD_ESP, 3) == bytes.fromhex(encoding), text


def test_multi_character_constants(commands, x64):
    edit_with(commands, x64, MOV_EAX, "le'\\x7fELF'")
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b87f454c46")


def test_edit_constant_accepts_bytes_from_the_prompt(commands, x64):
    edit_with(commands, x64, ADD_ESP, b" 0x7f ")
    assert x64.read(ADD_ESP, 3) == bytes.fromhex("83c47f")


def test_symbols_are_evaluated_by_binary_ninja(commands, x64):
    x64.bv.expressions["memcpy + 0x6"] = 0x401026
    edit_with(commands, x64, CALL, "memcpy+6")
    assert x64.read(CALL, 5) == bytes.fromhex("e806000000")
    assert x64.bv.parsed_expressions == [("memcpy + 0x6", CALL)]


def test_template_names_reach_binary_ninja(commands, x64):
    x64.bv.expressions['"std::vector<int>::size" + 0x2'] = 0x401026
    edit_with(commands, x64, CALL, "std::vector<int>::size+2")
    assert x64.read(CALL, 5) == bytes.fromhex("e806000000")
    x64.bv.expressions['"map<int, char>::find" - 0x4'] = 0x401026
    edit_with(commands, x64, CALL, "map<int, char>::find-4")
    assert x64.bv.parsed_expressions == [
        ('"std::vector<int>::size" + 0x2', CALL),  # quoted: Binary Ninja also has < and > operators
        ('"map<int, char>::find" - 0x4', CALL),
    ]


def test_a_hex_word_that_is_not_a_symbol_is_explained_and_asked_again(commands, x64):
    # Binary Ninja would read 'add' as 0xadd although the prompt says unprefixed numbers are decimal.
    x64.bv.expressions["add"] = 0xADD
    edit_with(commands, x64, MOV_EAX, "add", "0x7")
    (box,) = bn.message_boxes
    assert "'add' is not a symbol in this file; write 0xadd for the hexadecimal number (2781 in decimal)" in box["text"]
    assert x64.bv.parsed_expressions == []
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b807000000")


def test_a_hex_word_that_is_a_symbol_is_used(commands, x64):
    x64.bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x401026, "face"))
    x64.bv.expressions["face"] = 0x401026
    edit_with(commands, x64, CALL, "face")
    assert x64.read(CALL, 5) == bytes.fromhex("e806000000") and bn.message_boxes == []


def test_an_unknown_symbol_is_shown_and_asked_again(commands, x64):
    edit_with(commands, x64, CALL, "nosuch", None)
    (box,) = bn.message_boxes
    assert "'nosuch' cannot be evaluated" in box["text"] and box["icon"] == bn.MessageBoxIcon.WarningIcon
    assert x64.bv.writes == []


def test_edit_constant_with_several_constants(commands, x64):
    bn.queue_answers("get_choice_input", 1)
    edit_with(commands, x64, MOV_MEM, "0x1234")
    assert x64.read(MOV_MEM, 7) == bytes.fromhex("c745f834120000")


def test_an_il_only_constant_is_noted_in_the_form_and_the_status_bar(commands, x64):
    token = bn.InstructionTextToken(T.IntegerToken, "0x2a", 0x2A, 4)
    token.il_expr_index = 4
    x64.func.il_lines["mlil"][MOV_EAX] = [bn.InstructionTextToken(T.TextToken, "eax = "), token]
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=0, token=token)
    edit_with(commands, x64, MOV_EAX, "0x20")
    note = "0x2a exists only in the MLIL; Edit Constant changes the disassembly instruction 'mov eax, 0x1' at 0x401000"
    name, (labels, title, defaults) = bn.interaction_calls[0]
    assert name == "get_form_input"
    assert labels[0] == f"Note: {note}."
    assert labels[1].startswith("Constant 0x1 at 0x401000")
    assert statuses()[0] == f"Quick Actions: Edit Constant: {note}"
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b820000000")


def test_without_a_note_the_form_starts_with_the_constant(commands, x64):
    token = bn.InstructionTextToken(T.IntegerToken, "0x1", 1, 4)
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=0, token=token)
    edit_with(commands, x64, MOV_EAX, None)
    labels = bn.interaction_calls[0][1][0]
    assert labels[0].startswith("Constant 0x1 at 0x401000") and statuses() == []


@pytest.mark.parametrize("answer", [None, "", "   ", b"\t"])
def test_dismissing_the_value_prompt_does_nothing(commands, x64, answer):
    edit_with(commands, x64, MOV_EAX, answer)
    assert x64.bv.writes == [] and not bn.log_messages and not bn.message_boxes


def test_a_form_without_a_result_counts_as_dismissed(commands, x64, monkeypatch):
    monkeypatch.setattr(bn, "get_form_input", lambda fields, title: True)
    run(commands, "Edit Constant...", x64, MOV_EAX)
    assert x64.bv.writes == [] and not bn.message_boxes


@pytest.mark.parametrize("answer", ["0xzz", "12345678901234567890123", "١٢", "1.5", "1/0"])
def test_invalid_values_are_explained_and_asked_again(commands, x64, answer):
    edit_with(commands, x64, MOV_EAX, answer, "0x7")
    assert x64.read(MOV_EAX, 5) == bytes.fromhex("b807000000")
    (box,) = bn.message_boxes
    assert box["title"] == "Quick Actions: Edit Constant" and box["icon"] == bn.MessageBoxIcon.WarningIcon
    assert box["text"].endswith("Correct the value or cancel.")
    forms = [call for call in bn.interaction_calls if call[0] == "get_form_input"]
    assert forms[1][1][2] == [answer.strip()]  # the second prompt starts from what was typed


def test_asking_again_has_a_limit(commands, x64):
    edit_with(commands, x64, MOV_EAX, *(["nope"] * plugin.MAX_VALUE_ATTEMPTS))
    assert len(bn.message_boxes) == plugin.MAX_VALUE_ATTEMPTS + 1
    assert "no valid value was entered" in bn.message_boxes[-1]["text"]


def test_an_unchanged_value_is_reported(commands, x64):
    edit_with(commands, x64, MOV_EAX, "1")
    assert x64.bv.writes == []
    assert bn.logs("info") == ["0x401000: the constant already is 0x1; nothing was written"]
    (box,) = bn.message_boxes
    assert box["icon"] == bn.MessageBoxIcon.InformationIcon and "already is 0x1" in box["text"]


def test_a_reassembled_edit_is_confirmed_first(commands, x64, no_bit_fields):
    x64.arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")
    bn.queue_answers("show_message_box", YES)
    edit_with(commands, x64, JMP, "0x401030")
    (box,) = bn.message_boxes
    assert box["buttons"] == bn.MessageBoxButtonSet.YesNoButtonSet and box["icon"] == bn.MessageBoxIcon.QuestionIcon
    assert "Re-assembled as 'jmp 0x401030', followed by 3 NOP bytes" in box["text"]
    assert "old bytes: e9 00 01 00 00" in box["text"] and "new bytes: eb 0e 0f 1f 00" in box["text"]
    assert bn.logs("info") == [
        "0x401020: 0x401125 -> 0x401030 (re-assembled, 3 NOP bytes): e9 00 01 00 00 -> eb 0e 0f 1f 00"
    ]


def test_declining_the_confirmation_writes_nothing(commands, x64, no_bit_fields):
    x64.arch.assembly["jmp 0x401030"] = bytes.fromhex("eb0e")
    edit_with(commands, x64, JMP, "0x401030")  # the box returns No
    assert x64.bv.writes == [] and not bn.logs("info") and not bn.logs("warn")


def test_the_confirmation_can_be_turned_off(commands, x64, no_bit_fields):
    bn.Settings().set_bool("quick_actions.confirmReassembly", False)
    x64.arch.assembly["call 0x401026"] = bytes.fromhex("e806000000")
    edit_with(commands, x64, CALL, "0x401026")
    assert bn.message_boxes == [] and x64.read(CALL, 5) == bytes.fromhex("e806000000")
    assert bn.logs("info")[0].endswith("(re-assembled): e8 e0 ff ff ff -> e8 06 00 00 00")


def test_without_a_ui_the_reassembly_is_not_confirmed(commands, x64, no_bit_fields):
    bn.set_ui_enabled(False)
    x64.arch.assembly["call 0x401026"] = bytes.fromhex("e806000000")
    edit_with(commands, x64, CALL, "0x401026")
    assert bn.message_boxes == [] and x64.read(CALL, 5) == bytes.fromhex("e806000000")


def test_pc_relative_retargets_need_no_confirmation(commands, x64):
    edit_with(commands, x64, JMP, "0x401030")
    assert bn.message_boxes == [] and x64.read(JMP, 5) == bytes.fromhex("e90b000000")


def test_a_single_nop_byte_is_singular(commands, x64, monkeypatch):
    operand = adapter.instruction_site(x64.bv, JMP).operands[0]
    result = adapter.EditResult(JMP, operand, 0x401024, b"\x01\x02", b"\x03\x04", adapter.EDIT_REASSEMBLED, 1)
    monkeypatch.setattr(adapter, "edit_constant_at", lambda *args, **kwargs: result)
    run(commands, "Edit Constant...", x64, JMP)
    assert bn.logs("info") == ["0x401020: 0x401125 -> 0x401024 (re-assembled, 1 NOP byte): 01 02 -> 03 04"]


def test_a_kept_display_is_mentioned(commands, x64):
    run(commands, "Cycle Constant Display Forward", x64, ADD_ESP)
    edit_with(commands, x64, ADD_ESP, "0x20")
    assert bn.logs("info")[-1].endswith("; still shown as signed decimal")


def test_the_reassembly_setting_is_honoured(commands, x64):
    bn.Settings().set_bool("quick_actions.allowReassembly", False)
    edit_with(commands, x64, ADD_ESP, "0x80")
    (box,) = bn.message_boxes
    assert "turned off in the settings" in box["text"]
    assert x64.arch.assemble_calls == []


def test_a_relocated_instruction_is_refused_before_asking(commands, x64):
    x64.bv.relocations = {MOV_EAX + 1}
    run(commands, "Edit Constant...", x64, MOV_EAX)
    assert not [call for call in bn.interaction_calls if call[0] == "get_form_input"]
    (box,) = bn.message_boxes
    assert "relocation" in box["text"]


def test_without_a_ui_failures_are_only_logged(commands, x64):
    bn.set_ui_enabled(False)
    edit_with(commands, x64, MOV_EAX, "nope")
    assert bn.message_boxes == [] and len(bn.logs("warn")) == 1


def test_a_failing_message_box_is_logged(commands, x64, monkeypatch):
    def boom(*args):
        raise RuntimeError("no main window")

    monkeypatch.setattr(bn, "show_message_box", boom)
    edit_with(commands, x64, MOV_EAX, "nope", None)
    assert bn.logs("error", "could not show a message box")


def test_a_failing_ui_check_means_no_ui(monkeypatch):
    def boom():
        raise RuntimeError("core not loaded")

    monkeypatch.setattr(bn, "core_ui_enabled", boom)
    assert plugin._ui_enabled() is False


def test_unexpected_errors_are_logged_with_a_traceback(commands, x64, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(adapter, "cycle_display_at", boom)
    monkeypatch.setattr(adapter, "edit_constant_at", boom)
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    assert bn.message_boxes == []
    run(commands, "Edit Constant...", x64, MOV_EAX)
    errors = bn.logs("error")
    assert len(errors) == 2 and all("Traceback" in error and "kaboom" in error for error in errors)
    assert errors[0].startswith("Cycle Constant Display Forward failed unexpectedly")
    (box,) = bn.message_boxes
    assert box["text"] == "Edit Constant failed unexpectedly: kaboom"


# ------------------------------------------------------------- navigation


def test_next_and_previous_variable_use(commands, variables):
    run(commands, "Next Variable Use", variables, MOV_EAX)
    run(commands, "Previous Variable Use", variables, MOV_EAX)
    assert variables.bv.navigations == [("Linear:Fake", MOV_RAX), ("Linear:Fake", JMP)]
    assert bn.logs("info") == ["rax_1: use 2 of 3 at 0x40100f", "rax_1: use 3 of 3 at 0x401020 (wrapped around)"]


def test_navigation_without_wrap(commands, variables):
    bn.Settings().set_bool("quick_actions.wrapNavigation", False)
    run(commands, "Next Variable Use", variables, JMP)
    assert bn.logs("warn") == ["Next Variable Use: rax_1 has no later MLIL use (wrap-around is turned off)"]
    assert variables.bv.navigations == [] and bn.message_boxes == []


def test_navigation_il_setting(commands, variables):
    bn.Settings().set_string("quick_actions.navigationIL", "hlil")
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info") == ["result: use 2 of 2 at 0x401026"]
    bn.Settings().set_string("quick_actions.navigationIL", "mlil")
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info")[-1] == "rax_1: use 2 of 3 at 0x40100f"
    bn.Settings().set_string("quick_actions.navigationIL", "llil")  # not offered: falls back to auto (MLIL here)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info")[-1] == "rax_1: use 2 of 3 at 0x40100f"


def test_auto_navigation_follows_the_il_of_the_view(commands, variables):
    ui.show(variables.bv, MOV_EAX, function=variables.func, view="hlil", instr_index=0)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info") == ["result: use 2 of 2 at 0x401026"]
    assert ui.frame_navigations == [(variables.bv, RETN, 1)]  # straight to the HLIL line
    ui.show(variables.bv, MOV_EAX, function=variables.func, view="pseudo-c", instr_index=0)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info")[-1] == "result: use 2 of 2 at 0x401026"
    ui.show(variables.bv, MOV_EAX, function=variables.func, view="disassembly")
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info")[-1] == "rax_1: use 2 of 3 at 0x40100f"
    assert variables.bv.navigations == [("Linear:Fake", MOV_RAX)]


def test_the_variable_under_the_cursor_is_followed(commands, x64):
    x64.func.add_variable("a", [MOV_EAX, ADD_ESP])
    b = x64.func.add_variable("b", [MOV_EAX, JMP])
    core = bn.CoreVariable(int(b.source_type), b.index, b.storage)
    ui.show(x64.bv, MOV_EAX, function=x64.func, token=bn.InstructionTextToken(T.LocalVariableToken, "b"), local_var=core)
    run(commands, "Next Variable Use", x64, MOV_EAX)
    assert bn.interaction_calls == [] and bn.logs("info") == ["b: use 2 of 2 at 0x401020"]


def test_choose_variable_to_follow(commands, x64):
    x64.func.add_variable("a", [MOV_EAX, ADD_ESP])
    x64.func.add_variable("b", [MOV_EAX, JMP, NOP])
    bn.queue_answers("get_choice_input", 1)
    run(commands, "Choose Variable to Follow...", x64, MOV_EAX)
    assert bn.logs("info") == ["Next and Previous Variable Use now follow b (3 MLIL uses)"]
    run(commands, "Next Variable Use", x64, MOV_EAX)
    assert bn.logs("info")[-1] == "b: use 2 of 3 at 0x401020"
    assert len([call for call in bn.interaction_calls if call[0] == "get_choice_input"]) == 1


def test_choose_variable_generates_missing_il_and_then_shows_the_list(commands, x64):
    x64.func.add_variable("a", [MOV_EAX, ADD_ESP])
    x64.func.add_variable("b", [MOV_EAX, JMP, NOP])
    x64.func.il_ready["mlil"] = False
    bn.queue_answers("get_choice_input", 1)
    run(commands, "Choose Variable to Follow...", x64, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.finished and task.progress == "Quick Actions: generating MLIL to list the variables used here"
    assert x64.func.il_requests == ["mlil"]
    assert len(bn.main_thread_calls) == 1  # the list opens on the main thread
    (choice,) = [call for call in bn.interaction_calls if call[0] == "get_choice_input"]
    assert choice[1][2] == ["a", "b"]
    assert bn.logs("info") == ["Next and Previous Variable Use now follow b (3 MLIL uses)"]
    assert bn.message_boxes == []
    run(commands, "Next Variable Use", x64, MOV_EAX)  # the choice holds, and the MLIL exists now
    assert bn.logs("info")[-1] == "b: use 2 of 3 at 0x401020"
    assert len(bn.BackgroundTaskThread.started) == 1
    lock = plugin._navigation_lock(x64.bv)
    assert lock.acquire(blocking=False)
    lock.release()


def test_choose_variable_generates_missing_hlil(commands, variables):
    bn.Settings().set_string("quick_actions.navigationIL", "hlil")
    variables.func.il_ready["hlil"] = False
    bn.queue_answers("get_choice_input", 0)  # one candidate: still listed, as the command promises
    run(commands, "Choose Variable to Follow...", variables, MOV_EAX)
    assert variables.func.il_requests == ["hlil"]
    assert bn.logs("info") == ["Next and Previous Variable Use now follow result (2 HLIL uses)"]
    assert variables.func.root_renders == ["hlil"]  # rendered once, in the background task


def test_choose_variable_with_il_that_cannot_be_generated(commands, variables):
    variables.func.il_ready["mlil"] = False
    variables.func.il_failures.add("mlil")
    run(commands, "Choose Variable to Follow...", variables, MOV_EAX)
    assert bn.logs("warn") == ["Choose Variable to Follow: the MLIL of the function at 0x401000 cannot be generated"]
    (box,) = bn.message_boxes  # a command with a dialog reports in a message box
    assert "cannot be generated" in box["text"]
    assert not [call for call in bn.interaction_calls if call[0] == "get_choice_input"]


def test_dismissing_the_generated_list_does_nothing(commands, x64):
    x64.func.add_variable("a", [MOV_EAX, ADD_ESP])
    x64.func.add_variable("b", [MOV_EAX, JMP])
    x64.func.il_ready["mlil"] = False
    run(commands, "Choose Variable to Follow...", x64, MOV_EAX)  # no queued answer: the list is dismissed
    assert not bn.logs("info") and not bn.logs("warn") and bn.message_boxes == []
    lock = plugin._navigation_lock(x64.bv)
    assert lock.acquire(blocking=False)
    lock.release()


def test_choose_variable_reports_an_unreachable_main_thread(commands, variables, monkeypatch):
    variables.func.il_ready["mlil"] = False

    def refuse(func):
        raise RuntimeError("the UI is gone")

    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", refuse)
    run(commands, "Choose Variable to Follow...", variables, MOV_EAX)
    assert bn.logs("warn") == ["Choose Variable to Follow: the main thread could not be reached: the UI is gone"]


def test_a_main_thread_call_that_never_runs_is_reported(monkeypatch):
    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", lambda func: None)
    with pytest.raises(adapter.ActionError, match="did not run the command"):
        plugin._on_main_thread(lambda: 1)
    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", lambda func: func())
    assert plugin._on_main_thread(lambda: 7) == 7


def test_choose_variable_waits_for_a_running_search(commands, variables):
    variables.func.il_ready["mlil"] = False
    lock = plugin._navigation_lock(variables.bv)
    assert lock.acquire(blocking=False)
    try:
        run(commands, "Choose Variable to Follow...", variables, MOV_EAX)
    finally:
        lock.release()
    assert bn.BackgroundTaskThread.started == []
    (box,) = bn.message_boxes
    assert "an earlier variable search in this file is still running" in box["text"]


def test_missing_il_is_generated_in_a_background_task(commands, variables):
    variables.func.il_ready["mlil"] = False
    run(commands, "Next Variable Use", variables, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.finished and task.progress == "Quick Actions: generating MLIL to find variable uses"
    assert variables.func.il_requests == ["mlil"]
    assert variables.bv.navigations == [("Linear:Fake", MOV_RAX)] and len(bn.main_thread_calls) == 1
    assert bn.logs("info") == ["rax_1: use 2 of 3 at 0x40100f"]
    run(commands, "Next Variable Use", variables, MOV_RAX)  # the MLIL exists now: no second task
    assert len(bn.BackgroundTaskThread.started) == 1
    assert variables.bv.navigations[-1] == ("Linear:Fake", JMP) and len(bn.main_thread_calls) == 1


def test_missing_hlil_is_generated_for_hlil_navigation(commands, variables):
    bn.Settings().set_string("quick_actions.navigationIL", "hlil")
    variables.func.il_ready["hlil"] = False
    run(commands, "Previous Variable Use", variables, MOV_EAX)
    assert variables.func.il_requests == ["hlil"]
    assert bn.logs("info") == ["result: use 2 of 2 at 0x401026 (wrapped around)"]


def test_a_cold_hlil_line_cache_is_filled_in_a_background_task(commands, variables, monkeypatch):
    # The HLIL exists, but working out its line positions renders the whole text: not on the UI thread.
    bn.Settings().set_string("quick_actions.navigationIL", "hlil")
    assert variables.func.il_ready["hlil"]
    renders = []
    start = bn.BackgroundTaskThread.start

    def recording_start(self):
        before = list(variables.func.root_renders)
        start(self)
        renders.append((before, list(variables.func.root_renders)))

    monkeypatch.setattr(bn.BackgroundTaskThread, "start", recording_start)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.can_cancel is True and task.finished
    assert renders == [([], ["hlil"])]  # the text was rendered inside the task
    assert bn.logs("info") == ["result: use 2 of 2 at 0x401026"]
    run(commands, "Next Variable Use", variables, RETN)  # at the reached use: the positions are known now
    assert len(bn.BackgroundTaskThread.started) == 1 and variables.func.root_renders == ["hlil"]
    assert bn.logs("info")[-1] == "result: use 1 of 2 at 0x401000 (wrapped around)"


def test_an_hlil_view_reads_the_line_positions_in_the_background_first(commands, variables):
    ui.show(variables.bv, MOV_EAX, function=variables.func, view="hlil", instr_index=0)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert len(bn.BackgroundTaskThread.started) == 1 and variables.func.root_renders == ["hlil"]
    assert ui.frame_navigations == [(variables.bv, RETN, 1)] and len(bn.main_thread_calls) == 1
    ui.show(variables.bv, RETN, function=variables.func, view="hlil", instr_index=1)
    run(commands, "Next Variable Use", variables, RETN)  # warm: straight on the UI thread
    assert len(bn.BackgroundTaskThread.started) == 1 and variables.func.root_renders == ["hlil"]
    assert ui.frame_navigations[-1] == (variables.bv, MOV_EAX, 0) and len(bn.main_thread_calls) == 1


def test_choose_variable_reads_a_cold_hlil_line_cache_in_the_background(commands, variables):
    bn.Settings().set_string("quick_actions.navigationIL", "hlil")
    bn.queue_answers("get_choice_input", 0, 0)
    run(commands, "Choose Variable to Follow...", variables, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.can_cancel is True and task.finished
    assert variables.func.root_renders == ["hlil"] and len(bn.main_thread_calls) == 1
    assert bn.logs("info") == ["Next and Previous Variable Use now follow result (2 HLIL uses)"]
    run(commands, "Choose Variable to Follow...", variables, MOV_EAX)  # warm: no task, no rendering
    assert len(bn.BackgroundTaskThread.started) == 1 and variables.func.root_renders == ["hlil"]
    assert len(bn.main_thread_calls) == 1
    assert bn.logs("info")[-1] == "Next and Previous Variable Use now follow result (2 HLIL uses)"


def test_a_cancelled_hlil_task_moves_nothing_and_keeps_nothing(commands, variables, monkeypatch):
    bn.Settings().set_string("quick_actions.navigationIL", "hlil")
    cancel = [True]

    class Root:
        def __init__(self, il):
            self.il = il

        @property
        def lines(self):
            real = bn._FakeRoot(self.il).lines
            for number in range(2 * adapter._LINE_CHECK_INTERVAL):
                if number == 3 and cancel[0]:
                    cancel[0] = False
                    bn.BackgroundTaskThread.started[-1].cancel()  # the user cancels while the lines are read
                yield real[number] if number < len(real) else bn.FakeDisassemblyTextLine([], NOP, None)

    monkeypatch.setattr(bn.FakeILFunction, "root", property(lambda self: Root(self)))
    run(commands, "Next Variable Use", variables, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.can_cancel and task.cancelled and task.finished
    assert task.progress == "Quick Actions: reading HLIL line 1"
    assert variables.bv.navigations == [] and ui.frame_navigations == []
    assert not bn.logs("info") and not bn.logs("warn") and not bn.logs("error")
    assert adapter._LINE_CACHE_KEY not in variables.bv.session_data
    assert not adapter.line_positions_cached(variables.bv, variables.func)
    run(commands, "Next Variable Use", variables, MOV_EAX)  # the lock was released: the next press works
    assert len(bn.BackgroundTaskThread.started) == 2
    assert bn.logs("info") == ["result: use 2 of 2 at 0x401026"]
    assert adapter.line_positions_cached(variables.bv, variables.func)


def test_il_that_cannot_be_generated_is_reported(commands, variables):
    variables.func.il_ready["mlil"] = False
    variables.func.il_failures.add("mlil")
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("warn") == ["Next Variable Use: the MLIL of the function at 0x401000 cannot be generated"]
    assert variables.bv.navigations == []
    variables.func.il_failures.clear()
    run(commands, "Next Variable Use", variables, MOV_EAX)  # the lock was released
    assert variables.bv.navigations == [("Linear:Fake", MOV_RAX)]


def test_only_one_background_search_runs_per_file(commands, variables):
    variables.func.il_ready["mlil"] = False
    lock = plugin._navigation_lock(variables.bv)
    assert lock.acquire(blocking=False)
    try:
        run(commands, "Previous Variable Use", variables, MOV_EAX)
    finally:
        lock.release()
    assert bn.logs("warn") == ["Previous Variable Use: an earlier variable search in this file is still running"]
    assert bn.BackgroundTaskThread.started == [] and variables.bv.navigations == []


def test_the_navigation_lock_belongs_to_one_view(variables):
    lock = plugin._navigation_lock(variables.bv)
    assert plugin._navigation_lock(variables.bv) is lock
    assert plugin._navigation_lock(make_program().bv) is not lock
    variables.bv.session_data[plugin._NAVIGATION_LOCK_KEY] = "junk"
    assert hasattr(plugin._navigation_lock(variables.bv), "acquire")
    variables.bv.session_data = None
    assert plugin._navigation_lock(variables.bv) is not plugin._navigation_lock(variables.bv)


def test_a_task_that_cannot_start_releases_the_lock(commands, variables, monkeypatch):
    variables.func.il_ready["mlil"] = False

    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(bn.BackgroundTaskThread, "start", refuse)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert "can't start new thread" in bn.logs("error")[0]
    lock = plugin._navigation_lock(variables.bv)
    assert lock.acquire(blocking=False)
    lock.release()


def test_the_lock_is_released_once_even_if_start_fails_late(commands, variables, monkeypatch):
    variables.func.il_ready["mlil"] = False

    def run_then_fail(self):
        self.run()
        raise RuntimeError("late failure")

    monkeypatch.setattr(bn.BackgroundTaskThread, "start", run_then_fail)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert variables.bv.navigations == [("Linear:Fake", MOV_RAX)]
    assert len(bn.logs("error")) == 1 and "late failure" in bn.logs("error")[0]
    lock = plugin._navigation_lock(variables.bv)
    assert lock.acquire(blocking=False)
    lock.release()


def test_a_task_that_cannot_be_created_releases_the_lock(commands, variables, monkeypatch):
    variables.func.il_ready["mlil"] = False

    def broken(*args):
        raise RuntimeError("no tasks")

    monkeypatch.setattr(plugin, "_NavigationTask", broken)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert "no tasks" in bn.logs("error")[0]
    lock = plugin._navigation_lock(variables.bv)
    assert lock.acquire(blocking=False)
    lock.release()


def test_background_navigation_needs_the_main_thread(commands, variables, monkeypatch):
    variables.func.il_ready["mlil"] = False

    def refuse(func):
        raise RuntimeError("the UI is gone")

    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", refuse)
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("warn") == ["Next Variable Use: could not navigate to 0x40100f"]
    assert variables.bv.navigations == []


def test_a_position_outside_the_uses_reports_the_count(commands, variables, monkeypatch):
    monkeypatch.setattr(
        adapter,
        "navigate_variable_use",
        lambda *args, **kwargs: adapter.NavigationResult("x", 1, 2, None, 4),
    )
    run(commands, "Next Variable Use", variables, MOV_EAX)
    assert bn.logs("info") == ["x: 4 uses at 0x2"]


def test_broken_settings_fall_back_to_defaults(monkeypatch):
    class Broken:
        def get_bool(self, key):
            raise RuntimeError("no settings")

        def get_string(self, key):
            raise RuntimeError("no settings")

    monkeypatch.setattr(bn, "Settings", Broken)
    assert plugin._setting_bool("quick_actions.allowReassembly", True) is True
    assert plugin._setting_bool("quick_actions.wrapNavigation", False) is False
    assert plugin._setting_choice("quick_actions.navigationIL", "auto", ("auto", "mlil", "hlil")) == "auto"
    assert plugin._display_order() == DISPLAY_ORDER


# ------------------------------------------------------------------ validity


def test_every_command_is_valid_wherever_a_view_is_open(commands, x64):
    # Binary Ninja ignores a key whose command is not valid, without any message; so every
    # command runs, and says why it cannot act where it was started.
    x64.bv.relocations = {ADD_ESP + 2}
    for name in NAMES:
        for address in (MOV_EAX, ADD_ESP, NOP, RETN, 0x500000):
            assert commands[name]["is_valid"](x64.bv, address) is True, (name, address)
        assert commands[name]["is_valid"](object(), MOV_EAX) is False
        assert commands[name]["is_valid"](None, MOV_EAX) is False
        assert commands[name]["is_valid"](x64.bv, None) is False
        assert commands[name]["is_valid"](x64.bv, True) is False


def test_is_valid_never_raises(commands):
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError("closed view")

    for name in NAMES:
        assert commands[name]["is_valid"](Hostile(), 0x401000) is False


@pytest.mark.parametrize(
    "name, address, setup, message",
    [
        ("Cycle Constant Display Forward", NOP, None, "the instruction at 0x401025 has no integer constant"),
        ("Cycle Constant Display Backward", RETN, None, "the instruction at 0x401026 has no integer constant"),
        ("Reset Constant Display", 0x500000, None, "no function contains 0x500000"),
        ("Display Constant as BOOL", ADD_ESP, None, "the instruction at 0x401005 has no constant equal to 0 or 1"),
        ("Display Constant as BOOL", NOP, None, "the instruction at 0x401025 has no constant equal to 0 or 1"),
        ("Next Variable Use", 0x500000, None, "no function contains 0x500000"),
        ("Previous Variable Use", NOP, None, "no MLIL variable or global data variable is used at 0x401025"),
        ("Edit Constant...", NOP, None, "the instruction at 0x401025 has no integer constant"),
        ("Edit Constant...", ADD_ESP, "relocation", "a relocation covers the instruction at 0x401005"),
        ("Choose Constant...", NOP, None, "the instruction at 0x401025 has no integer constant"),
        ("Choose Variable to Follow...", 0x500000, None, "no function contains 0x500000"),
    ],
)
def test_a_key_pressed_in_the_wrong_place_says_why_in_the_status_bar(commands, x64, name, address, setup, message):
    if setup == "relocation":
        x64.bv.relocations = {ADD_ESP + 2}
    ui.show(x64.bv, address, function=x64.func if address != 0x500000 else None)
    assert commands[name]["is_valid"](x64.bv, address) is True
    run(commands, name, x64, address)
    title = name.rstrip(".")
    (status,) = statuses()
    assert status.startswith(f"Quick Actions: {title}: {message}"), status
    assert bn.logs("warn")[0].startswith(f"{title}: {message}")
    dialogs = name.endswith("...")
    assert len(bn.message_boxes) == (1 if dialogs else 0)
    assert not [call for call in bn.interaction_calls if call[0] == "get_form_input"]
    assert x64.bv.writes == [] and x64.func.display_calls == []


def test_the_relocation_reason_reaches_the_user_from_the_menu(commands, x64):
    x64.bv.relocations = {MOV_EAX + 1}
    run(commands, "Edit Constant...", x64, MOV_EAX)
    (box,) = bn.message_boxes
    assert "Binary Ninja does not write over relocated bytes" in box["text"]


def test_il_constants_are_reached_by_the_display_commands(commands, x64):
    token = bn.InstructionTextToken(T.IntegerToken, "0x2a", 0x2A, 4)
    token.il_expr_index = 4
    x64.func.il_lines["mlil"][NOP] = [bn.InstructionTextToken(T.TextToken, "x = "), token]
    ui.show(x64.bv, NOP, function=x64.func, view="mlil", instr_index=0, token=token)
    run(commands, "Cycle Constant Display Forward", x64, NOP)  # the nop has no constant, its IL line has
    assert bn.logs("info") == ["0x401025: 0x2a (MLIL constant) is now shown as signed decimal"]
    run(commands, "Display Constant as BOOL", x64, NOP)
    assert statuses()[-1] == "Quick Actions: Display Constant as BOOL: the constant 0x2a under the cursor at 0x401025 is not equal to 0 or 1"


def test_an_il_constant_that_cannot_be_located_is_not_retargeted(commands, x64):
    token = bn.InstructionTextToken(T.IntegerToken, "0x55", 0x55, 4)
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="hlil", instr_index=3, token=token)
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    assert x64.func.display_calls == []
    (status,) = statuses()
    assert "the constant 0x55 under the cursor cannot be found on its HLIL line" in status
    assert "'mov eax, 0x1' at 0x401000 does not have it; nothing was changed" in status


def test_every_log_message_uses_the_plugin_logger(commands, x64):
    run(commands, "Cycle Constant Display Forward", x64, MOV_EAX)
    run(commands, "Cycle Constant Display Forward", x64, NOP)
    assert bn.log_messages and {logger for _, logger, _ in bn.log_messages} == {"Quick Actions"}


# ------------------------------------------------- heavily referenced globals


def _heavy_global(program, monkeypatch, other_refs=3):
    monkeypatch.setattr(adapter, "_DATA_REF_QUICK_LIMIT", 2)
    program.bv.add_data_var(0x403000, "g_cookie")
    for source in (MOV_EAX, MOV_MEM, JMP):
        program.bv.add_code_ref(program.func, source, 0x403000)
    other = program.bv.add_function(0x500000, 0x10)
    for _ in range(other_refs):
        program.bv.add_code_ref(other, 0x500000, 0x403000)


def test_a_heavily_referenced_global_is_looked_up_in_a_background_task(commands, x64, monkeypatch):
    _heavy_global(x64, monkeypatch)
    run(commands, "Next Variable Use", x64, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.finished
    assert x64.bv.navigations == [("Linear:Fake", MOV_MEM)] and len(bn.main_thread_calls) == 1
    assert bn.logs("info") == ["g_cookie: use 2 of 3 at 0x401008"]
    run(commands, "Next Variable Use", x64, MOV_MEM)  # the uses are known now: no second task
    assert len(bn.BackgroundTaskThread.started) == 1
    assert x64.bv.navigations[-1] == ("Linear:Fake", JMP)


def test_the_background_lookup_follows_the_variable_picked_once(commands, x64, monkeypatch):
    _heavy_global(x64, monkeypatch)
    x64.func.add_variable("rax_1", [MOV_EAX, MOV_RAX])
    bn.queue_answers("get_choice_input", 1)
    run(commands, "Next Variable Use", x64, MOV_EAX)
    assert len([call for call in bn.interaction_calls if call[0] == "get_choice_input"]) == 1
    assert bn.logs("info") == ["g_cookie: use 2 of 3 at 0x401008"]


def test_a_lightly_referenced_global_needs_no_background_task(commands, x64, monkeypatch):
    _heavy_global(x64, monkeypatch, other_refs=0)
    monkeypatch.setattr(adapter, "_DATA_REF_QUICK_LIMIT", 3)
    run(commands, "Next Variable Use", x64, MOV_EAX)
    assert bn.BackgroundTaskThread.started == []
    assert bn.logs("info") == ["g_cookie: use 2 of 3 at 0x401008"]


def test_a_count_past_the_cap_is_reported_as_a_lower_bound(commands, x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_USES", 2)
    x64.bv.add_data_var(0x403000, "g_count")
    for source in (MOV_EAX, MOV_MEM, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
    run(commands, "Next Variable Use", x64, MOV_EAX)
    assert bn.logs("info") == ["g_count: use 2 of at least 3 at 0x401008"]
    monkeypatch.setattr(
        adapter,
        "navigate_variable_use",
        lambda *args, **kwargs: adapter.NavigationResult("x", 1, 2, None, 4, truncated=True),
    )
    run(commands, "Next Variable Use", x64, MOV_EAX)
    assert bn.logs("info")[-1] == "x: at least 5 uses at 0x2"


def test_choose_variable_looks_up_a_heavily_referenced_global_in_a_background_task(commands, x64, monkeypatch):
    _heavy_global(x64, monkeypatch)
    bn.queue_answers("get_choice_input", 0)
    run(commands, "Choose Variable to Follow...", x64, MOV_EAX)
    (task,) = bn.BackgroundTaskThread.started
    assert task.finished and bn.main_thread_calls == []
    assert x64.bv.code_ref_queries == [(0x403000, 1, 3), (0x403000, 1, 3), (0x403000, 1, None)]
    assert len([call for call in bn.interaction_calls if call[0] == "get_choice_input"]) == 1
    assert bn.logs("info") == ["Next and Previous Variable Use now follow g_cookie (3 MLIL uses)"]
    run(commands, "Next Variable Use", x64, MOV_EAX)  # the choice holds and the uses are known
    assert bn.logs("info")[-1] == "g_cookie: use 2 of 3 at 0x401008"
    assert len(bn.BackgroundTaskThread.started) == 1


def test_choose_variable_after_generating_the_il_reads_the_references_off_the_main_thread(commands, x64, monkeypatch):
    _heavy_global(x64, monkeypatch)
    x64.func.il_ready["mlil"] = False
    on_main = []
    wait = bn.execute_on_main_thread_and_wait

    def tracked(func):
        on_main.append(True)
        try:
            wait(func)
        finally:
            on_main.pop()

    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", tracked)
    queries = []
    refs = x64.bv.get_code_refs
    monkeypatch.setattr(
        x64.bv,
        "get_code_refs",
        lambda addr, length=None, max_items=None: queries.append((bool(on_main), max_items)) or refs(addr, length, max_items),
    )
    bn.queue_answers("get_choice_input", 0)
    run(commands, "Choose Variable to Follow...", x64, MOV_EAX)
    assert queries == [(True, 3), (False, 3), (False, None)]  # only a bounded read runs on the main thread
    assert len(bn.main_thread_calls) == 1
    assert bn.logs("info") == ["Next and Previous Variable Use now follow g_cookie (3 MLIL uses)"]


def test_choose_variable_reports_a_capped_count_as_a_lower_bound(commands, x64, monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_DATA_USES", 2)
    x64.bv.add_data_var(0x403000, "g_count")
    for source in (MOV_EAX, MOV_MEM, JMP):
        x64.bv.add_code_ref(x64.func, source, 0x403000)
    bn.queue_answers("get_choice_input", 0)
    run(commands, "Choose Variable to Follow...", x64, MOV_EAX)
    assert bn.logs("info") == ["Next and Previous Variable Use now follow g_count (at least 3 MLIL uses)"]
