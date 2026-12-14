"""ui_bridge.py: reading the cursor from the UI, status messages and exact navigation."""

from __future__ import annotations

import sys

import binaryninja as bn
import binaryninjaui as ui
import pytest
from qa_testkit import MOV_EAX, MOV_RAX

from quick_actions import bn_adapter as adapter
from quick_actions import ui_bridge

T = bn.InstructionTextTokenType


def token(value=0x10):
    return bn.InstructionTextToken(T.IntegerToken, f"{value:#x}", value, 4)


def test_without_a_ui_nothing_is_read(x64):
    bn.set_ui_enabled(False)
    ui.show(x64.bv, MOV_EAX, function=x64.func, token=token())
    assert ui_bridge.ui_module() is None
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR
    assert ui_bridge.show_status("hello") is False


def test_a_missing_binaryninjaui_module_means_no_ui(x64, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninjaui", None)
    assert ui_bridge.ui_module() is None
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR


def test_without_an_active_window_nothing_is_read(x64):
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR
    assert ui_bridge.show_status("hello") is False


def test_the_cursor_of_the_matching_view_and_address_is_read(x64):
    local = bn.CoreVariable(1, 0, 0)
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=3, token=token(), local_var=local)
    cursor = ui_bridge.capture_cursor(x64.bv, MOV_EAX)
    assert cursor.function is x64.func and cursor.view == "mlil" and cursor.instr_index == 3
    assert cursor.token.value == 0x10 and cursor.local_var is local
    assert cursor.token_kind == "integer" and cursor.in_il


@pytest.mark.parametrize(
    "view, level",
    [("disassembly", "disassembly"), ("llil", "llil"), ("mlil", "mlil"), ("hlil", "hlil"), ("pseudo-c", "hlil")],
)
def test_view_levels(x64, view, level):
    ui.show(x64.bv, MOV_EAX, view=view, instr_index=2)
    cursor = ui_bridge.capture_cursor(x64.bv, MOV_EAX)
    assert cursor.view == level
    assert cursor.instr_index == (None if level == "disassembly" else 2)


UNNUMBERED = [
    ("LiftedILFunctionGraph", "llil"),
    ("MappedMediumLevelILFunctionGraph", "mlil"),
    ("MappedMediumLevelILSSAFormFunctionGraph", "mlil"),
    # SSA forms add phi instructions, so their indices are shifted from the non-SSA ones.
    ("LowLevelILSSAFormFunctionGraph", "llil"),
    ("MediumLevelILSSAFormFunctionGraph", "mlil"),
    ("HighLevelILSSAFormFunctionGraph", "hlil"),
]


@pytest.mark.parametrize("graph, level", UNNUMBERED)
def test_views_with_their_own_instruction_numbers_pass_no_index(x64, graph, level):
    # Lifted IL, Mapped MLIL and SSA indices are not indices into function.llil/mlil/hlil.
    context = ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=5)
    context.frame.location.il_view_type = bn.FunctionGraphType[graph]
    cursor = ui_bridge.capture_cursor(x64.bv, MOV_EAX)
    assert cursor.view == level and cursor.in_il and cursor.instr_index is None


@pytest.mark.parametrize("graph, level", UNNUMBERED)
def test_views_with_their_own_numbers_pass_no_expression_index(x64, graph, level):
    tok = token()
    tok.il_expr_index = 4
    context = ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=5, token=tok)
    context.frame.location.il_view_type = bn.FunctionGraphType[graph]
    cursor = ui_bridge.capture_cursor(x64.bv, MOV_EAX)
    assert cursor.token is tok and cursor.expr_index is None


def test_numbered_il_views_keep_the_expression_index(x64):
    tok = token()
    tok.il_expr_index = 4
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=5, token=tok)
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX).expr_index == 4


@pytest.mark.parametrize("graph, level", UNNUMBERED)
def test_navigation_in_views_with_their_own_numbers_goes_by_address(x64, graph, level):
    context = ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=0)
    context.frame.location.il_view_type = bn.FunctionGraphType[graph]
    assert ui_bridge.navigate(x64.bv, adapter.NavigationTarget(MOV_RAX, level, 3)) is True
    assert ui.frame_navigations == [] and x64.bv.navigations == [("Linear:Fake", MOV_RAX)]


def test_numbered_il_views_keep_their_exact_index(x64):
    for view, level in (("mlil", "mlil"), ("hlil", "hlil")):
        ui.show(x64.bv, MOV_EAX, function=x64.func, view=view, instr_index=5)
        assert ui_bridge.capture_cursor(x64.bv, MOV_EAX).instr_index == 5
        assert ui_bridge.navigate(x64.bv, adapter.NavigationTarget(MOV_RAX, level, 3)) is True
    assert ui.frame_navigations == [(x64.bv, MOV_RAX, 3)] * 2 and x64.bv.navigations == []


def test_an_invalid_il_index_is_dropped(x64):
    ui.show(x64.bv, MOV_EAX, view="hlil")
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX).instr_index is None


def test_another_view_or_address_gives_no_cursor(x64):
    ui.show(x64.bv, MOV_EAX, token=token())
    assert ui_bridge.capture_cursor(x64.bv, MOV_RAX) == adapter.NO_CURSOR
    assert ui_bridge.capture_cursor(object(), MOV_EAX) == adapter.NO_CURSOR
    ui.show(None, MOV_EAX)
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR


def test_invalid_token_states_are_ignored(x64):
    context = ui.show(x64.bv, MOV_EAX, token=token(), local_var=bn.CoreVariable(1, 0, 0))
    context.action.token.valid = False
    context.action.token.localVarValid = False
    cursor = ui_bridge.capture_cursor(x64.bv, MOV_EAX)
    assert cursor.token is None and cursor.local_var is None and cursor.view == "disassembly"


def test_a_raw_graph_type_number_is_understood(x64, monkeypatch):
    context = ui.show(x64.bv, MOV_EAX, view="hlil", instr_index=1)
    monkeypatch.setattr(context.frame.location, "il_view_type", int(bn.FunctionGraphType.HighLevelILFunctionGraph))
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX).view == "hlil"


def test_a_ui_that_raises_is_treated_as_absent(x64, monkeypatch):
    context = ui.show(x64.bv, MOV_EAX, view="mlil", instr_index=1)

    def boom(*args):
        raise RuntimeError("closing")

    monkeypatch.setattr(context, "getCurrentViewFrame", boom)
    cursor = ui_bridge.capture_cursor(x64.bv, MOV_EAX)
    assert cursor.view is None and cursor.instr_index is None and cursor.function is None
    monkeypatch.setattr(context, "contentActionHandler", boom)
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR
    monkeypatch.setattr(ui.UIContext, "activeContext", staticmethod(boom))
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR


def test_odd_action_contexts_give_no_cursor(x64):
    class View:
        def __eq__(self, other):
            raise RuntimeError("no handle")

    context = ui.show(View(), MOV_EAX)
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR

    class Action:
        binaryView = x64.bv
        address = MOV_EAX

        @property
        def function(self):
            raise RuntimeError("gone")

    context.action = Action()
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR


def test_status_messages(x64, monkeypatch):
    context = ui.show(x64.bv, MOV_EAX)
    assert ui_bridge.show_status("done") is True
    assert ui.status_messages == [("Quick Actions: done", ui_bridge.STATUS_TIMEOUT_MS)]

    def boom():
        raise RuntimeError("no window")

    monkeypatch.setattr(context, "mainWindow", boom)
    assert ui_bridge.show_status("again") is False


def test_navigation_goes_to_the_exact_il_instruction(x64):
    ui.show(x64.bv, MOV_EAX, view="hlil", instr_index=0)
    assert ui_bridge.navigate(x64.bv, adapter.NavigationTarget(MOV_RAX, "hlil", 4)) is True
    assert ui.frame_navigations == [(x64.bv, MOV_RAX, 4)] and x64.bv.navigations == []


def test_navigation_falls_back_to_the_address(x64, monkeypatch):
    target = adapter.NavigationTarget(MOV_RAX, "hlil", 4)
    assert ui_bridge.navigate(x64.bv, target) is True  # no window
    ui.show(x64.bv, MOV_EAX, view="mlil", instr_index=0)
    assert ui_bridge.navigate(x64.bv, target) is True  # another IL is shown
    ui.show(x64.bv, MOV_EAX, view="hlil", instr_index=0)
    assert ui_bridge.navigate(x64.bv, adapter.NavigationTarget(MOV_RAX, "hlil")) is True  # no instruction
    context = ui.show(x64.bv, MOV_EAX, view="hlil", instr_index=0)
    context.frame.navigate_result = False
    assert ui_bridge.navigate(x64.bv, target) is True  # the frame refused
    assert len(ui.frame_navigations) == 1
    context.frame.navigate_result = None  # a void result counts as done
    assert ui_bridge.navigate(x64.bv, target) is True
    assert x64.bv.navigations == [("Linear:Fake", MOV_RAX)] * 4

    def boom(*args):
        raise TypeError("other signature")

    monkeypatch.setattr(context.frame, "navigateToViewLocation", boom)
    assert ui_bridge.navigate(x64.bv, target) is True
    assert len(x64.bv.navigations) == 5


def test_status_messages_from_background_threads_go_through_the_main_thread(x64, monkeypatch):
    ui.show(x64.bv, MOV_EAX)
    monkeypatch.setattr(bn, "is_main_thread", lambda: False)
    assert ui_bridge.show_status("from a task") is True
    assert len(bn.main_thread_calls) == 1 and ui.status_messages == [("Quick Actions: from a task", 6000)]

    def refuse(func):
        raise RuntimeError("shutting down")

    monkeypatch.setattr(bn, "execute_on_main_thread", refuse)
    assert ui_bridge.show_status("again") is False


def test_off_the_main_thread_the_cursor_is_not_read(x64, monkeypatch):
    # A command run from a script thread must not touch Qt objects.
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="mlil", instr_index=3, token=token())
    calls = []
    active = ui.UIContext.activeContext

    def counting():
        calls.append(1)
        return active()

    monkeypatch.setattr(ui.UIContext, "activeContext", staticmethod(counting))
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX).view == "mlil" and calls == [1]
    monkeypatch.setattr(bn, "is_main_thread", lambda: False)
    assert ui_bridge.capture_cursor(x64.bv, MOV_EAX) == adapter.NO_CURSOR
    assert calls == [1] and bn.main_thread_calls == []


def test_off_the_main_thread_the_frame_is_moved_on_the_main_thread(x64, monkeypatch):
    ui.show(x64.bv, MOV_EAX, function=x64.func, view="hlil", instr_index=0)
    monkeypatch.setattr(bn, "is_main_thread", lambda: False)
    assert ui_bridge.navigate(x64.bv, adapter.NavigationTarget(MOV_RAX, "hlil", 4)) is True
    assert len(bn.main_thread_calls) == 1
    assert ui.frame_navigations == [(x64.bv, MOV_RAX, 4)] and x64.bv.navigations == []

    def refuse(func):
        raise RuntimeError("shutting down")

    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", refuse)
    assert ui_bridge.navigate(x64.bv, adapter.NavigationTarget(MOV_RAX, "hlil", 4)) is True  # by address
    assert len(ui.frame_navigations) == 1 and x64.bv.navigations == [("Linear:Fake", MOV_RAX)]


def test_a_failing_thread_check_counts_as_the_main_thread(x64, monkeypatch):
    ui.show(x64.bv, MOV_EAX)

    def boom():
        raise RuntimeError("no core")

    monkeypatch.setattr(bn, "is_main_thread", boom)
    assert ui_bridge.show_status("x") is True and bn.main_thread_calls == []
