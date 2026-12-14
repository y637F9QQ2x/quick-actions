"""What the Binary Ninja UI shows at the cursor, status-bar messages and exact navigation.

The commands are registered as ordinary address commands (so they work in the command
palette, the context menu, key bindings and headless scripts).  When Binary Ninja runs
with its UI, a command first asks the UI what is under the cursor: the function shown,
whether the view is disassembly or an IL, the IL instruction of the cursor line and the
token under the cursor.  That turns most prompts into direct actions (the constant or
variable under the cursor is used) and lets IL-only constants be cycled.

``binaryninjaui`` is imported only when ``core_ui_enabled()`` says a UI exists, and every
call into it is guarded: a missing or different UI degrades to the behaviour without UI.
"""

from __future__ import annotations

from typing import Any, Optional

import binaryninja as bn

from .bn_adapter import NO_CURSOR, Cursor, NavigationTarget, navigate_to

__all__ = ["STATUS_TIMEOUT_MS", "capture_cursor", "navigate", "show_status", "ui_module"]

STATUS_TIMEOUT_MS = 6000
"""How long a status-bar message stays visible."""

_VIEW_LEVELS = {
    "NormalFunctionGraph": "disassembly",
    "LowLevelILFunctionGraph": "llil",
    "LiftedILFunctionGraph": "llil",
    "LowLevelILSSAFormFunctionGraph": "llil",
    "MediumLevelILFunctionGraph": "mlil",
    "MediumLevelILSSAFormFunctionGraph": "mlil",
    "MappedMediumLevelILFunctionGraph": "mlil",
    "MappedMediumLevelILSSAFormFunctionGraph": "mlil",
    "HighLevelILFunctionGraph": "hlil",
    "HighLevelILSSAFormFunctionGraph": "hlil",
    "HighLevelLanguageRepresentationFunctionGraph": "hlil",
}
_UNNUMBERED_VIEWS = frozenset(
    {
        "LiftedILFunctionGraph",
        "LowLevelILSSAFormFunctionGraph",
        "MediumLevelILSSAFormFunctionGraph",
        "MappedMediumLevelILFunctionGraph",
        "MappedMediumLevelILSSAFormFunctionGraph",
        "HighLevelILSSAFormFunctionGraph",
    }
)
"""IL views whose instruction indices are not those of ``function.llil/mlil/hlil``.

Lifted IL, Mapped MLIL and the SSA forms (which add phi instructions) are IL functions
of their own with their own numbering, so their cursor instruction and expression
indices are not passed on (the commands work from the address there) and navigation in
them goes by address.
"""
_INVALID_INDEX = 0xFFFFFFFFFFFFFFFF


def ui_module() -> Any:
    """The ``binaryninjaui`` module, or None without a UI."""
    try:
        if not bn.core_ui_enabled():
            return None
        import binaryninjaui
    except Exception:
        return None
    return binaryninjaui


def _contexts() -> tuple[Any, Any]:
    """(UIContext, UIActionContext) of the active window, or (None, None)."""
    ui = ui_module()
    if ui is None:
        return None, None
    try:
        context = ui.UIContext.activeContext()
        handler = context.contentActionHandler() if context is not None else None
        action = handler.actionContext() if handler is not None else None
    except Exception:
        return None, None
    return context, action


def _same_view(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def _on_main_thread() -> bool:
    """True on Binary Ninja's main (UI) thread; a failing check counts as the main thread."""
    try:
        return bool(bn.is_main_thread())
    except Exception:
        return True


def _graph_name(location: Any) -> str:
    """The ``FunctionGraphType`` member name of a view location's IL view type."""
    view_type = location.getILViewType()
    graph = getattr(view_type, "view_type", view_type)
    name = getattr(graph, "name", None)
    return name if isinstance(name, str) else bn.FunctionGraphType(int(graph)).name


def _view_name(context: Any) -> Optional[str]:
    """The ``FunctionGraphType`` name of the view the active frame shows, or None."""
    try:
        return _graph_name(context.getCurrentViewFrame().getViewLocation())
    except Exception:
        return None


def _view_level(context: Any) -> tuple[Optional[str], Optional[int]]:
    """The kind of view the active frame shows, and its current IL instruction index.

    The index is None outside IL views and in :data:`_UNNUMBERED_VIEWS`, whose indices
    belong to an IL function of their own.
    """
    try:
        location = context.getCurrentViewFrame().getViewLocation()
        name = _graph_name(location)
        index = location.getInstrIndex()
    except Exception:
        return None, None
    level = _VIEW_LEVELS.get(name)
    valid = isinstance(index, int) and not isinstance(index, bool) and 0 <= index < _INVALID_INDEX
    numbered = level not in (None, "disassembly") and name not in _UNNUMBERED_VIEWS
    return level, index if valid and numbered else None


def capture_cursor(bv: Any, address: int) -> Cursor:
    """What the UI shows at the cursor, when the command was started for that view and address.

    Returns an empty :class:`Cursor` without a UI, for another view, for another address
    (a command run for a selection elsewhere), or off the main thread (a command run from
    a script thread, where the UI must not be touched).
    """
    if not _on_main_thread():
        return NO_CURSOR
    context, action = _contexts()
    if action is None:
        return NO_CURSOR
    try:
        if not _same_view(getattr(action, "binaryView", None), bv) or getattr(action, "address", None) != address:
            return NO_CURSOR
        function = getattr(action, "function", None)
        state = getattr(action, "token", None)
        token = getattr(state, "token", None) if state is not None and getattr(state, "valid", False) else None
        local_var = getattr(state, "localVar", None) if state is not None and getattr(state, "localVarValid", False) else None
    except Exception:
        return NO_CURSOR
    level, index = _view_level(context)
    own_numbers = _view_name(context) in _UNNUMBERED_VIEWS
    return Cursor(
        function=function, view=level, instr_index=index, token=token, local_var=local_var, own_numbers=own_numbers
    )


def _show_status_now(text: str, timeout_ms: int) -> bool:
    context, _ = _contexts()
    if context is None:
        return False
    try:
        context.mainWindow().statusBar().showMessage(f"Quick Actions: {text}", timeout_ms)
    except Exception:
        return False
    return True


def show_status(text: str, timeout_ms: int = STATUS_TIMEOUT_MS) -> bool:
    """Show ``text`` in the main window's status bar; False without a UI.

    Qt may only be used from the main thread, so a call from a background task is
    queued there (and reports True once queued).
    """
    if ui_module() is None:
        return False
    if _on_main_thread():
        return _show_status_now(text, timeout_ms)
    try:
        bn.execute_on_main_thread(lambda: _show_status_now(text, timeout_ms))
    except Exception:
        return False
    return True


def _navigate_frame(bv: Any, target: NavigationTarget) -> bool:
    """Move the active frame to the exact IL instruction of ``target``; main thread only.

    False unless an IL view of the target's level with matching instruction numbers is
    shown and the frame accepted the location.
    """
    context, _ = _contexts()
    if context is None or _view_level(context)[0] != target.il or _view_name(context) in _UNNUMBERED_VIEWS:
        return False
    try:
        frame = context.getCurrentViewFrame()
        location = frame.getViewLocation()
        location.setOffset(target.address)
        location.setInstrIndex(target.instr_index)
        return frame.navigateToViewLocation(bv, location) is not False
    except Exception:
        return False


def navigate(bv: Any, target: NavigationTarget) -> bool:
    """Go to ``target``: to its exact IL instruction when an IL view of that level is shown.

    The view frame is only driven on the main thread: called from another thread, the
    frame navigation is run there and waited for.  Otherwise the address is navigated to.
    """
    if target.instr_index is not None:
        if _on_main_thread():
            done = _navigate_frame(bv, target)
        else:
            outcome: list[bool] = []
            try:
                bn.execute_on_main_thread_and_wait(lambda: outcome.append(_navigate_frame(bv, target)))
            except Exception:
                outcome = []
            done = bool(outcome and outcome[0])
        if done:
            return True
    return navigate_to(bv, target)
