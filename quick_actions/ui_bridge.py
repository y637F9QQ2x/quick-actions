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


def _view_level(context: Any) -> tuple[Optional[str], Optional[int]]:
    """The kind of view the active frame shows, and its current IL instruction index."""
    try:
        location = context.getCurrentViewFrame().getViewLocation()
        view_type = location.getILViewType()
        graph = getattr(view_type, "view_type", view_type)
        name = getattr(graph, "name", None)
        if not isinstance(name, str):
            name = bn.FunctionGraphType(int(graph)).name
        index = location.getInstrIndex()
    except Exception:
        return None, None
    level = _VIEW_LEVELS.get(name)
    valid = isinstance(index, int) and not isinstance(index, bool) and 0 <= index < _INVALID_INDEX
    return level, index if valid and level not in (None, "disassembly") else None


def capture_cursor(bv: Any, address: int) -> Cursor:
    """What the UI shows at the cursor, when the command was started for that view and address.

    Returns an empty :class:`Cursor` without a UI, for another view, or for another
    address (a command run from a script or for a selection elsewhere).
    """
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
    return Cursor(function=function, view=level, instr_index=index, token=token, local_var=local_var)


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
    try:
        on_main_thread = bool(bn.is_main_thread())
    except Exception:
        on_main_thread = True
    if on_main_thread:
        return _show_status_now(text, timeout_ms)
    try:
        bn.execute_on_main_thread(lambda: _show_status_now(text, timeout_ms))
    except Exception:
        return False
    return True


def navigate(bv: Any, target: NavigationTarget) -> bool:
    """Go to ``target``: to its exact IL instruction when an IL view of that level is shown."""
    if target.instr_index is not None:
        context, _ = _contexts()
        if context is not None and _view_level(context)[0] == target.il:
            try:
                frame = context.getCurrentViewFrame()
                location = frame.getViewLocation()
                location.setOffset(target.address)
                location.setInstrIndex(target.instr_index)
                if frame.navigateToViewLocation(bv, location) is not False:
                    return True
            except Exception:
                pass
    return navigate_to(bv, target)
