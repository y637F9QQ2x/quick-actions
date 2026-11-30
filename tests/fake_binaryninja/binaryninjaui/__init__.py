"""A small stand-in for the parts of ``binaryninjaui`` that Quick Actions reads.

Tests describe what the UI shows with :func:`show`; :class:`UIContext.activeContext`
then returns a context whose action context, view frame and view location report it.
Status-bar messages and exact navigations are recorded.
"""

from __future__ import annotations

from typing import Any, Optional

import binaryninja as bn

FAKE = True

status_messages: list[tuple[str, int]] = []
frame_navigations: list[tuple[Any, int, Optional[int]]] = []


class HighlightTokenState:
    def __init__(self, token: Any = None, local_var: Any = None) -> None:
        self.valid = token is not None
        self.token = token
        self.localVarValid = local_var is not None
        self.localVar = local_var


class UIActionContext:
    def __init__(self, bv: Any, address: int, function: Any, token: HighlightTokenState) -> None:
        self.binaryView = bv
        self.address = address
        self.function = function
        self.token = token


class _Handler:
    def __init__(self, context: UIActionContext) -> None:
        self.context = context

    def actionContext(self) -> UIActionContext:
        return self.context


class _FunctionViewType:
    def __init__(self, view_type: Any) -> None:
        self.view_type = view_type


class ViewLocation:
    def __init__(self, il_view_type: Any, offset: int, instr_index: int) -> None:
        self.il_view_type = il_view_type
        self.offset = offset
        self.instr_index = instr_index

    def getILViewType(self) -> _FunctionViewType:
        return _FunctionViewType(self.il_view_type)

    def getInstrIndex(self) -> int:
        return self.instr_index

    def setOffset(self, offset: int) -> None:
        self.offset = offset

    def setInstrIndex(self, index: int) -> None:
        self.instr_index = index


class ViewFrame:
    def __init__(self, location: ViewLocation) -> None:
        self.location = location
        self.navigate_result: Any = True

    def getViewLocation(self) -> ViewLocation:
        return ViewLocation(self.location.il_view_type, self.location.offset, self.location.instr_index)

    def navigateToViewLocation(self, bv: Any, location: ViewLocation) -> Any:
        frame_navigations.append((bv, location.offset, location.instr_index))
        if self.navigate_result is not False:
            self.location = location
        return self.navigate_result


class _StatusBar:
    def showMessage(self, text: str, timeout: int = 0) -> None:
        status_messages.append((text, timeout))


class _MainWindow:
    def statusBar(self) -> _StatusBar:
        return _StatusBar()


class UIContext:
    _active: Optional[UIContext] = None

    def __init__(self, action: UIActionContext, frame: ViewFrame) -> None:
        self.action = action
        self.frame = frame

    @staticmethod
    def activeContext() -> Optional[UIContext]:
        return UIContext._active

    def contentActionHandler(self) -> _Handler:
        return _Handler(self.action)

    def getCurrentViewFrame(self) -> ViewFrame:
        return self.frame

    def mainWindow(self) -> _MainWindow:
        return _MainWindow()


_LEVELS = {
    "disassembly": bn.FunctionGraphType.NormalFunctionGraph,
    "llil": bn.FunctionGraphType.LowLevelILFunctionGraph,
    "mlil": bn.FunctionGraphType.MediumLevelILFunctionGraph,
    "hlil": bn.FunctionGraphType.HighLevelILFunctionGraph,
    "pseudo-c": bn.FunctionGraphType.HighLevelLanguageRepresentationFunctionGraph,
}


def show(
    bv: Any,
    address: int,
    *,
    function: Any = None,
    view: str = "disassembly",
    instr_index: int = 0xFFFFFFFFFFFFFFFF,
    token: Any = None,
    local_var: Any = None,
) -> UIContext:
    """Make the active UI show ``bv`` at ``address`` in ``view`` with ``token`` under the cursor."""
    action = UIActionContext(bv, address, function, HighlightTokenState(token, local_var))
    frame = ViewFrame(ViewLocation(_LEVELS[view], address, instr_index))
    UIContext._active = UIContext(action, frame)
    return UIContext._active


def reset() -> None:
    UIContext._active = None
    status_messages.clear()
    frame_navigations.clear()
