"""Binary Ninja registration for Quick Actions: settings and plugin commands.

Every command is an address command, so it appears in the command palette and the
right-click menu and can be bound to a key in Binary Ninja's keybindings editor.  With
the UI running, each command first reads what is under the cursor (see
:mod:`.ui_bridge`), so the constant or variable there is used without asking.

The display commands work on a single instruction (or IL line) and run immediately.
Edit Constant runs in a cancellable background task, because finding an encoding for the
new value can disassemble the instruction a few thousand times.  Variable navigation
runs immediately when the function's IL already exists (and, for HLIL, the positions of
its lines are known); otherwise the IL is generated and its lines are read in a
background task, which then moves the cursor (or, for Choose Variable to Follow, opens
the list) on the main thread.  Every command is
valid wherever a binary view is open, so a key always runs its command, and a command
that cannot act at the cursor says why.  Results and failures go to the log and to the
status bar; only the commands that open dialogs anyway also report failures in a
message box.
"""

from __future__ import annotations

import functools
import json
import threading
import traceback
from typing import Any, Callable, Optional, Sequence

import binaryninja as bn

from . import bn_adapter as adapter
from . import ui_bridge
from .core.bool_enum import BOOL_ENUM_TYPE_NAME, apply_bool_display
from .core.display_cycle import DISPLAY_ORDER, MAX_DISPLAY_ORDER_ENTRIES, describe_display, parse_display_order
from .core.errors import ParseError, QuickActionsError
from .core.expression import SymbolicExpression, parse_int_expression
from .core.literals import format_hex
from .core.operands import IntOperand, operand_size

__all__ = ["register"]

TITLE = "Quick Actions"
MENU = "Quick Actions\\"
SETTINGS_GROUP = "quick_actions"
SETTING_ALLOW_REASSEMBLY = "quick_actions.allowReassembly"
SETTING_CONFIRM_REASSEMBLY = "quick_actions.confirmReassembly"
SETTING_WRAP_NAVIGATION = "quick_actions.wrapNavigation"
SETTING_NAVIGATION_IL = "quick_actions.navigationIL"
SETTING_DISPLAY_CYCLE = "quick_actions.displayCycle"
NAVIGATION_IL_CHOICES = ("auto", "mlil", "hlil")
MAX_VALUE_ATTEMPTS = 8
"""How many times in all Edit Constant shows its prompt while values cannot be read."""

_IGNORED_SCOPES = ["SettingsProjectScope", "SettingsResourceScope"]

SETTINGS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        SETTING_ALLOW_REASSEMBLY,
        {
            "title": "Re-assemble Constants That Do Not Fit",
            "type": "boolean",
            "default": True,
            "description": "When Edit Constant cannot store the new value in the instruction's existing "
            "encoding, re-assemble the instruction with the new value. A shorter result is padded with NOPs; "
            "a longer one is refused, so following instructions are never overwritten.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_CONFIRM_REASSEMBLY,
        {
            "title": "Confirm Re-assembled Edits",
            "type": "boolean",
            "default": True,
            "description": "Before Edit Constant writes a re-assembled instruction (whose encoding differs from "
            "the original, possibly with NOP padding), show the old and new bytes and ask. Edits that keep the "
            "encoding are written without asking.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_WRAP_NAVIGATION,
        {
            "title": "Wrap Variable Navigation",
            "type": "boolean",
            "default": True,
            "description": "After the last use of a variable, Next Variable Use continues with the first "
            "one (and Previous Variable Use from the first with the last).",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_NAVIGATION_IL,
        {
            "title": "Variable Navigation IL",
            "type": "string",
            "default": "auto",
            "enum": list(NAVIGATION_IL_CHOICES),
            "enumDescriptions": [
                "High Level IL variables in High Level IL (and Pseudo C) views, Medium Level IL variables elsewhere",
                "Medium Level IL variables",
                "High Level IL variables",
            ],
            "description": "The IL whose variables Next Variable Use and Previous Variable Use follow.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_DISPLAY_CYCLE,
        {
            "title": "Constant Display Cycle",
            "type": "array",
            "elementType": "string",
            "default": list(DISPLAY_ORDER),
            "description": "The displays Cycle Constant Display steps through, in order. Known names: hex, "
            "signed_hex, signed, unsigned, complement_hex, complement_dec, char, inverted_char, binary, octal, "
            "signed_octal, float, double, pointer, enum. The enum step shows 0 and 1 as FALSE and TRUE and "
            "defines the type QA_BOOL in the file the first time; leave it out to keep the cycle free of side "
            "effects. Displays that do not apply to a constant, or would not change what it shows, are skipped.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
)

_REGISTERED = False


# ------------------------------------------------------------------- helpers


def _ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def _message_box(title: str, text: str, icon: Any = None, buttons: Any = None) -> Any:
    if not _ui_enabled():
        return None
    try:
        return bn.show_message_box(
            f"{TITLE}: {title}",
            text,
            buttons if buttons is not None else bn.MessageBoxButtonSet.OKButtonSet,
            icon if icon is not None else bn.MessageBoxIcon.ErrorIcon,
        )
    except Exception:
        adapter.log_error(f"could not show a message box:\n{traceback.format_exc()}")
        return None


def _report(text: str) -> None:
    """A result: logged, and shown in the status bar."""
    adapter.log_info(text)
    ui_bridge.show_status(text)


def _label(text: str) -> str:
    # get_choice_input encodes every choice with the 'charmap' codec (Latin-1).
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _choose(prompt: str, labels: Sequence[str]) -> Optional[int]:
    return bn.get_choice_input(_label(prompt), TITLE, [_label(label) for label in labels])


def _text(raw: Any) -> str:
    return bytes(raw).decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)


def _range_text(operand: IntOperand) -> str:
    size = operand_size(operand)
    if not size:
        return "operand size unknown"
    bits = 8 * size
    low, high = -(1 << (bits - 1)), (1 << bits) - 1
    return f"{size}-byte operand: {format_hex(low)} to {format_hex(high)} (signed or unsigned)"


_SYNTAX = (
    "Decimal (42), hex (0x2a), binary (0b101), octal (0o52), a character such as 'A' or 'RIFF' "
    "(le'...' for memory order), an expression such as 0x1000+0x20, 1<<12 or ~0xf, or a symbol such as "
    'memcpy+4 ("..." around a name with other characters).'
)


class _ValuePrompt:
    """The Edit Constant prompt: asks again (with the text kept) after a value it cannot read.

    ``note(text)`` (called by the adapter before it asks) adds a line to the top of the
    form and shows it in the status bar, so a remark such as "this constant exists only
    in the HLIL" is in front of the user when the value is asked for.
    """

    def __init__(self, bv: Any, address: int) -> None:
        self.bv = bv
        self.address = address
        self.notes: list[str] = []

    def note(self, text: str) -> None:
        self.notes.append(text)
        ui_bridge.show_status(f"Edit Constant: {text}")

    def __call__(self, operand: IntOperand) -> int:
        default = operand.display_text
        notes = [f"Note: {text}." for text in self.notes]
        for _ in range(MAX_VALUE_ATTEMPTS):
            field = bn.TextLineField("New value:", default)
            heading = f"Constant {operand.display_text} at {self.address:#x} ({_range_text(operand)})"
            if not bn.get_form_input([*notes, heading, _SYNTAX, field], f"{TITLE}: Edit Constant"):
                raise adapter.Cancelled()
            text = _text(field.result) if field.result is not None else ""
            if not text.strip():
                raise adapter.Cancelled()
            try:
                return _evaluate(self.bv, text, self.address)
            except QuickActionsError as exc:
                if not _ui_enabled():
                    raise
                _message_box("Edit Constant", f"{exc}\n\nCorrect the value or cancel.", bn.MessageBoxIcon.WarningIcon)
                default = text.strip()
        raise adapter.ActionError(f"no valid value was entered in {MAX_VALUE_ATTEMPTS} attempts")


def _evaluate(bv: Any, text: str, address: int) -> int:
    try:
        return parse_int_expression(text)
    except SymbolicExpression as symbolic:
        return adapter.evaluate_symbolic(bv, symbolic.expression, address, symbolic.names, text.strip())


def _setting_bool(key: str, default: bool) -> bool:
    try:
        return bool(bn.Settings().get_bool(key))
    except Exception:
        return default


def _setting_choice(key: str, default: str, allowed: Sequence[str]) -> str:
    try:
        value = bn.Settings().get_string(key)
    except Exception:
        return default
    return value if value in allowed else default


def _display_order() -> tuple[str, ...]:
    try:
        names = bn.Settings().get_string_list(SETTING_DISPLAY_CYCLE)
    except Exception:
        return DISPLAY_ORDER
    try:
        count = len(names)
    except TypeError:
        count = 0
    if count > MAX_DISPLAY_ORDER_ENTRIES:
        adapter.log_warn(
            f"the setting {SETTING_DISPLAY_CYCLE} has {count} entries; only the first"
            f" {MAX_DISPLAY_ORDER_ENTRIES} are read and the other {count - MAX_DISPLAY_ORDER_ENTRIES} are ignored"
        )
    try:
        order, ignored = parse_display_order(names)
    except ParseError:
        adapter.log_warn(f"the setting {SETTING_DISPLAY_CYCLE} names no known display; using the default cycle")
        return DISPLAY_ORDER
    if ignored:
        adapter.log_warn(f"the setting {SETTING_DISPLAY_CYCLE} has unknown displays, which are ignored: {', '.join(ignored)}")
    return order


def _navigation_il(cursor: adapter.Cursor) -> str:
    choice = _setting_choice(SETTING_NAVIGATION_IL, "auto", NAVIGATION_IL_CHOICES)
    if choice == "auto":
        return "hlil" if cursor.view == "hlil" else "mlil"
    return choice


def _guarded(title: str, notify: bool, func: Callable[..., None], *args: Any) -> None:
    """Run ``func``: prompts dismissed by the user end it silently; failures are reported.

    A failure is logged and shown in the status bar.  With ``notify`` it also appears in
    a message box; commands meant for key bindings never open a dialog for a failure.
    """
    try:
        func(*args)
    except adapter.Cancelled:
        return
    except QuickActionsError as exc:
        adapter.log_warn(f"{title}: {exc}")
        ui_bridge.show_status(f"{title}: {exc}")
        if notify:
            _message_box(title, str(exc))
    except Exception as exc:
        adapter.log_error(f"{title} failed unexpectedly:\n{traceback.format_exc()}")
        ui_bridge.show_status(f"{title} failed unexpectedly: {exc}")
        if notify:
            _message_box(title, f"{title} failed unexpectedly: {exc}")


def _command(
    title: str, *, notify: bool, display: bool = False
) -> Callable[[Callable[[Any, int, adapter.Cursor], None]], Callable[[Any, int], None]]:
    """Wrap a command: read the cursor from the UI, forget stale choices, report failures."""

    def decorate(func: Callable[[Any, int, adapter.Cursor], None]) -> Callable[[Any, int], None]:
        @functools.wraps(func)
        def wrapper(bv: Any, address: int) -> None:
            def run() -> None:
                if not display:
                    adapter.forget_operand_choice(bv)
                func(bv, address, ui_bridge.capture_cursor(bv, address))

            _guarded(title, notify, run)

        return wrapper

    return decorate


def _guard(predicate: Callable[..., bool]) -> Callable[..., bool]:
    """``is_valid`` callbacks must never raise."""

    @functools.wraps(predicate)
    def wrapper(*args: Any) -> bool:
        try:
            return bool(predicate(*args))
        except Exception:
            return False

    return wrapper


def _where(change: adapter.DisplayChange) -> str:
    suffix = f" ({change.il.upper()} constant)" if change.il else ""
    return f"{change.address:#x}: {change.operand.display_text}{suffix}"


def _shown_as(display: Optional[str]) -> str:
    return f"{BOOL_ENUM_TYPE_NAME} (FALSE/TRUE)" if display == "enum" else describe_display(display)


def _notes(change: adapter.DisplayChange) -> str:
    notes = []
    if change.defined_type:
        notes.append(f"defined the type {BOOL_ENUM_TYPE_NAME} (FALSE = 0, TRUE = 1) in this file")
    if change.replaced_enum:
        notes.append(f"it was shown with {change.replaced_enum} before, which the enum step of the cycle brings back")
    return f"; {'; '.join(notes)}" if notes else ""


def _log_display(change: adapter.DisplayChange) -> None:
    shown = change.enum_name if change.current == "enum" and change.enum_name else _shown_as(change.current)
    _report(f"{_where(change)} is now shown as {shown}{_notes(change)}")


# ------------------------------------------------------------------ commands


@_command("Cycle Constant Display Forward", notify=False, display=True)
def cycle_display_forward(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    _log_display(adapter.cycle_display_at(bv, address, _choose, forward=True, cursor=cursor, order=_display_order()))


@_command("Cycle Constant Display Backward", notify=False, display=True)
def cycle_display_backward(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    _log_display(adapter.cycle_display_at(bv, address, _choose, forward=False, cursor=cursor, order=_display_order()))


@_command("Display Constant as BOOL", notify=False, display=True)
def display_as_bool(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    change = adapter.display_as_bool_at(bv, address, _choose, cursor=cursor)
    shown = apply_bool_display(change.operand.value)
    _report(f"{_where(change)} is now shown as {shown} ({BOOL_ENUM_TYPE_NAME}){_notes(change)}")


@_command("Reset Constant Display", notify=False, display=True)
def reset_display(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    _log_display(adapter.reset_display_at(bv, address, _choose, cursor=cursor))


@_command("Choose Constant", notify=True, display=True)
def choose_constant(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    operand = adapter.choose_constant_at(bv, address, _choose, cursor=cursor)
    _report(
        f"{address:#x}: the display commands now use {adapter.describe_operand(operand)} "
        "while the cursor stays on this instruction"
    )


def _confirm_reassembly(site: adapter.InstructionSite, candidate: bytes, padding: int, text: str) -> bool:
    if not _setting_bool(SETTING_CONFIRM_REASSEMBLY, True) or not _ui_enabled():
        return True
    nops = f", followed by {padding} NOP byte{'s' if padding != 1 else ''}" if padding else ""
    question = (
        f"The new value does not fit the encoding of '{site.text}' at {site.address:#x}.\n\n"
        f"Re-assembled as '{text}'{nops}:\n"
        f"  old bytes: {site.data.hex(' ')}\n"
        f"  new bytes: {candidate.hex(' ')}\n\n"
        "Write the re-assembled instruction?"
    )
    answer = _message_box(
        "Edit Constant", question, bn.MessageBoxIcon.QuestionIcon, bn.MessageBoxButtonSet.YesNoButtonSet
    )
    return answer == bn.MessageBoxButtonResult.YesButton


def _edit(
    bv: Any,
    address: int,
    cursor: adapter.Cursor,
    should_stop: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> None:
    prompt = _ValuePrompt(bv, address)
    result = adapter.edit_constant_at(
        bv,
        address,
        _choose,
        prompt,
        allow_reassembly=_setting_bool(SETTING_ALLOW_REASSEMBLY, True),
        confirm=_confirm_reassembly,
        cursor=cursor,
        note=prompt.note,
        should_stop=should_stop,
        progress=progress,
    )
    if result.method == adapter.EDIT_UNCHANGED:
        text = f"{result.address:#x}: the constant already is {format_hex(result.new_value)}; nothing was written"
        _report(text)
        _message_box("Edit Constant", text, bn.MessageBoxIcon.InformationIcon)
        return
    detail = result.method
    if result.padding:
        detail += f", {result.padding} NOP byte{'s' if result.padding != 1 else ''}"
    kept = f"; still shown as {describe_display(result.kept_display)}" if result.kept_display else ""
    _report(
        f"{result.address:#x}: {result.operand.display_text} -> {format_hex(result.new_value)} ({detail}): "
        f"{result.old_bytes.hex(' ')} -> {result.new_bytes.hex(' ')}{kept}"
    )


_NAVIGATION_LOCK_KEY = "quick_actions.navigation_lock"
_EDIT_LOCK_KEY = "quick_actions.edit_lock"
_LOCK_GUARD = threading.Lock()


def _session_lock(bv: Any, key: str) -> Any:
    """The lock stored under ``key`` in the view's session data (created on first use)."""
    with _LOCK_GUARD:
        try:
            store = bv.session_data
            lock = store.get(key)
            if not (hasattr(lock, "acquire") and hasattr(lock, "release")):
                lock = threading.Lock()
                store[key] = lock
            return lock
        except Exception:
            return threading.Lock()  # no session store: tasks are simply not serialised


def _navigation_lock(bv: Any) -> Any:
    """The lock that keeps one background variable search per view at a time."""
    return _session_lock(bv, _NAVIGATION_LOCK_KEY)


def _edit_lock(bv: Any) -> Any:
    """The lock that keeps one Edit Constant per view at a time."""
    return _session_lock(bv, _EDIT_LOCK_KEY)


class _LockedTask(bn.BackgroundTaskThread):
    """A cancellable background task that releases its view lock (once) when it ends.

    ``_work`` runs under :func:`_guarded`, so failures are reported like those of the
    command that started the task.
    """

    def __init__(self, progress: str, title: str, notify: bool, lock: Any) -> None:
        super().__init__(progress, True)
        self.title = title
        self.notify = notify
        self._lock = lock
        self._released = False
        self._release_guard = threading.Lock()

    def release(self) -> None:
        with self._release_guard:
            if self._released:
                return
            self._released = True
        self._lock.release()

    def run(self) -> None:
        try:
            _guarded(self.title, self.notify, self._work)
        finally:
            self.release()

    def _stopped(self) -> bool:
        return bool(self.cancelled)

    def _work(self) -> None:
        raise NotImplementedError


def _start_task(lock: Any, busy: str, create: Callable[[Any], _LockedTask]) -> None:
    """Start the task ``create(lock)`` makes, holding ``lock``; ``busy`` says why when it is taken."""
    if not lock.acquire(blocking=False):
        raise adapter.ActionError(busy)
    task: Optional[_LockedTask] = None
    try:
        task = create(lock)
        task.start()
    except BaseException:
        if task is None:
            lock.release()
        else:
            task.release()
        raise


class _EditTask(_LockedTask):
    """Runs Edit Constant: probing the instruction's bit fields can take a while.

    The prompts and confirmations are Binary Ninja's interaction functions, which may be
    called from a background task; cancelling the task ends the encoding search before
    anything is written.
    """

    def __init__(self, bv: Any, address: int, cursor: adapter.Cursor, lock: Any) -> None:
        super().__init__(f"{TITLE}: Edit Constant at {address:#x}", "Edit Constant", True, lock)
        self.bv = bv
        self.address = address
        self.cursor = cursor

    def _show_progress(self, text: str) -> None:
        self.progress = f"{TITLE}: Edit Constant: {text}"

    def _work(self) -> None:
        _edit(self.bv, self.address, self.cursor, self._stopped, self._show_progress)


@_command("Edit Constant", notify=True)
def edit_constant(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    # The cursor was read on the main thread; the edit itself runs in a background task.
    _start_task(
        _edit_lock(bv),
        "an earlier Edit Constant in this file is still running",
        lambda lock: _EditTask(bv, address, cursor, lock),
    )


def _navigate_on_main_thread(bv: Any, target: adapter.NavigationTarget) -> bool:
    """Navigate from a background task: the UI may only be driven from the main thread."""
    outcome: list[bool] = []
    try:
        bn.execute_on_main_thread_and_wait(lambda: outcome.append(ui_bridge.navigate(bv, target)))
    except Exception:
        return False
    return bool(outcome and outcome[0])


def _report_navigation(result: adapter.NavigationResult) -> None:
    # When uses were left out (see the log), the total is only a lower bound.
    total = f"at least {result.total + 1}" if result.truncated else f"{result.total}"
    where = f"use {result.position} of {total}" if result.position else f"{total} uses"
    wrapped = " (wrapped around)" if result.wrapped else ""
    _report(f"{result.variable}: {where} at {result.target:#x}{wrapped}")


def _on_main_thread(func: Callable[[], Any]) -> Any:
    """Run ``func`` on the main thread from a background task and hand back its result or exception."""
    outcome: dict[str, Any] = {}

    def call() -> None:
        try:
            outcome["value"] = func()
        except BaseException as exc:  # handed back to the task, which reports it
            outcome["error"] = exc

    try:
        bn.execute_on_main_thread_and_wait(call)
    except Exception as exc:
        raise adapter.ActionError(f"the main thread could not be reached: {exc}") from None
    if "error" in outcome:
        raise outcome["error"]
    if "value" not in outcome:
        raise adapter.ActionError("the main thread did not run the command")
    return outcome["value"]


class _NavigationTask(_LockedTask):
    """Generates the function's IL (and reads the HLIL lines), which can take a while, then runs ``then``.

    ``then`` runs in the task (variable navigation, which moves the cursor through the
    main thread) or is itself sent to the main thread (the variable list).  Failures are
    reported like those of the command that started the task.  A cancelled task ends
    quietly without running ``then``.
    """

    def __init__(
        self,
        bv: Any,
        address: int,
        il: str,
        title: str,
        notify: bool,
        lock: Any,
        cursor: adapter.Cursor,
        then: Callable[[], None],
        purpose: str = "to find variable uses",
    ) -> None:
        super().__init__(f"{TITLE}: generating {il.upper()} {purpose}", title, notify, lock)
        self.bv = bv
        self.address = address
        self.il = il
        self.cursor = cursor
        self.then = then

    def _reading(self, lines: int) -> None:
        self.progress = f"{TITLE}: reading {self.il.upper()} line {lines + 1}"

    def _work(self) -> None:
        function = adapter.function_at(self.bv, self.address, self.cursor)
        generated = adapter.ensure_il(function, self.il, view=self.bv, should_stop=self._stopped, progress=self._reading)
        if self.cancelled:
            return
        if not generated:
            raise adapter.ActionError(f"the {self.il.upper()} of the function at {self.address:#x} cannot be generated")
        self.then()


def _start_il_task(
    bv: Any,
    address: int,
    il: str,
    title: str,
    notify: bool,
    cursor: adapter.Cursor,
    then: Callable[[], None],
    purpose: str = "to find variable uses",
) -> None:
    """Generate the IL in a background task (one per view at a time), then run ``then``."""
    _start_task(
        _navigation_lock(bv),
        "an earlier variable search in this file is still running",
        lambda lock: _NavigationTask(bv, address, il, title, notify, lock, cursor, then, purpose),
    )


def _il_ready(bv: Any, function: Any, il: str) -> bool:
    """True when a navigation command can run on the UI thread right away.

    The IL must exist and, for HLIL, the positions of its lines must be known already:
    working them out renders the whole HLIL text, which is left to a background task.
    """
    return adapter.il_available(function, il) and (il != "hlil" or adapter.line_positions_cached(bv, function))


def _go_to_use(bv: Any, address: int, forward: bool, title: str, cursor: adapter.Cursor) -> None:
    wrap = _setting_bool(SETTING_WRAP_NAVIGATION, True)
    il = _navigation_il(cursor)
    function = adapter.function_at(bv, address, cursor)
    variable = None
    if _il_ready(bv, function, il):
        try:
            result = adapter.navigate_variable_use(
                bv, address, _choose, forward=forward, wrap=wrap, il=il, navigate=ui_bridge.navigate, cursor=cursor,
                quick=True,
            )
        except adapter.DeferredLookup as deferred:
            # A global referenced from many places: its references are read in the background.
            variable = deferred.variable
        else:
            _report_navigation(result)
            return

    def navigate() -> None:
        result = adapter.navigate_variable_use(
            bv, address, _choose, forward=forward, wrap=wrap, il=il, navigate=_navigate_on_main_thread, cursor=cursor,
            variable=variable,
        )
        _report_navigation(result)

    _start_il_task(bv, address, il, title, False, cursor, navigate)


@_command("Next Variable Use", notify=False)
def next_variable_use(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    _go_to_use(bv, address, True, "Next Variable Use", cursor)


@_command("Previous Variable Use", notify=False)
def previous_variable_use(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    _go_to_use(bv, address, False, "Previous Variable Use", cursor)


def _choose_and_report(bv: Any, address: int, il: str, cursor: adapter.Cursor, variable: Any = None) -> Any:
    """Ask for the variable (or follow ``variable``) and report its uses.

    Without ``variable`` this runs on the main thread and stays quick: a global whose
    references are many is returned instead, for a background task to pass back.
    """
    try:
        choice = adapter.choose_variable_to_follow(
            bv, address, _choose, il=il, cursor=cursor, variable=variable, quick=variable is None
        )
    except adapter.DeferredLookup as deferred:
        return deferred.variable
    # When uses were left out (see the log), the count is only a lower bound.
    count = f"at least {choice.total + 1}" if choice.truncated else f"{choice.total}"
    plural = "s" if choice.truncated or choice.total != 1 else ""
    _report(f"Next and Previous Variable Use now follow {choice.name} ({count} {il.upper()} use{plural})")
    return None


@_command("Choose Variable to Follow", notify=True)
def choose_variable(bv: Any, address: int, cursor: adapter.Cursor) -> None:
    il = _navigation_il(cursor)
    function = adapter.function_at(bv, address, cursor)
    title = "Choose Variable to Follow"
    if _il_ready(bv, function, il):
        deferred = _choose_and_report(bv, address, il, cursor)
        if deferred is not None:
            # A global referenced from many places: its references are read in the background.
            _start_il_task(
                bv, address, il, title, True, cursor, lambda: _choose_and_report(bv, address, il, cursor, deferred)
            )
        return

    def then() -> None:
        # The list opens on the main thread; a heavy lookup stays in this task.
        deferred = _on_main_thread(lambda: _choose_and_report(bv, address, il, cursor))
        if deferred is not None:
            _choose_and_report(bv, address, il, cursor, deferred)

    # The IL is generated in the background first.
    _start_il_task(bv, address, il, title, True, cursor, then, "to list the variables used here")


# ------------------------------------------------------------------ validity


@_guard
def _in_view(bv: Any, address: int) -> bool:
    """Every command is valid wherever a binary view is open.

    Binary Ninja silently ignores a key bound to a command whose ``is_valid`` is false,
    so a narrower check would make a key pressed in the wrong place (a ``ret``, a
    constant that is not 0 or 1, a relocated instruction, an address outside any
    function) do nothing at all.  Instead the command runs and says in the status bar
    (and, for the commands with dialogs, in a message box) why it cannot act there.
    """
    return callable(getattr(bv, "get_functions_containing", None)) and isinstance(address, int) and not isinstance(address, bool)


# -------------------------------------------------------------- registration


def command_table() -> tuple[tuple[str, str, Callable[[Any, int], None], Callable[..., bool]], ...]:
    """``(name, description, action, is_valid)`` of every command."""
    return (
        (
            MENU + "Cycle Constant Display Forward",
            "Show the constant under the cursor in the next integer display (hex, signed, unsigned, char, binary, "
            "octal, ...), skipping displays that would not change it",
            cycle_display_forward,
            _in_view,
        ),
        (
            MENU + "Cycle Constant Display Backward",
            "Show the constant under the cursor in the previous integer display of the cycle",
            cycle_display_backward,
            _in_view,
        ),
        (
            MENU + "Display Constant as BOOL",
            "Show a 0 or 1 constant under the cursor as FALSE or TRUE (defines the type QA_BOOL once)",
            display_as_bool,
            _in_view,
        ),
        (
            MENU + "Reset Constant Display",
            "Give the constant under the cursor Binary Ninja's default integer display again",
            reset_display,
            _in_view,
        ),
        (
            MENU + "Choose Constant...",
            "Pick which constant of the disassembly instruction the display commands change",
            choose_constant,
            _in_view,
        ),
        (
            MENU + "Edit Constant...",
            "Change the value of a constant in the disassembly instruction and patch its bytes",
            edit_constant,
            _in_view,
        ),
        (
            MENU + "Next Variable Use",
            "Go to the next use of the variable under the cursor",
            next_variable_use,
            _in_view,
        ),
        (
            MENU + "Previous Variable Use",
            "Go to the previous use of the variable under the cursor",
            previous_variable_use,
            _in_view,
        ),
        (
            MENU + "Choose Variable to Follow...",
            "Pick which variable used at the cursor Next and Previous Variable Use follow",
            choose_variable,
            _in_view,
        ),
    )


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        # A second copy of the plugin in the same process finds its keys registered already.
        if not settings.register_setting(key, json.dumps(properties)) and not settings.contains(key):
            adapter.log_warn(f"could not register the setting {key}")


def register() -> bool:
    """Register the settings and commands once; later calls do nothing and return False."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    for name, description, action, is_valid in command_table():
        bn.PluginCommand.register_for_address(name, description, action, is_valid)
    return True
