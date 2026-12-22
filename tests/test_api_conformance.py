"""Compare the fake API, and the plugin's use of it, with the real Binary Ninja API.

The real ``binaryninja`` package is never imported (it needs the licensed native
core); its Python sources are parsed with ``ast``.  The module is skipped when no
installation is found.  Set ``BN_API_PATH`` to the directory that contains the
``binaryninja`` package to check a specific installation.
"""

from __future__ import annotations

import ast
import inspect
import os
from typing import Any, Optional

import binaryninja as fake
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _candidates():
    configured = os.environ.get("BN_API_PATH")
    if configured:
        yield configured
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja", "python")
    yield os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Vector35", "BinaryNinja", "python")
    yield "/Applications/Binary Ninja.app/Contents/Resources/python"
    yield os.path.expanduser("~/binaryninja/python")
    yield "/opt/binaryninja/python"


def _find_api() -> Optional[str]:
    for base in _candidates():
        package = os.path.join(base, "binaryninja")
        if os.path.isfile(os.path.join(package, "binaryview.py")) and os.path.isfile(os.path.join(package, "enums.py")):
            return package
    return None


API = _find_api()
pytestmark = pytest.mark.skipif(API is None, reason="the Binary Ninja Python API sources were not found")

_TREES: dict[str, ast.Module] = {}


def _module(name: str) -> ast.Module:
    if name not in _TREES:
        assert API is not None
        with open(os.path.join(API, name + ".py"), encoding="utf-8") as handle:
            _TREES[name] = ast.parse(handle.read())
    return _TREES[name]


def _definition(module: str, qualname: str) -> ast.AST:
    scope: list[ast.stmt] = _module(module).body
    node: Optional[ast.AST] = None
    for part in qualname.split("."):
        matches = [n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part]
        assert matches, f"{module}.{qualname} does not exist in the real API"
        node = matches[0]
        scope = node.body  # type: ignore[attr-defined]
    assert node is not None
    return node


def _real_parameters(module: str, qualname: str) -> list[str]:
    func = _definition(module, qualname)
    assert isinstance(func, ast.FunctionDef)
    args = func.args
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return [name for name in names + [arg.arg for arg in args.kwonlyargs] if name != "handle"]


def _is_property(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef) and any(
        isinstance(decorator, ast.Name) and decorator.id == "property" for decorator in node.decorator_list
    )


# (real module, qualified name, fake object) for every API function the plugin or its tests call.
FUNCTIONS: list[tuple[str, str, Any]] = [
    ("plugin", "PluginCommand.register", fake.PluginCommand.register),
    ("plugin", "PluginCommand.register_for_address", fake.PluginCommand.register_for_address),
    ("plugin", "PluginCommand.register_for_range", fake.PluginCommand.register_for_range),
    ("plugin", "PluginCommand.register_for_function", fake.PluginCommand.register_for_function),
    ("plugin", "BackgroundTask.__init__", fake.BackgroundTask.__init__),
    ("plugin", "BackgroundTaskThread.__init__", fake.BackgroundTaskThread.__init__),
    ("plugin", "BackgroundTaskThread.run", fake.BackgroundTaskThread.run),
    ("plugin", "BackgroundTaskThread.start", fake.BackgroundTaskThread.start),
    ("plugin", "BackgroundTaskThread.join", fake.BackgroundTaskThread.join),
    ("settings", "Settings.__init__", fake.Settings.__init__),
    ("settings", "Settings.register_group", fake.Settings.register_group),
    ("settings", "Settings.register_setting", fake.Settings.register_setting),
    ("settings", "Settings.contains", fake.Settings.contains),
    ("settings", "Settings.get_bool", fake.Settings.get_bool),
    ("settings", "Settings.get_integer", fake.Settings.get_integer),
    ("settings", "Settings.get_string", fake.Settings.get_string),
    ("settings", "Settings.get_string_list", fake.Settings.get_string_list),
    ("settings", "Settings.set_string_list", fake.Settings.set_string_list),
    ("settings", "Settings.set_bool", fake.Settings.set_bool),
    ("settings", "Settings.set_integer", fake.Settings.set_integer),
    ("settings", "Settings.set_string", fake.Settings.set_string),
    ("interaction", "get_text_line_input", fake.get_text_line_input),
    ("interaction", "get_int_input", fake.get_int_input),
    ("interaction", "get_choice_input", fake.get_choice_input),
    ("interaction", "get_form_input", fake.get_form_input),
    ("interaction", "TextLineField.__init__", fake.TextLineField.__init__),
    ("interaction", "show_message_box", fake.show_message_box),
    ("interaction", "show_markdown_report", fake.show_markdown_report),
    ("interaction", "show_plain_text_report", fake.show_plain_text_report),
    ("mainthread", "execute_on_main_thread", fake.execute_on_main_thread),
    ("mainthread", "execute_on_main_thread_and_wait", fake.execute_on_main_thread_and_wait),
    ("mainthread", "is_main_thread", fake.is_main_thread),
    ("log", "log_debug", fake.log_debug),
    ("log", "log_info", fake.log_info),
    ("log", "log_warn", fake.log_warn),
    ("log", "log_error", fake.log_error),
    ("log", "log_alert", fake.log_alert),
    ("__init__", "core_ui_enabled", fake.core_ui_enabled),
    ("binaryview", "BinaryView.read", fake.FakeBinaryView.read),
    ("binaryview", "BinaryView.write", fake.FakeBinaryView.write),
    ("binaryview", "BinaryView.is_valid_offset", fake.FakeBinaryView.is_valid_offset),
    ("binaryview", "BinaryView.get_instruction_length", fake.FakeBinaryView.get_instruction_length),
    ("binaryview", "BinaryView.get_functions_containing", fake.FakeBinaryView.get_functions_containing),
    ("binaryview", "BinaryView.get_function_at", fake.FakeBinaryView.get_function_at),
    ("binaryview", "BinaryView.get_functions_at", fake.FakeBinaryView.get_functions_at),
    ("binaryview", "BinaryView.get_basic_blocks_at", fake.FakeBinaryView.get_basic_blocks_at),
    ("binaryview", "BinaryView.range_contains_relocation", fake.FakeBinaryView.range_contains_relocation),
    ("binaryview", "BinaryView.parse_expression", fake.FakeBinaryView.parse_expression),
    ("binaryview", "BinaryView.get_code_refs", fake.FakeBinaryView.get_code_refs),
    ("binaryview", "BinaryView.get_code_refs_from", fake.FakeBinaryView.get_code_refs_from),
    ("binaryview", "BinaryView.get_data_var_at", fake.FakeBinaryView.get_data_var_at),
    ("binaryview", "BinaryView.get_previous_data_var_before", fake.FakeBinaryView.get_previous_data_var_before),
    ("binaryview", "BinaryView.get_type_name_by_id", fake.FakeBinaryView.get_type_name_by_id),
    ("binaryview", "BinaryView.navigate", fake.FakeBinaryView.navigate),
    ("binaryview", "BinaryView.undoable_transaction", fake.FakeBinaryView.undoable_transaction),
    ("binaryview", "BinaryView.undo", fake.FakeBinaryView.undo),
    ("binaryview", "BinaryView.redo", fake.FakeBinaryView.redo),
    ("binaryview", "BinaryView.define_user_type", fake.FakeBinaryView.define_user_type),
    ("binaryview", "BinaryView.get_type_by_name", fake.FakeBinaryView.get_type_by_name),
    ("binaryview", "BinaryView.get_type_id", fake.FakeBinaryView.get_type_id),
    ("binaryview", "BinaryView.get_type_by_id", fake.FakeBinaryView.get_type_by_id),
    ("binaryview", "BinaryView.get_comment_at", fake.FakeBinaryView.get_comment_at),
    ("binaryview", "BinaryView.set_comment_at", fake.FakeBinaryView.set_comment_at),
    ("binaryview", "BinaryView.store_metadata", fake.FakeBinaryView.store_metadata),
    ("binaryview", "BinaryView.query_metadata", fake.FakeBinaryView.query_metadata),
    ("binaryview", "BinaryView.remove_metadata", fake.FakeBinaryView.remove_metadata),
    ("binaryview", "BinaryView.define_user_symbol", fake.FakeBinaryView.define_user_symbol),
    ("binaryview", "BinaryView.get_symbol_at", fake.FakeBinaryView.get_symbol_at),
    ("binaryview", "BinaryView.get_symbol_by_raw_name", fake.FakeBinaryView.get_symbol_by_raw_name),
    ("binaryview", "BinaryView.get_symbols", fake.FakeBinaryView.get_symbols),
    ("binaryview", "BinaryView.get_symbols_by_name", fake.FakeBinaryView.get_symbols_by_name),
    ("binaryview", "BinaryView.get_section_by_name", fake.FakeBinaryView.get_section_by_name),
    ("binaryview", "BinaryView.get_segment_at", fake.FakeBinaryView.get_segment_at),
    ("binaryview", "BinaryView.get_sections_at", fake.FakeBinaryView.get_sections_at),
    ("function", "Function.get_int_display_type", fake.FakeFunction.get_int_display_type),
    ("function", "Function.get_int_enum_display_typeid", fake.FakeFunction.get_int_enum_display_typeid),
    ("function", "Function.set_int_display_type", fake.FakeFunction.set_int_display_type),
    ("function", "Function.get_basic_block_at", fake.FakeFunction.get_basic_block_at),
    ("function", "Function.get_mlil_var_refs", fake.FakeFunction.get_mlil_var_refs),
    ("function", "Function.get_mlil_var_refs_from", fake.FakeFunction.get_mlil_var_refs_from),
    ("function", "Function.get_hlil_var_refs", fake.FakeFunction.get_hlil_var_refs),
    ("function", "Function.get_hlil_var_refs_from", fake.FakeFunction.get_hlil_var_refs_from),
    ("architecture", "Architecture.get_instruction_text", fake.FakeArchitecture.get_instruction_text),
    ("architecture", "Architecture.assemble", fake.FakeArchitecture.assemble),
    ("architecture", "Architecture.convert_to_nop", fake.FakeArchitecture.convert_to_nop),
    ("types", "Type.enumeration", fake.Type.enumeration),
    ("types", "Symbol.__init__", fake.Symbol.__init__),
    ("variable", "Variable.__init__", fake.Variable.__init__),
    ("variable", "Variable.from_core_variable", fake.Variable.from_core_variable),
    ("basicblock", "BasicBlock.get_instruction_containing_address", fake.FakeBasicBlock.get_instruction_containing_address),
    ("mediumlevelil", "MediumLevelILFunction.get_instruction_start", fake.FakeILFunction.get_instruction_start),
    ("mediumlevelil", "MediumLevelILFunction.get_expr", fake.FakeILFunction.get_expr),
    ("highlevelil", "HighLevelILFunction.get_expr", fake.FakeILFunction.get_expr),
]


@pytest.mark.parametrize("module, qualname, fake_object", FUNCTIONS, ids=[f"{m}.{q}" for m, q, _ in FUNCTIONS])
def test_fake_signatures_match_the_real_api(module, qualname, fake_object):
    real = _real_parameters(module, qualname)
    parameters = list(inspect.signature(fake_object).parameters.values())
    if parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]
    parameters = [p for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name != "handle"]
    names = [p.name for p in parameters]
    assert names[: len(real)] == real, f"fake {qualname}{names} differs from the real {real}"
    extra = parameters[len(real) :]
    assert all(p.default is not p.empty for p in extra), f"fake-only parameters of {qualname} need defaults"


PROPERTIES = [
    (
        "binaryview",
        "BinaryView",
        ["view", "arch", "start", "end", "endianness", "address_size", "functions", "segments", "sections", "session_data", "file"],
    ),
    (
        "function",
        "Function",
        ["name", "view", "arch", "start", "mlil", "hlil", "llil", "mlil_if_available", "hlil_if_available", "llil_if_available"],
    ),
    ("basicblock", "BasicBlock", ["arch", "function", "start", "end"]),
    ("highlevelil", "HighLevelILFunction", ["root"]),
    ("highlevelil", "HighLevelILInstruction", ["tokens", "lines", "address"]),
    ("mediumlevelil", "MediumLevelILInstruction", ["tokens", "address"]),
    ("variable", "Variable", ["name"]),
    ("variable", "CoreVariable", ["source_type"]),
]


@pytest.mark.parametrize("module, cls, names", PROPERTIES, ids=[f"{m}.{c}" for m, c, _ in PROPERTIES])
def test_used_properties_exist_in_the_real_api(module, cls, names):
    body = _definition(module, cls).body  # type: ignore[attr-defined]
    properties = {node.name for node in body if _is_property(node)}
    assert not sorted(set(names) - properties), f"{cls} lacks properties {sorted(set(names) - properties)}"


def _class_attributes(module: str, cls: str) -> list[str]:
    body = _definition(module, cls).body  # type: ignore[attr-defined]
    names = []
    for node in body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, ast.Assign):
            names.extend(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


def test_architecture_attributes_used_by_the_adapter_exist():
    assert {"name", "endianness", "address_size", "max_instr_length"} <= set(_class_attributes("architecture", "Architecture"))


def test_variable_identity_fields_exist():
    assert {"index", "storage"} <= set(_class_attributes("variable", "CoreVariable"))


DATACLASSES = [
    ("architecture", "InstructionTextToken", fake.InstructionTextToken),
    ("function", "ILReferenceSource", fake.ILReferenceSource),
    ("function", "VariableReferenceSource", fake.VariableReferenceSource),
    ("binaryview", "ReferenceSource", fake.ReferenceSource),
    ("types", "EnumerationMember", fake.EnumerationMember),
    ("variable", "ConstantReference", fake.ConstantReference),
]


@pytest.mark.parametrize("module, cls, fake_class", DATACLASSES, ids=[c for _, c, _ in DATACLASSES])
def test_dataclass_fields_match(module, cls, fake_class):
    real = [name for name in _class_attributes(module, cls) if not name.startswith("_")]
    assert list(fake_class.__dataclass_fields__) == real


ENUMS = [
    "InstructionTextTokenType",
    "InstructionTextTokenContext",
    "IntegerDisplayType",
    "Endianness",
    "SymbolType",
    "HighlightStandardColor",
    "MessageBoxButtonSet",
    "MessageBoxIcon",
    "MessageBoxButtonResult",
    "SettingsScope",
    "TypeClass",
    "VariableSourceType",
    "FunctionGraphType",
]


def _literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values_match_the_real_api(name):
    node = _definition("enums", name)
    real = {
        target.id: _literal(statement.value)
        for statement in node.body  # type: ignore[attr-defined]
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    enum_class = getattr(fake, name)
    assert {key: member.value for key, member in enum_class.__members__.items()} == real


def _top_level_names() -> set[str]:
    """Names reachable as ``binaryninja.<name>`` in the real package."""
    names: set[str] = set()
    init = _module("__init__")
    star_modules = []
    for node in init.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            if node.names[0].name == "*":
                star_modules.append(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
    for module in star_modules:
        if not os.path.isfile(os.path.join(API, module + ".py")):  # type: ignore[arg-type]
            continue
        for node in _module(module).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return {name for name in names if not name.startswith("_")}


BN_MODULES = ("plugin.py", "bn_adapter.py", "ui_bridge.py")


def _bn_uses() -> list[tuple[str, ast.AST]]:
    """``bn.<name>`` attribute uses in the plugin modules, outermost attribute first."""
    uses = []
    for name in BN_MODULES:
        with open(os.path.join(ROOT, "quick_actions", name), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                uses.append((node.attr, node))
    return uses


def test_every_bn_name_used_by_the_plugin_exists():
    available = _top_level_names()
    used = {name for name, _ in _bn_uses()}
    assert used, "the plugin does not use the API at all?"
    assert not sorted(used - available), f"missing in the real API: {sorted(used - available)}"
    for name in used:
        assert hasattr(fake, name), f"the fake lacks {name}"


# bn.<callable> -> (real module, qualified name), or None when the call is an enum lookup.
_CALLS = {
    "log_info": ("log", "log_info"),
    "log_warn": ("log", "log_warn"),
    "log_error": ("log", "log_error"),
    "core_ui_enabled": ("__init__", "core_ui_enabled"),
    "show_message_box": ("interaction", "show_message_box"),
    "get_choice_input": ("interaction", "get_choice_input"),
    "get_text_line_input": ("interaction", "get_text_line_input"),
    "get_form_input": ("interaction", "get_form_input"),
    "TextLineField": ("interaction", "TextLineField.__init__"),
    "Variable.from_core_variable": ("variable", "Variable.from_core_variable"),
    "FunctionGraphType": None,
    "execute_on_main_thread_and_wait": ("mainthread", "execute_on_main_thread_and_wait"),
    "execute_on_main_thread": ("mainthread", "execute_on_main_thread"),
    "is_main_thread": ("mainthread", "is_main_thread"),
    "Settings": ("settings", "Settings.__init__"),
    "PluginCommand.register_for_address": ("plugin", "PluginCommand.register_for_address"),
    "Type.enumeration": ("types", "Type.enumeration"),
    "InstructionTextTokenType": None,
    "IntegerDisplayType": None,
    "Endianness": None,
    "TypeClass": None,
}


def _call_name(call: ast.Call) -> Optional[str]:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "bn":
        return func.attr
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Attribute)
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "bn"
    ):
        return f"{func.value.attr}.{func.attr}"
    return None


def test_plugin_call_sites_fit_the_real_signatures():
    seen = set()
    for name in BN_MODULES:
        with open(os.path.join(ROOT, "quick_actions", name), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = _call_name(node)
            if called is None:
                continue
            assert called in _CALLS, f"bn.{called} is called but not checked against the real API"
            seen.add(called)
            target = _CALLS[called]
            if target is None:
                continue
            real = _real_parameters(*target)
            assert len(node.args) <= len(real), f"bn.{called} gets {len(node.args)} positional arguments, the API takes {real}"
            for keyword in node.keywords:
                assert keyword.arg in real, f"bn.{called} has no parameter {keyword.arg!r}"
    assert {"PluginCommand.register_for_address", "Settings", "get_form_input", "TextLineField", "Type.enumeration"} <= seen


def test_get_text_line_input_returns_undecoded_bytes():
    """Why the plugin decodes the answer: the real function returns ``c_char_p.value``."""
    func = _definition("interaction", "get_text_line_input")
    assert not [n for n in ast.walk(func) if isinstance(n, ast.Attribute) and n.attr == "decode"]


def test_get_choice_input_encodes_choices_with_charmap():
    """Why the plugin makes its labels Latin-1 safe."""
    func = _definition("interaction", "get_choice_input")
    constants = {n.value for n in ast.walk(func) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "charmap" in constants


def test_set_int_display_type_takes_an_enumeration_type_id():
    assert _real_parameters("function", "Function.set_int_display_type") == [
        "instr_addr",
        "value",
        "operand",
        "display_type",
        "arch",
        "enum_display_typeid",
    ]


def test_text_line_field_results_come_back_from_the_core_struct():
    """Why the plugin decodes ``TextLineField.result`` when it is bytes."""
    func = _definition("interaction", "TextLineField._get_result")
    assert isinstance(func, ast.FunctionDef)
    assert "stringResult" in ast.unparse(func)


def test_variable_from_core_variable_takes_the_function_first():
    assert _real_parameters("variable", "Variable.from_core_variable") == ["func", "var"]


# ----------------------------------------------------------------- binaryninjaui

UI_NAMES = [
    "UIContext",
    "activeContext",
    "contentActionHandler",
    "actionContext",
    "getCurrentViewFrame",
    "getViewLocation",
    "getILViewType",
    "getInstrIndex",
    "setOffset",
    "setInstrIndex",
    "navigateToViewLocation",
    "mainWindow",
    "binaryView",
    "localVarValid",
    "localVar",
]
"""Names ui_bridge.py uses from binaryninjaui (statusBar and showMessage are Qt methods)."""


def _ui_binary() -> Optional[str]:
    assert API is not None
    folder = os.path.join(os.path.dirname(API), "binaryninjaui")
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if name.startswith("binaryninjaui") and name.endswith((".pyd", ".so")):
            return os.path.join(folder, name)
    return None


def test_ui_names_used_by_the_bridge_exist_in_binaryninjaui():
    path = _ui_binary()
    if path is None:
        pytest.skip("binaryninjaui is not installed next to the API sources")
    with open(path, "rb") as handle:
        data = handle.read()
    missing = [name for name in UI_NAMES if name.encode() not in data]
    assert not missing, f"binaryninjaui lacks {missing}"


def test_ui_names_are_the_ones_the_bridge_uses():
    import binaryninjaui as fake_ui

    with open(os.path.join(ROOT, "quick_actions", "ui_bridge.py"), encoding="utf-8") as handle:
        source = handle.read()
    for name in UI_NAMES:
        assert name in source, name
    context = fake_ui.show(object(), 0)
    for name in ("activeContext", "contentActionHandler", "getCurrentViewFrame", "mainWindow"):
        assert hasattr(context, name), name
