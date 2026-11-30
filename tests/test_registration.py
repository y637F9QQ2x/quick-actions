"""The plugin entry point must work under whatever folder name Binary Ninja chooses."""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest
from qa_testkit import MOV_EAX, make_program

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = [
    "Quick Actions\\Cycle Constant Display Forward",
    "Quick Actions\\Cycle Constant Display Backward",
    "Quick Actions\\Display Constant as BOOL",
    "Quick Actions\\Reset Constant Display",
    "Quick Actions\\Choose Constant...",
    "Quick Actions\\Edit Constant...",
    "Quick Actions\\Next Variable Use",
    "Quick Actions\\Previous Variable Use",
    "Quick Actions\\Choose Variable to Follow...",
]


def _load_root(name: str):
    """Import the repository root as a package called ``name``, like Binary Ninja does."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package_name():
    name = "installed_" + uuid.uuid4().hex[:12]
    yield name
    for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        del sys.modules[key]


def _plugin(package_name: str):
    return sys.modules[f"{package_name}.quick_actions.plugin"]


def test_registers_under_a_random_package_name(package_name):
    _load_root(package_name)
    assert bn.PluginCommand.names() == EXPECTED
    assert {entry["kind"] for entry in bn.PluginCommand.registered} == {"address"}
    assert _plugin(package_name)._REGISTERED is True
    assert bn.Settings.groups == {"quick_actions": "Quick Actions"}
    assert len(bn.Settings.schema) == 5
    assert not bn.logs("warn") and not bn.logs("error")
    # Everything really lives under the random name: nothing was hardcoded.
    for module in ("quick_actions", "quick_actions.plugin", "quick_actions.bn_adapter", "quick_actions.core.immediate"):
        assert f"{package_name}.{module}" in sys.modules


def test_a_second_register_call_is_a_no_op(package_name):
    _load_root(package_name)
    plugin = _plugin(package_name)
    registered = list(bn.PluginCommand.registered)
    schema = dict(bn.Settings.schema)
    assert plugin.register() is False
    assert plugin.register() is False
    assert bn.PluginCommand.registered == registered
    assert bn.Settings.schema == schema


def test_two_installations_register_independently(package_name):
    _load_root(package_name)
    other = package_name + "_copy"
    try:
        _load_root(other)
        assert bn.PluginCommand.names() == EXPECTED * 2
    finally:
        for key in [key for key in sys.modules if key == other or key.startswith(other + ".")]:
            del sys.modules[key]


def test_a_missing_binaryninja_module_is_tolerated(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    _load_root(package_name)  # the ImportError is swallowed by the entry point
    assert bn.PluginCommand.registered == []
    assert f"{package_name}.quick_actions.plugin" not in sys.modules


def test_import_errors_inside_the_plugin_are_not_hidden(package_name, monkeypatch):
    # Inside Binary Ninja a broken plugin module must reach the log, not silently drop every command.
    monkeypatch.setitem(sys.modules, f"{package_name}.quick_actions.core.literals", None)
    with pytest.raises(ImportError, match="core.literals"):
        _load_root(package_name)
    assert bn.PluginCommand.registered == []


def test_the_entry_point_imported_as_a_plain_module_is_silent():
    # A tool such as pytest or a linter may import __init__.py on its own, as a module without
    # a parent package, where the relative import cannot work.
    spec = importlib.util.spec_from_file_location("__init__", os.path.join(ROOT, "__init__.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_registered_commands_work_end_to_end(package_name):
    _load_root(package_name)
    program = make_program()
    edit = bn.PluginCommand.find("Quick Actions\\Edit Constant...")
    assert edit["is_valid"](program.bv, MOV_EAX) is True
    bn.queue_answers("get_form_input", "0x1234")
    edit["action"](program.bv, MOV_EAX)
    assert program.read(MOV_EAX, 5) == bytes.fromhex("b834120000")
    cycle = bn.PluginCommand.find("Quick Actions\\Cycle Constant Display Forward")
    cycle["action"](program.bv, MOV_EAX)
    assert program.func.display_calls[-1][3] == bn.IntegerDisplayType.SignedDecimalDisplayType


def test_registered_callbacks_never_raise(package_name):
    _load_root(package_name)
    broken = object()
    for entry in bn.PluginCommand.registered:
        assert hasattr(entry["action"], "__wrapped__"), entry["name"]
        assert entry["is_valid"](broken, 0) is False
        entry["action"](broken, 0)  # a broken view is reported, never raised
    assert len(bn.logs("warn")) == len(EXPECTED)
    titles = {box["title"] for box in bn.message_boxes}
    assert titles == {
        "Quick Actions: Choose Constant",
        "Quick Actions: Edit Constant",
        "Quick Actions: Choose Variable to Follow",
    }
