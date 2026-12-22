"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "quick_actions")


def _python_files(base: str) -> list[str]:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, name) for name in ("bn_adapter.py", "plugin.py", "ui_bridge.py")}
UI_FILES = {os.path.join(PACKAGE, "ui_bridge.py")}
"""The only module that may import binaryninjaui, and only inside a function (never at import time)."""


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list[tuple[int, str, list[str]]]:
    """``(level, module, imported names)`` of every import statement."""
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_the_required_layout_exists():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {
        "__init__.py",
        "quick_actions/__init__.py",
        "quick_actions/bn_adapter.py",
        "quick_actions/plugin.py",
        "quick_actions/core/__init__.py",
        "quick_actions/core/display_cycle.py",
        "quick_actions/core/immediate.py",
        "quick_actions/core/var_nav.py",
        "quick_actions/core/bool_enum.py",
        "quick_actions/core/reader.py",
        "quick_actions/core/errors.py",
        "quick_actions/core/expression.py",
        "quick_actions/core/bitfield.py",
        "quick_actions/ui_bridge.py",
    } <= names
    tests = {_rel(path) for path in TEST_FILES}
    assert {
        "tests/conftest.py",
        "tests/fake_binaryninja/binaryninja/__init__.py",
        "tests/test_adapter.py",
        "tests/test_manifest.py",
        "tests/test_registration.py",
    } <= tests
    assert any(name.startswith("tests/test_core_") for name in tests)


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports the non-stdlib module {module}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_never_mentions_binaryninja(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "import binaryninja" not in source and "from binaryninja" not in source


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "quick_actions", f"{_rel(path)} imports its own package absolutely"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        elif top == "binaryninjaui":
            assert path in UI_FILES, f"{_rel(path)} must not import binaryninjaui"
        else:
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


@pytest.mark.parametrize("path", sorted(UI_FILES), ids=_rel)
def test_binaryninjaui_is_imported_lazily(path):
    """Headless Binary Ninja raises on ``import binaryninjaui``: it may only happen inside a function."""
    tree = _tree(path)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for _, module, _ in _imports(node):
            assert module.split(".")[0] != "binaryninjaui", f"{_rel(path)} imports binaryninjaui at module level"
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert any(module == "binaryninjaui" for function in functions for _, module, _ in _imports(function))


def test_package_name_is_never_hardcoded():
    for path in PACKAGE_FILES:
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                assert "quick_actions" not in stripped or stripped.startswith("from .quick_actions"), (
                    f"{_rel(path)}: {stripped}"
                )


def test_entry_point_has_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1
    assert first.module == "quick_actions.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {
    "subprocess",
    "socket",
    "ssl",
    "urllib",
    "http",
    "ftplib",
    "smtplib",
    "telnetlib",
    "requests",
    "pickle",
    "marshal",
    "shelve",
    "ctypes",
    "multiprocessing",
    "webbrowser",
    "asyncio",
}
DANGEROUS_OS = {"system", "popen", "startfile", "fork", "forkpty", "remove", "unlink"}
DANGEROUS_OS_PREFIXES = ("spawn", "exec", "posix_spawn")
"""Every ``os.spawn*``, ``os.exec*`` and ``os.posix_spawn*`` function."""


def _dangerous_os_name(name: str) -> bool:
    return name in DANGEROUS_OS or name.startswith(DANGEROUS_OS_PREFIXES)


def _dangerous_os_uses(tree: ast.AST) -> list[str]:
    """Every ``os.<name>(...)`` call and ``from os import <name>`` of a forbidden ``os`` function."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "os":
                if _dangerous_os_name(func.attr):
                    found.append(f"{node.lineno}: os.{func.attr}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
            for alias in node.names:
                if _dangerous_os_name(alias.name):
                    found.append(f"{node.lineno}: from os import {alias.name}")
    return found


def test_the_os_check_finds_every_forbidden_use():
    snippet = "import os\nfrom os import execvp, path\nos.spawnvpe(0, 'x', [], {})\nos.posix_spawnp('x', [], {})\nos.forkpty()\n"
    assert _dangerous_os_uses(ast.parse(snippet)) == [
        "2: from os import execvp",
        "3: os.spawnvpe",
        "4: os.posix_spawnp",
        "5: os.forkpty",
    ]
    assert _dangerous_os_uses(ast.parse("import os\nos.path.join('a', 'b')\nos.getcwd()\n")) == []


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_network_or_telemetry(path):
    tree = _tree(path)
    for level, module, _ in _imports(tree):
        assert level or module.split(".")[0] not in DANGEROUS_MODULES, f"{_rel(path)} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in DANGEROUS_CALLS, f"{_rel(path)}:{node.lineno} calls {func.id}"
    assert _dangerous_os_uses(tree) == [], f"{_rel(path)} uses forbidden os functions"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_module_level_mutable_state(path):
    """Module-level names in the core are bound once to immutable values (or functions/classes)."""
    tree = _tree(path)
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
            f"{_rel(path)}:{node.lineno} binds a mutable container at module level"
        )
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray", "defaultdict"}, f"{_rel(path)}:{node.lineno}"
        for target in targets:
            assert isinstance(target, ast.Name), f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global, ast.Nonlocal)), f"{_rel(path)}:{node.lineno} uses global state"


PACKAGE_PREFIX = "quick_actions."
METADATA_CALLS = {"store_metadata", "query_metadata", "remove_metadata"}


def test_settings_and_state_keys_use_the_package_name():
    """Settings live in the group ``quick_actions`` under ``quick_actions.<setting>``; every
    view key (persisted metadata or session data) starts with ``quick_actions.`` too."""
    from quick_actions import plugin

    assert plugin.SETTINGS_GROUP == PACKAGE_PREFIX[:-1]
    for key, _ in plugin.SETTINGS:
        assert key.startswith(PACKAGE_PREFIX) and key.count(".") == 1, key
    found = 0
    for path in PACKAGE_FILES:
        tree = _tree(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.endswith("_KEY") for t in node.targets):
                assert isinstance(node.value, ast.Constant) and str(node.value.value).startswith(PACKAGE_PREFIX), (
                    f"{_rel(path)}:{node.lineno}"
                )
                found += 1
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in METADATA_CALLS:
                key = node.args[0] if node.args else None
                assert not isinstance(key, ast.Constant) or str(key.value).startswith(PACKAGE_PREFIX), (
                    f"{_rel(path)}:{node.lineno}"
                )
    assert found >= 4


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_the_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        ast.parse(handle.read(), filename=path, feature_version=(3, 10))


NEWER_NAMES = {
    ("typing", "Self"),
    ("typing", "override"),
    ("typing", "Never"),
    ("typing", "LiteralString"),
    ("typing", "assert_never"),
    ("typing", "reveal_type"),
    ("typing", "TypeVarTuple"),
    ("typing", "Unpack"),
    ("typing", "TypeAliasType"),
    ("datetime", "UTC"),
    ("itertools", "batched"),
    ("enum", "StrEnum"),
    ("contextlib", "chdir"),
    ("hashlib", "file_digest"),
    ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_postpone_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__" and any(a.name == "annotations" for a in node.names)
        for node in tree.body
    ), f"{_rel(path)} lacks 'from __future__ import annotations'"


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))


_CLOCKS = {"perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "process_time", "process_time_ns", "time", "time_ns"}


def _ungated_clock_asserts(tree: ast.AST) -> list[int]:
    """Lines of asserts that read a clock outside an ``if os.environ.get("QUICK_ACTIONS_PERF")`` block."""
    found: list[int] = []

    def reads_clock(node: ast.AST) -> bool:
        return any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "time"
            and sub.func.attr in _CLOCKS
            for sub in ast.walk(node)
        )

    def visit(node: ast.AST, gated: bool) -> None:
        if isinstance(node, ast.Assert) and not gated and reads_clock(node):
            found.append(node.lineno)
        if isinstance(node, ast.If) and "QUICK_ACTIONS_PERF" in ast.unparse(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, gated)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, gated)

    visit(tree, False)
    return found


def test_the_clock_check_finds_every_ungated_budget():
    snippet = (
        "import os, time\n"
        "start = time.perf_counter()\n"
        "assert time.perf_counter() - start < 5\n"
        "if os.environ.get('QUICK_ACTIONS_PERF'):\n"
        "    assert time.perf_counter() - start < 5\n"
        "else:\n"
        "    assert time.monotonic() < 9\n"
        "if os.environ.get('OTHER'):\n"
        "    assert time.process_time() < 1\n"
        "assert start > 0\n"
    )
    assert _ungated_clock_asserts(ast.parse(snippet)) == [3, 7, 9]


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_elapsed_time_assert_runs_in_the_default_suite(path):
    # Shared CI runners under coverage are several times slower than a dev box: a clock
    # budget may only be checked when QUICK_ACTIONS_PERF is set.
    assert _ungated_clock_asserts(_tree(path)) == [], _rel(path)
