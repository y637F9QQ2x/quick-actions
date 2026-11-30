"""Test configuration: the fake ``binaryninja`` package must win over any real one."""

from __future__ import annotations

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
FAKE_DIR = os.path.join(TESTS_DIR, "fake_binaryninja")

# This runs before any test module imports the plugin: the fake goes first on sys.path
# and every real binaryninja module that may already be loaded is forgotten.
for _path in (TESTS_DIR, REPO_ROOT, FAKE_DIR):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
for _name in [name for name in sys.modules if name.split(".")[0] in ("binaryninja", "binaryninjaui")]:
    del sys.modules[_name]

import binaryninja  # noqa: E402  (the fake, by construction)
import binaryninjaui  # noqa: E402
import pytest  # noqa: E402

assert getattr(binaryninja, "FAKE", False), "the real binaryninja module was imported"
assert getattr(binaryninjaui, "FAKE", False), "the real binaryninjaui module was imported"

from qa_testkit import Program, make_program  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_fake_api():
    """Every test starts with an empty fake API state."""
    binaryninja.reset()
    binaryninjaui.reset()
    yield
    binaryninja.reset()
    binaryninjaui.reset()


@pytest.fixture
def ui():
    return binaryninjaui


@pytest.fixture
def bn():
    return binaryninja


@pytest.fixture
def x64() -> Program:
    """The x86-64 program of ``qa_testkit`` as one function."""
    return make_program()
