"""plugin.json and the repository files must satisfy the Binary Ninja extension rules."""

from __future__ import annotations

import json
import os
import re

import pytest

from quick_actions import __version__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binja", "plugin", "extension")
PLATFORMS = ["Darwin", "Linux", "Windows"]


@pytest.fixture(scope="module")
def manifest() -> dict:
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, f"missing key {key}"
        value = manifest[key]
        assert isinstance(value, kind) and not isinstance(value, bool), f"{key} has type {type(value).__name__}"
    assert set(manifest) == set(REQUIRED), "unexpected keys in plugin.json"


def test_metadata_version(manifest):
    assert manifest["pluginmetadataversion"] == 2


def test_api(manifest):
    assert manifest["api"] == ["python3"]


def test_types(manifest):
    types = manifest["type"]
    assert types and set(types) <= ALLOWED_TYPES
    assert len(types) == len(set(types)) and all(isinstance(item, str) for item in types)
    assert types == ["helper"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.fullmatch(version)
    assert version == "1.0.5" == __version__


def test_name(manifest):
    name = manifest["name"]
    assert name == "Quick Actions"
    assert 0 < len(name) <= 64 and name.strip() == name
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in name.lower(), f"the name must not contain {word!r}"


def test_descriptions(manifest):
    description = manifest["description"]
    assert description == "Cycle constant displays, edit constants, step through variable uses"
    assert 0 < len(description) <= 80 and "\n" not in description


def test_the_long_description_explains_use_and_key_bindings(manifest):
    long = manifest["longdescription"]
    # 100+ characters: the Extension Manager shows this text instead of the README,
    # whose relative LICENSE link would not resolve there.
    assert len(long) >= 100
    lines = long.splitlines()
    assert "## Features" in lines and "## Usage" in lines
    assert lines.index("## Features") < lines.index("## Usage")
    assert "No keys are bound by default" in long and "Edit > Keybindings" in long
    for phrase in (
        "Cycle Constant Display Forward / Backward",
        "Display Constant as BOOL",
        "Reset Constant Display",
        "Choose Constant...",
        "Edit Constant...",
        "Next / Previous Variable Use",
        "Choose Variable to Follow...",
        "QA_BOOL",
        "status bar",
    ):
        assert phrase in long, phrase
    from quick_actions import plugin

    assert len(plugin.command_table()) == 9  # every command is described above


INSTALL_INSTRUCTION = "Install via the Extension Manager (Plugins > Manage Extensions)."


def test_platforms_and_install_instructions(manifest):
    assert manifest["platforms"] == PLATFORMS
    instructions = manifest["installinstructions"]
    assert sorted(instructions) == PLATFORMS
    assert all(isinstance(text, str) and text.strip() for text in instructions.values())
    assert all(text == INSTALL_INSTRUCTION for text in instructions.values())


def test_author_dependencies_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    minimum = manifest["minimumbinaryninjaversion"]
    assert minimum == 10601 and not isinstance(minimum, bool)
    assert not os.path.exists(os.path.join(ROOT, "requirements.txt"))


def test_license_matches_the_license_file(manifest):
    assert set(manifest["license"]) == {"name", "text"}
    assert manifest["license"]["name"] == "MIT"
    on_disk = _read("LICENSE").replace("\r\n", "\n")
    assert manifest["license"]["text"].replace("\r\n", "\n") == on_disk
    assert on_disk.startswith("MIT License\n\nCopyright (c) 2026 Kazuma Matsumoto\n\nPermission is hereby granted")
    assert on_disk.rstrip().endswith("OTHER DEALINGS IN THE\nSOFTWARE.")


def test_license_text_is_byte_identical_to_the_license_file(manifest):
    with open(os.path.join(ROOT, "LICENSE"), "rb") as handle:
        raw = handle.read()
    assert b"\r" not in raw
    assert raw == manifest["license"]["text"].encode("utf-8")


def test_manifest_file_encoding():
    raw = _read("plugin.json")
    assert not raw.startswith("\ufeff") and raw.endswith("\n")
    json.loads(raw)


def test_repository_layout():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", ".gitignore", "pyproject.toml"):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", "core/__init__.py"):
        assert os.path.isfile(os.path.join(ROOT, "quick_actions", name)), name


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text


def test_gitattributes_forces_lf():
    assert _read(".gitattributes").split("\n")[0] == "* text=auto eol=lf"


def test_coverage_configuration():
    text = _read("pyproject.toml")
    assert text.startswith("# Quick Actions is a Binary Ninja plugin, not an installable Python distribution.\n")
    for line in (
        "[tool.coverage.run]",
        'source = ["quick_actions"]',
        "branch = true",
        "[tool.coverage.report]",
        'include = ["quick_actions/core/*"]',
        "fail_under = 90",
        "show_missing = true",
    ):
        assert line in text.splitlines(), line


def test_ci_runs_the_full_matrix_with_coverage():
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    for needle in (
        "os: [ubuntu-latest, windows-latest]",
        'python-version: ["3.10", "3.11", "3.12", "3.13"]',
        "fail-fast: false",
        'python -m pip install pytest "coverage[toml]"',
        "python -m coverage run -m pytest tests/ -v",
        "python -m coverage report",
    ):
        assert needle in ci, needle
    assert "macos" not in ci.lower()
    release = _read(os.path.join(".github", "workflows", "release.yml"))
    assert "Vector35/plugin_actions@v1" in release


def test_readme_mentions_every_command_and_setting():
    readme = _read("README.md")
    from quick_actions import plugin

    for name, *_ in plugin.command_table():
        command = name.split("\\", 1)[1]
        assert command in readme, name
        assert f"Plugins > Quick Actions > {command}" in readme, name
    for key, properties in plugin.SETTINGS:
        assert key in readme and properties["title"] in readme, key
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        assert target.startswith("https://"), target
    for section in ("## Installation", "## Limitations"):
        assert section in readme.splitlines(), section
    assert "python -m coverage run -m pytest tests/ -v" in readme
    assert "--cov=" not in readme


AI_PHRASES = ("clau" + "de", "anthro" + "pic", "generated " + "with", "co-authored" + "-by")
"""Spelled in pieces so that this file does not contain them."""
BYLINES = ("by kazuma", "author:", "created by")


def test_readme_has_no_ai_phrases_or_byline():
    lowered = _read("README.md").lower()
    for phrase in AI_PHRASES + BYLINES:
        assert phrase not in lowered, phrase


def test_readme_ends_with_the_license_line_and_names_no_author():
    readme = _read("README.md")
    assert readme.rstrip("\n").endswith("\n\nMIT, see [LICENSE](LICENSE).")
    assert "kazuma" not in readme.lower()


def _section(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


PRIOR_ART = (
    "Vector 35",
    "Hex-Rays",
    "IDA Pro",
    "Ghidra",
    "github.com/NationalSecurityAgency/ghidra",
    "Apache-2.0",
    "github.com/keystone-engine/keypatch",
    "Nguyen Anh Quynh",
    "Thanh Nguyen",
    "GPL-2.0",
    "github.com/lwerdna/keypatch_binja",
    "The Unlicense",
    # Binary Ninja's own features that overlap the commands, and the IDA/Ghidra ones.
    "Display as",
    "Enum Dialog",
    "Variable References",
    "Assemble...",
    "Edit Current Line",
    "Alt-Up",
    "Patch Instruction",
)
BOASTS = ("first", "best", "better", "faster", "superior", "unique", "the only")


def test_readme_credits_the_prior_art_humbly():
    readme = _read("README.md")
    lines = readme.splitlines()
    assert lines.index("## Prior art") < lines.index("## Development")
    flat = " ".join(_section(readme, "## Prior art").split())
    for credit in PRIOR_ART:
        assert credit in flat, credit
    assert "No code from these projects is used; this implementation follows the public documentation" in flat
    assert "not affiliated with or endorsed by" in flat
    lowered = flat.lower()
    for word in BOASTS:
        assert not re.search(rf"\b{word}\b", lowered), word


def test_readme_credits_the_third_party_material_in_the_repository():
    section = " ".join(_section(_read("README.md"), "## License").split())
    assert "github.com/Vector35/binaryninja-api" in section and "MIT license" in section
    assert "copies no code from that repository" in section
    # release.yml is Vector35/sample_plugin's workflow, copied verbatim (MIT).
    assert "`.github/workflows/release.yml`" in section and "github.com/Vector35/sample_plugin" in section
