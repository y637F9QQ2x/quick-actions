"""The FALSE/TRUE enumeration."""

from __future__ import annotations

import pytest

from quick_actions.core.bool_enum import (
    BOOL_ENUM,
    BOOL_ENUM_TYPE_NAME,
    BOOL_ENUM_WIDTH,
    apply_bool_display,
    bool_members,
    bool_name,
    is_bool_value,
    matches_bool_enum,
)


def test_bool_enum_maps_false_and_true_to_0_and_1():
    assert BOOL_ENUM == {"FALSE": 0, "TRUE": 1}
    assert BOOL_ENUM["FALSE"] == 0 and BOOL_ENUM["TRUE"] == 1
    assert dict(BOOL_ENUM) == {"FALSE": 0, "TRUE": 1}


def test_bool_enum_is_read_only():
    with pytest.raises(TypeError):
        BOOL_ENUM["MAYBE"] = 2  # type: ignore[index]
    assert BOOL_ENUM == {"FALSE": 0, "TRUE": 1}


def test_members_are_ordered_by_value():
    assert bool_members() == (("FALSE", 0), ("TRUE", 1))


def test_type_name_avoids_the_windows_bool_typedef():
    assert BOOL_ENUM_TYPE_NAME == "QA_BOOL"
    assert BOOL_ENUM_TYPE_NAME != "BOOL"
    assert BOOL_ENUM_WIDTH == 4


@pytest.mark.parametrize("value, expected", [(0, "FALSE"), (1, "TRUE"), (False, "FALSE"), (True, "TRUE")])
def test_apply_bool_display_names_members(value, expected):
    assert apply_bool_display(value) == expected


@pytest.mark.parametrize("value, expected", [(2, "0x2"), (-1, "-0x1"), (0x100, "0x100"), (2**64 - 1, "0xffffffffffffffff")])
def test_apply_bool_display_keeps_other_values_numeric(value, expected):
    assert apply_bool_display(value) == expected


@pytest.mark.parametrize("value", ["1", None, 1.0, b"\x01"])
def test_apply_bool_display_rejects_non_integers(value):
    with pytest.raises(TypeError):
        apply_bool_display(value)
    with pytest.raises(TypeError):
        bool_name(value)


def test_bool_name():
    assert bool_name(0) == "FALSE"
    assert bool_name(1) == "TRUE"
    assert bool_name(2) is None
    assert bool_name(-1) is None


@pytest.mark.parametrize(
    "value, expected",
    [(0, True), (1, True), (True, True), (False, True), (2, False), (-1, False), (0x100000001, False)]
    + [("1", False), (None, False), (1.0, False)],
)
def test_is_bool_value(value, expected):
    assert is_bool_value(value) is expected


@pytest.mark.parametrize(
    "members",
    [
        [("FALSE", 0), ("TRUE", 1)],
        [("TRUE", 1), ("FALSE", 0)],
        (("FALSE", 0), ("TRUE", 1)),
        iter([("FALSE", 0), ("TRUE", 1)]),
    ],
)
def test_matches_bool_enum(members):
    assert matches_bool_enum(members) is True


@pytest.mark.parametrize(
    "members",
    [
        [],
        [("FALSE", 0)],
        [("FALSE", 0), ("TRUE", 1), ("MAYBE", 2)],
        [("FALSE", 0), ("FALSE", 0)],
        [("FALSE", 1), ("TRUE", 0)],
        [("false", 0), ("true", 1)],
        [("FALSE", 0), ("TRUE", True)],
        [("FALSE", 0), ("TRUE", "1")],
        [("FALSE", 0), ("TRUE", None)],
        [(None, 0), ("TRUE", 1)],
        [("FALSE", 0), "TRUE"],
        [("FALSE", 0, 1), ("TRUE", 1)],
        None,
        5,
    ],
)
def test_matches_bool_enum_rejects_everything_else(members):
    assert matches_bool_enum(members) is False


def test_matches_bool_enum_reads_at_most_three_entries():
    def endless():
        while True:
            yield ("FALSE", 0)

    assert matches_bool_enum(endless()) is False
