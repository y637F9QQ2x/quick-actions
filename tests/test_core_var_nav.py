"""Stepping through variable uses: forward, backward, wrap-around and odd input."""

from __future__ import annotations

import pytest

from quick_actions.core.var_nav import (
    KEY_MAX,
    KEY_MIN,
    Step,
    Use,
    find_next_use,
    normalize_uses,
    order_uses,
    step_use,
    use_index,
    use_position,
)

USES = [0x401000, 0x401008, 0x401010, 0x401020]


@pytest.mark.parametrize(
    "current, expected",
    [
        (0x401000, 0x401008),
        (0x401008, 0x401010),
        (0x401010, 0x401020),
        (0x400FFF, 0x401000),  # before the first use
        (0x401004, 0x401008),  # between uses
    ],
)
def test_forward(current, expected):
    assert find_next_use(USES, current) == expected
    assert find_next_use(USES, current, True) == expected
    assert find_next_use(USES, current, forward=True) == expected


@pytest.mark.parametrize(
    "current, expected",
    [
        (0x401020, 0x401010),
        (0x401010, 0x401008),
        (0x401008, 0x401000),
        (0x401021, 0x401020),  # after the last use
        (0x40100C, 0x401008),  # between uses
    ],
)
def test_backward(current, expected):
    assert find_next_use(USES, current, False) == expected
    assert find_next_use(USES, current, forward=False) == expected


def test_forward_wraps_to_the_first_use():
    assert find_next_use(USES, 0x401020) == 0x401000
    assert find_next_use(USES, 0x402000) == 0x401000


def test_backward_wraps_to_the_last_use():
    assert find_next_use(USES, 0x401000, forward=False) == 0x401020
    assert find_next_use(USES, 0x400000, forward=False) == 0x401020


def test_without_wrap_the_ends_stop():
    assert find_next_use(USES, 0x401020, wrap=False) is None
    assert find_next_use(USES, 0x401000, forward=False, wrap=False) is None
    assert find_next_use(USES, 0x401008, wrap=False) == 0x401010
    assert find_next_use(USES, 0x401008, forward=False, wrap=False) == 0x401000


def test_a_full_round_trip_visits_every_use():
    for forward in (True, False):
        current = USES[0]
        seen = []
        for _ in USES:
            current = find_next_use(USES, current, forward)
            seen.append(current)
        assert current == USES[0]
        assert sorted(seen) == USES


def test_no_uses():
    assert find_next_use([], 0x401000) is None
    assert find_next_use([], 0x401000, forward=False) is None
    assert find_next_use((), 0, wrap=False) is None


def test_a_single_use():
    assert find_next_use([0x401000], 0x401000) is None
    assert find_next_use([0x401000], 0x401000, forward=False) is None
    assert find_next_use([0x401000], 0x400000) == 0x401000
    assert find_next_use([0x401000], 0x402000) == 0x401000
    assert find_next_use([0x401000], 0x402000, forward=False) == 0x401000
    assert find_next_use([0x401000], 0x402000, wrap=False) is None


def test_unsorted_and_duplicate_uses():
    messy = [0x401020, 0x401000, 0x401010, 0x401000, 0x401008, 0x401020]
    for current in USES:
        assert find_next_use(messy, current) == find_next_use(USES, current)
        assert find_next_use(messy, current, False) == find_next_use(USES, current, False)
    assert normalize_uses(messy) == USES


def test_generators_and_other_iterables():
    assert find_next_use((address for address in USES), 0x401000) == 0x401008
    assert find_next_use(set(USES), 0x401020) == 0x401000
    assert find_next_use(range(0, 100, 10), 15) == 20


def test_large_and_negative_addresses():
    huge = [0, 2**63, 2**64 - 1]
    assert find_next_use(huge, 2**63) == 2**64 - 1
    assert find_next_use(huge, 2**64 - 1) == 0
    assert find_next_use([-16, -8, 0], -8) == 0
    assert find_next_use([-16, -8, 0], -16, forward=False) == 0


@pytest.mark.parametrize("uses", [[1, "2"], [1, 2.0], [True], [None], "123", b"\x01", 5])
def test_bad_uses(uses):
    with pytest.raises(TypeError):
        find_next_use(uses, 1)


@pytest.mark.parametrize("current", ["1", 1.0, None, True])
def test_bad_current(current):
    with pytest.raises(TypeError):
        find_next_use([1, 2], current)


def test_use_index():
    assert use_index(USES, 0x401000) == 1
    assert use_index(USES, 0x401020) == 4
    assert use_index([0x401020, 0x401000, 0x401000], 0x401020) == 2
    assert use_index(USES, 0x401004) is None
    assert use_index([], 0) is None
    with pytest.raises(TypeError):
        use_index(USES, "0x401000")


# ------------------------------------------------------------- ordered uses

# x = x + 1 at 0x10 (two uses on one line), then 0x30, then 0x20: HLIL text order, not addresses.
TEXT = [Use((0, 1), 0x10, 5), Use((0, 3), 0x10, 6), Use((1, 0), 0x30, 7), Use((2, 0), 0x20, 8)]


def test_step_use_follows_the_keys_and_visits_uses_at_one_address_one_by_one():
    step = step_use(TEXT, (0, KEY_MIN))
    assert step == Step(TEXT[0], 1, 4, False)
    assert step_use(TEXT, TEXT[0].key).use == TEXT[1]
    assert step_use(TEXT, TEXT[1].key).use == TEXT[2]
    assert step_use(TEXT, TEXT[2].key).use.address == 0x20  # after 0x30 in the text
    assert step_use(TEXT, (0, KEY_MAX)).use == TEXT[2]


def test_step_use_wraps_and_says_so():
    assert step_use(TEXT, TEXT[3].key) == Step(TEXT[0], 1, 4, True)
    assert step_use(TEXT, TEXT[0].key, forward=False) == Step(TEXT[3], 4, 4, True)
    assert step_use(TEXT, TEXT[3].key, wrap=False) is None
    assert step_use(TEXT, TEXT[0].key, forward=False, wrap=False) is None
    assert step_use(TEXT, TEXT[2].key, forward=False) == Step(TEXT[1], 2, 4, False)


def test_step_use_with_one_or_no_uses():
    assert step_use([], (0,)) is None
    only = [Use((3, 0), 0x40)]
    assert step_use(only, (3, 0)) is None
    assert step_use(only, (3, 0), forward=False) is None
    assert step_use(only, (1, 0)) == Step(only[0], 1, 1, False)
    assert step_use(only, (5, 0)) == Step(only[0], 1, 1, True)


def test_order_uses_sorts_and_drops_repeated_keys():
    shuffled = [TEXT[2], TEXT[0], TEXT[3], TEXT[1], Use((0, 1), 0x99)]
    assert order_uses(shuffled) == TEXT
    assert use_position(shuffled, (1, 0)) == 3
    assert use_position(shuffled, (9, 9)) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"key": (), "address": 1},
        {"key": [1], "address": 1},
        {"key": (1, "2"), "address": 1},
        {"key": (True,), "address": 1},
        {"key": (1,), "address": "1"},
        {"key": (1,), "address": 1, "expr": None},
    ],
)
def test_use_validates_its_fields(bad):
    with pytest.raises(TypeError):
        Use(**bad)


def test_bad_ordered_input():
    with pytest.raises(TypeError):
        order_uses("abc")
    with pytest.raises(TypeError):
        order_uses([1, 2])
    with pytest.raises(TypeError):
        step_use(TEXT, 5)
    with pytest.raises(TypeError):
        step_use(TEXT, ())
    with pytest.raises(TypeError):
        use_position(TEXT, None)
