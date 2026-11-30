"""Stepping through the places where a variable is used.

:func:`find_next_use` steps through plain addresses.  :func:`step_use` steps through
:class:`Use` positions, which keep several uses at one address apart (``x = x + 1``)
and order them by a ``key`` the adapter derives from the IL text: the line and token
position in High Level IL, whose statement order follows the structured control flow
rather than addresses, or the instruction index in Medium Level IL.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = (
    "KEY_MAX",
    "KEY_MIN",
    "Step",
    "Use",
    "find_next_use",
    "normalize_uses",
    "order_uses",
    "step_use",
    "use_index",
    "use_position",
)

KEY_MIN = -(1 << 80)
"""A key component smaller than any real one (before every use on a line)."""

KEY_MAX = 1 << 80
"""A key component larger than any real one (after every use on a line)."""


def _require_address(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, not {type(value).__name__}")
    return value


def _require_key(key: object, what: str) -> tuple[int, ...]:
    if not isinstance(key, tuple) or not key:
        raise TypeError(f"{what} must be a non-empty tuple of ints")
    for part in key:
        _require_address(part, what)
    return key


@dataclass(frozen=True, order=True)
class Use:
    """One use of a variable: its position ``key`` in the text, its address and IL expression."""

    key: tuple[int, ...]
    address: int
    expr: int = -1

    def __post_init__(self) -> None:
        _require_key(self.key, "a use key")
        _require_address(self.address, "a use address")
        _require_address(self.expr, "a use expression")


@dataclass(frozen=True)
class Step:
    """The result of :func:`step_use`."""

    use: Use
    position: int
    """1-based position of ``use`` among the ordered uses."""
    total: int
    wrapped: bool
    """True when the step went past the last use to the first one (or the other way)."""


def normalize_uses(uses: Iterable[int]) -> list[int]:
    """The distinct addresses of ``uses`` in ascending order."""
    if isinstance(uses, (str, bytes, bytearray)):
        raise TypeError("uses must be an iterable of int addresses")
    return sorted({_require_address(address, "every use") for address in uses})


def find_next_use(uses: Iterable[int], current: int, forward: bool = True, *, wrap: bool = True) -> Optional[int]:
    """The use after ``current`` (before it when ``forward`` is false).

    ``uses`` should be sorted, but unsorted input and duplicates are handled too.
    ``current`` does not have to be one of the uses.  Past the last use the search wraps
    around to the first one (and backwards from the first to the last) unless ``wrap``
    is false.  Returns None when there is no use other than ``current`` to go to.
    """
    position = _require_address(current, "current")
    ordered = normalize_uses(uses)
    if forward:
        index = bisect_right(ordered, position)
        if index < len(ordered):
            return ordered[index]
        candidate = ordered[0] if wrap and ordered else None
    else:
        index = bisect_left(ordered, position)
        if index > 0:
            return ordered[index - 1]
        candidate = ordered[-1] if wrap and ordered else None
    return None if candidate == position else candidate


def use_index(uses: Iterable[int], address: int) -> Optional[int]:
    """1-based position of ``address`` among the distinct sorted ``uses``, or None."""
    position = _require_address(address, "address")
    ordered = normalize_uses(uses)
    index = bisect_left(ordered, position)
    if index < len(ordered) and ordered[index] == position:
        return index + 1
    return None


def order_uses(uses: Iterable[Use]) -> list[Use]:
    """``uses`` sorted by key, keeping the first of several uses with the same key."""
    if isinstance(uses, (str, bytes, bytearray)):
        raise TypeError("uses must be an iterable of Use objects")
    ordered: dict[tuple[int, ...], Use] = {}
    for use in uses:
        if not isinstance(use, Use):
            raise TypeError(f"every use must be a Use, not {type(use).__name__}")
        ordered.setdefault(use.key, use)
    return [ordered[key] for key in sorted(ordered)]


def use_position(uses: Iterable[Use], key: tuple[int, ...]) -> Optional[int]:
    """1-based position of the use with ``key`` among the ordered ``uses``, or None."""
    wanted = _require_key(key, "key")
    for index, use in enumerate(order_uses(uses), 1):
        if use.key == wanted:
            return index
    return None


def step_use(uses: Iterable[Use], current: tuple[int, ...], forward: bool = True, *, wrap: bool = True) -> Optional[Step]:
    """The use after the position ``current`` (before it when ``forward`` is false).

    ``current`` is a key like those of the uses; it does not have to be one of them
    (use :data:`KEY_MAX` or :data:`KEY_MIN` as its last part to stand after or before
    every use of a line).  Past the last use the step wraps around to the first one
    unless ``wrap`` is false.  Returns None when there is no other use to go to.
    """
    position = _require_key(current, "current")
    ordered = order_uses(uses)
    if not ordered:
        return None
    keys = [use.key for use in ordered]
    wrapped = False
    if forward:
        index = bisect_right(keys, position)
        if index == len(ordered):
            if not wrap:
                return None
            index, wrapped = 0, True
    else:
        index = bisect_left(keys, position) - 1
        if index < 0:
            if not wrap:
                return None
            index, wrapped = len(ordered) - 1, True
    if ordered[index].key == position:
        return None
    return Step(ordered[index], index + 1, len(ordered), wrapped)
