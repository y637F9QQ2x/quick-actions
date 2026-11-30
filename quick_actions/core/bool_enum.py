"""The FALSE/TRUE enumeration used to show the constants 0 and 1 as booleans."""

from __future__ import annotations

from itertools import islice
from types import MappingProxyType
from typing import Iterable, Mapping, Optional

__all__ = (
    "BOOL_ENUM",
    "BOOL_ENUM_TYPE_NAME",
    "BOOL_ENUM_WIDTH",
    "apply_bool_display",
    "bool_members",
    "bool_name",
    "is_bool_value",
    "matches_bool_enum",
)

BOOL_ENUM: Mapping[str, int] = MappingProxyType({"FALSE": 0, "TRUE": 1})
"""Member names and values.  Read-only, and equal to ``{"FALSE": 0, "TRUE": 1}``."""

BOOL_ENUM_TYPE_NAME = "QA_BOOL"
"""Name of the enumeration type the plugin defines in a view.

It is not ``BOOL`` because platform type libraries already define ``BOOL`` as an
integer typedef.
"""

BOOL_ENUM_WIDTH = 4
"""Width in bytes of the enumeration type (the size of a C ``int``)."""

_NAMES: Mapping[int, str] = MappingProxyType({value: name for name, value in BOOL_ENUM.items()})


def _require_int(value: object) -> int:
    if not isinstance(value, int):
        raise TypeError(f"value must be an int, not {type(value).__name__}")
    return int(value)


def bool_members() -> tuple[tuple[str, int], ...]:
    """``(("FALSE", 0), ("TRUE", 1))``: the members ordered by value."""
    return tuple(sorted(BOOL_ENUM.items(), key=lambda item: item[1]))


def is_bool_value(value: object) -> bool:
    """True for 0 and 1 (and the Python bools); False for everything else."""
    return isinstance(value, int) and int(value) in _NAMES


def bool_name(value: int) -> Optional[str]:
    """``"FALSE"`` for 0, ``"TRUE"`` for 1, None for any other int."""
    return _NAMES.get(_require_int(value))


def apply_bool_display(value: int) -> str:
    """How ``value`` reads with the boolean enumeration applied.

    0 reads ``FALSE`` and 1 reads ``TRUE``.  Other values have no member and keep a
    hexadecimal rendering such as ``0x2`` or ``-0x1``.
    """
    number = _require_int(value)
    name = _NAMES.get(number)
    return name if name is not None else f"{number:#x}"


def matches_bool_enum(members: Iterable[tuple[str, int]]) -> bool:
    """True when ``members`` are exactly ``FALSE = 0`` and ``TRUE = 1``, in any order.

    Used to check that an existing type with :data:`BOOL_ENUM_TYPE_NAME` is the one the
    plugin defines.  At most three entries are read, so huge inputs are cheap.
    """
    try:
        pairs = [(name, value) for name, value in islice(members, len(BOOL_ENUM) + 1)]
    except (TypeError, ValueError):
        return False
    if len(pairs) != len(BOOL_ENUM):
        return False
    for name, value in pairs:
        if not isinstance(name, str) or isinstance(value, bool) or not isinstance(value, int):
            return False
    return dict(pairs) == dict(BOOL_ENUM)
