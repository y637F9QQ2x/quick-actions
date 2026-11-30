"""Exceptions raised on purpose by the Quick Actions core.

Every error that malformed input can trigger derives from :class:`QuickActionsError`.
The concrete classes also derive from :class:`ValueError`, so callers that only know
the standard library can still catch them.
"""

from __future__ import annotations

__all__ = (
    "EncodingError",
    "ParseError",
    "QuickActionsError",
    "UnsupportedArchitectureError",
)


class QuickActionsError(Exception):
    """Base class of every error the core raises on purpose."""


class ParseError(QuickActionsError, ValueError):
    """Malformed, truncated or oversized input: text literals, byte buffers, token streams."""


class EncodingError(QuickActionsError, ValueError):
    """A value cannot be encoded as requested (width, range, byte order or padding)."""


class UnsupportedArchitectureError(EncodingError):
    """No NOP encoding is known for the requested architecture."""
