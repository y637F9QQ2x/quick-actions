"""Bounds-checked reading of byte buffers.

:class:`ByteReader` is how the core looks at raw bytes.  It works on an immutable
snapshot of the buffer, validates every offset, count and width before using it, and
reports every problem as :class:`~.errors.ParseError`: never ``IndexError`` or
``struct.error``.
"""

from __future__ import annotations

from .errors import ParseError

__all__ = ("BYTE_ORDERS", "INT_WIDTHS", "MAX_BUFFER_SIZE", "ByteReader", "check_byteorder")

BYTE_ORDERS = ("little", "big")
INT_WIDTHS = (1, 2, 4, 8)
MAX_BUFFER_SIZE = 1 << 20
"""Largest buffer a reader accepts (1 MiB); the plugin itself only reads single instructions."""


def check_byteorder(byteorder: object) -> str:
    """Return ``byteorder`` if it is ``"little"`` or ``"big"``, else raise :class:`ParseError`."""
    if not isinstance(byteorder, str) or byteorder not in BYTE_ORDERS:
        raise ParseError(f"byte order must be 'little' or 'big', not {byteorder!r}")
    return byteorder


def _check_count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParseError(f"{what} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ParseError(f"{what} must not be negative ({value})")
    return value


def _check_width(width: object) -> int:
    value = _check_count(width, "width")
    if value not in INT_WIDTHS:
        raise ParseError(f"integer width must be 1, 2, 4 or 8 bytes, not {value}")
    return value


class ByteReader:
    """A cursor over an immutable copy of a bytes-like buffer."""

    __slots__ = ("_data", "_pos")

    def __init__(self, data: bytes | bytearray | memoryview, offset: int = 0) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ParseError(f"expected a bytes-like buffer, not {type(data).__name__}")
        try:
            size = data.nbytes if isinstance(data, memoryview) else len(data)
            snapshot = bytes(data) if size <= MAX_BUFFER_SIZE else b""
        except ValueError as exc:  # a released memoryview
            raise ParseError(f"unreadable buffer: {exc}") from None
        if size > MAX_BUFFER_SIZE:
            raise ParseError(f"a buffer of {size} bytes exceeds the {MAX_BUFFER_SIZE}-byte limit")
        self._data = snapshot
        self._pos = 0
        self.seek(offset)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"<ByteReader {self._pos}/{len(self._data)}>"

    @property
    def size(self) -> int:
        """Total number of bytes in the buffer."""
        return len(self._data)

    @property
    def position(self) -> int:
        """Offset of the next byte to read."""
        return self._pos

    @property
    def remaining(self) -> int:
        """Number of bytes between the cursor and the end of the buffer."""
        return len(self._data) - self._pos

    def seek(self, offset: int) -> None:
        """Move the cursor to ``offset`` (the end of the buffer is a valid position)."""
        target = _check_count(offset, "offset")
        if target > len(self._data):
            raise ParseError(f"offset {target} is beyond the end of the {len(self._data)}-byte buffer")
        self._pos = target

    def skip(self, count: int) -> None:
        """Advance the cursor by ``count`` bytes."""
        amount = _check_count(count, "count")
        if amount > self.remaining:
            raise ParseError(f"cannot skip {amount} bytes at offset {self._pos}: only {self.remaining} remain")
        self._pos += amount

    def peek_bytes(self, count: int) -> bytes:
        """Return the next ``count`` bytes without moving the cursor."""
        amount = _check_count(count, "count")
        if amount > self.remaining:
            raise ParseError(
                f"truncated input: {amount} bytes needed at offset {self._pos}, only {self.remaining} available"
            )
        return self._data[self._pos : self._pos + amount]

    def read_bytes(self, count: int) -> bytes:
        """Return the next ``count`` bytes and move past them."""
        chunk = self.peek_bytes(count)
        self._pos += len(chunk)
        return chunk

    def read_uint(self, width: int, byteorder: str = "little") -> int:
        """Read an unsigned integer of ``width`` (1, 2, 4 or 8) bytes."""
        order = check_byteorder(byteorder)
        return int.from_bytes(self.read_bytes(_check_width(width)), order, signed=False)

    def read_int(self, width: int, byteorder: str = "little") -> int:
        """Read a two's complement signed integer of ``width`` (1, 2, 4 or 8) bytes."""
        order = check_byteorder(byteorder)
        return int.from_bytes(self.read_bytes(_check_width(width)), order, signed=True)
