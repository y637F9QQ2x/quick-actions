"""The bounds-checked ByteReader."""

from __future__ import annotations

import pytest

from quick_actions.core.errors import ParseError
from quick_actions.core.reader import BYTE_ORDERS, INT_WIDTHS, MAX_BUFFER_SIZE, ByteReader, check_byteorder

DATA = bytes.fromhex("0102030405060708f0ff")


def test_reads_unsigned_and_signed_integers_in_both_orders():
    reader = ByteReader(DATA)
    assert reader.read_uint(1) == 0x01
    assert reader.read_uint(2) == 0x0302
    assert reader.read_uint(2, "big") == 0x0405
    assert reader.position == 5
    reader.seek(0)
    assert reader.read_uint(8) == 0x0807060504030201
    assert reader.read_int(2) == -16  # f0 ff little-endian
    reader.seek(8)
    assert reader.read_int(2, "big") == -0x0F01  # f0 ff big-endian
    assert reader.remaining == 0


@pytest.mark.parametrize("width", INT_WIDTHS)
def test_every_width(width):
    reader = ByteReader(b"\xff" * width)
    assert reader.read_uint(width) == 2 ** (8 * width) - 1
    reader.seek(0)
    assert reader.read_int(width) == -1


def test_cursor_operations():
    reader = ByteReader(DATA, 2)
    assert (reader.size, len(reader), reader.position, reader.remaining) == (10, 10, 2, 8)
    assert reader.peek_bytes(2) == b"\x03\x04" and reader.position == 2
    reader.skip(3)
    assert reader.read_bytes(2) == b"\x06\x07"
    reader.seek(10)
    assert reader.read_bytes(0) == b"" and reader.remaining == 0
    assert "ByteReader" in repr(reader)


def test_truncated_reads_raise_parse_error_and_keep_the_cursor():
    reader = ByteReader(b"\x01\x02\x03")
    reader.seek(2)
    operations = (
        lambda: reader.read_uint(2),
        lambda: reader.read_bytes(2),
        lambda: reader.peek_bytes(5),
        lambda: reader.skip(2),
    )
    for operation in operations:
        with pytest.raises(ParseError):
            operation()
        assert reader.position == 2


@pytest.mark.parametrize("bad", [-1, True, 1.0, "1", None])
def test_counts_and_offsets_are_validated(bad):
    reader = ByteReader(DATA)
    for operation in (reader.read_bytes, reader.peek_bytes, reader.skip, reader.seek):
        with pytest.raises(ParseError):
            operation(bad)
    assert reader.position == 0


@pytest.mark.parametrize("width", [0, 3, 5, 16, -1, True, "4"])
def test_integer_widths_are_validated(width):
    reader = ByteReader(DATA)
    with pytest.raises(ParseError):
        reader.read_uint(width)
    with pytest.raises(ParseError):
        reader.read_int(width)
    assert reader.position == 0


def test_byte_order_is_checked_before_reading():
    reader = ByteReader(DATA)
    with pytest.raises(ParseError):
        reader.read_uint(4, "native")
    assert reader.position == 0
    assert check_byteorder("big") == "big"
    with pytest.raises(ParseError):
        check_byteorder(None)
    assert BYTE_ORDERS == ("little", "big")


def test_seek_beyond_the_end():
    reader = ByteReader(DATA)
    with pytest.raises(ParseError):
        reader.seek(11)
    with pytest.raises(ParseError):
        ByteReader(DATA, 11)


@pytest.mark.parametrize("bad", ["0102", None, 5, [1, 2], object()])
def test_only_bytes_like_buffers_are_accepted(bad):
    with pytest.raises(ParseError):
        ByteReader(bad)


def test_the_reader_keeps_a_snapshot():
    source = bytearray(b"\x01\x02")
    reader = ByteReader(source)
    source[0] = 0xFF
    assert reader.read_uint(1) == 1
    view = memoryview(bytearray(b"\x10\x20"))
    assert ByteReader(view).read_uint(2) == 0x2010


def test_released_memoryview():
    view = memoryview(b"\x01")
    view.release()
    with pytest.raises(ParseError):
        ByteReader(view)


def test_buffer_size_limit():
    assert ByteReader(bytes(MAX_BUFFER_SIZE)).size == MAX_BUFFER_SIZE
    with pytest.raises(ParseError):
        ByteReader(bytes(MAX_BUFFER_SIZE + 1))
    with pytest.raises(ParseError):
        ByteReader(memoryview(bytes(MAX_BUFFER_SIZE + 1)))
