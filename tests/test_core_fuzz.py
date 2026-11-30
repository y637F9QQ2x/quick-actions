"""Seeded fuzzing of every core parser and encoder.

Each test runs at least 2000 iterations from ``random.Random(42)``, so failures are
reproducible.  Malformed input may only raise the core's own errors (or ``TypeError``
for arguments of the wrong type where that is documented); results must satisfy the
stated invariants, and reference implementations are used as oracles where one exists.
"""

from __future__ import annotations

import random
import string

import pytest

from quick_actions.core.bool_enum import BOOL_ENUM, apply_bool_display, is_bool_value, matches_bool_enum
from quick_actions.core.display_cycle import DISPLAY_ORDER, cycle_display, next_display, prev_display
from quick_actions.core.errors import EncodingError, ParseError, QuickActionsError
from quick_actions.core.immediate import (
    MAX_INSTRUCTION_LENGTH,
    NOP_ENCODINGS,
    VALID_WIDTHS,
    decode_immediate,
    encode_immediate,
    encodes_value,
    field_pattern,
    find_immediate_fields,
    nop_pad,
    plan_immediate_edit,
    validate_edit,
)
from quick_actions.core.literals import FORMAT_STYLES, MAX_VALUE, MIN_VALUE, format_int_literal, parse_int_literal
from quick_actions.core.operands import (
    TOKEN_INTEGER,
    TOKEN_KINDS,
    TOKEN_SEPARATOR,
    Token,
    edit_preserves_instruction,
    integer_operands,
    render_with_value,
    values_equivalent,
)
from quick_actions.core.reader import ByteReader
from quick_actions.core.var_nav import find_next_use

ITERATIONS = 2000
SEED = 42


def rng() -> random.Random:
    return random.Random(SEED)


def random_value(r: random.Random) -> int:
    """Integers concentrated around the interesting edges of 8/16/32/64-bit ranges."""
    choice = r.randrange(6)
    if choice == 0:
        return r.randint(-300, 300)
    if choice == 1:
        bits = r.choice((8, 16, 32, 64))
        return (1 << bits) + r.randint(-3, 3)
    if choice == 2:
        bits = r.choice((8, 16, 32, 64))
        return -(1 << (bits - 1)) + r.randint(-3, 3)
    if choice == 3:
        return r.randint(MIN_VALUE, MAX_VALUE)
    if choice == 4:
        return r.getrandbits(r.choice((8, 16, 32, 64)))
    return r.randint(-(2**70), 2**70)


# ------------------------------------------------------------------ literals

LITERAL_ALPHABET = "0123456789abcdefABCDEFxXoObB_+- \t"


def python_reference(text: str):
    try:
        value = int(text, 0)
    except ValueError:
        return None
    return value


def test_fuzz_literals_against_python_int():
    r = rng()
    accepted = 0
    for _ in range(4 * ITERATIONS):
        text = "".join(r.choice(LITERAL_ALPHABET) for _ in range(r.randint(0, 12)))
        if r.random() < 0.3:
            text = r.choice(("0x", "0b", "0o", "-0x", "+", "-")) + text
        expected = python_reference(text)
        try:
            value = parse_int_literal(text)
        except ParseError:
            assert expected is None or not MIN_VALUE <= expected <= MAX_VALUE, text
            continue
        accepted += 1
        assert value == expected, text
    assert accepted > 200


def test_fuzz_literals_with_arbitrary_text():
    r = rng()
    pool = string.printable + "'\\é٣１\x00\x7f‮"
    for _ in range(ITERATIONS):
        length = r.choice((0, 1, 2, 3, 4, 8, 40, 300))
        text = "".join(r.choice(pool) for _ in range(length))
        if r.random() < 0.2:
            text = "'" + text[:2] + "'"
        try:
            value = parse_int_literal(text)
        except ParseError:
            continue
        assert isinstance(value, int) and MIN_VALUE <= value <= MAX_VALUE


def test_fuzz_literals_with_raw_bytes():
    r = rng()
    for _ in range(ITERATIONS):
        data = bytes(r.getrandbits(8) for _ in range(r.randint(0, 20)))
        try:
            value = parse_int_literal(data)
        except ParseError:
            continue
        assert isinstance(value, int)


def test_fuzz_literal_round_trip():
    r = rng()
    for _ in range(ITERATIONS):
        value = r.randint(MIN_VALUE, MAX_VALUE) if r.random() < 0.5 else random_value(r)
        style = r.choice(FORMAT_STYLES)
        text = format_int_literal(value, style)
        if MIN_VALUE <= value <= MAX_VALUE:
            assert parse_int_literal(text) == value
        else:
            with pytest.raises(ParseError):
                parse_int_literal(text)


# ------------------------------------------------------------------- reader


def test_fuzz_byte_reader_operations():
    r = rng()
    for _ in range(ITERATIONS):
        reader = ByteReader(bytes(r.getrandbits(8) for _ in range(r.randint(0, 24))))
        for _ in range(8):
            operation = r.randrange(6)
            argument = r.choice((r.randint(-2, 30), r.choice(VALID_WIDTHS), 3, True, "1", None))
            before = reader.position
            try:
                if operation == 0:
                    result = reader.read_bytes(argument)
                    assert len(result) == argument
                elif operation == 1:
                    reader.peek_bytes(argument)
                    assert reader.position == before
                elif operation == 2:
                    reader.skip(argument)
                elif operation == 3:
                    reader.seek(argument)
                elif operation == 4:
                    value = reader.read_uint(argument, r.choice(("little", "big", "pdp")))
                    assert 0 <= value < 1 << (8 * argument)
                else:
                    value = reader.read_int(argument, r.choice(("little", "big")))
                    assert -(1 << (8 * argument - 1)) <= value < 1 << (8 * argument - 1)
            except ParseError:
                assert reader.position == before
            assert 0 <= reader.position <= reader.size
            assert reader.remaining == reader.size - reader.position


# ---------------------------------------------------------------- immediates


def test_fuzz_encode_decode_round_trip():
    r = rng()
    for _ in range(2 * ITERATIONS):
        width = r.choice(VALID_WIDTHS + (0, 3, 16))
        value = random_value(r)
        order = r.choice(("little", "big"))
        try:
            raw = encode_immediate(value, width, byteorder=order)
        except EncodingError:
            assert width not in VALID_WIDTHS or not -(1 << (8 * width - 1)) <= value < 1 << (8 * width)
            continue
        assert len(raw) == width
        assert raw == (value % (1 << (8 * width))).to_bytes(width, order)
        assert decode_immediate(raw, byteorder=order) == value % (1 << (8 * width))
        signed = decode_immediate(raw, signed=True, byteorder=order)
        assert (signed - value) % (1 << (8 * width)) == 0


def test_fuzz_decode_arbitrary_buffers():
    r = rng()
    for _ in range(ITERATIONS):
        data = bytes(r.getrandbits(8) for _ in range(r.randint(0, 10)))
        try:
            value = decode_immediate(data, signed=r.random() < 0.5, byteorder=r.choice(("little", "big", "?")))
        except ParseError:
            continue
        assert len(data) in VALID_WIDTHS and isinstance(value, int)


def test_fuzz_field_pattern_is_the_inverse_of_encodes_value():
    r = rng()
    for _ in range(2 * ITERATIONS):
        width = r.choice(VALID_WIDTHS)
        value = random_value(r)
        pattern = field_pattern(value, width)
        if pattern is not None:
            raw = encode_immediate(pattern, width)
            assert encodes_value(raw, value)
        raw = bytes(r.getrandbits(8) for _ in range(width))
        if encodes_value(raw, value):
            assert field_pattern(value, width) == decode_immediate(raw)


def test_fuzz_immediate_field_search_and_planning():
    r = rng()
    for _ in range(ITERATIONS):
        length = r.choice((0, 1, 2, 3, 5, 7, 10, 15, MAX_INSTRUCTION_LENGTH, MAX_INSTRUCTION_LENGTH + 1))
        instruction = bytes(r.choice((0, 0xFF, r.getrandbits(8))) for _ in range(length))
        old = random_value(r) if r.random() < 0.5 else r.choice((0, 0xFF, -1, 0xFFFFFFFF))
        new = random_value(r)
        order = r.choice(("little", "big"))
        try:
            fields = find_immediate_fields(instruction, old, byteorder=order)
            plans = plan_immediate_edit(instruction, old, new, byteorder=order)
        except ParseError:
            assert length == 0 or length > MAX_INSTRUCTION_LENGTH
            continue
        keys = [(-field.end, -field.width) for field in fields]
        assert keys == sorted(keys)
        for field in fields:
            assert 0 <= field.offset and field.end <= length
            assert encodes_value(instruction[field.offset : field.end], old, byteorder=order)
        assert len(set(plans)) == len(plans)
        for plan in plans:
            assert len(plan) == length and plan != instruction
            assert validate_edit(instruction, plan)
            assert find_immediate_fields(plan, new, byteorder=order)


def test_fuzz_nop_pad():
    r = rng()
    names = list(NOP_ENCODINGS) + ["amd64", "ARM64", "z80", "", None, 7]
    for _ in range(ITERATIONS):
        original = r.choice((r.randint(-2, 40), 4096, 4097, 2.0))
        new = r.choice((r.randint(-2, 40), 0, True))
        arch = r.choice(names)
        try:
            pad = nop_pad(original, new, arch)
        except (EncodingError, TypeError):
            continue
        assert len(pad) == original - new
        if pad:
            encoding = NOP_ENCODINGS[{"amd64": "x86_64", "ARM64": "aarch64"}.get(arch, arch)]
            if encoding.multibyte:
                longest = encoding.multibyte[-1]
                full, rest = divmod(len(pad), len(longest))
                assert pad == longest * full + (encoding.multibyte[rest - 1] if rest else b"")
                continue
            body = pad[: len(pad) - len(pad) % len(encoding.unit)]
            assert body == encoding.unit * (len(body) // len(encoding.unit))
            rest = pad[len(body) :]
            assert not rest or rest == encoding.short * (len(rest) // len(encoding.short))


def test_fuzz_validate_edit_never_raises():
    r = rng()
    samples = [b"", b"\x90", bytearray(b"\x90\x90"), memoryview(b"\x90"), "90", None, 5, [0x90]]
    for _ in range(ITERATIONS):
        old, new = r.choice(samples), r.choice(samples)
        result = validate_edit(old, new)
        assert isinstance(result, bool)


# ------------------------------------------------------------------- tokens


def random_token(r: random.Random) -> object:
    if r.random() < 0.05:
        return r.choice(("mov", None, 5, b"x"))
    kind = r.choice(TOKEN_KINDS + ("bogus",))
    text = "".join(r.choice(string.printable) for _ in range(r.randint(0, 6)))
    value = random_value(r) if r.random() < 0.9 else r.choice((True, 1.5, None))
    size = r.choice((0, 1, 2, 4, 8, 3, -1))
    return Token(kind, text, value, size)


def test_fuzz_token_streams():
    r = rng()
    for _ in range(ITERATIONS):
        tokens = []
        try:
            for _ in range(r.randint(0, 12)):
                tokens.append(random_token(r))
            operands = integer_operands(tokens)
        except ParseError:
            continue
        separators = 0
        expected = []
        for index, token in enumerate(tokens):
            if token.kind == TOKEN_SEPARATOR:
                separators += 1
            elif token.kind == TOKEN_INTEGER:
                expected.append((index, separators, token.value))
        assert [(op.token_index, op.operand, op.value) for op in operands] == expected
        for operand in operands:
            assert edit_preserves_instruction(tokens, tokens, operand.token_index, operand.value, operand.size)
            text = render_with_value(tokens, operand.token_index, random_value(r))
            assert isinstance(text, str) and "  " not in text


def test_fuzz_edit_verification_detects_changes():
    r = rng()
    for _ in range(ITERATIONS):
        tokens = [Token("text", "mov"), Token("text", " "), Token("text", "eax"), Token(TOKEN_SEPARATOR, ", ")]
        tokens.append(Token(TOKEN_INTEGER, "0x10", r.getrandbits(32), 4))
        new_value = r.getrandbits(32)
        changed = list(tokens)
        changed[4] = Token(TOKEN_INTEGER, hex(new_value), new_value, 4)
        assert edit_preserves_instruction(tokens, changed, 4, new_value, 4)
        index = r.randrange(4)
        mutated = list(changed)
        mutated[index] = Token(mutated[index].kind, mutated[index].text + "x")
        assert not edit_preserves_instruction(tokens, mutated, 4, new_value, 4)
        wrong = (new_value + r.randint(1, 2**32 - 1)) % 2**32
        assert not values_equivalent(wrong, new_value, 4)
        assert not edit_preserves_instruction(tokens, changed, 4, wrong, 4)


# ------------------------------------------------------------- navigation


def reference_next(uses: list, current: int, forward: bool, wrap: bool):
    ordered = sorted(set(uses))
    candidates = [u for u in ordered if (u > current if forward else u < current)]
    if candidates:
        return candidates[0] if forward else candidates[-1]
    if wrap and ordered:
        target = ordered[0] if forward else ordered[-1]
        return None if target == current else target
    return None


def test_fuzz_find_next_use_against_a_reference():
    r = rng()
    for _ in range(2 * ITERATIONS):
        uses = [r.randint(0, 50) for _ in range(r.randint(0, 8))]
        current = r.randint(-5, 55) if r.random() < 0.5 or not uses else r.choice(uses)
        forward = r.random() < 0.5
        wrap = r.random() < 0.7
        assert find_next_use(uses, current, forward, wrap=wrap) == reference_next(uses, current, forward, wrap)


def test_fuzz_find_next_use_with_bad_input():
    r = rng()
    for _ in range(ITERATIONS):
        uses = [r.choice((1, 2, "3", None, 4.0, True)) for _ in range(r.randint(0, 4))]
        current = r.choice((1, "1", None, 2))
        try:
            result = find_next_use(uses, current)
        except TypeError:
            continue
        assert result is None or result in uses


# ---------------------------------------------------------- display and bool


def test_fuzz_display_names():
    r = rng()
    pool = string.ascii_letters + " \t"
    for _ in range(ITERATIONS):
        name = r.choice(DISPLAY_ORDER) if r.random() < 0.5 else "".join(r.choice(pool) for _ in range(r.randint(0, 9)))
        assert next_display(name) in DISPLAY_ORDER
        assert prev_display(name) in DISPLAY_ORDER
        skip = r.sample(DISPLAY_ORDER, r.randint(0, len(DISPLAY_ORDER)))
        result = cycle_display(name, forward=r.random() < 0.5, skip=skip)
        assert (result is None) == (len(skip) == len(DISPLAY_ORDER))
        assert result is None or result not in skip


def test_fuzz_bool_enum():
    r = rng()
    names = ["FALSE", "TRUE", "MAYBE", "", None]
    for _ in range(ITERATIONS):
        value = random_value(r)
        text = apply_bool_display(value)
        assert text == {0: "FALSE", 1: "TRUE"}.get(value, f"{value:#x}")
        assert is_bool_value(value) == (value in (0, 1))
        members = [(r.choice(names), r.choice((0, 1, 2, True))) for _ in range(r.randint(0, 4))]
        expected = len(members) == 2 and all(type(v) is int for _, v in members) and dict(members) == dict(BOOL_ENUM)
        assert matches_bool_enum(members) is expected


def test_only_own_errors_escape_from_parsers():
    """A last sweep with hostile objects: nothing but documented exceptions may escape."""
    r = rng()
    hostile = [None, 0, -1, 2**80, 1.5, "", "x", b"", b"\x00" * 70, bytearray(3), memoryview(b"ab"), [], {}, object()]
    for _ in range(ITERATIONS):
        a, b = r.choice(hostile), r.choice(hostile)
        for call in (
            lambda: parse_int_literal(a),
            lambda: ByteReader(a),
            lambda: decode_immediate(a),
            lambda: find_immediate_fields(a, 0),
            lambda: integer_operands(a),
        ):
            try:
                call()
            except QuickActionsError:
                pass
        try:
            find_immediate_fields(b"\x10", b)
        except TypeError:
            pass
