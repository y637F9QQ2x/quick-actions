"""Seeded fuzzing of every core parser and encoder.

Each test runs at least 2000 iterations from ``random.Random(42)``, so failures are
reproducible.  Malformed input may only raise the core's own errors (or ``TypeError``
for arguments of the wrong type where that is documented); results must satisfy the
stated invariants, and reference implementations are used as oracles where one exists.
"""

from __future__ import annotations

import os
import random
import string
import time
import zlib

import pytest

from quick_actions.core.bitfield import MAX_ENUMERATION_BITS, MAX_PROBE_LENGTH, plan_bitfield_edit
from quick_actions.core.bool_enum import BOOL_ENUM, apply_bool_display, is_bool_value, matches_bool_enum
from quick_actions.core.display_cycle import (
    ALL_DISPLAYS,
    DISPLAY_ORDER,
    cycle_display,
    display_applies,
    next_display,
    normalize_display,
    parse_display_order,
    plan_display_step,
    prev_display,
    render_display,
)
from quick_actions.core.errors import EncodingError, ParseError, QuickActionsError
from quick_actions.core.expression import parse_int_expression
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
    changed_integer_value,
    edit_preserves_instruction,
    fold_signs,
    integer_operands,
    render_with_value,
    values_equivalent,
)
from quick_actions.core.reader import ByteReader
from quick_actions.core.var_nav import KEY_MAX, KEY_MIN, Use, find_next_use, step_use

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
    pool = string.printable + "'\\\u00e9\u0663\uff11\x00\x7f\u202e"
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


# ------------------------------------------------- character constants and expressions

PRINTABLE_ITEMS = "".join(chr(code) for code in range(0x20, 0x7F) if chr(code) not in "'\\")
"""Characters that stand for themselves in a character constant."""
SIMPLE_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "'": 39, "?": 63, "\\": 92}


def random_character_item(r: random.Random, *, valid: bool) -> str:
    """One item of a character constant; with ``valid`` false, also undefined escapes."""
    choice = r.randrange(8 if valid else 9)
    if choice == 0:
        return "\\" + format(r.randrange(256), "03o")
    if choice == 1:
        return "\\" + format(r.randrange(64), "02o")
    if choice == 2:
        return "\\" + str(r.randrange(8 if valid else 10))  # \8 and \9 are not octal escapes
    if choice == 3:
        return "\\x" + format(r.randrange(256), r.choice(("02x", "02X")))
    if choice == 4:
        return "\\" + r.choice(list(SIMPLE_ESCAPES))
    if choice == 5:
        return r.choice("0123456789")  # digits that may extend the octal escape before them
    if choice in (6, 7):
        return r.choice(PRINTABLE_ITEMS)
    return "\\q"


def random_character_constant(r: random.Random) -> str:
    items = "".join(random_character_item(r, valid=False) for _ in range(r.randint(0, 20)))
    text = ("le" if r.random() < 0.3 else "") + "'" + items
    return text + "'" if r.random() < 0.7 else text


def reference_character_constant(text: str):
    """The value of a well-formed character constant read as C does (octal escapes take up to
    three digits, ``\\x`` exactly two here), or None when it is out of range."""
    little = text.startswith("le")
    body = text[3 if little else 1 : -1]
    values = []
    index = 0
    while index < len(body):
        if body[index] != "\\":
            values.append(ord(body[index]))
            index += 1
            continue
        escape = body[index + 1]
        if escape in "01234567":
            end = index + 1
            while end < len(body) and end < index + 4 and body[end] in "01234567":
                end += 1
            values.append(int(body[index + 1 : end], 8))
            index = end
        elif escape == "x":
            values.append(int(body[index + 2 : index + 4], 16))
            index += 4
        else:
            values.append(SIMPLE_ESCAPES[escape])
            index += 2
    if len(values) > 8 or any(value > 0xFF for value in values):
        return None
    return int.from_bytes(bytes(values), "little" if little else "big")


def test_fuzz_character_constants_against_a_reference():
    r = rng()
    for _ in range(ITERATIONS):
        text = "".join(random_character_item(r, valid=True) for _ in range(r.randint(1, 8)))
        text = ("le" if r.random() < 0.5 else "") + "'" + text + "'"
        expected = reference_character_constant(text)
        if expected is None:
            with pytest.raises(ParseError):
                parse_int_literal(text)
            continue
        assert parse_int_literal(text) == expected, text
        assert parse_int_expression(text) == expected, text


EXPRESSION_OPERATORS = ("+", "-", "*", "/", "%", "&", "|", "^", "~", "(", ")", "<<", ">>", "<", ">")
EXPRESSION_NAMES = ("memcpy", "a", "std::vector<int>::size", "$here", "sub_401000", ".text", "add", "f00")


def random_expression(r: random.Random) -> str:
    parts = []
    for _ in range(r.randint(0, 16)):
        choice = r.randrange(10)
        if choice < 4:
            parts.append(r.choice(EXPRESSION_OPERATORS))
        elif choice < 6:
            prefix = r.choice(("", "", "0x", "0X", "0b", "0o", "0"))
            digits = "".join(r.choice("0123456789abcdefABCDEF_") for _ in range(r.randint(0, 6)))
            parts.append(prefix + digits)
        elif choice == 6:
            parts.append(r.choice(EXPRESSION_NAMES))
        elif choice == 7:
            name = "".join(r.choice(string.ascii_letters + "<>:?@ ") for _ in range(r.randint(0, 6)))
            parts.append('"' + name + ('"' if r.random() < 0.8 else ""))
        elif choice == 8:
            parts.append(random_character_constant(r))
        else:
            parts.append(r.choice((" ", "\t", "  ")))
    return "".join(parts)


def random_numeric_expression(r: random.Random) -> str:
    """A mostly well-formed expression without names, so that many inputs evaluate."""
    parts = [str(r.randint(0, 1000))]
    for _ in range(r.randint(0, 5)):
        parts.append(r.choice(("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>")))
        parts.append(
            r.choice(
                (str(r.randint(0, 64)), hex(r.randint(0, 2**32)), f"~{r.randint(0, 9)}", f"({r.randint(1, 99)})", "'A'")
            )
        )
    return " ".join(parts)


def test_fuzz_expressions():
    r = rng()
    start = time.perf_counter()
    evaluated = 0
    for _ in range(ITERATIONS):
        text = random_numeric_expression(r) if r.random() < 0.3 else random_expression(r)
        data = text.encode("ascii") if r.random() < 0.1 else text
        try:
            value = parse_int_expression(data)
        except QuickActionsError:  # SymbolicExpression included
            continue
        evaluated += 1
        assert isinstance(value, int) and not isinstance(value, bool), text
        assert MIN_VALUE <= value <= MAX_VALUE, text
    assert evaluated > 50
    if os.environ.get("QUICK_ACTIONS_PERF"):
        assert time.perf_counter() - start < 30  # only an algorithmic regression can get near this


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


def random_token_stream(r: random.Random) -> list:
    tokens = []
    for _ in range(r.randint(0, 12)):
        if r.random() < 0.15:
            tokens.append(Token("text", r.choice(("-", "+", " - ", "+ "))))  # lone signs
        elif r.random() < 0.15:
            tokens.append(Token(r.choice(("begin_memory", "end_memory")), r.choice(("[", "]"))))
        else:
            tokens.append(random_token(r))
    return tokens


def test_fuzz_fold_signs_and_changed_integer_value():
    r = rng()
    for _ in range(ITERATIONS):
        try:
            tokens = random_token_stream(r)
            other = random_token_stream(r) if r.random() < 0.5 else list(tokens)
        except ParseError:
            continue  # the token itself was refused
        try:
            folded, positions = fold_signs(tokens)
        except ParseError:
            continue
        assert len(positions) == len(tokens) and len(folded) <= len(tokens)
        assert all(0 <= position < len(folded) for position in positions)
        for index, token in enumerate(tokens):
            if token.kind == TOKEN_INTEGER:
                assert changed_integer_value(tokens, tokens, index) == folded[positions[index]].value
            else:
                assert changed_integer_value(tokens, tokens, index) is None
        index = r.choice((r.randint(-2, 14), True, None, "1"))
        try:
            value = changed_integer_value(tokens, other, index)
        except ParseError:
            continue
        assert value is None or (isinstance(value, int) and not isinstance(value, bool))


# ---------------------------------------------------------------- bit fields


def test_fuzz_plan_bitfield_edit():
    """Synthetic encodings: a field (linear, shifted by selector bits, or a lookup table) in random bits.

    The probe plays the disassembler: it refuses any change outside the field and its
    selector bits, and refuses some encodings outright (as undecodable).  Every result
    must probe to the new value, and the number of probes stays within the planner's bound.
    """
    r = rng()
    for _ in range(ITERATIONS):
        length = r.choice((1, 2, 3, 4, 4, 4, 6, 8, MAX_PROBE_LENGTH))
        total = 8 * length
        value_bits = r.choice((8, 16, 32, 64))
        modulus = 1 << value_bits
        mode = r.choice(("linear", "linear", "shift", "table"))
        selectors = min(r.choice((0, 0, 1, 2, 3, 4)), total - 1)
        widest = MAX_ENUMERATION_BITS - selectors if r.random() < 0.05 else 6
        width = r.randint(1, max(1, min(widest, total - selectors)))
        bits = r.sample(range(total), width + selectors)
        field, others = bits[:width], bits[width:]
        free = sum(1 << bit for bit in bits)
        data = bytes(r.getrandbits(8) for _ in range(length))
        original = int.from_bytes(data, "little")
        scale = r.choice((1, 2, 4, r.randint(1, 9)))
        bias = r.getrandbits(value_bits)
        signed = r.random() < 0.5
        table = [r.getrandbits(value_bits) for _ in range(1 << width)] if mode == "table" else []
        refuse = r.choice((0, 5, 9))

        def decode(candidate: bytes, field=field, others=others, free=free, original=original, data=data,
                   scale=scale, bias=bias, signed=signed, table=table, refuse=refuse, mode=mode, width=width,
                   modulus=modulus):
            word = int.from_bytes(candidate, "little")
            if (word ^ original) & ~free:
                return None
            if refuse and candidate != data and zlib.crc32(candidate) % refuse == 0:
                return None
            number = sum((word >> bit & 1) << index for index, bit in enumerate(field))
            selector = sum((word >> bit & 1) << index for index, bit in enumerate(others))
            if mode == "table":
                return (bias + table[number] + 3 * selector) % modulus
            if signed and number >> (width - 1):
                number -= 1 << width
            if mode == "shift":
                return (bias + scale * (number << (2 * selector))) % modulus
            return (bias + scale * number + 5 * selector) % modulus

        old = decode(data)
        if r.random() < 0.7:
            flips = sum(r.getrandbits(1) << bit for bit in bits)
            new = decode((original ^ flips).to_bytes(length, "little"))
            new = new if new is not None else r.randrange(modulus)
        else:
            new = random_value(r)
        calls = []

        def probe(candidate: bytes, decode=decode, calls=calls):
            calls.append(candidate)
            return decode(candidate)

        result = plan_bitfield_edit(data, old, new, probe, value_bits=value_bits)
        assert len(calls) <= 8 * length + 15 * (8 * length + 1) + 2**MAX_ENUMERATION_BITS + 16
        if not -(modulus >> 1) <= new < modulus:
            assert result == ()
            continue
        assert len(set(result)) == len(result)
        for candidate in result:
            assert candidate != data and len(candidate) == length
            decoded = decode(candidate)
            assert decoded is not None and decoded % modulus == new % modulus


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


def reference_step(uses: list, current: tuple, forward: bool, wrap: bool):
    """``(use, position, total, wrapped)`` from a sorted, de-duplicated copy (first use of a key wins)."""
    first: dict = {}
    for use in uses:
        first.setdefault(use.key, use)
    keys = sorted(first)
    if not keys:
        return None
    if forward:
        later = [key for key in keys if key > current]
        if later:
            key, wrapped = later[0], False
        elif wrap:
            key, wrapped = keys[0], True
        else:
            return None
    else:
        earlier = [key for key in keys if key < current]
        if earlier:
            key, wrapped = earlier[-1], False
        elif wrap:
            key, wrapped = keys[-1], True
        else:
            return None
    if key == current:
        return None
    return first[key], keys.index(key) + 1, len(keys), wrapped


def test_fuzz_step_use_against_a_reference():
    r = rng()
    for _ in range(2 * ITERATIONS):
        uses = [
            Use((r.randint(0, 6), r.randint(0, 4)), r.randint(0, 50), r.randint(-1, 20)) for _ in range(r.randint(0, 9))
        ]
        if uses and r.random() < 0.3:
            uses.append(Use(r.choice(uses).key, r.randint(0, 50)))  # another use with the same key
        if uses and r.random() < 0.5:
            current = r.choice(uses).key
        else:
            current = (r.randint(-1, 7), r.choice((KEY_MIN, KEY_MAX, r.randint(-1, 5))))
        forward = r.random() < 0.5
        wrap = r.random() < 0.7
        step = step_use(uses, current, forward, wrap=wrap)
        expected = reference_step(uses, current, forward, wrap)
        if expected is None:
            assert step is None, (uses, current, forward, wrap)
        else:
            assert step is not None and (step.use, step.position, step.total, step.wrapped) == expected


# ---------------------------------------------------------- display and bool


def test_fuzz_display_planning():
    r = rng()
    names = list(ALL_DISPLAYS) + ["Hex", " signed ", "OCTAL", "bogus", "", "default", 7, None, b"hex"]
    for _ in range(ITERATIONS):
        try:
            order, ignored = parse_display_order([r.choice(names) for _ in range(r.randint(0, 20))])
        except ParseError:
            order, ignored = DISPLAY_ORDER, ()
        assert order and len(set(order)) == len(order) and set(order) <= set(ALL_DISPLAYS)
        assert len(ignored) <= 4 * len(ALL_DISPLAYS)
        value = random_value(r)
        size = r.choice((0, 1, 2, 4, 8, 3))
        for display in ALL_DISPLAYS + ("default",):
            text = render_display(display, value, size)
            assert text is None or isinstance(text, str)
            assert display_applies(display, value, size) == (text is not None)
        current = r.choice(list(ALL_DISPLAYS) + [None, "default", "bogus"])
        shown = render_display(r.choice(ALL_DISPLAYS), value, size) or "".join(
            r.choice(string.printable) for _ in range(r.randint(0, 6))
        )
        enum_any = r.random() < 0.2
        forward = r.random() < 0.5
        step = plan_display_step(current, value, size, shown=shown, forward=forward, order=order, enum_any=enum_any)
        if step is None:
            continue
        key = None if current is None else normalize_display(current)
        on_screen = render_display(key, value, size) if key is not None else None
        if key == "enum" and enum_any:
            on_screen = "<enumeration>"
        if on_screen is None:
            on_screen = " ".join(shown.split())
        rendered = "<enumeration>" if step == "enum" and enum_any else render_display(step, value, size)
        assert step in order and step != key
        assert rendered is not None and rendered != on_screen, (current, value, size, step)


def test_fuzz_display_functions_reject_bad_arguments():
    r = rng()
    for _ in range(ITERATIONS):
        value = r.choice((None, 1.5, "1", True, b"\x01"))
        display = r.choice(ALL_DISPLAYS)
        with pytest.raises(TypeError):
            render_display(display, value, 4)
        bad_order = r.choice((("hex", "nope"), "hex", (7,), ("HEX",)))
        with pytest.raises(QuickActionsError):
            plan_display_step(None, 1, 4, order=bad_order)
        with pytest.raises((QuickActionsError, TypeError)):
            render_display(r.choice(("nope", "", "hex2")), 1, 4)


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
