"""Integer expressions for the Edit Constant prompt.

The grammar is a small subset of C over the literals of :mod:`.literals`::

    expression := or
    or         := xor ("|" xor)*
    xor        := and ("^" and)*
    and        := shift ("&" shift)*
    shift      := sum (("<<" | ">>") sum)*
    sum        := product (("+" | "-") product)*
    product    := unary (("*" | "/" | "%") unary)*
    unary      := ("-" | "+" | "~") unary | atom
    atom       := literal | character constant | symbol | "(" expression ")"

so ``0x1000+0x20``, ``1<<12``, ``~0xf`` and ``-(0x80)`` all work.  Division and
remainder truncate toward zero, as in C.  Intermediate results are limited to
:data:`MAX_MAGNITUDE` and shift counts to :data:`MAX_SHIFT`, so no input can make
the evaluator slow; the result must lie in the 64-bit range of :mod:`.literals`.

Names such as ``memcpy`` or ``sub_401000`` cannot be evaluated here.  An expression
that uses them raises :class:`SymbolicExpression`, which carries the expression
rewritten for Binary Ninja's own expression parser: numbers in ``0x`` form (because
that parser reads unprefixed numbers as hexadecimal), and names that parser cannot
read bare, or not unambiguously (``.text``, ``?Foo@@YAXXZ``, ``vector<int>::size``,
one-letter names), in double quotes, which it reads as a symbol whatever they contain.  Other names, and the
``$``-values of Binary Ninja (``$here``, ``$start``), are passed as written.

A name is written as an identifier (``memcpy``, ``std::string::size``), as an
identifier with C++ template arguments (``std::vector<int>::push_back``), or in double
quotes for anything else (``"operator<<"``, ``"?Foo@@YAXXZ"``).
"""

from __future__ import annotations

import re
from typing import Union

from .errors import ParseError
from .literals import MAX_LITERAL_LENGTH, MAX_VALUE, MIN_VALUE, parse_character_constant, parse_int_literal

__all__ = (
    "MAX_DEPTH",
    "MAX_MAGNITUDE",
    "MAX_SHIFT",
    "SymbolicExpression",
    "is_hex_word",
    "parse_int_expression",
)

MAX_MAGNITUDE = 1 << 128
"""Largest absolute value of any intermediate result."""

MAX_SHIFT = 127
"""Largest shift count."""

MAX_DEPTH = 64
"""Deepest nesting of parentheses and unary operators."""

_SPACE = " \t\r\n\x0b\x0c"
_TOKEN = re.compile(
    r"""
    (?P<space>[ \t\r\n\x0b\x0c]+)
  | (?P<char>(?:le)?'(?:[^'\\]|\\.)*')
  | (?P<quoted>"[^"]*"?)
  | (?P<number>[0-9][0-9A-Za-z_]*)
  | (?P<name>[A-Za-z_.$@?][A-Za-z0-9_.$@?:]*)
  | (?P<op><<|>>|[-+*/%&|^~()])
    """,
    re.VERBOSE,
)
_NAME_REST = re.compile(r"[A-Za-z0-9_.$@?:]*")
_TEMPLATE_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_:.,*&$@?()[] +-")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_BARE_SYMBOL = re.compile(r"[A-Za-z0-9_:][A-Za-z0-9_:$\-]+")
"""What Binary Ninja's expression lexer reads as a symbol without quotes.

Its lexer also takes ``<`` and ``>`` into bare symbols, but the parser has the
comparison operators ``<`` and ``>`` too, so a name holding them is always quoted.
"""
_BINARY_LEVELS: tuple[tuple[str, ...], ...] = (("|",), ("^",), ("&",), ("<<", ">>"), ("+", "-"), ("*", "/", "%"))
_SYMBOLIC_OPERATORS = frozenset("+-*/%&|^~()")


class SymbolicExpression(ParseError):
    """The expression names symbols; ``expression`` is the text to hand to Binary Ninja.

    ``names`` holds every distinct name of the expression, in the order written.
    """

    def __init__(self, message: str, expression: str, names: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.expression = expression
        self.names = names


def is_hex_word(name: str) -> bool:
    """True when Binary Ninja's parser would read the bare word ``name`` as a hexadecimal number.

    That parser reads unprefixed numbers as hexadecimal and tries a symbol of the same
    name first, so ``add``, ``beef`` or ``cafe`` silently become ``0xadd`` ... when no
    such symbol exists.
    """
    return isinstance(name, str) and bool(name) and all(character in _HEX_DIGITS for character in name)


def _template_end(text: str, start: int) -> int:
    """The end of the balanced ``<...>`` at ``start``, or ``start`` when there is none.

    ``<<`` (a shift) never opens template arguments, and ``>>`` closes two levels, as
    in ``vector<vector<int>>``.
    """
    if text.startswith("<<", start):
        return start
    depth = 0
    position = start
    while position < len(text):
        character = text[position]
        if character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
            if depth == 0:
                return position + 1
        elif character not in _TEMPLATE_CHARS:
            return start
        position += 1
    return start


def _name_end(text: str, end: int) -> int:
    """Extend a name ending at ``end`` over C++ template arguments and what follows them."""
    while end < len(text) and text[end] == "<":
        closed = _template_end(text, end)
        if closed == end:
            break
        rest = _NAME_REST.match(text, closed)
        end = rest.end() if rest is not None else closed
    return end


def _tokenize(text: str) -> list[tuple[str, str, int]]:
    """``(kind, text, value)`` of every token; numbers and characters carry their value.

    Names (plain, with template arguments or quoted) come back as ``("name", name, 0)``
    without quotes.
    """
    tokens: list[tuple[str, str, int]] = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise ParseError(f"unexpected character {text[position]!r} at position {position + 1}")
        position = match.end()
        kind = match.lastgroup or ""
        word = match.group(kind)
        if kind == "space":
            continue
        if kind == "char":
            value = parse_character_constant(word)
            if value is None:
                raise ParseError(f"{word[:32]!r} is not a valid character constant")
            tokens.append(("value", word, value))
        elif kind == "number":
            tokens.append(("value", word, parse_int_literal(word)))
        elif kind == "quoted":
            if len(word) < 2 or not word.endswith('"'):
                raise ParseError(f"the quoted name {word[:32]} has no closing '\"'")
            name = word[1:-1]
            if not name.strip(_SPACE):
                raise ParseError('a quoted name ("...") cannot be empty')
            tokens.append(("name", name, 0))
        elif kind == "name":
            position = _name_end(text, position)
            tokens.append(("name", text[match.start() : position], 0))
        else:
            tokens.append((kind, word, 0))
    return tokens


def _check(value: int) -> int:
    if abs(value) > MAX_MAGNITUDE:
        raise ParseError("an intermediate value of the expression is too large")
    return value


def _apply(operator: str, left: int, right: int) -> int:
    if operator in ("/", "%"):
        if right == 0:
            raise ParseError("division by zero")
        quotient = abs(left) // abs(right) * (1 if (left < 0) == (right < 0) else -1)
        return _check(quotient if operator == "/" else left - quotient * right)
    if operator in ("<<", ">>"):
        if not 0 <= right <= MAX_SHIFT:
            raise ParseError(f"shift counts must lie between 0 and {MAX_SHIFT}, not {right}")
        return _check(left << right if operator == "<<" else left >> right)
    results = {
        "+": lambda: left + right,
        "-": lambda: left - right,
        "*": lambda: left * right,
        "&": lambda: left & right,
        "|": lambda: left | right,
        "^": lambda: left ^ right,
    }
    return _check(results[operator]())


class _Parser:
    def __init__(self, tokens: list[tuple[str, str, int]], *, evaluate: bool = True) -> None:
        self.tokens = tokens
        self.position = 0
        self.depth = 0
        self.evaluate = evaluate
        """False when the expression names symbols: only its syntax is checked."""

    def peek(self) -> tuple[str, str, int]:
        return self.tokens[self.position] if self.position < len(self.tokens) else ("end", "", 0)

    def take(self) -> tuple[str, str, int]:
        token = self.peek()
        self.position += 1
        return token

    def binary(self, level: int) -> int:
        if level == len(_BINARY_LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        while self.peek()[0] == "op" and self.peek()[1] in _BINARY_LEVELS[level]:
            operator = self.take()[1]
            right = self.binary(level + 1)
            left = _apply(operator, left, right) if self.evaluate else 0
        return left

    def unary(self) -> int:
        kind, text, value = self.peek()
        if kind == "op" and text in ("-", "+", "~"):
            self.take()
            self.enter()
            operand = self.unary()
            self.depth -= 1
            if not self.evaluate:
                return 0
            return _check(-operand if text == "-" else ~operand if text == "~" else operand)
        return self.atom()

    def enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ParseError(f"the expression is nested more than {MAX_DEPTH} levels deep")

    def atom(self) -> int:
        kind, text, value = self.take()
        if kind == "value":
            return value
        if kind == "name":
            return 0  # never evaluated: the parser only checks the syntax of symbolic expressions
        if kind == "op" and text == "(":
            self.enter()
            result = self.binary(0)
            self.depth -= 1
            if self.take()[1] != ")":
                raise ParseError("a '(' has no matching ')'")
            return result
        if kind == "end":
            raise ParseError("the expression ends too early")
        raise ParseError(f"unexpected {text!r} in the expression")


def _for_binary_ninja(tokens: list[tuple[str, str, int]]) -> str:
    parts = []
    for kind, text, value in tokens:
        if kind == "value":
            parts.append(f"-{-value:#x}" if value < 0 else f"{value:#x}")
        elif kind == "name" and not text.startswith("$") and _BARE_SYMBOL.fullmatch(text) is None:
            parts.append(f'"{text}"')
        else:
            parts.append(text)
    return " ".join(parts)


def parse_int_expression(text: Union[str, bytes, bytearray]) -> int:
    """The value of the expression in ``text`` (see the module documentation).

    Raises :class:`SymbolicExpression` when the expression is well formed but names a
    symbol, and :class:`ParseError` for anything else that cannot be evaluated.
    """
    if isinstance(text, (bytes, bytearray)):
        if len(text) > MAX_LITERAL_LENGTH:
            raise ParseError(f"input longer than {MAX_LITERAL_LENGTH} characters")
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ParseError("only ASCII characters can appear in a value") from None
    if not isinstance(text, str):
        raise ParseError(f"expected text, not {type(text).__name__}")
    if len(text) > MAX_LITERAL_LENGTH:
        raise ParseError(f"input longer than {MAX_LITERAL_LENGTH} characters")
    stripped = text.strip(_SPACE)
    if not stripped:
        raise ParseError("no value was entered")
    try:
        return parse_int_literal(stripped)
    except ParseError as literal_error:
        first_error = literal_error
    tokens = _tokenize(stripped)
    if len(tokens) == 1 and tokens[0][0] != "name":
        raise first_error
    names = [word for kind, word, _ in tokens if kind == "name"]
    parser = _Parser(tokens, evaluate=not names)
    value = parser.binary(0)
    if parser.position != len(tokens):
        raise ParseError(f"unexpected {parser.peek()[1]!r} in the expression")
    if names:
        unsupported = sorted({word for kind, word, _ in tokens if kind == "op" and word not in _SYMBOLIC_OPERATORS})
        if unsupported:
            raise ParseError(f"{' and '.join(unsupported)} cannot be combined with symbol names")
        raise SymbolicExpression(
            f"the expression names the symbol {names[0][:64]!r}", _for_binary_ninja(tokens), tuple(dict.fromkeys(names))
        )
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise ParseError("the value of the expression is outside the 64-bit range")
    return value
