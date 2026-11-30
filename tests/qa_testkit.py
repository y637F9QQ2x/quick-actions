"""Shared helpers for the tests: a small x86-64 program and prompt stand-ins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import binaryninja

# (address, encoding, text) of the x86-64 program used by the adapter and plugin tests.
X64_BASE = 0x401000
X64_PROGRAM = (
    (0x401000, "b801000000", "mov eax, 0x1"),
    (0x401005, "83c410", "add esp, 0x10"),
    (0x401008, "c745f810000000", "mov dword [rbp-0x8], 0x10"),
    (0x40100F, "48c7c010000000", "mov rax, 0x10"),
    (0x401016, "6a00", "push 0x0"),
    (0x401018, "c20800", "retn 0x8"),
    (0x40101B, "e8e0ffffff", "call 0x401000"),
    (0x401020, "e900010000", "jmp 0x401125"),
    (0x401025, "90", "nop"),
    (0x401026, "c3", "retn"),
)
X64_CODE = bytes.fromhex("".join(encoding for _, encoding, _ in X64_PROGRAM))

MOV_EAX = 0x401000
ADD_ESP = 0x401005
MOV_MEM = 0x401008
MOV_RAX = 0x40100F
PUSH_0 = 0x401016
RETN_8 = 0x401018
CALL = 0x40101B
JMP = 0x401020
NOP = 0x401025
RETN = 0x401026


@dataclass
class Program:
    bv: Any
    func: Any
    arch: Any

    def read(self, address: int, length: int) -> bytes:
        return self.bv.read(address, length)


def make_program(code: bytes = X64_CODE, arch: Any = None, start: int = X64_BASE) -> Program:
    """A view holding ``code`` at ``start`` as a single function."""
    arch = arch if arch is not None else binaryninja.x86_64_arch()
    bv = binaryninja.FakeBinaryView(code, start=start, arch=arch)
    func = bv.add_function(start, len(code))
    return Program(bv, func, arch)


class Prompts:
    """A scripted chooser and value prompt that record what they were asked."""

    def __init__(self, choices: Sequence[Optional[int]] = (), values: Sequence[Any] = ()) -> None:
        self.choices = list(choices)
        self.values = list(values)
        self.asked: list[tuple[str, list[str]]] = []
        self.value_prompts: list[Any] = []

    def choose(self, prompt: str, labels: Sequence[str]) -> Optional[int]:
        self.asked.append((prompt, list(labels)))
        if not self.choices:
            raise AssertionError(f"unexpected prompt: {prompt} {list(labels)}")
        return self.choices.pop(0)

    def ask_value(self, operand: Any) -> Any:
        self.value_prompts.append(operand)
        if not self.values:
            raise AssertionError("unexpected value prompt")
        return self.values.pop(0)


def never_choose(prompt: str, labels: Sequence[str]) -> int:
    raise AssertionError(f"unexpected prompt: {prompt} {list(labels)}")
