# Quick Actions

Commands for the constant or variable under the cursor, made to be bound to keys:
cycle how a constant is displayed, show 0 and 1 as `FALSE` and `TRUE`, change the
value of a constant, and step through the uses of a variable.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`), or copy (or
clone) this repository into the Binary Ninja user plugin directory (`Plugins > Open
Plugin Folder...`) and restart Binary Ninja. It needs Binary Ninja build 10601 or later
with Python 3 and no other packages.

## Commands

The commands are listed under **Plugins > Quick Actions**, in the right-click menu and
in the command palette (search for "constant" or "variable"). **Quick Actions does not
assign any keys itself**: bind the commands you want in **Edit > Keybindings**
(**Binary Ninja > Preferences > Keybindings** on macOS; search for "Quick Actions").

| Command | What it does |
| --- | --- |
| Plugins > Quick Actions > Cycle Constant Display Forward | Shows the constant under the cursor in the next display of the cycle below. |
| Plugins > Quick Actions > Cycle Constant Display Backward | Shows it in the previous display of the cycle. |
| Plugins > Quick Actions > Display Constant as BOOL | Shows a constant equal to 0 or 1 as `FALSE` or `TRUE`. |
| Plugins > Quick Actions > Reset Constant Display | Gives the constant Binary Ninja's default display again. |
| Plugins > Quick Actions > Choose Constant... | Picks which constant of the disassembly instruction the four commands above change. |
| Plugins > Quick Actions > Edit Constant... | Asks for a new value and patches the instruction. |
| Plugins > Quick Actions > Next Variable Use | Moves the cursor to the next use of the variable under the cursor. |
| Plugins > Quick Actions > Previous Variable Use | Moves the cursor to the previous use of that variable. |
| Plugins > Quick Actions > Choose Variable to Follow... | Picks which variable used at the cursor the two commands above follow. |

### Which constant or variable

With Binary Ninja's UI, every command looks at the token under the cursor first:

* On an integer token, the display commands and Edit Constant use that constant
  directly. This works in disassembly and in IL views (Low, Medium and High Level IL
  and Pseudo C). A constant that exists only in the IL (a folded or combined value)
  can be cycled, shown as BOOL and reset there; it is set on its IL line. The command
  never changes a different constant instead: an IL constant that can be found neither
  on its IL line nor in the disassembly instruction is refused with a message ("the
  constant 0x55 under the cursor cannot be found on its HLIL line, and the instruction
  'mov eax, 0x1' at 0x401000 does not have it; nothing was changed"), and Display
  Constant as BOOL on a constant other than 0 or 1 says so rather than picking another
  constant of the instruction. In disassembly, an integer token the instruction does
  not show (which should not happen) brings up the list of its constants, even when
  there is only one.
* On a variable token, Next and Previous Variable Use follow that variable. On a global
  data symbol (`data_4010a0`, `g_count`), they step through the instructions of the
  current function that reference it.
* The function shown in the view is the one changed, also where several functions
  share the instruction; display changes are applied to every function containing the
  instruction, so they show wherever you look at it. Instructions are decoded with the
  architecture of their basic block (ARM/Thumb interworking), and a cursor inside the
  bytes of an instruction (hex or linear view) means that instruction.

When the cursor is not on a token (or the command is run from a script), an instruction
with more than one constant (for example a displacement and an immediate) gets a list
that shows the instruction text and numbers the disassembly operands. The display
commands keep the answer while you keep pressing them at that instruction; any other
command, or a display command at another instruction, forgets it. **Choose Constant...**
asks again and switches to another constant.

### Display cycling

The default cycle is

`hex` → `signed_hex` → `signed` → `unsigned` → `complement_hex` → `complement_dec` →
`char` → `inverted_char` → `binary` → `octal` → `float` → `double` → `enum`

and then back to `hex`. Each step sets one of Binary Ninja's integer display types:

| Step | Binary Ninja display type | Example |
| --- | --- | --- |
| hex | Unsigned hexadecimal | `0xfffffff0` |
| signed_hex | Signed hexadecimal | `-0x10` |
| signed | Signed decimal | `-16` |
| unsigned | Unsigned decimal | `4294967280` |
| complement_hex | Unsigned complement hexadecimal | `~0xf` |
| complement_dec | Unsigned complement decimal | `~15` |
| char | Character constant | `'ABCD'` |
| inverted_char | Inverted character constant | `'\x7fELF'` for `0x464c457f` |
| binary | Binary | `0b101` |
| octal | Unsigned octal | |
| float, double | Float (4-byte operands), Double (8-byte operands) | `1.0` for `0x3f800000` |
| enum | Enumeration, using the `QA_BOOL` type described below | `TRUE` |

`signed_octal` and `pointer` can be added through the setting below.

**Every press changes what the constant shows.** Steps that do not apply to the
constant are skipped: the complement displays when its top bit is clear, `char` when its
bytes are not characters (file magics such as `'\x7fELF'` are), `inverted_char` for
single bytes, `float` and `double` for other operand sizes or for bit patterns that are
not plausible floats, and `enum` for values other than 0 and 1. When two displays
render the same text, only the first is kept (`signed` and `unsigned` are the same for
`0x10`; so are `hex` and `signed_hex`), and the display already on screen is never
"chosen" again: from the default display of `0x10` (which already reads `0x10`) the
first press goes straight to `signed`, and a `[rbp-0x8]` displacement (which reads
`-0x8`) continues after `signed_hex`. A display chosen elsewhere is picked up exactly:
every Binary Ninja display type has its own place in the cycle.

The `enum` step defines the type `QA_BOOL` in the file the first time it is used (the
log and status bar say so). Leave `enum` out of `quick_actions.displayCycle` to keep the
cycle free of that side effect. When a constant was shown with one of your own
enumerations, the message mentions it, and for the rest of the session the cycle's
`enum` step shows that enumeration again (for any value) instead of `QA_BOOL`. Every
change can be undone.

### Display Constant as BOOL

Defines, the first time it is needed in a file, a 4-byte enumeration type named
`QA_BOOL` with the members `FALSE = 0` and `TRUE = 1`, and displays the constant with
it. The type appears in the Types view and is saved with the database. The name is not
`BOOL` because platform type libraries already use `BOOL` for an integer typedef. If a
type called `QA_BOOL` already exists and is not exactly this enumeration, the command
changes nothing and says why. A constant other than 0 or 1 is refused with a message.

### Edit Constant

The prompt shows the constant, its operand size and the range of values that size can
hold, and starts with the current value. It accepts

* decimal (`42`, `-16`), hexadecimal (`0x2a`), binary (`0b101010`), octal (`0o52`), with
  single underscores between digits as in Python (`0x1000_0000`);
* character constants of up to eight characters: `'A'`, `'\n'`, `'\x41'`, `'\101'`,
  `'RIFF'`. Several characters pack as C multi-character constants do (`'AB'` is
  `0x4142`); with the prefix `le` they pack in little-endian memory order, so
  `le'\x7fELF'` is `0x464c457f`, the value an x86 instruction compares the first four
  bytes of an ELF file against. The escapes are `\a \b \t \n \v \f \r \" \' \? \\`,
  `\xHH` and octal `\N` to `\377`;
* expressions with `+ - * / % << >> & | ^ ~` and parentheses (`0x1000+0x20`, `1<<12`,
  `~0xf`); division truncates toward zero, as in C;
* symbols, evaluated by Binary Ninja: `memcpy`, `sub_401000+4`, `data_4010a0`,
  `std::vector<int>::size` (template arguments are part of the name), and anything else
  in double quotes (`"operator<<"`, `"?Foo@@YAXXZ"`). Numbers in such an expression are
  read as written (decimal stays decimal), and shifts cannot be combined with symbols.
  A name Binary Ninja's parser cannot read bare (or one holding `<` or `>`, which that
  parser also uses as operators) is handed to it in double quotes, which it always
  reads as a symbol. A bare word made only of hex digits (`add`, `beef`, `cafe`) is accepted only
  when a symbol or section of that name exists; otherwise it is refused with a hint to
  write `0xadd`, because Binary Ninja's own parser would read it as a hexadecimal
  number although unprefixed numbers mean decimal here.

Values must lie between -2^63 and 2^64 - 1. A value that cannot be read is explained
and the prompt opens again with your text, so a typo does not end the command.

The new value is stored in one of three ways, and the bytes are only written once the
architecture disassembles the result to the same instruction with only that constant
changed (same mnemonic, registers, punctuation and other constants; a displacement may
change its sign, `[rbp-0x8]` becoming `[rbp+0x20]`):

1. **In place, in a byte-aligned field.** The constant's bytes are located as a 1, 2, 4
   or 8-byte field (little- or big-endian, following the architecture), taking zero and
   sign extension into account, and rewritten. On x86-64, `add esp, 0x10` (`83 c4 10`)
   can become `add esp, 0x7f` this way, but not `add esp, 0x80`: the field is
   sign-extended, so `0x80` would read back as `0xffffff80`.
2. **In place, in a bit field.** Otherwise the instruction's bits are probed: each bit
   is flipped and the result disassembled, which reveals the bits holding the
   constant, their scale and any PC-relative bias. This covers AArch64 `MOVZ`/`MOVK`
   and `ADD` immediates (including the `LSL #12` form), scaled branch offsets, RISC-V
   split immediates, x86 `call`/`jmp` targets and RIP-relative displacements, and ARM
   modified immediates (searched exhaustively). Instructions up to 16 bytes are probed.
3. **Re-assembled.** If neither is possible and the setting below is on, the
   instruction text with the new value is assembled with the architecture's assembler.
   Because this can change the encoding (a 5-byte `jmp` may become a 2-byte short jump
   plus NOPs), Quick Actions first shows the old and new bytes and asks; the question
   can be turned off. A result longer than the original instruction is refused, so the
   following instructions are never overwritten. A shorter one is padded with NOPs: on
   x86 with Intel's recommended multi-byte NOPs (`0f 1f 00`, `0f 1f 44 00 00`, ...), so a
   gap shows as one `nop` line rather than several. Built-in NOP encodings also cover
   AArch64, ARMv7 and Thumb-2 (both byte orders), MIPS, PowerPC and RISC-V; for other
   architectures the architecture's own `convert_to_nop` is used.

The write, and moving the constant's display type to the new value (a constant shown
as signed decimal stays signed decimal; `QA_BOOL` is kept only for 0 and 1), are a
single undo step, and the bytes are read back afterwards; a short or mismatching write
is reverted. Binary Ninja does not write over relocated bytes, so a constant whose own
bytes a relocation covers is refused with a message before you are asked for a value.
In an instruction whose other bytes are relocated (an absolute address operand in
32-bit x86 code, such as `mov dword [g_flag], 0x1`), the constant can still be edited:
only the bytes that change are written, and an edit that would change relocated bytes,
or need re-assembly, is refused.
Edit Constant changes the disassembly instruction: in an IL view, the constant under
the cursor is used when the instruction has it. When it exists only in the IL, the
status bar and the top of the prompt say so ("Note: 0x2a exists only in the MLIL; Edit
Constant changes the disassembly instruction 'mov eax, 0x1' at 0x401000."), and the
instruction's own constant is offered (with a list naming the same remark when it has
several). Re-assembly needs an assembler for the architecture.

Because probing the bits can disassemble the instruction a few thousand times, Edit
Constant runs as a background task; its prompts and questions appear as usual.
Cancelling the task while it searches for an encoding stops the search, and nothing is
written. While it runs, a second Edit Constant in the same file is refused with a
message.

### Variable navigation

Uses the variables of Medium Level IL or High Level IL. With the default setting
(`auto`) that is the IL you are looking at: High Level IL in High Level IL and Pseudo C
views, Medium Level IL everywhere else. The variable is the one under the cursor; when
the cursor is not on a variable, the variables (and global data variables) referenced
at the cursor are offered, and the one followed last time is kept while the cursor is
where the last step put it. **Choose Variable to Follow...** switches to another one.
A global data variable of a structure or array type is followed through all of its
bytes, so an access to one of its fields (`g_ctx+0x18`) counts as a use of it, and a
cursor on such a field follows the whole variable.

Uses are visited in the order the IL text reads: in High Level IL that follows the
structured statements rather than addresses. Several uses at one address (`x = x + 1`)
are visited one by one, and in an IL view the cursor goes to the IL line of the use.
After the last use, navigation wraps around to the first one (and the message says
"wrapped around") unless the setting below is off.

When the function's IL of that level has not been generated yet, it is generated in a
background task (shown in the status bar), which moves the cursor once it is done; for
**Choose Variable to Follow...** the list of variables opens once it is done. With High
Level IL, the first press in a function (and the first after Binary Ninja analyses it
again) also works out the positions of its lines in such a task, because that renders
the function's whole text. The positions are kept for the 8 most recently used
functions of each file until the function is analysed again, so repeated presses do not
render the text each time. A global data variable referenced from more than 4,096
places in the file is looked up in such a task too, the first time it is followed in a
function; its uses in the function are then kept for the 16 most recently followed
globals of each file until the function is analysed again. While such a task runs for
a file, further presses in that file are ignored with a message; the task can be
cancelled, and then the cursor does not move.

### Feedback

Every command is available wherever a file is open, also where it cannot act: Binary
Ninja silently ignores a key whose command is unavailable, so instead the command runs
and says why. Results and failures appear in the log and, with the UI, for a few
seconds in the status bar of the main window ("0x401005: 0x10 is now shown as signed
decimal", "use 3 of 7", "Cycle Constant Display Forward: the instruction at 0x401025
has no integer constant", "Display Constant as BOOL: the instruction at 0x401005 has no
constant equal to 0 or 1", "Next Variable Use: no function contains 0x500000"). The
commands meant for keys never open a dialog for a failure, so a key pressed in the
wrong place does nothing worse than a status message. The commands that open dialogs
anyway (Edit Constant, Choose Constant, Choose Variable to Follow) also show failures
in a message box, for example why an instruction under a relocation cannot be edited.
Nothing is changed when a command fails.

## Settings

| Setting | Title | Default | Effect |
| --- | --- | --- | --- |
| `quick_actions.allowReassembly` | Re-assemble Constants That Do Not Fit | on | Lets Edit Constant re-assemble an instruction when the value cannot be stored in its encoding. |
| `quick_actions.confirmReassembly` | Confirm Re-assembled Edits | on | Shows the old and new bytes and asks before a re-assembled instruction is written. |
| `quick_actions.wrapNavigation` | Wrap Variable Navigation | on | Continues from the first use after the last one, and the other way round. |
| `quick_actions.navigationIL` | Variable Navigation IL | `auto` | `auto` follows the IL of the view; `mlil` and `hlil` always use Medium or High Level IL. |
| `quick_actions.displayCycle` | Constant Display Cycle | the cycle above | The displays the cycle commands step through, in order. Unknown names are ignored with a warning. |

## Limitations

- Re-assembly needs an assembler for the architecture; without one, a value that fits
  neither a byte-aligned field nor a probed bit field cannot be stored.
- Bit fields are probed only in instructions of up to 16 bytes. A field that is not
  linear (such as an ARM modified immediate) is searched exhaustively only when it has
  at most 12 bits.
- High Level IL ordering reads at most 100,000 lines of a function, and the line
  positions are kept for 8 functions per file.
- Navigation follows at most 100,000 uses of one global data variable in a function
  (the status bar then shows the count as "at least"), looks up references to at most
  1 MiB of a global data variable (for a longer one, the 1 MiB around the referenced
  field), checks at most 4,096 addresses referenced by one instruction for global data
  variables, and offers at most 64 global data variables for one instruction. Each
  limit that applies is noted in the log.
- Lifted IL and Mapped Medium Level IL views number their instructions differently
  from Low and Medium Level IL, so there the commands work from the address of the
  cursor line and navigation goes to an address rather than to an exact IL line.

## Prior art

Binary Ninja and other reverse engineering tools already provide features that overlap
with Quick Actions. They are listed here, followed by what Quick Actions adds.

- **Binary Ninja** by [Vector 35](https://binary.ninja/) (commercial). Every display that
  Quick Actions selects is one of Binary Ninja's own integer display types, and Binary
  Ninja 6.0 sets them itself: its **Display as** actions choose a display type directly
  (Binary, Signed and Unsigned Decimal, Hexadecimal and Octal, Character Constant, Float,
  Double, Enum Member and others) or toggle hex/decimal, integer sign, signedness and
  bitwise complement (the documented `0` hotkey toggles hexadecimal and decimal), and its
  Enum Dialog (`m`) shows a constant as a member of a matching enumeration and can create
  a new enumeration. Its Cross References pane lists the Variable References of a
  variable (all of its uses), and `Alt+X` and `Alt+Shift+X` (Option on macOS) navigate to
  the next and previous cross-reference. Its **Patch** menu (Assemble..., Edit Current
  Line, Convert to NOP and others) changes instructions. These actions, and the commands
  of Quick Actions, can be run from the command palette and bound to a key in the
  Keybindings view. Edit Constant relies on Binary Ninja's disassembler, assembler and
  patching API.
- **IDA Pro** by [Hex-Rays](https://hex-rays.com/) (commercial). Its operand type
  commands (hexadecimal, decimal, octal, binary, character, enum member, change sign,
  bitwise negate, most with their own hotkey) set how a constant reads, and its Alt-Up
  and Alt-Down keys search backward and forward for the identifier selected in the
  disassembly
  ([Highlighting identifiers](https://docs.hex-rays.com/user-guide/disassembler/highlighting-identifiers)).
  The display cycle and the variable navigation here follow that keyboard-driven
  workflow.
- **Ghidra** by the [NSA Research Directorate](https://github.com/NationalSecurityAgency/ghidra)
  (Apache-2.0). Its Convert actions show a scalar as signed or unsigned decimal or hex,
  octal, character, binary, float or double, and its Patch Instruction action edits the
  current instruction with an assembler based on the same SLEIGH modeling as its
  disassembler.
- **[Keypatch](https://github.com/keystone-engine/keypatch)** by Nguyen Anh Quynh and
  Thanh Nguyen (GPL-2.0), the Keystone-based assembler plugin for IDA Pro. It
  re-assembles an instruction and can pad it with NOPs up to the next instruction
  boundary; Edit Constant's re-assembly step follows the same idea, using Binary Ninja's
  own assembler.
- **[keypatch_binja](https://github.com/lwerdna/keypatch_binja)** by lwerdna (The
  Unlicense), listed in the Binary Ninja community catalog as "keypatch": a remake of
  Keypatch for Binary Ninja that assembles with Keystone, fills ranges with instructions
  or bytes, and searches for instructions or bytes with regular expressions. Edit
  Constant's re-assembly fallback covers a narrower case (one constant of one
  instruction) and uses Binary Ninja's own assembler.

What Quick Actions adds to these: Cycle Constant Display Forward and Backward step
through the displays named in a setting and skip any display that would not change the
text; Display Constant as BOOL defines the `QA_BOOL` enumeration (`FALSE = 0`,
`TRUE = 1`) when it is needed and applies it; Next and Previous Variable Use step through
the uses of one Medium or High Level IL variable (or of a global within the current
function) in the order the IL text reads, one use at a time and, in an IL view, with the
cursor on the IL line of each use; and Edit Constant changes one constant of an
instruction, keeps the existing encoding when the value fits a byte-aligned field or a
probed bit field, and writes the bytes only after the architecture disassembles the
result to the same instruction with only that constant changed.

No code from these projects is used; this implementation follows the public
documentation of the Binary Ninja Python API, the C language's rules for character
constants (ISO/IEC 9899) and the architecture manuals named in
`quick_actions/core/immediate.py` (Intel SDM, Arm Architecture Reference Manuals,
MIPS32, Power ISA and RISC-V) for its NOP encodings. Quick Actions is not affiliated
with or endorsed by Vector 35, Hex-Rays, the NSA, the Keystone project or the authors
named above.

## Development

The algorithms live in `quick_actions/core/` and use only the Python standard
library; `quick_actions/bn_adapter.py` converts between Binary Ninja objects and the
core, `quick_actions/ui_bridge.py` reads the cursor from the UI (and imports
`binaryninjaui` only when a UI exists), and `quick_actions/plugin.py` registers the
settings and commands. The tests are run as in CI:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

The tests run against fake `binaryninja` and `binaryninjaui` modules in
`tests/fake_binaryninja/`, whose architectures decode a small subset of x86/x86-64,
MIPS32 and AArch64. `tests/test_api_conformance.py` compares the fake's signatures,
dataclass fields and enum values, and the plugin's calls, with the Python sources of an
installed Binary Ninja when one is found, and checks that the `binaryninjaui` names the
UI bridge uses exist in the installed module; otherwise it is skipped.

| Variable | Effect |
| --- | --- |
| `BN_API_PATH` | The directory containing the `binaryninja` package of an installed Binary Ninja, for `tests/test_api_conformance.py` (otherwise the usual install locations are tried). |
| `QUICK_ACTIONS_PERF` | Set to any non-empty value to also check the wall-clock budgets of the fuzz and parser tests (off by default, since shared CI runners are much slower than a dev box). |

## License

The test stand-in in `tests/fake_binaryninja/` mirrors the names, signatures and enum
values of the Binary Ninja Python API
([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api), MIT license,
by Vector 35 Inc.) so that the tests run without Binary Ninja; it is written
independently and copies no code from that repository. `.github/workflows/release.yml`
is the unchanged release workflow of
[Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license, by
Vector 35 Inc.), which invites plugin authors to copy it. No other third-party code or
data is included.

MIT, see [LICENSE](LICENSE).
