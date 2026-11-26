PLAN
## T-067: Move the quant test fixture out of `src/quant/dequantize.zig`

Task base commit: `101001f` (`git rev-parse --short HEAD` in this session). Every number below was
measured in this session in a scratch copy of this tree at that commit
(`$TMPDIR/gm`, a git repo whose `HEAD` is that tree with these three edits uncommitted), except
where a line says otherwise.

## 1. Goal

Move the GGUF test fixture of `src/quant/dequantize.zig` — the byte-map constants, the two
writer/reader helpers, the `Fixture` struct, `parse_fixture`, `unwritten` and the three `expect_*`
helpers — together with the six `dequantize_rows` tests built on it, into a new file
`src/quant/testing.zig` that only tests use, registered from `src/quant.zig`'s test block. The move
is a byte-for-byte cut and paste: no test name, body, literal or comment is rewritten.

## 2. Assumptions

- The task's inventory is taken literally: the fixture is "the byte-map constants from `attn_name`
  to `fixture_file_bytes`", which in the base file are lines 403-444, and the section that holds
  them runs from the banner at base 391 to the end of the file at base 841. So `fixture_block_bytes`
  (base 131-139) and the five `dequantize` tests that read it (base 141-389) **stay** in
  `dequantize.zig`: they need a buffer size, not a GGUF fixture. `dequantize.zig` then holds
  `dequantize`, `dequantize_rows`, `fixture_block_bytes` with its `comptime` block, and the five
  tests that need no fixture, and it is 452 lines shorter — measured, above the 250 the acceptance
  asks for.
- "Move the `dequantize_rows` tests ... with it, or next to it; the planner decides which, and says
  why": they go **with it**, inside `src/quant/testing.zig`. Reason in §4.3.
- `src/quant/testing.zig` keeps every moved declaration private (no `pub` added), because after the
  move the only callers of the helpers are the six tests in the same file. `src/gguf/testing.zig`
  spells its helpers `pub` only because files outside its area import them (§4.3).
- The change is unstaged/untracked while the acceptance's `HEAD`-based mutation command runs, which
  is how `task.md` spells that command; that is also the state the scratch measurements below were
  taken in.
- `tests/equivalent_mutants.jsonl` needs no edit. The one claim that covers this file —
  `src/quant/dequantize.zig:126`, the `run_end` subtraction — sits at line 126 of the retained
  389 lines, its `original` and `mutated` texts are unchanged, and the post-move run still matches
  it (§6 step 8 measures it). The task lists the file as changeable in case a new survivor needed a
  claim; none does.

## 3. Files

| path | action | lines before → after | diff size (`git diff --numstat`) | appendix |
|---|---|---|---|---|
| `src/quant/testing.zig` | new: the fixture, its helpers, and the six `dequantize_rows` tests | 0 → 462 | new file, 462 lines | Appendix A, whole file |
| `src/quant/dequantize.zig` | modified: keep base lines 1-389, delete 390-841 | 841 → 389 | +0 −452 | Appendix B, diff |
| `src/quant.zig` | modified: register the new file in the area root's test block | 36 → 37 | +1 −0 | Appendix C, diff |

Nothing else changes. `build.zig` and `build.zig.zon` are untouched: the new file is reached through
`src/quant.zig`, which `src/main.zig:27` already roots in a test block and which `tests/golden/`
already roots with `@import("quant")`, so both the `referenced-files` and `registered-files` gates
are satisfied by Appendix C alone (measured: `unreferenced_files` 0, `unregistered_files` 0).

The line arithmetic of the move, so a mis-paste is visible: `dequantize.zig` loses base lines
390-841, 452 lines. Of those, 439 are re-added verbatim as `src/quant/testing.zig` lines 24-462, and
13 are dropped — line 390 (blank), 391-398 (the eight-line `// ---` section banner, whose job the new
file's `//!` header takes), 399 (blank), 400-401 (the two `test-only` imports, which move up into the
new file's import block), 402 (blank). 439 + 13 = 452, and `src/quant/testing.zig` = 23 lines of
header and imports + 439 moved lines = 462.

## 4. Design

### 4.1 Layout of `src/quant/testing.zig` (line map; Appendix A owns the bytes)

| lines | what |
|---|---|
| 1-10 | `//!` module header: what the file is, why nothing in the runtime imports it, and the fixture's two tensors and their padding. Replaces the base's base-391-398 section banner. |
| 12-13 | `const std`, `const assert` |
| 15-19 | the five area imports: `../gguf/model_files.zig`, `../gguf/builder.zig`, `../gguf/file.zig`, `../gguf/tensor_type.zig`, `dequantize.zig` |
| 21-22 | `const Tensor = gguf_model.Tensor;`, `const dequantize_rows = dequantize_module.dequantize_rows;` |
| 24-44 | the 20 byte-map constants (`attn_name` … `fixture_file_bytes`), base 403-423 verbatim |
| 46-63 | the `comptime` block that pins that byte map, base 425-442 verbatim |
| 65-174 | the six documented helpers and `unwritten`, base 444-553 verbatim |
| 175-462 | a blank line and then the six `test` declarations, base 554-841 verbatim; the first opens at 176 and the last closes the file at 462 |

For every moved line: `new_line = base_line − 379`. Checked at four points: base 403 → 24,
base 555 → 176, base 812 → 433, base 841 → 462.

The new file's import and alias block, lines 12-22, is its only text that is not moved verbatim. It
takes base 400-401 (`gguf_builder`, `gguf_file`) up into it unchanged, and re-declares under the same
names the three imports and the one alias the moved code reads but used to get from
`dequantize.zig`'s own top of file: `gguf_model` (base 17) at line 15, `tensor_type_module` (base 18)
at line 18, `const Tensor = gguf_model.Tensor;` (base 28) at line 21, and the new
`dequantize_module` / `dequantize_rows` pair at lines 19 and 22, which is how the new file reaches the
entry point its tests call.

### 4.2 What moves, with its declaration unchanged

No function is added, removed or re-signed. These are the declarations that travel, spelled exactly
as Appendix A holds them, all private:

- `fn write_fixture_data(target: []u8) void` — Appendix A line 71
- `fn build_fixture_file(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8` — line 106
- `const Fixture = struct { file: gguf_file.File, attn: Tensor, norm: Tensor };` — line 117
- `fn parse_fixture(bytes: []const u8, allocator: std.mem.Allocator) !Fixture` — line 128
- `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));` — line 143
- `fn expect_untouched(values: []const f32) !void` — line 147
- `fn expect_attn_rows(values: []const f32, first_row: u64) !void` — line 158
- `fn expect_norm_rows(values: []const f32, first_row: u64) !void` — line 168

`src/quant/dequantize.zig` keeps its two `pub fn`s and their signatures untouched:
`pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void` (line 39) and
`pub fn dequantize_rows(tensor: Tensor, first_row: u64, out: []f32) !void` (line 104), plus
`const fixture_block_bytes: u32 = tensor_type_module.block_bytes_max + 1;` (line 134) with its
`comptime` block (136-139). No constant is renamed and no unit changes.

### 4.3 Why the six tests go into the fixture file, not a file next to it

1. `task.md`: "Move the code; do not rewrite it. Every test keeps its name and its body." Putting
   the tests in a second new file would force `pub` on all eight declarations above and on the
   byte-map constants the tests read directly (`fixture_data_bytes`, `fixture_file_bytes`,
   `attn_rows`, `norm_offset`, `attn_bytes`, `unwritten`) — 14 rewritten declaration lines and a
   public surface with one importer. In one file the move is a cut and paste: Appendix A lines
   24-462 are byte-identical to base lines 403-841 (measured: both ranges md5
   `233df196c5fa747c59fca9180023f12f`).
2. The fixture and the only code that reads it stay one changeable unit: a later task that adds a
   third tensor to the byte map edits the constants, the `comptime` byte map, the writer and the one
   test that walks the gap between the tensors, all in one file.
3. The pattern the task names, `src/gguf/testing.zig`, is about who may import the file ("a file only
   tests import, registered from ... `src/quant.zig`'s test block"), not about where the tests live;
   §5 cites it for the header wording and the registration line, which are the two things Appendix A
   and Appendix C copy from it.

### 4.4 Assertions: the move adds none and drops none

The gate `no-vacuous-asserts` is a hard zero and `assertion-density` is fixed at ≥ 2, so writing an
assert "to cover the move" is the one way this task can fail a gate. Measured both before and after:
`asserts` 545 tree-wide, `density_functions` 256, `assert_density` 2.04296875, `vacuous_asserts` 0.
Inside the two files: base `dequantize.zig` holds 34 lines matching `assert(`; after the move
`dequantize.zig` holds 10 and `testing.zig` holds 24, and 10 + 24 = 34. Invariants the plan asserts
of itself, each a command in §6:

- I1 (the retained head is unchanged): `git show HEAD:src/quant/dequantize.zig | sed -n '1,389p'`
  equals the new `src/quant/dequantize.zig`, byte for byte (§6 step 4).
- I2 (the moved block is unchanged): `git show HEAD:src/quant/dequantize.zig | sed -n '403,841p'`
  equals `sed -n '24,462p' src/quant/testing.zig`, byte for byte (§6 step 4).
- I3 (no fixture symbol survives in the product file): the §6 step 5 grep prints 0.

### 4.5 Registration, and what the mutation run then plants

`src/quant.zig:25-36` is one `test { _ = @import(...); }` block naming ten files in alphabetical
order; Appendix C appends `_ = @import("quant/testing.zig");` after `quant/q8_0.zig` (line 36). That
one line is what makes `referenced-files` and `registered-files` pass and the six tests run: without
it `test_ok` still prints success while six `test` declarations stop being compiled, and the
`tests` metric drops by 6, failing the `tests-never-shrink` gate.

The seven fixture constants the mutation tool can plant a `limit` mutant on are the seven
container-scope `const name: T = <number>;` lines of the moved block. The analyzer's own output on
the moved file (`$analyzer --mutants src/quant/testing.zig`) lists them at Appendix A lines 30, 31,
33, 34, 35, 38 and 40 (`attn_row_bytes`, `attn_rows`, `norm_offset`, `norm_row_bytes`, `norm_rows`,
`padding_fill`, `attn_info_bytes`). Six of them break the `comptime` byte map at Appendix A 46-63,
which checks each against `gguf/tensor_type.zig`'s table or against the sum of its neighbours, so the
build refuses them and the tool counts them as not compiling. The seventh, `padding_fill` at line 38,
is killed by the two literal needles at Appendix A 200-201
(`expectEqual(@as(u8, 0xEE), gap_first)` and `… gap_last)`), which read the byte off the parsed file
and never name the constant. Measured, §6 step 9: the round-style whole-diff run reports
"1 of 1 mutants killed", "6 did not compile and count for nothing; 5 s", "No mutant survived."

## 5. Template

- `src/gguf/testing.zig:1-6` — the `//!` header of a fixture file: what it builds, and the closing
  sentence "Tests are its only callers, as they are `gguf/builder.zig`'s: nothing in the runtime
  imports this file, …". Appendix A lines 1-10 follow that shape and name this area's two entry
  points instead.
- `src/gguf/testing.zig:25-36` — a fixture writer's shape: a `/// Test helper:` doc comment naming
  the precondition, then the function. Every moved helper already carries that comment (Appendix A
  lines 65, 102, 123, 145, 155, 166), which is also what keeps the mutation tool out of their bodies.
- `src/gguf.zig:44-45` — the registration line to copy:
  `test {` / `    _ = @import("gguf/testing.zig");`, in the area root's block of `_ = @import(...)`
  lines. Appendix C is the same line for `quant/testing.zig`.

Appendix A is the whole validated file, so the implementer pastes it rather than rebuilding it.

## 6. Steps

Each Check is a command and the number it printed in the scratch tree. Run them in order; the change
stays unstaged and untracked through step 8, which is the state the acceptance's `HEAD` command
assumes.

1. Write Appendix A to `src/quant/testing.zig`, byte for byte.
   Check: `wc -l src/quant/testing.zig` → `462`; `awk 'length > 100 {print FNR" "length}' src/quant/testing.zig` prints nothing; `zig fmt --check src/quant/testing.zig` prints nothing.
2. Apply Appendix B (`git apply`) to `src/quant/dequantize.zig`: the file becomes base lines 1-389.
   Check: `wc -l src/quant/dequantize.zig` → `389`; `tail -1 src/quant/dequantize.zig` → `}`.
3. Apply Appendix C (`git apply`) to `src/quant.zig`.
   Check: `grep -c 'quant/testing.zig' src/quant.zig` → `1`; `wc -l src/quant.zig` → `37`.
4. Prove the move is a move.
   Check: both commands print nothing —
   `diff <(git show HEAD:src/quant/dequantize.zig | sed -n '1,389p') src/quant/dequantize.zig` and
   `diff <(git show HEAD:src/quant/dequantize.zig | sed -n '403,841p') <(sed -n '24,462p' src/quant/testing.zig)`.
5. Prove no fixture symbol is left in the product file and that the kept one is still used.
   Check: `grep -c 'attn_\|norm_\|fixture_data\|fixture_infos\|fixture_file_bytes\|parse_fixture\|build_fixture_file\|write_fixture_data\|expect_attn_rows\|expect_norm_rows\|expect_untouched\|unwritten\|padding_fill\|Fixture' src/quant/dequantize.zig` → `0`;
   `grep -c 'fixture_block_bytes' src/quant/dequantize.zig` → `4` (the constant, its `comptime` pin, and the two tests that size their buffers with it).
6. `zig build test`. Check: exit status 0. Read the status, not the log: the golden tests print their
   expected mismatch lines to stderr, and Zig then prints `failed command: … --listen=-` while still
   exiting 0 (11 such lines on the base tree, 0 on a warm cache). A passing run prints no test counts.
7. `fitness/run.sh . "$TMPDIR/f"`. Check: `### Fitness: all gates pass`, and the rows
   `tests` 459, `assert_density` 2.04296875, `vacuous_asserts` 0, `usize_count` 0,
   `unregistered_files` 0, `unreferenced_files` 0, `layer_violations` 0, `import_cycles` 0,
   `line_length_max` 100, `loc` 24451 (§8).
8. The acceptance's own run, the file the task names, ~230 s:
   `bash fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`.
   Check: the table reads "### Mutation: 24 of 25 mutants killed (all of `src/quant/dequantize.zig`)"
   and "1 did not compile and count for nothing", then "No mutant survived.", then exactly one
   "Claimed equivalent" line for `src/quant/dequantize.zig:126` (the existing claim). The base tree
   prints "25 of 26" and "7 did not compile"; the four-line drop in planted mutants and the six-line
   drop in not-compiling mutants is the fixture leaving the file (§4.5).
9. The run the round runs — the whole diff, seconds:
   `bash fitness/mutate.sh . "$TMPDIR/m2" HEAD`.
   Check: "### Mutation: 1 of 1 mutants killed (lines changed since `HEAD`)", "6 did not compile and
   count for nothing; 5 s", "No mutant survived." A survivor here is a real gap in the moved tests:
   stop and report it, do not claim it equivalent.
10. `zig fmt --check src` and `git diff --numstat` → `1 0 src/quant.zig`, `0 452 src/quant/dequantize.zig`, and `src/quant/testing.zig` untracked at 462 lines.

## 7. Tests

No test is added, and no test's name or body changes: the 11 `test` declarations of
`src/quant/dequantize.zig` become 5 there and 6 in `src/quant/testing.zig`, and tree-wide `tests`
stays 459 (§6 step 7). The six that move, by name, with what each pins (Appendix A owns their bodies):

1. `the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes` —
   Appendix A line 176. The fixture's own shape read back off the parsed file (tensor byte counts,
   both `info.offset`s, `data_start`, the file length), plus the two literal `0xEE` gap needles
   (lines 200-201), plus the Q8_0 block seam at `row[31]` and `row[32]`.
2. `several rows at once come back contiguous, in the tensor's own order` — line 221. The row seam of
   a 68-byte stride at `pair[63]`/`pair[64]`, the whole three-row tensor in one call, the same run
   from row 1, the 512-byte f32 stride seam at 127/128, and the empty `out`.
3. `rows past the tensor's last row are refused, and leave out untouched` — line 264. Both sides of
   the first range guard in both formats, both sides of the run guard, three far row indices
   (`1 << 32`, `1 << 40`, `maxInt(u64)`), and the empty-`out` boundary at the tensor's end index
   accepted and one past it refused — each refusal followed by `expect_untouched` over a buffer
   prefilled with `unwritten`.
4. `an out that is not a whole number of rows is refused before the range is read` — line 340.
   `out` lengths 63, 65, 1 against a 64-element row and 127, 129 against a 128-element row, and the
   order pin in both directions on one input: `first_row` of `maxInt(u64)` with a 1-element `out`
   answers `NotWholeRows`, the same row index with a whole row answers `RowOutOfRange`.
5. `a corrupt row is refused as a row, before out or the range is read` — line 388. Three hand-edited
   infos (63 elements → `NotBlockAligned`, `row_elements_max + 32` → `TooManyElements`, 0 elements →
   `NotWholeRows`), each handed a 1-element `out` **and** `first_row` 99 so the earlier guard's answer
   is the one that comes back, and the same bytes and row index with a whole row answering
   `RowOutOfRange` so those three refusals are not the range's.
6. `the rows of a tensor are the rows of the bytes handed with it` — line 433. A `Tensor` whose `data`
   is windowed to one row, to one byte short of a row, and the empty run at the window's end.

The five that stay in `dequantize.zig` are untouched (base 141, 239, 260, 271, 294): the byte counts
one over and one under each format's price, the size-before-row answer order, the empty row for every
enum name, the byte-order dispatch, and the block formats' own dequantizers.

The checks that separate a right move from a wrong one, each named above with the failure it catches:

7. `tests` 459 before and after (§6 step 7). The negative space: register the file and forget a
   `_ = @import(...)` line, and `test_ok` stays 1 while `tests` falls to 453 and
   `registered-files` fails; the six tests are then compiled by nothing.
8. The two byte-diffs of §6 step 4. The negative space: reformat a comment, rewrap a line, or
   re-order a constant and `diff` prints it.
9. `grep -c '\busize\b'` over `src/quant/testing.zig` → 0 and over `src/quant/dequantize.zig` → 0.
   The gate `explicit-int-sizes` is `no_increase` from 0, so a `usize` copied into the new file (a
   `.len` bound named `usize`) fails the round; the moved code names only `u64`, `u32` and `u8`.
10. `awk 'length > 100' src/quant/testing.zig` prints nothing. Negative space, measured in this
    session: the first paste of the import block put `tensor_type_module` at 103 columns with its
    trailing comment and `fitness/run.sh` printed `**FAIL**` on `line-length` with the offender
    `src/quant/testing.zig:18 is 103 columns`. Appendix A is the fixed file.
11. The two mutation runs of §6 steps 8 and 9: `mutants_survived` 0 for both, and no new claim in
    `tests/equivalent_mutants.jsonl`. Negative space for the acceptance's first clause: the base
    tree plants 33 mutants in `src/quant/dequantize.zig` and 7 of them do not compile because they
    sit on fixture constants; after the move it generates 26 and the fixture constants are not there
    to be mutated, while the round's whole-diff run plants the seven in `src/quant/testing.zig`,
    where six fail to compile and one is killed (§4.5, §8).
12. `grep -c 'assert('` → 10 in `dequantize.zig`, 24 in `testing.zig`, summing to the base file's 34.
    A dropped `comptime` byte map or a lost helper assert shows up as a sum below 34 with every gate
    still green.

## 8. Fitness risks

Rows are `fitness/manifest.json`'s `op`, `gate` and `description`, then the `previous` and `result`
columns of this session's scratch runs (`fitness/run.sh` on the base tree, then on the moved tree).

| fitness function | metric | op / gate | previous | after the move | result |
|---|---|---|---|---|---|
| tests | test_ok | `== 1`, gate | 1 | 1 | pass |
| tests-never-shrink | tests | `no_decrease`, gate | 459 | 459 | pass |
| registered-files | unregistered_files | `<= 0`, gate | 0 | 0 | pass |
| referenced-files | unreferenced_files | `<= 0`, gate | 0 | 0 | pass |
| layering | layer_violations | `<= 0`, gate | 0 | 0 | pass |
| no-import-cycles | import_cycles | `<= 0`, gate | 0 | 0 | pass |
| no-vacuous-asserts | vacuous_asserts | `<= 0`, gate | 0 | 0 | pass |
| assertion-density | assert_density | `>= 2`, gate, fixed | 2.04296875 | 2.04296875 | pass |
| explicit-int-sizes | usize_count | `no_increase`, gate, fixed | 0 | 0 | pass |
| line-length | line_length_max | `<= 100`, gate, fixed | 100 | 100 | pass |
| function-length | fn_lines_max | `<= 70`, gate, fixed | 65 | 65 | pass |
| no-history-comments | history_refs | `<= 0`, gate | 0 | 0 | pass |
| parse-errors | parse_errors | `<= 0`, gate | 0 | 0 | pass |
| format | fmt_ok | `== 1`, gate | 1 | 1 | pass |
| real-model-inspect | inspect_real_ok | `== 1`, gate | 1 | 1 | pass |
| fuzz | fuzz_ok | `== 1`, gate | 1 | 1 | pass |
| fuzz-coverage | fuzz_edges | `track`, advisory | 824 | 824 | pass (it tracks the Zig cache, not this change) |
| no-surviving-mutants | mutants_survived | `<= 0`, gate | 0 | 0 | pass |
| size | loc | `track`, advisory | 24439 | 24451 | pass |

How this change could break each, and what stops it:

- **tests-never-shrink** is the gate this task can fail most easily, and it fails in the *quiet*
  direction: an unregistered file still builds, and `zig build test` still exits 0 while six
  declarations are compiled by nothing. Appendix C's one line is the whole defence; §6 step 7 pins
  the number at 459 and §7 item 7 names the 453.
- **registered-files / referenced-files**: the new file is imported exactly once, from
  `src/quant.zig:36`, matching the `src/gguf.zig:45` pattern §5 cites. A second registration (also
  importing it from `src/main.zig`) is not needed and the `registered-files` check is satisfied by
  the area root alone.
- **layering / no-import-cycles**: `src/quant/testing.zig` imports only `../gguf/…` (below `quant`)
  and `dequantize.zig` in its own area; nothing imports `testing.zig` but the area root, so there is
  no cycle. Measured 0 and 0.
- **line-length**: the risk of pasting an import block with a trailing comment; §7 item 10 records the
  103-column failure this session measured, and Appendix A is the version that measures 100 again.
- **no-vacuous-asserts / assertion-density**: both are unchanged because the move adds no assertion
  and the gate is a hard zero. Adding asserts to "justify" the move is out of scope (§9).
- **explicit-int-sizes**: `usize_count` has held at 0 since T-094 and the gate is `no_increase` from
  0. Appendix A contains no `usize` token (§7 item 9).
- **mutation**: the acceptance's run plants nothing in fixture code because the fixture is gone from
  the file; the round's whole-diff run plants the seven `limit` mutants in the new file, six of
  which cannot compile (the `comptime` byte map) and one of which a test literal kills. Nothing here
  needs a new entry in `tests/equivalent_mutants.jsonl`; the existing `dequantize.zig:126` claim is
  still matched after the move (measured in §6 step 8's expected output).
- **function-length**: the biggest function stays `dequantize_rows` at 65 lines; the moved helpers are
  each under it, and nothing is re-split.
- **size / loc** is advisory: 24439 → 24451, the new header and imports against the dropped banner.

After the whole change, in the scratch tree (`fitness/run.sh` on `$TMPDIR/gm`, all gates passing):

```fitness-prediction
{"files": 57, "functions": 334, "tests": 459, "loc": 24451, "fn_lines_max": 65, "line_length_max": 100, "asserts": 545, "assert_density": 2.04296875, "density_functions": 256, "recursive_fns": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "inspect_real_ok": 1, "fuzz_ok": 1, "mutants_planted": 1, "mutants_killed": 1, "mutants_survived": 0, "mutants_equivalent": 0, "mutation_score": 1}
```

The four `mutants_*` and `mutation_score` values are the whole-diff run of §6 step 9 (`base = HEAD`,
the three files of §3), not the file-named run of step 8; that is the run `fitness/run.sh` does when
`FITNESS_MUTATION_BASE` is set. `fuzz_edges` is left out: it is Zig's corpus-dependent edge count
(843 in `fitness/history.jsonl`, 824 in both of this session's runs) and it tracks the cache, not
this change.

## 9. Out of scope

- Do not move `fixture_block_bytes` (base 131-139) or any of the five `dequantize` tests that use it;
  do not touch `dequantize`, `dequantize_rows`, or any file outside the three of §3.
- Do not rewrite the moved code: no renaming, no `pub` added to any helper or constant, no reflowing
  or rewording of a comment, no re-ordering of constants, no changing a literal, no `// ---` banner
  kept or re-added, no second file for the tests. §6 step 4 fails if the text differs.
- Do not merge this fixture with `src/gguf/testing.zig` or with `src/model/config.zig`'s
  `build_fixture`: `task.md` records that decision as already taken.
- Do not touch `tests/`, `bench/`, `build.zig`, `build.zig.zon`, `docs/`, `fitness/`, `BACKLOG.md`,
  `README.md`, or `tests/equivalent_mutants.jsonl` — measured: no run of §6 needs a new claim, and
  adding one for a mutant that does not survive hides it from `no-surviving-mutants`.
- Do not add tests, asserts, doc comments or a registration anywhere other than
  `src/quant.zig:36`.
- No mutation run without a base revision: `fitness/mutate.sh . <out>` with no base mutates all of
  `src/` and `tests/` (~500 s, the watchdog's stall). Only the two runs of §6 steps 8 and 9.
- No report file other than the implementer's own `round-N/implementer.md`; do not write a plan, a
  retro, or a `factory/runs/` file.

## Appendix A — `src/quant/testing.zig`, whole file (462 lines)

The new file as the scratch tree holds it (`$TMPDIR/gm/src/quant/testing.zig`, 462 lines, `zig fmt --check` clean, `zig ast-check` clean, `zig build test` green with it). Lines 24-462 are base `src/quant/dequantize.zig` lines 403-841 byte for byte; lines 12-22 are the import and alias block of §4.1; lines 1-10 are the module header. Write it verbatim.

```zig
//! The GGUF fixture that every test of the row entry point builds its tensors on: one whole small
//! shard written by `gguf/builder.zig`, the byte map of its two tensors, the helpers that write it
//! and read it back, and the tests themselves. Tests are its only callers, as `gguf/builder.zig`'s
//! are: nothing in the runtime imports this file, and the runtime reaches the same entry point
//! through `quant/dequantize.zig`. Every tensor these tests hand to `dequantize_rows` is read back
//! out of a whole GGUF built here and parsed by `gguf/file.zig`, the way `gguf/model_files.zig`'s
//! tests build theirs, and then looked up by name through that file's `find_tensor`, so what
//! arrives has the shape the model's own tensor lookup hands out. The fixture is two tensors of two
//! formats — a `q8_0` one and an `f32` one — with padding between them, because that padding is
//! exactly what a row stride must not read. Units: bytes.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // the shard lookup these tests read with
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the writer these tests use
const gguf_file = @import("../gguf/file.zig"); // test-only: the reader they read back with
const tensor_type_module = @import("../gguf/tensor_type.zig");
const dequantize_module = @import("dequantize.zig"); // the entry point these tests call

const Tensor = gguf_model.Tensor; // the `model_files` pair of one tensor: info plus its bytes
const dequantize_rows = dequantize_module.dequantize_rows;

const attn_name: []const u8 = "attn.weight"; // 11 bytes
const norm_name: []const u8 = "norm.weight"; // 11 bytes too, so both infos cost the same
const attn_dims = [_]u64{ 64, 3 }; // .q8_0: 64 elements a row, 3 rows
const norm_dims = [_]u64{ 128, 2 }; // .f32: 128 elements a row, 2 rows

const alignment: u64 = gguf_file.alignment_default; // 32, the alignment this file writes
const attn_row_bytes: u64 = 68; // two Q8_0 blocks of 34 bytes
const attn_rows: u64 = 3; // rows of attn.weight; its last row index is one under this
const attn_bytes: u64 = attn_rows * attn_row_bytes; // 204
const norm_offset: u64 = 224; // the next multiple of `alignment` past 204
const norm_row_bytes: u64 = 512; // 128 F32 elements, four bytes each
const norm_rows: u64 = 2; // rows of norm.weight; its last row index is one under this
const norm_bytes: u64 = norm_rows * norm_row_bytes; // 1024
const padding_bytes: u64 = norm_offset - attn_bytes; // 20, between the tensors, in neither
const padding_fill: u8 = 0xEE; // what fills that gap and nothing else in the data section
const fixture_data_bytes: u64 = attn_bytes + padding_bytes + norm_bytes; // 1248
const attn_info_bytes: u64 = 51; // 8 + 11 of name + 4 + 2 * 8 of dims + 4 + 8
const fixture_infos_bytes: u64 = 24 + 2 * attn_info_bytes; // header and two infos, no entry
const fixture_pad_bytes: u64 = alignment - fixture_infos_bytes % alignment; // 2 to reach the pad
const fixture_data_start: u64 = fixture_infos_bytes + fixture_pad_bytes; // 128
const fixture_file_bytes: u64 = fixture_data_start + fixture_data_bytes; // 1376

comptime {
    // The fixture's byte map, each number against a source other than the one that defines it:
    // the two row prices come from `gguf/tensor_type.zig`'s table, the data start from the
    // rounding rule `data_start` applies, and the file length from the two sections it holds.
    assert(attn_row_bytes == 2 * @as(u64, tensor_type_module.block_bytes(.q8_0)));
    assert(norm_row_bytes == 128 * @as(u64, tensor_type_module.block_bytes(.f32)));
    assert(attn_bytes == 204); // 3 rows of 68 bytes
    assert(norm_bytes == 1024); // 2 rows of 512 bytes
    assert(padding_bytes == 20); // padding belongs to no tensor, so it is counted on its own
    assert(norm_offset + norm_bytes == fixture_data_bytes); // the two tensors tile the section
    assert(attn_bytes < norm_offset); // ... without overlapping each other
    assert(fixture_data_bytes == 1248);
    assert(attn_name.len == 11); // the two names are the same length on purpose,
    assert(norm_name.len == 11); // so one info's 51 bytes is the other's too
    assert(fixture_infos_bytes == 126); // 24-byte header plus two infos, no metadata entry
    assert(fixture_data_start == 128); // the nearest multiple of 32 at or after 126
    assert(fixture_file_bytes == 1376);
}

/// Test helper: the fixture's data section into `target` — `attn.weight`'s 204 Q8_0 bytes, the 20
/// padding bytes, then `norm.weight`'s 1024 F32 bytes. Element `i` of row `r` of `attn.weight` is
/// `(r + 1) * (i % 32)`: each of the row's two blocks holds the signed quants 0 through 31, and
/// the f16 scale of row `r` is `r + 1`, so no two rows agree and a stride of 64 bytes instead of
/// 68 reads the wrong bytes. Element `v` of `norm.weight` is the f32 value `v`, written
/// little-endian, so its 256 elements are 0 through 255 and its last byte is not zero.
fn write_fixture_data(target: []u8) void {
    assert(@as(u64, target.len) == fixture_data_bytes); // Precondition: the whole data section.
    for (0..attn_rows) |row| {
        for (0..2) |block| { // two 34-byte Q8_0 blocks in one 64-element row
            const start: u64 = row * attn_row_bytes + block * 34;
            const scale: f16 = @floatFromInt(row + 1); // 1.0, 2.0 and 3.0 for rows 0, 1 and 2
            const scale_bits: u16 = @bitCast(scale);
            std.mem.writeInt(u16, target[start..][0..2], scale_bits, .little);
            for (0..32) |quant| target[start + 2 + quant] = @intCast(quant);
        }
    }
    @memset(target[attn_bytes..norm_offset], padding_fill);
    for (0..norm_bytes / 4) |element| { // one f32 per element: the value `element` itself
        const value: f32 = @floatFromInt(element);
        const at: u64 = norm_offset + element * 4;
        const bits: u32 = @bitCast(value);
        std.mem.writeInt(u32, target[at..][0..4], bits, .little);
    }
    // Bytes read back off what was just written, at positions derived from the row map rather than
    // typed in. 0x42 is the top byte of the f16 3.0 that scales attn's third row's second block,
    // so an attn row written at the wrong offset moves it. 0x3F is the top byte of the f32 of 1.0
    // — norm's element 1 — and 0x43 that of 255.0, its last element, so a norm section written at
    // the wrong offset moves those. The padding byte is 0xEE, not zero, so a data section that
    // left its gap empty fails the last one.
    assert(target[2 * attn_row_bytes + 34 + 1] == 0x42);
    assert(target[norm_offset + 7] == 0x3F);
    assert(target[norm_offset + norm_bytes - 1] == 0x43);
    // The gap is filled, with a byte that appears nowhere else in the data section.
    assert(target[attn_bytes] == padding_fill);
}

/// Test helper: the fixture GGUF into `buffer`: the header, no metadata entry, the two tensor
/// infos, padding to `gguf_file.alignment_default`, then `data`. `attn.weight` starts at the
/// data section's offset 0 and `norm.weight` at `norm_offset`, so the 20 padding bytes sit inside
/// the data section where a row stride that overshoots a tensor would read them.
fn build_fixture_file(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == fixture_data_bytes); // Precondition: the whole data section.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 2, 0);
    try builder.add_tensor(attn_name, &attn_dims, .q8_0, 0);
    try builder.add_tensor(norm_name, &norm_dims, .f32, norm_offset);
    assert(builder.position == fixture_infos_bytes); // Paired: header and two infos, no entry
    return builder.finish(gguf_file.alignment_default, data);
}

/// The fixture's two tensors as the model's lookup hands them out, plus the parsed `File` whose
/// arrays the caller has to release.
const Fixture = struct {
    file: gguf_file.File,
    attn: Tensor,
    norm: Tensor,
};

/// Test helper: the fixture bytes `bytes`, parsed by `gguf/file.zig` and looked up by name through
/// `gguf/model_files.zig`'s `find_tensor` — one `ModelFiles` holding one parsed shard, the shape a
/// model of one file has. Every tensor the tests below hand to `dequantize_rows` therefore arrives
/// the way a model tensor does: a copied info, and a `data` view that excludes the padding on both
/// sides of it. The caller keeps `bytes` alive and releases the two arrays `parse` allocated.
fn parse_fixture(bytes: []const u8, allocator: std.mem.Allocator) !Fixture {
    const file: gguf_file.File = try gguf_file.parse(allocator, bytes);
    var model: gguf_model.ModelFiles = .{}; // one shard in slot 0; the rest stay empty files
    model.files[0] = file;
    model.shard_count = 1;
    const attn: ?Tensor = gguf_model.find_tensor(&model, attn_name);
    const norm: ?Tensor = gguf_model.find_tensor(&model, norm_name);
    // Precondition: the fixture wrote both names it asks for here.
    assert(attn != null and norm != null);
    return .{ .file = file, .attn = attn.?, .norm = norm.? };
}

/// The bit pattern no value of this fixture can produce: every value its bytes quantize is a small
/// integer, so a slot still holding this one was never written. A NaN never equals itself, so the
/// helper below compares bit patterns rather than values.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: every slot of `values` still holds `unwritten`, so the refusal that preceded this
/// wrote none of them — a partial write shows up here.
fn expect_untouched(values: []const f32) !void {
    assert(values.len > 0); // Precondition: an empty slice says nothing about the write.
    for (values) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), bits);
    }
}

/// Test helper: `values` holds whole rows of `attn.weight` from row `first_row` up, where element
/// `i` of row `r` is `(r + 1) * (i % 32)`. A row read from the wrong bytes, or a run of rows read
/// with a stride of 64 bytes instead of 68, disagrees with this.
fn expect_attn_rows(values: []const f32, first_row: u64) !void {
    assert(values.len % attn_dims[0] == 0); // Precondition: whole rows of 64 elements.
    for (values, 0..) |value, index| {
        const expected: f32 = @floatFromInt((first_row + index / attn_dims[0] + 1) * (index % 32));
        try std.testing.expectEqual(expected, value);
    }
}

/// Test helper: `values` holds whole rows of `norm.weight` from row `first_row` up, whose element
/// `v` is the value `v` — an f32 written straight out of the file, so these comparisons are exact.
fn expect_norm_rows(values: []const f32, first_row: u64) !void {
    assert(values.len % norm_dims[0] == 0); // Precondition: whole rows of 128 elements.
    for (values, 0..) |value, index| {
        const expected: f32 = @floatFromInt(first_row * norm_dims[0] + index);
        try std.testing.expectEqual(expected, value);
    }
}

test "the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // The fixture's own shape, measured off the parsed file rather than assumed from the writer:
    // each tensor got the bytes and the offset the byte map above says it has, and `data` stops at
    // the tensor's last byte rather than running on into the padding after it.
    try std.testing.expectEqual(@as(u64, attn_bytes), @as(u64, fixture.attn.data.len));
    try std.testing.expectEqual(@as(u64, 0), fixture.attn.info.offset);
    try std.testing.expectEqual(norm_offset, fixture.norm.info.offset);
    try std.testing.expectEqual(@as(u64, norm_bytes), @as(u64, fixture.norm.data.len));
    try std.testing.expectEqual(fixture_data_start, fixture.file.data_start);
    try std.testing.expectEqual(@as(u64, fixture_file_bytes), @as(u64, fixture.file.bytes.len));

    // The 20 bytes between the two tensors are covered by no tensor's rows, and their fill byte is
    // this fixture's own marker. It is spelled here as a literal, at both ends of the gap, and not
    // as the constant the writer fills with: its own assert on that byte reads the constant, so a
    // literal is the second source for the value, and the only one that says it is still 0xEE.
    const gap_first: u8 = fixture.file.bytes[fixture_data_start + attn_bytes]; // file byte 332
    const gap_last: u8 = fixture.file.bytes[fixture_data_start + norm_offset - 1]; // file byte 351
    try std.testing.expectEqual(@as(u8, 0xEE), gap_first);
    try std.testing.expectEqual(@as(u8, 0xEE), gap_last);

    var row: [64]f32 = undefined; // one row of attn.weight: 68 of its 204 bytes
    for (0..attn_rows) |index| { // rows 0, 1 and 2: row 2 ends at byte 203, the tensor's last
        try dequantize_rows(fixture.attn, index, &row);
        try expect_attn_rows(&row, index);
    }
    // Row 2's element 31 is the first block's last quant, 31, at that row's scale of 3.0, and its
    // element 32 is the second block's first quant, 0. The two 32-element blocks of a Q8_0 row
    // meet exactly there, so a row decoded as one 64-element block, or whose second block were
    // read at the wrong byte offset, gets one of these two slots wrong.
    try std.testing.expectEqual(@as(f32, 93), row[31]);
    try std.testing.expectEqual(@as(f32, 0), row[32]);

    var norm_row: [128]f32 = undefined; // one row of norm.weight: 512 of its 1024 bytes
    try dequantize_rows(fixture.norm, 0, &norm_row);
    try expect_norm_rows(&norm_row, 0);
    try std.testing.expectEqual(@as(f32, 127), norm_row[127]); // the row's last element, at 512
}

test "several rows at once come back contiguous, in the tensor's own order" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // Two rows of the 68-byte format in one 128-element `out`: 136 bytes read, and the two rows
    // meet between out[63] and out[64]. A stride of 64 bytes would start the second row four bytes
    // early — inside the first row's second block — and neither of these two values would hold.
    var pair: [128]f32 = undefined;
    try dequantize_rows(fixture.attn, 0, &pair);
    try std.testing.expectEqual(@as(f32, 31), pair[63]); // row 0's last value: 1 * 31
    try std.testing.expectEqual(@as(f32, 0), pair[64]); // row 1's first: 2 * 0
    try expect_attn_rows(&pair, 0);

    // The whole three-row tensor at once, and the same run of two rows starting at row 1 instead
    // of 0: it ends at byte 203, the tensor's last byte, so it fits exactly.
    var whole: [192]f32 = undefined;
    try dequantize_rows(fixture.attn, 0, &whole);
    try expect_attn_rows(&whole, 0);
    var tail: [128]f32 = undefined;
    try dequantize_rows(fixture.attn, 1, &tail);
    try expect_attn_rows(&tail, 1);

    // The 512-byte f32 row stride the same way: out[127] is row 0's last element and out[128] row
    // 1's first, whose value is 128 and not 127 — the one place where the two rows are one apart.
    var norm_pair: [256]f32 = undefined;
    try dequantize_rows(fixture.norm, 0, &norm_pair);
    try std.testing.expectEqual(@as(f32, 127), norm_pair[127]);
    try std.testing.expectEqual(@as(f32, 128), norm_pair[128]);
    try expect_norm_rows(&norm_pair, 0);

    // The last row of the f32 tensor alone, and an empty `out`, which is a run of no rows at all
    // and so reads nothing and asks for nothing.
    var norm_last: [128]f32 = undefined;
    try dequantize_rows(fixture.norm, 1, &norm_last);
    try expect_norm_rows(&norm_last, 1);
    var none: [0]f32 = .{};
    try dequantize_rows(fixture.attn, 1, &none);
}

test "rows past the tensor's last row are refused, and leave out untouched" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // Both sides of the first range guard, in both formats: 204 / 68 = 3 rows of attn.weight, so
    // row 2 is a row and row 3 is not one; 1024 / 512 = 2 rows of norm.weight, so row 1 is and row
    // 2 is not.
    var row: [64]f32 = undefined;
    try dequantize_rows(fixture.attn, 2, &row);
    try expect_attn_rows(&row, 2);
    @memset(&row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 3, &row));
    try expect_untouched(&row);

    var norm_row: [128]f32 = undefined;
    try dequantize_rows(fixture.norm, 1, &norm_row);
    try expect_norm_rows(&norm_row, 1);
    @memset(&norm_row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.norm, 2, &norm_row));
    try expect_untouched(&norm_row);

    // Both sides of the run guard: two rows from row 1 fit (136 bytes, ending at the tensor's last
    // byte), three rows from row 1 do not, three rows from row 0 are the whole tensor and fit, and
    // four rows from row 0 are one row more than the tensor has.
    var two: [128]f32 = undefined;
    try dequantize_rows(fixture.attn, 1, &two);
    try expect_attn_rows(&two, 1);
    var three: [192]f32 = undefined;
    try dequantize_rows(fixture.attn, 0, &three);
    try expect_attn_rows(&three, 0);
    @memset(&three, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 1, &three));
    try expect_untouched(&three);
    var four: [256]f32 = undefined;
    @memset(&four, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 0, &four));
    try expect_untouched(&four);
    var norm_three: [384]f32 = undefined; // three rows asked of a two-row f32 tensor
    @memset(&norm_three, unwritten);
    try std.testing.expectError(
        error.RowOutOfRange,
        dequantize_rows(fixture.norm, 0, &norm_three),
    );
    try expect_untouched(&norm_three);

    // A row index so far past the tensor that a byte offset worked out before the comparison would
    // overflow: 2^32 rows of 68 bytes is 292 gigabytes, far past a 204-byte tensor, and 2^40 rows
    // of it is 75 terabytes. `maxInt(u64)` names the case a multiply before the guard dies on:
    // Zig's `*` traps on overflow ("integer overflow") instead of wrapping, and the guard divides
    // first, so that product is never formed. Both formats, and `out` untouched in every case.
    for ([_]u64{ 1 << 32, 1 << 40, std.math.maxInt(u64) }) |far| {
        @memset(&row, unwritten);
        try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, far, &row));
        try expect_untouched(&row);
        @memset(&norm_row, unwritten);
        try std.testing.expectError(
            error.RowOutOfRange,
            dequantize_rows(fixture.norm, far, &norm_row),
        );
        try expect_untouched(&norm_row);
    }

    // An empty `out` is a run of no rows: legal up to and including the index one past the last
    // row, which names the end of the tensor, and refused one further.
    var none: [0]f32 = .{};
    try dequantize_rows(fixture.attn, 2, &none);
    try dequantize_rows(fixture.attn, 3, &none); // 204 / 68 = 3, the tensor's end, no bytes read
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 4, &none));
    try dequantize_rows(fixture.norm, 2, &none); // 1024 / 512 = 2 for the f32 tensor
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.norm, 3, &none));
}

test "an out that is not a whole number of rows is refused before the range is read" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // One element under a 64-element row, one over it, and the shortest non-row request there is.
    var values: [65]f32 = undefined;
    @memset(&values, unwritten);
    for ([_]u64{ 63, 65, 1 }) |count| {
        try std.testing.expectError(
            error.NotWholeRows,
            dequantize_rows(fixture.attn, 0, values[0..count]),
        );
    }
    // The same on both sides of the f32 tensor's 128-element row: a whole-rows guard written as
    // `out_elements < row_elements` would take 127 and refuse nothing at all here.
    var norm_values: [129]f32 = undefined;
    @memset(&norm_values, unwritten);
    for ([_]u64{ 127, 129 }) |count| {
        try std.testing.expectError(
            error.NotWholeRows,
            dequantize_rows(fixture.norm, 0, norm_values[0..count]),
        );
    }

    // The order pin, in both directions on one input: a `first_row` of `maxInt(u64)` and a
    // 1-element `out` trips the whole-rows guard *and* the range guard, and the answer names the
    // row one. The same tensor with a whole row of `out` at that same row index, and at row 3,
    // answers `RowOutOfRange`, so the guard below is reached and not skipped.
    try std.testing.expectError(
        error.NotWholeRows,
        dequantize_rows(fixture.attn, std.math.maxInt(u64), values[0..1]),
    );
    var row: [64]f32 = undefined;
    @memset(&row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 3, &row));
    try std.testing.expectError(
        error.RowOutOfRange,
        dequantize_rows(fixture.attn, std.math.maxInt(u64), &row),
    );
    try expect_untouched(&values);
    try expect_untouched(&norm_values);
    try expect_untouched(&row);
}

test "a corrupt row is refused as a row, before out or the range is read" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // Three infos put together by hand over a real tensor's bytes. `gguf/file.zig`'s `check_data`
    // prices every tensor it parses with `tensor_info.byte_count`, so a row of 63 elements, of 0
    // elements or of `row_elements_max + 32` of them cannot reach a `Tensor` from a parsed file at
    // all: it arrives only this way. Each case is handed a 1-element `out` (not a whole number of
    // rows) *and* `first_row` 99 (past the tensor's 3 rows), so the answer that comes back is the
    // row's own, given before `out` or the range was looked at.
    const Corrupt = struct {
        elements: u64,
        expected: error{ NotBlockAligned, TooManyElements, NotWholeRows },
    };
    const cases = [_]Corrupt{
        .{ .elements = 63, .expected = error.NotBlockAligned }, // 31 short of two blocks
        .{ // past the element limit `row_bytes` itself refuses
            .elements = tensor_type_module.row_elements_max + 32,
            .expected = error.TooManyElements,
        },
        .{ .elements = 0, .expected = error.NotWholeRows }, // a row of no elements costs no bytes
    };
    for (cases) |case| {
        var info = fixture.attn.info; // the parsed info, with only its row length rewritten
        info.dimensions[0] = case.elements;
        const broken: Tensor = .{ .info = info, .data = fixture.attn.data };
        var one: [1]f32 = .{unwritten};
        try std.testing.expectError(case.expected, dequantize_rows(broken, 99, &one));
        try expect_untouched(&one);
    }

    // The same `first_row` and the same bytes, with the row length left whole, answer
    // `RowOutOfRange`: the refusals above are the row's own, not the range's, and 63 refuses
    // on the modulo rather than on the tensor's size, since 64 and 32 are both whole numbers of
    // Q8_0 blocks.
    var row: [64]f32 = undefined;
    @memset(&row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 99, &row));
    try expect_untouched(&row);
}

test "the rows of a tensor are the rows of the bytes handed with it" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // The parsed info with `data` windowed to the last row alone: bytes 136 to 204 of attn.weight
    // are row 2, so inside this window that row is row 0 and there is no row 1. Nothing here reads
    // `info.offset`, `info.dimensions` or the file's own size to find the bytes, so a bound taken
    // from the info instead of from `data` answers differently at every one of these four calls.
    const last_row: Tensor = .{ .info = fixture.attn.info, .data = fixture.attn.data[136..204] };
    var values: [64]f32 = undefined;
    try dequantize_rows(last_row, 0, &values); // 68 bytes exactly: one row, at the window's end
    try expect_attn_rows(&values, 2);
    @memset(&values, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(last_row, 1, &values));
    try expect_untouched(&values);

    // One byte short of a whole row: no row fits in the window at all, so even row 0 is refused.
    const short: Tensor = .{ .info = fixture.attn.info, .data = fixture.attn.data[0..67] };
    @memset(&values, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(short, 0, &values));
    try expect_untouched(&values);

    // And the empty run is still legal at the window's end: 68 / 68 = 1, so row 1 names that end.
    var none: [0]f32 = .{};
    try dequantize_rows(last_row, 1, &none);
}
```

## Appendix B — `src/quant/dequantize.zig`, diff (460 lines)

Apply with `git apply`. It deletes base lines 390-841 — the blank line after the last kept test, the eight-line `// ---` section banner, the two `test-only` imports, the blank line, and everything from `const attn_name` to the end of the file — and changes nothing else, so the file becomes base lines 1-389 byte for byte (§4.4 invariant I1, checked in §6 step 4). Measured in this session: `git diff --numstat` prints `0 452 src/quant/dequantize.zig` for this hunk, `wc -l` then prints 389.

```diff
diff --git a/src/quant/dequantize.zig b/src/quant/dequantize.zig
index a752dfe..289b1aa 100644
--- a/src/quant/dequantize.zig
+++ b/src/quant/dequantize.zig
@@ -387,455 +387,3 @@ test "the dispatch runs the block formats' own dequantizers" {
         try std.testing.expectEqual(want, got);
     }
 }
-
-// ---------------------------------------------------------------------------
-// Tests: the row entry point. Every tensor these tests hand to it is read back out of a whole
-// GGUF built here with `gguf/builder.zig` and parsed by `gguf/file.zig`, the way
-// `gguf/model_files.zig`'s tests build theirs, and then looked up by name through that file's
-// `find_tensor`, so what arrives has the shape the model's own tensor lookup hands out. The
-// fixture is two tensors of two formats — a `q8_0` one and an `f32` one — with padding between
-// them, because that padding is exactly what a row stride must not read. Units: bytes.
-// ---------------------------------------------------------------------------
-
-const gguf_builder = @import("../gguf/builder.zig"); // test-only: the writer these tests use
-const gguf_file = @import("../gguf/file.zig"); // test-only: the reader they read back with
-
-const attn_name: []const u8 = "attn.weight"; // 11 bytes
-const norm_name: []const u8 = "norm.weight"; // 11 bytes too, so both infos cost the same
-const attn_dims = [_]u64{ 64, 3 }; // .q8_0: 64 elements a row, 3 rows
-const norm_dims = [_]u64{ 128, 2 }; // .f32: 128 elements a row, 2 rows
-
-const alignment: u64 = gguf_file.alignment_default; // 32, the alignment this file writes
-const attn_row_bytes: u64 = 68; // two Q8_0 blocks of 34 bytes
-const attn_rows: u64 = 3; // rows of attn.weight; its last row index is one under this
-const attn_bytes: u64 = attn_rows * attn_row_bytes; // 204
-const norm_offset: u64 = 224; // the next multiple of `alignment` past 204
-const norm_row_bytes: u64 = 512; // 128 F32 elements, four bytes each
-const norm_rows: u64 = 2; // rows of norm.weight; its last row index is one under this
-const norm_bytes: u64 = norm_rows * norm_row_bytes; // 1024
-const padding_bytes: u64 = norm_offset - attn_bytes; // 20, between the tensors, in neither
-const padding_fill: u8 = 0xEE; // what fills that gap and nothing else in the data section
-const fixture_data_bytes: u64 = attn_bytes + padding_bytes + norm_bytes; // 1248
-const attn_info_bytes: u64 = 51; // 8 + 11 of name + 4 + 2 * 8 of dims + 4 + 8
-const fixture_infos_bytes: u64 = 24 + 2 * attn_info_bytes; // header and two infos, no entry
-const fixture_pad_bytes: u64 = alignment - fixture_infos_bytes % alignment; // 2 to reach the pad
-const fixture_data_start: u64 = fixture_infos_bytes + fixture_pad_bytes; // 128
-const fixture_file_bytes: u64 = fixture_data_start + fixture_data_bytes; // 1376
-
-comptime {
-    // The fixture's byte map, each number against a source other than the one that defines it:
-    // the two row prices come from `gguf/tensor_type.zig`'s table, the data start from the
-    // rounding rule `data_start` applies, and the file length from the two sections it holds.
-    assert(attn_row_bytes == 2 * @as(u64, tensor_type_module.block_bytes(.q8_0)));
-    assert(norm_row_bytes == 128 * @as(u64, tensor_type_module.block_bytes(.f32)));
-    assert(attn_bytes == 204); // 3 rows of 68 bytes
-    assert(norm_bytes == 1024); // 2 rows of 512 bytes
-    assert(padding_bytes == 20); // padding belongs to no tensor, so it is counted on its own
-    assert(norm_offset + norm_bytes == fixture_data_bytes); // the two tensors tile the section
-    assert(attn_bytes < norm_offset); // ... without overlapping each other
-    assert(fixture_data_bytes == 1248);
-    assert(attn_name.len == 11); // the two names are the same length on purpose,
-    assert(norm_name.len == 11); // so one info's 51 bytes is the other's too
-    assert(fixture_infos_bytes == 126); // 24-byte header plus two infos, no metadata entry
-    assert(fixture_data_start == 128); // the nearest multiple of 32 at or after 126
-    assert(fixture_file_bytes == 1376);
-}
-
-/// Test helper: the fixture's data section into `target` — `attn.weight`'s 204 Q8_0 bytes, the 20
-/// padding bytes, then `norm.weight`'s 1024 F32 bytes. Element `i` of row `r` of `attn.weight` is
-/// `(r + 1) * (i % 32)`: each of the row's two blocks holds the signed quants 0 through 31, and
-/// the f16 scale of row `r` is `r + 1`, so no two rows agree and a stride of 64 bytes instead of
-/// 68 reads the wrong bytes. Element `v` of `norm.weight` is the f32 value `v`, written
-/// little-endian, so its 256 elements are 0 through 255 and its last byte is not zero.
-fn write_fixture_data(target: []u8) void {
-    assert(@as(u64, target.len) == fixture_data_bytes); // Precondition: the whole data section.
-    for (0..attn_rows) |row| {
-        for (0..2) |block| { // two 34-byte Q8_0 blocks in one 64-element row
-            const start: u64 = row * attn_row_bytes + block * 34;
-            const scale: f16 = @floatFromInt(row + 1); // 1.0, 2.0 and 3.0 for rows 0, 1 and 2
-            const scale_bits: u16 = @bitCast(scale);
-            std.mem.writeInt(u16, target[start..][0..2], scale_bits, .little);
-            for (0..32) |quant| target[start + 2 + quant] = @intCast(quant);
-        }
-    }
-    @memset(target[attn_bytes..norm_offset], padding_fill);
-    for (0..norm_bytes / 4) |element| { // one f32 per element: the value `element` itself
-        const value: f32 = @floatFromInt(element);
-        const at: u64 = norm_offset + element * 4;
-        const bits: u32 = @bitCast(value);
-        std.mem.writeInt(u32, target[at..][0..4], bits, .little);
-    }
-    // Bytes read back off what was just written, at positions derived from the row map rather than
-    // typed in. 0x42 is the top byte of the f16 3.0 that scales attn's third row's second block,
-    // so an attn row written at the wrong offset moves it. 0x3F is the top byte of the f32 of 1.0
-    // — norm's element 1 — and 0x43 that of 255.0, its last element, so a norm section written at
-    // the wrong offset moves those. The padding byte is 0xEE, not zero, so a data section that
-    // left its gap empty fails the last one.
-    assert(target[2 * attn_row_bytes + 34 + 1] == 0x42);
-    assert(target[norm_offset + 7] == 0x3F);
-    assert(target[norm_offset + norm_bytes - 1] == 0x43);
-    // The gap is filled, with a byte that appears nowhere else in the data section.
-    assert(target[attn_bytes] == padding_fill);
-}
-
-/// Test helper: the fixture GGUF into `buffer`: the header, no metadata entry, the two tensor
-/// infos, padding to `gguf_file.alignment_default`, then `data`. `attn.weight` starts at the
-/// data section's offset 0 and `norm.weight` at `norm_offset`, so the 20 padding bytes sit inside
-/// the data section where a row stride that overshoots a tensor would read them.
-fn build_fixture_file(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
-    assert(@as(u64, data.len) == fixture_data_bytes); // Precondition: the whole data section.
-    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 2, 0);
-    try builder.add_tensor(attn_name, &attn_dims, .q8_0, 0);
-    try builder.add_tensor(norm_name, &norm_dims, .f32, norm_offset);
-    assert(builder.position == fixture_infos_bytes); // Paired: header and two infos, no entry
-    return builder.finish(gguf_file.alignment_default, data);
-}
-
-/// The fixture's two tensors as the model's lookup hands them out, plus the parsed `File` whose
-/// arrays the caller has to release.
-const Fixture = struct {
-    file: gguf_file.File,
-    attn: Tensor,
-    norm: Tensor,
-};
-
-/// Test helper: the fixture bytes `bytes`, parsed by `gguf/file.zig` and looked up by name through
-/// `gguf/model_files.zig`'s `find_tensor` — one `ModelFiles` holding one parsed shard, the shape a
-/// model of one file has. Every tensor the tests below hand to `dequantize_rows` therefore arrives
-/// the way a model tensor does: a copied info, and a `data` view that excludes the padding on both
-/// sides of it. The caller keeps `bytes` alive and releases the two arrays `parse` allocated.
-fn parse_fixture(bytes: []const u8, allocator: std.mem.Allocator) !Fixture {
-    const file: gguf_file.File = try gguf_file.parse(allocator, bytes);
-    var model: gguf_model.ModelFiles = .{}; // one shard in slot 0; the rest stay empty files
-    model.files[0] = file;
-    model.shard_count = 1;
-    const attn: ?Tensor = gguf_model.find_tensor(&model, attn_name);
-    const norm: ?Tensor = gguf_model.find_tensor(&model, norm_name);
-    // Precondition: the fixture wrote both names it asks for here.
-    assert(attn != null and norm != null);
-    return .{ .file = file, .attn = attn.?, .norm = norm.? };
-}
-
-/// The bit pattern no value of this fixture can produce: every value its bytes quantize is a small
-/// integer, so a slot still holding this one was never written. A NaN never equals itself, so the
-/// helper below compares bit patterns rather than values.
-const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
-
-/// Test helper: every slot of `values` still holds `unwritten`, so the refusal that preceded this
-/// wrote none of them — a partial write shows up here.
-fn expect_untouched(values: []const f32) !void {
-    assert(values.len > 0); // Precondition: an empty slice says nothing about the write.
-    for (values) |value| {
-        const bits: u32 = @bitCast(value);
-        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), bits);
-    }
-}
-
-/// Test helper: `values` holds whole rows of `attn.weight` from row `first_row` up, where element
-/// `i` of row `r` is `(r + 1) * (i % 32)`. A row read from the wrong bytes, or a run of rows read
-/// with a stride of 64 bytes instead of 68, disagrees with this.
-fn expect_attn_rows(values: []const f32, first_row: u64) !void {
-    assert(values.len % attn_dims[0] == 0); // Precondition: whole rows of 64 elements.
-    for (values, 0..) |value, index| {
-        const expected: f32 = @floatFromInt((first_row + index / attn_dims[0] + 1) * (index % 32));
-        try std.testing.expectEqual(expected, value);
-    }
-}
-
-/// Test helper: `values` holds whole rows of `norm.weight` from row `first_row` up, whose element
-/// `v` is the value `v` — an f32 written straight out of the file, so these comparisons are exact.
-fn expect_norm_rows(values: []const f32, first_row: u64) !void {
-    assert(values.len % norm_dims[0] == 0); // Precondition: whole rows of 128 elements.
-    for (values, 0..) |value, index| {
-        const expected: f32 = @floatFromInt(first_row * norm_dims[0] + index);
-        try std.testing.expectEqual(expected, value);
-    }
-}
-
-test "the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes" {
-    var data: [fixture_data_bytes]u8 = undefined;
-    write_fixture_data(&data);
-    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
-    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
-    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
-    defer gguf_file.deinit(&fixture.file, std.testing.allocator);
-
-    // The fixture's own shape, measured off the parsed file rather than assumed from the writer:
-    // each tensor got the bytes and the offset the byte map above says it has, and `data` stops at
-    // the tensor's last byte rather than running on into the padding after it.
-    try std.testing.expectEqual(@as(u64, attn_bytes), @as(u64, fixture.attn.data.len));
-    try std.testing.expectEqual(@as(u64, 0), fixture.attn.info.offset);
-    try std.testing.expectEqual(norm_offset, fixture.norm.info.offset);
-    try std.testing.expectEqual(@as(u64, norm_bytes), @as(u64, fixture.norm.data.len));
-    try std.testing.expectEqual(fixture_data_start, fixture.file.data_start);
-    try std.testing.expectEqual(@as(u64, fixture_file_bytes), @as(u64, fixture.file.bytes.len));
-
-    // The 20 bytes between the two tensors are covered by no tensor's rows, and their fill byte is
-    // this fixture's own marker. It is spelled here as a literal, at both ends of the gap, and not
-    // as the constant the writer fills with: its own assert on that byte reads the constant, so a
-    // literal is the second source for the value, and the only one that says it is still 0xEE.
-    const gap_first: u8 = fixture.file.bytes[fixture_data_start + attn_bytes]; // file byte 332
-    const gap_last: u8 = fixture.file.bytes[fixture_data_start + norm_offset - 1]; // file byte 351
-    try std.testing.expectEqual(@as(u8, 0xEE), gap_first);
-    try std.testing.expectEqual(@as(u8, 0xEE), gap_last);
-
-    var row: [64]f32 = undefined; // one row of attn.weight: 68 of its 204 bytes
-    for (0..attn_rows) |index| { // rows 0, 1 and 2: row 2 ends at byte 203, the tensor's last
-        try dequantize_rows(fixture.attn, index, &row);
-        try expect_attn_rows(&row, index);
-    }
-    // Row 2's element 31 is the first block's last quant, 31, at that row's scale of 3.0, and its
-    // element 32 is the second block's first quant, 0. The two 32-element blocks of a Q8_0 row
-    // meet exactly there, so a row decoded as one 64-element block, or whose second block were
-    // read at the wrong byte offset, gets one of these two slots wrong.
-    try std.testing.expectEqual(@as(f32, 93), row[31]);
-    try std.testing.expectEqual(@as(f32, 0), row[32]);
-
-    var norm_row: [128]f32 = undefined; // one row of norm.weight: 512 of its 1024 bytes
-    try dequantize_rows(fixture.norm, 0, &norm_row);
-    try expect_norm_rows(&norm_row, 0);
-    try std.testing.expectEqual(@as(f32, 127), norm_row[127]); // the row's last element, at 512
-}
-
-test "several rows at once come back contiguous, in the tensor's own order" {
-    var data: [fixture_data_bytes]u8 = undefined;
-    write_fixture_data(&data);
-    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
-    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
-    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
-    defer gguf_file.deinit(&fixture.file, std.testing.allocator);
-
-    // Two rows of the 68-byte format in one 128-element `out`: 136 bytes read, and the two rows
-    // meet between out[63] and out[64]. A stride of 64 bytes would start the second row four bytes
-    // early — inside the first row's second block — and neither of these two values would hold.
-    var pair: [128]f32 = undefined;
-    try dequantize_rows(fixture.attn, 0, &pair);
-    try std.testing.expectEqual(@as(f32, 31), pair[63]); // row 0's last value: 1 * 31
-    try std.testing.expectEqual(@as(f32, 0), pair[64]); // row 1's first: 2 * 0
-    try expect_attn_rows(&pair, 0);
-
-    // The whole three-row tensor at once, and the same run of two rows starting at row 1 instead
-    // of 0: it ends at byte 203, the tensor's last byte, so it fits exactly.
-    var whole: [192]f32 = undefined;
-    try dequantize_rows(fixture.attn, 0, &whole);
-    try expect_attn_rows(&whole, 0);
-    var tail: [128]f32 = undefined;
-    try dequantize_rows(fixture.attn, 1, &tail);
-    try expect_attn_rows(&tail, 1);
-
-    // The 512-byte f32 row stride the same way: out[127] is row 0's last element and out[128] row
-    // 1's first, whose value is 128 and not 127 — the one place where the two rows are one apart.
-    var norm_pair: [256]f32 = undefined;
-    try dequantize_rows(fixture.norm, 0, &norm_pair);
-    try std.testing.expectEqual(@as(f32, 127), norm_pair[127]);
-    try std.testing.expectEqual(@as(f32, 128), norm_pair[128]);
-    try expect_norm_rows(&norm_pair, 0);
-
-    // The last row of the f32 tensor alone, and an empty `out`, which is a run of no rows at all
-    // and so reads nothing and asks for nothing.
-    var norm_last: [128]f32 = undefined;
-    try dequantize_rows(fixture.norm, 1, &norm_last);
-    try expect_norm_rows(&norm_last, 1);
-    var none: [0]f32 = .{};
-    try dequantize_rows(fixture.attn, 1, &none);
-}
-
-test "rows past the tensor's last row are refused, and leave out untouched" {
-    var data: [fixture_data_bytes]u8 = undefined;
-    write_fixture_data(&data);
-    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
-    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
-    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
-    defer gguf_file.deinit(&fixture.file, std.testing.allocator);
-
-    // Both sides of the first range guard, in both formats: 204 / 68 = 3 rows of attn.weight, so
-    // row 2 is a row and row 3 is not one; 1024 / 512 = 2 rows of norm.weight, so row 1 is and row
-    // 2 is not.
-    var row: [64]f32 = undefined;
-    try dequantize_rows(fixture.attn, 2, &row);
-    try expect_attn_rows(&row, 2);
-    @memset(&row, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 3, &row));
-    try expect_untouched(&row);
-
-    var norm_row: [128]f32 = undefined;
-    try dequantize_rows(fixture.norm, 1, &norm_row);
-    try expect_norm_rows(&norm_row, 1);
-    @memset(&norm_row, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.norm, 2, &norm_row));
-    try expect_untouched(&norm_row);
-
-    // Both sides of the run guard: two rows from row 1 fit (136 bytes, ending at the tensor's last
-    // byte), three rows from row 1 do not, three rows from row 0 are the whole tensor and fit, and
-    // four rows from row 0 are one row more than the tensor has.
-    var two: [128]f32 = undefined;
-    try dequantize_rows(fixture.attn, 1, &two);
-    try expect_attn_rows(&two, 1);
-    var three: [192]f32 = undefined;
-    try dequantize_rows(fixture.attn, 0, &three);
-    try expect_attn_rows(&three, 0);
-    @memset(&three, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 1, &three));
-    try expect_untouched(&three);
-    var four: [256]f32 = undefined;
-    @memset(&four, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 0, &four));
-    try expect_untouched(&four);
-    var norm_three: [384]f32 = undefined; // three rows asked of a two-row f32 tensor
-    @memset(&norm_three, unwritten);
-    try std.testing.expectError(
-        error.RowOutOfRange,
-        dequantize_rows(fixture.norm, 0, &norm_three),
-    );
-    try expect_untouched(&norm_three);
-
-    // A row index so far past the tensor that a byte offset worked out before the comparison would
-    // overflow: 2^32 rows of 68 bytes is 292 gigabytes, far past a 204-byte tensor, and 2^40 rows
-    // of it is 75 terabytes. `maxInt(u64)` names the case a multiply before the guard dies on:
-    // Zig's `*` traps on overflow ("integer overflow") instead of wrapping, and the guard divides
-    // first, so that product is never formed. Both formats, and `out` untouched in every case.
-    for ([_]u64{ 1 << 32, 1 << 40, std.math.maxInt(u64) }) |far| {
-        @memset(&row, unwritten);
-        try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, far, &row));
-        try expect_untouched(&row);
-        @memset(&norm_row, unwritten);
-        try std.testing.expectError(
-            error.RowOutOfRange,
-            dequantize_rows(fixture.norm, far, &norm_row),
-        );
-        try expect_untouched(&norm_row);
-    }
-
-    // An empty `out` is a run of no rows: legal up to and including the index one past the last
-    // row, which names the end of the tensor, and refused one further.
-    var none: [0]f32 = .{};
-    try dequantize_rows(fixture.attn, 2, &none);
-    try dequantize_rows(fixture.attn, 3, &none); // 204 / 68 = 3, the tensor's end, no bytes read
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 4, &none));
-    try dequantize_rows(fixture.norm, 2, &none); // 1024 / 512 = 2 for the f32 tensor
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.norm, 3, &none));
-}
-
-test "an out that is not a whole number of rows is refused before the range is read" {
-    var data: [fixture_data_bytes]u8 = undefined;
-    write_fixture_data(&data);
-    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
-    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
-    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
-    defer gguf_file.deinit(&fixture.file, std.testing.allocator);
-
-    // One element under a 64-element row, one over it, and the shortest non-row request there is.
-    var values: [65]f32 = undefined;
-    @memset(&values, unwritten);
-    for ([_]u64{ 63, 65, 1 }) |count| {
-        try std.testing.expectError(
-            error.NotWholeRows,
-            dequantize_rows(fixture.attn, 0, values[0..count]),
-        );
-    }
-    // The same on both sides of the f32 tensor's 128-element row: a whole-rows guard written as
-    // `out_elements < row_elements` would take 127 and refuse nothing at all here.
-    var norm_values: [129]f32 = undefined;
-    @memset(&norm_values, unwritten);
-    for ([_]u64{ 127, 129 }) |count| {
-        try std.testing.expectError(
-            error.NotWholeRows,
-            dequantize_rows(fixture.norm, 0, norm_values[0..count]),
-        );
-    }
-
-    // The order pin, in both directions on one input: a `first_row` of `maxInt(u64)` and a
-    // 1-element `out` trips the whole-rows guard *and* the range guard, and the answer names the
-    // row one. The same tensor with a whole row of `out` at that same row index, and at row 3,
-    // answers `RowOutOfRange`, so the guard below is reached and not skipped.
-    try std.testing.expectError(
-        error.NotWholeRows,
-        dequantize_rows(fixture.attn, std.math.maxInt(u64), values[0..1]),
-    );
-    var row: [64]f32 = undefined;
-    @memset(&row, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 3, &row));
-    try std.testing.expectError(
-        error.RowOutOfRange,
-        dequantize_rows(fixture.attn, std.math.maxInt(u64), &row),
-    );
-    try expect_untouched(&values);
-    try expect_untouched(&norm_values);
-    try expect_untouched(&row);
-}
-
-test "a corrupt row is refused as a row, before out or the range is read" {
-    var data: [fixture_data_bytes]u8 = undefined;
-    write_fixture_data(&data);
-    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
-    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
-    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
-    defer gguf_file.deinit(&fixture.file, std.testing.allocator);
-
-    // Three infos put together by hand over a real tensor's bytes. `gguf/file.zig`'s `check_data`
-    // prices every tensor it parses with `tensor_info.byte_count`, so a row of 63 elements, of 0
-    // elements or of `row_elements_max + 32` of them cannot reach a `Tensor` from a parsed file at
-    // all: it arrives only this way. Each case is handed a 1-element `out` (not a whole number of
-    // rows) *and* `first_row` 99 (past the tensor's 3 rows), so the answer that comes back is the
-    // row's own, given before `out` or the range was looked at.
-    const Corrupt = struct {
-        elements: u64,
-        expected: error{ NotBlockAligned, TooManyElements, NotWholeRows },
-    };
-    const cases = [_]Corrupt{
-        .{ .elements = 63, .expected = error.NotBlockAligned }, // 31 short of two blocks
-        .{ // past the element limit `row_bytes` itself refuses
-            .elements = tensor_type_module.row_elements_max + 32,
-            .expected = error.TooManyElements,
-        },
-        .{ .elements = 0, .expected = error.NotWholeRows }, // a row of no elements costs no bytes
-    };
-    for (cases) |case| {
-        var info = fixture.attn.info; // the parsed info, with only its row length rewritten
-        info.dimensions[0] = case.elements;
-        const broken: Tensor = .{ .info = info, .data = fixture.attn.data };
-        var one: [1]f32 = .{unwritten};
-        try std.testing.expectError(case.expected, dequantize_rows(broken, 99, &one));
-        try expect_untouched(&one);
-    }
-
-    // The same `first_row` and the same bytes, with the row length left whole, answer
-    // `RowOutOfRange`: the refusals above are the row's own, not the range's, and 63 refuses
-    // on the modulo rather than on the tensor's size, since 64 and 32 are both whole numbers of
-    // Q8_0 blocks.
-    var row: [64]f32 = undefined;
-    @memset(&row, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 99, &row));
-    try expect_untouched(&row);
-}
-
-test "the rows of a tensor are the rows of the bytes handed with it" {
-    var data: [fixture_data_bytes]u8 = undefined;
-    write_fixture_data(&data);
-    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
-    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
-    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
-    defer gguf_file.deinit(&fixture.file, std.testing.allocator);
-
-    // The parsed info with `data` windowed to the last row alone: bytes 136 to 204 of attn.weight
-    // are row 2, so inside this window that row is row 0 and there is no row 1. Nothing here reads
-    // `info.offset`, `info.dimensions` or the file's own size to find the bytes, so a bound taken
-    // from the info instead of from `data` answers differently at every one of these four calls.
-    const last_row: Tensor = .{ .info = fixture.attn.info, .data = fixture.attn.data[136..204] };
-    var values: [64]f32 = undefined;
-    try dequantize_rows(last_row, 0, &values); // 68 bytes exactly: one row, at the window's end
-    try expect_attn_rows(&values, 2);
-    @memset(&values, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(last_row, 1, &values));
-    try expect_untouched(&values);
-
-    // One byte short of a whole row: no row fits in the window at all, so even row 0 is refused.
-    const short: Tensor = .{ .info = fixture.attn.info, .data = fixture.attn.data[0..67] };
-    @memset(&values, unwritten);
-    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(short, 0, &values));
-    try expect_untouched(&values);
-
-    // And the empty run is still legal at the window's end: 68 / 68 = 1, so row 1 names that end.
-    var none: [0]f32 = .{};
-    try dequantize_rows(last_row, 1, &none);
-}
```

## Appendix C — `src/quant.zig`, diff (10 lines)

Apply with `git apply`. The one added line is the registration of §4.5, appended after `quant/q8_0.zig` so the block stays in the file order it already has; it matches `src/gguf.zig:45`. Measured: `git diff --numstat` prints `1 0 src/quant.zig`, `wc -l` then prints 37, and `grep -c 'quant/testing.zig' src/quant.zig` prints 1.

```diff
diff --git a/src/quant.zig b/src/quant.zig
index 071d8c1..0e7617b 100644
--- a/src/quant.zig
+++ b/src/quant.zig
@@ -33,4 +33,5 @@ test {
     _ = @import("quant/k_quants.zig");
     _ = @import("quant/q2_0.zig");
     _ = @import("quant/q8_0.zig");
+    _ = @import("quant/testing.zig");
 }
```
