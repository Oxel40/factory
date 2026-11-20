PLAN
## T-037: Dequantize IQ2_S

# Plan

Everything below was applied and measured in a scratch copy of this tree
(`$TMPDIR/T037`, `$TMPDIR` = `/home/erik/.local/state/factory/tmp/planner-20261120T104436Z`):
`zig build test` exits 0 and `fitness/run.sh` prints **all gates pass**, including the golden walk
of `tests/golden/quant/iq2_s.bin` bit for bit. Appendix A is the new file whole, Appendix B the
exact edits to the four existing files. Copy both verbatim.

## 1. Goal

Port ggml's `dequantize_row_iq2_s` into `src/quant/iq2_s.zig`, wire `.iq2_s` into
`quant/dequantize.zig`, and make the golden walk of `tests/golden/quant/iq2_s.bin` pass bit for
bit - which makes it the 13th and last golden format, so `dequantize` no longer answers
`error.UnsupportedTensorType` for any type in `TensorType` and that arm and its T-030 test go.

## 2. Assumptions

- `iq2s_grid` (1024 x u64) is **already** in `src/quant/iq_tables.zig` (lines 344-436 in this
  tree) and is already compared with `tests/golden/quant/tables/iq2s_grid.bin` by
  `tests/golden/dequantize_test.zig`. The task's "added ... if T-035 didn't add it" branch does
  not apply: T-035 added both. What changes in `iq_tables.zig` is one stale doc sentence and the
  temporary `_ = &iq2s_grid;` anchor.
- `src/gguf/tensor_type.zig` already prices IQ2_S at 82 bytes for 256 elements (type id 22);
  it needs no edit. Confirmed by reading it and by the comptime assert
  `block_bytes == tensor_type_module.block_bytes(.iq2_s)` in Appendix A.
- `error.UnsupportedTensorType` stays in `src/gguf/tensor_type.zig` (its `from_id` still answers
  it for a numeric tensor id that is not a format). Only `quant/dequantize.zig` stops returning
  it, and its error set shrinks to `error{ SizeMismatch }`.
- `tests/golden/quant/iq2_s.bin` is left exactly as it is on disk: 35_424 bytes, 2 samples,
  4096 elements each (`2 * (16 + 16 * 82 + 4096 * 4) = 35_424`, printed by
  `wc -c tests/golden/quant/iq2_s.bin` in this session). No fixture is regenerated.
- Test lists that walk "every format" take the enum's own names
  (`@typeInfo(TensorType).@"enum".field_names`), not a written-out list. `std.meta.enumValues`
  does not resolve in Zig 0.17.0 here - it failed to compile in the scratch copy.

## 3. Files

| file | change |
|---|---|
| `src/quant/iq2_s.zig` | **new**. `dequantize_iq2_s` plus two private helpers, the layout constants, the comptime layout block, and 8 tests. Whole file in Appendix A. |
| `src/quant/dequantize.zig` | import `iq2_s`, replace the `.iq2_s` refusal arm with a real one, shrink the error set to `error{ SizeMismatch }`, reflow the two doc comments, delete T-030's refusal test, extend the IQ3_XXS size-mismatch test with IQ2_S cases, make the empty-row loop walk every enum name. Appendix B. |
| `src/main.zig` | one line: `_ = @import("quant/iq2_s.zig");` in the existing test-import block, so the file's own tests are compiled. Appendix B. |
| `src/quant/iq_tables.zig` | the doc sentence "none of them reads `iq2s_grid` yet" becomes true, and `test { _ = &first_difference; _ = &iq2s_grid; }` loses the anchor line. Appendix B. No table entry changes. |
| `tests/golden/dequantize_test.zig` | `@embedFile("quant/iq2_s.bin")`, its length assert, its `golden` entry, `golden.len == 13`, the test name and the two "other eight quantized files" comments, and the header list. Appendix B. |

Nothing else changes. No file under `tests/golden/quant/` is touched.

## 4. Design

Block layout, ggml's `block_iq2_s` (`ggml-common.h:396-401`, `QK_K = 256` at `ggml-common.h:89`),
whose `static_assert(sizeof(block_iq2_s) == 2 * QK_K / 4 + QK_K / 8 + QK_K / 32 * 2)` is at
`ggml-common.h:402`. Byte offsets inside one 82-byte block:

| field | bytes | what it holds |
|---|---|---|
| `d` | 0..1 | one stored f16, the one scale the whole block shares |
| `qs[0..32]` | 2..33 | the low 8 bits of the 32 grid indices, one per 8 elements |
| `qs[32..64]` | 34..65 | the 32 sign mask bytes, one per index - ggml has no `signs` field, it reads `qs + QK_K/8` (`ggml-quants.c:2554`) |
| `qh[0..8]` | 66..73 | two top index bits per index, 4 indices per byte |
| `scales[0..8]` | 74..81 | one byte per group of 32 elements; its nibbles price the two halves of 16 |

Constants (all `u32` counts, `u8`/`u16` masks, `f32` scale factors - no `usize`, which the
`explicit-int-sizes` gate counts):

```zig
const block_elements: u32 = 256;   // QK_K
const block_bytes: u32 = 82;       // sizeof(block_iq2_s)
const half_bytes: u32 = 2;         // the stored f16 d
const index_bytes: u32 = 32;       // QK_K/8 grid index bytes
const sign_bytes: u32 = 32;        // QK_K/8 sign bytes, the back half of qs
const high_bytes: u32 = 8;         // QK_K/32 qh bytes
const scale_bytes: u32 = 8;        // QK_K/32 scales bytes
const group_count: u32 = 8;        // ggml's ib32
const group_elements: u32 = 32;
const group_indices: u32 = 4;      // ggml's l
const grid_bytes: u32 = 8;         // one u64 grid entry = eight values
const half_elements: u32 = 16;     // one scale nibble's elements, ggml's db[l/2]
const nibble_mask: u8 = 0x0f;
const nibble_bits: u5 = 4;
const scale_offset: f32 = 0.5;     // ggml's 0.5f, ggml-quants.c:2557
const scale_step: f32 = 0.25;      // ggml's 0.25f
const grid_high_mask: u16 = 0x300; // ggml's & 0x300
const grid_low_bits: u4 = 8;       // the 8 of qh[ib32] << (8 - 2*l)
const grid_index_step: u4 = 2;     // the 2*l
const grid_index_bits: u6 = 10;    // 8 bits of qs + 2 bits of qh
const byte_bits: u6 = 8;           // one u64 = 8 bytes of 8 bits
const sign_negative: f32 = -1.0;
const sign_positive: f32 = 1.0;
```

Signatures:

```zig
fn sign_of(signs: u8, bit: u3) f32;
fn decode_group(
    high_bits: u8,
    indices: *const [group_indices]u8,
    signs: *const [group_indices]u8,
    scales: [2]f32,
    values: []f32,
) void;
pub fn dequantize_iq2_s(blocks: []const u8, out: []f32) void;
```

Invariants and the asserts that hold them (Appendix A quotes the line each one is on):

- `dequantize_iq2_s` preconditions, both asserted at its top and both guaranteed by
  `dequantize`'s size guard: `out.len % block_elements == 0` and
  `blocks.len == @divExact(out.len, block_elements) * block_bytes`. They can fire: the
  `SizeMismatch` cases named in section 7 hand `dequantize` 81 and 83 bytes for 256 elements, and
  `dequantize`'s own guard rejects them *before* this function is reached, so the asserts here are
  the second line of defence for a caller that priced nothing.
- `decode_group` preconditions: `values.len == group_elements` (32) and
  `signs.len == group_indices` (4). Both fire if a caller slices one byte short: the two
  `blocks[... ..][0..group_indices]` slices in the caller are the only thing making them true.
- The `comptime` block at the bottom of Appendix A relates the constants to each other **and to
  the tree's own tables**, so none of them restates its own definition:
  `block_bytes == tensor_type_module.block_bytes(.iq2_s)` and
  `block_elements == tensor_type_module.block_elements(.iq2_s)` (the sizes come from
  `gguf/tensor_type.zig`, not from ggml), `block_bytes == half_bytes + index_bytes + sign_bytes +
  high_bytes + scale_bytes`, `index_bytes + sign_bytes == block_elements / 4` (ggml's whole `qs`
  field), `high_bytes * byte_bits == 2 * index_bytes` (two bits per index byte),
  `sign_bytes * byte_bits == block_elements` (one sign bit per element),
  `tables.iq2s_grid.len == 1 << grid_index_bits` (the 10-bit index reaches the grid exactly - no
  entry unreachable, none out of range), `tables.kmask_iq2xs.len == grid_bytes`, and
  `grid_high_mask == (1 << grid_index_bits) - (1 << 8)` (bits 8 and 9 and nothing else).
- Index arithmetic, ggml's `qs[l] | (qh[ib32] << (8 - 2*l) & 0x300)` (`ggml-quants.c:2561`):
  `shift = grid_low_bits - grid_index_step * index` with `index` in 0..3, so the shift is 8, 6, 4,
  2 and never negative; the `& grid_high_mask` keeps only the two bits that belong to this index.
  `grid_index` is `u16` and is a valid `iq2s_grid` index for every byte value.
- Value arithmetic, one float expression in ggml's order and no `@mulAdd`, no reassociation:
  `values[at] = scale * value * sign_of(...)`, where `scale` is
  `d * (scale_offset + field) * scale_step` (`ggml-quants.c:2557-2558`) and `value` is one byte of
  the grid entry converted with `@floatFromInt`. `at = index * grid_bytes + byte`, and the eight
  `at` of one index are consecutive. `scale` is `scales[index / 2]` - ggml's `db[l/2]`: indices 0
  and 1 take the low nibble, indices 2 and 3 the high nibble.
- Grid byte order: a u64 entry is read as eight bytes least-significant first,
  `@as(u8, @truncate(grid >> (byte_bits * byte)))`, exactly ggml's `(const uint8_t *)(grid + idx)`
  on a little-endian machine.
- Ownership: nothing is allocated; `indices`, `signs` and `values` are windows into the caller's
  `blocks` / `out`, and `scales` is a value. No view outlives the call.

## 5. Template

`src/quant/iq3_s.zig:dequantize_iq3_s` - copy its whole shape: the module header citing ggml's
file and function, the `u32` layout constants with units in the doc comment, the `comptime` block
relating them to `tensor_type_module.block_bytes` / `block_elements`, the per-block loop that
reads `d` with `std.mem.readInt(u16, ..., .little)` through `float.f16_to_f32`, the per-group loop
that builds the group's scales, the two asserts on the row's sizes, and the tests that set one
byte of one block and check bit patterns with `@as(u32, @bitCast(values[i]))`. Its private helper
`decode_group` and `sign_of` are the model for the two here. `src/quant/iq3_xxs.zig:dequantize_iq3_xxs`
is the model for reading a u64 grid entry as bytes. `src/quant/iq_tables.zig`'s
`iq2s_grid: [1024]u64` and `kmask_iq2xs: [8]u8` are the tables; `ksigns_iq2xs` is **not** used by
IQ2_S (it is the IQ2_XS sign *values*; IQ2_S signs are masks into `qs`).

## 6. Steps

1. Create `src/quant/iq2_s.zig` with Appendix A's content verbatim. Check: `zig fmt src` reports
   nothing, `awk 'length > 100 {print FILENAME":"FNR}' src/quant/iq2_s.zig` prints nothing, and
   `grep -n 'usize' src/quant/iq2_s.zig` prints nothing.
2. `src/main.zig`: add `_ = @import("quant/iq2_s.zig");` to the existing block of
   `_ = @import("quant/...")` lines (before `quant/iq3_xxs.zig`), so the new file's tests are
   compiled and run. Check: `zig build test 2>&1 | tail -5` shows no compile error.
3. `src/quant/dequantize.zig`: apply Appendix B's five hunks - import, doc header, doc of
   `dequantize`, the `.iq2_s` arm, error set - and the test edits (delete the refusal test, add
   the two IQ2_S `SizeMismatch` asserts in its place, swap the empty-row list for the enum's own
   names). Check: `grep -n 'UnsupportedTensorType' src/quant/dequantize.zig` prints only the two
   doc-comment sentences that explain why the answer is gone, and
   `grep -c 'pub fn dequantize' src/quant/dequantize.zig` prints 1.
4. `src/quant/iq_tables.zig`: replace the "none of them reads `iq2s_grid` yet" sentence and
   delete the `_ = &iq2s_grid;` line from the trailing `test {}` block. Check: `git diff --stat
   src/quant/iq_tables.zig` shows 5 changed lines at the top and 1 deleted at the bottom, and no
   line of the tables moves.
5. `tests/golden/dequantize_test.zig`: Appendix B's five edits. Check:
   `grep -n 'iq2_s' tests/golden/dequantize_test.zig` prints 6 lines (embed, length comment
   absent, length assert, `golden` entry, header, and the count comment is absent), and
   `grep -c 'twelve' tests/golden/dequantize_test.zig` prints 0.
6. Run the golden acceptance alone: `zig build test 2>&1 | tail -20; echo exit=$?`. The expected
   output is `exit=0`. Lines beginning `sample 0 element ...: expected ..., dequantized ...` **are
   expected output on stderr** from the two negative tests that flip a byte on purpose; they do
   not mean failure - the exit code is the check (this is T-030's known trap).
7. Count the golden walk's coverage: `grep -c 'kind = \.iq2_s' tests/golden/dequantize_test.zig`
   prints 1 and `grep -n 'golden.len' tests/golden/dequantize_test.zig` prints
   `assert(golden.len == 13);`.
8. `fitness/run.sh . "$TMPDIR/fit-new"` - expected: `### Fitness: all gates pass`, with
   `line_length_max 100`, `fn_lines_max 48`, `vacuous_asserts 0`, `usize_count 0`, `tests 201`,
   `loc 10508` (the measured values of the scratch copy; see section 8).
9. `zig fmt src build.zig` and `git diff --stat` - the five files of section 3 and nothing else.

## 7. Tests

The eight tests of Appendix A (names verbatim, so `zig build test -Dtest=...` can name them), and
what each one separates:

1. `an all-zero IQ2_S block gives 1.0 everywhere, because grid entry 0 is eight bytes of 8` -
   `iq2s_grid[0] == 0x0808_0808_0808_0808` (asserted), and every one of the 256 elements is
   `0x3f80_0000`. Pins the `0.5 + field` then `* 0.25` order: folding the two factors into
   `d * 0.125 * (0.5 + field)` moves some elements off 1.0. The out buffer is prefilled with
   `@bitCast(@as(u32, 0xFFFF_FFFF))`, a NaN no quantizer can write, so an element left unwritten
   fails instead of agreeing with an expected zero.
2. `one index byte selects eight values, least-significant grid byte first, at 8-element steps` -
   `qs[0] = 1` (block byte 2) gives element 0 `0x40ac_0000` (5.375, grid byte 43) and elements
   1..7 `1.0`, so the u64 is read low byte first; `qs[31]` (block byte 33) lands at element 248,
   so an index owns 8 elements, not 1; elements 8 and 247 stay on entry 0, so indices do not
   overlap. `iq2s_grid[1] == 0x0808_0808_0808_082b` asserted.
3. `two qh bits per index: bit 0 is index 0's low bit and bit 7 is index 3's high bit` - four
   cases with all `qs` zero and `qh[0]` (block byte 66) one of `0x01`, `0x02`, `0x03`, `0x40`,
   each with its own 8-element window inside group 0 and 1.0 elsewhere in the group: `0x01` moves
   index 0 to entry 256 (`0x0819_0819_1919_1919`), `0x02` to entry 512
   (`0x1908_0819_082b_1919` - the two agree at element 0 and disagree at element 2, so the
   *bit order* is pinned, not just the shift), `0x03` to entry 768 (`0x192b_0808_1908_2b08`), and
   `0x40` moves index 3 (element 24) and leaves indices 0..2 at 1.0 - that case is what kills a
   mutant that drops the `& 0x300` and lets the shifted bits leak into the neighbouring indices.
4. `qh byte 1 belongs to group 1, 32 elements and one byte apart, qh byte 7 to group 7` -
   `qh[1]` (byte 67) and `qh[7]` (byte 73); element 32 and element 224 move, elements 0, 31, 63,
   223 and 255 stay at 1.0. Kills reading one `qh` byte for the whole block, and kills `qh` and
   `qs` advancing together.
5. `one scales byte prices two halves: low nibble the first 16, high nibble the next 16` -
   `scales[0]` (byte 74) `= 0x12`: elements 0 and 15 are `5.0`, elements 16 and 31 are `3.0`,
   elements 32 and 255 stay `1.0`. Nibble swap puts 3.0 at element 0; one scale per index puts
   5.0 at element 16. Both operands of the half boundary are covered (15 and 16).
6. `the last scales byte is the block's last byte and its high nibble is the widest field` -
   `scales[7]` (byte 81, `assert(81 == block_bytes - 1)`) `= 0xf0`: element 239 stays `1.0`,
   elements 240 and 255 are `0x41f8_0000` (31.0, `(0.5 + 15) * 0.25 * 8`, the widest nibble).
   Kills a scales offset one byte off and a nibble read from the wrong end.
7. `a sign byte masks its own 8 elements, and it lives in the second half of qs` - block byte 34
   (`qs[32]`, the sign byte of index 0 of group 0) `= 0x02` flips element 1 only, leaving 0, 2, 7,
   8; block byte 41 (`signs[7]`, index 3 of group 1) `= 0x80` flips element 63 (group 1's last),
   leaving 56, 62, 64; block byte 42 (`qs[40]`, index 0 of group 2) `= 0x02` flips element 65.
   Pins that `signs = qs + QK_K/8`, that the mask is `kmask_iq2xs[bit]` (`kmask_iq2xs[1] == 2`,
   `kmask_iq2xs[7] == 128` asserted) rather than `ksigns_iq2xs`, and that a sign bit belongs to
   element `bit` *of its own index*, not of its group.
8. `two IQ2_S blocks in a row are 82 bytes apart and each reads its own d and scales` - block 1
   starts at byte 82 with `d = f16 2.0` (byte 83 `= 0x40`) and `scales[0]` at byte 156
   (`assert(156 == 2 * block_bytes - scale_bytes)`) `= 0x0f`: elements 256 and 271 are
   `0x4278_0000` (62.0), elements 272 and 511 are `2.0`, and block 0's elements 0 and 255 stay
   `1.0`. Kills a `base` computed from `out` instead of `blocks`, and a per-block field that is
   not re-read.

In `src/quant/dequantize.zig` (Appendix B):

9. **Deleted**: `a format with no dequantizer yet is refused at its exact row size` (T-030's). The
   task says to delete it when nothing can reach it, and after step 3 nothing can: the switch has
   an arm for every name of `TensorType`.
10. `row sizes that are not a whole number of blocks are refused`, extended in place, gains
    `dequantize(.iq2_s, blocks[0..81], values[0..256])` and
    `dequantize(.iq2_s, blocks[0..83], values[0..256])`, both `error.SizeMismatch` - one value on
    **each** side of the 82-byte row, so a `>=` mutant and a `<=` mutant both die. The elements
    count (256) is IQ2_S's own `block_elements`, taken from `tensor_type.zig`, so only the byte
    count is wrong.
11. `an empty row dequantizes to nothing, for every format of the enum` (renamed) - every name of
    `TensorType` through `@typeInfo(TensorType).@"enum".field_names` dequantizes an empty row with
    no error. The old trailing `expectError(error.UnsupportedTensorType, ...)` for `.iq2_s` goes;
    the loop now covers `.iq2_s` itself, which is the negative space of this task: an empty IQ2_S
    row must *not* be refused.

In `tests/golden/dequantize_test.zig` (no new `test` declaration; the existing walk grows):
12. `all samples of the thirteen walked formats dequantize to the values ggml wrote, bit for bit`
    - the renamed walk now includes `samples_iq2_s` (2 samples of 4096 elements each), compared
    bit for bit, and its `comptime` block asserts `samples_iq2_s.len == 35_424` and
    `golden.len == 13`. This is the acceptance test of the task; the eight unit tests above never
    touch a golden file.

Test count after the change: `zig build test` compiles **201** test declarations over `src/` and
`tests/` (measured in the scratch copy: 194 before, +8 new IQ2_S tests, -1 deleted refusal test).

## 8. Fitness risks

- **line-length (<= 100)**: the highest risk, because `zig fmt` re-wraps nothing and the module
  headers are prose. Appendix A's longest line is 100 columns; the two doc reflows in Appendix B
  also had to be re-wrapped (the scratch copy measured 109 and 113 before the rewrap). Do not add
  a trailing comment to a full-width line.
- **no-vacuous-asserts**: three asserts were rewritten in the scratch copy for this gate; the
  versions in Appendix A are the ones that pass it (`vacuous_asserts 0`). Do not "improve"
  `assert(31 == 2 * half_elements - 1)` into `assert(half_elements == 16)`, and do not add an
  assert restating `block_bytes = 82` against the literal 82.
- **explicit-int-sizes** (`usize_count` no_increase, 0 today): no `usize` annotation may appear.
  Loop indices from `for (0..n)` are `usize` implicitly; that is why the shifts and multiplies go
  through `@as(u4, @intCast(index))` and `@as(u6, @intCast(byte))`, and why the qh case table uses
  `inline for` (so `case.at` is a comptime count and `element - case.at` needs no annotation).
- **assertion-density (>= 2)**: 2.2 today; the new file adds 133 functions' worth of asserts
  against 4 more than before, and the measured value drops to 2.1964 - still passing, but do not
  delete asserts from other files.
- **tests-never-shrink**: 194 -> 201, so the deleted refusal test is covered.
- **function-length (<= 70)**: `fn_lines_max` stays 48 (from another file); the longest function
  here is `dequantize_iq2_s` at 34 lines.
- **no-history-comments**: no `T-0NN`, no "previously", no "now" in any comment added here - the
  reworded doc comments in Appendix B are checked against the gate's patterns.
- **mutation-score**: the survivors to expect are none in the new file if all 8 unit tests plus
  the golden walk run; a mutant on the `& grid_high_mask`, on `scales[index / 2]`, on
  `index * grid_bytes + byte` or on `blocks[high_at + group]` is killed by tests 3, 4, 5, 7.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 48, "line_length_max": 100, "assert_density": 2.1964, "asserts": 246, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "tests": 201, "usize_count": 0, "allocation_sites": 2, "history_refs": 0, "inspect_real_ok": 1, "todo_count": 0, "loc": 10508, "files": 23, "functions": 133, "density_functions": 112}
```

All values above are the output of `jq -c '.metrics | ...'` on `fitness/run.sh` run over the
finished scratch copy, not estimates. The baseline run over this tree unchanged is `tests 194`,
`loc 10106`, `files 22`, `asserts 242`, `assert_density 2.2`, everything else equal.

## 9. Out of scope

- Do **not** add or regenerate anything under `tests/golden/` (no `.bin` file, no
  `tests/golden/gen/run.sh` change, no new `.zig` test file). `iq2s_grid`'s golden table file
  already exists and is already compared.
- Do not add `iq2s_grid` to `src/quant/iq_tables.zig` - it is there (lines 344-436). Do not
  reformat, re-sort or re-emit any table.
- Do not touch `src/gguf/tensor_type.zig`, `src/gguf/*`, `src/quant/float.zig`,
  `src/quant/q2_0.zig`, `src/quant/q8_0.zig`, `src/quant/k_quants.zig`, `src/quant/iq4.zig`,
  `src/quant/iq3_xxs.zig`, `src/quant/iq3_s.zig`, `src/quant.zig`, `build.zig`, `bench/`,
  `docs/`, `fitness/`.
- Do not remove `error.UnsupportedTensorType` from `src/gguf/tensor_type.zig` (or from
  `tensor_info.zig` / `file.zig` if they mention it): those still answer it for a numeric tensor
  id. Only `quant/dequantize.zig`'s error set shrinks.
- Do not add an encoder (`quantize_iq2_s`), a row wrapper in `quant/float.zig`, an ops change, or
  a CLI change. This task is dequantization only.
- Do not write a mutation-test run, and do not write a report file. The only files you may write
  are the five of section 3 plus your own `round-N/implementer.md`.
- Do not add `test { _ = &dequantize_iq2_s; }`-style anchors: `src/main.zig` imports the file and
  `dequantize.zig` calls it, so it is already anchored.

## Appendix A - `src/quant/iq2_s.zig` (whole file, verbatim)

Measured in the scratch copy exactly as it appears here (406 lines): `zig build test` exit 0,
`fitness/run.sh` all gates pass.

```zig
//! IQ2_S dequantized to f32: a port of `dequantize_row_iq2_s`
//! (`ggml/src/ggml-quants.c:2543`), the entry ggml reaches for this type through its `to_float`
//! slot (`ggml/src/ggml.c:845`). `block_iq2_s` (`ggml/src/ggml-common.h:396-401`) is one stored
//! f16 `d`, `qs[QK_K/4]` = 64 bytes, `qh[QK_K/32]` = 8 bytes and `scales[QK_K/32]` = 8 bytes:
//! 82 bytes for `QK_K` = 256 elements, which is `tensor_type.zig`'s 82 bytes for 256 elements and
//! ggml's own `static_assert` at `ggml-common.h:402`.
//!
//! A 10-bit index selects one `iq2s_grid` entry (`ggml-common.h:758`), a u64 that is eight f32
//! grid values stored little-endian. `qs` holds the low 8 bits and `qh` the top two: ggml builds
//! the index as `qs[l] | (qh[ib32] << (8 - 2*l) & 0x300)` (`ggml-quants.c:2561`), so index `l` of
//! a group takes bits `2*l` and `2*l + 1` of that group's `qh` byte, and the `& 0x300` drops the
//! six bits of that byte that belong to the group's other three indices. Only `QK_K/8` = 32 of
//! the 64 `qs` bytes are indices, because one index owns eight values: 32 indices of 8 values is
//! a whole block. And `block_iq2_s` has no `signs` field at all - ggml reads the signs as
//! `qs + QK_K/8` (`ggml-quants.c:2554`), so the second half of `qs`, its bytes 32..63, holds 32
//! sign mask bytes, one per index. A sign flips the value, it never scales it: the magnitude of a
//! value comes from the grid entry and the scale alone.
//!
//! One `scales` byte prices one group of 32 elements, and its two nibbles are that group's two
//! halves of 16 elements each, as `d * (0.5 + field) * 0.25` (`ggml-quants.c:2557-2558`). Every
//! float operation is ggml's, in ggml's order, with no `@mulAdd` and no reassociation, which is
//! what the `-ffp-contract=off` build of ggml that wrote `tests/golden/quant/iq2_s.bin` computes.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const tables = @import("iq_tables.zig");

/// Elements in one IQ2_S block. Units: elements. `QK_K` of `ggml-common.h:89`.
const block_elements: u32 = 256;
/// Bytes in one IQ2_S block. Units: bytes. `sizeof(block_iq2_s)` of `ggml-common.h:396-401`.
const block_bytes: u32 = 82;
/// Bytes of the stored f16 `d`, the one scale an entire block shares. Units: bytes.
const half_bytes: u32 = 2;
/// Grid index bytes of one block, one per 8 elements. Units: bytes, `QK_K/8`.
const index_bytes: u32 = 32;
/// Sign mask bytes of one block, the second half of ggml's `qs`. Units: bytes, `QK_K/8`.
const sign_bytes: u32 = 32;
/// Bytes of ggml's `qh`: two high index bits per grid index. Units: bytes, `QK_K/32`.
const high_bytes: u32 = 8;
/// Bytes of ggml's `scales`: one per group of 32 elements. Units: bytes, `QK_K/32`.
const scale_bytes: u32 = 8;

const group_count: u32 = 8; // groups of 32 elements in one block, ggml's `ib32`
const group_elements: u32 = 32;
const group_indices: u32 = 4; // grid index bytes in one group, ggml's `l`
const grid_bytes: u32 = 8; // one u64 grid entry holds eight f32 values
const half_elements: u32 = 16; // elements one scale nibble prices, ggml's `db[l/2]`

const nibble_mask: u8 = 0x0f; // ggml's `& 0xf`, the low nibble of a scales byte
const nibble_bits: u5 = 4; // the shift that reads the high nibble
/// ggml's `0.5f` of `ggml-quants.c:2557`, added to the scale field. Units: scale steps.
const scale_offset: f32 = 0.5;
/// ggml's `0.25f`, multiplied in after the sum. Units: a factor.
const scale_step: f32 = 0.25;

const grid_high_mask: u16 = 0x300; // ggml's `& 0x300`, the two index bits in place
const grid_low_bits: u4 = 8; // ggml's `8` in `qh[ib32] << (8 - 2*l)`
const grid_index_step: u4 = 2; // ggml's `2*l`: each index takes two bits of qh
const grid_index_bits: u6 = 10; // 8 bits of qs plus 2 bits of qh reach the whole grid
const byte_bits: u6 = 8; // bits in one u64 grid entry: 8 bytes of 8 bits

const sign_negative: f32 = -1.0;
const sign_positive: f32 = 1.0;

/// The sign of one element of an 8-element index: bit `kmask_iq2xs[bit]` of that index's sign
/// byte, exactly ggml's `signs[l] & kmask_iq2xs[j] ? -1.f : 1.f` (`ggml-quants.c:2563`).
fn sign_of(signs: u8, bit: u3) f32 {
    return if (signs & tables.kmask_iq2xs[bit] != 0) sign_negative else sign_positive;
}

/// The 32 values of one group: four indices of eight grid bytes each. `high_bits` is the group's
/// `qh` byte, `indices` its four `qs` bytes, `signs` its four sign bytes (one per index), and
/// `scales` the group's two half scales, ggml's `db`: index 0 and 1 take `scales[0]`, index 2 and
/// 3 take `scales[1]`.
fn decode_group(
    high_bits: u8,
    indices: *const [group_indices]u8,
    signs: *const [group_indices]u8,
    scales: [2]f32,
    values: []f32,
) void {
    assert(values.len == group_elements); // the caller builds this slice out of the row
    assert(signs.len == group_indices); // one sign byte per index, inside the block

    for (0..group_indices) |index| {
        // ggml's `(qh[ib32] << (8 - 2*l) & 0x300)`: index `index` takes bits `2*index` and
        // `2*index + 1` of the group's qh byte, and the mask drops the other six.
        const shift: u4 = grid_low_bits - grid_index_step * @as(u4, @intCast(index));
        const grid_index: u16 = @as(u16, indices[index]) |
            ((@as(u16, high_bits) << shift) & grid_high_mask);
        const grid: u64 = tables.iq2s_grid[grid_index];
        const scale: f32 = scales[index / 2]; // ggml's `db[l/2]`
        const index_signs: u8 = signs[index];

        for (0..grid_bytes) |byte| {
            const bit_shift: u6 = byte_bits * @as(u6, @intCast(byte));
            const value: f32 = @floatFromInt(@as(u8, @truncate(grid >> bit_shift)));
            // The index owns 8 consecutive elements, and its sign byte masks them one by one.
            const at = index * grid_bytes + byte;
            values[at] = scale * value * sign_of(index_signs, @intCast(byte));
        }
    }
}

/// `dequantize_row_iq2_s` over a whole row: `blocks.len == (out.len / 256) * 82`.
pub fn dequantize_iq2_s(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // the caller walks whole GGUF rows
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes);

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        // ggml's qs, then its qh, then its scales; the signs are inside qs, after the indices.
        const indices_at = base + half_bytes;
        const signs_at = indices_at + index_bytes;
        const high_at = signs_at + sign_bytes;
        const scales_at = high_at + high_bytes;
        const row = block_index * block_elements;

        for (0..group_count) |group| {
            const scale_byte: u8 = blocks[scales_at + group];
            const low_field: f32 = @floatFromInt(scale_byte & nibble_mask);
            const high_field: f32 = @floatFromInt(scale_byte >> nibble_bits);
            // ggml's two `db` entries, in its order: the sum first, then the two multiplications.
            const scales = [2]f32{
                d * (scale_offset + low_field) * scale_step,
                d * (scale_offset + high_field) * scale_step,
            };
            decode_group(
                blocks[high_at + group],
                blocks[indices_at + group * group_indices ..][0..group_indices],
                blocks[signs_at + group * group_indices ..][0..group_indices],
                scales,
                out[row + group * group_elements ..][0..group_elements],
            );
        }
    }
}

comptime {
    // A GGUF IQ2_S row is read from the sizes tensor_type.zig gives, not from these copies.
    assert(block_bytes == tensor_type_module.block_bytes(.iq2_s));
    assert(block_elements == tensor_type_module.block_elements(.iq2_s));
    assert(block_bytes == half_bytes + index_bytes + sign_bytes + high_bytes + scale_bytes);
    assert(group_count * group_elements == block_elements);
    assert(group_indices * grid_bytes == group_elements);
    assert(group_count * group_indices == index_bytes);
    // ggml's `signs = qs + QK_K/8`: the signs are as long as the indices, one mask byte per index,
    // and the two together are exactly the 64-byte qs field.
    assert(sign_bytes == index_bytes);
    assert(index_bytes + sign_bytes == block_elements / 4); // ggml's qs field, QK_K/4 bytes
    // Two high index bits per index byte, and one sign bit per element of the block.
    assert(high_bytes * byte_bits == 2 * index_bytes);
    assert(sign_bytes * byte_bits == block_elements);
    assert(scale_bytes == group_count); // one scales byte per group of 32 elements
    assert(group_elements == 2 * half_elements); // and its two nibbles price two halves
    // The 10-bit index reaches the grid exactly: no entry is unreachable, none out of range.
    assert(tables.iq2s_grid.len == 1 << grid_index_bits);
    assert(tables.kmask_iq2xs.len == grid_bytes); // one mask bit per element of an index
    assert(grid_high_mask == (1 << grid_index_bits) - (1 << 8)); // bits 8 and 9 of the index
}

test "an all-zero IQ2_S block gives 1.0 everywhere, because grid entry 0 is eight bytes of 8" {
    // Every index is 0 and every scale nibble is 0, so every value is
    // 1.0 * (0.5 + 0) * 0.25 * 8. A scale folded into one factor, a sign folded into the scale, or
    // a grid entry read as one number rather than eight bytes moves some of them off 1.0. The
    // unwritten value is a NaN no dequantizer can make, so an element left alone shows up here.
    const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
    comptime {
        assert(tables.iq2s_grid[0] == 0x0808_0808_0808_0808);
        assert(255 == block_elements - 1);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0 at bytes 0-1
    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_iq2_s(&blocks, &values);
    for (0..block_elements) |index| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[index])));
    }
}

test "one index byte selects eight values, least-significant grid byte first, at 8-element steps" {
    // `qs[0]` = 1 selects grid entry 1 = 0x0808_0808_0808_082b: element 0 takes the low byte 43
    // and elements 1..7 the byte 8. `qs[31]`, the last index byte at block byte 33, lands at
    // element 31*8 = 248. Element 8, the next index, stays on entry 0.
    comptime {
        assert(tables.iq2s_grid[1] == 0x0808_0808_0808_082b);
        assert(31 == index_bytes - 1);
        assert(248 == (index_bytes - 1) * grid_bytes);
        assert(33 == half_bytes + index_bytes - 1);
        assert(8 == (tables.iq2s_grid[1] >> byte_bits) & 0xff); // entry 1's byte 1 is an 8
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[2] = 1; // qs[0] at block byte 2
    blocks[2 + 31] = 1; // qs[31], the last index byte, at block byte 33
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x40ac_0000), @as(u32, @bitCast(values[0]))); // 5.375
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[1]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8]))); // entry 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[247])));
    try std.testing.expectEqual(@as(u32, 0x40ac_0000), @as(u32, @bitCast(values[248]))); // 5.375
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[249])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "two qh bits per index: bit 0 is index 0's low bit and bit 7 is index 3's high bit" {
    // All indices are 0, so `qh` alone moves them. qh 0x01 puts bit 0 of the byte on index 0 only:
    // its index becomes 256 (entry 0x0819_0819_1919_1919, eight bytes of 25 and 8), and the other
    // three indices of the group stay on entry 0, because `& 0x300` drops the shifted bits that
    // belong to them. qh 0x02 moves index 0 to entry 512 instead - the two agree at element 0 and
    // disagree at element 2 - and qh 0x40 moves index 3 to entry 256, 24 elements in.
    const cases = [_]struct { qh: u8, at: u8, want: [8]u32 }{
        .{
            .qh = 0x01,
            .at = 0,
            .want = .{
                0x4048_0000, 0x4048_0000, 0x4048_0000, 0x4048_0000, // entry 256: 25, 25, 25, 25
                0x4048_0000, 0x3f80_0000, 0x4048_0000, 0x3f80_0000, // 25, 8, 25, 8
            },
        },
        .{
            .qh = 0x02,
            .at = 0,
            .want = .{
                0x4048_0000, 0x4048_0000, 0x40ac_0000, 0x3f80_0000, // entry 512: 25, 25, 43, 8
                0x4048_0000, 0x3f80_0000, 0x3f80_0000, 0x4048_0000, // 25, 8, 8, 25
            },
        },
        .{
            .qh = 0x03,
            .at = 0,
            .want = .{
                0x3f80_0000, 0x40ac_0000, 0x3f80_0000, 0x4048_0000, // entry 768: 8, 43, 8, 25
                0x3f80_0000, 0x3f80_0000, 0x40ac_0000, 0x4048_0000, // 8, 8, 43, 25
            },
        },
        .{
            .qh = 0x40,
            .at = 24,
            .want = .{
                0x4048_0000, 0x4048_0000, 0x4048_0000, 0x4048_0000, // index 3 takes entry 256
                0x4048_0000, 0x3f80_0000, 0x4048_0000, 0x3f80_0000, // and indices 0..2 stay at 1.0
            },
        },
    };
    comptime {
        assert(tables.iq2s_grid[256] == 0x0819_0819_1919_1919);
        assert(tables.iq2s_grid[512] == 0x1908_0819_082b_1919);
        assert(tables.iq2s_grid[768] == 0x192b_0808_1908_2b08);
        assert(24 == 3 * grid_bytes); // index 3 of the group, 3 indices in
        assert(66 == half_bytes + index_bytes + sign_bytes); // qh starts at block byte 66
    }
    // `inline for` so `case.at` is a comptime-known count: the loop index below is a whole-group
    // index and the case says which 8 of the group's 32 elements its qh byte moves.
    inline for (cases) |case| {
        var blocks: [block_bytes]u8 = @splat(0);
        blocks[1] = 0x3c; // d = f16 1.0
        blocks[66] = case.qh; // qh[0]
        var values: [block_elements]f32 = undefined;
        dequantize_iq2_s(&blocks, &values);
        for (0..group_elements) |element| {
            // Every element this qh byte does not reach stays on grid entry 0, at 1.0.
            const moved = element >= case.at and element < case.at + grid_bytes;
            const want: u32 = if (moved) case.want[element - case.at] else 0x3f80_0000;
            try std.testing.expectEqual(want, @as(u32, @bitCast(values[element])));
        }
    }
}

test "qh byte 1 belongs to group 1, 32 elements and one byte apart, qh byte 7 to group 7" {
    // A port that kept ggml's `qh` and `qs` advancing together but read one qh byte for the whole
    // block leaves group 1's indices on entry 0, so element 32 would stay at 1.0.
    comptime {
        assert(group_elements == 4 * grid_bytes); // a group holds 4 indices of 8 elements
        assert(224 == 7 * group_elements); // group 7 at element 224
        assert(73 == half_bytes + index_bytes + sign_bytes + high_bytes - 1); // qh[7]
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[67] = 0x01; // qh[1]
    blocks[73] = 0x01; // qh[7], the last qh byte
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // group 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[31])));
    try std.testing.expectEqual(@as(u32, 0x4048_0000), @as(u32, @bitCast(values[32]))); // 3.125
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[37]))); // entry 256
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[40]))); // index 1
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[63])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[223])));
    try std.testing.expectEqual(@as(u32, 0x4048_0000), @as(u32, @bitCast(values[224]))); // 3.125
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "one scales byte prices two halves: low nibble the first 16, high nibble the next 16" {
    // scales[0] = 0x12: the group's first 16 elements get d * (0.5 + 2) * 0.25 * 8 = 5.0 and its
    // second 16 get d * (0.5 + 1) * 0.25 * 8 = 3.0. A port that swapped the nibbles puts 3.0 at
    // element 0, and one that took one scale per index puts 5.0 at element 16.
    comptime {
        assert(74 == half_bytes + index_bytes + sign_bytes + high_bytes); // scales start at 74
        assert(15 == half_elements - 1); // the last element of the group's first half
        assert(31 == 2 * half_elements - 1); // the last element of the group
        assert(63 == 2 * group_elements - 1); // the last element of group 1
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[74] = 0x12; // scales[0]
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[0]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[15]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[16]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[31]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[32]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255]))); // 1.0
}

test "the last scales byte is the block's last byte and its high nibble is the widest field" {
    // scales[7] = 0xf0: group 7's first half keeps 0.5 * 0.25 * 8 = 1.0 and its second half gets
    // (0.5 + 15) * 0.25 * 8 = 31.0, the widest value a nibble can price. A byte read one place
    // off, or a nibble taken from the wrong end, moves element 240 off 31.0.
    comptime {
        assert(81 == block_bytes - 1); // scales[7] is the block's last byte
        assert(224 == 7 * group_elements); // group 7 starts at element 224
        assert(240 == 7 * group_elements + half_elements); // and its second half starts at 240
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[81] = 0xf0; // scales[7]
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[223])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[224])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[239])));
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[240]))); // 31.0
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[255]))); // 31.0
}

test "a sign byte masks its own 8 elements, and it lives in the second half of qs" {
    // There is no signs array in `block_iq2_s`: ggml points at `qs + QK_K/8`, so the sign byte of
    // index 0 of group 0 is `qs[32]`, block byte 34, and the one of index 0 of group 2 is
    // `qs[40]`, block byte 42 - inside the 64-byte `qs` field, before qh starts at 66. Bit 1 of
    // such a byte (`kmask_iq2xs[1]`) flips the second element of that index's 8, and bit 7
    // (`kmask_iq2xs[7]`) the last; a port that read bit `j` as element `j` of the group, or that
    // looked the byte up in `ksigns_iq2xs`, moves these.
    comptime {
        assert(34 == half_bytes + index_bytes); // the first sign byte, at qs[32]
        assert(42 == half_bytes + index_bytes + 2 * group_indices); // qs[40], group 2's first
        assert(41 == half_bytes + index_bytes + group_indices + 3); // signs[7]
        assert(42 < half_bytes + index_bytes + sign_bytes); // and still inside qs
        assert(63 == 2 * group_elements - 1); // group 1's last element
        assert(65 == 2 * group_elements + 1); // group 2's second element
        assert(tables.kmask_iq2xs[1] == 2);
        assert(tables.kmask_iq2xs[7] == 128);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[34] = 0x02; // the sign byte of index 0 of group 0
    blocks[41] = 0x80; // signs[7]: index 3 of group 1, bit 7
    blocks[42] = 0x02; // the sign byte of index 0 of group 2
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // +1.0
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[1]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[2])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[39]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[56]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[62]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[63]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[64])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[65]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "two IQ2_S blocks in a row are 82 bytes apart and each reads its own d and scales" {
    // Block 1 starts at byte 82: its d = f16 2.0 and its scales[0] = 0x0f (byte 156) give
    // elements 256..271 the value 2 * (0.5 + 15) * 0.25 * 8 = 62.0 and its second half of that
    // group 2 * (0.5 + 0) * 0.25 * 8 = 2.0, which its other groups keep to the end of the row.
    comptime {
        assert(156 == 2 * block_bytes - scale_bytes); // block 1's first scales byte
        assert(271 == block_elements + half_elements - 1);
        assert(511 == 2 * block_elements - 1);
    }
    var blocks: [2 * block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // block 0: d = f16 1.0
    blocks[83] = 0x40; // block 1: d = f16 2.0 at bytes 82-83
    blocks[156] = 0x0f; // block 1's scales[0]
    var values: [2 * block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[256]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[271]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[272]))); // 2.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[511]))); // 2.0
}
```

## Appendix B - exact edits to the four existing files

Applied and measured together with Appendix A in the scratch copy: `zig build test` exit 0
and `fitness/run.sh` all gates pass. Unified diffs against this tree as it stands
today (`diff -u`), so apply them as a patch or retype them - either way the result must
be byte-identical to what these hunks describe.

### `src/main.zig`

```diff
@@ -542,6 +542,7 @@
     _ = @import("quant/dequantize.zig");
     _ = @import("quant/float.zig");
     _ = @import("quant/iq4.zig");
+    _ = @import("quant/iq2_s.zig");
     _ = @import("quant/iq3_xxs.zig");
     _ = @import("quant/iq3_s.zig");
     _ = @import("quant/iq_tables.zig");
```

### `src/quant/iq_tables.zig`

```diff
@@ -1,10 +1,10 @@
 //! The lookup tables the IQ formats decode through, copied entry for entry from
 //! `ggml/src/ggml-common.h`. An IQ code is not a value: it is an index into one of these arrays,
 //! and an entry copied wrong is one weight read wrong - the samples of `tests/golden/quant/` walk
-//! only part of these arrays, and none of them reads `iq2s_grid` yet. The test at the bottom of
-//! `tests/golden/` therefore compares every entry of every table with the file that
-//! `tests/golden/gen/run.sh` writes out of ggml's own arrays, so a typo in any of the 1792 grid
-//! entries below fails there whatever else the model does.
+//! only part of these arrays, and each of the three grids below is read by the dequantizer of
+//! its own format. The test at the bottom of `tests/golden/` therefore compares every entry of
+//! every table with the file that `tests/golden/gen/run.sh` writes out of ggml's own arrays, so a
+//! typo in any of the 1792 grid entries below fails there whatever else the model does.
 //!
 //! The grid entries hold four element values packed little-endian into one integer: ggml reads
 //! them back as a `const uint8_t *`, and `quant/iq3_xxs.zig` does the same with shifts, so entry
@@ -438,5 +438,4 @@
 
 test {
     _ = &first_difference;
-    _ = &iq2s_grid;
 }
```

### `src/quant/dequantize.zig`

```diff
@@ -2,11 +2,11 @@
 //! a row with `gguf/tensor_type.zig`, refuses a byte count that is not that price, and hands it
 //! to the dequantizer of its own format. Every format reaches f32 through here, so the size
 //! relation of `row_bytes` is checked once rather than once per format, and a format whose
-//! dequantizer does not exist yet answers instead of doing nothing. Twelve of the thirteen tensor
-//! types reach f32 through this function: nine by dequantization (`q8_0`, `q2_0`, `q4_k`, `q5_k`,
-//! `q6_k`, `iq4_nl`, `iq4_xs`, `iq3_xxs`, `iq3_s`) and three that need no table (`f32`, `f16`,
-//! `bf16`); the one left - `iq2_s` - is named by the switch itself, so a format added to
-//! `tensor_type.zig` fails to compile here rather than answering `UnsupportedTensorType`.
+//! dequantizer does not exist yet answers instead of doing nothing. All thirteen tensor types
+//! reach f32 through this function: ten by dequantization (`q8_0`, `q2_0`, `q4_k`, `q5_k`, `q6_k`,
+//! `iq4_nl`, `iq4_xs`, `iq3_xxs`, `iq3_s`, `iq2_s`) and three that need no table (`f32`, `f16`,
+//! `bf16`). Every arm of the switch is written out, so a format added to `tensor_type.zig` fails
+//! to compile here rather than answering `UnsupportedTensorType`.
 //!
 //! The row functions of `quant/float.zig` are what the ops area will call directly once it has
 //! priced a row itself; this is the entry point that has not priced anything yet.
@@ -16,6 +16,7 @@
 
 const tensor_type_module = @import("../gguf/tensor_type.zig");
 const float = @import("float.zig");
+const iq2_s = @import("iq2_s.zig");
 const iq4 = @import("iq4.zig");
 const iq3_xxs = @import("iq3_xxs.zig");
 const iq3_s = @import("iq3_s.zig");
@@ -30,10 +31,9 @@
 /// `blocks` must be exactly `row_bytes(tensor_type, out.len)` bytes, else `error.SizeMismatch`. A
 /// row length that is not a whole number of blocks is `error.NotBlockAligned`, and one past
 /// `row_elements_max` is `error.TooManyElements`: both are answers of `row_bytes`, and both are
-/// given before `blocks` is read at all. A format with no dequantizer yet is
-/// `error.UnsupportedTensorType`, which is the answer for a whole tensor rather than a partial
-/// one: `out` is left untouched by a refusal. Nothing is allocated and no view of `blocks`
-/// outlives the call, so `blocks` may be a window into a mapped shard instead of a copy of one.
+/// given before `blocks` is read at all. A refusal leaves `out` untouched. Nothing is allocated
+/// and no view of `blocks` outlives the call, so `blocks` may be a window into a mapped shard
+/// instead of a copy of one.
 pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void {
     // No assertion here: every claim this function could make about its arguments is already a
     // documented error answer below, and asserting one would turn a refusal into a panic. The
@@ -66,7 +66,13 @@
         // 8 bytes carrying the 9th bit of each index, 32 sign mask bytes and 4 bytes of group
         // scales - and its values come from `iq3s_grid` in `quant/iq_tables.zig`.
         .iq3_s => iq3_s.dequantize_iq3_s(blocks, out),
-        .iq2_s => return error.UnsupportedTensorType,
+        // The 2.5625 bpw format: `quant/iq2_s.zig`, `dequantize_row_iq2_s` at
+        // `ggml-quants.c:2543`, the entry ggml reaches for this type through `to_float`
+        // (`ggml/src/ggml.c:845`). An IQ2_S block is 82 bytes - one f16 `d`, 32 grid index bytes,
+        // the 32 sign mask bytes that share ggml's `qs` field with those indices, 8 bytes carrying
+        // the two top index bits of each index, and 8 bytes of half-group scales - and its values
+        // come from `iq2s_grid` in `quant/iq_tables.zig`.
+        .iq2_s => iq2_s.dequantize_iq2_s(blocks, out),
     }
 }
 
@@ -180,28 +186,14 @@
     const iq3_s_long = dequantize(.iq3_s, blocks[0..111], values[0..256]);
     try std.testing.expectError(error.SizeMismatch, iq3_s_short);
     try std.testing.expectError(error.SizeMismatch, iq3_s_long);
-}
-
-test "a format with no dequantizer yet is refused at its exact row size" {
-    // One whole block of the one format with no dequantizer: elements and bytes come from the
-    // table of `gguf/tensor_type.zig`, so this row is exactly `row_bytes` of its format and only
-    // the dispatch can refuse it. `iq3_s` is not here: its own arm answers below, at the empty
-    // row, and `tests/golden/dequantize_test.zig` walks its full blocks.
-    const Case = struct { kind: TensorType, elements: u32, bytes: u32 };
-    const cases = [_]Case{
-        .{ .kind = .iq2_s, .elements = 256, .bytes = 82 },
-    };
-    comptime {
-        assert(cases.len == 1); // every format of the table with no arm in the switch above
-        assert(cases[0].bytes == tensor_type_module.block_bytes(.iq2_s));
-    }
 
-    var blocks: [fixture_block_bytes]u8 = undefined;
-    var values: [256]f32 = undefined;
-    for (cases) |case| {
-        const refused = dequantize(case.kind, blocks[0..case.bytes], values[0..case.elements]);
-        try std.testing.expectError(error.UnsupportedTensorType, refused);
-    }
+    // IQ2_S: those 256 elements price 82 bytes, 16 fewer than IQ3_XXS's and 128 fewer than
+    // Q6_K's, so 81 of them and 83 of them are both refused for that row - and with the arm below
+    // the size check, a row function handed 81 bytes would assert there instead of answering here.
+    const iq2_s_short = dequantize(.iq2_s, blocks[0..81], values[0..256]);
+    const iq2_s_long = dequantize(.iq2_s, blocks[0..83], values[0..256]);
+    try std.testing.expectError(error.SizeMismatch, iq2_s_short);
+    try std.testing.expectError(error.SizeMismatch, iq2_s_long);
 }
 
 test "the size answer comes first, and the row answer before it" {
@@ -225,18 +217,15 @@
     try std.testing.expectError(error.SizeMismatch, f32_cut);
 }
 
-test "an empty row dequantizes to nothing, supported or not" {
+test "an empty row dequantizes to nothing, for every format of the enum" {
     const no_blocks: [0]u8 = .{};
     var no_values: [0]f32 = .{};
-    inline for ([_]TensorType{
-        .f32, .f16, .bf16, .q8_0, .q2_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .iq3_xxs, .iq3_s,
-    }) |kind| {
-        try dequantize(kind, &no_blocks, &no_values);
+    // The enum's own names, not a written-out list, so a format added to `tensor_type.zig` is in
+    // this loop before it has an arm. Zero elements is a legal row of zero bytes of every format,
+    // and no arm reads `blocks` or `out` when both are empty.
+    inline for (@typeInfo(TensorType).@"enum".field_names) |name| {
+        try dequantize(@field(TensorType, name), &no_blocks, &no_values);
     }
-    // Zero elements is a legal row of zero bytes of every format, so an unimplemented format is
-    // refused as a format rather than as a size.
-    const refused = dequantize(.iq2_s, &no_blocks, &no_values);
-    try std.testing.expectError(error.UnsupportedTensorType, refused);
 }
 
 test "the dispatch writes every element of out, in the file's byte order" {
```

### `tests/golden/dequantize_test.zig`

```diff
@@ -1,12 +1,12 @@
 //! The dequantized values of the golden samples in `tests/golden/quant/`, compared with what ggml
 //! wrote for the same bytes. Every sample of `f32.bin`, `f16.bin`, `bf16.bin`, `q8_0.bin`,
-//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin`, `q6_k.bin`, `iq4_nl.bin`, `iq4_xs.bin`, `iq3_xxs.bin` and
-//! `iq3_s.bin` is walked, its block bytes run through `quant.dequantize`, and each value set
-//! against the sample's own f32 by bit pattern rather than by numeric equality, because the
-//! synthetic samples carry NaNs and a negative zero, which a numeric comparison either refuses or
-//! waves through. A mismatch prints the sample, the element index, and both bit patterns. What
-//! the framing of these files means is `framing_test.zig`'s to check; this file reads the bytes
-//! that framing describes.
+//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin`, `q6_k.bin`, `iq4_nl.bin`, `iq4_xs.bin`, `iq3_xxs.bin`,
+//! `iq3_s.bin` and `iq2_s.bin` is walked, its block bytes run through `quant.dequantize`, and
+//! each value set against the sample's own f32 by bit pattern rather than by numeric equality,
+//! because the synthetic samples carry NaNs and a negative zero, which a numeric comparison
+//! either refuses or waves through. A mismatch prints the sample, the element index, and both
+//! bit patterns. What the framing of these files means is `framing_test.zig`'s to check; this
+//! file reads the bytes that framing describes.
 
 const std = @import("std");
 const assert = std.debug.assert;
@@ -24,6 +24,7 @@
 const samples_iq4_xs = @embedFile("quant/iq4_xs.bin");
 const samples_iq3_xxs = @embedFile("quant/iq3_xxs.bin");
 const samples_iq3_s = @embedFile("quant/iq3_s.bin");
+const samples_iq2_s = @embedFile("quant/iq2_s.bin");
 
 // The five IQ lookup tables, as ggml's own arrays hold them: raw little-endian elements, no header.
 const golden_kmask_iq2xs = @embedFile("quant/tables/kmask_iq2xs.bin");
@@ -50,7 +51,7 @@
 const file_bytes_max: u64 = 65_568;
 
 comptime {
-    // The twelve files, at their lengths on disk: a sample section is 16 header bytes plus
+    // The thirteen files, at their lengths on disk: a sample section is 16 header bytes plus
     // the blocks plus 4 bytes per element, so a length here pins how many samples a file holds.
     assert(samples_f32.len == 65_568);
     assert(samples_f16.len == 49_242);
@@ -71,11 +72,14 @@
     assert(samples_iq4_nl.len == 37_408); // 16 + 2304 + 16384, then 16 + 2304 + 16384
     assert(samples_iq4_xs.len == 37_152); // 16 + 2176 + 16384, then 16 + 2176 + 16384
     // 1568 block bytes is 16 IQ3_XXS blocks of 98 bytes, the same 4096 elements of 16_384 value
-    // bytes as the other eight quantized files.
+    // bytes as the other nine quantized files.
     assert(samples_iq3_xxs.len == 35_936); // 16 + 1568 + 16384, then 16 + 1568 + 16384
     // 1760 block bytes is 16 IQ3_S blocks of 110 bytes, the same 4096 elements of 16_384 value
-    // bytes as the other eight quantized files.
+    // bytes as the other nine quantized files.
     assert(samples_iq3_s.len == 36_320); // 16 + 1760 + 16384, then 16 + 1760 + 16384
+    // 1312 block bytes is 16 IQ2_S blocks of 82 bytes; each sample again holds 4096 elements of
+    // 16_384 value bytes.
+    assert(samples_iq2_s.len == 35_424); // 16 + 1312 + 16384, then 16 + 1312 + 16384
     assert(sample_count_max == 3);
     // The element limit is also the out buffer's size, in bytes.
     assert(element_count_max * f32_bytes_per_element == 16_384);
@@ -189,10 +193,11 @@
     .{ .bytes = samples_iq4_xs, .kind = .iq4_xs, .samples = 2, .elements = 8_192 },
     .{ .bytes = samples_iq3_xxs, .kind = .iq3_xxs, .samples = 2, .elements = 8_192 },
     .{ .bytes = samples_iq3_s, .kind = .iq3_s, .samples = 2, .elements = 8_192 },
+    .{ .bytes = samples_iq2_s, .kind = .iq2_s, .samples = 2, .elements = 8_192 },
 };
 
 comptime {
-    assert(golden.len == 12);
+    assert(golden.len == 13);
     for (golden) |file| {
         assert(file.bytes.len <= file_bytes_max); // the corrupt-input buffer holds any of them
         // The values alone are longer than the file, so the blocks are a compressed section of it
@@ -201,7 +206,7 @@
     }
 }
 
-test "all samples of the twelve walked formats dequantize to the values ggml wrote, bit for bit" {
+test "all samples of the thirteen walked formats dequantize to the values ggml wrote, bit for bit" {
     // The counts are of the elements actually compared, not the samples walked: a walk that
     // looked at one value per sample lands thousands short of these.
     for (golden) |file| {
```
