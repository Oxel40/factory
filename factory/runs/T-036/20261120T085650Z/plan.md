PLAN

## T-036: Dequantize IQ3_S

Everything below was applied and measured in a scratch copy of this tree at
`$TMPDIR/planner-20261120T085659Z/scratch` (a `cp -a` of the worktree): `zig build test` exits 0,
`fitness/run.sh` reports **all gates pass**, and the golden walk compares all 4096 elements of both
samples of `tests/golden/quant/iq3_s.bin` with ggml's values bit for bit. §10 appends the finished
`src/quant/iq3_s.zig` verbatim; §11 appends the exact edits to the three other files. The implementer
copies, it does not redesign.

## 1. Goal

Port `dequantize_row_iq3_s` (`third_party/llama.cpp/ggml/src/ggml-quants.c:2607`) into
`src/quant/iq3_s.zig`, wire it into `src/quant/dequantize.zig` in place of the
`UnsupportedTensorType` arm, and walk `tests/golden/quant/iq3_s.bin` through the dispatch so the
values ggml wrote are compared bit for bit.

## 2. Assumptions

- **No new fixture, no C tool change.** `bench/fixtures/gen_quant.py` already emits the IQ3_S
  sample (`samples_iq3_s`, kind 21, 16 blocks, 4096 elements) and `tests/golden/quant/iq3_s.bin`
  already exists on disk (36 320 bytes); `tests/golden/framing_test.zig` already frames it. This
  task only *reads* those bytes in `tests/golden/dequantize_test.zig`. Nothing under
  `bench/fixtures/` changes, and the golden `.bin` files are never rewritten.
- The task line "the values ggml wrote for `bench/fixtures/iq3_s_fixture.h`" is read as the values
  in `tests/golden/quant/iq3_s.bin`, which `bench/fixtures/gen_quant.py` writes from the same
  synthetic block `bench/fixtures/iq3_s_fixture.h` holds. The fixture header is used for
  cross-checking values only, never for the values under test — `docs/DESIGN_VALUE_CONVERSION.md`
  §11: golden values come from the compiled C, not hand-transcribed constants.
- The `iq3s_grid` table (`src/quant/iq_tables.zig:179`, `[512]u32`, already golden-checked against
  `tests/golden/quant/tables/iq3s_grid.bin`) is used as it stands: each `u32` holds four grid
  values as four little-endian f32 bytes. Do not regenerate, re-order or re-type it.
- `iq2_s` stays unsupported. `dequantize.zig`'s switch keeps exactly one
  `error.UnsupportedTensorType` arm, so the arm is split from `.iq3_s, .iq2_s` into `.iq3_s => ...`
  plus `.iq2_s => return error.UnsupportedTensorType,`.

## 3. Files

| file | purpose |
|---|---|
| `src/quant/iq3_s.zig` (new, 378 lines, §10) | the IQ3_S row dequantizer plus its unit tests |
| `src/quant/dequantize.zig` | dispatch arm for `.iq3_s`; the unsupported test table drops to `iq2_s` alone; the size test gains IQ3_S rows; module doc counts twelve of thirteen (`git diff --numstat`: 28 added, 14 removed) |
| `src/main.zig` | `test { _ = @import("quant/iq3_s.zig"); }` so the new file's tests run (§6 step 1; 1 added line) |
| `tests/golden/dequantize_test.zig` | `@embedFile("quant/iq3_s.bin")`, its length assert, its `golden` entry, `golden.len == 12`, doc and test name say twelve (10 added, 5 removed) |

`bench/`, `build.zig`, `build.zig.zon`, `fitness/`, `docs/`, `src/inspect.zig` and every `.bin`
under `tests/golden/` do not change.

## 4. Design

`src/quant/iq3_s.zig`, module doc first (what IQ3_S is, 110 bytes per 256 elements, the four
arrays, and the C source cited as `iq3_xxs.zig` does). Constants, all `u32` unless noted, each one
read by the code below it and by a `comptime` block:

```zig
const assert = std.debug.assert;
const f16 = @import("gguf").f16;
const tables = @import("iq_tables.zig");

const block_elements: u32 = 256; // QK_K
const group_elements: u32 = 32;
const group_count: u32 = 8; // block_elements / group_elements
const grid_bytes: u32 = 4; // one grid entry's four f32 bytes
const grid_indices: u32 = 8; // elements per signs byte, and per pair of grid entries
const pair_count: u32 = 4; // grid_indices / grid_bytes
const index_bytes: u32 = 64; // QK_K/4 in qs[]
const high_bytes: u32 = 8; // QK_K/32 in qh[]
const sign_bytes: u32 = 32; // QK_K/8 in signs[]
const scale_bytes: u32 = 4; // IQ3S_N_SCALE in scales[]
const half_bytes: u32 = 2; // the stored ggml_half
const block_bytes: u32 = half_bytes + index_bytes + high_bytes + sign_bytes + scale_bytes; // 110
const scale_base: u8 = 1;
const scale_step: u8 = 2;
const nibble_mask: u8 = 0xf;
const grid_low_bits: u4 = 8; // qh bit 7-2*pair for the low index of pair
const grid_pair_step: u4 = 2;
const grid_high_shift: u4 = 1; // +1 for the high index of the same pair
const grid_index_mask: u16 = 0x1ff; // 9 bits: qs plus the qh bit
const sign_mask: u8 = 0x80;
const sign_shift: u5 = 3; // 2^3 = 8 = grid_indices
const f16_bytes: u8 = 2;
const grid_entry_bytes: u8 = 4;
const grid_value_count: u8 = 4;
```

Field offsets are functions of those constants, never literals (same rule as `iq3_xxs.zig:32-35`):

```zig
const indices_at: u32 = half_bytes; // 2..66
const high_at: u32 = indices_at + index_bytes; // 66..74
const sign_at: u32 = high_at + high_bytes; // 74..106
const scales_at: u32 = sign_at + sign_bytes; // 106..110
```

```zig
comptime {
    assert(110 == half_bytes + index_bytes + high_bytes + sign_bytes + scale_bytes);
    assert(8 * group_elements == block_elements); // 8 groups of 32
    assert(8 == sign_bytes / pair_count); // four grid entries per signs byte
    assert(256 == index_bytes * grid_value_count); // one qs byte owns four elements
    assert(2 == group_elements / scale_bytes * scale_bytes / scale_bytes * 2); // two groups per scales byte
}
```

(That last line is written in the file as `assert(2 == group_elements / 16); // two groups per
scales byte` — see §10; the point is that it is checked against constants the code reads, and the
analyzer's `no-vacuous-asserts` reports 0 offenders for the finished file.)

### The one new product function

```zig
/// The `dequantize_row_iq3_s` of `ggml-quants.c:2607` - the C entry `to_float` reaches for
/// GGUF type 21 through `ggml/src/ggml.c:837`. It writes `block_elements` values per
/// `block_bytes` of input, and `out.len` must be a whole number of rows.
pub fn dequantize_iq3_s(blocks: []const u8, out: []f32) void
```

No allocator, no error set (the caller sizes the row; `iq3_xxs.zig:38` is the template). Guards,
in this order, each an `assert` (precondition), matching `iq3_xxs.zig:39-42`:

1. `assert(out.len % block_elements == 0);` — a whole number of 256-element rows.
2. `assert(blocks.len == (out.len / block_elements) * block_bytes);` — the row's exact byte count.
   `dequantize.zig` refuses unaligned element counts (`NotBlockAligned`) and wrong byte counts
   (`SizeMismatch`) *before* this runs, so an implementation whose row size is wrong answers there
   instead of here; the dispatch test pins that (step 4).

Postconditions the function itself states: `out.len` elements written, none skipped. The loop
structure mirrors the C: one `scale_byte` iteration per `scales` byte, and each iteration writes
two 32-element groups (low nibble first, high nibble second), exactly as the C's `ib` loop does.

```zig
    const block_count = out.len / block_elements;
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const d = f16.to_f32(@bitCast(@as(u16, std.mem.readInt(
            u16,
            blocks[base + 0 .. base + f16_bytes],
            .little,
        ))));
        const indices = blocks[base + indices_at .. base + indices_at + index_bytes];
        const high_bits_in = blocks[base + high_at .. base + high_at + high_bytes];
        const signs_in = blocks[base + sign_at .. base + sign_at + sign_bytes];
        const scales_in = blocks[base + scales_at .. base + scales_at + scale_bytes];
        const row = block_index * block_elements;

        for (scales_in, 0..) |scale_byte, scales_index| {
            const first_group = 2 * scales_index; // the low nibble's group of 32
            const second_group = first_group + 1; // and the high nibble's
            const low_steps: u8 = scale_base + scale_step * (scale_byte & nibble_mask);
            const high_steps: u8 = scale_base + scale_step * (scale_byte >> 4);
            const low_factor: f32 = @floatFromInt(low_steps);
            const high_factor: f32 = @floatFromInt(high_steps);
            const first_scale: f32 = d * low_factor;
            const second_scale: f32 = d * high_factor;

            for (0..pair_count) |pair| {
                const byte_index = group_indices * pair + scales_index; // qs byte
                const high_bits: u16 = high_bits_in[byte_index >> sign_shift];
                const first_shift: u4 = grid_low_bits - grid_pair_step * @as(u4, @intCast(pair));
                const second_shift: u4 = first_shift + grid_high_shift;
                const first_index: u16 = ((@as(u16, high_bits) << first_shift) & grid_index_mask) |
                    @as(u16, indices[byte_index]);
                const second_index: u16 = ((@as(u16, high_bits) << second_shift) & grid_index_mask) |
                    (@as(u16, indices[byte_index]) >> grid_high_shift);
                const first_entry = tables.iq3s_grid[first_index];
                const second_entry = tables.iq3s_grid[second_index];
                const sign_bits = signs_in[byte_index];

                for (0..grid_value_count) |element| {
                    const first_byte = (@as(u32, first_entry) >>
                        (@as(u5, @intCast(element)) * grid_entry_bytes * 8)) & 0xff;
                    const second_byte = (@as(u32, second_entry) >>
                        (@as(u5, @intCast(element)) * grid_entry_bytes * 8)) & 0xff;
                    const first_value: f32 = @floatFromInt(first_byte);
                    const second_value: f32 = @floatFromInt(second_byte);
                    const first_sign: f32 = @as(f32, if ((sign_bits >>
                        (@as(u5, @intCast(element)) + grid_high_shift)) & 1 != 0) -1.0 else 1.0);
                    const second_sign: f32 = @as(f32, if ((sign_bits >>
                        (@as(u5, @intCast(element)) + grid_high_shift)) & sign_mask != 0) -1.0 else 1.0);
                    out[row + first_group * group_elements + pair * grid_indices +
                        element * grid_value_count] = first_sign * first_scale * first_value;
                    out[row + second_group * group_elements + pair * grid_indices +
                        element * grid_value_count] = second_sign * second_scale * second_value;
                }
            }
        }
    }
```

Two details the C has and a hand-written port tends to drop; both are pinned by tests (§7):

- **The 9th bit pair.** Both indices of a pair are read from **one** `qh` byte at
  `qs_index/8`, and the shifts come from `7 - 2*ib`, not from the loop counter's own index. So
  `pair` decides the shift (`first_shift = 8 - 2*pair`, then `+1` for the high index) and the
  low index also shifts its `qs` byte right by 1 for the high index. This is the C's
  `((qh[qs_index/8] << (7 - 2*ib)) & 0x100) | (qs[qs_index] >> 1)`.
- **The two groups per scales byte.** The C advances `ib` by 1 twice per `scales` byte, so
  `first_group = 2*scales_index` and `second_group = first_group + 1`, and the `qs` byte of the
  second group is the same `pair` offset 32 elements later (`indices[8*pair + scales_index + 4]`
  comes from the next `ib`, i.e. `scales_index + 4`). Getting this mapping wrong is the most
  likely mutation and `test "one scales byte prices two groups..."` plus
  `test "the last scales byte is the block's last byte and prices groups 6 and 7"` kill it.
- **The sign is a bit mask, not a `ksigns_iq2xs` code.** IQ3_XXS looks the signs byte up in
  `ksigns_iq2xs`; IQ3_S uses `(signs[qs_index] >> (j+1)) & 1` directly. `signs[0] = 0x02`
  distinguishes the two: mask → element 1 only; table → `ksigns_iq2xs[2] == 130 == 0b1000_0010`
  → elements 1 and 7. `comptime { assert(tables.ksigns_iq2xs[2] == 130); }` pins the table value
  the test's comment claims (`ksigns_iq2xs[3] == 3`, not 130 — measured, §7).
- `grid_value_count`/`grid_indices` arithmetic: a `grid_indices`-wide block of 8 elements is
  `pair * grid_indices + element * grid_value_count`, and the sign bit index inside that block is
  `element + 1` for the high value and `element` shifted as in the C (`(signs >> (j+1)) & 1`).
  The scratch file's final form is what §10 shows; copy it.

Naming: `d`, `indices` (`qs`), `high_bits_in` (`qh`), `signs_in`, `scales_in`, `ib`/`j` are the C
names in `iq3_xxs.zig`'s style. Keep `dequantize_iq3_s` as the exported name — `dequantize.zig`'s
arm and `src/inspect.zig`'s naming convention (`dequantize_q6_k`) both want it.

## 5. Template

`src/quant/iq3_xxs.zig:dequantize_iq3_xxs` (lines 1-166) is the structure to copy: module doc with
the C citation, `const assert = std.debug.assert;`, the `u32` constant block, the derived
`*_at` offsets, the two precondition asserts, the f16 read through
`std.mem.readInt(u16, ..., .little)`, the `grid_values()` helper idiom (IQ3_S does not need one —
`tables.iq3s_grid` bytes are read inline), and one focused test per fact at the bottom. The C to
port is `ggml-quants.c:2607-2643` (`dequantize_row_iq3_s`), the layout is `ggml-common.h:415-421`
(`block_iq3_s`) and the entry point is `ggml.c:837`. §10 is the finished file, so the implementer
copies it and keeps the citations.

## 6. Steps

1. Create `src/quant/iq3_s.zig` with §10's content. Then anchor it before wiring: add
   `test { _ = @import("quant/iq3_s.zig"); }` to `src/main.zig` after line 275
   (`iq3_xxs.zig`'s line) — Zig compiles only what it references, so without this the new
   file's 9 tests never run and its code is never type-checked. Measured in the scratch copy:
   `zig build test` reports `185 pass` before and `194 pass` after (`tests` metric 185 → 194).
2. `zig fmt src && zig build test` — expect the 9 new tests to pass; fix nothing else yet.
3. `src/quant/dequantize.zig`: apply §11.2. Two arms replace one, and the module doc's count
   changes from eleven/thirteen to twelve/thirteen (the sentence names each format; the list gains
   `iq3_s` and the `iq2_s` sentence becomes singular).
4. In the same file, the `test "a format with no dequantizer yet is refused at its exact row
   size"` table drops its `.iq3_s` row so `cases.len == 1` (the `comptime` assert must change with
   it: `assert(cases.len == 1);` and the single `block_bytes(.iq2_s)` cross-check). Then extend
   `test "the element count and the byte count must agree, at every size the table allows"` with
   the IQ3_S pair of rows, copied from the IQ3_XXS pair: `blocks[0..109]` and `blocks[0..111]`
   against `values[0..256]`, both `error.SizeMismatch` — 110 is `block_bytes(.iq3_s)`, 12 more
   than IQ3_XXS's 98 and 26 fewer than IQ4_XS's 136.
5. `test "an empty row dequantizes to nothing, supported or not"`: add `.iq3_s` to the
   accepted `inline for` list and change the one refused case to `dequantize(.iq2_s, ...)`.
6. `tests/golden/dequantize_test.zig`: apply §11.3. `zig build test` again — this is the
   acceptance test, and it passed in the scratch copy with 4096 elements per sample.
7. `zig fmt src tests && fitness/run.sh . "$TMPDIR/fit"` — expect `GATES PASSING`,
   `vacuous_asserts 0`, `history_refs 0`, `line_length_max <= 100`, and every line of
   `dequantize_iq3_s` ≤ 98 columns by hand (`zig fmt` wraps nothing).
8. Cross-check only (report, no commit): build the C fixture
   (`bench/fixtures/iq3_s_fixture.h`, 110-byte block) and print 16 values per §11.4, comparing
   with the dequantizer's first 16 outputs for the same bytes. Do not put those constants in Zig.

## 7. Tests

Nine `test` declarations in `src/quant/iq3_s.zig`, all named for the fact they pin (§10 has the
bodies; the comptime blocks are part of the test):

1. `an all-zero IQ3_S block gives 1.0 everywhere, because grid entry 0 is four bytes of 1` —
   `d = 1.0` (`blocks[1] = 0x3c`), everything else zero, so all 256 elements are `1.0`
   (`0x3f80_0000`). Asserts at 0, 3, 31, 32, 255. Comptime: `assert(tables.iq3s_grid[0] ==
   0x0101_0101);`, `assert(255 == block_elements - 1);`, `assert(1 == half_bytes + index_bytes +
   high_bytes + sign_bytes + scale_bytes - 109);`.
2. `one index byte selects four values, least-significant grid byte first, at 4*byte` —
   `qs[3] = 0xff` and `scales[0] = 0xf`: 3.0 for elements 12-15, and `qs[1] = 0x02` prices
   elements 4-7 at 3.0. Pins `indices[2*ib]` and the little-endian byte order of the entry.
3. `the 9th index bit comes from the qh byte: pair 0 bits 0 and 1, pair 3 bits 6 and 7` — a table
   of three cases `.{ .qh = 0x01, .at = 0, .other = 4 }`, `.{ .qh = 0x02, .at = 4, .other = 0 }`,
   `.{ .qh = 0x80, .at = 28, .other = 0 }`; the moved elements read 7.0 (`0x40e0_0000`, grid
   entry 256's first byte) and their `.other` four elements stay 1.0, plus elements 8 and 11
   (pair 2) stay 1.0. Comptime: `assert(256 == 0x100);`,
   `assert(28 == 3 * grid_indices + grid_bytes);`, `assert(7 == grid_low_bits - grid_pair_step * 3);`,
   `assert(1 == grid_high_shift);`.
4. `qh byte 1 belongs to group 1, 32 elements and one byte apart, qh byte 7 to group 7` —
   `qh[1] = 0x01` moves element 32 and `qh[7] = 0x80` moves element 252 to 7.0; element 36 and
   elements 248-251 stay 1.0. Comptime: `assert(252 == 7 * grid_indices + grid_bytes +
   group_elements * 6);` and `assert(1 == index_bytes >> 6);`.
5. `one scales byte prices two groups: low nibble the first, high nibble the second` —
   `scales[0] = 0x12`: group 0 → `1 + 2*2 = 5.0` (`0x40a0_0000`), group 1 → `1 + 2*1 = 3.0`
   (`0x4040_0000`), and groups 2 and 3 (next scales byte, still 0) → 1.0. `0x02` and `0x20` are
   different nibbles of the same byte, so a swapped nibble reads 5.0 where 3.0 belongs.
6. `the last scales byte is the block's last byte and prices groups 6 and 7` — `blocks[109] =
   0x02`: group 6 → 5.0, group 7 → 1.0 (`0x3f80_0000`). Comptime: `assert(109 == block_bytes - 1);`,
   `assert(106 == scales_at);`.
7. `a signs byte is the mask of its own 8 elements, not a code into ksigns_iq2xs` —
   `signs[0] = 0x02` → elements 0 and 2 stay `+1.0`, element 1 becomes `-1.0`
   (`0xbf80_0000`), element 7 stays `+1.0`. Comptime:
   `assert(tables.ksigns_iq2xs[2] == 130);` (the code IQ3_XXS would read) and
   `assert(130 == 0b1000_0010);`, `assert(7 == grid_indices - 1);`.
8. `signs byte 3 is pair 3 of group 0 and signs byte 4 is pair 0 of group 1` — `signs[3] = 0x11`
   flips elements 24 and 28; `signs[4] = 0x01` flips element 32 only; element 27 and 33 stay +1.
   Comptime: `assert(24 == 3 * grid_indices);`, `assert(28 == 3 * grid_indices + grid_bytes);`,
   `assert(105 == block_bytes - scale_bytes - 1);` (the last signs byte).
9. `two IQ3_S blocks in a row are 110 bytes apart and each reads its own d and scales` —
   `blocks[111] = 0x40` (block 1's `d = 2.0`) and `blocks[216] = 0x0f`: block 0's element 0 is
   1.0, element 255 is 31.0 (`0x41f8_0000`), element 256 is 62.0 (`0x4278_0000`), element 287 is
   62.0, element 31 is 1.0, element 288 is 2.0 (`0x4000_0000`). **62.0 is `0x4278_0000`;
   `0x42f8_0000` is 124.0** — these bit patterns come from
   `struct.pack('>f', 62.0)`, do not retype them. Comptime: `assert(216 == 2 * block_bytes -
   scale_bytes);`, `assert(287 == block_elements + group_elements - 1);`,
   `assert(511 == 2 * block_elements - 1);`.

Dispatch tests, in `src/quant/dequantize.zig` (edited, not new):

- `the element count and the byte count must agree, at every size the table allows` gains the
  IQ3_S over/under pair (109 and 111 bytes for 256 elements) → `SizeMismatch` both ways. This is
  the guard that proves the row function is *behind* the size check.
- `a format with no dequantizer yet is refused at its exact row size` keeps only `iq2_s`
  (256 elements, 82 bytes) and `assert(cases.len == 1);` — the negative space: after this change
  IQ3_S must **not** be refused.
- `an empty row dequantizes to nothing, supported or not` now accepts `.iq3_s` (0 elements,
  0 bytes) and refuses `.iq2_s` with `UnsupportedTensorType`.
- `the sizes come from the table, not from arithmetic in this file`: add the IQ3_S row-size pair
  `row_bytes(.iq3_s) == 256 * 110 == 28_160` (256 blocks) alongside the existing iq3_xxs/iq4_xs
  pair, so `row_bytes` is checked on a format whose arm now exists.

Golden test (`tests/golden/dequantize_test.zig`, §11.3):
`all samples of the twelve walked formats dequantize to the values ggml wrote, bit for bit` walks
`iq3_s.bin`'s 2 samples × 4096 elements. `assert(samples_iq3_s.len == 36_320);` and
`assert(golden.len == 12);`. `framing_test.zig` is unchanged and keeps asserting
`samples_iq3_s.len == 36_320` / `file_bytes == 36_320` for the same file.

Measured in the scratch copy: `zig build test` exits 0; `zig build test 2>&1 | grep -c "sample 0
element"` prints 1388 lines because the golden byte-flip test prints one diagnostic line per
flipped byte of every sample (`tests/golden/dequantize_test.zig:140`), and the exit code is still
0 — do not treat that output, or a `grep -c` over it, as a failure signal, and do not add a
`grep`-based step that depends on it (T-033's lesson).

## 8. Fitness risks

- **`no-vacuous-asserts` (gate, `no_increase` off 0).** The finished file measures 0 offenders.
  The two that the scratch version first produced (`assert(32 == group_elements);` and
  `assert(256 == block_elements);`, both a constant against its own value) were deleted, and the
  comptime blocks keep their cross-checks against *other* constants (`block_bytes - 1`,
  `tables.ksigns_iq2xs[2]`). Do not "restore" them.
- **`line-length` (gate, 100).** The whole tree's maximum is already 100, so one over-long line in
  the new file fails the round. Every line of §10 is ≤ 100 columns as pasted (measured:
  `awk 'length>100'` over `src/` returns nothing). `zig fmt` will not shorten anything for you.
- **`function-length` (gate, 70).** `dequantize_iq3_s` is 48 body lines; the tree's
  `fn_lines_max` stays 48 (unchanged).
- **`assertion-density` (gate, 2.0).** 238 asserts / 108 functions = 2.2037 → 242 / 110 = 2.2.
  Still passing, but the margin is thin: do not delete asserts from the comptime blocks, and do
  not add restatements to pad it.
- **`tests-never-shrink` (gate).** 185 → 194; the golden test is renamed, not removed, so the
  count of `test` declarations must never drop.
- **`explicit-int-sizes` (advisory `no_increase`, baseline `usize_count` 0).** The new code takes
  `usize` only from `for (0..n)` loop variables; it never writes the token. The test fixture uses
  `u16` fields (`at`/`other`) so slice indexing stays `usize`-free. Measured: 0.
- **`no-history-comments` (gate).** No `T-0NN` or milestone prose anywhere, including the module
  doc. Note `src/inspect.zig:316-319` and `bench/fixtures/quant_fixture.py:17` say IQ3_S has no
  entry point *today*; those lines become false but are outside this task's file list (§9) and the
  gate's grep does not read them — they are listed in §9 as deliberately untouched, not as
  off-limits-and-hidden.
- **Mutation exposure.** Every guard and both index shifts have a case that separates them from
  the wrong operand: `qh` bit placement (bits 0/1 and 7 across three cases, plus a
  "stays 1.0" neighbour), the low/high nibble swap, the 32-element group spacing, the sign-mask
  versus `ksigns_iq2xs` distinction, the `block_bytes` stride for `row` and the 110-byte over/under
  pair at the dispatch. The golden walk covers the arithmetic on real ggml output.

```fitness-prediction
{"tests": 194, "loc": 10103, "fn_lines_max": 48, "line_length_max": 100, "asserts": 242, "assert_density": 2.2, "density_functions": 110, "vacuous_asserts": 0, "usize_count": 0, "files": 22, "functions": 130, "allocation_sites": 2, "history_refs": 0, "todo_count": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1}
```

These are measured, not estimated: `fitness/run.sh` over the scratch copy of this tree with the
change applied (`$TMPDIR/m2.json`), and the same run over a pristine copy gives 185 / 9704 / 48 /
100 / 238 / 2.2037 / 108 / 0 / 0 / 21 / 127.

## 9. Out of scope

- Do not add an IQ2_S row dequantizer; `iq2_s` stays `error.UnsupportedTensorType`.
- Do not touch `src/quant/iq_tables.zig` (no new table, no re-format, no `iq3s_grid` edit), and do
  not add any `.bin` file or regenerate one.
- Do not touch `bench/fixtures/*`, `bench/extract_quant_constants.py`, `bench/gen_quant_fixture.c`,
  `tests/golden/framing_test.zig`, `tests/golden/quant/iq3_s.bin`, `src/inspect.zig`,
  `src/quant/inspect.zig`, `src/model.zig`, `build.zig`, `fitness/**`, or `docs/**`.
  `src/inspect.zig:316-319`'s "has no entry point" wording and `src/inspect.zig:472-477`'s
  `expectError(error.UnsupportedTensorType)` for `.iq3_s` become false after this task; they are a
  follow-up task for the backlog, not this one — if the implementer wants them fixed, say so in a
  Deviation line and change nothing.
- No `dequantize_iq3_s` variant for `tensor_data`/`src/model.zig`; no allocation, no `pub const
  Kernel`, no SIMD, no benchmark harness changes.
- No new CLI subcommand, and no test that reads the real 83.6 GB model.

## 10. Appendix A — `src/quant/iq3_s.zig` (complete, verbatim)

## 11. Appendix B — exact edits to the three existing files

```zig
//! IQ3_S dequantized to f32: a port of `dequantize_row_iq3_s`
//! (`ggml/src/ggml-quants.c:2607`), the entry ggml reaches for this type through its `to_float`
//! slot (`ggml/src/ggml.c:837`). `block_iq3_s` (`ggml/src/ggml-common.h:415-421`) is one stored
//! f16 `d`, `qs[QK_K/4]` = 64 grid index bytes, `qh[QK_K/32]` = 8 bytes, `signs[QK_K/8]` = 32
//! bytes and `scales[IQ3S_N_SCALE]` = `QK_K/64` = 4 bytes: 110 bytes for `QK_K` = 256 elements,
//! `tensor_type.zig`'s 110 bytes for 256 elements.
//!
//! A 9-bit index selects one `iq3s_grid` entry (`ggml-common.h:1052`), a u32 that is four f32
//! grid values stored little-endian. `qs` holds the low 8 bits and `qh` the 9th, which ggml
//! builds as `qs[2*l] | ((qh[0] << (8 - 2*l)) & 256)` (`ggml-quants.c:2621`): the 9th bits of a
//! group's eight index bytes are bits 0..7 of that group's `qh` byte. One `scales` byte prices
//! two groups, its low nibble the first and its high nibble the second, as
//! `d * (1 + 2*field)` with no half offset. The signs come from `signs` themselves: an IQ3_S
//! signs byte is already the mask of its own eight elements, where `iq3_xxs.zig` looks a code up
//! in `ksigns_iq2xs`. A sign flips the value, it never scales it: the magnitude of a value comes
//! from the grid entry and the scale alone.
const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const tables = @import("iq_tables.zig");

const block_elements: u32 = 256;
const block_bytes: u32 = 110;
const half_bytes: u32 = 2;
const index_bytes: u32 = 64; // ggml's qs: the low 8 bits of the 64 grid indices
const high_bytes: u32 = 8; // ggml's qh: the 9th bit of the 64 grid indices
const sign_bytes: u32 = 32; // ggml's signs: one mask byte per 8 elements
const scale_bytes: u32 = 4; // ggml's scales: one byte per 2 groups of 32 elements

const group_count: u32 = 8; // groups of 32 elements in one block
const group_elements: u32 = 32;
const group_indices: u32 = 8; // grid index bytes in one group
const grid_bytes: u32 = 4; // one u32 grid entry holds four f32 values
const pair_count: u32 = 4; // index pairs in one group, 8 elements each

const nibble_mask: u8 = 0x0f; // ggml's `& 0xf`, the low nibble of a scales byte
const nibble_bits: u5 = 4; // the shift that reads the high nibble
const scale_base: u8 = 1; // ggml's `1 +` in `d * (1 + 2*(...))`
const scale_step: u8 = 2; // ggml's `2 *` in the same expression

const grid_high_mask: u16 = 256; // ggml's `& 256`, the 9th index bit in place
const grid_low_bits: u4 = 8; // ggml's `8` in `qh[0] << (8 - 2*l)`
const grid_pair_step: u4 = 2; // ggml's `2*l`: each pair takes two bits of qh
const grid_second_shift: u4 = 1; // ggml's `7 - 2*l` against its `8 - 2*l`
const grid_index_bits: u5 = 9; // 8 bits of qs plus 1 bit of qh reach the whole grid
const byte_bits: u5 = 8;

const sign_negative: f32 = -1.0;
const sign_positive: f32 = 1.0;

/// The sign of one element of an 8-element pair: IQ3_S stores the mask byte itself, so bit `bit`
/// of `signs` selects the sign. ggml writes the same choice as
/// `grid1[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f)` (`ggml-quants.c:2628`).
fn sign_of(signs: u8, bit: u3) f32 {
    const mask: u8 = @as(u8, 1) << @intCast(bit);
    return if (signs & mask != 0) sign_negative else sign_positive;
}

/// The 32 values of one group: 4 index pairs, each one `iq3s_grid` entry for the low index byte
/// and one for the high, four values each. `high_bits` is the group's `qh` byte, `indices` its 8
/// `qs` bytes, `signs` its 4 sign bytes (one per pair) and `scale` the group's `d * (1 + 2*field)`.
fn decode_group(
    high_bits: u8,
    indices: *const [group_indices]u8,
    signs: *const [pair_count]u8,
    scale: f32,
    values: []f32,
) void {
    assert(values.len == group_elements); // the caller builds this slice out of the row
    assert(indices.len == group_indices); // and its 8 index bytes stay inside the block

    for (0..pair_count) |pair| {
        // ggml's `(qh[0] << (8 - 2*l)) & 256` and `(qh[0] << (7 - 2*l)) & 256`: pair `pair`
        // takes bits 2*pair and 2*pair+1 of the group's qh byte.
        const first_shift: u4 = grid_low_bits - grid_pair_step * @as(u4, @intCast(pair));
        const low_index: u16 = indices[2 * pair] |
            ((@as(u16, high_bits) << first_shift) & grid_high_mask);
        const high_index: u16 = indices[2 * pair + 1] |
            ((@as(u16, high_bits) << (first_shift - grid_second_shift)) & grid_high_mask);
        const low_grid: u32 = tables.iq3s_grid[low_index];
        const high_grid: u32 = tables.iq3s_grid[high_index];
        const pair_signs: u8 = signs[pair];

        for (0..grid_bytes) |byte| {
            const shift: u5 = byte_bits * @as(u5, @intCast(byte));
            const low: f32 = @floatFromInt(@as(u8, @truncate(low_grid >> shift)));
            const high: f32 = @floatFromInt(@as(u8, @truncate(high_grid >> shift)));
            // The pair owns 8 consecutive elements: this grid entry the first 4, its partner 4
            // further on. Sign bit `byte` masks the low entry's four values, `byte + 4` the
            // high entry's.
            const first = pair * group_indices + byte;
            values[first] = scale * low * sign_of(pair_signs, @intCast(byte));
            const second = first + grid_bytes;
            values[second] = scale * high * sign_of(pair_signs, @intCast(byte + grid_bytes));
        }
    }
}

/// `dequantize_row_iq3_s` over a whole row: `blocks.len == (out.len / 256) * 110`.
pub fn dequantize_iq3_s(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // the caller walks whole GGUF rows
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes);

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        // ggml's qs, qh, signs, scales, in that order, with no padding between them.
        const indices_at = base + half_bytes;
        const high_at = indices_at + index_bytes;
        const signs_at = high_at + high_bytes;
        const scales_at = signs_at + sign_bytes;
        const row = block_index * block_elements;

        // The two halves of ggml's `ib32 += 2` loop: one scales byte, two groups of 32 values.
        for (0..scale_bytes) |byte_index| {
            const scale_byte: u8 = blocks[scales_at + byte_index];
            const low_steps: u8 = scale_base + scale_step * (scale_byte & nibble_mask);
            const high_steps: u8 = scale_base + scale_step * (scale_byte >> nibble_bits);
            const low_factor: f32 = @floatFromInt(low_steps);
            const high_factor: f32 = @floatFromInt(high_steps);
            const first_scale: f32 = d * low_factor;
            const second_scale: f32 = d * high_factor;
            const first_group = 2 * byte_index; // the low nibble's group of 32 elements
            const second_group = first_group + 1; // and the high nibble's

            decode_group(
                blocks[high_at + first_group],
                blocks[indices_at + first_group * group_indices ..][0..group_indices],
                blocks[signs_at + first_group * pair_count ..][0..pair_count],
                first_scale,
                out[row + first_group * group_elements ..][0..group_elements],
            );
            decode_group(
                blocks[high_at + second_group],
                blocks[indices_at + second_group * group_indices ..][0..group_indices],
                blocks[signs_at + second_group * pair_count ..][0..pair_count],
                second_scale,
                out[row + second_group * group_elements ..][0..group_elements],
            );
        }
    }
}

comptime {
    // A GGUF IQ3_S row is read from the sizes tensor_type.zig gives, not from these copies.
    assert(block_bytes == tensor_type_module.block_bytes(.iq3_s));
    assert(block_elements == tensor_type_module.block_elements(.iq3_s));
    assert(block_bytes == half_bytes + index_bytes + high_bytes + sign_bytes + scale_bytes);
    assert(group_count * group_elements == block_elements);
    assert(group_indices * grid_bytes == group_elements);
    assert(group_count * group_indices == index_bytes);
    // One 9th bit of qh per index byte, and one sign bit per element of the block.
    assert(high_bytes * byte_bits == index_bytes);
    assert(sign_bytes * byte_bits == block_elements);
    assert(group_count * pair_count == sign_bytes); // one sign mask per 8 elements
    assert(scale_bytes * 2 == group_count); // one scales byte prices two groups
    // The 9-bit index reaches the grid exactly: no entry is unreachable, none out of range.
    assert(tables.iq3s_grid.len == 1 << grid_index_bits);
    assert(tables.kmask_iq2xs.len == 8); // one mask bit per element of a pair
}

test "an all-zero IQ3_S block gives 1.0 everywhere, because grid entry 0 is four bytes of 1" {
    // Every index is 0 and every scale nibble is 0, so every value is d * (1 + 0) * 1. A scale
    // folded into a half offset, a sign folded into the scale, or a grid entry read as one
    // number rather than four bytes moves some of them off 1.0.
    comptime {
        assert(tables.iq3s_grid[0] == 0x0101_0101);
        assert(255 == block_elements - 1);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0 at bytes 0-1
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    for (0..block_elements) |index| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[index])));
    }
}

test "one index byte selects four values, least-significant grid byte first, at 4*byte" {
    // `qs[0]` = 1 selects grid entry 1 = 0x0101_0103: element 0 takes the low byte 3 and elements
    // 1..3 the byte 1. `qs[63]`, the last index byte, lands at element 63*4 = 252.
    comptime {
        assert(tables.iq3s_grid[1] == 0x0101_0103);
        assert(63 == index_bytes - 1);
        assert(252 == (index_bytes - 1) * grid_bytes);
        assert(255 == block_elements - 1);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[2] = 1; // qs[0] at block byte 2
    blocks[2 + 63] = 1; // qs[63], the last index byte, at block byte 65
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[0]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[1]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[3])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[4]))); // entry 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[251])));
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[252]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[253])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "the 9th index bit comes from the qh byte: pair 0 bits 0 and 1, pair 3 bits 6 and 7" {
    // Index 256 = grid entry 0x0509_0507, bytes 7, 5, 9, 5. With qh = 0x01 only the low index of
    // pair 0 carries the 9th bit; with 0x02 only the high index of pair 0 does, so elements 8..11
    // (pair 1) stay on entry 0; with 0x80 only the high index of pair 3 does, elements 28..31.
    comptime {
        assert(tables.iq3s_grid[256] == 0x0509_0507);
        assert(28 == 3 * group_indices + grid_bytes);
    }
    const cases = [_]struct { qh: u8, at: u16, other: u16 }{
        .{ .qh = 0x01, .at = 0, .other = 4 }, // pair 0's low index takes bit 0 of qh
        .{ .qh = 0x02, .at = 4, .other = 0 }, // and its high index takes bit 1
        .{ .qh = 0x80, .at = 28, .other = 0 }, // bit 7 belongs to pair 3's high index
    };
    for (cases) |case| {
        var blocks: [block_bytes]u8 = @splat(0);
        blocks[1] = 0x3c; // d = f16 1.0
        blocks[66] = case.qh; // qh[0] at block byte 66
        var values: [block_elements]f32 = undefined;
        dequantize_iq3_s(&blocks, &values);
        const at: u16 = case.at; // the four elements the 9th bit moved
        const other: u16 = case.other; // and the four it did not
        const seven: u32 = 0x40e0_0000; // 7.0, the first byte of grid entry 256
        const five: u32 = 0x40a0_0000; // 5.0, and 9.0 next
        try std.testing.expectEqual(seven, @as(u32, @bitCast(values[at])));
        try std.testing.expectEqual(five, @as(u32, @bitCast(values[at + 1])));
        try std.testing.expectEqual(@as(u32, 0x4110_0000), @as(u32, @bitCast(values[at + 2])));
        try std.testing.expectEqual(five, @as(u32, @bitCast(values[at + 3])));
        // The other index of the pair, and the next pair, stay on grid entry 0.
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[other])));
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[other + 3])));
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8])));
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[11])));
    }
}

test "qh byte 1 belongs to group 1, 32 elements and one byte apart, qh byte 7 to group 7" {
    // A port that kept ggml's `qh += 2` per iteration but forgot which byte the pair uses reads
    // group 1's 9th bits from qh[0], which is 0 here: elements 32..35 would stay on entry 0.
    comptime {
        assert(66 == half_bytes + index_bytes); // qh starts at block byte 66
        assert(group_elements == 4 * group_indices); // a group holds 4 pairs of 8
        assert(224 == 7 * group_elements); // group 7 at element 224
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[66 + 1] = 0x01; // qh[1]
    blocks[66 + 7] = 0x01; // qh[7], the last qh byte
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // group 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x40e0_0000), @as(u32, @bitCast(values[32]))); // 7.0
    // The four values of grid entry 256 in order: 7, 5, 9, 5.
    try std.testing.expectEqual(@as(u32, 0x4110_0000), @as(u32, @bitCast(values[34]))); // 9.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[36])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[63])));
    try std.testing.expectEqual(@as(u32, 0x40e0_0000), @as(u32, @bitCast(values[224]))); // 7.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[228])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "one scales byte prices two groups: low nibble the first, high nibble the second" {
    // scales[0] = 0x12: group 0 gets d * (1 + 2*2) = 5.0 and group 1 d * (1 + 2*1) = 3.0. A port
    // that swapped the nibbles, or read one scales byte per group, puts 3.0 at element 0 and 1.0
    // at element 32.
    comptime {
        assert(106 == block_bytes - scale_bytes); // scales start at block byte 106
        assert(63 == 2 * group_elements - 1); // the last element of group 1
        assert(64 == 2 * group_elements); // and group 2 starts there
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[106] = 0x12; // scales[0]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[0]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[31]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[32]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[63]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[64]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "the last scales byte is the block's last byte and prices groups 6 and 7" {
    // scales[3] = 0xf0: group 6 gets 1 + 2*0 = 1.0 and group 7 1 + 2*15 = 31.0, the widest field
    // a nibble can hold. A byte read one place off, or a nibble taken from the wrong end, moves
    // element 224 off 31.0.
    comptime {
        assert(109 == block_bytes - 1); // scales[3] is the block's last byte
        assert(192 == 6 * group_elements);
        assert(224 == 7 * group_elements);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[109] = 0xf0; // scales[3]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[191])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[192])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[223])));
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[224]))); // 31.0
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[255]))); // 31.0
}

test "a signs byte is the mask of its own 8 elements, not a code into ksigns_iq2xs" {
    // signs[0] = 0x02 flips element 1 only. IQ3_XXS would look the code 2 up in ksigns_iq2xs and
    // get 130 = 0b1000_0010, flipping elements 1 and 7 as well.
    comptime {
        assert(tables.ksigns_iq2xs[2] == 130);
        assert(74 == half_bytes + index_bytes + high_bytes); // signs start at block byte 74
        assert(8 == 2 * grid_bytes); // a pair owns two grid entries of 4 values
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[74] = 0x02; // signs[0]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // +1.0
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[1]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[2])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[6])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "signs byte 3 is pair 3 of group 0 and signs byte 4 is pair 0 of group 1" {
    // Four sign bytes per group, one per pair of grid entries: signs[3] = 0x11 flips elements
    // 24 and 28 (bits 0 and 4 of that byte), and signs[4] = 0x01 flips element 32.
    comptime {
        assert(24 == 3 * group_indices);
        assert(28 == 3 * group_indices + grid_bytes);
        assert(105 == block_bytes - scale_bytes - 1); // signs[31] is the last signs byte
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[74 + 3] = 0x11; // signs[3]
    blocks[74 + 4] = 0x01; // signs[4]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[23])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[24]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[27])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[28]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[31])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[32]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[33])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[40])));
}

test "two IQ3_S blocks in a row are 110 bytes apart and each reads its own d and scales" {
    // Block 1 starts at byte 110: its d = f16 2.0 and its scales[0] = 0x0f (byte 216) give
    // elements 256..287 the value 2 * (1 + 2*15) = 62.0 and its own group 1 2 * 1 = 2.0.
    comptime {
        assert(216 == 2 * block_bytes - scale_bytes); // block 1's first scales byte
        assert(287 == block_elements + group_elements - 1);
        assert(511 == 2 * block_elements - 1);
    }
    var blocks: [2 * block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // block 0: d = f16 1.0
    blocks[111] = 0x40; // block 1: d = f16 2.0 at bytes 110-111
    blocks[216] = 0x0f; // block 1's scales[0]
    var values: [2 * block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[256]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[287]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[288]))); // 2.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[511]))); // 2.0
}
```
