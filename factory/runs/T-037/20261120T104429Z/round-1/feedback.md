VERDICT: APPROVE

## 1. Plan conformance

`git diff --stat 389be205a340` touches exactly the five files of plan §3 — `src/quant/iq2_s.zig`
(new, 406 lines), `src/quant/dequantize.zig`, `src/main.zig`, `src/quant/iq_tables.zig`,
`tests/golden/dequantize_test.zig` — and nothing else: no `bench/`, no `docs/`, no `fitness/`,
no `.bin` under `tests/golden/quant/` (§9 holds for every one of them; `wc -c
tests/golden/quant/iq2_s.bin` still prints `35424`). All eight §7 test names are present verbatim,
plus §7 items 10–12 in the two existing files. Nothing was added beyond the plan: no encoder, no
CLI change, no row wrapper, no anchor test.

The two deviations are both correct and both narrower than the plan, not scope growth:

- Plan §2 says "its error set shrinks to `error{ SizeMismatch }`". That is not writable:
  `tensor_type.zig:155-161` (`pub fn row_bytes(...) !u64`, `return error.TooManyElements` at
  line 160) puts `TooManyElements` and `NotBlockAligned` in the inferred set. The implementer kept
  Appendix B's inferred `!void` and proved the claim the plan actually cared about — no
  `UnsupportedTensorType` left in that file's code.
- Appendix B's own header hunk left `and a format whose dequantizer does not exist yet answers
  instead of doing nothing.` sitting directly before `All thirteen tensor types reach f32 through
  this function`. The rewrite is true: `dequantize.zig:42` (`if (blocks.len != expected_bytes)
  return error.SizeMismatch;`) runs before the switch at line 43, and `blocks` is indexed only
  inside arms.

Acceptance from `task.md` is met: the walk covers `iq2_s.bin` (`golden.len == 13`,
`.{ .bytes = samples_iq2_s, .kind = .iq2_s, .samples = 2, .elements = 8_192 }`), and
`dequantize` can no longer answer `UnsupportedTensorType` — the switch has 13 arms for the 13
names of `TensorType` (`tensor_type.zig:57` asserts that count), and the only `return error.`
left in the file is line 42. T-030's refusal test is deleted, and its negative space is now
covered by the renamed empty-row test walking `@typeInfo(TensorType).@"enum".field_names`.

## 2. Correctness

Read against the reference, `dequantize_row_iq2_s` (`ggml-quants.c:2543-2569`) is ported
operation for operation: `signs = qs + QK_K/8` (`iq2_s.zig:120`), `db[0]/db[1] = d * (0.5f +
nibble) * 0.25f` (lines 127-133), `db[l/2]` (line 96), the index `qs[l] | (qh[ib32] << (8-2*l) &
0x300)` (lines 91-93), `(const uint8_t *)(grid + idx)` byte order (lines 99-100), and
`dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f)` (line 103). C's `<<` binds tighter than
`&`, and the Zig mirrors that.

Traced by hand: `blocks[1] = 0x3c` → `d = 0x3c00` = f16 1.0; `blocks[74] = 0x12` → group 0's
scales byte; low nibble 2 → `(0.5 + 2) * 0.25 = 0.625`, grid byte `8` → `5.0 = 0x40a0_0000` at
elements 0..15; high nibble 1 → `3.0 = 0x4040_0000` at 16..31 — matches test 5. For test 3,
`qh = 0x40`: index 3's shift is `8 - 2*3 = 2`, `0x40 << 2 = 0x100`, `& 0x300 = 0x100` → entry
256 = `0x0819_0819_1919_1919`, bytes LSB-first `25,25,25,25,25,8,25,8` → `0x4048_0000`/`0x3f80_0000`
at element 24, exactly the table's `want`; index 0's `0x40 << 8 = 0x4000 & 0x300 = 0`, so the
comment "the `& 0x300` drops the bits that belong to the other indices" is true and the case does
what §7 item 3 claims.

Widths and shifts are safe: `shift` is `u4` taking 8, 6, 4, 2 (never negative, never > 15);
`bit_shift` is `u6` taking 0..56; `@as(u16, high_bits) << 8` fits `u16`; `at = index * 8 + byte`
is 0..31 into a 32-element window. `for (0..block_count)` is empty-safe (the empty-row test runs
`out.len == 0`, so the Zig 0.17 range-overflow trap does not apply), and `@divExact` is guarded
by `assert(out.len % block_elements == 0)` one line above it. No allocation, no recursion, no
unbounded loop, every loop bounded by a named constant.

## 3. TigerStyle

Constants carry units and are related to `tensor_type.zig` rather than restating themselves; the
comptime block ties `block_bytes`/`block_elements` to the tree's own price table and
`tables.iq2s_grid.len == 1 << grid_index_bits`. The two new preconditions in `dequantize_iq2_s`
are the same shape as `iq3_s.zig:105-106` and `float.zig:35`. Names are `snake_case` with units
last (`index_bytes`, `scale_bytes`, `grid_index_bits`); `qs`/`qh`/`db`/`ib32` appear only inside
comments citing ggml, which is what a port should do. No task ids, no mutants, no history in any
new comment (gate `history_refs 0`). Functions: `decode_group` 30 lines, `dequantize_iq2_s` 34,
`fn_lines_max` unchanged at 48. Tests assert bit patterns of named elements, both sides of every
boundary the plan named (15/16 for the nibble half, 239/240 for the last scales byte, 81/83 for
the row size), and test 1 prefills with a NaN sentinel so an unwritten element cannot agree with
an expected zero.

## 4. Mutants

- Tool, from `round-1/fitness.md`: **25 of 25 planted mutants killed**, 2 did not compile
  (base `389be205a340`; `fitness/mutate.sh` over the same diff reproduces exactly 27 generated
  mutants, so the pass ran against this change).
- The operators plant nothing on the grid-index expression, the nibble split, the u64 byte order,
  the f16 read or either stride. I planted 13 of those myself in a scratch copy and ran
  `zig build test` on each: grid byte order reversed, `& grid_high_mask` widened to `0x3ff`,
  `scales[index / 2]` → `scales[index % 2]`, nibbles swapped, shift `8-2*l` → `2*l`, sign bit
  fixed to 0, `d` read `.big`, block stride 82 → 81, element stride 256 → 255, `indices[index]` →
  `indices[3-index]`, `signs[index]` → `signs[3-index]`, `scales_at + group` → `+ (group+1) % 8`,
  `blocks[high_at + group]` → `blocks[high_at]`. **13/13 killed**, each by at least one IQ2_S
  unit test *and* by the golden walk.
- Guard mutant `blocks.len != expected_bytes` → `>` (the guard the new 81/83 asserts exist for):
  **killed**, in `blocks one byte short, or one byte long…` and `the size answer comes first…`.
- Fixture data mutants (the tool plants only in `src/`, and the new golden entry is the
  acceptance test): flipping one bit of an index byte, of the `qh` byte, and of a sign byte in
  `iq2_s.bin` — **3/3 killed** by `all samples of the thirteen walked formats…`. Swapping the
  file's two samples is *not* seen by that walk (each sample keeps its own blocks and values) and
  is killed by `framing_test.zig`'s checksum; that is the same for all 13 files, not a gap here.

No survivor, so no missing test to name.

## 5. Metric gaming

Nothing restates a guard: `assert(35_424 == 16 + 1312 + 16384 × 2)`-style length pins are
compared against the file on disk, and the fixture-shape asserts (`assert(240 == 7 *
group_elements + half_elements)`) tie the literals the test body writes to the constants. The
tests count 194 → 201 with a real net gain (+8 new, −1 unreachable). No function was split to
pass the length gate; `decode_group` is the same factoring as `iq3_s.zig`. `assert_density` fell
to 2.1964, above the floor of 2, without any padding assert.

## Nits (non-blocking)

1. `src/quant/iq_tables.zig:9` — `//! The grid entries hold four element values packed
   little-endian into one integer` is false for one of the three grids the paragraph above it now
   names (`each of the three grids below is read by the dequantizer of its own format`): an
   `iq2s_grid` entry is a `u64` holding **eight** values, read as eight bytes at
   `src/quant/iq2_s.zig:99-100`. Scope the count to the widths — e.g. `The u32 grids hold four
   element values packed little-endian into one integer, and `iq2s_grid`'s u64 entries hold eight;
   ggml reads them back as a `const uint8_t *` …` — and keep the following sentence's
   `iq3xxs_grid`/elements 0..3 example as the u32 case.
2. `tests/golden/dequantize_test.zig:68` and `:71` — `as the other four quantized files` and
   `as the other five quantized files` describe the same set as `:75` and `:78`, which this change
   rewrote to `the other nine`; ten quantized sample files are walked, so all four copies mean
   nine and now print three different numbers. Either make all four read `the other nine
   quantized files`, or state the count once above the `samples_q8_0.len` assert and drop it from
   the other three comments.

## Notes

- `src/quant/iq2_s.zig:8` calls a `u64` grid entry "eight f32 grid values stored little-endian";
  they are eight one-byte values converted with `@floatFromInt`. It is the same shorthand as the
  merged `src/quant/iq3_s.zig:8` ("a u32 that is four f32 grid values"), and
  `src/quant/iq_tables.zig:9` is the place where the count itself is wrong, so nit 1 fixes the
  fact; whether the "N f32 values" phrasing should be a house rule is the retro's call, not a
  code change this task owes.
- `assert(signs.len == group_indices)` at `src/quant/iq2_s.zig:86` cannot fire: the parameter type
  is `*const [group_indices]u8`, and the caller's `blocks[...][0..group_indices]` is already a
  `*const [4]u8`, so the length is a type fact, not a runtime one. Its twin, `assert(indices.len
  == group_indices)` at `src/quant/iq3_s.zig:74`, was merged in an earlier task, and
  `iq4.zig:109`/`iq3_xxs.zig:83` follow the same pattern, so deleting it here alone would split
  the family. Flagging it as a style rule (do not assert the length of a `*const [N]T` parameter)
  is the retro's decision; the neighbouring `assert(values.len == group_elements)` is a real
  dynamic precondition on a `[]f32` and should stay.
- The plan's §6 predictions that missed are predictions, not code: `grep -n
  'UnsupportedTensorType' src/quant/dequantize.zig` → 1 line, `grep -n 'iq2_s'
  tests/golden/dequantize_test.zig` → 4, `git diff --stat src/quant/iq_tables.zig` → 4/5, `loc`
  10507 not 10508. The implementer's Deviation 7 misquotes §8 as predicting `assert_density 2.15`
  where §8 says "the measured value drops to 2.1964" — no code consequence, but a report claim the
  retro should not read as a measured number.
- `tests/golden/framing_test.zig:123-124` and `:422-423` still say the goldens are what the
  dequantizers "will be measured bit-exact against". Still true as a purpose statement (now
  happening for all 13), so it is wording, not a defect; it does not owe a task.
