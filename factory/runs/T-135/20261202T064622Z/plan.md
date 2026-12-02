PLAN
## T-135: Quantize the input vector as ggml does: Q8_K and Q8_0

## 1. Goal

Port the two `from_float` quantizers ggml-cpu runs on a matvec's input vector, Q8_K and Q8_0, into
`src/quant/`, so the runtime can build the operand ggml dots a row of operand a with. Byte-for-byte
equal to the `vec_dot` sections T-134's goldens record.

## 2. Assumptions

- Q8_K stays out of `gguf/tensor_type.zig`: that table is the set of tensor row types, and Q8_K is
  refused as one. Its block sizes therefore live in the new quant file, pinned to `block_q8_K`.
- The output slice is exactly one row: `blocks.len == block_count × block_bytes`, refused with
  `error.SizeMismatch` otherwise — the relation `dequantize.zig` already requires of a row.
- A NaN or an infinity in the input is refused with `error.NotFinite` (the name `ops/compare.zig`
  uses). ggml's own answer there is undefined: its `MAX`/`nearest_int` pair feeds a NaN to an
  `int` conversion.
- A block whose largest magnitude is so small that its reciprocal scale overflows f32 is refused
  with `error.ScaleNotFinite`. Measured boundary: `127.0 / std.math.floatMax(f32)` =
  3.731849e-37, so `max` of 1e-37 overflows and 1e-36 does not; below that ggml multiplies by an
  infinite `iscale` and converts the product to `int`, which is undefined.
- The all-zero block keeps the reference's own branch: scale 0, quants 0. Q8_K's 16 sums are
  written as zeros too; the reference memsets only its quants there, and the sums of its own zero
  quants are zero.
- The stored f16 scale of Q8_0 is `@floatCast`, not a port of `ggml_compute_fp32_to_fp16`: a scratch
  run this session compared the two over 19 921 811 random finite f32 patterns and all 31 742 f16
  midpoints and their neighbours, and they answered the same bits every time.

## 3. Files

- `src/quant/q8_k.zig` (new): the Q8_K block layout constants, `quantize_q8_k`, and the private
  `nearest_int` the reference rounds with. Registered in `src/quant.zig`'s test block.
- `src/quant/q8_0.zig`: gains `quantize_q8_0` next to its dequantizer, plus the quant-limit
  constant; its header gains one sentence about the second ported function.
- `src/quant.zig`: re-exports `quantize_q8_k` / `quantize_q8_0` and imports the new file for tests.
- `tests/golden/matvec_test.zig`: one new test that quantizes each case's operand b and compares
  the bytes with that case's `vec_dot` section.
- Revised during the build: `src/ops.zig` also gains the two re-exports. `build.zig` names the one
  module rooted at `src/ops.zig` for both `ops` and `quant` in every golden test binary, so a golden
  test reaches a quant-area name only through that root; a second module rooted at `src/quant.zig`
  alongside it reads `file exists in modules 'ops' and 'quant'`.

## 4. Design

```zig
// src/quant/q8_0.zig
pub fn quantize_q8_0(x: []const f32, blocks: []u8) !void
const quant_limit: i32 = 127; // (1 << 7) - 1, the widest i8 the block can hold

// src/quant/q8_k.zig
pub fn quantize_q8_k(x: []const f32, blocks: []u8) !void
const block_elements: u32 = 256; // QK_K
const block_bytes: u32 = 292; // sizeof(block_q8_K): 4 + 256 + 32
const scale_bytes: u32 = 4; // an f32 d
const sum_bytes: u32 = 2; // one i16 bsums entry
const sum_count: u32 = 16; // QK_K / 16
const sum_elements: u32 = 16; // quants per sum
const quant_limit: i32 = 127;
fn nearest_int(value: f32) i32; // the magic-add round-half-to-even of ggml-quants.c
```

Order of operations, per block, copied from the reference:

- Q8_0 (`quantize_row_q8_0_ref`): `amax = MAX(amax, fabsf(v))` over 32 values;
  `scale = amax / 127.0`; `reciprocal = if (scale != 0) 1.0/scale else 0.0`; the stored scale is
  `f16(scale)`; each quant is `roundf(value * reciprocal)` — round half away from zero.
- Q8_K (`quantize_row_q8_K_ref`): one scan keeps an unsigned `amax` and a *signed* `max`
  (`if (ax > amax) { amax = ax; max = x[j]; }`); an all-zero block takes the zero branch;
  `iscale = -127.0 / max`; each quant is `MIN(127, nearest_int(iscale * value))`; the 16 sums add
  each run of 16 stored quants; the stored scale is `1.0 / iscale`, not `amax / 127.0`.
- `nearest_int` is the magic-add round-half-to-even: `bits = bitcast(value + 12582912.0)`,
  `answer = (bits & 0x007F_FFFF) - 0x0040_0000`. It differs from `roundf` exactly at a half.

Invariants and assertions:

- `quantize_q8_0`: `assert(amax >= @abs(value))` in the quant loop (the scale prices the widest
  value of the block), and `assert(quant >= -127 and quant <= 127)` on the rounded product (which
  is why the reference's cap never caps).
- `quantize_q8_k`: `assert(@abs(max) == amax)` after the scan (one scan, two magnitudes), and the
  same range assert on `nearest_int`'s answer before the cap.
- `nearest_int`: `assert(@abs(value) <= 4194303.0)`, the bound the reference asserts for its own
  magic constant.
- File-scope `comptime` blocks pin each layout to its ggml struct: `block_bytes == scale_bytes +
  block_elements + sum_count * sum_bytes` for Q8_K, `block_bytes == scale_bytes + block_elements`
  for Q8_0, `sum_count * sum_elements == block_elements`, and `quant_limit == maxInt(i8)`.

Refusals, in the order a caller can reach them: `x.len` not a whole block →
`error.NotBlockAligned`; `blocks.len` not one row → `error.SizeMismatch`; a non-finite input value
→ `error.NotFinite`; a reciprocal that is not finite → `error.ScaleNotFinite`. No allocation
anywhere: the caller owns `blocks`, and only the first `block_count × block_bytes` bytes are
written.

## 5. Template

`src/quant/q8_0.zig:dequantize_q8_0` for the block walk, the layout constants and the comptime
block; `tests/golden/matvec_test.zig:"the vec_dot section of every matvec case is operand b in the
type its header names"` for walking a case-framing file and reaching operand b.

## 6. Steps

1. `src/quant/q8_k.zig`: header, constants, comptime block, `nearest_int`, `quantize_q8_k`, unit
   tests. Check: `zig build test` compiles it once `src/quant.zig` imports it.
2. `src/quant.zig`: re-export both names, register the file. Check: `zig build test` green,
   `referenced-files` and `registered-files` still 0.
3. `src/quant/q8_0.zig`: `quantize_q8_0` + unit tests. Check: `zig build test` green.
4. `tests/golden/matvec_test.zig`: the byte-for-byte golden test over all 13 cases. Check:
   `zig build test` prints the same test count as the base plus the new blocks, exit 0.
5. `zig fmt src build.zig`, the fitness runner, then `mutate.sh` against the task base. Fix every
   survivor.

## 7. Tests

In `src/quant/q8_k.zig`:

- `a Q8_K block prices its own largest magnitude and writes d, 256 quants and 16 sums` — one block
  of literal values; asserts every byte of the 292: the f32 scale bits, the 127-capped quants, and
  each of the 16 sums. Covers "values that round to exactly ±127": the block's own maximum becomes
  -127 … 127 and nothing passes 127.
- `a Q8_K block whose largest magnitude is negative prices it with a signed max` — the same pair in
  both orders (`-5.0, 5.0` and `5.0, -5.0`, one per block): the first keeps `max = -5.0` (a scale of
  -25.4 and one sign) and the second keeps `max = 5.0` (the other sign). This is what pins the
  reference's `ax > amax` rather than `ax >= amax`.
- `an all-zero Q8_K block gets a zero scale, zero quants and zero sums` — 292 bytes, all zero, and
  no error.
- `Q8_K refuses an input that is not a whole block, and a row of the wrong width` — 255 and 257
  elements give `error.NotBlockAligned` (256 is the one that does not); a `blocks` slice one byte
  short of 292 and one byte long give `error.SizeMismatch`; nothing is written to the refused row.
- `nearest_int breaks a half to even, where roundf breaks it away from zero` — a block whose scale
  is exactly 1.0 (`max = 127.0`) and values ±0.5, ±1.5, ±2.5: the quants are 0, 0, -2, -2, 2, 3 …,
  the answers round-half-away would not give.
- `Q8_K refuses a value that is not finite, and a block too small to price` — a NaN and a ±inf in
  the block give `error.NotFinite`; a block of 1e-37 gives `error.ScaleNotFinite` while a block of
  1e-36 quantizes with a 127 in it (both sides of the measured 3.731849e-37 boundary).

In `src/quant/q8_0.zig`:

- `a Q8_0 block is an f16 scale and 32 quants priced by the block's own maximum` — literal values,
  every byte pinned, including the two f16 scale bytes and a 127 quant.
- `a Q8_0 block that is all zero gets scale 0 and 32 zero quants` — 34 zero bytes, no error.
- `Q8_0 rounds a half away from zero` — the scale-1.0 fixture (`amax = 127.0`) with values ±0.5,
  ±1.5, ±2.5 gives ±1, ±2, ±3, which is what `nearest_int` would not answer.
- `Q8_0 refuses an input that is not a whole block, and a row of the wrong width` — 31 and 33
  elements give `error.NotBlockAligned`; a 33-byte and 35-byte `blocks` give `error.SizeMismatch`.
- `Q8_0 refuses a value that is not finite, and a block too small to price` — as for Q8_K.
- `the Q8_0 quantizer and dequantizer round-trip the same block` — quantize then dequantize, and
  the 32 values come back within half the stored scale of their inputs, so the two halves of the
  file agree on the layout.

In `tests/golden/matvec_test.zig`:

- `the two Q8 quantizers reproduce every matvec case's vec_dot bytes` — for each of the 13 cases,
  the case's `vec_dot_type` picks the quantizer; 7 give 2 920 bytes and 3 give 2 720 and are
  compared byte for byte with `expectEqualSlices`; the 3 cases whose `vec_dot_type` is neither are
  counted, not compared. Also asserts the quantizer's own refusal for a 2 559-element input, so the
  golden path shows what the refusal is not.
- Revised during the build: that test ships as `the vec_dot section of every matvec case is what
  these quantizers write, byte for byte`, the counts it asserts are 7 / 3 / 3, and the refusal of a
  non-whole-block input is asserted in the two unit files (255 and 31 elements) and not in the
  golden walk. Its buffer is `vec_dot_bytes_max` = 4 672 bytes, the Q8_K cost of the widest vector a
  case header allows; the f32 and f16 sections of that width are wider still, so the Q8 row is
  sliced only in the two Q8 prongs.

## 8. Fitness risks

Measured on this tree at the task base (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-base"`):

| gate | op | base metric | risk |
| --- | --- | --- | --- |
| assertion-density | assert_density ≥ 2 | 2.008771929824561 (944 asserts / 456 functions) | measured 2.0065359477124183 (`asserts` 950, `density_functions` 459 against the base's 456) |
| function-length | fn_lines_max ≤ 70 | 65 | measured 65, unchanged |
| line-length | line_length_max ≤ 100 | 100 | measured 100, unchanged; the longest line of the new code is 100 columns |
| comment-ratio | comment_ratio ≤ 0.307 | 0.302 | measured 0.302, unchanged |
| line-citations-never-grow | line_citations ≤ 100 | 100 | no new `path:NNN` citation; each port names its file and function |
| symbols-never-grow | symbols_bad 0 | 0 | every backticked name grepped in Strata's checkout first |
| explicit-int-sizes | usize_count 0 | 0 | measured 0 after two `usize` casts of my own were replaced by the plain `block_count * block_bytes` compare `q8_0.zig` already uses |
| tests-never-shrink | tests ≥ 675 | 675 | measured 688: twelve unit blocks and one golden block |
| registered/referenced-files | 0 | 0 | the new file is imported by `src/quant.zig` |
| golden-regen | golden_regen_ok == 1 | 1 | no golden file changes |
| no-surviving-mutants | mutants_survived ≤ 0 | not run | measured 0 survivors: `mutate.sh` over the diff against `8d4822ffcee8` killed 74 of 75, 16 did not compile, 91 of 95 ran in 601 s, and one `>` → `>=` in the Q8_0 magnitude scan is claimed equivalent in `tests/equivalent_mutants.jsonl` |

```fitness-prediction
{"files":78,"functions":566,"tests":688,"loc":35515,"fn_lines_max":65,"line_length_max":100,"asserts":950,"assert_density":2.0065359477124183,"density_functions":459,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":845,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.302,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":0.010235526084745088,"forward_routes_matched":0}
```

## 9. Out of scope

- No SIMD, no repack, no change to any dot product or to `ops/matvec.zig`: the forward path that
  calls these two functions comes later.
- Q8_K stays out of `gguf/tensor_type.zig`, so nothing may yet read a Q8_K tensor row.
- No golden file, generator or `tests/golden/ops/README.md` change: the bytes this compares against
  are already in `matvec.bin`.
