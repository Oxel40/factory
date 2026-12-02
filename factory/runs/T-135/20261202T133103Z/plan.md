PLAN
## T-135: Quantize the input vector as ggml does: Q8_K and Q8_0

## 1. Goal

Port ggml-cpu's two input-vector quantizers, the `from_float` of the Q8_K and Q8_0 CPU traits, so
that a matvec's input vector becomes the exact `vec_dot` bytes `tests/golden/ops/matvec.bin`
already records. T-136 will dot those bytes; nothing here dots them.

## 2. Assumptions

- **Output is the block bytes themselves** (`blocks: []u8`, caller-owned, no allocation): the
  golden acceptance clause compares bytes, and `src/quant/`'s dequantizers take the same shape, so
  a struct of fields would be a third layout nobody reads.
- **Errors reuse the names of the dequantize path**: an input length that is not a whole number of
  blocks answers `error.NotBlockAligned` (the name `gguf/tensor_type.zig:row_bytes` gives), and a
  `blocks` length that is not the byte price of the input answers `error.SizeMismatch` (the name
  `quant/dequantize.zig` gives). `row_bytes` is not called: Q8_K is deliberately not a
  `TensorType`, so its price lives in the new file.
- **The `MIN(127, v)` clamp of `quantize_row_q8_K_ref` is not ported.** `iscale` is `-127/max` and
  `max` is the block's largest magnitude, so every product is at most `127·(1+2⁻²³)² < 127.5` in
  magnitude and `nearest_int` of it is inside `-127..127`; the clamp is a branch no input reaches.
  The `@intCast` to `i8` is the same check the C assignment is.
- **`nearest_int` is not `@round`.** ggml's adds the magic constant `12582912.0f` and reads the
  mantissa, so the f32 add does the rounding and a tie goes to the **even** neighbour; Q8_0's
  `roundf` rounds a tie **away from zero**. Both are ported as they are, and each is pinned by a
  fixture whose two answers differ.
- **f32→f16 for the Q8_0 scale is `@floatCast`**: round-to-nearest-even, which is what
  `ggml_fp32_to_fp16`'s portable path does for a finite value in range. `quant/float.zig` holds no
  f32→f16 helper today; this one line does not need one.
- Q8_0's port has no all-zero branch because ggml's has none either: `d` is 0, `id` is 0, every
  quant is 0. Q8_K's port does have one because ggml's does.
- Q8_K gets a new file (`src/quant/q8_k.zig`): the format has no dequantizer in `src/quant/` yet,
  and the name follows `q8_0.zig`/`q2_0.zig`.

## 3. Files

| file | change |
| --- | --- |
| `src/quant/q8_k.zig` | new: `quantize_q8_k` (the Q8_K `from_float`), the `nearest_int` it rounds with, the block's byte layout, and the format's unit tests |
| `src/quant/q8_0.zig` | `quantize_q8_0` added beside `dequantize_q8_0`, with the format's unit tests |
| `src/quant.zig` | registers `quant/q8_k.zig` in the area's test block, and re-exports the two quantizer names |
| `src/ops.zig` | re-exports the two names: `build.zig` hands every `tests/golden/` module this root under the name `quant`, so it is the only way a golden test reaches them |
| `tests/golden/matvec_test.zig` | one new test: the two quantizers against every case's `vec_dot` section, byte for byte |

No golden file, README or generator changes: the bytes compared are already committed.

## 4. Design

```zig
// src/quant/q8_0.zig
pub fn quantize_q8_0(x: []const f32, blocks: []u8) !void

// src/quant/q8_k.zig
pub fn quantize_q8_k(x: []const f32, blocks: []u8) !void
fn nearest_int(value: f32) i32
```

`x` is one row of the input vector, `blocks` the `x.len` elements quantized to whole blocks. Both
write `blocks` only, read only `x`, and allocate nothing. Refusals, each before any byte is
written: `error.NotBlockAligned` when `x.len` is not a whole number of `block_elements`, and
`error.SizeMismatch` when `blocks.len` is not `x.len / block_elements * block_bytes`.

Constants, units last:

| name | value | file | unit |
| --- | --- | --- | --- |
| `block_elements` | 256 | `q8_k.zig` | elements per block (`QK_K`) |
| `block_bytes` | 292 | `q8_k.zig` | bytes per block (`sizeof(block_q8_K)`) |
| `scale_bytes` | 4 | `q8_k.zig` | bytes of the f32 scale at the block's front |
| `quants_at` | 4 | `q8_k.zig` | byte the 256 `i8` quants start at |
| `sums_at` | 260 | `q8_k.zig` | byte the 16 `i16` sums start at |
| `sum_bytes` | 2 | `q8_k.zig` | bytes of one sum |
| `sum_count` | 16 | `q8_k.zig` | sums per block, one per `sum_elements` |
| `sum_elements` | 16 | `q8_k.zig` | quants one sum adds up |
| `quant_max` | 127 | both | the largest quant magnitude |
| `magic_bias` | `12582912.0` | `q8_k.zig` | the f32 `nearest_int` adds, `1.5 · 2²³` |
| `mantissa_mask` | `0x007F_FFFF` | `q8_k.zig` | the bits of the rounded value |
| `round_bias` | `4_194_304` | `q8_k.zig` | `0x0040_0000`, the bias those bits carry |

`q8_0.zig` already owns `block_elements = 32`, `block_bytes = 34`, `scale_bytes = 2`; the
quantizer uses those and adds nothing.

Order of operations, as ggml has it, with each float step kept separate:

- Q8_0, per block: `amax` = largest `@abs(value)`; `scale = amax / 127.0`; `reciprocal = if scale
  == 0 then 0 else 1/scale`; stored scale = `@floatCast(f16)` of `scale`, little-endian at byte 0;
  each quant = `@round(value * reciprocal)` (`roundf`), stored as the byte of that `i8`.
- Q8_K, per block: scan keeps `amax` **and** the signed `largest` value it came from, taking the
  **first** element of a magnitude (`ax > amax`, strictly); all-zero block writes 292 zero bytes
  and moves on; else `reciprocal = -127.0 / largest`; each quant =
  `@intCast(nearest_int(reciprocal * value))`; the 16 sums then add up each group of 16 **stored**
  quants, in `i32`, and are stored little-endian; the f32 scale is `1.0 / reciprocal` stored last.
  `1/iscale` is not the same float as the `max/127` one would be, so it is written that way.
- `nearest_int(value)`: `biased = value + magic_bias` (the f32 add does the rounding), then
  `@as(i32, @as(u32, @bitCast(biased)) & mantissa_mask) - round_bias`.

Assertions (two per function, each nameable as an edit that makes it fire):

- `quantize_q8_0`: after the scale write, read the two bytes back and `assert` they are the
  `u16` written (an `.endian` or a width edit fires it); after the quants,
  `assert(largest_quant == (if scale == 0 then 0 else quant_max))` - a zero block reaches 0, any
  other reaches 127 (dropping the reciprocal's operand answers 0 and fires it).
- `quantize_q8_k`: the same read-back `assert` on the f32 scale; `assert(stored == read_back)` on
  every `i16` sum; and in the non-zero path `assert(largest_quant == quant_max)`.
- `nearest_int`: `assert(biased_bits & 0x7F80_0000 == 0x4B00_0000)`, the exponent window whose
  ulp is exactly 1.0, which is ggml's own `fabsf(fval) <= 4194303.f` claim; and
  `assert(@abs(@as(f32, @floatFromInt(result)) - value) <= 1.0)`, the result is within one integer
  of its input.
- A `comptime` block per file: `block_bytes == scale_bytes + block_elements + sum_count *
  sum_bytes`, `sums_at == quants_at + block_elements`, and `@as(u32, @bitCast(magic_bias)) ==
  0x4B40_0000` for Q8_K; for Q8_0 the existing block already pins 34/32/2, and the new one adds
  nothing that is not already there.

Citations, once each, in the doc comments: `Ported from ggml-quants.c, quantize_row_q8_K_ref.` and
`Ported from ggml-quants.c, quantize_row_q8_0_ref.` plus `nearest_int` for the helper. No line
numbers.

## 5. Template

`src/quant/q8_0.zig:dequantize_q8_0` - the same file's block walk, byte offsets, `comptime` size
block, `/// Test helper` fixtures and bit-pattern asserts. The refusal-with-untouched-buffer shape
comes from `src/ops/matvec.zig:matvec` and its `untouched` helper.

## 6. Steps

1. `src/quant/q8_0.zig`: constants, `quantize_q8_0`, its unit tests. Check: `zig build test` green.
2. `src/quant/q8_k.zig`: `nearest_int`, `quantize_q8_k`, its unit tests; register the file in
   `src/quant.zig`'s test block so its tests run. Check: `zig build test` green and the new file's
   tests appear (the test count rises).
3. Re-export `quantize_q8_0` and `quantize_q8_k` from `src/quant.zig` and `src/ops.zig`. Check:
   `zig build` green.
4. `tests/golden/matvec_test.zig`: the byte-for-byte test over the 13 cases. Check: `zig build
   test` green - this is the acceptance clause, and a wrong reciprocal or a wrong tie rule fails it.
5. `zig fmt src build.zig`, `/home/erik/factory/fitness/run.sh`, then the mutation pass, and kill
   what survives.

## 7. Tests

In `src/quant/q8_0.zig`:

- `a Q8_0 block stores amax over 127 as its f16 scale and rounds each value against its reciprocal`
  - a block of 32 values with `amax = 3.0`: the two scale bytes pinned as a hex `u16`, the quants
    at three named indices pinned as signed bytes, and every quant's magnitude at most 127.
- `an all-zero Q8_0 block stores a zero scale and zero quants` - 32 zeros give 34 bytes of zero,
  the scale read back as `0x0000` and not as any other pattern.
- `a Q8_0 block's largest magnitude may be negative and its scale stays positive` - `amax` from
  `-127.0`: that element's quant is `-127`, the largest positive element's quant is its own
  magnitude, and the scale's sign bit is clear.
- `values that round to exactly ±127` - a block of `amax = 127.0` with `-127.0`, `127.0` absent,
  `-126.4`: the quants are `-127` (byte `0x81`) and `126`, so the cap is the value's own, not a
  clamp.
- `a Q8_0 tie rounds away from zero` - `amax = 127.0` so the reciprocal is exactly `1.0`, and the
  values `0.5, 1.5, 2.5, -0.5, -2.5`: quants `1, 2, 3, -1, -3`. Q8_K's tie fixture answers
  `0, 2, 2, 0, -2` for the same values, which is what makes this pair pin two different roundings.
- `a Q8_0 row of two blocks costs 68 bytes, and 31 or 33 elements and a short buffer are refused`
  - `NotBlockAligned` for 31 and 33 elements, `SizeMismatch` for a `blocks` of 33 and 35 bytes
    against 32 elements, and an empty input with an empty buffer accepted while an empty input with
    34 bytes is `SizeMismatch`; each refusal leaves the 0xFF the buffer was prefilled with.

Fixture readers are file-local to each test file (`stored_quant`, `stored_sum`,
`stored_scale_bits` in `src/quant/q8_k.zig`; `block_scale`, `block_quant` in `src/quant/q8_0.zig`);
Zig refuses a function-scope constant that shadows a file-scope declaration, which is what a shared
name across the two files would have hit inside the writers.

In `src/quant/q8_k.zig`:

- `a Q8_K block stores the scale that is the reciprocal of the one it inverted` - 256 values with
  `largest = 127.0`: the four scale bytes pinned by bit pattern, the quant of the largest element
  `-127` (its sign comes from `-127/largest`), and two other quants pinned.

  Revised during the build: the fixture's largest magnitude is `11.0`, not `127.0`. At 127.0 the two
  orders for the stored scale agree bit for bit, so the byte assert would pin nothing; at 11.0
  `1/(-127/11)` is `0xBDB162C5` and `|largest|/127` negated is `0xBDB162C6`, and the C reference
  answers the first.
- `the 16 sums add up each group of 16 stored quants, at the block's own stride` - non-zero quants
  only in groups 0, 3 and 15, with negatives, so the pinned `i16` values are zero everywhere else
  and one sum is negative; the sum index and the quant index are both moved by a wrong 16.
- `an all-zero Q8_K block writes 292 zero bytes` - scale, quants and sums all zero, and the byte
  the block ends at.

  Revised during the build: that is what ggml's `quantize_row_q8_K_ref` answers only when the output
  was zeroed first - its sums come from the buffer, and the reference never writes them for a block
  of scale 0 (measured: a 0xFF-filled output leaves `bsums` at `-1`). The Zig writer zeroes the
  block, so the 292 zero bytes hold without depending on the caller's memory.
- `a Q8_K block whose largest magnitude is negative stores a negative scale` - `largest = -5.0`
  reached first: the scale's sign bit is set, that element's quant is `-127`, and a positive
  element of the same magnitude quantizes below 127.
- `the first element of a magnitude is the one a Q8_K block scales by` - one block holding `-127.0`
  then `127.0` gives a negative scale, the same block with `127.0` first gives a positive one, so
  the scan keeps the first and not the last.
- `a Q8_K tie goes to the even neighbour, away from what roundf would answer` - `largest = 127.0`
  with `0.5, 1.5, 2.5, -0.5, -2.5`: quants `0, 2, 2, 0, -2`, and the sum of that group is `2`.
- `a Q8_K input that is not a whole block, and a buffer that is not a whole row, are refused` -
  `NotBlockAligned` for 255 and 257 elements, `SizeMismatch` for 291 and 293 bytes against 256
  elements and for 584 bytes against 512, empty input with empty buffer accepted; buffer stays 0xFF.

Two `src/quant/q8_0.zig` names are shorter than the ones drafted above: `amax over 127 becomes the
f16 scale, and every value is rounded against its reciprocal`, and `a Q8_0 row of two blocks costs
68 bytes, and a short row or buffer is refused`. The drafted spellings were 104 and 102 columns and
every line, a test name included, is capped at 100.

In `tests/golden/matvec_test.zig`:

- `the two quantizers write each matvec case's vec_dot section byte for byte` - for each of
  the 13 cases, `vec_dot_type_id` 15 goes to `quantize_q8_k` and 8 to `quantize_q8_0` over the
  case's own operand b, into a buffer prefilled with `0xFF`, and the whole written window must
  equal the case's `vec_dot` bytes with `expectEqualSlices`; the test counts 7 Q8_K cases and 3
  Q8_0 cases, so a walk that quantized nothing fails, and it counts the 3 cases whose
  `vec_dot_type` is neither (F32, F16, BF16) as untouched, which is the negative space: the buffer
  behind those cases keeps its `0xFF`.

  Revised during the build: the scratch row buffer's capacity is one byte past the widest row
  (`quant_row_bytes_max` = 2921 bytes for the ten-block Q8_K row), the byte just after each written
  row is asserted to be unwritten, and the walk asserts that the widest row it wrote plus that byte
  is the capacity - so the capacity constant is pinned from both sides instead of being loose
  capacity nothing reads.

## 8. Fitness risks

| id (op, gate) | base | after |
| --- | --- | --- |
| `build` (== 1) | 1 | 1 |
| `tests` (== 1) | 1 | 1 |
| `tests-releasesafe` (== 1) | 1 | 1 |
| `format` (== 1) | 1 | 1 |
| `function-length` (<= 70) | 65 | 65 |
| `line-length` (<= 100) | 100 | 100 |
| `assertion-density` (>= 2) | 2.008771929824561 | 2.008695652173913 |
| `no-vacuous-asserts` (<= 0) | 0 | 0 |
| `no-guarded-asserts` (<= 0) | 0 | 0 |
| `tests-never-shrink` (no_decrease) | 675 | 691 |
| `explicit-int-sizes` (no_increase) | 0 | 0 |
| `layering`, `no-import-cycles`, `referenced-files`, `registered-files` (<= 0) | 0, 0, 0, 0 | 0, 0, 0, 0 |
| `no-history-comments` (<= 0) | 0 | 0 |
| `allocation-failure-tests` (<= 0) | 0 | 0 |
| `comment-ratio` (<= 0.307) | 0.302 | 0.302 |
| `citations-never-grow`, `symbols-never-grow`, `line-citations-never-grow` | 0, 0, 100 | 0, 0, 100 |
| `real-model-inspect` (== 1), `forward-check-runs-gate` (== 1), `forward-layers-never-shrink` | 1, 1, 36 | 1, 1, 36 |
| `golden-regen` (== 1) | 1 | 1 |
| `no-surviving-mutants` (<= 0), `mutation-runs` (== 1) | not run | 69 planted, 0 survived |

Both columns are runs made in this session: the base is `fitness/run.sh` on the task base tree, and
the after column is `fitness/run.sh` on the finished tree (`all gates pass`), with the mutation row
from `fitness/mutate.sh` against `4511e927` - 69 mutants on the changed lines, 66 killed (21 of them
by not compiling), 3 claimed equivalent, none surviving.

What the change can break, and what it did: `assertion-density` sits 0.001 above its floor, and it
moved down by 0.00008 (924 asserts over 460 density functions, 10 functions and 8 asserts added by
the two writers and the file-local fixture readers). `line-length` is the one gate this diff broke:
its first run measured 144 columns, and the lines over 100 - test names included - were rewritten
shorter rather than re-wrapped. `usize_count` may not grow, so the loop captures that index the
fixture readers take go through `@intCast` to `u32`. The golden and `forward` gates did not move:
`forward_rel_l2_layer0` is the same 0.010235526084745088 and `golden_regen_ok` is 1, since no product
path calls the quantizers yet.

```fitness-prediction
{
"files": 78,
"functions": 570,
"tests": 691,
"loc": 35617,
"fn_lines_max": 65,
"line_length_max": 100,
"asserts": 952,
"assert_density": 2.008695652173913,
"density_asserts": 924,
"density_functions": 460,
"recursive_fns": 0,
"usize_count": 0,
"todo_count": 0,
"history_refs": 0,
"parse_errors": 0,
"unbounded_loops": 0,
"swallowed_errors": 0,
"allocation_sites": 14,
"vacuous_asserts": 0,
"guarded_asserts": 0,
"layer_violations": 0,
"import_cycles": 0,
"unlisted_areas": 0,
"alloc_untested_files": 0,
"fuzz_tests": 6,
"unreferenced_files": 0,
"unregistered_files": 0,
"build_ok": 1,
"test_ok": 1,
"test_releasesafe_ok": 1,
"doc_lines_deleted": null,
"fmt_ok": 1,
"dependencies": 0,
"inspect_real_ok": 1,
"mutation_ok": null,
"fuzz_ok": 1,
"fuzz_edges": 843,
"golden_regen_ok": 1,
"citations_bad": 0,
"symbols_bad": 0,
"line_citations": 100,
"comment_ratio": 0.302,
"pub_undocumented": 20,
"forward_ok": 1,
"forward_layers": 36,
"forward_rel_l2_layer0": 0.010235526084745088,
"forward_routes_matched": 0
}
```

## 9. Out of scope

- The dot products over these blocks (`ggml_vec_dot_*`): T-136 and T-137.
- Calling either quantizer from `src/ops/matvec.zig` or the model path: T-138, which is where the
  `forward_*` metrics move.
- A Q8_K dequantizer, a `TensorType` entry or a `row_bytes` price for Q8_K: `gguf/tensor_type.zig`
  refuses that id on purpose, and `tests/golden/sample.zig` prices it for the golden reader alone.
- Any SIMD, any F16C path, and any change to the goldens, their generator or their READMEs.
