PLAN
## T-136: ggml's dot product for the K-quants, Q8_0, Q2_0 and the float formats

### 1. Goal

One row of a weight format dotted with the same row of the input as ggml-cpu's `vec_dot` computes
it, for Q4_K, Q5_K, Q6_K (input Q8_K), Q8_0, Q2_0 (input Q8_0), F32, F16, BF16. The rows come from
the `matvec.bin` goldens (T-134's case pair, T-135's `vec_dot` section), and each row must equal
ggml's recorded output bit for bit.

### 2. Assumptions

- The path the goldens pin is ggml's **scalar** one. Measured, not assumed: with
  `tests/golden/gen/run.sh`'s pinned flags (`-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma
  -mno-sse3 -ffp-contract=off`), a program that includes `ggml-impl.h` prints `GGML_SIMD not
  defined` — `ggml-cpu/simd-mappings.h` takes its x86 arm only under `__SSE3__` or wider, and the
  pin refuses `__SSE3__`. So `ggml_vec_dot_*_generic` and the `#else` branches of
  `ggml_vec_dot_f32/f16/bf16` are the arithmetic those bytes hold.
- Accumulator types, read from that same code: `float sumf` in the five quant dots; in the three
  float dots `ggml_float sumf`, and `ggml-cpu/vec.h` typedefs `ggml_float` to `double`, with every
  product taken in `float` (`(ggml_float)(x[i]*y[i])`) and the double rounded once into `*s`.
- The K-quant dots' `utmp` scale shuffle equals `get_scale_min_k4` byte for byte, so the
  sub-block unpacking already in `src/quant/k_quants.zig` (`scale_min`) is reused instead of a
  second copy. Measured: a C probe with the two bodies side by side over 20 000 random 12-byte
  inputs printed `mismatches 0`.
- The dot takes **byte rows**, not element slices: the golden sections are bytes, and each format's
  block layout is what the port reads. The element count of the two rows must agree.
- `matvec.bin`'s `vec_dot` section is used as operand `b` directly (T-135's test already pins that
  the Zig quantizers write it byte for byte); the new test does not re-run the quantizers.
- Only the 8 formats above get a dot. The five IQ cases of the same file stay undotted; the golden
  test counts both sides.
- The dots allocate nothing, so they need no allocation-failure test.

### 3. Files

| file | purpose |
|---|---|
| `src/ops/dot_k_quants.zig` (new) | `dot_q4_k`, `dot_q5_k`, `dot_q6_k` against a Q8_K row, plus the shared integer-product step `add_products` |
| `src/ops/dot_q8_0.zig` (new) | `dot_q8_0` and `dot_q2_0`, both against a Q8_0 row |
| `src/ops/dot_floats.zig` (new) | `dot_f32`, `dot_f16`, `dot_bf16` against a row of the same format |
| `src/quant/float.zig` | `bf16_to_f32` becomes `pub`, so the F16/BF16 dots reuse the pinned conversion |
| `src/quant/k_quants.zig` | `ScaleMin` and `scale_min` become `pub`; no body changes |
| `src/ops.zig` | re-export the eight dots; register the three new files in the area's test block |
| `tests/golden/compare.zig` | holds `MatvecSections`/`matvec_sections` (moved from `matvec_test.zig`) so the new golden test slices the same sections |
| `tests/golden/matvec_test.zig` | calls the moved helper instead of its own copy |
| `tests/golden/vec_dot_test.zig` (new) | the eight dots against every row of the eight matching `matvec.bin` cases, bit for bit, plus the format-count negative space |
| `build.zig` | one new row in `golden_roots`, and the sentence counting the golden tests |

### 4. Design

All eight dots have the same shape: `pub fn dot_<fmt>(weights: []const u8, input: []const u8) !f32`
— `weights` one row of that format's blocks, `input` the same row as that format's
`vec_dot_type`. Both rows are one format's whole blocks; `weights.len == 0`, a `weights.len` that
is not a whole number of blocks, and an `input.len` that does not price the same element count all
answer before any byte is read (`error.NotBlockAligned`, `error.SizeMismatch`).

Block sizes come from `src/gguf/tensor_type.zig` (`block_bytes(.q4_k)` = 144, `.q5_k` = 176,
`.q6_k` = 210, `.q8_0` = 34, `.q2_0` = 18, `.f32` = 4, `.f16` = 2, `.bf16` = 2 bytes). Q8_K is not a
tensor type, so `dot_k_quants.zig` names it: `q8_k_block_bytes` = 292, `q8_k_scale_bytes` = 4,
`q8_k_quants_at` = 4, `q8_k_sums_at` = 260, `q8_k_sum_count` = 16, `q8_k_sum_bytes` = 2;
`block_elements` = 256 (`QK_K`). `comptime` asserts tie each size to its field sum.

`dot_k_quants.zig`:

- `fn add_products(aux32: *[product_lanes]i32, codes: *const [block_elements]i8, quants: *const
  [block_elements]i8, scales: []const i32, comptime groups: u32, comptime group_elements: u32)
  void` — the integer step all three share: `aux32[at % product_lanes] += scales[at /
  group_elements] * quants[at] * codes[at]` for `at` in `0..block_elements`, `product_lanes` = 8.
  This is ggml's `aux16[l] = q8[l]*a[l]` then `aux32[l] += scale*aux16[l]` unrolled over
  `group_elements/8` sub-runs, which is why the lane index is the element's offset within its
  group modulo 8: Q4_K/Q5_K use `groups` 8, `group_elements` 32; Q6_K uses 16 and 16.
  `comptime { assert(groups * group_elements == block_elements); assert(group_elements %
  product_lanes == 0); }`.
- Per block, in each of the three: the codes as `[256]i8` in the order `aux8` holds them (the same
  element order `dequantize_q4_k`/`dequantize_q5_k`/`dequantize_q6_k` already write — Q4_K low
  nibble then high nibble of each 32 bytes; Q5_K the same with the 5th bit from `qh[pos]` bit
  `2*group + half`; Q6_K `(ql[..] & 0xF | bits<<4) - 32` with the byte and bit mapping of
  `dequantize_q6_k`'s doc comment); `add_products`; then `d = f16_to_f32(stored d) * q8k_scale`
  folded into `sums[8]` (f32), and for Q4_K/Q5_K `sumi = Σ_{j<16} bsums[j] * mins[j/2]` folded into
  `sumf` as `sumf -= dmin * sumi`. `sums[8]` is summed in lane order last, into `sumf` (f32).
  Scale/min codes come from `k_quants.scale_min(sub_block, scales)`, `sub_block = at / 32`.
- Bounds, both asserted at runtime on the way out and related at comptime: each lane of `aux32`
  stays within `q4_k_lane_bound` = 3 870 720, `q5_k_lane_bound` = 8 027 136, `q6_k_lane_bound` =
  16 777 216 (elements per lane per block × max code × max quant × max scale), and each is at or
  below `f32_integer_max` = 1 << 24, which is why `d * aux32[l]` multiplies an integer the f32
  holds exactly; `q4_k_min_bound` = `q5_k_min_bound` = 33 030 864 for the `Σ bsums·mins` term,
  below `max_int32`.

`dot_q8_0.zig`:

- `dot_q8_0`: per 32-element block, `sumi: i32 = Σ_{j<32} x[j]*y[j]`, then
  `sumf += @floatFromInt(sumi) * (dx * dy)` with both scales through `f16_to_f32`, in that
  multiply order. `q8_0_term_bound` = 524 288, asserted on `sumi` and related to `f32_integer_max`.
- `dot_q2_0`: per 64-element group, `d0 = f16_to_f32(x.d)`; `sumi: f32` starts at 0 and gains, for
  each of the group's two Q8_0 blocks, `d1 * sumi_block` where `sumi_block: i32` sums the four
  2-bit codes of a byte each minus one (`((byte >> 2*k) & 3) - 1`) times that Q8_0 quant; then
  `sumf += d0 * sumi`. One Q2_0 group prices two Q8_0 blocks, so the input row is
  `2 * block_count` of them. `q2_0_term_bound` = 8 192 on `sumi_block`.

`dot_floats.zig`: one loop each, `sum: f64`, each product taken in f32 and widened
(`sum += @as(f64, xv * yv)`), the result `@floatCast` to f32 once; `dot_f32` reads 4-byte
little-endian f32s, `dot_f16` converts with `float.f16_to_f32`, `dot_bf16` with
`float.bf16_to_f32`. Element counts come from `@divExact(len, element_bytes)`; a length that is not
a whole element answers `error.NotBlockAligned`.

Invariants: a refusal writes nothing; the two rows describe the same element count; every quant dot
accumulates in f32 and every float dot in f64 with f32 products; the `aux32` lanes are reset per
block and `sums[8]` per row, as the C's `memset`s do.

### 5. Template

`src/ops/matvec.zig` (`matvec`) for a byte-row op over `tensor_type.row_bytes` and the file header
that names the reference function once. `tests/golden/matvec_test.zig` (`the matvec op reproduces
the exact half of every matvec case bit for bit`) for the case walk over `sample.Cases`,
`compare.files`, `f32_values` and `count_differences`.

### 6. Steps

1. `src/quant/float.zig`, `src/quant/k_quants.zig`: the two visibility changes. Check: `zig build test` green.
2. `src/ops/dot_floats.zig` + its unit tests + `src/ops.zig` rows. Check: `zig build test`, and the F32/F16/BF16 cases of `matvec.bin` dotted bit for bit (a first throwaway run of step 5's test body).
3. `src/ops/dot_q8_0.zig` (`dot_q8_0`, `dot_q2_0`) + unit tests + re-exports. Check: `zig build test`.
4. `src/ops/dot_k_quants.zig` (`add_products`, the three K dots) + unit tests + re-exports. Check: `zig build test`.
5. Move `matvec_sections` into `compare.zig`, update `matvec_test.zig`'s call sites, write `tests/golden/vec_dot_test.zig`, add its `build.zig` row and fix the sentence that counts the golden tests. Check: `grep -c '^golden_roots' build.zig` still 1, `grep -n 'vec_dot_test' build.zig` prints one row, `zig build test` green.
6. `zig fmt src build.zig`, `fitness/run.sh`, `mutate.sh`; kill survivors. Check: every gate green, `surviving_mutants 0`.

### 7. Tests

`tests/golden/vec_dot_test.zig`:

- `the eight dotted formats of matvec.bin each hold one case` — comptime: the switch that picks a
  dot covers exactly 8 of the 13 `TensorType` tags, and the 5 it leaves are `iq3_xxs`, `iq3_s`,
  `iq2_s`, `iq4_nl`, `iq4_xs`.
- `every dot reproduces ggml's rows of its matvec case bit for bit` — walks all 13 cases; for a
  dotted kind, dots each of its `row_count` rows through the format's dot and asserts
  `count_differences(made, at.ggml) == 0`, then that no row still holds `unwritten`; the walk ends
  with 8 dotted cases and 5 skipped, each count asserted, and `position == file.file_bytes`.
- `a dot reads the bytes it is given, in order` — the negative space of the row loop and of the
  block loop: for each dotted case, the row-0 weights are dotted against the input row starting one
  block later in the section, and the value differs from ggml's row 0 (`count_differences > 0`);
  and the same weights row dotted with the input row of the next case in the file differs too.
- `each dot refuses a row that is not whole blocks of its format` — one row per format: an empty
  `weights`, a `weights.len` one byte past a whole block, and an `input.len` priced for a
  different element count; `error.NotBlockAligned` / `error.SizeMismatch` asserted per call, and
  the same fixture at its exact whole length asserted to return a value (both sides of each
  comparison).

Unit tests in each new `src/ops/` file (task's three shapes, per format — 8 test blocks):

- `dot_<fmt> reads one block, the last block of a row, and a row of several blocks` — three
  fixtures built by a test helper: a row of one block, a row of three identical blocks whose value
  is three times the single-block value, and a row of three blocks where only the last holds
  non-zero quants (its value equals the single-block one, so a stride that ignores the block index
  is caught) plus a row whose three blocks carry three different stored scales, so the
  block-at-a-time folding of `sums`/`sumf` is pinned to an independently written total.
- The fixture bytes are asymmetric on purpose: `qh` is non-zero in the Q5_K and Q6_K fixtures with
  the 2-bit fields different per position, and the scale bytes differ per sub-block in the K-quant
  fixtures, so a wrong byte offset or a wrong shift answers a different number.
- Each dot's bound assert is exercised by the same fixtures' arithmetic, not by a second call.

### 8. Fitness risks

| manifest id | gate | baseline (this tree, `fitness/run.sh . $TMPDIR/fitbase`) | after this change |
|---|---|---|---|
| `assertion-density` | `>= 2` | 2.008695652173913 (`density_asserts` 924 / `density_functions` 460) | not run |
| `function-length` | `<= 70` | `fn_lines_max` 65 | not run |
| `line-length` | `<= 100` | `line_length_max` 100 | not run |
| `comment-ratio` | `<= 0.307` | 0.302 | not run |
| `tests-never-shrink` | `no_decrease` | `tests` 691 | not run |
| `registered-files`, `referenced-files`, `layering` | `<= 0` | 0, 0, 0 | not run |
| `line-citations-never-grow` | `no_increase` | 100 | not run (no `path:NN` citation added) |
| `symbols-never-grow` | `<= 0` | `symbols_bad` 0 | not run |
| `golden-regen` | `== 1` | `golden_regen_ok` 1 | not run (no generator or `.bin` touched) |
| `no-surviving-mutants` | `<= 0` | not run at the base | not run |

The density gate is the real risk: eight new counted functions at two asserts each sit at the
measured ratio, so an assert deleted to shorten a function can drop the tree under 2.0.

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
  "fuzz_edges": 842,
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

### 9. Out of scope

- The five IQ formats (`iq3_xxs`, `iq3_s`, `iq2_s`, `iq4_nl`, `iq4_xs`): no dot, no test case wired
  for them.
- Any SIMD or multi-accumulator path; no change to `tests/golden/gen/`, to any `.bin`, or to
  `tests/golden/ops/README.md`.
- `src/ops/matvec.zig` keeps its dequantize-and-`f64` reference arithmetic; nothing calls the new
  dots from the product yet, so no CLI or forward-check row changes.
- A batched or strided `vec_dot` (many rows per call), and any `ggml_compute_forward_mul_mat`
  graph shape.
