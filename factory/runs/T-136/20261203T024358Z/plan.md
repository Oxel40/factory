PLAN
## T-136: ggml's dot product for the K-quants, Q8_0, Q2_0 and the float formats

1. Goal

Port ggml-cpu's eight `vec_dot` kernels that the matvec goldens exercise, so one weight row of
Q4_K, Q5_K, Q6_K, Q8_0, Q2_0, F32, F16 or BF16 dotted with the quantized input row the format's
`vec_dot_type` holds answers bit for bit what ggml answers.

2. Assumptions

- The path the goldens pin is the `_generic` kernel of `ggml/src/ggml-cpu/quants.c` and the
  non-SIMD tail of `ggml-cpu/vec.cpp`: `tests/golden/gen/run.sh` builds ggml with
  `-DGGML_CPU_GENERIC` (which `ggml-cpu/arch-fallback.h` uses to name the generic kernel the
  public one), without `GGML_SIMD`, without the llamafile `sgemm` translation unit, and the
  `llamafile_sgemm` and IQ-panel branches of `ggml_compute_forward_mul_mat` answer false for a
  one-column `src1`. Measured: the 16 rows of `matvec.bin` case 0 match this arithmetic bit for
  bit (the golden test of step 6 is the check).
- `ggml_float` is `double` on this build, so the three float dots multiply in `f32`, accumulate
  each product widened to `f64`, and round once at the end. That is the type the ops README
  already states for `ggml_vec_dot_f32` ("accumulates in double", `tests/golden/ops/README.md`,
  the conv1d paragraph); the BF16 and F16 tails of `ggml-cpu/vec.cpp` keep the same
  `ggml_float sumf` and the same `(ggml_float)(conv(x[i]) * conv(y[i]))` step, which answers the
  task's accumulator question for both.
- One row and one input row go in as bytes and one `f32` comes out; pricing the pair is the
  caller's job, as it is for every row function of `src/quant/`, so the size relation is asserted
  rather than returned as an error.
- The K-quant dot reuses the 6-bit scale/min unpacking of `src/quant/k_quants.zig` (`get_scale_min_k4`):
  the `utmp` word shuffle of the C vec_dot leaves the same eight scale codes and eight min codes
  in bytes 0..7 and 8..15. So `ScaleMin` and `scale_min` there become `pub`; nothing is rewritten.
- No dispatch table: the eight entry points are named by the caller. The model layer that would
  want one is T-138.

3. Files

- `src/ops/vec_dot_k_quants.zig` (new): `dot_q4_k`, `dot_q5_k`, `dot_q6_k`, each against one
  contiguous row of Q8_K blocks.
- `src/ops/vec_dot_q8_0.zig` (new): `dot_q8_0` (Q8_0 row against a Q8_0 row) and `dot_q2_0`
  (Q2_0 row against two Q8_0 blocks per Q2_0 block).
- `src/ops/vec_dot_float.zig` (new): `dot_f32`, `dot_f16`, `dot_bf16`, each over one row of
  stored elements with the same element count on both sides.
- `src/quant/k_quants.zig` (modify): `ScaleMin` and `scale_min` become `pub`; no behaviour line
  changes.
- `src/ops.zig` (modify): import the three new files, re-export the eight dots, name each file in
  the area's test block.
- `tests/golden/matvec_test.zig` (modify): a third section of tests, the eight formats' rows
  dotted from the case's operand-a bytes and `vec_dot` section and compared with the ggml half of
  the output section bit for bit.

4. Design

Signatures (`row` is operand a's row bytes, `input` the `vec_dot_type` row bytes):

    pub fn dot_q4_k(row: []const u8, input: []const u8) f32
    pub fn dot_q5_k(row: []const u8, input: []const u8) f32
    pub fn dot_q6_k(row: []const u8, input: []const u8) f32
    pub fn dot_q8_0(row: []const u8, input: []const u8) f32
    pub fn dot_q2_0(row: []const u8, input: []const u8) f32
    pub fn dot_f32(row: []const u8, input: []const u8) f32
    pub fn dot_f16(row: []const u8, input: []const u8) f32
    pub fn dot_bf16(row: []const u8, input: []const u8) f32

Each function asserts the pair it was handed before reading a byte: the row is a whole number of
its own blocks, and `input` is exactly that many counterpart blocks (`q8_k_block_bytes` = 292
bytes per 256 elements for the K-quants; `q8_0_block_bytes` = 34 per 32 elements for Q8_0 and
Q2_0, two of them per Q2_0 block; equal byte lengths with `element_bytes` per element for the
three floats). Two asserts per function, the shape `src/quant/q8_0.zig` uses.

Integer widths and their limits, all named constants with the unit last:

- K-quants: `subblock_elements` = 32 elements, 8 sub-blocks per block, `quant_group_elements` = 16
  elements per stored sum. The product of one Q8_K quant (`quant_range_max` = 127 quants) and one
  weight quant (`q4_weight_max` = 15, `q5_weight_max` = 31, `q6_weight_min` = -32 and
  `q6_weight_max` = 31 quants) is held in `i32`: 4064 quants at worst, and `scale_code_max` = 63
  codes times that over `subblocks_in_aux` = 8 sub-blocks is 1 984 248, inside `i32`. Q6_K's
  scale is a signed `i8` (`scale_code_min` = -128 codes) and reaches `aux32` over 16 groups,
  16 646 144 at worst. `weight_sum_max` = 2032 quants is a Q8_K sum's bound (`sum_elements` = 16
  quants times 127), and the `sumi` it feeds is 16 such sums times 63 codes, 2 048 256. A
  `comptime` block states each of these bounds against the arithmetic that produces it.
- Q8_0: 32 products of two signed bytes per block, `q8_0_sumi_max` = 520 192 quants.
- Q2_0: 32 products of a 2-bit code biased by one (`code_bias` = 1, so -1..2 values) and a Q8_0
  quant, `q2_0_sumi_max` = 8 128 quants.
- Floats: the accumulator is `f64` (`accumulator_bits` = 64), one `f32` product widened per
  element, one rounding back to `f32` at the end.

Float order, kept exactly as the C writes it:

- K-quants: `aux32[8]` is the per-block integer sum, `sums[8]` accumulates `d * aux32[l]` in `f32`
  across the blocks (`d` = `f16(x.d) * y.d`, one `f32` multiply), `sumf -= dmin * sumi` per block
  for Q4_K and Q5_K, and the eight `sums` are added to `sumf` only after the block loop. Q6_K
  reads its scale as a signed byte and has no `dmin` term.
- Q8_0: `sumf += sumi * (f16(x.d) * f16(y.d))` per block, the two scales multiplied before the
  sum is scaled.
- Q2_0: per Q2_0 block, an `f32` sum of the two `d1 * sumi_block` terms, then `sumf += d0 * sumi`.
- Floats: the `f64` accumulator above.

Invariants the asserts pin: the block count read from `row` is the block count read from `input`
(no partial block on either side), and every partial integer sum stays inside the `i32` bound
named above (asserted once per block, on the accumulated value, so a widened or truncated
accumulator cannot slip through in a release build either).

5. Template

`src/quant/q8_0.zig` and `src/quant/k_quants.zig` for the byte-slice row shape, the size asserts
and the `comptime` bounds block; `src/ops/matvec.zig` for an op file of `src/ops/`;
`tests/golden/matvec_test.zig`'s `matvec_sections` for reading a golden case's sections.

6. Steps

1. `src/ops/vec_dot_float.zig`: the three float dots, their size asserts and their unit tests.
   Check: `zig build test` green, the new file registered in `src/ops.zig`.
2. `src/ops/vec_dot_q8_0.zig`: `dot_q8_0`, `dot_q2_0`, same shape. Check: `zig build test` green.
3. `src/quant/k_quants.zig`: make `ScaleMin`/`scale_min` `pub`. Check: `zig build test` green and
   `git diff` shows no changed behaviour line.
4. `src/ops/vec_dot_k_quants.zig`: the three K-quant dots. Check: `zig build test` green.
5. Golden test in `tests/golden/matvec_test.zig`: for each of the eight formats, all 16 rows.
   Check: `zig build test` prints 8 more passing test blocks; a hand-planted one-byte change to
   one quant of one golden row makes the case fail (checked in a `$TMPDIR` copy).
6. `zig fmt src build.zig`, `/home/erik/factory/fitness/run.sh`, then the mutation pass over the
   changed files against `797251a97c4bea0f08492364619819bc26f1af93`; kill every survivor.

7. Tests

Golden (`tests/golden/matvec_test.zig`):

- `the vec_dot of every matvec case row equals ggml's half of that case bit for bit` - for the
  eight formats, 16 rows each: the row's bytes and the case's `vec_dot` section go to the
  format's dot, and the returned `f32` is compared by bits with that row of the ggml half. It
  also asserts the section lengths it slices (a `vec_dot` section of 2 920 bytes for a K-quant
  case, 2 720 for Q8_0 and Q2_0, 5 120 for F16/BF16, 10 240 for F32), and that the 13 cases of
  the file include these eight formats and not the five IQ ones.
- `no matvec vec_dot row equals the exact dot of the same row` - the negative space: for each of
  the eight formats at least one row of `matvec.bin` differs in bits from `src/ops/matvec.zig`'s
  exact value, so a dot that dequantized and multiplied in `f64` could not pass the test above.
  (Measured at the base: the README's per-format relative maxima are all non-zero and the exact
  half of each case is written from `exact_dots`, so this holds for every format; the F32 case,
  whose relative maximum is `3.85626e-06`, is the closest one.)

Unit, in each new `src/ops/` file:

- one block: a hand-built block pair with `f16`/`f32` scales of 1.0 and small quants, asserting
  the exact integer result as an `f32`, and the same fixture with one quant changed to name the
  stride the quant is read at.
- the last block of a row: a row whose only non-zero block is the last one answers the same value
  as that block alone and is not zero (a loop that stopped before the last block answers 0), and
  a row whose only non-zero block is the first answers that block's own value.
- a row of several blocks: three blocks with different scales and quants, asserting the exact
  total, and for the K-quants a fixture where only the 8-lane split of `sums`/`aux32` gives the
  recorded value - the negative case is that an accumulator carried across blocks instead of
  reset per block moves the answer.
- sizes: an odd-length row, and a row/input pair whose block counts disagree (one block too few
  and one too many on the `input` side), each answered by the assert firing under
  `std.testing.expectPanics`.
- the Q2_0 code order: the four 2-bit codes map to -1, 0, +1, +2 against a Q8_0 row of 1s, so the
  row of codes `00 01 10 11` sums to 3 quants; a bias of 8 (the older Q2_0 layout) answers -10.

8. Fitness risks

| fitness function | gate | measured now | after this change |
|---|---|---|---|
| tests | `test_ok == 1` | 1 | not run |
| tests-never-shrink | `tests` 691 | 691 | not run |
| assertion-density | `assert_density >= 2` | 2.008695652173913 (924 over 460) | not run |
| function-length | `fn_lines_max <= 70` | 65 | not run |
| line-length | `line_length_max <= 100` | 100 | not run |
| no-vacuous-asserts / no-guarded-asserts | 0 | 0 | not run |
| registered / referenced files | 0 | 0 | not run |
| comment-ratio (advisory) | <= 0.307 | 0.302 | not run |
| golden-regen | `golden_regen_ok == 1` | 1 | not run |
| forward-check (gate) | `forward_ok == 1` | 1 | not run |

The density gate is the tight one: 924 asserts over 460 functions leaves room for two asserts per
new function, which is what each dot carries. `line_length_max` sits at the 100 limit already, so
no new line may pass 99 columns.

```fitness-prediction
{"files":81,"functions":592,"tests":703,"loc":36408,"fn_lines_max":65,"line_length_max":100,"asserts":978,"assert_density":2.00210970464135,"density_asserts":949,"density_functions":474,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":846,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.302,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":0.010235526084745088,"forward_routes_matched":0}
```

9. Out of scope

The five IQ formats (T-137). Any change to `src/ops/matvec.zig`, to the CLI, to the model layer or
to the golden generators and `.bin` files. No thread pool, no tiled or SIMD ordering, no
`mul_mat_id` path.
