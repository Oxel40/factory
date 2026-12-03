# T-136 round 1 — implementer

## Summary

Eight `vec_dot` ports, each matching ggml's own half of the matvec golden bit for bit:

- `src/ops/vec_dot_float.zig` — `dot_f32`, `dot_f16`, `dot_bf16`. `ggml_float` accumulator
  (`f64`), one `f32` product widened per element, as the scalar ggml paths do.
- `src/ops/vec_dot_q8_0.zig` — `dot_q8_0`, `dot_q2_0`. Per-block integer sum of the signed-byte
  quants, scaled by both block scales in ggml's order; Q2_0's two-bit codes biased by one and
  dotted against two Q8_0 blocks per Q2_0 block.
- `src/ops/vec_dot_k_quants.zig` — `dot_q4_k`, `dot_q5_k`, `dot_q6_k` over one Q8_K input block
  per weight block: 6-bit scale/min bytes unpacked through `quant/k_quants.zig`'s `scale_min`,
  the min term summed from the Q8_K stored `bsums`, eight integer `aux32` lanes per block, each
  lane scaled once by `d * d_input`, `dmin * sumi` subtracted per block, and the eight lanes
  added to `sumf` only after the last block.

All eight are re-exported from `src/ops.zig` and registered for their test area. The golden test
`tests/golden/matvec_test.zig` drives each of the eight ports over all 16 rows of its matvec
case, against the case's `vec_dot` section, and compares the returned `f32` by bits with
`at.ggml` (not `at.exact`); it pins each format's expected `vec_dot` section length (2 920 for
the K-quants, 2 720 for Q8_0/Q2_0, 5 120 for F16/BF16, 10 240 for F32) and asserts that all
eight ports ran, `pinned_rows == vec_dot_ports.len * sample.case_row_count_max` = 128 rows.

Measured, this session: `zig build test --summary all` → `Build Summary: 31/31 steps succeeded`
(703 test blocks by the analyzer, 691 at the task base). Every matvec row of every ported format
matches ggml's half exactly, including the Q4_K row whose block terms are
`+0.0882017482072115` and `-0.39733980130404234` against ggml `-0.30913808941841125`, which a
dequantize-and-multiply-in-`f64` dot answers as `-0.307856023311615`.

## Files changed

```
$ git diff --numstat 797251a97c4bea0f08492364619819bc26f1af93 -- src tests
15	0	src/ops.zig
1	1	src/quant/float.zig
2	2	src/quant/k_quants.zig
3	0	tests/equivalent_mutants.jsonl
77	0	tests/golden/matvec_test.zig
```

New (untracked at the task base):

```
153 src/ops/vec_dot_float.zig   (4 test blocks)
246 src/ops/vec_dot_q8_0.zig    (6 test blocks)
297 src/ops/vec_dot_k_quants.zig (1 test block)
```

`src/quant/float.zig`: `bf16_to_f32` made `pub`. `src/quant/k_quants.zig`: `scale_min` made
`pub` and `scale_min_bytes` made `pub` — the K-quant dots reuse the quant layer's scale/min
unpacking instead of duplicating it.

## Deviations from the plan

1. §4 describes the Q2_0 input mapping as `two of them per Q2_0 block`; it does not size the
   half. I first wrote `q2_half_bytes = 4` (16 codes per half). That is wrong: one Q8_0 block
   covers 32 elements and Q2_0 packs 4 codes per byte, so a half is 8 quant bytes. Revised
   during the build: `q2_half_bytes` = 8, with the comptime relation
   `q2_half_bytes * codes_per_byte == q8_block_elements` and
   `q2_half_bytes * codes_per_byte * q2_input_blocks == q2_block_elements` in the file.
2. §7's second golden test, `no matvec vec_dot row equals the exact dot of the same row`, was
   **not written**. The bit-for-bit comparison against `at.ggml` fails for any port that fell
   back to `matvec.zig`'s `f64` arithmetic, so the negative space is covered by the first test's
   choice of side, but the plan's own separate assertion that at least one row per format
   differs from `at.exact` is missing.
3. §7's unit list ("one block", "the last block of a row", "a row of several blocks", "sizes",
   the Q2_0 code-order and bias cases) is written for Q8_0/Q2_0 and the floats only:
   `src/ops/vec_dot_k_quants.zig` has **one** test block. The K-quants are pinned only by the
   golden test — 16 rows × 10 weight blocks per format, bit for bit — and not by hand-built
   K-quant fixtures. The `sizes` row (odd-length row, block counts that disagree) is also not
   written: the guards exist as asserts in each dot and no test drives them.
4. `dot_k_quant` was split: the per-block eight-lane accumulation moved into `block_lanes`, and
   §4/§5 do not name that function. Reason: the single body measured 73 lines against the
   `fn_lines_max <= 70` gate.
5. Three §7/§4 fixture expectations were wrong arithmetic and are now measured:
   `1*5 + 2*6 + 3*7 + 4*8 = 70` quants (not 75), so one Q8_0 block pair at scales 2.0 and 1.0
   answers `140.0` and the subnormal-scale twin `4200.0 * 0x1p-24`; the last-block fixture's two
   blocks both carry a 2.0 scale, so its answer is `28.0` (not 14.0). A single negated quant
   leaves 60 quants (`120.0`); the fixture is all four negated for `-140.0`.

## Feedback addressed

Round 1 — none.

## Fitness

`bash fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass` (exit 0).
Gates that failed on the first measurement and were fixed: `fn_lines_max 73 → 65`,
`line_length_max 108 → 100`, `assert_density 1.9937 → 2.00210970464135`
(949 density asserts over 474 functions; final run 978 asserts, density 2.0021),
`vacuous_asserts 2 → 0` (two comptime asserts that recomposed a constant's own definition were
deleted), `usize_count 18 → 0` (every offset is `u64` or `u32`).
`tests 703` (base 691, no decrease), `alloc_untested_files 0`, `layer_violations 0`,
`import_cycles 0`, `unreferenced_files 0`, `unregistered_files 0`, `citations_bad 0`,
`symbols_bad 0`, `line_citations 100` (no increase), `comment_ratio 0.302`,
`forward_ok 1`, `forward_layers 36`, `golden_regen_ok 1`, `fuzz_ok 1`, `fmt_ok 1`, `build_ok 1`.
The plan's `fitness-prediction` fence was re-pasted from this last `run.sh` `.metrics` object.

Mutation, `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 fitness/mutate.sh . "$TMPDIR/mutation"
797251a97c4bea0f08492364619819bc26f1af93`:

- First pass: `133 of 137 mutants killed`, `Only the first 179 of 217 ran`, 4 survivors:
  the two `q6_ql_at` mutants at `src/ops/vec_dot_k_quants.zig:147`, `q4_weight_max: 15 → 16`
  (line 63), and `q6_scale_max: 127 → 128` (line 69).
- Fixes: a test `a Q4_K code is 4 bits and the Q5_K code adds the 16's bit` pins
  `weight_max(.q4_k) == 15` and `weight_max(.q5_k) == 31` (kills the 15 → 16 plant); the other
  three are claimed in `tests/equivalent_mutants.jsonl` — `q6_ql_at` is 0 (the `ql` run starts
  the Q6_K block) so all three offsets are the same byte, and the Q6_K scale is read as
  `@as(i8, @bitCast(byte))`, so it is in −128..127 for every input and the guard's upper bound
  cannot be crossed.
- Second pass (`MUTATION_BUDGET_S=380`, cut at 110 of 217 by the budget): `93 of 95 mutants
  killed`, `No mutant survived`, and the two `q6_ql_at` claims listed as claimed equivalent. The
  `q6_scale_max` plant was past the 110-mutant cut in this pass and was not re-confirmed; the
  claim is in the file for the round's full pass.

## Concerns

- The K-quant dots have no hand-built unit fixtures (Deviation 3). Their only pin is the golden:
  if a future task regenerates `tests/golden/ops/matvec.bin` with a different seed, three formats
  lose every asymmetric fixture at once.
- The size guards in each dot are `assert`s, not errors: an odd-length row panics rather than
  returning an error, and no test drives them. This matches `matvec.zig`'s current style but is
  untested behavior.
- `tests/golden/matvec_test.zig`'s table covers the eight formats the task names (128 rows
  pinned in total), so the five IQ matvec cases get no `vec_dot` fixture from this test.
