# T-134 round 1 — implementer

## Summary

Work is INCOMPLETE and the tree does not build: `zig build test` fails. Round 1 spent its budget
on the generator side, which is done and measured, and on the golden reader `sample.zig` and the
case tables of `compare.zig`, which are done. `ops_table.zig`, `ops_test.zig` and
`matvec_test.zig` are still pinned to the old framing, so the golden test modules do not compile.
No commit was made and nothing was verified end to end.

What is finished and measured this session:

- `tests/golden/gen/matvec.c` records one case per format of the model, 13 cases: q4_K, q6_K,
  iq3_s, iq4_xs, bf16, iq4_nl, iq3_xxs, iq2_s, q2_0, q5_K, q8_0, f16, f32. `matvec_format_count`
  is `13u` in `tests/golden/gen/ops_common.h`.
- `tests/golden/gen/ops_common.h` writes, for every case of the first framing, a fifth header
  field `u32 vec_dot_type_id` (taken from `ggml_get_type_traits_cpu(type)->vec_dot_type`) and a
  fourth section, `ggml_row_size(vec_dot_type_id, vector_elements)` bytes of operand b as that
  type's CPU traits `from_float` writes it. `exact_dots` also dequantizes an F32 operand a by
  copy, since F32 has no `to_float`, and a tensor shorter than the case's `a_bytes` is refused.
- `bash tests/golden/gen/run.sh` exits 0 and regenerates every file under `tests/golden/`. The
  files that changed are `matvec.bin` (742 844 bytes), `rms_norm.bin` (40 980), `swiglu.bin`
  (10 260) and `README.md`; `mrope.bin`, `router.bin`, `conv1d.bin`, `gdn_step.bin`,
  `dense_attn.bin`, `hc_mix.bin` and `ple_rows.bin` are byte-identical to the task base.
- The README's Matvec accuracy table now has one row per format with its `vec_dot_type` and its
  largest relative difference, printed by `matvec --accuracy`.

## Files changed

`tests/golden/gen/ops_common.h`, `tests/golden/gen/matvec.c`, `tests/golden/gen/rms_norm.c`,
`tests/golden/gen/swiglu.c`, `tests/golden/gen/mrope.c` (one comment), `tests/golden/gen/run.sh`
(the README framing prose), `tests/golden/ops/matvec.bin`, `tests/golden/ops/rms_norm.bin`,
`tests/golden/ops/swiglu.bin`, `tests/golden/ops/README.md`, `tests/golden/sample.zig`,
`tests/golden/compare.zig`, and this report. `plan.md` at
`factory/runs/T-134/20261202T031001Z/plan.md` predates the first edit; it has not been updated to
the deviation below.

## Deviations from the plan

1. The plan raised `first_framing_case_count` from 7 to `1u + matvec_format_count + 1u` and let
   each case draw operand b from `rng_seed + case_index + first_framing_case_count`. Measured
   consequence: that moves every second-framing rng stream (`rope_stream_base` and friends are
   `2u * first_framing_case_count + k`), which rewrites all seven other files under
   `tests/golden/ops/` and re-pins the checksums and expected values of six more test files. The
   round's budget cannot carry that. Shipped instead: `first_framing_case_count` stays `7u` (the
   frozen seed layout, now stated in its comment), a new `first_framing_row_count`
   (`1u + matvec_format_count + 1u`) bounds the 15 rows of the case table, and `case_spec` gains a
   `vector_stream` field so operand b is drawn from `rng_seed + vector_stream`. The 13 matvec
   cases share `vector_stream 8`; the RMSNorm case keeps 7 and SwiGLU keeps 13, which is why
   `rms_norm.bin` and `swiglu.bin` keep their old operand values and the seven other op files are
   unchanged. Two new asserts in `run_first_framing` pin `vector_stream` inside the first
   framing's range `[first_framing_case_count, 2u * first_framing_case_count)`.
2. The plan's case table named different tensors for six formats. Shipped tensors, all read from
   the model shards by the generator: `blk.0.attn_gate.weight` (q4_K), `blk.0.attn_qkv.weight`
   (q6_K), `blk.17.ffn_gate_exps.weight` (iq3_s), `blk.0.ffn_up_shexp.weight` (iq4_xs),
   `blk.0.ffn_gate_inp.weight` (bf16), `blk.0.ffn_down_shexp.weight` (iq4_nl),
   `blk.0.ffn_gate_exps.weight` (iq3_xxs), `blk.1.ffn_gate_exps.weight` (iq2_s),
   `blk.1.ffn_down_exps.weight` (q2_0), `blk.4.ffn_up_shexp.weight` (q5_K),
   `blk.47.ffn_down_shexp.weight` (q8_0), `blk.1.ple_conv1d.weight` (f16),
   `blk.0.ssm_conv1d.weight` (f32).
3. Not done: `ops_table.zig` lengths, `ops_test.zig`, `matvec_test.zig` (its accuracy bound table
   still holds 5 formats; the generated README holds 13), `rms_norm_test.zig` /
   `swiglu_test.zig` offsets, the mutation pass, and the fitness run.

## Fitness

Failing. `zig build test` fails to compile the golden test modules (`ops_test.zig:182` copy
lengths, `ops_table.zig` pinned lengths). Not run this round: `zig fmt`, `/home/erik/factory/
fitness/run.sh`, and `fitness/mutate.sh` against `fa75bed04b27d4c9f4f3242ebcfa5a3087b6a2f1`. The
base run at the task base passed every gate (`files 77`, `functions 557`, `tests 672`,
`loc 34498`, `assert_density 2.0022075055187636`); no after-run was measured, so §8 of the plan
has no measured comparison.

## Concerns

- The round mis-sized the change: the seed layout of the whole `tests/golden/ops/` set is coupled
  to the number of matvec cases, and the plan priced that coupling at zero. A round 2 must either
  keep the frozen `first_framing_case_count` (as shipped, and then the shared `vector_stream 8`
  for the 13 matvec cases is a deliberate simplification worth a sentence in the README) or take
  the full re-pin of the seven other files plus six test files.
- `tests/golden/ops/README.md` is truncated by `run.sh` before its generators run, so a generator
  that dies leaves the committed document half-written. This round hit that twice (an assert in
  `quantize_input`, then `operand_a_bytes_max`); both were fixed and a full run now exits 0.
- The 13 measured relative differences are in the generated README, not yet mirrored into
  `matvec_test.zig`: q4_K `0.0426469`, q6_K `0.118054`, iq3_s, iq4_xs, bf16, iq4_nl, iq3_xxs,
  iq2_s, q2_0, q5_K, q8_0, f16, f32 (only the first two rows were re-read before the clock ran
  out; read them from the file, do not retype them).
