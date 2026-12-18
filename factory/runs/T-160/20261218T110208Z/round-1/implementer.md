# T-160 round 1 — implementer

## Summary

Both Q8 activation quantizers now handle a degenerate block instead of asserting on it, and both
refuse a non-finite activation instead of crashing in an integer float cast.

- `src/quant/q8_0.zig:quantize_q8_0` and `src/quant/q8_k.zig:quantize_q8_k` return an inferred
  error set (`!void`) and answer `error.NonFiniteActivation` for a `NaN`, `+inf` or `-inf` anywhere
  in the row, before a byte is written (`for (x) |value| if (!std.math.isFinite(value)) return ...`).
  A subnormal `f32` is a value and is accepted.
- Q8_0 prices its block from the *stored* f16 scale: if that f16 is `0x0000` or has its exponent all
  ones (`stored_scale & f16_top_exponent == f16_top_exponent`, `f16_top_exponent: u16 = 0x7C00`),
  the block is written as the same 34 zero bytes an all-zero block writes. Three `comptime` asserts
  pin the two sides: `2^-25` stores as f16 `0`, `2^-24` stores as `1`, and `floatMax(f32)/127`
  stores with exponent `0x7C00`.
- Q8_K keeps its f32 scale — the largest finite `f32` block quantizes (scale bits `0xFC01_0204`) —
  and zeroes its 292 bytes only when the reciprocal `-127.0 / largest` is not finite. That branch
  replaces the old `scale == 0.0` special case.
- Every quant is held to `±127` before it is rounded: `std.math.clamp(value * reciprocal, -127.0,
  127.0)` in Q8_0, the same in Q8_K before `nearest_int`, so `@intFromFloat` is total.
- `src/ops/matvec.zig:write_input` went from `void` to `!void`; the two `catch unreachable` arms are
  `try`, and `matvec` propagates. Its doc comment now lists `NonFiniteActivation` among the
  refusals.
- 18 new test blocks: 8 in `q8_0.zig` (10 → 18), 8 in `q8_k.zig` (8 → 16), 2 in `matvec.zig`
  (12 → 14), all `grep -c '^test '` on this tree. Each degenerate block is pinned through both
  entry points (the quantizer and `matvec`), each refusal has its untouched-buffer assert, and each
  guard is pinned on both sides of its comparison (`2^-24` quantized / `2^-25` zeroed for Q8_0;
  `-4e-37` quantized / `-3e-37` zeroed for Q8_K).
- The expected bytes for the quantized degenerate fixtures were measured from ggml's own
  `quantize_row_q8_0_ref` / `quantize_row_q8_K_ref` compiled in `$TMPDIR/ref/ref.c`, not derived.

## Files changed

`git diff --numstat` (task base c65c8a2; no file added or removed, no golden touched):

```
43	8	src/ops/matvec.zig
147	12	src/quant/q8_0.zig
134	8	src/quant/q8_k.zig
```

`plan.md` at `factory/runs/T-160/20261218T110208Z/plan.md` was updated during the build (its
`Revised during the build` block in `## 7. Tests`, the measured paragraph in `## 8. Fitness risks`,
and the `fitness-prediction` fence, piped from the last `run.sh`).

## Deviations from the plan

- The plan's Q8_K float-max row said "the reference answers scale bits 0xCE7F_FFFF... (measured)".
  That number is wrong: the compiled reference answers `0xFC01_0204`, quant `-127` at 0 and 255 and
  sum `-2032` in groups 0 and 15, and the shipped test asserts those. `plan.md` now carries that
  correction under `Revised during the build`.
- Two tests the plan did not list were added, both to hold a guard half apart from the other half:
  `a Q8_0 block whose f16 scale stores as 0 is zeroed, finite reciprocal and all` (every element
  `1e-6`: reciprocal `1.27e8`, f16 scale `0x0000`) and `a Q8_K block whose reciprocal overflows
  writes 292 zero bytes` (`-3e-37` at index 7, the neighbour of the `-4e-37` block that is
  quantized). Listed in the same `Revised during the build` block.
- Fixture shapes differ as listed there: Q8_0's non-finite elements sit at indices 0, 15, 30 (the
  plan wrote 0, 15, 31); Q8_K's at 0, 100, 200 (the plan wrote 0, 128, 255 — 255 of a 256-element
  block is legal, but `case * 128` for the third case is not); the block that follows a zeroed one
  is the existing test's `1e-3 / 5.0 / -4.0` row (scale bits `0xBD21_4285`), not an all-`1.0` row;
  the `matvec` scratches are 40 and 300 bytes with `row[0..price]` passed.
- `## 8` first row read "only growth (13 new test blocks)"; the round shipped 18 (`tests` metric
  837 → 855). Corrected in place in `## 8`.
- One base comment was edited rather than left alone: the Q8_0 test comment ending "which is why no
  quant needs a clamp on the way to the byte". That sentence states the rule the change replaces,
  so the clause was dropped and the rest of the sentence kept. No other prose outside the three
  functions' own doc comments moved.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` after the last edit: `### Fitness: all
gates pass`. The rows that this change could move:

```
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 68 | <= 70 | 68 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0065359477124183 | >= 2 | 2.008169934640523 | yes | pass |
| tests-never-shrink | tests | 855 | no_decrease - | 837 | yes | pass |
| comment-ratio | comment_ratio | 0.301 | <= 0.303 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-layer0-gate | forward_rel_l2_layer0 | 7.8104485826178E-8 | <= 0.001 | 7.8104485826178E-8 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
```

`line_length_max` measured 104 in the run before this one: three of my lines were over the 100
ceiling, and they were shortened (test name, one `row_with` call, one doc line) before the run
above. `fn_lines_max` 68 is the base's longest function; `quantize_q8_0` and `quantize_q8_k` are
46 and 51 lines after the change.

Mutation, the prompt's command with the task base (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600
MUTANTS_OFFSET=0 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
c65c8a2a372194c592aba309cf63b7d30413d821`):

```
### Mutation: 14 of 14 mutants killed (lines changed since `c65c8a2a3721`)
3 did not compile and count for nothing; 232 s.
No mutant survived.
```

`mutation.json`: generated 17, planted 14, killed 14, survived 0, invalid 3, unrun 0 — the pass
reached the last mutant, so no `MUTANTS_OFFSET` slice was left to run. Re-run after the line-length
fixes with the same result. No entry was added to `tests/equivalent_mutants.jsonl`.

Real model, `"$TMPDIR/after-out/bin/app" forward --check /home/erik/.local/share/factory/reference/m3`
(after) against the same command built at the task base (before), both exit 0:

```
$ diff "$TMPDIR/forward-before.txt" "$TMPDIR/forward-after.txt" && echo IDENTICAL
IDENTICAL
```

Both files are 214 lines. The after output, in full:

```text
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match
ffn 1 route 157x19x320x225x86x60x165x131x171x128 x 10 match
ffn 2 route 75x12x209x380x286x87x257x338x84x255 x 10 match
ffn 3 route  x 0 missing
ffn 4 route 196x349x245x309x440x252x469x110x106x410 x 10 differ
ffn 5 route 456x96x180x20x71x236x162x11x420x216 x 10 differ
ffn 6 route 223x33x179x283x452x346x285x189x256x159 x 10 differ
ffn 7 route  x 0 missing
ffn 8 route 308x456x175x181x263x439x370x422x3x325 x 10 differ
ffn 9 route 368x325x203x192x411x27x68x321x298x350 x 10 differ
ffn 10 route 325x461x107x322x508x495x246x229x379x243 x 10 differ
ffn 11 route  x 0 missing
ffn 12 route 28x139x406x300x248x364x433x435x297x164 x 10 differ
ffn 13 route 293x466x68x268x219x400x85x366x158x294 x 10 differ
ffn 14 route 398x495x138x17x339x29x40x312x180x266 x 10 reordered
ffn 15 route  x 0 missing
ffn 16 route 228x132x487x243x392x272x32x361x473x259 x 10 differ
ffn 17 route 486x510x136x209x28x135x15x126x330x48 x 10 differ
ffn 18 route 449x185x46x35x464x116x420x19x124x210 x 10 differ
ffn 19 route  x 0 missing
ffn 20 route 451x497x363x179x155x296x39x40x439x407 x 10 differ
ffn 21 route 235x297x176x437x379x46x420x255x346x267 x 10 differ
ffn 22 route 456x426x461x54x218x276x351x150x422x402 x 10 reordered
ffn 23 route  x 0 missing
ffn 24 route 308x456x175x439x263x46x279x181x269x231 x 10 differ
ffn 25 route 192x370x150x350x298x147x321x314x322x131 x 10 differ
ffn 26 route 461x107x325x508x495x379x228x167x438x341 x 10 differ
ffn 27 route  x 0 missing
ffn 28 route 28x406x139x248x297x300x364x20x409x131 x 10 differ
ffn 29 route 293x466x294x170x262x68x400x219x245x165 x 10 differ
ffn 30 route 266x312x398x40x137x29x490x501x445x180 x 10 differ
ffn 31 route  x 0 missing
ffn 32 route 228x132x243x272x487x392x256x58x142x361 x 10 differ
ffn 33 route 486x136x510x126x243x28x504x209x439x105 x 10 differ
ffn 34 route 449x185x464x201x46x116x19x420x196x194 x 10 differ
ffn 35 route  x 0 missing
ffn 36 route 451x497x363x407x76x155x354x439x248x495 x 10 differ
ffn 37 route 255x379x46x3x437x420x284x267x346x314 x 10 differ
ffn 38 route 456x461x54x426x276x422x112x150x351x179 x 10 differ
ffn 39 route  x 0 missing
ffn 40 route 309x425x87x341x492x178x229x449x357x40 x 10 differ
ffn 41 route 501x283x5x443x391x240x440x206x213x282 x 10 differ
ffn 42 route 83x426x55x56x225x418x105x21x422x212 x 10 differ
ffn 43 route  x 0 missing
ffn 44 route 79x167x119x33x364x24x274x145x141x56 x 10 differ
ffn 45 route 452x237x172x280x193x86x148x80x397x509 x 10 differ
ffn 46 route 196x283x128x25x319x186x404x348x93x435 x 10 differ
ffn 47 route  x 0 missing
layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.8104485826178e-8
layer 1 max_abs 1.61806121468544e-4 rel_l2 1.194217504342637e-3
layer 2 max_abs 5.26154413819313e-4 rel_l2 3.314519530684321e-3
layer 3 missing
layer 4 max_abs 4.2750462889671326e-2 rel_l2 1.622719682842368e-1
layer 5 max_abs 7.721972465515137e-2 rel_l2 7.790823878969177e-2
layer 6 max_abs 7.837677001953125e-2 rel_l2 7.731497861025824e-2
layer 7 missing
layer 8 max_abs 1.4161565899848938e-1 rel_l2 2.129091882728552e-1
layer 9 max_abs 1.4047659933567047e-1 rel_l2 2.117970325613322e-1
layer 10 max_abs 1.3971079885959625e-1 rel_l2 2.042171566591596e-1
layer 11 missing
layer 12 max_abs 1.4547841995954514e-1 rel_l2 2.428974387387365e-1
layer 13 max_abs 1.4510266482830048e-1 rel_l2 2.4047073873846167e-1
layer 14 max_abs 1.4519018679857254e-1 rel_l2 2.2434776828105635e-1
layer 15 missing
layer 16 max_abs 1.6402240097522736e-1 rel_l2 2.395391195556401e-1
layer 17 max_abs 1.6561900079250336e-1 rel_l2 2.3539808708416982e-1
layer 18 max_abs 1.6568413376808167e-1 rel_l2 2.3440238435836505e-1
layer 19 missing
layer 20 max_abs 2.157886028289795e-1 rel_l2 2.4326036718149743e-1
layer 21 max_abs 2.1619904041290283e-1 rel_l2 2.4199873368515482e-1
layer 22 max_abs 2.162175178527832e-1 rel_l2 2.3837599797246858e-1
layer 23 missing
layer 24 max_abs 2.7361398935317993e-1 rel_l2 2.3145783568263684e-1
layer 25 max_abs 2.7969956398010254e-1 rel_l2 2.3316352260905607e-1
layer 26 max_abs 4.332997798919678e-1 rel_l2 2.1665762100511332e-1
layer 27 missing
layer 28 max_abs 3.315156102180481e-1 rel_l2 2.8202068571323663e-1
layer 29 max_abs 3.972262144088745e-1 rel_l2 2.8501127720034386e-1
layer 30 max_abs 3.960382342338562e-1 rel_l2 2.6965120982183904e-1
layer 31 missing
layer 32 max_abs 5.326194763183594e-1 rel_l2 3.334130357014061e-1
layer 33 max_abs 5.554986000061035e-1 rel_l2 3.371705861607845e-1
layer 34 max_abs 5.573146343231201e-1 rel_l2 3.366245236956362e-1
layer 35 missing
layer 36 max_abs 1.230423927307129e0 rel_l2 3.353119739213541e-1
layer 37 max_abs 1.2878942489624023e0 rel_l2 3.2198130975513584e-1
layer 38 max_abs 1.2942461967468262e0 rel_l2 3.2631330662638225e-1
layer 39 missing
layer 40 max_abs 1.3963907957077026e0 rel_l2 4.120291996013483e-1
layer 41 max_abs 1.4380157589912415e0 rel_l2 4.053872366579386e-1
layer 42 max_abs 1.4490830898284912e0 rel_l2 3.953924696962603e-1
layer 43 missing
layer 44 max_abs 3.6737098693847656e0 rel_l2 3.4966775877462475e-1
layer 45 max_abs 3.678621292114258e0 rel_l2 3.411907830912865e-1
layer 46 max_abs 3.7610464096069336e0 rel_l2 3.260648822623959e-1
layer 47 missing
ple_embd max_abs 0e0 rel_l2 0e0
ple_key-1 max_abs 0e0 rel_l2 0e0
ple_value-1 max_abs 0e0 rel_l2 0e0
ple_key_normed-1 max_abs 0e0 rel_l2 0e0
ple_query_normed-1 max_abs 9.5367431640625e-7 rel_l2 1.0325577856297772e-7
ple_gate-1 max_abs 0e0 rel_l2 0e0
ple_gated_value-1 max_abs 0e0 rel_l2 0e0
ple_conv_in-1 max_abs 0e0 rel_l2 0e0
ple_conv_out-1 max_abs 0e0 rel_l2 0e0
ple_out-1 max_abs 1.4901161193847656e-8 rel_l2 7.429789106784446e-8
node 0000-hc_norm-0.bin max_abs 0e0 rel_l2 0e0
node 0001-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0002-hc_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0003-conv_state_at-0.bin missing
node 0004-linear_attn_qkv_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0005-conv_output_raw-0.bin missing
node 0006-conv_output_silu-0.bin max_abs 2.384185791015625e-7 rel_l2 3.575652698213046e-8
node 0007-q_conv-0.bin max_abs 5.960464477539063e-8 rel_l2 3.283158866057378e-8
node 0008-q_conv_predelta-0.bin max_abs 1.1920928955078125e-7 rel_l2 6.234422791719383e-8
node 0009-k_conv-0.bin max_abs 1.1920928955078125e-7 rel_l2 6.288475648523303e-8
node 0010-k_conv_predelta-0.bin max_abs 5.960464477539063e-8 rel_l2 6.480439824553602e-8
node 0011-v_conv_predelta-0.bin max_abs 2.384185791015625e-7 rel_l2 3.42241338583209e-8
node 0012-alpha-0.bin max_abs 0e0 rel_l2 0e0
node 0013-a_softplus-0.bin missing
node 0014-gate-0.bin max_abs 1.1920928955078125e-7 rel_l2 1.3266618282863565e-9
node 0015-beta-0.bin max_abs 0e0 rel_l2 0e0
node 0016-beta_sigmoid-0.bin max_abs 0e0 rel_l2 0e0
node 0017-state_predelta-0.bin missing
node 0018-new_state-0.bin max_abs 1.1920928955078125e-7 rel_l2 7.780073280429875e-8
node 0019-attn_output-0.bin max_abs 7.450580596923828e-9 rel_l2 8.428704849718601e-8
node 0020-norm-0.bin missing
node 0021-z-0.bin max_abs 0e0 rel_l2 0e0
node 0022-final_output-0.bin max_abs 3.5762786865234375e-7 rel_l2 1.4125730103907282e-7
node 0023-linear_attn_out-0.bin max_abs 1.1920928955078125e-7 rel_l2 1.3305930148638374e-7
node 0024-hc_inject-0.bin max_abs 0e0 rel_l2 0e0
node 0025-hc_combine-0.bin max_abs 1.4901161193847656e-8 rel_l2 1.400896230702242e-7
node 0026-hc_norm-0.bin max_abs 2.384185791015625e-6 rel_l2 1.6678628008438333e-7
node 0027-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0028-hc_mixed-0.bin max_abs 4.76837158203125e-7 rel_l2 1.726010464911403e-7
node 0029-ffn_moe_logits-0.bin max_abs 0e0 rel_l2 0e0
node 0030-ffn_moe_probs-0.bin missing
node 0031-ffn_moe_weights-0.bin missing
node 0032-ffn_moe_weights_sum-0.bin missing
node 0033-ffn_moe_weights_sum_clamped-0.bin missing
node 0034-ffn_moe_weights_norm-0.bin max_abs 0e0 rel_l2 0e0
node 0035-ffn_moe_gate-0.bin missing
node 0036-ffn_moe_up-0.bin missing
node 0037-ffn_moe_swiglu-0.bin missing
node 0038-ffn_moe_down-0.bin missing
node 0039-ffn_moe_weighted-0.bin missing
node 0040-ffn_moe_out-0.bin max_abs 0e0 rel_l2 0e0
node 0041-conv_state_at-1.bin missing
node 0042-ffn_gate-0.bin max_abs 2.384185791015625e-7 rel_l2 9.527139285532373e-8
node 0043-ffn_up-0.bin max_abs 2.384185791015625e-7 rel_l2 4.141991489424666e-8
node 0044-ffn_swiglu-0.bin max_abs 1.4901161193847656e-7 rel_l2 5.8966553267603424e-8
node 0045-ffn_shexp-0.bin max_abs 0e0 rel_l2 0e0
node 0046-shared_expert_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0047-shared_expert_gate_sigmoid-0.bin max_abs 0e0 rel_l2 0e0
node 0048-ffn_shexp_gated-0.bin missing
node 0049-ffn_out-0.bin max_abs 0e0 rel_l2 0e0
node 0050-hc_inject-0.bin max_abs 0e0 rel_l2 0e0
node 0051-l_last-0.bin max_abs 1.4901161193847656e-8 rel_l2 7.8104485826178e-8
node 0052-ple_gate-1.bin max_abs 0e0 rel_l2 0e0
node 0053-ple_gated_value-1.bin max_abs 0e0 rel_l2 0e0
node 0054-ple_conv_out-1.bin max_abs 0e0 rel_l2 0e0
node 0055-hc_norm-1.bin max_abs 2.86102294921875e-6 rel_l2 1.1153898100455841e-7
node 0056-hc_gate-1.bin max_abs 4.8828125e-4 rel_l2 8.335663374033286e-6
node 0057-hc_mixed-1.bin max_abs 2.8133392333984375e-5 rel_l2 6.527179820813778e-6
node 0058-conv_state_at-1.bin missing
node 0059-linear_attn_qkv_mixed-1.bin max_abs 1.9073486328125e-5 rel_l2 1.8310498271873772e-6
node 0060-conv_output_raw-1.bin missing
node 0061-conv_output_silu-1.bin max_abs 4.172325134277344e-7 rel_l2 1.3923385175820294e-6
node 0062-q_conv-1.bin max_abs 2.3283064365386963e-7 rel_l2 1.8331880683874676e-6
node 0063-q_conv_predelta-1.bin max_abs 1.2689270079135895e-6 rel_l2 2.135356176050029e-6
node 0064-k_conv-1.bin max_abs 3.2782554626464844e-7 rel_l2 1.7490607031579238e-6
node 0065-k_conv_predelta-1.bin max_abs 3.248453140258789e-6 rel_l2 2.078902621938822e-6
node 0066-v_conv_predelta-1.bin max_abs 4.172325134277344e-7 rel_l2 1.1347943412902761e-6
node 0067-alpha-1.bin max_abs 5.626678466796875e-5 rel_l2 1.0929438993971935e-5
node 0068-a_softplus-1.bin missing
node 0069-gate-1.bin max_abs 8.797645568847656e-5 rel_l2 1.953401873489347e-5
node 0070-beta-1.bin max_abs 6.097555160522461e-5 rel_l2 1.276565367031675e-5
node 0071-beta_sigmoid-1.bin max_abs 1.385807991027832e-5 rel_l2 5.3147559972797765e-6
node 0072-state_predelta-1.bin missing
node 0073-new_state-1.bin max_abs 1.2516975402832031e-6 rel_l2 5.379193315480985e-6
node 0074-attn_output-1.bin max_abs 8.009374141693115e-8 rel_l2 4.218880192256586e-6
node 0075-norm-1.bin missing
node 0076-z-1.bin max_abs 1.3828277587890625e-5 rel_l2 1.52560578224795e-6
node 0077-final_output-1.bin max_abs 6.079673767089844e-6 rel_l2 3.60260435422473e-6
node 0078-linear_attn_out-1.bin max_abs 1.8775463104248047e-6 rel_l2 2.9012720479098756e-6
node 0079-hc_inject-1.bin max_abs 9.918212890625e-5 rel_l2 1.974709780487307e-6
node 0080-hc_combine-1.bin max_abs 1.4901161193847656e-7 rel_l2 7.615365445337093e-7
node 0081-hc_norm-1.bin max_abs 3.5762786865234375e-5 rel_l2 2.307689376932253e-6
node 0082-hc_gate-1.bin max_abs 1.537799835205078e-5 rel_l2 3.164759314593913e-7
node 0083-hc_mixed-1.bin max_abs 9.059906005859375e-6 rel_l2 2.4036260547027888e-6
node 0084-ffn_moe_logits-1.bin max_abs 2.6702880859375e-4 rel_l2 1.1586512231340393e-5
node 0085-ffn_moe_probs-1.bin missing
node 0086-ffn_moe_weights-1.bin missing
node 0087-ffn_moe_weights_sum-1.bin missing
node 0088-ffn_moe_weights_sum_clamped-1.bin missing
node 0089-ffn_moe_weights_norm-1.bin max_abs 1.3232231140136719e-5 rel_l2 5.331947646434546e-5
node 0090-ffn_moe_gate-1.bin missing
node 0091-ffn_moe_up-1.bin missing
node 0092-ffn_moe_swiglu-1.bin missing
node 0093-ffn_moe_down-1.bin missing
node 0094-ffn_moe_weighted-1.bin missing
node 0095-ffn_moe_out-1.bin max_abs 2.382919192314148e-4 rel_l2 3.3908409875629364e-3
node 0096-ffn_gate-1.bin max_abs 4.4280290603637695e-4 rel_l2 3.2307077351059006e-4
node 0097-ffn_up-1.bin max_abs 5.365610122680664e-4 rel_l2 5.998172680596885e-4
node 0098-ffn_swiglu-1.bin max_abs 1.4525651931762695e-4 rel_l2 5.120096931448755e-4
node 0099-ffn_shexp-1.bin max_abs 3.055557608604431e-4 rel_l2 3.249773931791966e-3
node 0100-shared_expert_gate-1.bin max_abs 2.9087066650390625e-5 rel_l2 1.9216279780213012e-5
node 0101-shared_expert_gate_sigmoid-1.bin max_abs 4.291534423828125e-6 rel_l2 2.3789541853073145e-5
node 0102-ffn_shexp_gated-1.bin missing
node 0103-ffn_out-1.bin max_abs 2.4104490876197815e-4 rel_l2 3.3045404846327926e-3
node 0104-hc_inject-1.bin max_abs 6.4849853515625e-5 rel_l2 2.444228089943949e-6
node 0105-l_last-1.bin max_abs 1.61806121468544e-4 rel_l2 1.194217504342637e-3
logits max_abs 7.698652029037476e0 rel_l2 6.459219603396198e-1 kl 9.915977834360061e-1 top1 220 reference_top1 220 match
```

## Concerns

- `zig build test` failed twice in this session with a runner panic
  (`panic: reached unreachable code` inside `std/ops/vec_dot_float.zig:dot_refuses`, and an
  `internal test runner failure` in `std/compiler/test_runner.zig`) plus captured `usage: app ...`
  lines from the CLI tests; every later run, including the final `--summary all` one
  (`Build Summary: 31/31 steps succeeded`) and the two `run.sh` runs, was green. Running each of
  the 30 test binaries already in the local cache directly with 8 different seeds gave no failure.
  The crashing frames are in a file this change does not touch, and `dot_refuses` deliberately
  forks a child that trips an assert, so the panic text on stderr is expected output — but the
  intermittent step failure is not explained, and it is the one thing here that could cost a later
  round a green gate table.
- The Q8_0 guard is a *storage* guard on the f16, so a block whose scale is finite but too small to
  survive as an f16 (any scale at or below `2^-25`) is stored empty where ggml's
  `quantize_row_q8_0_ref` stores a zero scale and quants of 127. That is what the task asked for
  ("same behavior as an all-zero block"), and no golden row changed; it is a difference from the
  reference for activation blocks only.
- `dequantize_q8_0` still reads any stored scale, including `0x0000` and an f16 infinity, if a file
  hands one over. Only the activation writer was changed; the reader path is `## 9` of the plan.
- Q8_K's zero branch writes all 292 bytes, including the 32 sum bytes that ggml's own zero branch
  leaves as it found them. Existing tests already pinned that for the all-zero block; the tiny
  block now follows the same rule.
