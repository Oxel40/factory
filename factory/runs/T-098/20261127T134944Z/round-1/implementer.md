# T-098 round 1 — implementer

## Summary

The four glue ops are in the tree, reached by the build, tested, and every gate passes.

`src/ops/l2_norm.zig` (`l2_norm`, `l2_norm_epsilon`), `src/ops/norm_gated.zig` (`norm_gated`,
`norm_gated`-unscaled epsilon), `src/ops/delta_net_gates.zig` (`beta_gate`, `decay_gate`),
`src/ops/ple_gate.zig` (`ple_gate`, `ple_magnitude_min`) and the area root `src/ops.zig`. All 22
`test` declarations §7 names are present under §7's own names — 11 came in the applied appendices
(A and B), and the 11 §7 names for `delta_net_gates.zig` and `ple_gate.zig` I wrote, because those
two fences are product code only.

Steps 1–10 of §6, each check run in this session:

```
$ zig ast-check src/ops/l2_norm.zig && zig ast-check src/ops/norm_gated.zig \
    && zig ast-check src/ops/delta_net_gates.zig && zig ast-check src/ops/ple_gate.zig
ast_check_clean
$ grep -c '_module = @import("ops/' src/ops.zig`
14
$ zig fmt --check src/ops/l2_norm.zig src/ops/norm_gated.zig src/ops/delta_net_gates.zig \
    src/ops/ple_gate.zig src/ops.zig
fmt_clean
$ awk 'length > 100 {print FILENAME":"FNR}' src/ops/*.zig src/ops.zig
awk_clean
$ zig build; echo $?      # and: zig build test; echo $?
0
0
```

`zig build test` prints one `failed command: … /test --cache-dir=… --listen=-` line — a test binary
of the existing suite writes to stderr — and still exits 0, as the exit code above shows.

Fitness (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, full table in
`$TMPDIR/fitness/fitness.md`):

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.035830618892508 | >= 2 | 2.006644518272425 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 523 | no_decrease - | 501 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 9 | no_increase - | 9 | yes | pass |
```

The 9 `citations_bad` are the accepted pre-existing list (§8's `citations_bad 0` prediction was
wrong): every one sits in a file this task does not touch — `src/ops/delta_net.zig:43`,
`src/ops/hyper.zig:15`, `src/ops/ple_rows.zig:39`, `src/ops/rope.zig:119`,
`tests/golden/gdn_step_test.zig:173`, `tests/golden/gen/dense_attn.c:334` and `:549`,
`tests/golden/gen/gdn_step.c:100`, `tests/golden/ops/README.md:428`. None of the four new files
appears, before or after the fixes listed under Deviations.

Mutation, §6 step 10, run twice (before and after the one claim line):

```
### Mutation: 35 of 36 mutants killed (lines changed since `c1097f33d511`)
8 did not compile and count for nothing; 142 s.
- `src/ops/delta_net_gates.zig:84` boundary: `if (x > softplus_linear_min) return x; // unary-ops.cpp:81` → `if (x >= softplus_linear_min) return x; // unary-ops.cpp:81`
```
```
### Mutation: 35 of 36 mutants killed (lines changed since `c1097f33d511`)
8 did not compile and count for nothing; 123 s.
No mutant survived.
Claimed equivalent (the evaluator judges each reason):
- `src/ops/delta_net_gates.zig:84` boundary: … (the appended claim)
```

That survivor is the softplus threshold, and no input separates the two forms: they differ only at
`x` exactly 20, where the logarithm branch answers the same f32 the guard returns. Probe (Zig 0.17,
f32):

```
log(1+exp(20)) 41a00000 vs 20.0 41a00000 equal true
values above 20 whose log branch is not x: 0
```

The claim line was appended with `cat >>` (19 lines before, 20 after).

## Files changed

`git diff --numstat c1097f33d5115eac2f975f250811677de690a41c -- .` (product paths; the three
`factory/runs/…` lines are the orchestrator's own task/plan/orchestrator records):

```
14	0	src/ops.zig
183	0	src/ops/delta_net_gates.zig
165	0	src/ops/l2_norm.zig
181	0	src/ops/norm_gated.zig
156	0	src/ops/ple_gate.zig
1	0	tests/equivalent_mutants.jsonl
```

Measured against the commit that applied the appendices (`93ae17c`), what this round changed of
them:

```
14	0	src/ops.zig
128	31	src/ops/delta_net_gates.zig
11	16	src/ops/l2_norm.zig
15	14	src/ops/norm_gated.zig
109	31	src/ops/ple_gate.zig
```

Per file:

- `src/ops.zig` — the four `@import`s, the five re-exports (`beta_gate` and `decay_gate` share one
  module) and the four `_ = @import(...)` registration lines.
- `src/ops/l2_norm.zig` — plan code and tests as applied; three citations corrected, two test
  comments rewritten (Deviation 4), two `comptime { assert(...) }` fixture blocks removed
  (Deviation 5), one header sentence rewritten (Deviation 6).
- `src/ops/norm_gated.zig` — plan code and tests as applied; eight citations corrected, three
  decimals corrected.
- `src/ops/delta_net_gates.zig` — the appendix's product code, with the three statements in
  `decay_gate` replaced (Deviation 3); the 11-line test section §7 items 12–17 names; nine
  citations and four comment claims corrected.
- `src/ops/ple_gate.zig` — the appendix's product code and asserts unchanged; the test section
  §7 items 18–22 names; eleven citations and four comment claims corrected.

## Deviations from the plan

1. **Appendix E's fence omits the four registration lines; I added them.** Its `test { … }` block
   ends at `_ = @import("ops/ple_rows.zig");`. `fitness/analyzer/src/reach.zig:10` defines the gate
   as "`unregistered`: files under `src/<area>/` that `src/<area>.zig` does not import inside a"
   test block, so §6 step 6's "no `_ = &fn` anchor is needed because `src/ops.zig` re-exports all
   four" is true for compiling the product code and false for `registered-files`. With the four
   lines, `unregistered_files 0` (table above).
2. **`decay_gate`'s three plan statements replaced.** The applied body read
   `const biased: f32 = alpha[0] + dt_bias[0];`, `assert(std.math.isFinite(biased));` and
   `assert(out[0] == softplus(alpha[0] + dt_bias[0]) * a[0]); // the first gate is the node chain`.
   The first two assert one element of slices whose length nothing guards, so an empty input
   panics on `alpha[0]` before any of them; the third restates the loop's own body a few lines
   below it. Now: `assert(alpha.len > 0); // an empty tensor leaves the step with no decay factor
   to read`, and the chain is pinned by the fixtures (`0xC120_0030`, `0x383E_7EE4`, …). Tests 12–17
   kill a swapped or dropped operation; the mutation pass planted nothing on the removed lines.
3. **Comment claims the reference does not hold at the line cited** — each fixed to the line that
   says it, from `grep -n`/`awk` on
   `/home/erik/Documents/gits/Strata/third_party/llama.cpp`. `delta_net_gates.zig`:
   - `build_attn_linear_prepend_edges` (`:878-918`) — that name is not in the file; the producing
     function is `build_layer_attn_linear`, cited as `:861`.
   - "the graph's comment there reads `// Beta: direct projection -> sigmoid`" (`:888`) — `:888` is
     `beta = ggml_sigmoid(ctx0, beta);`; the sentence is gone and the node itself is cited.
   - "`// -A_log.exp() * softplus(alpha + dt_bias)`" on `:899` and "`ssm_a` is that `exp()` already
     evaluated (`:823-826`)" — `:898` holds `// -A_log.exp() * softplus`, `:899` the `ggml_mul`;
     `ssm_a` is created at `:234` (`create_tensor_1d(ctx, "ssm_a", h, TENSOR_DTYPE_F32, true)`) and
     `ssm_dt` at `:233`, both one value per value head.
   - "`ggml_add` writes `dst[i] = t0[i] + t1[i]` (`ggml/src/ggml-cpu/ops.cpp:5503` …)" — `:5503` is
     `case GGML_OP_ADD:` and `:5507` a `GGML_CASE_MAP_TENSOR`; the arithmetic is `op_add`
     (`ggml/src/ggml-cpu/binary-ops.cpp:9-11`), entered for all-f32 tensors by
     `ggml_compute_forward_add_non_quantized` at `:140-142`.
   - "applied to a whole tensor by the unary template at `:333`" (softplus) — `unary-ops.cpp:333` is
     a `};` inside `unary_op<op_neg>`; `ggml_compute_forward_softplus` is at `:305` and calls
     `unary_op<op_softplus>` at `:306`.
   - "`ggml_scale` writes `y[i] = x[i]*v` … out of the broadcast tensor `A_log`
     (`ggml_vec_scale_f32` … `vec.h:703`, and ggml's comment at `ops.cpp:5717`)" — the gate is a
     `ggml_mul` of `:899` with `ssm_a`, not a `ggml_scale` of `A_log`, and `ops.cpp:5717` prints
     `static void ggml_compute_forward_soft_max_ext_back_f32(`. Now `op_mul`
     (binary-ops.cpp:17-19).
   - "Sigmoid, not `silu`: that is the difference this layer records … (`src/models/qwen4exp.cpp:479`)"
     — `:479` is the `gate` parameter of `build_norm_gated`; that comment is at `:481` and is about
     the norm's output gate, not `beta`. Rewritten to the `beta` node.
   
   `norm_gated.zig`: `build_norm_gated` range `:476-484` → `:476-485` (`:484` is blank, `:485` is
   the `ggml_mul` the sentence names); sigmoid-not-silu `:479` → `:481`; `build_norm`
   `src/llama-graph.cpp:1590` → `:1591`; the weight multiply `:1602` → `:1605`
   (`ggml_mul(ggml_mul(cur, scale), weights)`); the final `ggml_mul(normalized, gated)`
   `src/models/qwen4exp.cpp:483` → `:485`; the three node cites in the `norm_gated` doc and the two
   in the body/test comment moved to `:482`, `:483`, `:485`.
   
   `l2_norm.zig`: three `src/models/qwen4exp.cpp:955` → `:954`, because `:955` is blank —
   
```
954:     const float eps_norm = hparams.f_norm_rms_eps;
955: 
956:     q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
```
   
   and the two recorded calls are `:956-957`.
   
   `ple_gate.zig`: `op_abs` "unary-ops.cpp:79" → `:3-5` (`return fabsf(x);`); `op_sqrt`
   "unary-ops.cpp:77" → `:51-53` (`return sqrtf(x);`); clamp "`ops.cpp:5849`, the f32 case of the
   `GGML_OP_CLAMP` map at :5841" → the assignment `dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);`
   is at `:5852` inside `ggml_compute_forward_clamp_f32` (`:5821`), whose dispatch is `:5903`. The
   sign sentence named three symbols this checkout does not have — `ggml_compute_forward_sign_f32`,
   `op_sign` (`grep -c` over `ops.cpp` and `unary-ops.cpp` prints `0` for both) and `ggml_sign`
   (`grep -c` in `qwen4exp.cpp` prints `0`) — and gave `vec.h:896` the form `(x > 0.0f) -
   (x < 0.0f)`; `vec.h:896` is `ggml_vec_sgn_f32` and `:899` is `GGML_OP_SIGMOID`, not a sign form.
   Now `ggml_sgn` at `qwen4exp.cpp:1231` and `op_sgn` (`unary-ops.cpp:7-9`, the three-way
   ternary). The score tensor "the graph builds at `:1225-1229`" → `:1227-1228` (`:1225` and
   `:1229` are blank); "one element per `(shift, short term)` row of `build_ple`'s `product` (the
   `num_shifts * short_length` of `:1178`)" → those names are not in the function and `:1178` is
   blank; the element space is what `ggml_sum_rows` of `:1227` leaves over the key/query reshaped
   at `:1219`. The assert comment "`the multiply at qwen4exp.cpp:1234`" → `:1238`
   (`ggml_tensor * gated = ggml_mul(ctx0, v3, gate);`).
4. **Two §7 decimals corrected in the comments** (the pins themselves are §7's): item 12's
   `-10.693147` → `-10.693148` (the probe prints `-10.6931477` for `-(log(1+exp(0)) + 10)`), and
   item 17's "a softplus gate would answer 0.6931472 (0x3F31_7218) for beta 0" kept its substance
   but the comment names the third element instead, `1000.0` (`0x447A_0000`), because the guarded
   softplus returns its input above 20; either pattern differs from the pinned `0x3F80_0000`, so
   the swap is killed. In `norm_gated.zig`: `sigmoid(-20)` `2.0611536e-09` → `2.0611537e-09`, and
   the swapped-slices answer `19.05148100` → `19.0514812` (`0x4198_696F`); §8's `19.05148100` is
   the same claim. In `ple_gate.zig`: `sigmoid(9)` "0x3F7FF0A3" → `0x3F7F_F7EA`, from the probe
   (`sigmoid(9) 3f7ff7ea`).
5. **Two `comptime { assert(...) }` fixture blocks removed** (l2_norm tests 1 and 2:
   `assert(3 * 3 + 4 * 4 == 25)`, `assert(1*1 + 2*2 + 3*3 + 4*4 == 30)`). They compare literals the
   test itself typed a few lines below, so no edit to the code above can make them fire; the fact
   they carry stays in the comment ("the hand sum of squares is 25", "the sum of squares,
   hand-computed") and the pinned bit patterns do the judging. `assert_density` stays above the
   gate (2.0358).
6. **Two l2_norm comment claims rewritten** because they are false as written. "fusing [the two
   multiplies] moves the last bit of the values the fixtures below pin": `models.h:17`
   (`ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))`) scales the norm's already-scaled
   tensor, so the two scalars are never in one product; the sentence now says that. The wrong-count
   comment said "the last element answers 0x3F2D_166C, 0.6776"; with the sum 30 divided by 5 the
   mean is 6, the scale 0.4, and the element the loop ends on — `x[3] = 4`, not `x[1] = 2` — answers
   `0.8` (`0x3F4C_CCCC`), while the row pins `0x3FE4_F92E`:
   
```
mean 6.0 scale 0.40000001 out 0x4080_0000 0x40A0_0000 0x40C0_0000 0x40C0_0000
```
   
   (the four `ggml_rms_norm`-only outputs are 2, 2.828427, 3.4641016, 4.0; the wrong-count answer
   for `out[3]` printed `0x3FE4_F92E` in the same probe run). §8's `0x3F2D_166C` is the same claim.
   In the same file, test 3's "one multiplied by n instead would answer 1/sqrt(5) * 0.5 with the row
   scale misplaced" now names that third value: `1/sqrt(1 + 4) * 0.5 = 0.2236068` (`0x3E64_F92E`),
   measured.
7. **`tests/equivalent_mutants.jsonl` gains one line** (the appended softplus claim). §8's "no test
   file, golden file or `build.zig` line changes" holds; the contract puts an equivalent-mutant
   claim in that file, and §6 step 10 orders the `cat >>`.

## Feedback addressed

Round 1 — no feedback file.

## Fitness

All gates pass, and the mutation pass leaves 0 survivors with 1 claimed equivalent:

- `zig build` → 0; `zig build test` → 0; `zig fmt --check` on the five files → prints nothing.
- `fitness/run.sh . "$TMPDIR/fitness"` → "### Fitness: all gates pass" (table above; full table at
  `$TMPDIR/fitness/fitness.md`). `tests` 523 (previous 501), `line_length_max` 100, `fn_lines_max`
  66, `assert_density` 2.0358, `usize_count` 0, `vacuous_asserts` 0, `history_refs` 0,
  `unregistered_files` 0, `unreferenced_files` 0, `citations_bad` 9 (unchanged).
- `MUTATION_BUDGET_S=600 timeout 780 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
  c1097f33d5115eac2f975f250811677de690a41c` → 35 of 36 killed, 8 invalid, then after the claim: "No
  mutant survived."
- `fitness/citations.sh . /home/erik/Documents/gits/Strata` → `citations 651 bad 9 unresolved 4`,
  the 9 all in files this task does not touch.

## Concerns

- **`src/ops.zig` is now the only anchor of the four files' reach.** `l2_norm`, `norm_gated`,
  `beta_gate`, `decay_gate` and `ple_gate` have no caller in the product yet; their product code
  compiles through the re-exports and their tests through the registration block, so the next task
  that wires them into a layer should drop the re-export comments' framing ("the glue of the
  layer") only once it calls them by path.
- **No golden fixture backs these five ops.** Every expected pattern was measured by calling the
  function in this tree, and `@exp`/`@log`/`@sqrt` are not ggml's `expf`/`logf`/`sqrtf`: the three
  file headers say so. A golden of this layer, if one is ever recorded, may move pins — most
  likely in the two softplus fixtures, where the logarithm branch decides the last bits.
- **The `softplus_linear_min` boundary stays ungated by any test**, by arithmetic rather than by
  omission: the guard and the logarithm agree at every `x >= 20` in f32. The claim's reason carries
  the sweep; if the evaluator wants the constant pinned independently, `0x4198_0000` at 19 already
  sits one step below it.
- **The `decay_gate` empty-input guard is asserted, not answered.** `assert(alpha.len > 0)` panics
  on an empty slice instead of returning; nothing in the tree can hand it one today. If the caller
  that lays out the per-head repetition is ever built to pass a zero-length slice, that assert
  becomes a `return;` and the test that pins it comes with it.
- `ple_magnitude_min` is read only by `ple_gate`'s clamp, and `l2_norm_epsilon` is public and read
  by no other file; both are exported so a caller that records the op can name the constant it has
  to pass. If the next task passes its own epsilon instead, `l2_norm_epsilon` is the line to delete.
