# T-131 round 1 — implementer

## Summary

`src/ops/exp.zig` was already committed by the orchestrator (Appendix A, 190 lines). This round
did the rest of §6: registered it in `src/ops.zig`, switched the six sites whose recorded
reference path calls scalar `expf`, left the five whose recorded path is the `ggml_v_expf`
polynomial on `@exp`, re-measured every pinned constant the switch moves in the three golden
test files, and claimed one equivalence for three mutants that no input can separate.

Commands run at the end, all green:

```
zig fmt --check src build.zig                       FMT=0
zig build test                                      TEST=0
fitness/run.sh . "$TMPDIR/fitness_final"            FITNESS_EXIT=0 — "### Fitness: all gates pass"
mutate.sh . "$TMPDIR/mutation_final" 7ff270e...     ### Mutation: 38 of 41 mutants killed
                                                      (lines changed since `7ff270ed61c8`)
                                                      3 did not compile and count for nothing; 213 s.
                                                      No mutant survived.
```

The fitness table (all rows `pass`, `### Fitness: all gates pass`):

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | - | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02416918429003 | >= 2 | 2.0304878048780486 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 564 | no_decrease - | 559 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.310 | <= 0.315 | 0.310 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | - | no | pass |
| fuzz-coverage | fuzz_edges | 899 | track - | 844 | no | pass |

Shipping modes, built in a `$TMPDIR/rel` copy (`zig build -Doptimize=$mode --prefix …`):
`ReleaseSafe exit=0 app`, `ReleaseSmall exit=0 app`.

### Switched to `expf` (§6 step 5)

`src/ops/hyper.zig` `sigmoid`; `src/ops/norm_gated.zig` `sigmoid`; `src/ops/ple_gate.zig`
`sigmoid`; `src/ops/delta_net_gates.zig` `sigmoid` and the `softplus` logarithm branch;
`src/ops/attention.zig` the attention-gate sigmoid; `src/ops/delta_net.zig` the decay. Each file
gets `const expf = @import("exp.zig").expf;` as Appendices B–G dictate. The reference path for
all of these is scalar `expf`, measured in the checkout:
`ggml_vec_sigmoid_f32` is `1.f / (1.f + expf(-x[i]))` and `ggml_vec_exp_f32` is `expf(x[i])` in
ggml-cpu/vec.h, and `op_sigmoid` is `1.f / (1.f + expf(-x))` in ggml-cpu/unary-ops.cpp.

### Left on `@exp` — the §6 step 10 verdict list for every remaining `@exp`

```
src/ops/attention.zig:99   softmax exponential — ggml_vec_soft_max_f32 answers with ggml_v_expf
src/ops/attention.zig:212  test assert that the softmax's own overflow ends at +inf
src/ops/router.zig:47..58  softmax of the router logits — same SIMD polynomial path
src/ops/hyper.zig:10 / :40 silu — ggml_vec_silu_f32 of ggml-cpu/vec.cpp, SIMD `ggml_v_silu`
src/ops/swiglu.zig:29      silu — tests/golden/ops/README.md records "all 640 words of swiglu.bin
                           come from the `__m128` `ggml_v_expf`"
tests/golden/hc_mix_test.zig:250, :421   silu derivations, same recorded path
tests/golden/swiglu_test.zig:25          comment about that silu, still true
tests/golden/gdn_step_test.zig:336       a range check on the gate's factor, no bits compared
tests/golden/dense_attn_test.zig:256     softmax derivation, matching attention.zig:99
```

### Pinned constants re-measured (§6 steps 6 and 8), old → new, each read off a failing
`expectEqual` or the file's own printed line

`tests/golden/dense_attn_test.zig`: `dense_attn_ulp_max 3_985 → 3_984`,
`shifted_gate_worst_ulp 97_125_661 → 97_125_662`, `case_worst_ulp {3, 3_760, 3_985} →
{0, 3_760, 3_984}`, `case_worst_index {240, 4_814, 3_179} → {0, 4_814, 3_179}`,
`case_exact_values {5_910, 3_653, 4_115} → {6_144, 3_786, 4_248}`,
`padded_differing_values 5_127 → 5_099`. Case 0 is now bit for bit: its worst is 0 ulps, so
`case_worst_index[0]` is 0 (no element differs) and every one of its 6 144 values matches.
`dense_attn_gate_ulp_max` stays `3_760`, and the three `assert(x > bound)` companions still hold
against the new bound.

`tests/golden/hc_mix_test.zig`: `measured_combine_ulp 8_192 → 0`,
`divided_first_differing → {2_434, 2_487}`, `hyper_measured_ulp → {{0, 2, 0, 0}, {0, 2, 0, 0}}`,
`hyper_worst_index → {{0, 8, 0, 0}, {0, 27, 0, 0}}`, `hyper_differing → {{0, 90, 0, 0}, {0, 87,
0, 0}}`, and the file's `sigmoid` helper now calls `ops.expf`. `silu_step_differing` stays 320
and `combine_weight_differing` stays 10 240: both stages keep `@exp`. The zero rows are the
stages whose only `exp` is a sigmoid — they now reproduce the recorded bytes exactly, and each is
pinned by `expectEqual(0, report.differing_elements)`, so a sigmoid that drifts fails.

`tests/golden/gdn_step_test.zig`: derivation `@exp(aux_at(...))` → `ops.expf(aux_at(...))`, and
with it `gdn_ulp_max 4_096 → 1_152` (a tightening, never a widening), `measured_ulp → {8, 1_152}`,
`measured_index → {202, 2}`, `measured_differing → {645, 10_508}`. The file prints them itself:
`gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202` and
`case 1: 10508 of 99072 elements differ, worst 1152 ulps at 2`.

### §6 step 7: both decays, both measured

In a `$TMPDIR/variant` copy holding this round's tests with `src/ops/delta_net.zig` restored to
the task base (f64 `@exp` narrowed once), `zig build test` exited 0 and printed the same two
lines as the kept version — `worst 8 ulps at 202` and `worst 1152 ulps at 2` — and the recorded
state still reproduced bit for bit. With the Appendix E decay (`expf`) the same run prints the
same pair. So the "smaller measured worst" the step asks for does not exist here: the two are
equal, and the choice went to the reference's width, `expf`, as the step's tie allows.

### Mutation

`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 820 /home/erik/factory/fitness/mutate.sh . …
7ff270ed61c8622c74902f4135bc4cadf83ff4cb` → `38 of 41 mutants killed`, 3 invalid,
**No mutant survived**, after one claimed equivalence covering the three
`src/ops/exp.zig:64/:74/:98` `statement-delete` of `@setFloatMode(.strict);`.

The claim is measured, not argued. `objdump -d` of the two versions of `expf` in the Debug build
the mutant runs in is 30 instructions long either way and differs only in the module prefix
printed on its own symbol names, with no fused-multiply-add instruction in either. A scratch probe
under `$TMPDIR/probe` imports both versions side by side and compares them value by value,
printing `mismatches 0`: 469,762,065 inputs (every f32 with a biased exponent 110–136 in both
signs, every subnormal, and the clamp and overflow edges) in ReleaseSafe and in ReleaseFast;
201,326,609 of the same sweep narrowed to exponents 120–130 in Debug; 15,173,134 stride-251 inputs
over exponents 1–109 and 137–254. On an FMA-capable target (`-mcpu=x86_64_v3`) a probe of
`a*b+c*d` printed the same bits unpragmatized, `.strict` and `.optimized`, and `objdump` found no
`vfmadd` — so this Zig does not contract that pair either.

## Files changed

`git diff --numstat 7ff270ed61c8622c74902f4135bc4cadf83ff4cb -- src tests`:

```
3	0	src/ops.zig
2	1	src/ops/attention.zig
4	3	src/ops/delta_net.zig
10	8	src/ops/delta_net_gates.zig
190	0	src/ops/exp.zig          (Appendix A, committed by the orchestrator; this round changed 1 line of it — see Deviations)
11	8	src/ops/hyper.zig
6	5	src/ops/norm_gated.zig
5	3	src/ops/ple_gate.zig
1	0	tests/equivalent_mutants.jsonl
11	10	tests/golden/dense_attn_test.zig
5	5	tests/golden/gdn_step_test.zig
10	10	tests/golden/hc_mix_test.zig
```

`src/ops/rope.zig` is untouched; `src/ops/exp.zig` differs from `HEAD` by one comment line; the
three golden files are the only test changes. Nothing under `tests/golden/gen/`, any `.bin`, or
`tests/golden/ops/README.md` changed — the `golden-regen` gate passes and
`git status --short tests/golden/` lists only the three `_test.zig` files. The README describes
the reference's own calls (`expf`, `ggml_v_expf`), which the product now matches, so no line of
it went false.

## Deviations from the plan

1. **§5's pragma sweep has nothing to remove.** §5 walks `@setFloatMode(.strict)` in the ops
   files; at this task base the pragma exists only in `src/ops/exp.zig`, the Appendix A file the
   orchestrator committed. `git grep -n "setFloatMode" HEAD -- 'src/ops/*.zig'` prints
   `HEAD:src/ops/exp.zig:64`, `:74`, `:98` and nothing else, and
   `grep -rn "@setFloatMode" src/ops | grep -v "src/ops/exp.zig"` exits 1 with no output. §7's
   check that only `exp.zig` carries one therefore passes with no edit; `rope.zig`,
   `hyper.zig:99`, `norm_gated.zig:66`, `delta_net_gates.zig:74/111`, `ple_gate.zig:61`,
   `delta_net.zig:239` and `attention.zig:308` hold no pragma and no `--no-fma` comment
   (`grep -rn "no-fma\|unwind" src/` hits only `src/gguf/cursor.zig`, about parser state).
2. **One Appendix A comment line reworded.** Line 15 read
   `/// Table bits of the \`exp2f_data\` table: 2^5 entries of 2^(k/32).`; the backticked
   `exp2f_data` names nothing in this project or in the Strata checkout
   (`grep -rn "exp2f_data" /home/erik/Documents/gits/Strata | wc -l` → `0`), and the gate counts
   it: `fitness/symbols.sh` on a copy of `HEAD` prints `symbols 863 bad 2` with
   `src/ops/exp.zig:15	exp2f_data` beside the pre-existing `src/cli/inspect.zig:142
   dual_hidden_size`. It now reads `/// Table bits: 2^5 entries, from glibc's \`exp2f_data.c\`.`,
   and the worktree prints `symbols 866 bad 1` with only `dual_hidden_size`.
3. **Prose the appendices do not touch went false, so it was rewritten.** Appendices B–G change
   only the call lines and the `const expf` import, but the module headers of `hyper.zig`,
   `norm_gated.zig`, `ple_gate.zig`, `delta_net_gates.zig` and `delta_net.zig` each stated that
   Zig's `@exp` stands in for `expf` — false for the switched calls. `hyper.zig`'s header and
   `silu`'s doc comment now say which activation takes which exponential and why (the recorded
   `silu` is `ggml_vec_silu_f32`'s SIMD polynomial), and two `delta_net_gates.zig` test comments
   that named `@exp(100.0)` / `@exp(-100.0)` name `expf(100)` / `expf(-100)` instead. The
   `delta_net.zig` header lost its claim that the f64 narrowing is what agrees with the graph's
   `expf`, which the tie measurement above contradicts.
4. **§6 step 7's "keep the smaller measured worst" has no smaller side**; both decays measure
   `{8, 1152}` and both reproduce the recorded state bit for bit, so the choice went to `expf`
   (Appendix E) on the tie. Both counts are in the Summary as the step asks.
5. **No new tests.** §7's cases are Appendix A's five tests, which the orchestrator committed;
   this round added none because every behaviour it switched is pinned by the re-measured golden
   constants and by `src/ops.zig`'s test-block line. The `tests` metric moved 559 → 564 from
   Appendix A's five.

## Fitness

All gates pass (table above), `zig fmt --check` clean, `zig build test` exit 0 in Debug and in
the `tests-releasesafe` gate's ReleaseSafe, `ReleaseSafe` and `ReleaseSmall` product builds exit
0, mutation `38 of 41 killed` with no survivor.

## Concerns

- The dense-attention softmax stays on `@exp` per §1. `tests/golden/ops/README.md` records that
  case's row of 127 keys goes "four keys at a time through the `ggml_v_expf` polynomial" with the
  remainder in "scalar `expf`", so a majority — not all — of that row's exponentials come from
  the polynomial. If a later task switches the softmax, `dense_attn_test.zig:256` and all three
  `case_*` tables move again; the `3_984` bound here is measured with `@exp`.
- `gdn_ulp_max` tightened from `4_096` to `1_152`. That constant is the *derivation's* distance
  from the recorded bytes; the product's own state reproduces the record bit for bit, so the
  tightening is a property of `@log` and `expf` in the test, not a new tolerance.
- `expf`'s bit-for-bit equality with glibc's `expf` is Appendix A's own claim (12 pinned bit
  patterns plus the exhaustive one-and-a-half-ulp bound); this round did not re-run the C sweep of
  §6 step 2, so the `delta_net_gates.zig` header says its `expf` "stands in for" the reference's
  rather than claiming bits.
- The equivalence claim for the three `@setFloatMode(.strict);` deletions was measured against
  this repository's default target. A build that names an FMA-bearing target *and* a Zig that
  contracts would have to be re-measured before reusing the claim.
- `tests/golden/*_test.zig` were never compiled in `ReleaseFast` here: no build step does, and
  `gdn_step_test.zig`'s ReleaseFast compile is known to run past several hundred seconds. The
  ReleaseSafe compile of every test module is covered by the `tests-releasesafe` gate.
