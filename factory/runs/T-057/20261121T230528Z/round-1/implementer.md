# T-057 implementer report — round 1

Plan applied: sections C.0, C.1, C.2, C.3, plus `src/ops/swiglu.zig` from §4.1/§4.2. The plan's
section bodies came out of the planner's context compaction, so its step text was reconstructed from
the patch blocks, §4 and §7; every reconstructed claim that turned out false is listed under
Deviations.

## Summary

`pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void` now exists in
`src/ops/swiglu.zig`, shaped exactly like `src/ops/rms_norm.zig`: one flat loop, the three slices
as arguments, no allocation, no SIMD, the lengths refused by two `assert`s, and the element
expression in ggml's order — silu first, the up value multiplied in after:

```zig
out[index] = (gate_value / (1.0 + @exp(-gate_value))) * up_value;
```

`zig build test` reads it through `tests/golden/ops_test.zig`, which walks **every** case of
`tests/golden/ops/swiglu.bin` with the existing `sample.Cases` walk (one case today, empty-file and
unknown-kind refusals already covered by the shared harness) and compares each output element
against the golden's f32 by ulp distance. The pinned bound is `swiglu_ulp_max: u32 = 4`, and the
measured difference on the case is worst **3 ulps at element 585**, with **12 of 640** elements
differing at all — so the bound leaves one ulp of room. The bound is put on both sides of itself by
`assert(within_ulp_bound(4))` / `assert(!within_ulp_bound(5))`, and an `expectEqual(2, …)` case in
`ulp_difference` failed while the constants were placeholders, as §6.1 requires.

Nothing outside §12's allowed set was touched: no README, generator or golden byte changed, no
`src/ops/matvec.zig`, no `tests/equivalent_mutants.jsonl`, no `build.zig`.

## Files changed

| file | change |
| --- | --- |
| `src/ops/swiglu.zig` | new, 88 lines, untracked. `swiglu` plus 5 unit tests (large positive gate → `gate * up` bit for bit; large negative gate → signed zero with the sign of `up`, and `-1000.0` exactly `-0.0`, and a moderate `-20.0` inside 1 ulp of `@as(f32, 2.0611537e-09) * up`; `gate = 0` → exactly `0.0` and `-0.0` for `up = ±3`; `gate = ±1` → exactly `-0.26894142` and `-1.3130351` for `up = 7`; empty row legal). 2 asserts. |
| `src/ops.zig` | +3 lines, 0 deleted (matches §8's predicted `3 0 src/ops.zig`): the `@import("ops/swiglu.zig")`, the `pub const swiglu` re-export, and `_ = @import("ops/swiglu.zig");` in the existing test block (C.0 — one line per module, no comment added). |
| `tests/golden/ops_test.zig` | +151 / −4, final 833 lines (matches §8's predicted `151 4`). C.1 doc comment (SwiGLU now compared, within a per-element ulp bound); C.2 `const swiglu = @import("ops").swiglu;`; C.3 appended section: `swiglu_ulp_max`, `ulp_order`, `ulp_difference`, `within_ulp_bound`, `UlpReport`, `worst_ulp_difference` (with the on-failure print of the worst element's index, its difference and both bit patterns) and the two tests §7.6/§7.8 name. |

Unchanged and verified unchanged: `git diff --numstat 0575aa5` lists only those two tracked files
(plus the run's own `task.md`/`plan.md`/`orchestrator.md`); `tests/golden/ops/README.md` is
byte-identical to `0575aa5`.

## Deviations from the plan

1. **§5 step A and line 34 name a README sentence that does not exist.** Step A says to update the
   sentence in `tests/golden/ops/README.md`'s "What goes in each file" that "still describes SwiGLU
   as pending — it says 'The SwiGLU case is not yet generated'". It is not in the file at the task
   base, and the README's case row already matches the file and names the call, which is what the
   task's acceptance asks for:
   ```
   $ grep -n "not yet generated\|pending" tests/golden/ops/README.md ; echo "rc=$?"
   rc=1
   $ git show 0575aa5:tests/golden/ops/README.md | grep -c "Open items"
   0
   $ git diff --stat 0575aa5 -- tests/golden/ops/README.md      # empty
   ```
   The row the file carries today:
   `| swiglu.bin | swiglu | `written here, not read from the model` | [0, 640) | `640` | `1` | `f32` | `ggml_swiglu_split` |`.
   Step A is therefore a no-op and the README is untouched.
2. **§4.1 line 1 and §6 C.2 line 542 dictate the same sentence twice, in two different wraps.**
   Line 1 ends "the gated linear unit a feed-forward" and C.2's continuation is
   "//! block applies to its activations, and the second reference op of the forward pass. The two
   operands"; concatenated they read "a feed-forward block applies to its activations". §4.1 line 1
   alone ("…one element at a time, the gated linear unit a feed-forward") plus that continuation is
   the reading I kept: line 2 is now
   `//! applies to its activations, and the second reference op of the forward pass. The two operands`,
   i.e. "the gated linear unit a feed-forward applies to its activations" — the sense the golden
   README and the task use for the op (`SwiGLU: silu(a) * b`: the gate is *not* multiplied by
   itself, so "a feed-forward block applies" would attribute the multiplication to a block). §7.11's
   grep pattern (`the second reference op of the forward pass`) still hits.
3. **One clause of §4.1 line 5 was duplicated and is stated once.** Line 5 ends "it is
   `src/model/` that decides which half is gated and which gates" and C.2's next line repeats it as
   "which activations the gate half and the up half are"; the second form was kept.
4. **Two ggml line citations in §4.1 are off by one, and the account of which `exp` made the golden
   is wrong for this case.** Corrected in the file's doc comment:
   ```
   $ grep -n "ggml_silu_f32\b" ggml/src/ggml-cpu/vec.h
   1046:inline static float ggml_silu_f32(float x) {      # §4.1 said 1045 for the function
   $ sed -n '1047p' …/vec.h
       return x/(1.0f + expf(-x));                        # §4.1 cited 1046 for the expression
   ```
   §4.1's last paragraph said the golden is "an exact-`expf` case wherever ggml's scalar tail runs",
   and C.3's bound comment called it "the C `expf` of the ggml build README records". For this case
   the scalar tail never runs, so the whole golden comes from the SSE2 polynomial:
   `ggml_compute_forward_swiglu_f32` calls `ggml_vec_swiglu_f32(nc, …)` with `nc = src0->ne[0]` =
   640 (`ops.cpp:3224`), and `vec.cpp:428` is `for (; i + 3 < n; i += 4) {`, which covers all 640
   elements. Both comments now name `ggml_v_expf` (`vec.h:1278`) instead of `expf`, and the
   sentence about the build now rests on this machine's compiler macros rather than on
   `tests/golden/gen/run.sh` — that script's `-mcpu=baseline` is rejected by the installed zig
   (`error: invalid target cpu string: 'baseline' (not one of 'generic', 'x86_64v2', …)`), so it
   cannot be the build that produced the bytes as they stand:
   ```
   $ printf '\n' | zig c++ -E -dM - | grep -E "__AVX|__SSE"
   #define __SSE2_MATH__ 1
   #define __SSE2__ 1
   #define __SSE_MATH__ 1
   #define __SSE__ 1
   ```
   (no `__AVX*`, no `__F16C` → the `__SSE2__` branch of `ggml_vec_swiglu_f32` is the one compiled).
5. **§7.6's comment number was wrong; the measured one replaced it.** It read "the two ends of the
   f32 range are 4.2 billion steps apart"; the actual distance is 4 278 190 079, and the comment now
   states that number:
   ```
   bits max 7f7fffff key 2139095039
   bits min ff7fffff key -2139095040
   apart 4278190079
   ```
6. **Two predicted numbers moved by one.** §8 predicts `loc 13721` and an 87-line op file; the final
   tree is `loc 13722` and 88 lines — one extra doc line from items 2–4. Both are tracked, not gated;
   `assert_density` came out exactly as predicted (2.1140939597315436) and `line_length_max` stayed
   at 100 on the pre-existing lines only (`awk 'length > 98'` reports nothing in `src/ops/swiglu.zig`
   and, in `ops_test.zig`, only the six lines the base already had).
7. **§4.1 and §4.2 give different loop heads** (`for (gate, 0..)` reading `up[index]` versus
   `for (gate, up, 0..) |gate_value, up_value, index|`). The §4.2 form was used, which is also what
   §7.5 needs: the two operand/statement mutants on that line are exactly the ones that make
   `up_value`/`index` unused captures.

## Fitness

`zig build`, `zig build test` (exit 0, and `grep -c "swiglu output\[" …` = 0, so the ulp failure
print stayed silent), `zig fmt --check src tests build.zig` (exit 0) and the fitness runner:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1140939597315436 | >= 2 | 2.136986301369863 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 264 | no_decrease - | 257 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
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
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 662 | track - | 638 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| size | loc | 13722 | track - | 13483 | no | pass |

### Mutation: 4 of 4 mutants killed (lines changed since `0575aa5f4233`)

2 did not compile and count for nothing; 3 s.

No mutant survived.
```

Command run for the mutation pass, exactly as the prompt shows (a second, identical pass in the
same run directory, not a whole-tree sweep):

```
FITNESS_MUTATION_BASE=0575aa5f4233ead678eccd1954320991716c94f7 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
```

`fitness.json`'s mutation block:
`{"base":"0575aa5f4233ead678eccd1954320991716c94f7","mutants_generated":6,"mutants_planted":4,"mutants_killed":4,"mutants_survived":0,"mutants_invalid":2,"mutants_equivalent":0,"survivors":[]}`.

No equivalent mutant was claimed: every changeable line of the new op has an input that changes the
result, and the bound constant has an input on each side of itself. What each mutant was, and what
killed it (same probe in a copy of the tree under `$TMPDIR`, `zig build test` each time, which is
how the two "did not compile" cases were identified):

```
== mutant 1 op=arithmetic line=43 (gate_value * (1.0 + @exp(-gate_value)) * up_value) status=1 killed_by=test
error: 'ops.swiglu.test.a large negative gate gives a signed zero, and a moderate one a tiny negative' failed:
== mutant 2 op=arithmetic line=43 (gate_value / (1.0 - @exp(-gate_value)) * up_value) status=1 killed_by=test
error: 'ops.swiglu.test.a large negative gate gives a signed zero, and a moderate one a tiny negative' failed:
== mutant 3 op=arithmetic line=43 (… / up_value) status=1 killed_by=test
error: 'ops.swiglu.test.a large positive gate makes silu the identity, so the up value is scaled by the gate' failed:
== mutant 4 op=operand line=43 (the `* up_value` term deleted) status=1 killed_by=compilation
src/ops/swiglu.zig:42:38: error: unused capture
== mutant 5 op=statement-delete line=43 status=1 killed_by=compilation
src/ops/swiglu.zig:42:48: error: unused capture
```

and the one mutant on the changed lines of `tests/golden/ops_test.zig`, the limit on the bound
(`const swiglu_ulp_max: u32 = 5;`), killed by §7.6's two asserts:

```
$ sed -i 's/^const swiglu_ulp_max: u32 = 4;/… = 5;/' tests/golden/ops_test.zig   # copy under $TMPDIR
$ zig build test
exit 1
error: 'ops_test.test.the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them' terminated with signal ABRT
```

The ulp machinery's own readings were checked by lowering the bound to 2 in that same copy, so the
failure print ran on the real case instead of the plan's word for it:

```
$ sed -i 's/^const swiglu_ulp_max: u32 = 4;/const swiglu_ulp_max: u32 = 2;/' tests/golden/ops_test.zig
$ zig build test        # exit 1
       swiglu output[585] is 2fb6258c, 3 ulps from the golden 2fb6258f
```

so the numbers in the two comments about the case — worst element 585, 3 ulps — are the case's, and
`assert(within_ulp_bound(report.worst_ulp))` / `expectEqual(@as(u32, 3), report.worst_ulp)` /
`expectEqual(@as(u32, 12), report.differing_elements)` hold at the shipped bound of 4.

## Concerns

- **The length mismatch is refused by a panic, so no test observes the refusal.** Zig gives no way
  to catch a failed `assert`, and `src/ops/rms_norm.zig:35` carries the same pair untested; a
  release build skips both. The test that calls `swiglu` with unequal lengths would abort the suite.
  If the humans want that refusal *pinned*, it has to become a documented error, which is the one
  thing §3.1 explicitly rules out for this task.
- **The tolerance depends on `@exp` staying within 3 ulps of ggml's `ggml_v_expf`.** The case sits
  one ulp under the bound; a Zig release that changes `@exp`'s accuracy could push it over, and then
  §4.3's fallback (port the polynomial from `ggml-cpu/vec.h:1278`) is the fix, after which the
  comparison should become bit-exact like RMSNorm's.
- **Nothing in the product calls `swiglu` yet.** It is registered through `src/ops.zig` (re-export
  plus the `_ = @import("ops/swiglu.zig")` that makes `registered-files` and the tests run), and the
  only call sites are the five unit tests and the golden walk. The first product caller is the
  feed-forward glue the task puts out of scope; `referenced-files` and `registered-files` both
  reported 0.
- **The golden walk pins the file's shape, not its contents.** Case kind, element counts and section
  sizes all come from the case header, and the walk is asserted to consume exactly
  `swiglu_cases.len` cases and end at `file.file_bytes`; what the one case holds (seeded values,
  640 elements) is pinned only by the README's case row, as §2.5 decided.
- `tests/golden/ops/README.md` line 3 still says the golden outputs are what "the ops of M2, which
  will live in `src/ops/`, are measured against". That future tense was already stale before this
  task (`rms_norm.zig` landed in T-024) and the plan does not ask for it, so it was left alone.
