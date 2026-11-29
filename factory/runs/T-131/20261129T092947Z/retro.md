# Retro T-131 — An `expf` that matches the reference bit for bit (20261129T092947Z)

## Outcome

Approved in 2 rounds from base `7ff270e`. Product: `src/ops/exp.zig` (194 lines, a bit-for-bit port of
glibc 2.44's `expf` from its musl sources), registered in `src/ops.zig`, six scalar `@exp` sites switched
to it across `src/ops/`, and 26 re-measured golden constants/tolerances in three `tests/golden/` files —
348 lines over 12 files. Every gate was green in both rounds (`41 mutants planted, 38 killed, 0 survived`),
and round 1 still went to REVISE on four items, none of them a gate failure. 15 433 s across the three
roles, one planner attempt, `plan_problems: 0`, `plan_files_applied: 1` of 8 appendices.

## What went well

- The planner measured the hard thing itself and pasted the command: a C sweep of all 4 294 967 296 f32
  inputs over four candidates in `$TMPDIR/exp`, with the discriminating candidate (`(float)exp((double)x)`,
  170 648 differing) beside the 0s. It also found, in its own §8, that `@exp` inside a `zig build test`
  binary is compiler-rt's musl `expf`: 2 196 of 4 194 305 sampled inputs differ from the port.
- Round 2 closed all four REVISE items in one pass, with the sweep re-run in `$TMPDIR`
  (`reference expf from /usr/lib/libm.so.6` from `dladdr`; `differing inputs = 0 of 4294967296;
  iterations = 4294967296`), three bit-pattern pins for the previously unpinned call sites, three
  `comptime` pins of the coefficient bits, and the corrected `exp2f_data.c` formula in the comment.
- The evaluator measured instead of reading: re-ran the sweep (1.9 s wall / 25 s CPU), proved the binding,
  showed the sweep is not vacuous by planting two mutations (220 102 557 and 2 239 796 897 differing),
  reverted each switched call site one at a time, and moved one hex digit of `poly_cubic`.
- The one equivalence claim (three `@setFloatMode(.strict);` deletions, `tests/equivalent_mutants.jsonl:27`)
  survived a fresh full-tree sweep in Debug and ReleaseFast with the plants applied.

## What went wrong

1. **Round 1 lost on an acceptance clause the implementer had disclosed as unmet.** `task.md:24` asks the
   report to paste the scratch program's count and the command that printed it; round 1's Concerns says
   "this round did not re-run the C sweep of §6 step 2" and rests the claim on "Appendix A's own claim".
   The gap was honest and still fatal. Why it felt optional: Appendix A's doc comment already asserts
   bit-for-bit equality, §6 step 3's own sweep is marked `Not run`, and every gate was green — so no part
   of the round's evidence chain demanded the number. The command costs 25 s of CPU.
2. **The harness the plan prescribed for that sweep is unsound, and §8 holds a false line from it.** In a
   Zig `-lc` executable `extern "c" fn expf` binds to `compiler_rt.exp.expf` — Zig's musl port, the same
   family the port is copied from — so §6 step 3 ("sweeps the same 2^32 inputs against `extern fn expf`")
   would have printed 0 for the wrong reason. §8's candidate D, "Zig `@exp` on f32 in a `-dyn` module that
   links `libm`: `0 of 4294967296`", is that same self-comparison, sitting two bullets under the plan's own
   "the same Appendix A function and `@exp` differ on 2 196 of the 4 194 305 inputs sampled". Two counts of
   one measurement, contradicting each other in one section, `plan_problems: 0`. The same §8 table lists
   `line-citations | base 15` where the gate metric is 100.
3. **The switch's point is out of the mutation tool's reach, and the green mutation row hid that.** No
   operator replaces a call with a builtin: reverting `expf(x)` to `@exp(x)` at `norm_gated.zig:54`,
   `ple_gate.zig:47` and `delta_net_gates.zig:52`/`:60` left all 564 tests passing. No operator touches a
   hex-float container-scope constant: `poly_cubic 0x1.c6af84b912394p-20 → 0x1.c6af86b912394p-20` changes
   exactly 2 of 4 294 967 296 inputs, so no test can see it. `limit` moves integer container-scope
   constants only. The pins that fixed both came from the evaluator's hand plants, not from a round.
4. **Seven of eight appendices never reached the tree and no checker saw it before the round.** Appendices
   B–H are ` ```diff ` fences that put context lines and `+const expf = @import("exp.zig").expf;` between
   `+++ b/path` and the first `@@`, which is not a patch: re-extracting them with the orchestrator's own
   awk and running `git apply --check --recount` against base `7ff270e` errors on all seven
   (`patch fragment without header` at each first `@@`), while Appendix A applies. That is
   `plan_files_applied: 1` against eight well-formed headings. It cost no round — `plan_apply` does list the
   unapplied files in the implementer prompt — but six call-site edits and `src/ops.zig` were re-derived by
   hand, and the implementer ran 6 364 s with 3 compactions for a 348-line diff.
5. **One false sentence reached the approved tree.** `tests/golden/hc_mix_test.zig:133-135` still says the
   `volatile` load keeps an optimized build from folding the derive, and that the pinned `measured_ulp`
   distances move with it. The evaluator deleted `volatile` and every pinned distance was identical in
   ReleaseSafe (`16`/`23`/`17 408`/`20 480` ulps, `7 680`/`8 740`/`2 434`/`2 487` differing) and in Debug;
   the claim was true of the `@exp` derivation the file held before this task and false of the shipped
   `ops.expf` one. That is T-114 round 1's shape — a kept base comment the change made false — now twice.
   `ReleaseFast` was `not run` (past the 840 s budget), so the follow-up must re-measure, not re-word.
6. **The report carried the other false line, not the tree:** "read from `ggml-cpu/vec.h`'s `GGML_exp_f32`"
   — no such symbol (it is `ggml_vec_exp_f32` / `ggml_v_expf`), and the three literals live in musl's
   `exp2f_data.c:33`. The existing "grep each symbol name in the reference checkout first" lesson (T-098)
   covers it; nothing shipped wrong.

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/agents/planner.md` | a ` ```diff ` appendix is applied with `git apply --check` in a base copy; every edit sits in a hunk that starts with `@@`, with T-131's 7-of-8 loss named | an appendix that never lands and is retyped by the implementer |
| `factory/agents/implementer.md` | an acceptance clause written to the report is met by the command it names — naming the gap in Concerns is not meeting it (T-131's 25 s sweep) — and an unsafe prescribed harness is fixed and run, not skipped | round 1's only round-losing item |
| `factory/lessons.md` (Zig 0.17) | `extern "c" fn expf` binds to compiler_rt's musl port, not libm: prove which object a sweep's reference symbol lives in (`dladdr`), or it compares a function with itself | a self-comparison reported as a bit-for-bit proof |
| `factory/lessons.md` (Tests that kill mutants) | no operator swaps one call for another or touches a float constant: reverting `expf(x)` to `@exp(x)` at 3 of 6 switched sites left 564 tests green | switched call sites and hex-float constants pinned by nothing but the green mutation row |
| `factory/lessons.md` (Facts) | restored "Reconcile the counts your own command printed" as the lead of the bounded-window bullet | §8's `0 of 4294967296` sitting above the same function differing on 2 196 sampled inputs |
| `factory/agents/retro.md` | the `plan_files_applied` audit now runs on ` ```diff ` fences too, with the `+++`-before-`@@` tell | a future retro reading `1 applied` as a heading-grammar problem |

Budgets after the edits: lessons 1794 words, planner 3995, implementer 3960, retro 3986. Old examples were
trimmed in the same pass (planner's T-127 and T-111 detail, implementer's stale `ops_test.zig` churn
sentence and T-079's paste detail) rather than dropping any principle.

`fitness/manifest.json`: **no change**. `comment_ratio` measured 0.310 against the 0.315 gate — the same
margin T-128 set it at, and this diff added comments rather than removing them — and every other gate value
is at its limit or a `fixed` style rule (`line_length_max 100`, `fn_lines_max 65` of 70, `assert_density`
2.0241 over a floor of 2). Nothing gained margin, so there is nothing to ratchet.

## Proposals

1. **Checker (plan side): `git apply --check` every ` ```diff ` fence.** `appendix_problems`
   (`factory/iterate.sh:389`) validates whole-file fences with `zig ast-check` and `cc -fsyntax-only`, and
   says nothing about a diff fence. Extract them with `appendix_extract` and check them against the task
   base, printing e.g. `Appendix B (`src/ops/hyper.zig`): the diff does not apply: patch fragment without
   header at line 9`. T-131 shipped `plan_problems: 0` with 7 of 8 appendices unapplied; today only
   `plan_apply` notices, and only after the plan is committed, in the implementer's prompt.
2. **Two mutation operators for switch/port tasks** (`fitness/analyzer/src/mutants.zig`; the operator list
   is boundary, negate, logic, boolean, arithmetic, operand, guard-delete, guard-swap, limit, shift,
   shift-amount, mask, endian, statement-delete): `call-swap` (a callee replaced by another callable in
   scope or a builtin — `expf(x)` → `@exp(x)`, which left 564 tests green at 3 of 6 sites) and `float-bits`
   (change the last hex digit of a `0x1p…` literal — 2 of 4 294 967 296 inputs). `limit` only moves integer
   container-scope constants. With those, `no-surviving-mutants` covers a switch task instead of proving
   nothing about one; both are evaluator hand plants today.
3. **Analyzer exclusion hazard** (`fitness/analyzer/src/mutants.zig:474-481`): a declaration whose doc
   comment's *first line* starts with `Test helper` is excluded from every operator. Appendix A dictated
   `/// … Test helper: reached only through `expf`.` inside product doc comments — harmless as written
   (marker checked only at the first line), one word of drift from silently exempting product arithmetic.
   Either keep the marker at line start *and* restrict it to declarations referenced only from test blocks,
   or drop the marker and use the `/// Test helper` doc-comment form only for real helpers.
4. **Plan self-contradiction rule** for `plan_problems`: grep each plan for two different counts of the same
   measurement and report both — §8's candidate D `0 of 4294967296` against "differ on 2 196 of the
   4 194 305 inputs sampled" two bullets later, and §8's `line-citations | base 15` against the metric's
   measured 100. This is the same class as the plans that quoted literals and counts from memory (T-110,
   T-120, T-128, T-129); the checker, not a fifth planner paragraph.
5. **`zig build test` prints 11 failing steps and exits 0.** The evaluator measured `failed=11` plus
   `expected error.TooManyExperts, found void` at base `7ff270e` and in the merged tree, `EXIT=0` both
   times, and confirmed a real failure does reach the exit code. It is pre-existing and not this task's, but
   eleven silently failing steps is where a real regression hides; it needs a human look, not a role.
6. **Backlog — localize the golden ulp tables.** `factory/hotspots.sh report . 20` puts
   `tests/golden/hc_mix_test.zig` (score 2 151), `gdn_step_test.zig` (1 947) and `dense_attn_test.zig`
   (1 850) among the top ten, and T-131 touched all three because each hand-pins its own
   `measured_ulp`/`differing` table: one exponential switch moved 26 golden lines across 12 files for a
   194-line product file. A task that puts those per-case tables in one place — `tests/golden/compare.zig`
   already carries the rest of that harness — makes the next tolerance re-measurement one table instead of
   three files.
