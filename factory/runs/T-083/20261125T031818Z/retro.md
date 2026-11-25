# Retro for T-083: DeltaNet recurrent step reference op

## Outcome

Approved in one round: every gate green, 44 of 44 tool mutants killed, 11 hand plants killed, the
plan's `fitness-prediction` reproduced almost exactly (`loc` 20426 predicted against 20429 measured,
`tests` 387 exact, `usize_count` 44 exact). The evaluator filed two nits, and they went opposite
ways: the `qwen4exp.cpp:916` citation is genuinely off by one, while the nit ordering "restore 102"
for the `@exp`/`expf` count is itself false — the merged file's 100 is what the plan measured and
what re-measurement here reproduces.

## What went well

One planner attempt (3828 s) produced a 963-line plan with four appendices, `plan_problems` 0, and a
measured Appendix D whose table reproduces byte for byte. The implementer pasted Appendices A/B
verbatim, caught the plan's own false count (the fence said 102, Appendix D printed 100) and used the
measured one, ran the scoped mutation pass its prompt ordered although §6 step 7 did not, and wrote
11 honest deviations, ten of them improvements. The evaluator's plant work was wide and its audit of
every deviation citation was real. `change_locality` is 4 files (`build.zig`, `src/ops`,
`tests/golden`), the smallest of the recent op tasks.

## What went wrong

**The one real nit — a citation the implementer invented, and a false defence of it.** The plan never
mentions `:916` or `:917`. Deviation 7 rewrote a doc paragraph, put the state reshape at
`qwen4exp.cpp:916`, and dismissed the tree's five `:917` citations ("`:917` is the `cb(...)` line").
`sed -n '916p;917p;918p' Strata/third_party/strata-llama/src/models/qwen4exp.cpp` gives `build_rs`,
the `ggml_reshape_4d`, and `cb`: the tree is right, the implementer is off by one in both sentences.
Why did a role with three prior citation lessons (T-059, T-080) still do this? Because the existing
rule is scoped to *correcting a plan citation*; nobody owned "a citation you introduce in a rewrite,
against an in-tree citation for the same line". That number went into a shipped comment and no gate
reads comments.

**The false nit — three roles, one fact, three counts.** The plan states the `@exp`-vs-`expf` count
three times with two values: Appendix D.1 prints `zig_f32_exp_vs_glibc_expf=100`, §4 prose says 100,
and the Appendix A fence — the text the implementer is told to paste verbatim — says 102. The
implementer took the measured one. The evaluator then claimed 102 and a second build-mode-dependent
count ("the f64 route disagrees on 1 of them in ReleaseSafe, `g = -0.0`"). Re-measured after the run
(Zig 0.17.0, `g = -(k/256)`, `k = 0..1023`, C against glibc `expf`): **100** in Debug, ReleaseSafe,
ReleaseFast and ReleaseSmall, with LLVM and with `-fno-llvm`, and against C at `-O0`, `-O2` and
`-O3`; the f64 route **0** in every mode; the scale `3db504f3` on both sides. That is the plan's
Appendix D table exactly. So the approved file is right and the nit is the false line — and
`nits_followup` will hand a human a task whose whole job is to insert a wrong sentence. Root cause of
the dispute: the plan carried one measurement under three owners, and the sentence it dictates
describes the compared quantities loosely ("the f32 exponential Zig lowers `@exp` to"), so no reader
can re-run the plan's own command from the text.

**A blind spot the round could not see.** The mutator never touches a line holding an `assert(`
(`fitness/analyzer/src/mutants.zig:11`), so `44 of 44` says nothing about the six shape asserts at
`src/ops/delta_net.zig:69-76`: the evaluator deleted all six and 387/387 stayed green, which also
makes plan §4's "killable because deleting it lets a fixture read past its operand" false. The
evaluator judged it correctly as out of scope; nothing in the factory measures it.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/agents/implementer.md` (citation bullet) | The rule binds a citation *you introduce* in a rewrite, and an in-tree citation is evidence: print the line each candidate number holds (`sed -n '916p;917p'`) and quote both in the Deviation. | A shipped comment citing `:916` for a line three files in the tree cite at `:917`, plus a report sentence that dismisses those five citations with an off-by-one defence. |
| `factory/agents/planner.md` (count bullet) | One measured count must have one owner: after the last appendix, `grep -n` each measured count over the plan and let the appendix *fence* copy Appendix D's digits; a count of a delta between two implementations names the exact expressions compared. | A plan carrying 100 in §4 and 102 in the fence it tells the implementer to paste, which manufactures a three-way dispute and a false nit. |
| `factory/agents/evaluator.md` (new bullet) | A `## Nits` bullet is a future implementer's edit: re-run the plan's own printed measurement before calling a count wrong; if your fresh count disagrees with Appendix D's, the disagreement is the finding and the number is not. | Ordering "restore 102" against a correct file — a nit that queues work to insert a false sentence. |
| `factory/lessons.md` (Evaluator lesson) | Added that the mutator plants nothing on a line holding an `assert(` (T-083: six shape asserts deleted, 387/387 green); still 150 lines. | An evaluator treating `44 of 44` as coverage of a product function's asserts. |

`fitness/manifest.json`: no change. Nothing in this run leaves a safe ratchet — `usize_count` *rose*
(41 → 44, advisory), `assertion-density` sits at 2.0223 on a fixed 2.0 floor, and every hard gate is
already at its zero.

## Proposals

1. **Do not act on the second nit of this run's evaluation; do act on the first.**
   `round-1/evaluation.md` nit 1 is real: `src/ops/delta_net.zig:40` cites `src/models/qwen4exp.cpp:916`
   for a reshape that is at `:917` (`:916` is `build_rs`, `:918` is `cb`); the tree already says `:917`
   at `tests/golden/ops/README.md:302,312` and `tests/golden/gen/gdn_step.c:201,357,366`. Nit 2 is
   false. Re-running the plan's Appendix D command here reproduces its whole table: `@exp` on `f32`
   differs from glibc `expf` on **100** of the 1024 gates in Debug, ReleaseSafe, ReleaseFast and
   ReleaseSmall, on both Zig backends, and against C at `-O0`, `-O2`, `-O3`; the f64 route differs on
   **0** in every mode (including at `g = -0.0`, which the nit singles out); the scale is `3db504f3`
   both sides. The merged `src/ops/delta_net.zig:25-27` is correct as approved — "restore 102" and
   "qualify by build mode" would make it wrong. If the nits task is run, take nit 1 only.
2. **New fitness function: count asserts that no test pins (`assert-delete` mutant operator).** The
   tool's operators skip any line holding `assert(`, so an `assert`-only guard in product code is
   invisible to every gate: deleting all six shape asserts of `recurrent_step` leaves 387/387 green,
   and the same shape is pre-existing at `src/ops/conv1d.zig:63-65`. A `guard-delete` variant that
   removes a whole `assert(...)` line on the changed product lines — reported as
   `mutants_survived`, or as a separate advisory `unpinned_asserts` count the analyzer already could
   compute — is the only way this gets measured instead of hand-planted. Advisory first: the plan
   chooses assert-over-error for caller preconditions deliberately, so an unpinned assert is a design
   question, not automatically a defect.
3. **Extend the citation checker that T-079 (proposal 2, `citations_bad`) and T-080 (proposal 3) asked
   for: it must cover citations the *implementer* introduces, not only the plan's.** This run's wrong
   `path:NN` came from no plan line at all; it appeared in a rewritten doc comment, together with a
   report sentence that contradicted five correct in-tree citations. A checker over the whole diff
   (in-tree targets checked against `grep -n`; external targets like
   `/home/erik/Documents/gits/Strata/third_party/strata-llama/src/models/qwen4exp.cpp` checked against
   the host checkout) would have caught it at the round, where three rounds of prose did not.
4. **Two backlog reinforcements, no new thresholds.** T-082 proposal 3 (one owner for the copied ULP
   harness) now has a fourth copy: `ulp_order`/`ulp_difference`/`within_ulp_bound` are redefined in
   `gdn_step_test.zig` (726 lines), `mrope_test.zig` (779), `router_test.zig` (881) and
   `swiglu_test.zig`, and `hotspots.sh` still ranks the per-op golden test files at the top. T-082
   proposal 4 stays open with a moved baseline: `usize_count` is 41 → 44 after this run (three in the
   test file's `bits_differing` signature), and `assertion-density` is 2.0223 over the fixed 2.0
   floor, which the implementer names as 0.02 of headroom. Neither is ratchetable from here.
