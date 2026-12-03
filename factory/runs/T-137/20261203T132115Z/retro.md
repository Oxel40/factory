# Retro T-137 — ggml's dot product for the IQ formats (20261203T132115Z)

## Outcome

Approved in one round, every gate green in that round, `plan_problems: 0` and
`plan_prediction_off: 0` (the only run in the last ten with both clean). The attempt is a resume: it
applied the product diff of the attempt killed by the Strata engine fault
(`origin/factory/T-137-20261203T081254Z`) and folded that attempt's three round-3 comment items and
its missing refusal input into its own plan, so round 1 shipped 973 lines with 88 of 88 planted
mutants killed or claimed equivalent and 0 survivors. What is left is the whole task of `## Nits`:
two false comment clauses in `src/ops/vec_dot_iq.zig`, one inherited (`:37`), one newly written
(`:426`).

## What went well

- The resume worked as designed: `git apply --check` then apply of the stopped branch's diff, the
  prior evaluation's five items turned into plan §6 steps 4 and 5, and both were measured dead in
  round 1 (the `==` → `>=` plant and the guard deletion now crash tests; the evaluator's hand plant G
  kills the IQ2_S guard weakening). One round, not three, is what that bought: the killed attempt had
  already spent 3 rounds on the same file.
- The plan is honest: the fence is the last `run.sh` `.metrics` object (verified equal by the
  implementer and reproduced by the evaluator), §8's mutation row states the truncation rather than
  hiding it, and all seven `Deviations` quote lines that exist in `plan.md` — the evaluator grepped
  them and re-measured the two that dispute the plan's arithmetic (the `256,983,040` product and
  `ksigns_iq2xs[1]` = `0x81`, entry 1, not 130). Both disputes are right, and both caught a plan
  number typed rather than measured.
- The evaluator read the reference rather than the report (block layouts, index-bit maps, the
  association of every accumulator) and hand-derived the expected values; and it compensated for a
  truncated mutation pass with eight hand plants of its own, 8 of 8 killed.

## What went wrong

- **The inherited diff was audited only against the prior attempt's named defects.** Both nits trace
  to that gap or to text written on top of it. The `:37` stride sentence came verbatim out of the
  stopped branch (`git show origin/factory/T-137-20261203T081254Z:src/ops/vec_dot_iq.zig:37`); no
  round of either attempt ever named it — grep `two indices` in that attempt's three `feedback.md`
  files: nothing. So the resumed builder fixed what the previous feedback listed and never swept the
  rest of the code it had just adopted, even though the orchestrator's `guidance.md` says "check them
  as your own". Why did no plan step cover it: §6 step 5 names the three comments to fix, because the
  plan inherited the *list*, not the *review*. A resumed diff that has never passed a finished
  evaluation needs its own claim sweep, and its claims (indices per byte, strides per sub-block) are
  exactly the ones its own file's arithmetic answers.
- **A rewritten comment is a new unmeasured claim about the reference.** `:426` is not inherited: the
  stopped branch says something else there ("the scales already carry the 1/2 that IQ3_XXS takes out
  of them"). The new sentence's plural — "as its two `*_generic` kernels do" — is a count nobody ran;
  `grep -rn ggml_vec_dot_iq3_s_q8_K_generic ggml/src` prints one definition. The shape is the one
  lessons already names (a paraphrase authors a claim; a cited symbol is checked by grepping the
  checkout), so the missing piece is only that the count of definitions is part of that grep.
- **A `Revised during the build:` note authored a false line in the plan.** §7's note claims the
  IQ3_XXS sign test "also covers the code read from the wrong window: … the row of all-zero codes
  answers 4.0"; the shipped test asserts 252.0 and 308.0 and no fixture answers 4.0. The note's job —
  per the builder's own guidance — is to keep the plan true of the code, and this one *adds* a
  coverage claim beyond the shipped fixture. `plan_problems` printed 0, the evaluator could only file
  it under Notes (plan text is not the product), and `nits_followup` reads `## Nits`, so nothing
  carries it: the next task reads that plan as a description of the reference (T-136 did exactly that
  with T-135's plan).
- **The mutation pass is now truncated on every big diff, and the round pays for it twice.**
  `mutate.sh` generates 300 mutants for this diff and its own run reached 108 of them in 1 209 s
  (~11 s each, `MUTATION_BUDGET_S` 1200, `MUTANTS_MAX` 400); the builder got 54 and 72 in two passes
  (600 s/2 jobs, 808 s/6 jobs, ~1 400 s for no new information — both printed no survivors). T-136
  truncated too (198 and 197 of 226). So `no-surviving-mutants` green covers a third of the change,
  and the coverage is bought by the evaluator's hand plants instead of by the tool. The denominator
  was visible only in one markdown sentence: `mutants_generated` is in the round's `fitness.json` but
  had no row in the table, no history trend and no `metrics.jsonl` column.

## Changes made

- `factory/agents/builder.md`, "Plan on disk, then build": a `guidance.md` that hands over a stopped
  attempt's diff is code no evaluation has finished — its last feedback is a defect list, not an
  audit; apply it, then sweep every claim in the inherited hunks against the reference and the code
  beside it, and give §6 a step for that sweep (with T-137's `:37` sentence and the strides that
  refute it). Prevents: shipping an inherited false comment that no role ever reviewed.
- `factory/agents/builder.md`, Comments: a *count* of reference names is the number of definitions
  the symbol grep prints (T-137's "its two `*_generic` kernels"; ggml defines one). Prevents: nit 2.
- `factory/agents/builder.md`, Tests (the `Revised during the build` bullet): a note that *adds*
  coverage is measured off the test you wrote; name only values that assert ships (T-137's `4.0`).
  Prevents: a false plan line the next task reads as fact about the reference.
- `factory/agents/builder.md`, the `mutate.sh` bullet: one call reaches ~80 mutants under the 900 s
  per-call ceiling; when it prints `Only the first N of M ran`, report that line and hand-plant in
  the classes it did not reach instead of a second cold pass (T-137: 54 then 72, ~1 400 s, nothing
  gained). Prevents: a third of a builder session spent re-running a pass that cannot reach deeper.
- `fitness/manifest.json`: added `mutants-generated` (`mutants_generated`, `track`, advisory) beside
  `mutants-planted`. Prevents: a `no-surviving-mutants` pass reading as full coverage when 108 of 300
  ran; the truncation is now a row in the table and a trend in `history.jsonl`. `factory/ratchet.sh`
  over the committed manifest reports no loosening.

No change to `factory/lessons.md` (at its 1 800-word limit; every lesson this run needed is a merge
into the builder's own guidance, not a new principle). No threshold tightened: the only near-floor
metrics are `line_length_max` (100 of 100), `fn_lines_max` (65 of 70) and `assert_density`
(2.0287 over a floor of 2, ≈14 asserts of headroom), and all three are `fixed` style rules the retro
may not move; `comment_ratio` 0.303 against 0.307 has no measured headroom to ratchet. Hotspots: this
diff did not come to grief on one — its two hotspot files (`tests/golden/matvec_test.zig`,
`src/ops/vec_dot_k_quants.zig`) took 12 lines of table rows and a visibility-only `pub` change.

## Proposals

1. **Mutation budget: let the pass cover the diff it generated.** Two tasks running, `mutate.sh`
   plants more mutants than its budget runs: T-137 108 of 300 (1 209 s, `MUTATION_BUDGET_S` 1200),
   T-136 198 and 197 of 226. Decide one of: raise `MUTATION_BUDGET_S`/`MUTANTS_MAX` for the
   orchestrator's own `run_fitness` pass; point the builder's pass and the round's pass at one warm
   `$TMPDIR` cache so repeat runs cost far less than 11 s per mutant; or run the pass in per-file
   chunks so each round covers more of a growing diff. A gate needs a derived
   `mutants_ran / mutants_generated`, which the analyzer does not emit today; the new
   `mutants-generated` row makes the raw pair measurable first.
2. **A `plan_problems` rule for `Revised during the build:` notes: grep each number the note
   attributes to a test against the files the task changed.** T-137's §7 note says a test covers the
   wrong-window code read and that "the row of all-zero codes answers 4.0"; the shipped test holds
   252.0 and 308.0 and no fixture answers 4.0. `plan_problems` printed 0 for that run, the evaluator
   filed it in Notes only (plan text is not product text), and `nits_followup` reads `## Nits`, so no
   mechanism carries the fix while the next task reads the plan as a description of ggml.
