# Retro — T-086 Golden data for the hyper-connection mix and combine (20261125T153346Z)

## Outcome

Approved in one round: every gate green on the first fitness run, `plan_problems` 0, `plan_prediction`
equal to `plan_actual` on every key except `loc` (22 666 predicted, 22 670 measured), 11 of 11 planted
mutants killed, 9 files / 1,623 diff lines, `src/` untouched. The cost was in the plan phase, not the
round: planner attempt 1 ran the whole 5,400 s and wrote no `plan.md` at all (`planner_attempts: 2`,
`timeouts: 1`, planner 7,927 s of the run's 13,448 s). The evaluation's `## Nits` carried four lines,
two of which the plan authored and one of which the implementer authored by *correcting* a plan claim
that was right.

## What went well

- The retry mechanism worked as designed: attempt 2 inherited attempt 1's `$TMPDIR/s2` scratch tree
  (generator and test file already built, README and `.bin` already generated) and wrote the whole
  2,079-line plan in about three minutes at 17:43–17:45, then stopped inside the grace window. The
  lost time was wall clock, not re-measurement (contrast T-050's retry, which got an empty scratch tree).
- The whole-file-appendix discipline held and the implementer re-derived the plan's claims instead of
  copying them: six false sentences in the appendices were caught and rewritten (a `sed` range off by one, a
  stream count of 10 240 for a 2 560-element norm, a "highest stream base" printed as 17 instead of 24, two
  claims about which ggml code path runs, and a README sentence claiming every gate sits "inside the range a
  `sigmoid` returns" when they run −13.44…23.04). Every measured literal the tests pin by equality came out
  of the plan unchanged, including the 445 528-byte `.bin` and its sha256.
- The evaluator did not trust the gates: it re-ran `tests/golden/gen/run.sh` in a `$TMPDIR` copy and
  `diff -rq`-ed the tree clean, re-hashed the `.bin`, checked `du -bc` against the README total and
  `ops_test.zig`, audited all nine deviations against the plan, and hand-planted twelve mutants on lines the
  tool cannot reach — 10 killed, 2 survived, and it named the surviving pair rather than reporting the file clean.
- The new file's fixture-shape asserts (`head_input_elements == block_at`, the cross-case checksum
  differences, `expect(mix.inject)` / `expect(!head.inject)`) are the pattern the lessons ask for, and the
  evaluator credited them.

## What went wrong

- **The plan phase lost the whole first attempt to an unbounded scratch loop.** 151 tool calls over 83
  working minutes, steady 6-minute `zig build test` / `run.sh` patch cycles, and `plan.md` never opened;
  killed at the cap mid-build. The prompt already says "write a complete plan by the middle of it" and the
  contract says "a plan that is never written loses all your work" — that rule is keyed to a clock the role
  reads once, and this is the third attempt to die that way after T-058 and T-061 (whose shape my own
  Guidance already records). Why the prose fails: the writing is cheap (2,079 lines in three minutes once the
  scratch tree is measured), so nothing about the work *feels* unfinished; only the cap makes the lag fatal.
  Mechanism-level mitigation is a human call, so it is under Proposals.
- **Two dead lines the plan dictated into the test file survived into the tree as nits.** Nit 2,
  `assert(finite <= item.last_byte - item.first_byte)`: the left side is an f32 *count* summed over both cases
  (max 111 374) and the right a single case's *byte* span (at least 176 676), so the factor of four between the
  units keeps it true whatever the bytes are; `no-vacuous-asserts` sees only a comparison of two variables. Nit 3,
  `Report.differing_elements` and `worst_index`: written by the copied walk, read by no assert, which is why the
  evaluator's two surviving hand plants (delete the increment, weaken `>` to `>=`) both leave 19/19 green — and
  the plan dictated `assert(report.worst_index < made.len)` over it, which restates the loop bound. Root cause:
  the plan copied a sibling harness wholesale and neither §7 nor the fence shows where each copied field is read
  or which bytes could break each copied inequality. The implementer *saw* nit 2, wrote it in `## Concerns`, and
  kept it because deleting it would drop `assert_density` from 2.0276 toward the 2.0 gate — a dead line traded for
  a style metric, which the all-roles lesson already forbids but the density pressure makes local-rational.
- **The run's only shipped false sentence was authored by the implementer, not the plan.** Nit 1:
  `tests/golden/sample.zig:293` now says the input section holds the four streams, the gamma row *and the block
  output*, and the residual streams only for the mix case — false, because case 1's input ends after the gamma
  row. The plan dictated the correct wording ("and for the mix case the block output and the residual streams"),
  plan §3's table row reads `input block_at` **"(case 0 only)"**, and the new test asserts
  `head_input_elements == block_at; // case 1 has no block row`. Deviation 8's third bullet rested on the *name*
  `block_at`. Six re-derivations right, one wrong, and the wrong one overturned three agreeing owners with no
  refuting line quoted — the rule that a comment replacing a plan claim is a new claim exists; the rule that an
  overturning deviation must quote its refutation did not.
- Not failures, and recorded so no later retro mis-reads them: `usize_count` 135 → 189 (`warn`, advisory,
  all in the new test file copying `gdn_step_test.zig`'s style); `mutants_planted` 11 against a 667-line test
  file, which is the pass working as documented (nothing inside a `test` body is planted) rather than a bug;
  nit 4 (`README.md` still says the generators live in `tests/golden/gen/ops.c`, and `rng_seed` lives in
  `ops_common.h:81`) is pre-existing at the base and lands in the nits backlog when the run closes.

## Changes made

- `factory/agents/planner.md`, the wall-clock bullet: key the plan write to an event, not the clock — the
  first call after the scratch `run.sh` exits 0 and `zig build test` is green is the plan write — with T-086
  attempt 1's numbers (5,400 s, 151 calls, no `plan.md`) against attempt 2's (2,079 lines in three minutes off
  the same `$TMPDIR`). Prevents: a third 5,400 s attempt that survives only as scratch state.
- `factory/agents/planner.md`, the harness-appendix bullet: a copied comparison scaffold is judged field by
  field — every copied field read by the pin the sibling holds (`gdn_step_test.zig:429`), every copied
  inequality able to fire once its units match (the `finite`-vs-byte-span numbers above), §7 naming the literal
  that reads each field. Prevents: nits 2 and 3, and the two surviving hand plants that go with them.
- `factory/agents/planner.md`, the "which code produced a golden artifact" bullet: the claim one step
  earlier — *which branch of the reference the record reproduces* — is settled by quoting the guard line
  (the `cparams.fused_dsv4_hc_* && il >= 0` branch case 1 closes with `il = -1`; the `__SSE2__` silu branch at
  `vec.cpp:390-393` against the scalar `op_sigmoid` at `unary-ops.cpp:31-33`), and the pinned ulp constants move
  with that path. Prevents: four of this run's six deviation rewrites.
- `factory/agents/implementer.md`, the copied-harness bullet: the same field-by-field check from the other
  side, and an explicit ban on keeping a dead assert as an `assert_density` token — replace it with the per-case
  equality its comment states. Prevents: nit 2 shipping with its defect named in `## Concerns`.
- `factory/agents/implementer.md`, the plan-appendix comment bullet: a deviation that *overturns* a plan
  claim quotes the line that refutes it, with nit 1 as the example (plan table, plan comment and the file's own
  assert against the rewrite). Prevents: a correct plan comment being replaced by a false sentence no gate reads.
- `factory/agents/retro.md`, the "`## Nits` / `## Deviations`" bullet: check which side of a deviation was
  right before routing the fix — this run's only shipped false line was the implementer's, not the plan's.
- `factory/lessons.md`: unchanged, at the 150-line cap. Every new rule above is role-specific and the shared
  shapes (a comment is a claim; an assert must pin something independent; never author a restatement to reach
  `assertion-density`) are already there and were what the implementer applied correctly six times.
- `fitness/manifest.json`: unchanged. Every tightening-eligible function is already a hard-zero gate
  (`vacuous_asserts`, `layer_violations`, `history_refs`, `todo_count`, `alloc_untested_files`,
  `mutants_survived`), the near-miss numbers are `fixed` style limits (`line_length_max` 100 of 100,
  `fn_lines_max` 65 of 70, `assert_density` 2.0276 over 2), and `usize_count` is rising, so the ratchet has
  nothing legitimate to pull. Nit 2's dead assert is not expressible in `vacuous.zig`, which compares constants.

## Proposals

1. **Seed `plan.md` from the orchestrator** (re-files T-053 proposal 1; `factory/iterate.sh`). Write
   `PLAN`, the `head -n 1 task.md` title line and the nine `## N. …` headings before the planner starts, so a
   capped attempt leaves a revisable skeleton and `plan-attempt-1.md` rather than nothing. This is the third
   attempt to lose its whole budget with no file — T-058, T-061 (89 minutes), T-086 (5,400 s) — and the prompt rule
   against it has now failed three times; T-086 still paid 7,927 s of planner time for one plan.
2. **Decide the golden-op consolidation already in `BACKLOG.md`** (the refactoring the hotspot data asks for,
   and re-filings of T-080 #4, T-084 #4 and T-085 #4). `factory/hotspots.sh report . 20` puts
   `tests/golden/ops_test.zig` (12 tasks, score 7,500), `sample.zig` (9, 5,319), `ops/README.md` (8, 4,656) and
   `gen/run.sh` (9, 2,034) at the top, and T-086 touched all four plus `build.zig` to add one op. This run
   shipped the sixth copy of the ULP/`Report` walk, and the unread fields inside that copy were its nit 3: the
   existing backlog entries (`compare.zig` as the one owner, one op table consumed by `ops_test.zig` in a loop,
   `build.zig`'s module list from one table) close it for every later golden task. Schedule it or decline it
   explicitly; four retros proposing it changes nothing.
3. **Fitness function `golden_regen_ok`** (T-084 proposal 1, still open, and the acceptance clause of every
   golden task since): copy `tests/` to a scratch dir, `bash tests/golden/gen/run.sh`, gate on `diff -rq`
   against the committed tree being empty. T-086's first acceptance item — "reproduces every file byte for
   byte" — was checked only by an evaluator spending 24 s of its own session on it; no gate touches it.
4. **`usize_count` needs the decision T-085 asked for** (proposal 5 there). It went 135 → 189 this task, all
   of it in a new test file copying its sibling's style, and it stays an advisory `warn` that the evaluator
   has to explain in `## Notes` every golden round.
5. **A metric for what the mutation pass reaches** (T-085 proposal 2, same evidence from this side): the
   round's "11 of 11 killed, 15 s" says nothing about the 667 new lines inside `test` bodies, which is exactly
   where the evaluator's two surviving hand plants were. A tracked count of changed lines no mutant could be
   planted on would make the kill score's scope visible without a new operator.
