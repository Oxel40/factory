# Retro for T-095: One list of golden test modules, and one case-record prefix

## Outcome

Approved in one round, every gate green, 12 product paths and 385 diff lines. The orchestrator
applied all nine code appendices (`plan_files_applied: 9`), so the implementer's 2 071 s went almost
entirely to repairing what those fences shipped: two 101-column comment lines that failed the fixed
`line-length` gate on the plan's own commit, about ten plan-dictated comments the plan had never
checked, three comments in files §9 put out of scope, and the verification of §6 and the acceptance
greps. The evaluator's six hand plants carried the mutation evidence the tool could not (1 mutant
planted of 13 generated) and left two nits, both now queued in T-090.

## What went well

- The plan wrote the design once, in the fences, and the shipped tree is that tree: the evaluator
  diffed each fence against the file and every sequence of `first_byte`/`last_byte` literals was
  identical to the base, which is what made "no test lost a check" a measurement rather than an
  argument.
- The implementer behaved as designed on a plan it did not write: it re-derived the plan's claims
  instead of copying them, and eleven of its twelve Deviations are the plan being wrong — the
  inverted compiler-message quote, `every file the quant area roots` (BFS: `src/ops.zig` misses
  `src/quant/testing.zig`), a `case_count` field `sample.zig` does not have, "twelve
  `expectEqual(Cover…)` comparisons" where the fence holds ten, a §6 grep whose base count is 5 not 4
  — and it restored the base's `hc_mix_test.zig:586` comment rather than shipping the plan's false
  rewrite, then reported the guard's slack as a Concern instead of quietly keeping a dead line.
- The probe the task asked for was run honestly, in `$TMPDIR`, and produced the acceptance evidence
  (unlisted `tests/golden/probe_test.zig` → `unreferenced_files 1`; one `golden_roots` row → 0) and
  a fact §4.1 does not state: a one-element tuple literal is refused, so a new golden test's table
  must be a `[_]Struct` array.
- The evaluator measured instead of trusting: it re-ran the plan's measurement commands, re-ran the
  reachability BFS, reproduced the module-collision error to confirm Deviation 2, and reported the
  12-invalid near-vacuity of the mutation pass before its own plants.

## What went wrong

- **The plan verified its numbers and never verified its prose.** Every fence was pasted from a
  measured scratch run, so the offsets and line counts were right; the sentences beside them were
  typed from memory. Six of the twelve deviations are dictated comments that are false, and four are
  quantifiers or counts (`every file the quant area roots`, `Every case record of this area …
  declares these two fields under the name range`, `refuses a case_count of 0`, `twelve comparisons,
  two per bound`). Each was one grep over a block the plan already held, so the cost fell on the
  next role: 12 comment edits in 2 071 s, no product line changed by the implementer at all.
- **One comment was not merely loose but inverted**: the plan paraphrased Zig's module-collision
  message as `'quant' and 'ops'` where the build prints `'ops' and 'quant'`. A paraphrased tool
  message is an unmeasured quote, and it sits in `build.zig` as documentation of *why* one module
  serves both names.
- **§9 was reasoned about code, not prose.** Its exclusion of `sample.zig`, `framing_test.zig` and
  `dequantize_test.zig` rests on "none declares the two-field prefix" — true — but the change
  re-pointed every golden module's `quant` import at `src/ops.zig`, which makes those three files'
  `// build.zig points this at src/quant.zig` false. The implementer edited forbidden files and the
  diff ran 12 paths where §3 said "no other file changes"; the evaluator accepted and recorded it.
  Correct behaviour by both roles, and an avoidable conflict: the grep that finds those three lines
  (`grep -rn 'src/quant\.zig'`) is one command, and the plan ran a similar one for `golden_modules`.
- **The applied appendices failed a fixed gate, and `plan_problems` said 0.** `build.zig:64-65` came
  out of Appendix A at 101 columns, so the orchestrator's own commit did not pass `line-length`
  (100) and the round opened by repairing it. The planner already ast-checks its fences by lesson;
  the column check is the same sweep and was not run.
- **The round's mutation gate carried almost nothing** — 13 mutants generated, 1 planted, 12 refused
  at compile time by the seven `comptime` callers (real protection, zero evidence). The table showed
  `no-surviving-mutants 0 <= 0 pass` with no denominator; only the prose said so. `mutants_planted`
  is measured and in `fitness.json` but has no row.
- Nothing else went wrong: no timeout, no stall, no path violation, one planner attempt,
  `plan_prediction` matched `plan_actual` on every key except `asserts` (546 → 545), `loc` (+2) and
  `density_functions` — all three the comment rewrites, which the plan could not have predicted.
  The plan's §6 numbering also skips step 6; cosmetic, it cost nothing.

## Changes made

- `factory/lessons.md` (Planner): the guard-chain lesson gains the verdict-enum shape — one fixture
  per verdict pins the verdicts and no junction; count the junctions in the appendix's own guard
  chain (guards − 1) and give each an input that trips both guards and expects the earlier verdict
  (Nit 1: two adjacent `cover_of` guards swapped, 29/29 green, on a plan that wrote "order of the
  checks is part of the contract"). Prevents: a plan that looks exhaustively tested by an enum and
  an adjacent-guard swap that survives.
- `factory/lessons.md` (Planner, dictated-comment lesson): two more shapes the plan settles itself —
  a comment quoting a tool message is pasted from the command that prints it, never paraphrased; and
  a base comment that still holds is kept word-for-word, because rewriting it authors a new claim
  (`hc_mix_test.zig:586`). Prevents: both of this run's comment nits and the Deviations that
  repaired them.
- `factory/lessons.md` (Planner): §9's exclusions are written last and cover prose — grep the name
  the change removes or re-points over the whole tree, not only the files its appendices touch.
  Prevents: the three §9-forbidden edits and §3's "no other file changes" going false.
- `factory/lessons.md` (Planner, paste-discipline lesson): an appendix fence is graded code, so
  `zig ast-check` and `awk 'length > 100'` run over it before the plan is saved. Prevents: the
  orchestrator's own commit failing `line-length` and round 1 starting as a gate repair.
- `fitness/manifest.json`: added the advisory row `mutants-planted` (`mutants_planted`, `track`, not
  a gate — the ratchet check passes). Prevents: a mutation row that reads `pass` on one planted
  mutant out of thirteen with no denominator in the table.

No prompt was changed: every failure above is a claim the plan should have measured, which is what
`factory/lessons.md` carries, and the planner's prompt is at the word cap.

## Proposals

1. **`registered-files` cannot fire for a file under `tests/`, by construction, and the task text
   says it can.** `fitness/analyzer/src/reach.zig:10-11` defines `unregistered` over
   `src/<area>/` files only and `check` skips any file whose registrar is null (`reach.zig:63-65`),
   so this task's acceptance clause ("`registered-files` and `referenced-files` still fail for a
   golden test file nothing reaches") is unmeetable in half; both roles spent paragraphs proving the
   gap and the probe measured `unreferenced_files 1` with `unregistered_files 0`. Decide one: state
   the boundary in that function's `description` (which is what the planner quotes in §8), or make
   `reach.zig` count a `tests/` file no listed root reaches. No role can settle it — the acceptance
   text is human-owned and the analyzer's definition is a design choice.
2. **A slack or dead guard inside a `test` body is invisible to every mechanism the factory has.**
   `fitness/mutate.sh` never plants inside `test`, `comptime` or `/// Test helper` bodies, and
   `no-vacuous-asserts` counts only what `vacuous.zig` sees statically and only fails on new ones —
   `hc_mix_test.zig:587` came in with the base, was named by T-086's retro (whose lesson already
   prescribes the per-case equality `values * 4 == last_byte - first_byte - 16`), and shipped again
   through a move that §9 forbade touching. The line itself is queued in T-090; the class is not.
   Decide one: a sweep task with a recipe (widen each bound in the golden op test bodies by a large
   constant in a scratch copy; every assert whose suite stays green is slack), or a bound-widening
   operator in `mutants.zig` eligible inside test bodies, whose survivors would need an equivalence
   claim or a fix.
3. **Backlog: make one table own the last two hand-written names per golden op.** Appendix J shows
   what a new golden op still touches: the test file, one `golden_roots` row (`build.zig`), one
   `ops_table.zig` row, and the generator's name in `tests/golden/gen/run.sh:124`. The coupling
   table's top pair is `build.zig` ↔ `src/ops.zig` (8 of the last 20 tasks), and T-095 makes
   `src/ops.zig`'s alias block the single module every golden test module reads — so M3's nine
   goldens will add a row to three lists per op. Worth deciding before M3 starts whether
   `ops_table.zig` (or the generator's own list) should drive the other two, which is the direction
   T-092 proposal 4 and T-094 proposal 3 were already heading.
