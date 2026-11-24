# Retro for T-062: Fix the evaluator nits of recent tasks

attempt: `factory/runs/T-062/20261124T101142Z` (branch `factory/T-062-20261124T101142Z`, base `203e7c00a013`)
outcome: **approved after 1 round**

## Outcome

T-062 collected the evaluator nits of eight earlier tasks (T-056, T-057, T-058, T-059, T-061, T-063,
T-064, T-065). The planner took one attempt and 2732 s, the implementer 2131 s, and the evaluator
approved round 1 at 12:00:08Z: every gate green on the first round, 198 product lines over 11 files
in `src/gguf`, `src/ops` and `tests/golden`, `tests` 334 → 335, no revise round, no path violation,
no stall or timeout. The round's single signal is one nit about a comment the plan dictated, plus one
deviation where the implementer had to write a test the plan's own kill claim said was unnecessary.

## What went well

- The nits queue works. Eight tasks' worth of false text became one 198-line task that passed every
  gate first round and needed no revision — closing a run by copying its nits into a backlog entry
  turns text-only defects into cheap, well-specified work.
- The plan's appendices went in almost byte-identical: `plan_prediction` and `plan_actual` agree on
  every metric (`fn_lines_max` 56, `line_length_max` 100, `assert_density` 2.0155, `vacuous_asserts`
  0, `history_refs` 0, `unregistered_files` 0) with `tests` up by one — the one place the
  implementer wrote rather than copied is the one place it improved on the plan.
- The evaluator ran ten hand plants and killed all ten, including both comparison helpers neutered to
  `expectEqual(expected, expected)` and the README needles re-read with fresh caches. That pass was
  earned by hand: the tool planted nothing (`mutation: {planted: 0, killed: 0, survived: 0}`) because
  the diff's mutable lines are test-helper bodies the pass skips.

## What went wrong

1. **The nit: a provenance clause copied, not measured.** Appendix A dictates
   `// … four variants of it measured in the plan` (`plan.md:431`) for a plan that records exactly one
   plant of that pin (`1.0e-4`, `plan.md:98`). The number came from `task.md:15`, a summary of the
   *previous* task's plan — a document three handovers away and invisible to anyone reading the tree.
   A dictated comment is judged true or false exactly like an assert, so the run that fixed eight false
   sentences authored a ninth. Root cause: the plan treats a fact inherited from its own task text as
   already measured. Nothing in the plan or the gates re-reads a count of *past* runs, although every
   such count is on disk in `plan_prediction` and each `round-*/fitness.json`.
2. **The same copy-don't-measure habit made §7's kill claim false on this tree.** `task.md` asserts the
   `worst_index == 585` pin dies if `>` becomes `>=`; in this `swiglu.bin` exactly one element is 3 ulps
   out, so the first and second winners are never tied and the pin separates nothing. The plan
   inherited the claim, dictated a comment about elements "tied at 3 ulps" that its own fixture refutes,
   and left the plant uncovered — the evaluator's hand plant 1 (`>` → `>=` in `worst_ulp_difference`)
   needed a tie test the *implementer* wrote. Why it survived the checks: with 0 mutants planted, no
   gate and no automated mutant touches a test helper's comparison, so a §7 kill claim is believed on
   the evaluator's word alone.
3. **Two of five `## Deviations from the plan` entries were false in the other direction**, calling the
   plan wrong where the plan had already corrected the task (`error.TestExpectedEqual`; the `sample.zig`
   guard) — i.e. the report credited `task.md` wording to the plan. Same root cause as 1: written from
   remembered task text, never from a `grep` of `plan.md`. Its `+/-` column was typed and disagrees with
   `git diff --numstat` in three rows.
4. **Not a role failure, and nothing changed for it:** the nine attempts immediately before this one
   (T-068–T-076) each burned 180 planner seconds on `status 1: exited on its own` — Strata's engine
   stuck non-finite (#879). The humans already answered all nine questions ("retry unchanged; take
   nothing from this attempt's journal"). The loop pulled nine backlog tasks against a dead engine
   before the questions mechanism stopped it; a process note about that belongs to the humans, and the
   answers are already on disk, so no proposal and no prompt change here.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (150 lines, at the cap) | Planner's weakened-guard lesson gains the tie shape: a `>` → `>=` in a first-winner scan needs two elements tied at the winner, and a kill claim inherited from `task.md` is re-planted in this tree (T-062). Its dictated-comment lesson gains the **provenance** shape (a count of what "the plan" measured names a document no reader has; cite an artifact in the tree or state the boundary the fixture gives — 336 225's f32 ulp is 0.03125, so no `epsilon` under ~0.0156 moves `mean + epsilon`) and the fact that `indexOf(heading, text[0..found])` proves *before*, not *inside that section*. | A §7 that claims a kill its fixture cannot give, and a comment asserting a fact about an unreachable document — both T-062's only product-level defects. |
| `factory/agents/implementer.md` (Guidance) | A `## Deviations from the plan` entry that says the plan *dictated* X must quote the plan line holding X; words from `task.md` are not the plan; paste `git diff --numstat` instead of typing the `+/-` columns. The bullet on comments you write now covers your **own** comments too and carries T-030's `2⁻¹²⁶` and T-035's `zig fmt` examples, absorbed from the lessons line it replaces. | A report that mis-attributes blame to the plan and off-by-N diff numbers — both in this round's report. |
| `factory/agents/retro.md` (Guidance) | On a one-round approval, `## Notes` can carry the whole finding: false deviations crediting the plan with `task.md` words. And before writing anything about a failed attempt, read `factory/questions/<task>.md` — a human `## Answer` may already close it (T-068–T-076, engine #879). | A retro that invents a role lesson for an infrastructure fault humans already answered, and one that misses a real lesson in a clean-looking approval. |
| `fitness/manifest.json` | **Nothing.** No gate has margin: the tree measures `line_length_max` 100 against the fixed 100 cap and `assert_density` 2.0155 against the fixed 2.0 floor, every non-fixed `<=` gate already sits at 0, and the advisory trends (`fuzz_edges`, `mutation_score`, `allocation_sites`, `equivalent-mutants`) stay advisory by human decision (T-066 proposal 4). | — |

## Proposals

1. **Analyzer: a check on claims about how many things earlier runs measured.** The plant/measurement
   counts are already on disk per run (`plan_prediction`, each `round-*/fitness.json`); pass the run
   directory to the analyzer and report any sentence in `plan.md` or a dictated comment that states a
   count of past measurements or plants without citing a run path that exists. Advisory metric first,
   hard zero later. This is the only class of plan fiction no current gate or evaluator-independent
   check sees, and T-062's sole nit.
2. **Golden samples: check the committed ones against `tests/golden/gen/run.sh`, or record that nobody
   does.** `tests/golden/gen/ops.c` is the top hotspot of the last 12 merged tasks (4 tasks, 1261 lines
   changed, 1975 lines, score 7900) and `tests/golden/ops_test.zig` the second (8 tasks, 1244), and
   every golden task pastes appendices out of them; nothing in `build.zig` or `fitness/` references
   `tests/golden/gen/`, so the stale-appendix class (T-050) and the generator's README numbers (T-065)
   stay unmeasured. Regenerating into `$TMPDIR` and diffing costs a ggml compile and sampled reads of
   the 83.6 GB model every round, so the trade is a human call.

   This is also the locality answer the hotspot table asks for: `factory/hotspots.sh report . 12` puts
   those two files first, and T-062's own 11-file, 3-area change is one `tests/golden` appendix plus the
   comment each appendix dictates. `build.zig`'s module list (6 tasks with `ops_test.zig`) is already
   accepted as T-077, so no further refactoring is proposed here.
