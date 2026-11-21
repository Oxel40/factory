# Retro — T-053, Fail every allocation of the GGUF file parser

## Outcome

Approved in round 1, 28 minutes wall clock, +25 lines in one file (`src/gguf/file.zig`): one
`checkAllAllocationFailures` test plus its `/// Test helper`, no product line changed, and
`alloc_untested_files` went 1 → 0. The plan was never written: `plan.md` is 2 lines (`PLAN` plus the
copied title) and the planner was killed twice by the 45 s result-file grace (`factory.log` 620, 624),
so plan conformance and the plan-vs-actual signal (`plan_prediction: null`) were vacuous, and the
implementer worked from `task.md` alone.

## What went well

- The implementer did not invent the task's conditional: `parse` already pairs both `allocator.alloc`
  calls with `errdefer`, so no product line was touched, and the report says why.
- It reused the file's existing fixture (`build_example_file`, 3 entries / 2 tensors) instead of a new
  one, and declined to add a test for the `tensors` `errdefer` that `checkAllAllocationFailures` cannot
  reach — a restatement would have been the vacuous kind the lessons ban — recording the gap instead.
- It stated the empty plan in the first line and quoted nothing from it (the T-040 rule working).
- The evaluator re-ran the acceptance plant itself rather than trusting the report, and added three
  plants the tool cannot: helper `deinit` replaced by a non-freeing release, and a helper that swallows
  the failure (`SwallowedOutOfMemoryError`). It also verified that "0 planted" is `mutants.zig:383-390`
  skipping test blocks and test helpers, not a gap. Zero nits.
- `allocation-failure-tests` self-ratchets: history now records 0, so any new allocating product file
  without a checker test fails a future round.

## What went wrong

Root cause, not symptom: the title-line seed write armed the watchdog.

- `factory/lib.sh agent_watch` starts the `DONE_GRACE_S` (45 s) clock as soon as the result file is
  non-empty and unchanged. The planner's first write was the T-038 remedy on its own —
  `{ printf 'PLAN\n'; head -n 1 task.md; } > plan.md` at 06:38:25 — then it went back to reading
  `std/testing.zig` and started a baseline `fitness/run.sh`, and was stopped at 06:39:20, 8m15s in, with
  research done and no body. Attempt 2 copied that stub into `plan.md` and was stopped 75 s in, still
  reading the manifest. 572 planner seconds bought a 2-line file.
- Why the retry did not fix it: `plan_problems` cannot see this plan as empty. Run against the committed
  file, it prints exactly one line — ``no ```fitness-prediction block`` — because the awk exempts the
  `## T-NNN:` title heading and the plan has no other heading, so no `empty section:` is reported. A
  retry told only "no fitness-prediction block" against a stub re-produces the stub.
- Why it was committed anyway: `[ -s "$plan" ]` and `plan_names_task` both pass on the stub, and
  `iterate.sh:149` ("A second incomplete plan is still a plan") ends the loop. Cost this round: no
  plan-conformance judgment, no §4 asserts authored by the plan, and `plan_prediction: null` — the 5th
  such task (T-005, T-008, T-026, T-032, T-053). Nothing was lost here because the task was 25 lines of
  tests with an acceptance criterion written in it; the same fault on a 300-line task is T-040.
- It is a trend, not a one-off: `planner_attempts: 2` in 4 of the last 6 runs (T-038, T-052, T-039,
  T-040, T-053), and `cmp -s plan-attempt-1.md plan.md` is true for both T-052 and T-053 — the retry
  wrote nothing in either.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/agents/planner.md` (Guidance) | The command that puts the title line on disk is the **head of the first full §1–§9 write**, never a write of its own; §1–§9 with real bodies must be on disk before the first long command. Names T-053's two grace kills and the fact that the checker exempts the `## T-NNN:` heading, so "no fitness-prediction block" is a symptom a stub cannot cure. | A planner that researches first is killed with a stub on disk, and the retry repeats the same stub. |
| `factory/agents/planner.md` (Guidance) | On a retry, check `cmp -s plan-attempt-1.md plan.md` yourself: true means the retry wrote nothing. | A second attempt that only re-measures, committing attempt 1's defects unchanged (T-052, T-053). |
| `factory/agents/retro.md` (Guidance) | A 2-line `plan.md` is the T-040 placeholder fault one step earlier and invisible to the same checker; `cmp` the kept plan; it is an `agent_watch`/`plan_problems` fix under Proposals, not a role lesson. | The next retro blaming the planner's diligence for a watchdog and checker blind spot. |

No `fitness/manifest.json` change: every non-`fixed` gate is already at its floor (`vacuous_asserts`,
`layer_violations`, `import_cycles`, `usize_count`, `history_refs`, `todo_count`, `mutants_survived` at
0; `alloc_untested_files` now ratcheted at 0 by history), and `assertion-density`, `line-length` and
`function-length` are `fixed` style rules. No `factory/lessons.md` change: the fault is planner-only, so
it belongs in that prompt, and the file is at its 150-line limit. No refactor proposed from
`factory/hotspots.sh report . 20`: this task's file (`src/gguf/file.zig`, score 3476) was already changed
in one file in one area, and the top hotspot (`src/quant/dequantize.zig`, 7479) was untouched.

## Proposals

1. **`plan_problems` (`factory/iterate.sh`) should report a plan with no section body.** A plan whose only
   heading is the exempt `## T-NNN:` title line gets one complaint — the missing prediction block — which
   the stub cannot answer. Flag "the plan has no sections" (no `##` heading other than the title, or fewer
   than N non-blank body lines), and treat a second attempt byte-identical to `plan-attempt-1.md`
   (`cmp -s`) as a failed attempt rather than as the plan.
2. **`agent_watch` (`factory/lib.sh`) should not stop a planner whose plan is not a plan.** The grace clock
   arms on *any* non-empty result file; it should arm only once the result passes `plan_problems` (or the
   orchestrator seeds the `PLAN` + title line itself, so the role's first write is a body). One sentence of
   planner guidance is now in place, but the watchdog still trusts a stub.
3. **Record plan defects in `factory/metrics.jsonl`.** Store the residual `plan_problems` count at commit
   next to `planner_attempts` and `plan_prediction`, so "the plan conformance check was vacuous" is a
   visible trend rather than something only the evaluator's Notes mention. `plan_prediction: null` has now
   happened in 5 of 34 tasks with no signal beyond the null itself.
