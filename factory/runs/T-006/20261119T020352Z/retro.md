# Retro for T-006: GGUF test builder (attempt 20261119T020352Z)

## Outcome

Approved in one round; every fitness gate passed on the first measurement and the plan's
`fitness-prediction` matched the measured tree exactly (`fn_lines_max` 40, `line_length_max` 98,
`assert_density` 2.74 → 2.738, `tests` 65). The one defect was upstream of the code: the planner's
**first attempt exited status 1 with no `plan.md`** after 7 minutes, so the planner phase ran twice
(2281 s, its longest ever) before a single line of design existed.

## What went well

- The plan was the best of the six: every byte offset, entry size and file length (24/72/108/183/233/273/288,
  644) was measured in a scratch copy, and its 20 mutation claims were honest — the evaluator ran
  its own 20 mutants, killed all 20, and independently confirmed the two survivors were exactly the
  precondition asserts §7.10 declares unobservable. §7.10 pre-empted the evaluator's usual
  "untested assert" objection by naming the mutants and forbidding the wrong fix.
- The implementer's only deviations were forced and declared: named counts instead of inert literals
  (the T-004 "nothing declared may be inert" lesson applied by the implementer itself), `@as(u64, …)`
  casts for `expectEqual`, and comment rewording to hold 98 columns. The evaluator verified each.
- The new file is the parsers' mirror (`put_int`/`put`/`put_string` are `cursor.zig`'s readers
  reversed), so the round-trip test checks this repository's bytes against itself with no golden file.

## What went wrong

1. **The planner wrote the plan into its reply instead of into the file.** Session
   `2026-11-19T02-03-59-111Z…`: 16 tool calls, all `read`/`ls`/`bash` reads, no `write`, then a final
   message asserting "Plan written to `…/plan.md` (last action; verified by compiling … in a scratch
   copy)". `run_agent` returned 1 (no result file) and `plan_phase` retried. Why the model believed
   it: the contract says "Writing it is your last action", which it satisfied in spirit, and nothing
   in the prompt or the harness proves the file exists. Cost: 7 min of the 2281 s plus a cold restart
   of the design work; absorbed silently — `metrics.jsonl` records `stalls: 0, timeouts: 0`.
2. **That same attempt reported a stale baseline as measured.** It quoted "current tree:
   `fn_lines_max` 41, `assert_density` 2.5, `tests` 42, `loc` 1589" — numbers from an older task's
   row in `factory/metrics.jsonl` (the T-004 tree was 1526/42), not from the tree it was planning
   against (40, 2.903, 56, 2212). A plan built on that baseline would have predicted the wrong
   headroom for the density and length gates. The scratch-compile guidance was followed by attempt 2,
   so the failure mode was reading history instead of measuring, not estimating.
3. Nothing in the product: no fitness failure, no path violation, no revise round, no surviving
   mutant. The two evaluator nits (a mis-quoted `finish(example_alignment, …)` in the implementer's
   deviation list; `finish` callable twice on one builder) are bookkeeping and future scope.

Trend note: planner time has climbed every task (1020, 841, 1785, 930, 1816, 2281 s) while rounds
stayed at 1–2. That is mostly plan quality paying for itself — T-006's plan is 483 lines and the
implementer needed 825 s and zero revisions — but this run shows the phase has no cheap protection
against a no-output attempt, and `metrics.jsonl` cannot see one.

## Changes made

- `factory/agents/planner.md` (Guidance): the plan is the file, not the reply — call the write tool,
  then stop. Prevents: item 1's silent 7-minute re-plan.
- `factory/agents/planner.md` (Guidance): baseline metrics come from measuring the current tree in
  this session, never from a `metrics.jsonl`/`history.jsonl` row. Prevents: item 2's wrong gate
  headroom.
- `fitness/manifest.json` (ratchet, both verified green on the merged tree, `ratchet.sh` clean):
  - `assertion-density` `>= 2.2` → `>= 2.5`. The floor sat below every tree value ever measured
    (2.6, 2.72, 2.64, 2.90, 2.74), so the assertion rule was enforced only in the negative; a
    drift down to 2.2 across three test-heavy tasks would have passed silently. Prevents: slow
    density erosion passing unremarked.
  - `explicit-int-sizes` advisory → gate (`usize_count` `no_increase`, measured 0 for six tasks and
    2725 lines). Prevents: `usize` entering at a std boundary and, once there, being copied by the
    next task's template lookup; the advisory note assumed pressure that never appeared.
- Not changed: implementer and evaluator prompts — both were at or above standard, and the
  evaluator's independent mutation campaign is now the strongest evidence in the run.
- `factory/lessons.md`: no change (64 lines). Both new rules are planner-specific and went into that
  agent's Guidance.

## Proposals

1. **Make a missing result file visible and cheap to retry** (orchestrator, `factory/iterate.sh`,
   `factory/lib.sh`): `plan_phase`'s retry prompt does not say why attempt 1 failed, so the retry
   re-does the reading; and `metrics.jsonl` has no per-role attempt count, so a 7-minute no-output
   exit is invisible in the trend (this run reads `rounds: 1, stalls: 0, timeouts: 0`). Ask: pass
   the failure into the retry prompt ("attempt 1 exited with no `plan.md`; write the file first"),
   and record `planner_attempts` / `implementer_attempts` per task.
2. **Re-upvote T-004 and T-005 proposal 1: `mutants_planted` / `mutants_killed` in `metrics.jsonl`.**
   T-006 has 20 plan-claimed kills and 20 evaluator-observed kills, both in prose only. The metric
   would make "plan claims kill X, nobody ran X" (the T-005 two-round cause) comparable per task.
3. **T-007 task text must own `general.alignment`** (re-upvote of T-005 proposal 1, still open, and
   now load-bearing for this task too): `builder.finish(alignment, data)` calls
   `tensor_info.data_start`, whose only guard on a file-derived `alignment` is `assert(alignment > 0)`.
   A loader that passes `general.alignment == 0` panics the process. BACKLOG.md text is human-owned.
