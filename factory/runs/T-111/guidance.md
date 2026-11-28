## Guidance received 2026-11-28

### T-111: Find why `hc_mix_test` fails in ReleaseSafe

asked: 2026-11-27T23:59:28Z
reason: the planner produced no plan

Run journal: `factory/runs/T-111/20261127T230507Z` (on main once the retro lands). Branch: `factory/T-111-20261127T230507Z`.

#### Question

> the planner produced no plan

#### Answer


Retry. Neither attempt failed for a reason in the task: attempt 1 ended in an engine crash (exit
code -6), which the orchestrator now treats as an engine fault and requeues, and attempt 2 was
stopped by the 900 s idle watchdog. Attempt 2 had already found the failing test and its
`expected 8192, found 0`: start from there.

Write `plan.md` early. From now on the orchestrator nudges at 900 s if the file does not exist yet.
Give every long command a `timeout` of at most 840 s: one above the idle limit kills the session
before the command returns.

