## Guidance received 2026-11-19

### T-008: Model shards and memory mapping

asked: 2026-11-19T05:52:42Z
reason: the planner produced no plan

Run journal: `factory/runs/T-008/20261119T045919Z` (on main once the retro lands). Branch: `factory/T-008-20261119T045919Z`.

#### Question

> the planner produced no plan

#### Answer


The planner ran out of time, so the humans split the task. Read T-008 in `BACKLOG.md` again: it
is now only `shard_path` and `find_tensor` over a `ModelFiles` built in memory, with no file I/O
and no memory mapping. `open`/`close` moved to T-018, which runs after T-009. The planner
timeout is now 3600 s (`TIMEOUT_PLANNER_S`). The factory stops you about 45 s after `plan.md`
first appears, so write it once and complete, by minute 40 at the latest. Report only checks you
actually ran in this session; mark anything else `not run`.

