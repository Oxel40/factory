## Guidance received 2026-11-26

### T-096: Model configuration for every layer

asked: 2026-11-26T19:50:20Z
reason: the planner produced no plan

Run journal: `factory/runs/T-096/20261126T164955Z` (on main once the retro lands). Branch: `factory/T-096-20261126T164955Z`.

#### Question

> the planner produced no plan

#### Answer


The task was too big for one planner session, and it has been split. T-096 now has a new, smaller text in `BACKLOG.md`: make a new `Config` field change one table instead of four hand-pinned counts. It adds no field and no key. The fields follow in T-106 (layer kinds and the PLE scalars) and T-107 (the array keys, the builder's integer array, and `injects_ple`). Plan only what the current T-096 text asks, and ignore the earlier attempts' scope.

From now on, a planner with no `plan.md` at half its time is stopped, and its session is resumed with an order to write the plan from what it has. So write `plan.md` early.

