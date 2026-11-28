# Retro for T-115: Comments in the golden test harness (20261128T125030Z)

## Outcome

The planner read the entry, measured it at the base `6fd5b65`, and answered `NEEDS_GUIDANCE`: the
eight-file list is 4 488 base lines against the ~2 000 cap the planner prompt sets after T-114, and
two acceptance clauses cannot both hold because 11 of the 24 `path:N` citations sit in string
literals, which "change no code" forbids touching. No round ran, nothing was fenced, and
`factory/questions/T-115.md` now holds four questions, each with a recommended answer and the
command that measured it. T-115 is `status: blocked` in `BACKLOG.md` pending a human reply.

## What went well

The block was cheap and complete: 871 s of planner time, one attempt, 0 rounds, 0 implementer and
evaluator seconds, against T-114's measured cost for the same file-list size (two planner attempts,
4 030 appendix lines, three rounds, 5 027 evaluator seconds). The question file is answerable in one
reply: a per-file table (base lines, comment-only lines, citations, citations inside literals), a
three-way split whose sums match the table and keeps the `@import`-coupled harness files together,
and the clause-1 rewrite as a runnable command. It separated blockers from non-blockers (the
`hc_mix_test.zig:401 → sample.zig:355` cross-file pointer, the "about 350" preamble) and listed the
facts it would plan with, so an answer of "yes, one task as written" still leaves a planner that has
already measured the tree. It also ran `fitness/symbols.sh` and `fitness/run.sh` at the base and
reported `symbols_bad 1` outside the list, which makes one task clause vacuous rather than silently
unmet.

## What went wrong

- **A proposal that decides a backlog entry's size does not stop that entry being started.** T-114's
  proposal 1 (filed 12:37Z, `status: open`) asks for exactly this split of T-115…T-118 by base-line
  size; T-115 started 13 minutes later with all eight files. So this run bought nothing the proposal
  had not already bought at 12:37Z except a measured per-file table. Root cause is the loop's task
  pickup, not a role: no role may edit `BACKLOG.md`, and answering the split itself would be the
  factory deciding a human-owned task boundary.
- **The six sweep entries are one copied template, so one wrong clause pair and one wrong number sit
  six times.** Clause 1 (`grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0) and clause 3
  ("Change no code … identical at the base") are identical in T-112…T-118, and the needle tables that
  make them collide are in the golden test files: 11 of 24 in T-115's list, 3 of 13 in T-116's
  (`ple_rows_test.zig:513, 517`, `router_test.zig:575`). The preamble's "about 350" is measured 123
  tree-wide, and "Fix every name `fitness/symbols.sh` lists in these files" names one bad symbol
  (`src/cli/inspect.zig:134 dual_hidden_size`) that is in no sweep list but T-118's. T-116, T-117 and
  T-118 measure 3 701, 4 227 and 7 984 base lines, all over the same cap, so three more identical
  blocked runs are queued unless the text changes.
- **`line_citations` cannot express what a sweep is allowed to change.** `fitness/run.sh:252` greps
  the pattern out of every Zig source, so prose citations and README-needle data are one number; the
  acceptance's "line_citations falls" and the `no_increase` gate therefore track a quantity that
  mixes a style debt with a test pin. This is why the contradiction was invisible in the manifest and
  only surfaced when a role ran the clause's own command — which is the right place, but it costs a
  blocked run each time.
- Nothing here is an engine, watchdog, plan-fictions or appendix-apply event: `planner_attempts 1`,
  `plan_problems null` (a `NEEDS_GUIDANCE` plan is not a truncated plan), 0 stalls, 0 timeouts,
  0 path violations.

## Changes made

- `factory/agents/planner.md`, "A comment sweep's fences": the pricing bullet now asks the question
  to carry the split's per-task base-line sums, and a new bullet requires running each acceptance
  clause's own command over the task's file list at the base, classifying every hit as comment or
  string literal, and answering `NEEDS_GUIDANCE` when two clauses cannot both hold instead of
  silently picking a reading. Prevents: a T-116 plan choosing one clause, implementing it, and
  failing its own acceptance at evaluation — the one outcome worse than a block, and reachable by a
  planner that never ran the grep itself.
- `factory/lessons.md`, "Comments": a `path:N` inside a **string literal** is data, not a comment —
  the needle tables of `tests/golden/*_test.zig` pin the generated `ops/README.md` sentence by
  sentence, so deleting or renumbering one deletes a pin and no gate sees it (T-115: 11 of 24; T-116:
  3 of 13). Prevents: an implementer cutting a live pin to satisfy an acceptance grep, and an
  evaluator nitting a citation that is the test's whole point.
- `fitness/manifest.json`: none. No round reached fitness, and no measured metric came out of this
  run to ratchet.

## Proposals

1. **Answer `factory/questions/T-115.md` and pre-split T-116, T-117 and T-118 the same way** (a
   re-filing of T-114 proposal 1, still open). Measured base lines per entry: T-115 4 488 over 8
   files, T-116 3 701 over 8, T-117 4 227 over 12, T-118 7 984 over 16 — every one above the ~2 000
   cap the planner's own rule sets after T-114 and T-113. Four blocked runs at ~900 s each, or one
   editing session on `BACKLOG.md`. The planner's recommended T-115 split is 1 479 / 1 976 / 1 033
   base lines; the answer can be "yes" plus the same shape for the other three.
2. **Rewrite acceptance clause 1 in all six sweep entries, and fix their preamble.** Recommended
   wording (the planner's): "the citations in the *comments* of each listed file fall to 0",
   `grep -E '(^|[^"]).*//' <file> | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` prints 0, with
   clause 3 ("change no code") holding and the needle strings staying as data. Two related text
   fixes in the same entries: the preamble's "about 350" citations is a measured 123 tree-wide
   (`fitness/run.sh`), and the `fitness/symbols.sh` clause is vacuous for T-115 and T-116 — the one
   bad name is `src/cli/inspect.zig:134 dual_hidden_size`, T-118's. Also note clause 1's pattern
   misses the six bare `:N` needles (`ops_test.zig:540`; `dense_attn_test.zig:1005-1007, 1010-1011`),
   so the acceptance under-counts whichever way it is read. If instead whole-file grep 0 is wanted,
   say so and split it out as its own code task: 17 needle sites in T-115's files plus the same class
   in T-116's, rebuilt at run time with `std.fmt.bufPrint` to keep the pin.
3. **Split `line_citations` in two in `fitness/run.sh`** (advisory row first): citations in comments
   and citations inside string literals, blanking literals the way `comment_ratio` already does at
   `fitness/run.sh:257`. That is the measurement the sweeps' acceptance and the `line-citations` gate
   mean, it makes the clause collision a table row instead of a planner discovery, and it costs no new
   tooling — one function that already exists next to the one being changed.
4. **Process: an accepted or open proposal about a backlog entry should change that entry before the
   loop reaches it.** T-114's split proposal was filed at 12:37Z and T-115, unsplit, started at
   12:50Z. Either the humans apply the split when they accept such a proposal, or the orchestrator
   leaves a task in place when `factory/proposals/` holds an open entry naming it and the task's file
   list exceeds the planner's fence cap. The second is an orchestrator change and only worth it if
   proposal backlog keeps outpacing the loop, which `factory/proposals/` (20 files, several `open`)
   suggests it does.
5. **No hotspot refactoring from this run.** `factory/hotspots.sh report . 20` leads with
   `src/model/config_test.zig` (4 tasks, 1 832 lines changed) — already T-119's proposal 3 — and its
   two golden-test rows (`gdn_step_test.zig`, `dense_attn_test.zig`) are in T-115's list only as
   sweep targets; the coupling that would make a sweep local (one owner per generator's citations,
   one op table) is T-086 proposal 2 and T-088 proposal 3, deferred by the humans until M3. Do not
   open a third.
