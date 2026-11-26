# Retro T-092 — One table for the golden op set

## Outcome

Approved in one round, every gate green: the nine golden ops moved into one table
(`tests/golden/ops_table.zig`) and every Zig copy of their names, case kinds, lengths and byte total
now reads from it, with the README's total summed by `run.sh` instead of typed by a `.c` file; 381
diff lines over 14 files, all `tests/golden`, 439 tests (438 before), `plan_problems` 0, no stalls,
timeouts or path violations; 3032 s planner, 2041 s implementer, 1006 s evaluator. The orchestrator
applied both appendices as code (`2 applied, 0 not`), so round 1 was corrections and verification:
the implementer's six Deviations were all real plan errors, and the evaluator re-measured all six by
grep rather than accepting them.

## What went well

- The plan's appendices were whole-file and whole-diff pastes that applied and reproduced every
  `.bin` byte: the nine sha256s at the base equal the nine after, the README diff is only the two
  removed clauses and the generated sentence, and no probe was left in the tree.
- The implementer's deviation pass is now the factory's main defence over prose and it worked again
  (six plan-dictated false lines caught and replaced before reporting, each quoted with the grep that
  refutes it), and its mutation discipline was right for a diff the tool refuses: `mutate.sh` planted
  nothing, so it hand-planted nine in `$TMPDIR` — including the one survivor the plan dictated
  (`total += item.bytes.len` → `total += 0`, 439/439 green), which it then deleted.
- The evaluator did not trust the vacuous `no-surviving-mutants` gate, said so in Notes, and
  substituted six hand plants of its own, one of which (the missing `.bin` in `run.sh`'s sum) became
  nit 1 — the only surviving plant of the round, and it is the plan's line, not the implementer's.
- `plan_prediction` was near-exact (`tests` and `usize_count` exact, loc +7); the plan's own
  Assumptions section reasoned correctly about the mutation pass, choosing a sentinel over a `@panic`
  because it measured the statement-delete mutant on the panic.

## What went wrong

1. **Two of the plan's measured facts were not measured, and one of them is unfalsifiable.** The
   header declares "Every number below was measured in this session ... base commit `16047e2` = the
   task base": no object `16047e2` exists in this repository (the task base is `2a24c6c`), and §6
   step 4 dictates `ops_test.zig 683 -> 647` and `sample.zig 337 -> 334` where the base tree holds
   **625** and **591**. Why did nothing see it? `plan_problems` checks an appendix's stated
   `(N lines)` against its fenced block, but a §6 *before* count and a base hash are prose, and the
   implementer's Deviations list is scoped to what it changed, so the pair only surfaced in the
   evaluator's Notes — spent measuring it by hand. Root cause: a plan that asserts its own provenance
   in words rather than pasting the command that fixes it.
2. **A shell number the plan dictated had an untested failure path, and it shipped.** `run.sh`'s new
   sum loops `ops_gen` and `$((bin_bytes + $(wc -c < "$out_ops/$op.bin")))`; `set -euo pipefail` stops
   neither the failed `wc` nor the wrong count, so a name in `ops_gen` with no `.bin` leaves the total
   at its old value, writes "The 10 .bin files ... cost 2837244 bytes in all." into the committed
   README and exits 0. Every §6 check in the plan was the happy path (`git status` clean, the grep
   count, the probe with a *copied* file), so the probe never broke an input. The Zig side catches the
   bad document afterwards (`ops_test.zig:167`), one commit too late.
3. **`ops_gen` is not the list that owns the set.** The plan's doc comment and `run.sh`'s comment both
   credit it with the file count, but the files are written by two later loops (`run.sh:218`,
   `:222`) that name the same nine again — which is exactly the shape that makes nit 1 silent, and the
   task's own wording ("a name in `run.sh`'s `ops_gen` list") invited it. Covered by the standing
   "name the set a count covers" lesson, so no new lesson; the comment fix is the nits task.
4. Not a role failure, and the third run in a row worth recording: **the mutation pass plants nothing
   on the diffs this area produces.** Here `mutants_generated: 0` ("only test blocks, `comptime`
   blocks, `/// Test helper` bodies, declarations and asserts changed"), so `no-surviving-mutants`
   passed on nothing while the task consisted of a *data table* — the two plants that matter
   (`.op_id = 2` → `6`, two rows' `file_bytes` swapped) exist only because a role hand-planted them.
   T-091 planted 4, T-077 7, T-092 0; the operator set (`fitness/analyzer/src/mutants.zig`) treats a
   declaration as untouchable.

## Changes made

- `factory/lessons.md` (Planner, "nothing the plan declares may be inert" / every literal is output):
  a §6 `path 683 -> 647` pair is two `wc -l` outputs, the before side from `git show <base>:path |
  wc -l`, and the provenance header takes `git rev-parse --short HEAD` rather than a remembered hash —
  with T-092's numbers as the case. Prevents: a plan claiming measurements it did not take, and the
  evaluator paying to re-audit them.
- `factory/lessons.md` (Planner, "no harness proves anything until an input is shown *reaching* what
  it guards"): the reverse probe for a shell-computed number — break the input and show the run
  *stop*, because `set -euo pipefail` catches neither a `$(wc -c < "$missing")` inside `$(( ))` nor a
  list that is not the set (T-092's `run.sh`, exit 0, wrong total committed). Prevents: nit 1.
- `factory/lessons.md` (Evaluator): the tool's blind spot now names the third case — an all-test diff
  plants only container-scope constants, and a **declarations-only** diff plants nothing (T-092: 0
  planted, `no-surviving-mutants` passed on nothing). Prevents: an evaluator reading that gate as
  evidence on a refactor.
- No new lesson for nit 2 or for Deviations 2, 4, 5, 6 (a set-count claim, two prose facts about the
  embeds, a `build.zig` row read wrong, an appendix's "143 lines" against 149): the count, quantifier
  and `wc -l` clauses already cover them, so re-stating them would only cost the file its budget. The
  file stays at exactly 150 lines; the two additions were paid for by compressing wording only (word
  count went up, no rule removed).
- No `factory/agents/*.md` change: every role did its job this round; the defects are truth-of-prose
  in the plan, which lives in the lessons.
- No `fitness/manifest.json` change. Every gate is already at a hard zero, a trend, or `fixed`
  (`function-length`, `line-length`, `assertion-density`, `explicit-int-sizes`). The one candidate,
  `fuzz-coverage` as a gate, is refuted by this round's own logs: the same tree printed
  `fuzz_edges` 843 in the orchestrator's run and 899 in the implementer's, so it stays a trend; and
  `mutants_planted >= 1` would fail a legitimate comment or declaration sweep, which this round
  legitimately was.

## Proposals

1. **`plan_problems` (`factory/iterate.sh:231`): two more measured document checks.** (a) A commit
   hash the plan names as its base must exist (`git cat-file -t`) and equal the task base the
   orchestrator holds; (b) for every "`path` N -> M" line-count pair in §6, `git show <base>:path |
   wc -l` must equal N. Both are one command each, in the checker that already compares an appendix's
   stated `(N lines)` to its fenced block. T-092 would have failed both (`16047e2` is no object here;
   625 and 591, not 683 and 337) at zero implementation cost, and the false provenance line is what
   makes the plan's other numbers unauditable.
2. **A value-perturb operator over container-scope *data* declarations** (`fitness/analyzer/src/
   mutants.zig` — the line-eligibility rule that currently excludes declarations). The last three
   golden-area rounds planted 4, 7 and 0 mutants, and this task's whole diff is a table of rows: the
   plants that decide it (a row's `op_id` changed to a sibling's, two rows' `file_bytes` swapped) were
   hand-written by the implementer and the evaluator. Same operator family as the existing constant
   perturb, one eligibility rule wider; the metric set (`mutants_*`) is already reported. Related, and
   cheap: when `mutants_generated == 0`, the fitness table should mark
   `no-surviving-mutants` as vacuous rather than printing `pass`, so a human reading the row is not
   misled — today only the evaluator's prose says so.
3. **Orchestrator: name the run directory for the roles, and reject a report elsewhere.** The
   implementer's compacted prompt summary named `factory/runs/T-092/20261126T002622Z/round-1/
   implementer.md` while the run directory is `20261126T002221Z`; it wrote the correct file, but a
   report at a stale path is invisible to `iterate.sh` and would count as an empty round. Pass the
   path as an environment variable in every role prompt, and treat a missing report at the expected
   path as an empty round even if one exists somewhere.
4. **Backlog: one list for the golden test modules.** `build.zig` is now the only fact T-092's
   acceptance leaves hand-edited per new op (`golden_modules`, `build.zig:77-90`, twelve rows keyed on
   test files), and the coupling table still pairs `build.zig` with `tests/golden/ops_test.zig` and
   `tests/golden/sample.zig` in 8 of the last 20 tasks; the plan's Deviation 5 shows the planner
   getting that row's purpose wrong (it keys on a *test* file, not an op). Worth a human look at
   whether those rows can come from a configure-time directory walk, since it changes the build graph
   and interacts with the `registered-files` and `referenced-files` gates. The two nits themselves
   (the `run.sh` missing-file guard, the comment crediting `ops_gen` with the set) belong to the
   nits-followup task, not here.
5. **The standing `citations_bad` checker** (accepted in T-079, T-080, T-083, T-087) is still unbuilt;
   this round shipped no citation nit — Deviation 1 was a *symbol* (`sample.OpCase.max_op_id`, no such
   constant), caught by the implementer's own grep — so there is no new evidence for its scope either
   way.
