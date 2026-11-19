# Retro — T-010 `inspect` command (20261119T110934Z)

## Outcome

Approved in round 1: one implement pass, every fitness gate green, evaluator APPROVE with three
non-blocking nits, no path violations, stalls or timeouts. 3931 s of agent time (planner 1920,
implementer 1381, evaluator 630) — the only single-round approval of the last six attempts
(T-007…T-010 all needed two, T-008 attempt 1 failed). The plan's `fitness-prediction` matched the
measurement on 14 of 16 metrics; the two misses (`assert_density` 2.4881 → 2.4762, `loc` 5644 →
5674) are both explained by the two asserts the implementer deleted and the comments it added.

## What went well

- The plan's design was compiled *and run against the real 83.6 GB model* in a scratch copy, and
  every function it specified ended up called by `main` and by a test — so T-018's anchoring
  lesson never bit. The evaluator confirmed this mechanically: dropping the cursor/builder anchors
  really does drop the running test count from 114 to 112.
- The implementer refused two asserts the plan dictated, naming the firing edit for each, and the
  evaluator ratified both deletions. Two more plan shapes it caught itself (`@typeInfo` enum
  `field_names`, and dropping its own `@intCast` so 300 arguments answer usage instead of
  panicking). That is lessons.md working in both directions.
- Both roles ran the acceptance command and diffed against the plan's recorded 41-line output
  rather than eyeballing it, and exercised the exit-status paths (`2` for argument shape, `1` for
  a bad path) on the installed binary. §7 declared what it would *not* unit-test instead of
  writing filler tests for it.

## What went wrong

1. **The mutation machinery never ran, and nobody could tell.** `run_fitness` (`factory/lib.sh:324`)
   calls `fitness/run.sh` under `env -i` without `FITNESS_MUTATION_BASE`, so none of the 16
   `fitness.md` files across the 12 attempts has a Mutation section, `mutation_score` has never
   entered `fitness/history.jsonl`, and the evaluator's lesson pointed at a table that has never
   existed. The evaluator therefore hand-planted mutants and reported "12 mutants — 12 killed".
   Re-running the same diff with the shipped tool: **13 mutants, 12 killed, 1 survivor**
   (`src/main.zig:230`, `if (argv.len == 0)` → `!=`) — a line the hand pass never touched, and it
   still survives in the merged code. Root cause: the tool landed in `fitness/` and in the
   evaluator's contract (8cffa29/73ce3f7, ~1 h into the run) but nothing in the orchestrator hands
   it the base revision, and no metric separates "mutation ran" from "mutation was claimed".
2. **Fourth task in a row whose plan dictated vacuous asserts** (T-007 six, T-008 two, T-009 four,
   T-010 two) of shapes lessons.md already names. Why the lesson did not stop it: prose is applied
   late and checked by reading, while the mechanical check for four of those shapes
   (`no-vacuous-asserts`) was merged at 12:00:47Z, mid-run — T-010's `fitness.md` has no such row,
   so neither the planner's scratch run nor the round gate saw them. Cost: three roles spent time
   on them, and the one assert the analyzer cannot see (`assert(path.len > 0)` under
   `parse_args`'s own empty-path guard, `main.zig:245`) shipped as a nit. All 8 vacuous asserts the
   gate now reports are pre-T-010 (`file.zig`, `header.zig`, `tensor_type.zig`) — T-010 added none
   once the implementer deleted the plan's two.
3. **Guessed `@typeInfo` shape again**: the plan knew `@"struct".field_names` and wrote `.fields`
   for the enum. One implementer correction, and the plan's `for (1..n)` panic at `n <= 1` (found
   in its scratch copy, pinned by a test) was still unrecorded for the next task.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` (Evaluator) | Replaced the stale "the Mutation section of `fitness.md` lists the survivors" lesson with the truth (`run_fitness` never sets `FITNESS_MUTATION_BASE`, so the section is absent) and the self-serve command `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mutation" <base>`, measured at 14 s for T-010's 13 mutants, plus the 12-vs-13 evidence. | An evaluator hand-planting only the mutants it thinks of and reporting an unverifiable kill count; the unjudged survivor at `main.zig:230`. |
| `factory/lessons.md` (All roles, Zig 0.17 gotchas) | `@"struct"` and `@"enum"` both give `field_names`/`field_values`, never `.fields`; a range whose start exceeds its end panics with "integer overflow", so `for (1..n)` dies at `n <= 1` — use a `while` over an explicitly-sized index. | T-010's `.fields` correction and the `for (1..used)` panic its tests had to cover. |
| `factory/lessons.md` (All roles, asserts) | Named the four shapes the `no-vacuous-asserts` gate counts mechanically (own value, own definition, restated assignment, comptime twin) and the residue that stays a judgment (a guard restated across a boundary — the nit T-010 shipped). Merged into the existing lesson, no new entry. | Roles treating the gate as the whole rule, or re-deriving by hand which asserts can fire. |
| `factory/agents/planner.md` (Guidance) | The §4 assert bullet now points at the scratch-copy `fitness/run.sh` result: the gate lists each offender as `file:line — assert can never fire (shape)`, so fix them in the plan rather than leaving them in the implementer's deviations. | T-010's two plan-dictated asserts (`1 << 30` compared with `1_073_741_824`; `slots[used - 1].bytes == bytes` two lines under the assignment) reaching round 1 again. |
| `fitness/manifest.json` | **Unchanged.** Every non-fixed gate is already at its tightest honest value (`build`/`tests`/`format`/`parse-errors` `== 1`, `tests` `no_decrease`, `vacuous_asserts` `no_increase` off 8); `assertion-density`, `function-length`, `line-length`, `usize_count` are `fixed` style numbers; a cap on `allocation_sites` (2) would block legitimate M1 loading work, and `vacuous_asserts` `<= 0` would fail today on the 8 merged ones T-023 must delete first. | — |

## Proposals

1. **Orchestrator: give the fitness run the task base.** In `run_fitness` (`factory/lib.sh:324`)
   add `FITNESS_MUTATION_BASE=<base>` to the `env -i` list — the base is already logged at task
   start (`base 0f656dfa0caa`) and `env -i` currently wipes it even when a human exports it.
   Measured on T-010's diff: 14 s, 13 mutants, 1 survivor, so it is free inside a round; the
   whole-tree run T-022 needs plants ~183 and should get its own budget (`run.sh` calls
   `mutate.sh` outside `FITNESS_STEP_TIMEOUT_S`, so nothing bounds it today). This puts the
   Mutation section in every `fitness.md`, starts the `mutation_score` history the manifest already
   declares, and makes every kill claim come from a run instead of a report.
2. **Add `src/main.zig:230` to T-022's survivor list** (found after that task was written):
   negating `if (argv.len == 0) &no_arguments else argv[1..]` survives every test. Either a test
   that reaches `main`'s argv handling or one line explaining why no unit test can reach it.
3. **T-023 should close its own ratchet.** Its acceptance is `vacuous_asserts == 0`; add "and
   `no-vacuous-asserts` moves from `no_increase` to `<= 0` in `fitness/manifest.json`" so the
   cleanup cannot drift back once M1 starts adding asserts.
4. **Lower priority — new measurement for the shape the gate misses**: an assert whose condition
   matches a guard that returns earlier in the same function (T-010's `assert(path.len > 0)` under
   `parse_args`'s empty-path guard). A `vacuous.zig` shape for it would catch the case the
   evaluator only got to nit, but it also fires on the deliberate pre/post pairs across a module
   boundary that are house style, so the humans should decide whether the false positives are
   worth it.
