# Retro — T-157, `20261212T215106Z`

## Outcome

The split of `src/cli/forward.zig` into the walk (581 lines) and the checkpoint report
(`src/cli/report.zig`, 380 new) plus the 55-line ceiling on both files was **approved in one round**,
every gate green: `cmp` byte-identical for `app forward --check` text (5 689 bytes) and `--json`
(11 723), 39 of 39 planted mutants killed, `fn_lines_max` 70 → 65, `tests` 761 unchanged,
`plan_problems: 0`, `plan_prediction_off: 0`. Builder 5 313 s, evaluator 976 s — the shortest
evaluator session of the last ten runs, on a diff of 849 product lines.

## What went well

- **The hotspot-split backlog mechanism paid.** The task came from T-103's retro, and it removed the
  only file that has ever failed `function-length`: `forward.zig` is out of the refactor quadrant
  (`complexity 27`), its report half enters at 58/12, and T-156/T-139 get the room the task asked for.
- **The plan was measured, not typed.** Its §8 `cmp` and mutation rows match `round-1/fitness.json`,
  the fitness fence was re-pasted from the shipped tree (off 0), and the three things the build
  taught it were written into §4/§7 as `Revised during the build:` notes the evaluator could grep
  (all four quoted deviations found their plan line, the T-135 rule holding).
- **The evaluator proved the move instead of reading it**: a normalized per-declaration diff of all
  20 moved declarations, base file → `report.zig`, showing exactly two text changes, plus hand plants
  for the four things the operators cannot reach (both same-`*Writer` and same-slice argument swaps
  at the new call site, the `.verdict` prong, and the `defer` neutered to `_ = &walk;`, killed by
  "leaked 4 allocations"). `## Nits`: None.

## What went wrong

Nothing in the product — no gate failed, no REVISE item, no nit. What went wrong was in the
*report about the tree*, and each case cost evaluator work rather than a round:

- **The move's proof was not in the report.** The evaluator wrote the normalized-diff comparison
  itself. Why: no prompt asks the role that moves code to show the move; the byte-identical `cmp` was
  treated as the evidence, and it covers only the paths one command reaches — the printers and the
  capture readers that `--check` runs, not `read_route`'s windows or the free ordering, which the
  hand plants had to reach.
- **A changed file named by nobody.** `src/ops/compare.zig:3` re-points its doc comment at
  `cli/report.zig`; `plan.md` §3 has no row for it and neither does the report's `## Files changed`.
  Root cause: the re-point grep was run late (it is in the report's Concerns) and its hits never went
  into the plan's file table, which is what the next split reads to know what a move touches — and a
  file the report omits is a file the orchestrator's path check and a human's review never saw.
- **`## Concerns` states the tree wrongly**: `Checkpoint`, `Stage`, `Route` and the five checkpoint
  names "are now `pub`". `Route` and the names are `const`, as at the base. Same root cause as the
  missing row: the inventory was written from memory; nothing in the report's sections is checked
  against the tree except its numbers.
- **A plan correction was itself an unmeasured claim.** §7's note replaced "the two
  `checkAllAllocationFailures` rows" with "three tests call it over this command"; `forward_test.zig`
  has three calls but only one is over the command (`:1937`; `:637` is `write_report`, `:1964`
  `ple_run`). A `Revised during the build` line is a new claim, and it entered `plan.md:126`.
- **`fuzz_edges` 867 (plan fence) vs 840 (round).** Not a role error: the fuzzer's edge count varies
  per run and `factory/iterate.sh:1514` already excludes `fuzz_edges` from `plan_prediction_off`.
  No change made.

## Changes made

- `factory/lessons.md`, Implementer — one new lesson: *a move is proven by a diff, not by reading*
  (each moved declaration's base text against the new file, `pub` and the qualification stripped,
  pasted; those hunks are the Deviations), `Files changed` is `git diff --name-only <base>` plus the
  new files, and every name in `Concerns` is grepped in the shipped tree (T-157). Prevents: a split
  round resting on one command's output, a re-pointed file in no table, and a wrong `pub` inventory
  reaching the next task as a fact. Directly reusable by the queued splits T-141 and T-142.
- `factory/lessons.md`, compressions to stay at the 1800-word cap — **no rule removed**, only wording
  and duplication: the `0x4E80_0080` cast example (it stands verbatim in `factory/agents/builder.md`),
  the "a cached run prints the first half only" aside, the `Ported from …` example, and five bullets
  reworded shorter. Two Planner bullets' appendix wording ("the scratch copy that holds every
  appendix") was dropped: the builder pipeline writes no appendices (`plan_files_applied: 0` in every
  run since T-134).
- `fitness/manifest.json` — **no change**. `fn_lines_max` fell to 65 but `function-length` is
  `fixed: true` (the style contract); `comment_ratio` 0.305 against a 0.307 ceiling has no margin to
  take; `forward_routes_matched` (3) stays advisory because T-139 changes what runs after layer 0.

## Proposals

1. **A mutation operator that neuters a resource free** (fitness/analyzer). `statement-delete` on
   `defer walk.deinit(gpa);` is invalid — `error: local variable is never mutated` — so a leak cannot
   fail the gate: 14 of 53 generated mutants were invalid this round, and the only pin on the free
   the split moved into `walk_and_report` was the evaluator's plant (`→ _ = &walk;`, killed by
   "leaked 4 allocations"). An operator that replaces a `deinit`/`free` call with a no-op read of the
   same variable would make leaks killable by the gate; and the mutation report should name which
   invalid mutants have that shape.
2. **Note files the plan's §3 never names** (factory/iterate.sh). The orchestrator already holds the
   base hash, the plan and the diff: print a `plan_problems`-style line for every `src/`/`tests/`
   file in `git diff --name-only <base>` that no §3 row names, and the same against the report's
   `## Files changed`. T-157 needed an evaluator to notice `src/ops/compare.zig` at all.
3. **Backlog: split `src/model/reference.zig` the same way, by moving its tests out.** It is now the
   top remaining refactor hotspot with no split task (1 011 lines, 4 of the last 20 tasks, 1 013
   lines changed, complexity 71, coupled with `src/cli/forward.zig` in 4 tasks); about 350 lines of
   readers sit above ~660 lines of tests and their capture fixtures in the same file. Moving those to
   `src/model/reference_test.zig`, as T-108, T-120 and T-126 did for their files, would make the next
   capture family (T-139, T-156) a one-file change. T-141 and T-142 already cover
   `src/model/testing.zig` and `src/cli/forward_test.zig`.
