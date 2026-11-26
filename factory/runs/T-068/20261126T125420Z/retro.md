# Retro: T-068 — Kill or claim every surviving mutant in the GGUF cursor, header and tensor types

## Outcome

Approved in one round, every gate green on the first fitness run. The task's named-file mutation pass
kills 46 of 46 mutants in `src/gguf/cursor.zig`, `header.zig` and `tensor_type.zig`, so nothing went
to `tests/equivalent_mutants.jsonl` (still 12 lines) and the whole shipped diff is one 48-line test
block in `src/gguf/model_files.zig` — the pin T-060 proposal 1 asked for, which makes
`.f32` → `.f16` at `src/gguf/testing.zig:34` fail one test where it used to pass every one.

## What went well

- The plan was measured, not drafted: Appendix A replayed byte-identically onto a pristine copy of
  the base (C.9), and the evaluator's own diff of the shipped `+` lines against the fence found them
  identical. Every number the plan quoted reproduced under a second hand — 46/46, the 17 and 22
  failure counts, and the `import_cycles: 2` that forces the pin's file.
- The implementer changed no line of the plan's code and still found a plan-side error: Appendix C.4's
  "19 tests fail in that run: the two other readers" is 3, measured by the implementer and by the
  evaluator. (Plan-side number noise of this kind cost a Deviation line and no round; the humans have
  twice declined to build a checker for it, so it stays the implementer's pass.)
- The evaluator did the verification the gates cannot: it re-ran the acceptance mutation pass itself
  (46/46, 7 invalid, 478 s) instead of trusting the report, got the per-file mutant counts from the
  generator (`analyzer --mutants`, seconds), and hand-planted six mutants the tool cannot reach on a
  test-block-only diff. Plant 4 (`file.bytes[first - 1 ..]`) shows the byte-comparison pin covers
  something the length pin does not — that is the round's real evidence.
- Change locality is as good as it gets: 1 file, 1 area, 48 lines, no `build.zig` coupling. Nothing
  here came from the churn table, so no refactoring is proposed.

## What went wrong

1. **The gate that should have measured this task's acceptance measured nothing.** The diff touches
   only a test block, so the round's pass planted 0 mutants and `no-surviving-mutants` read
   `vacuous: no mutant planted` (`round-1/fitness.json`: `mutants_generated: 0`, `seconds: 1`);
   `metrics.jsonl` records `"mutation": null`. Because no artifact holds the acceptance number, three
   roles reproduced it: 7 mutation passes, 2 565 s of the 6 052 s session for a 48-line diff. Root
   cause under that: no budget rule for a *named-scope* pass. The planner ran the combined call
   (564 s) and then one call per file (512 + 37 + 20 s) for a per-file breakdown the generator gives
   for free; the implementer re-ran the task base (462 s) although the plan's base-tree run is that
   evidence already. A named pass is ~15 s per mutant, each a fresh `zig build test`, so splitting it
   re-pays the whole budget.
2. **The plan dictated a false sentence into the tree** — the run's one nit, authored by the plan and
   copied verbatim: `every other test that builds it asks open or a caller of it for an error
   (MissingKey, FileNotFound, TensorOutOfBounds)`. Only two other tests build the shared fixture
   (`src/cli/inspect.zig:240`, `src/cli/dequantize.zig:210`) and they expect `MissingKey`,
   `TensorNotFound`, `RowOutOfRange`; `FileNotFound` and `TensorOutOfBounds` belong to other fixtures
   in `model_files.zig` itself. Root cause: the set was named from memory of a file rather than from a
   grep of the fixture builder's call sites — the same "property attributed to the wrong nearby
   sibling" family as T-088's `ops_test.zig` nit and T-094's template nits, and still invisible to any
   checker.
3. **`HEAD` again.** §6 steps 1 and 7 dictated `mutate.sh … HEAD` although `plan_files_applied` had
   already committed Appendix A, so both commands were unsatisfiable as written; the implementer
   deviated correctly (Deviation 1) and the evaluator spent a paragraph auditing it. This is the shape
   the lessons already name and the open T-067 proposal 1 asks the humans to close — it recurred the
   very next run.
4. **The task's allowed-paths list excludes every file that can hold the pin.** `src/gguf/testing.zig`
   importing `model_files.zig` measures `import_cycles: 2` (gate `<= 0`), and a test under `tests/`
   needs a new `build.zig` module, which §9 forbids. The placement was forced into
   `src/gguf/model_files.zig`, and three roles each spent a probe re-measuring the same gate. Root
   cause: human-owned task text (T-060 proposal 1 named only the two files the gates reject).

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner, the dictated-comment lesson) | new clause in the quantifier/sentence family: a set named by what its members *share* is settled by grepping that builder's call sites for what each one expects | the round's only shipped false line (`src/gguf/model_files.zig:1138-1139`) |
| `factory/lessons.md` (new bullet before `## Implementer`) | a named-file mutation pass is **one** call over all named files with `MUTATION_BUDGET_S` sized to it, the per-file picture comes from `analyzer --mutants <file>`, and it runs once per tree per role — the plan's run is the task base's evidence, the implementer's is the shipped tree's | 1 031 s of the 2 565 s this session spent in mutation passes (the planner's three single-file runs, the implementer's base re-run) |
| `fitness/manifest.json` | none. Everything ratchetable is a `fixed` TigerStyle number or already a hard zero, and `mutants_survived` cannot be tightened on a diff the tool cannot reach | — |
| `factory/agents/*.md` | none: `planner.md` sits at 9 098 of the 9 100-word cap, and both lessons ride into every role's prompt through `factory/lessons.md` (`factory/lib.sh:263`) | — |

## Proposals

1. **Run the task's named mutation scope inside the round, the way `golden-regen` runs an acceptance
   clause.** For a mutation-scope task (`no-surviving-mutants` vacuous at 0 planted) the acceptance
   number exists only in role reports, so planner, implementer and evaluator each paid ~500 s for it
   and `metrics.jsonl` keeps `"mutation": null`. Suggest: a machine-readable scope line in the task
   text (e.g. `mutation-scope: src/gguf/cursor.zig src/gguf/header.zig src/gguf/tensor_type.zig`) that
   the orchestrator passes to `run_fitness` as `mutate.sh`'s named files with `FITNESS_MUTATION_BASE`;
   `round-N/fitness.json` then holds `mutants_planted/killed/survived/invalid` for the whole scope once,
   and the roles verify rather than reproduce. Needs a time budget decision (~500 s for three files).
2. **Evidence for the open T-067 proposal 1** (print the plan-apply commit as the "before" revision;
   flag a plan that dictates `git show HEAD:` or `mutate.sh … HEAD` after its own appendices were
   applied): T-068 recurred one run later — §6 steps 1 and 7 both named `HEAD`, both were unsatisfiable
   once `plan_files_applied: 1` landed, and they cost a Deviation plus an evaluator audit paragraph.
3. **Task-text wording for shared-fixture pins.** An acceptance list naming only `tests/` and the
   fixture's own file is unsatisfiable when the fixture's reader lives in a higher module: pinning
   `src/gguf/testing.zig`'s element type through `model_files.open` fails `no-import-cycles`
   (`import_cycles: 2`, measured twice) unless the test sits in the lowest module that reads the
   fixture. Word such an acceptance as "the lowest module that reads the fixture", or let the pin land
   wherever the layering gate allows.
4. **The standing `citations_bad` checker is still unbuilt** (accepted T-079, T-080, T-083, T-087,
   T-092; scope noted T-094). T-068's nit is another case that is not a `path:NNN` citation: a claim
   enumerating what the *other members of a named set* expect, refuted by grepping the set's call
   sites. If the checker validates only line numbers, it will keep missing these. The nit's own fix
   (replace the parenthetical with `MissingKey`, `TensorNotFound`, `RowOutOfRange`) is queued by the
   harness's nits-followup, not here.
