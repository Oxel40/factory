# Retro — T-060 (One GGUF test fixture for every area that opens a model file)

## Outcome

Approved in round 1: the three byte-identical copies of the one-shard GGUF fixture moved into
`src/gguf/testing.zig`, 193 product lines over 5 files, every gate green at the first fitness run and
`plan_problems` 0 on the planner's first attempt (1516 s / 795 s / 796 s). No gate and no metric
regressed (`loc` flat at 13280, `tests` 251 → 252, `assert_density` up as a copy was removed). The only
defect found was one the evaluator measured by hand, and it predates the task.

## What went well

- The plan's own measurements reproduced exactly: §3's numstat pairs (`12 34`, `10 31`, `4 0`, `9 32`,
  `61`) and every §6 `grep -c` / `wc -l` / `awk 'length > 100'` Check came back as the plan stated, so the
  evaluator's conformance section was confirmation rather than reconstruction.
- The evaluator treated a vacuous gate as vacuous: `mutants_planted 1` on ~97 changed lines (the rest are
  test blocks, imports and `/// Test helper` bodies), so it hand-planted 10 in a writable copy and judged
  each — including the one plant that survived.
- The implementer did not quietly fix the plan's self-contradiction (Appendix A's paste vs its own counts):
  it took the measured `wc -l` Check as the claim, kept the dictated lines verbatim, and reported the
  mismatch with the command that measured it. That is the behaviour the lessons ask for, and it cost no
  round.

## What went wrong

1. **The run's one real finding nearly disappeared.** The evaluator measured a surviving mutant — `.f32`
   → `.f16` at `src/gguf/testing.zig:34`, 266/266 pass; the same plant at the base, 265/265 — and wrote it
   under `## Notes`, not `## Nits`, because the task did not cause it and §7/§9 forbade new tests. Only
   `## Nits` is machine-parsed (`factory/iterate.sh nits_followup`) into a backlog entry, so a measured gap
   in Notes is read once by the retro and lost. Why: the evaluator's Nits rule is worded around what *this
   diff* gets wrong, so a pre-existing gap reads as out of scope — even though the rule's own list includes
   "untested", and the whole point of a consolidation task is what the shared thing is now untested against.
2. **The plan contradicted the one file it dictated.** Appendix A's heading, §3's table and §6's `wc -l`
   Check all said 61 lines; the fenced paste held 55 (six blank lines between declarations dropped in the
   write). Cheap here, because §6 carried a measured Check for the implementer to trust. `plan_problems`
   cannot see this class at all: it checks that a cited appendix *exists*, never that its block matches the
   counts attached to it — which is also the T-052 "38 lines" label over 39 lines, and the shape that in
   T-049 and T-054 ended with the implementer writing the file itself.
3. **`no-surviving-mutants` carried one mutant for a task about fixture code.**
   `fitness/analyzer/src/mutants.zig:481` skips every body whose doc comment starts `/// Test helper`. That
   was right while such bodies were private to one file; this task gives them to three areas, so a future
   fixture-dedup or fixture-widening task will pass the gate no matter what it does to the fixture. Not a
   role's mistake, and this round covered it by hand — but the gate will keep saying nothing here.

## Changes made

- `factory/agents/evaluator.md` (Guidance): a gap your own plant measures is a nit even when the task did
  not cause it and the plan forbids new tests — put the plant, the passing count and "pre-existing at the
  base" in the bullet, because `nits_followup` is the only route a finding has to `BACKLOG.md`. Prevents: the
  next run's measured survivor being recorded where no one reads it.
- `factory/agents/planner.md` (Guidance): an appendix's fenced block is the scratch file's *bytes* — append
  `cat "$scratch/file.zig"`, never retyped text — and the fence's own `wc -l` must equal the heading's
  `(N lines`, §3's table and §6's Check. Prevents: a plan whose dictated file contradicts its own measured
  count, and the Deviation/conformance paragraphs that follow.
- `fitness/manifest.json`: unchanged. Every non-fixed gate already sits at a hard 0/1 (`vacuous_asserts`,
  `history_refs`, `layer_violations`, `import_cycles`, `unreferenced_files`, `unregistered_files`,
  `alloc_untested_files`, `todo_count`), the style limits are `fixed`, and the advisory ones
  (`allocation_sites`, `usize_count`, `fuzz_edges`, `mutation_score`) are fixed or not gateable from this
  run's data. No tightening earned.

## Proposals

1. **Backlog task: pin the shared fixture's element type.** `.f32` → `.f16` at `src/gguf/testing.zig:34`
   passes 266/266 (265/265 at the base, in both private copies), because every test that uses the fixture
   asserts a refusal (`MissingKey`, `TensorNotFound`, `RowOutOfRange`, `FileNotFound`) and none asserts a
   decoded value. Same class as T-055 for the quant area — fold it in or open its own task, human call.
2. **`fitness/analyzer/src/mutants.zig` (human edit): plant in shared test helpers.** Generate mutants in
   `/// Test helper` bodies in `src/` whose declaration is `pub` and reached by test code, or add a
   `fixture-constant` operator for such files. Evidence: 1 mutant generated out of ~97 changed lines on a
   diff whose entire subject is the fixture three areas' tests now share; the evaluator's hand plants found a
   survivor the tool could not reach.
3. **`plan_problems` (factory/iterate.sh): compare a stated line count with the block it labels.** Report a
   plan problem when an appendix heading's `(N lines` or §3's per-file count differs from the fenced block's
   own `wc -l`. T-060's 61-vs-55 passed the checker unseen; the same mismatch was T-052's "38 lines" over 39,
   and the class that cost T-049 and T-054 a round each.
4. **`BACKLOG.md` wording:** T-060's acceptance grep, `grep -n 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/`,
   exits 2 on this host (`grep: src/: Is a directory`); the plan and the implementer each spent a paragraph on
   the `-r` form. Write acceptance greps in a form that runs as written.
5. **Decision: how far the shared fixture goes.** `src/quant/dequantize.zig` (`build_fixture_file`) and
   `src/model/config.zig` (`build_fixture`) build GGUF bytes in memory and never call `model_files.open`, so
   the new file's "every area that opens a model file" holds as written. Consolidating them is a scope
   decision, and it would also keep the next fixture change out of `src/quant/dequantize.zig` — the top
   hotspot of the last 20 tasks (10 tasks, churn×size 8320) and the file most coupled to
   `tests/golden/dequantize_test.zig`.
