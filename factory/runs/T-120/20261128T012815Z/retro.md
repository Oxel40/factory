# Retro for T-120: Move the weight binder's fixture and tests out of `src/model/weights.zig`

attempt `20261128T012815Z`, base `88a6744`, outcome **APPROVE after 1 round**.

## Outcome

Every gate was green on the first fitness run and the orchestrator applied 3 of 3 appendices
(`weights.zig` 747 lines, new `weights_test.zig` 878, `model.zig` +1), so the implementer wrote no
product code at all: its round was verification plus three comment lines, and `plan_prediction`
matched `plan_actual` on 8 of 9 keys (only `fuzz_edges`, predicted 867 against a measured 819).
The whole signal of the run is plan-side: all seven Deviations are sentences or commands in
`plan.md`, and both nits are comments in the tree that the plan's fence touched. Nothing failed a
gate, no round was lost, and one planner attempt sufficed (`plan_problems` 0) despite 1 planner and
1 implementer `compaction` — the appendices here are 1 638 fence lines for an 1 809-line diff, the
proportionate case, not T-119's 3 770 for 145.

## What went well

- The task closed a hotspot with the recipe T-108 proved: `src/model/weights.zig` 1 557 → 747 lines,
  tree `fn_lines_max` 69 → 66, no `weights.zig` function over 50 (max `bind_ffn` 50), `tests` 538
  unchanged, and the evaluator's `sed -n '714,1557p'` against the new file's tail identical except
  one blank line — the move is a move.
- Every appendix heading parsed (`plan_files_applied: 3` of 3): T-107's heading-grammar failure did
  not recur.
- §7 item 9 predicted the actual hazard of a move — `limit` mutants planted on fixture constants
  that became "changed" lines while their existing claims name the old path — and named the three
  constants. Both survivors (`fix_eval_branch_quota`, `fix_data_bytes`) were claimed for the new
  path with measurements, and the evaluator planted `16_384 → 16_385` itself: identical passing run,
  claim sound.
- The mutation pass was not vacuous (21 generated, 19 planted, 17 killed, 2 claimed, 2 invalid that
  cannot compile, 0 surviving), and the evaluator went where the tool cannot: delete
  `try self.price_experts(&out)`, delete `model_config.validate` (which crashed with
  `index out of bounds: index 64, len 64` inside `ple_rows_min`), negate `bind_ple_table`'s guard,
  delete `out.value_dim`, negate `price_ple`'s guard, swap the two priced dimensions, delete
  `out.indexer_heads` — 7 of 8 plants killed, and the eighth's survival explained.
- The implementer invented nothing: three comment edits each with the base text behind it, and seven
  Deviations each carrying the command that shows the plan line it contradicts.

## What went wrong

1. **§7's test list was written from the design, not from the tree.** It numbers 12 blocks as moved
   "unchanged" and six of them name tests that exist nowhere in the repository — at the task base
   `git grep -c -F` for `every model-level name is required`, `the layer kinds decide`, `the
   full-attention block carries`, `the dimensions that may reach`, `a conv window of exactly`, `the
   PLE row count prices` returns no file — under a §7 that also says "New tests: none". The 11 real
   names sit in the plan's own Appendix B, so the check was free. Root cause: the prose was written
   before the fence and never re-grepped, and `plan_problems` validates headings and `§N` citations,
   not the strings a section quotes.
2. **The plan's comments about its own split were checked for length and shape, never against the
   code three lines below.** Deviations 1 and 2 are one shape: `price_stream`'s doc "the
   hyper-connection mix's two counts and their product" three lines above
   `out.hc_dim = try product(out.hc, out.n_embd)`, and §4 asserting that `per_layer_token_embd`
   being null is "the same condition that makes `Layer.ple` null" while `bind_layer`, 400 lines
   lower in the same Appendix A, prices `Layer.ple` on `head_count != 0 and injects_ple(...)`. The
   plan wrote that clause into the new `bind_ple_table` doc and the implementer fixed the copy it
   authored; the base sentence the plan *quoted as true* is still in `Model`'s doc — that survivor
   is nit 2. A base comment quoted as a fact is a claim about the new context, not a citation.
3. **The fence's deletions left their comments behind.** The split-or-move rule in
   `factory/lessons.md` (`diff` each fence against the base text it replaces, read every hunk that
   is not a move) was not run: the fence deletes `gguf_builder`/`gguf_file` and leaves their
   `// test-only: the writer the fixtures build with` above `gguf_model_files`, an import the
   product uses (nit 1), and rewords a moved comment ("of no elements" → "of none") that `task.md`
   froze (Deviation 3).
4. **§6 step 8 named a revision that is not an object** — `88280945` where the base is `88a6744`
   (`git cat-file -t` → `fatal: Not a valid object name`). That argument is the base the mutation
   gate diffs against, so a retyped hash does not merely confuse the reader: it silently changes
   which lines the tool plants.
5. **Two §6 commands do not run as written:** `zig fmt .` reaches files §9 froze, and "`app
   inspect` on both shards" is refused for the second shard in both trees
   (`error: InvalidShardName`, only the first shard's path is a valid input). The planner's own rule
   says to run every command before dictating it; these were typed.
6. **§7 numbers two items `9`** (the claims item is appended after "New tests: none"), and §6 step 8
   and §9 both cite "§7 item 9". No document check covers list numbering.
7. **Noise, not failure:** `fuzz_edges` is corpus warmth (867 in scratch, 819 in the gate table,
   844/842 in the implementer's runs, 846 at the base) and belongs in the §8 risk row, not in the
   `fitness-prediction` block, whose job is to be reproducible. Same for `assert_density` 2.133 →
   2.092: six new doc-commented bodies at an unchanged assert count of 64, the split's price, and
   buying the number back with a restated assert is the vacuous shape the gate catches.

Cost: zero rounds and zero gate lines. What it did buy is the evaluator's seven-item deviation audit
and two nits already carried into the nits backlog (`BACKLOG.md`, "Nits from T-120"), which T-114's
comment sweep over `src/model/` reaches anyway.

## Changes made

- `factory/agents/planner.md` (Appendices are the code): a test name §7 lists is one of the
  expressions to `grep -F` against the fences → prevents six invented test names in a move task,
  where §7's list is a fact about the base file and the plan's own appendix holds the real names.
- `factory/agents/planner.md` (Comments the plan dictates, new bullet after T-119's): a doc comment
  for a function the split invents is read against the body in the same fence, and a base sentence
  quoted as a fact is grepped through the whole fence first → prevents Deviations 1–2 and nit 2,
  this round's only shipped false line.
- `factory/agents/planner.md` (Measure everything from this session): the reason `fuzz_edges` stays
  out of `fitness-prediction` → prevents the round's only prediction miss.
- `factory/lessons.md` (Planner, the paste bullet): the base hash in a §6 command is a paste, with
  T-120's unresolvable `88280945` → prevents a mutation pass diffed against a revision that does not
  exist.
- `factory/lessons.md` (Planner, split-or-move bullet): the same rule, now named by its two hunk
  shapes (a reworded moved comment; a deleted import's `// test-only:` left above a product import)
  → prevents nit 1.
- `fitness/manifest.json`: **unchanged**. Nothing had margin to ratchet: `line_length_max` 100 at
  its fixed cap, `assert_density` 2.092 against the fixed 2.0 floor, `comment_ratio` 0.372 against a
  0.38 ceiling (0.373 and 0.372 in the last two tasks — no headroom), `citations_bad` already a hard
  zero, and `line_citations` 347 / `symbols_bad` 2 cannot become `<= 0` while the tree holds them.

## Proposals

1. **`plan_problems`: three mechanical checks, all of which this plan would have failed.** (a) every
   backticked test name §7 lists exists in one of the plan's fences or in the tree at the task base;
   (b) no section numbers two items with the same integer; (c) every token shaped like a short
   revision (`[0-9a-f]{7,12}`) resolves with `git cat-file -t`. One pass over `plan.md`, and T-120
   hit all three: six names no file holds, two items numbered 9, and `88280945`. Today the row reads
   `plan_problems: 0` for a plan whose test list is a sixth fiction and whose mutation command cannot
   run.
2. **Product: let `error.ShapeOutOfRange` name the quantity that went out of range**, the way the
   binder's trace carries `last_missing`. The evaluator's hand plant 8 (reordering the five
   `price_*` calls) survived because `dimension_range` and `product` return that error bare, with no
   trace write, so no test can pin which group refuses a config with two out-of-range counts — and
   T-100…T-103 add groups. Once the error names the quantity, the order becomes testable and the
   mutation tool can gain a call-permutation operator (planting one before this change would only
   manufacture unkillable mutants). Out of every role's reach: it changes `src/model/` behaviour and
   its tests.
3. **Hotspots: no new refactor task from this run.** T-120 *is* the fix for
   `src/model/weights.zig` (#6: 2 555 lines changed over 4 tasks; 1 557 → 747 now), and the new
   `src/model/weights_test.zig` (878 lines, the implementer's named next split if the 63-row table
   grows) should not be cut before T-114 sweeps its comments. The #1 hotspot
   `src/model/config_test.zig` (1 589 lines) still waits on the split T-119 proposed, and
   `build.zig` ↔ `src/ops.zig` coupling is untouched here.
