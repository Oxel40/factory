# Retro — T-088: Golden data for the PLE n-gram row lookup

attempt `20261126T053123Z`, base `24005243fefa`, approved after 1 round.

## Outcome

One round, every gate green, no path violation, no timeout, one planner attempt: a C generator that
ports Strata's host-side PLE loop, `ple_rows.bin` (2 440 bytes), a 528-line Zig test that re-derives
all 288 rows from the metadata inside the golden, and the regenerated README. The plan's five code
files were applied by the orchestrator (`plan_files_applied: 5`); the implementer's work was the
golden bytes, the gates, six extra test cases for six mutation survivors, and ten prose fixes. The
mutation pass killed 92 of 92 (11 did not compile), and the three nits are all false or broken
*text* the plan dictated: two off-by-one citation ranges and one rewritten comment that names a file
that never calls the function.

## What went well

- The implementer caught the run's only gate threat, which the plan had written as a non-problem:
  §8 called `explicit-int-sizes` "advisory" and claimed `usize_count` was "unchanged at 6 because the
  metric counts `src/`". The row is a `no_increase` **gate** whose `previous` is 0 (since T-094 swept
  `tests/golden/` alone), so Appendix B's six `@as(usize, …)` sites would have failed round 1. Its
  Deviation 1 rewrote them in `u32` before the gate ever ran.
- It ran the mutation pass itself first (86/92), named each of the six survivors and added exactly
  the fixtures that kill them — two adjacent-guard pairs (`4097/65`, `65/9`) and refusals written at
  literal 4097/65/9, i.e. the both-sides-of-the-bound rule from `factory/lessons.md` applied without
  being told.
- It re-grepped four citations the plan had wrong (`ggml_get_rows` at 1199 not 1163, `set_input` ends
  at 1127, the assignment at `:1120-1121`, the `llama-hparams.h:320-323` uint32/uint64 mix), rewrote
  the sentences they supported, added two README needles for the rewrites, and regenerated. All ten
  Deviations grep true; the evaluator checked every one.
- The evaluator did not take the plan's numbers: it transcribed the reference a third time in Python
  and re-derived 288 rows (0 mismatches), re-grepped every citation at Strata HEAD, planted in
  `$TMPDIR` copies (including a README-only plant, to test whether the `@embedFile` cache trap from
  T-065 still applied — it does not), and read the mutation footer rather than its number.
- The plan's `fitness-prediction` was exact except for the one key the implementer improved
  (`usize_count` 6 predicted, 0 shipped, `loc` 23 853/23 868): on the tree it planned, `assert_density`
  matched to 16 digits and `tests` to the unit.

## What went wrong

1. **A §8 fitness row written from memory, not from the manifest.** Not "the number was off" but the
   premise: that the gate is advisory and that `usize_count` counts only `src/`. Both are one read of
   `fitness/manifest.json` and `fitness/analyzer/src/main.zig` (`summary.usize_count += file.usizes`
   over every module walked). The plan measured 6 on its own scratch tree and never compared that to
   the row's `previous` of 0 — the scratch table prints both — so the failing row turned into a
   sentence instead of an appendix fix. Why no gate caught it: `plan_problems` validates the
   prediction block's *key names*, never its *values* against the manifest. (Nothing shipped: the
   implementer fixed it. One caught-by-luck event per run is one too many.)
2. **The plan's diff-form appendices get the least reading of anything in it, and this one rewrote
   true prose into false, broken prose.** Appendix D replaced two comment lines with three: the new
   text says the remaining kinds are asked "by name in `tests/golden/ops_test.zig`" — that file never
   calls `op_id_of` (0 hits) — and it overwrote the base's correct "three by the test file of the op
   that owns the kind". Because the replacement was shorter than the sentence it sat in, the line
   *after* the hunk survived and now begins "// are asked for the same way.", mid-clause. Nobody read
   the result in context: the orchestrator applied it verbatim, and the implementer had no reason to
   re-read a file it never edited (it is not in its `git status`). Root cause: a plan hunk is reviewed
   line by line, never as rendered text, and a rewritten comment is not treated as a new claim.
3. **A wrong citation *range* is invisible to the check that fixes citations.** `:1099-1108` (the rule
   ends at 1109) and `:1110-1122` (it starts at 1112) came from §2, were copied into `ple_rows.c:13`,
   `:175`, `:331` — hence the generated `ops/README.md:650` — and `ple_rows_test.zig:213`, and the
   implementer's otherwise-thorough citation pass re-grepped four *single-line* citations and left
   both ranges. `grep -n` returns the anchor line, so an endpoint that is one line out still
   "confirms" the range. The same wrong token in five places means one fix costs an edit, a
   regeneration and a needle move — the third run asking for the standing citation checker.
4. **A comment naming a slot in a flat array went false against the plan's own layout formula.**
   Appendix B: `// head 15 is the last head of the last token` above `index = token * head_count + h`
   with `token_count = 12` — index 15 is head 15 of token 0; the last token's head 15 is 47, and the
   assert below compares 15 with 31. Nothing else in the plan contradicts it; §4.1 *owns* the formula
   that refutes it, five sections away. Same family as T-025's `second_offset`, now with an array
   instead of a struct field.
5. Minor, plan-side only (no tree action, so no lesson): §3 predicted `ple_rows.c` at 412 lines and it
   is 416 after the prose fixes; §6 step 2 predicted `grep -c ple_rows run.sh` = 3 and the appendix as
   applied gives 6. Both were disclosed as Deviations; both are `Check:` values that the orchestrator,
   which already applies the fences, could have run before round 1 (a standing proposal since T-093).

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/agents/planner.md` (Guidance) | new bullet: a §8 fitness row quotes `fitness/manifest.json` (`op`, `gate`, `description`) and the `previous`/result columns of the plan's own scratch `fitness/run.sh`; a scratch row that fails is an appendix fix, never a §8 explanation; never assert what a metric measures without reading the analyzer. T-088's `usize_count` "advisory … counts `src/`" cited as the case. | a plan dictating a construct a gate rejects and explaining the failing row away; here the round survived only because the implementer noticed. |
| `factory/agents/planner.md` (Guidance, the T-077 fence-vs-base diff rule) | extend it to diff-form appendices: patch into a pristine base and read ten lines around every hunk, because the orchestrator applies those fences and the implementer never retypes them; a rewritten comment is a new claim — re-grep every file/symbol the new wording names, and keep the base wording where it already says it. | the `ops_table.zig` nit: a true base comment replaced by a false file name, plus a dangling continuation line outside the hunk. |
| `factory/lessons.md` (Planner, citation rule) | a `file:a-b` **range** is two claims at its ends, which `grep -n` cannot see: print both endpoints and check each is the first/last line the sentence names (T-088's `:1099-1108`, `:1110-1122`, one wrong range in four places). | the run's only product nit that no role chose — ranges survive anchor-based re-greps. |
| `factory/lessons.md` (Planner, shapes refuted by the plan itself — now eight) | added the **slot** name: a comment naming a position in a flat array is refuted by the index formula the same plan prints (T-088's "last head of the last token" under `rows[i*head_count + h]`). | `ple_rows_test.zig:398`, a false line inside an assert the evaluator had to correct for the nits task. |
| `factory/lessons.md` | compaction only elsewhere (T-092 `ops_gen` example, T-094 template example, count/quantifier sentences), to stay at the 150-line limit. | lesson-file overflow. |
| `fitness/manifest.json` | **no change.** Nothing failed or sat at its limit with margin, and the one advisory row worth gating (`listed-areas`, 0 for 64 history rows) carries an explicit human rationale for staying advisory — that would be a Proposal, not a ratchet. | — |

Trend check (`factory/metrics.jsonl`): five consecutive one-round approvals (T-091–T-094, T-088)
after T-084's four rounds; `plan_problems` 0 for four runs; `timeouts` and `stalls` 0 here after
T-084's two and T-086's one. The recurring signal is not rounds or clocks, it is *prose*: T-059,
T-064, T-065, T-079, T-080, T-083, T-086, T-087, T-088 all spent Deviations or nits on citations,
README numbers or dictated comments. That is now four paragraphs deep in the roles, so the next
increment belongs in the checker under Proposals, not in a fifth paragraph.

## Proposals

1. **Build the standing `citations_bad` checker now, and give it range support.** Accepted in T-079,
   T-080, T-083, T-087, T-092 (scope note in T-094) and still unbuilt; T-088 is the sixth recurrence
   and its scope is sharper than a `path:NNN` validator. This run's citation failures are **ranges**:
   `qwen4exp.cpp:1099-1108` for a rule that ends at 1109, and `:1110-1122` for one that starts at
   1112, one wrong token propagated to five sites (`ple_rows.c:13`, `:175`, `:331` → generated
   `tests/golden/ops/README.md:650`, `ple_rows_test.zig:213`). Minimum scope: for each `path:a-b` in
   a plan's fences and in the applied tree, at the reference commit the plan pins, assert `a` and `b`
   exist and that line `a` is the first / line `b` the last statement of what the sentence names —
   i.e. report the endpoints, so a human judges two lines instead of trusting the anchor. T-094's
   scope note stands too: `tests/golden/ops_test.zig` credited with calls it does not make is the
   same class (a claim about a named file), and it is what the next nits task would otherwise ship.
2. **Orchestrator: judge the plan's numbers before round 1** — the T-093/T-094 proposal (run §6's
   `command → expected` pairs after applying the fences), now with the check that would have caught
   this run's near-miss: compare the `fitness-prediction` block's values against
   `fitness/manifest.json`'s rows and the previous row of `fitness/history.jsonl`, and report as a
   plan problem any predicted value that would fail its own gate. `usize_count: 6` against
   `no_increase` from 0 is that case, and the same parse turns T-093's and T-094's wrong `Check:`
   lines and T-088's `412`/`3` into pre-round findings at zero implementation cost.
3. **Backlog: one owner per generator's reference citations** (from `factory/hotspots.sh report . 20`).
   The churn×size top row is the generated `tests/golden/ops/README.md` (9 tasks, 702 lines changed),
   `run.sh` is changed by 11 of 20 tasks, and `build.zig` is coupled to `run.sh` and that README in 7
   tasks. The reason a citation costs three files is structural: each generator prints its own
   citations into the README *and* keeps them in its header comment *and* the test pins the printed
   sentence verbatim, so fixing one line means edit → regenerate → move the needles. Put each
   generator's citation list in one place it prints from (a `static const struct { const char *what;
   int first, last; } refs[]` or a `#define` block per generator, one README section per table), and
   the test pins one sentence per op. Item 1 checks the numbers; this makes there be one to check.
4. **Mutation blind spot the evaluator named, no role can fix.** In both ports the PLE cut rule is
   written twice — the `cut ? -1 :` poison ternary and the `window[back] = if (cut) eos` write — so a
   one-site plant is a no-op (both confirmed green; removing the pair fails 3 C-side and 1 Zig-side
   tests, so the property is pinned today). Either a human wants a single-owner helper in
   `ple_rows.c`/`ple_rows_test.zig`, or accepts that a future single-line edit there is invisible.
   Related to the standing items from T-092 (a value-perturb operator for container-scope data
   declarations; mark `no-surviving-mutants` vacuous when `mutants_generated == 0`) and T-094 (make
   `mutants_invalid` a tracked row — 11 of the 103 generated here "count for nothing" and the table
   does not show it).
5. **No nits task proposed here**, per the contract: the three nits are already copied into the
   standing "Follow up the evaluator nits from T-088" backlog entry.
