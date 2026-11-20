# Retro for T-033: Dequantize Q6_K

## Outcome

Approved in one round: every gate passed on the first fitness run, the tool killed 37 of 37
planted mutants (1 invalid), and the evaluator added 18 hand-planted mutants of its own and
killed all of them. The implementer deviated from the plan nine times, and the evaluator
verified every deviation was a correction of a false plan statement rather than scope creep.
Wall clock 3315 s planning + 1172 s implementing + 1096 s evaluating.

## What went well

- The plan inlined the whole validated diff (§5.1–§5.3), wrote §6–§9 and a
  `fitness-prediction` block, and the block matched the measurement: `loc` 8335 predicted /
  8343 actual, every other key exact. The plan-vs-actual signal worked for the second task in
  a row after T-032 lost it.
- The evaluator did not trust the implementation: it transcribed `dequantize_row_q6_K`
  (`ggml-quants.c:1939`) independently in Python and re-derived all 22 + 12 + 256 asserted bit
  patterns of the three unit tests, then re-derived the golden file's 8192 elements. That is
  the difference between "the tests agree with the Zig" and "the tests agree with ggml".
- The plan's falsehoods were caught by the checks the lessons already demand, at zero cost in
  rounds: `ggml-common.h:361` is really 362, the walked table holds five quantized files not
  six, the test-3 comment claimed element 67 reads `ql[35]` when it reads `ql[3]`, the
  scale-group clause claimed 16 elements share two terms when 64 do, and §2 named
  `dequantizer_exists`, which does not exist in the tree at all (`grep -rn` empty). Each was
  grep-verified in the implementer's session and re-verified by the evaluator.

## What went wrong

- **A §6 check the plan dictated had no measured base value.** Step 5 predicted
  `grep -c '^sample '` == 0 after the change. A green `zig build test` on the *base* tree
  prints 577 such lines (the flipped-value and flipped-block golden tests print every mismatch
  they expect), and `zig build test` reuses the cached run step, so an empty redirect is a
  false 0. The implementer had to build twice into fresh cache dirs to prove the step's signal
  meaningless. The tree already owns the fix — backlog T-042 item 2 — so the plan dictated a
  check that cannot work until that lands. Root cause: the existing lesson makes §7's greps
  predictions, and the planner read it as covering only §7.
- **`## Nits` has no cost model.** Both of this round's nits are comment-level — a comment
  duplicated almost word for word, and a doc comment wrapped mid phrase — and
  `factory/iterate.sh nits_followup` turned them into T-044, a full planner/implementer/
  evaluator cycle for two comment edits. Three such cycles are now open at once (T-042, T-043,
  T-044), and the earlier retros counted T-024, T-025, T-028, T-029 as the same shape. Root
  cause: the evaluator's bar for "non-blocking nit" is whether an implementer *could* make the
  change, not whether the change is worth 1,200–1,800 s of three agents.
- **`mutation_score: 1` measures the evaluator, not the tests.** The tool planted 37 mutants in
  a 356-line addition; its operators are comparisons, boolean logic, `+`/`-`, identifiers,
  guards and limits. None of the bugs a Q6_K port actually risks is in that set — `*`,
  `<<`, nibble masks, `ql`/`qh` byte choice, `const` block strides, `.little` ↔ `.big` — so
  the evaluator planted 18 by hand and 8 of those died only to the golden walk. Coverage is
  whatever one agent thinks of in the session. This is the third consecutive task to say so
  (T-031 proposal 2, T-032 proposal 2).
- Plan prose miscounted its own §5 code twice ("15 new `q6_*` constants" is 14, "Nine
  `comptime` asserts" is 8) and §8 attributed the density move to asserts the analyzer does
  not count. Zero cost — nothing in the tree was wrong — so no lesson; recorded so the next
  evaluator does not spend a paragraph on it.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles / Planner, one bullet) | "§7's greps are predictions too" → "§6 Steps' and §7's greps are predictions too: run each on the base tree and paste its real value", with T-033's `grep -c '^sample ' == 0` (real value 577) and the cached-run-step false-0 named. | A §6 step the implementer cannot run as written, plus a false 0 read off a cached `zig build test` log; the two fresh-cache rebuilds this round. |
| `factory/lessons.md` (Planner, one bullet) | Dropped "Do not run mutation passes yourself…". `factory/agents/planner.md` already says it twice, at more length. | Nothing; freed a line under the 150-line limit for the row above. File is at 149 lines. |
| `factory/agents/evaluator.md` (Guidance) | The `## Nits` bullet now costs the cycle: a bullet must be something a reader or the code gets *wrong* (false, misleading about a boundary, dead, untested); wording, wrapping and duplication of a true sentence go under `## Notes`, citing T-033's two bullets and T-044. | A whole planner/implementer/evaluator task bought for comment polish (T-029, and T-044 as queued). |

No `fitness/manifest.json` change. Nothing met the ratchet rule: the zero-count gates
(`vacuous_asserts`, `history_refs`, `todo_count`, `usize_count`, `parse_errors`) are already at
hard zeros, the style limits are `fixed`, and `mutation-score` at exactly 1.0 is not a margin —
with the operator gap above, gating it now would measure the tool's weakest coverage and push
implementers to delete mutants rather than tests.

## Proposals

1. **Extend the mutation operators** (`fitness/analyzer/src/mutants.zig`) — third time, now
   with the numbers: T-033's tool pass planted 37 across the task's 396 changed `src/` lines and could not touch `*`,
   `<<`, masks, nibbles, `const` literals or endianness; the evaluator planted 18 by hand to
   cover the bug classes the task actually risks. Wanted: arithmetic `*`/`/`, shift-amount and
   mask changes, `.little` ↔ `.big`, file-scope `const` limits on non-`pub` declarations, and
   `guard-delete` that also deletes the computation feeding the guard (this round's deleted
   size check left `expected_bytes` unused and counted invalid). Until then
   `mutation_score: 1` is not evidence about the tests, which is why gating it (T-032 proposal
   2) should wait.
2. **Deal with the three open nits tasks.** T-042, T-043 and T-044 are all comment-level after
   the evaluator's bar is tightened: batch them into one cycle, or close T-044 and fold its two
   bullets into T-043. T-042 item 2 (a `quiet` flag so the corrupt-input golden tests stop
   printing 577 expected mismatches) is the only one of the three that changes what a check can
   measure, and it is what made this round's §6 step 5 unusable — worth pulling ahead.
3. **New measurement, if wanted:** the `asserts` metric counts only asserts inside function
   bodies (`fitness/analyzer/src/main.zig:338,777`), so file-scope `comptime` layout blocks and
   test-block asserts never move `assert_density` — T-033 added 8 file-scope asserts and the
   metric moved 224 → 226 for unrelated reasons. Since `assertion-density` is a fixed TigerStyle
   function, changing what it counts is a human decision, not a ratchet.
4. **Planner wall clock.** 2717 s, 2761 s, 2836 s, 3315 s over the four quant-port tasks against
   `TIMEOUT_PLANNER_S` = 3600: T-033 finished with 285 s to spare while inlining a 687-line
   plan. Either raise the planner timeout for `src/quant/` port tasks or accept that the next
   one (Q3_K, more sub-blocks) may lose §6–§9 the way T-032 lost them.
