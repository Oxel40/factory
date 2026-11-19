# Retro for T-007: GGUF file (attempt 20261119T031009Z)

## Outcome

Approved after 2 rounds. Every fitness gate passed on the first measurement of both rounds and the
plan's `fitness-prediction` was close (`assert_density` 2.596 → 2.6038, `tests` 80 → 81, `loc`
3383 → 3461). The round-1 REVISE was two missing test cases, not wrong code: the evaluator's
mutation run found two surviving mutants that the plan's own mutation pass had never considered,
and round 2 added exactly those cases (`git diff --numstat 74 0`, tests only). The revise round cost
≈23 minutes (04:25:22 verdict → 04:48:42 verdict); the attempt totalled 5896 s of agent time, the
largest so far (T-005 4895, T-006 3526).

## What went well

- The plan's arithmetic was right first time. Every fixture size was computed and pinned twice
  (`comptime { assert(many_infos_end % 32 == 15); }` plus a runtime
  `assert(builder.position == many_infos_end)`), so the byte maps the tests patched were correct in
  both rounds and the implementer debugged zero plan bugs — T-005 shipped three wrong literals,
  T-007 shipped none. That is the T-005 "never write a test literal from mental arithmetic" lesson
  working, and round 2's new fixture inherited it.
- The plan pre-verified three fitness hazards in a scratch copy before writing anything: the
  analyzer's name+`(` recursion rule firing on `parse` calling `gguf_header.parse(` (hence the
  aliases), `std.math.isPowerOfTwo(0)` panicking (hence the guard order), and zero `usize` tokens.
  Nothing fitness-related failed in either round.
- The planner absorbed an earlier retro proposal on its own: T-005 and T-006 both asked that
  `general.alignment` be owned (a file-derived `alignment == 0` was a panic path). T-007's plan
  refuses zero/odd/over-ceiling alignments before any tensor info, orders those guards, and pins the
  order with test 10; the evaluator killed the guard-order mutants for it. First proposal that
  reached the product.
- Round 2 is the model revise: both fixes verified by re-running the exact round-1 mutant, nothing
  else touched, no assert deleted. Its new asserts (`assert(fits_size == 102)`,
  `assert(fits_size > capacity)`, `assert(fits_size <= acceptance_data_bytes)`) are claims about the
  *fixture*, which is exactly why the case is checkable — the pattern the lessons now record.
- The implementer ran 15 mutants itself and reported its survivor honestly rather than burying it.
  The evaluator's independent campaign (40 mutants round 1, 19 round 2, with kill lists) remains the
  strongest evidence in the loop.

## What went wrong

1. **The plan's mutation pass mutated guards, never operands.** Its nine mutants were guard
   deletions, reorderings and alias removals — all of which die as soon as the guard has a test.
   Both survivors replaced an operand with the quantity it was derived from:
   `const capacity: u64 = length - file.data_start` → `length` (file.zig:210; the documented
   `TensorOutOfBounds` became `panic: index out of bounds: index 678, len 644`), and
   `alloc(TensorInfo, header.tensor_count)` → `@min(header.tensor_count, header.metadata_count)`
   (:106). This is the second consecutive task lost the same way — T-005's survivor was
   multiply-first vs divide-first inside the cap expression, the same substitution class. Why the
   plan missed it: nothing in its prompt or the lessons asks for a per-comparison mutant list. §8
   asks which *fitness functions* the change could break, not which mutations of the §4 code survive.
   Cost: one full round.
2. **An input that crosses the outer bound proves nothing about the inner one.** The
   hand-built-info test only ever grew a tensor past the whole 644-byte buffer (`2176 B > 356 B of
   data`), while the guard bounds against `capacity` — the 68 B left after the bias' offset. A guard
   whose limit is *derived* (`length - data_start`) needs a case between the derived limit and its
   source; a case past both pins only the outer, wrong one. The plan wrote the right guard and the
   wrong witness.
3. **Every fixture satisfied one ordering.** All five were built with `tensor_count ≤
   metadata_count` (`(2,3)`, `(1,1)`, `(1,1)`, `(1,1)`, `(2,4)`), so any sizing that is symmetric in
   the two counts, or their `@min`, is indistinguishable from the correct one. A fixture set that
   never breaks a symmetry cannot pin which slot received which value — and the task text's own
   words ("sized by the header counts") were the claim left unpinned.
4. **Self-inflicted, factory-level: the `assertion-density` floor raised at T-006 now manufactures
   the vacuous asserts the lessons forbid.** The analyzer counts asserts in function bodies only
   (`fitness/analyzer/src/main.zig:330-340`; the tree's `asserts` stayed at 138 across a round that
   added seven asserts in tests), and the plan measured 2.596 with six §4 restatements versus 2.46
   without them. So the implementer kept them ("the plan mandates them and the density prediction
   depends on them") and both evaluators wrote that the 2.5 floor blocked deleting them. Six
   unfireable asserts merged (`file.zig:123`, `:142`, `:143`, `:159`, `:215`, `:229`, `:230`), and
   no role downstream could remove them. T-003 and T-004's proposals both asked the retro not to
   raise this gate before an independence metric exists; the T-006 retro raised it anyway, and this
   is the failure mode it warned about.
5. Nothing else: no arithmetic bug, no path violation, no stall or timeout, no fitness failure, no
   metric gaming (round 2's `74 0` numstat was checked line by line).

Trend note: rounds across the seven tasks are 1,1,1,1,2,1,2. The two 2-round tasks are the two
largest, and both revise rounds bought only test cases for one un-run mutant each. Planner time
(2025 s) is not the problem any more — a revise round (≈23 min) plus the extra evaluator pass is the
largest remaining lever, and it is preventable at plan time.

## Changes made

- `factory/lessons.md` (Planner, new): mutate **operands**, not only guards — for each comparison
  name one operand substitution (derived limit → its source; one count → the other, or `@min` of
  both) and the test that kills it; fixtures must break each symmetry in **both** orders. Records
  both T-007 witnesses (`102 B fits the buffer, exceeds the 68 B left`; `@min` surviving 80 tests)
  and names T-005 as the same class. Prevents: items 1–3, the revise round.
- `factory/lessons.md` (Planner, new): an assert on a value a caller can hand over is a documented
  error turned into a panic; when a `pub fn` deliberately re-checks what `parse` guaranteed,
  re-check with an error code and a test. Prevents: the recurring hand-built-input panic
  surface flagged in T-005, T-006 and twice in T-007 (`file.zig:206`, divide-by-zero at
  `alignment == 0`).
- `factory/lessons.md` (All roles, assert lesson): added what to write *instead* — asserts about the
  fixture's shape — and the fact that the density gate counts function-body asserts only, so a §4
  restatement is permanent. Prevents: item 4 recurring in the next plan.
- `factory/lessons.md` (Implementer, first lesson in that section): run operand mutants before
  reporting; the missing case added now is a test-only diff, one the evaluator finds is a whole
  round. Prevents: item 1 being caught in-round (the implementer already had the scratch harness and
  used it on the wrong mutants: 14/15 guard mutants killed).
- `factory/agents/planner.md` (Guidance): the scratch mutation pass must change comparison operands,
  and must clear `assertion-density` with asserts that can fire (ranges the writes cannot reach,
  `comptime` byte maps, fixture-shape claims). Prevents: items 1 and 4 at the point of authorship.
- `factory/agents/implementer.md` (Guidance): the same operand-mutant rule, with the 23-minute price.
- `fitness/manifest.json`: **no change.** Nothing failed or sat near a threshold, and the analyzer
  measures no mutation property, so no available metric could have caught either survivor. I
  deliberately did not tighten `assertion-density` again (that gate *is* item 4), did not tighten
  `line-length` 100 → 98 (TigerStyle states 100; no long line appeared in any task), and did not
  tighten `function-length` 45 → 40 (the tree max *is* 40 — zero margin, so a legitimate 41-line
  function would be split artificially to satisfy a gate).
- `factory/proposals/T-007-20261119T031009Z.md` written (see Proposals).

## Proposals

1. **Undo the T-006 `assertion-density` ratchet** (2.5 → 2.2, or back to advisory) until a
   textual-independence metric exists (T-003 proposal 1). Loosening is auto-reverted if the retro
   does it, so it needs a human decision. Evidence: the gate counts function-body asserts only, the
   plan measured 2.596 with six restatements and 2.46 without, and three roles in one run said they
   could not delete the restatements.
2. **Re-upvote the `mutants_planted` / `mutants_killed` metrics line** (T-004, T-005, T-006; fifth
   time). Two of seven tasks have now lost a round to a mutant the plan never ran, and in both cases
   the plan's claimed kills and the evaluator's observed kills existed only in prose (9/9 claimed,
   2/40 survived).
3. **Make a per-comparison mutant table part of the planner contract** (§Fitness risks is
   orchestrator-owned). Both tasks that took two rounds were lost to operand substitutions that no
   listed mutant touched; a table row per comparison (operand mutant → killing test) makes the
   requirement checkable instead of advisory.
4. **A nit follow-up task for T-007, like T-011..T-013** (`BACKLOG.md` and `src/` are outside the
   retro's reach, and nits filed "for the retro" in round 1 were still unfixed at approval):
   `file.zig:209` `tensor_data`'s `data_start > length` guard pinned by no test (mutant `if (false)`
   passes all 81); `:206` the alignment precondition assert versus `error.MisalignedTensor` and the
   `alignment == 0` divide-by-zero; the six §4 restatements from proposal 1; and the module doc's
   unpinned "allocates exactly twice" claim (`:2`).

## Reverted by the orchestrator

- factory/proposals/T-007-20261119T031009Z.md
