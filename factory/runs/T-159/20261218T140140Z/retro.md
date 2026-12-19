# Retro T-159 — Move the tests of `src/model/reference.zig` into their own file

## Outcome

Approved in one round, all gates green, `plan_problems` 0, 7/7 mutants killed, the move proven
byte-identical by the implementer's `diff` and independently by the evaluator's inverse-rename
reconstruction. 2 530 s of builder and 1 024 s of evaluator; no implementer, no retry, no stall.

## What went well

- The move was verified as a *command*, not prose: `diff` of the base region against the new file's
  bytes, the eight-`pub`-lines check, and the real-model `forward --check` hash equality — and the
  evaluator re-proved it by rebuilding the base file from the shipped tree and `cmp`-ing it.
- The mutation gate's one survivor (a `string` mutant on the fixture helper `list_row`'s format
  string, which every existing caller refuses rather than accepts) was answered with the right move:
  a positive case that composes one well-formed row, not an equivalence claim. The builder carried a
  `Revised during the build` note, so the added test was traceable to the plan.
- The evaluator re-ran `zig build test` with fresh caches after spotting the warm-cache pass that
  "ran nothing and exited 0", and planted five hand mutants over the helper bodies and alias block
  the tool barely touched (8 generated over a 2 311-line diff).

## What went wrong

- The lesson and the tool footer both said helper bodies are "never mutated"; they are not.
  `eligible_lines` skips `/// Test helper` bodies for the token/guard/statement operators
  (`fitness/analyzer/src/mutants.zig:588`), but `limit_mutants` and `string_mutants` gate on
  `exclude()` (:600), which clears only test blocks, comptime blocks and assert lines — so a `const`
  string or number initializer inside a helper body *is* planted. T-159's one surviving mutant is
  exactly that, planted at `reference_test.zig:285` while the footer counted line 285 among 182
  "never mutated" lines. Both roles then reasoned from the footer: the implementer's Concerns asked
  for hand plants the gate already covers, and the evaluator called it a "fitness footer tension".
  Cost zero rounds here because the implementer's added test answered the mutant and the evaluator
  hand-planted anyway — but the wrong model misdirects *which* blind spot is real (inside a helper
  body, comparisons, guards and statements genuinely get nothing; T-159's `.little`→`.big` plant
  proves it).
- The plan's prose again misquoted its own tree: §4 lists `Trace` as comment-only (it is aliased and
  used at `reference_test.zig:419`) and `Error` among the names to alias (the moved text never names
  it), and the §7 revised note says "all seven" of `list_row`'s callers where the base holds five.
  The shipped tree is right and it cost zero rounds — the implementer compiled the truth — but this
  is the fifth/sixth sighting of the shape T-129 proposal 1 was deferred over.

## Changes made

- `factory/lessons.md`: corrected the mutation-tool lesson — the tool plants nothing inside `test`
  bodies, `comptime` blocks or `assert(` lines, and its *line* operators skip `/// Test helper`
  bodies, but `string` and `limit` fire there (T-159); the false "or a **string literal**" clause is
  gone. Made room by shortening the T-105 cold-pass, T-114 window and T-096 sweep examples
  (1 799 words, at the limit).
- `fitness/manifest.json`: no change. Everything with measurable margin is a `fixed` style line
  (function-length 68/70) or at its own ceiling (line-length 100/100, comment-ratio 0.301/0.302 —
  the implementer's Concerns flag the 0.001 margin, which argues against tightening, not for it).
- `factory/agents/*.md`: no change. Every plan defect that appeared was caught by a role in-round at
  zero cost, and both are recurrences of lessons already written (Builder's paste rule; the plan
  literals are proposal territory).

## Proposals

1. **Fix the mutation tool's helper-body story so the report matches the code.** In
   `fitness/analyzer/src/mutants.zig`, either extend `exclude()` (:600) to `/// Test helper` bodies
   (then helper `const`s need hand plants, matching the current prose), or leave the operators and
   make the mutate.sh footer and the `mutants_skipped_lines` attribution honest: count only lines no
   operator planted, and correct the file's header (:10) "never inside … `/// Test helper`
   functions". T-159 planted a `string` mutant at `reference_test.zig:285` while counting it as
   skipped; both roles reasoned from the wrong claim. The lesson now states the current truth — if
   the humans pick the first option, the lesson flips back.
2. **Recurrence for the deferred plan-literals checker (T-129 proposal 1).** T-159's §4 alias-name
   list was wrong in two entries and the §7 revised note counted "seven" callers against a measured
   five — the fifth/sixth sighting (T-110, T-120, T-128, T-129, T-144, T-159). A narrower variant
   answers the humans' deferral reason ("would flag too much"): only *name lists the plan labels as
   measured* (an alias table, a call-site count) must be the printed output of the command that
   produces them, and `plan_problems` diffs those against `git grep -F` at the task base. Prose
   stays unchecked.
3. **Backlog: split `src/model/reference_test.zig` by concern.** It ships as the tree's largest file
   (1 168 lines, 33 blocks) and continues the churn that put `src/model/reference.zig` in the
   hotspots' "refactor" quadrant; §7 of this plan already measured the split (16 capture-read / 7
   routing / 10 node blocks) and T-141/T-142 are the accepted shape. Gate screen: the three
   `checkAllAllocationFailures` blocks travel with their concern, so each shard keeps its
   allocation-fitness pairing; no `fitness/` edit is needed.
