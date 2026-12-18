# Retro for T-161 — The attention mixer refuses a step before it changes the cache

## Outcome

Approved in one round, all gates green, `plan_prediction_off` 0, 5/5 mutants killed with the
slice reaching the last mutant, and `Deviations: None` from the implementer — a report the
evaluator grepped section by section and confirmed. The whole signal sat in the evaluation's
`## Nits`: two false comment sentences, one authored by the implementer about its own fixture,
one pre-existing at the base and left in scope-honest fashion; the orchestrator carried both to
T-090.

## What went well

- The plan was flawless in the measurable ways: prediction block exact, §7's seven cases each
  naming the mutant it separates, §8 predicting even `density_functions` 612 -> 613 and the
  `assert_density` fall from the un-asserted predicate, with §2 stating *why* that predicate
  must not assert. Nothing in it needed a checker to catch.
- The mask rule kept one owner: the scan moved to `ops.attention.every_key_hidden` and both
  callers read it, so the guard window `mask[0 .. position + 1]` is provably the slice the op
  reads (the evaluator re-derived that and the guard-chain bounds in its Correctness section).
- The test design followed the lessons: 0xDEAD_BEEF prefill, byte snapshot, the retry pinned to
  the existing one-visible-row literal, and the guard chain's adjacent pair tested
  (`PositionOutOfOrder` ahead of `AllKeysMasked`). Seven hand-plants plus the evaluator's five
  pinned window, order and existence — the shapes `no operator` reaches.
- The implementer found the pre-existing false doc (`AllKeysMasked`: "Every mask value is
  hidden", while the base scan already refused `+inf`), recorded it in Concerns instead of
  editing outside scope, and the nits mechanism shipped it to the backlog. Correct call.

## What went wrong

- The one false line the run authored: the third cache's comment reads "the token's own row
  hidden while a row below it is visible is a step", but the block steps `&.{ visible, hidden }`
  at position 0 and `&.{ hidden, visible }` at position 1 — own row visible, the row below
  hidden. The plan §7.7 described the case correctly; the implementer narrated the case from
  memory instead of re-reading the literals two lines below the comment. That is the second
  consecutive run for the T-160 fixture-comment lesson (T-160: "the last element" of a 32-array
  the loop never reaches), so the lesson wording — "reads its indices off the loop" — was too
  narrow for a comment that narrates *which row holds what*.
- No gate, mutant or plan defect: `fuzz_edges` jitter (842 vs 844 vs 846 across runs of one
  tree) cost an evaluator paragraph but the manifest description already names corpus warmth as
  the cause and keeps the row track-only. Nothing prevented.

## Changes made

- `factory/lessons.md`: broadened the fixture-comment lesson to "read off the literals beside
  it, not the case it narrates" and added T-161's example (`&.{ hidden, visible }` at position 1
  is not "own row hidden"). Trims elsewhere to stay inside the word cap (1800/1800). Prevents:
  a comment describing a fixture's states authored from the prose rather than the fixture.
- `fitness/manifest.json`: ratcheted `comment-ratio` 0.303 -> 0.302. Every merged task since
  0.303 was set ran 0.302 or 0.301, so the ceiling excluded nothing — the same step the
  description records eight times; 0.001 keeps ~25 comment lines of headroom. Prevents: comment
  drift back through a ceiling that no longer binds.

## Proposals

None. The two nits live in T-090 via the orchestrator's automatic carry; `fuzz_edges` spread is
already documented in the manifest and gated by nothing, which is correct; and this task's files
(`src/model/attention.zig`, `src/ops/attention.zig`) churn but sit in the "churning, simple"
quadrant and cost no round, so no refactor is priced.
