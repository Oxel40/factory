# Retro — T-048 (Fix the evaluator nits from T-030 to T-036), approved after 2 rounds

## Outcome

Round 1 shipped the plan's appendix byte-for-byte (the evaluator re-applied §10 to the base and
diffed: one line different, and that line was a declared deviation the T-033 cut required) and met
the acceptance criterion — `zig build test` exits 0 with a **0-line** log, against 1 641
`sample N element M:` lines at the base. It was REVISED for three *unpinned* refusal guards among
the cases the task added; round 2 added 21 lines to `tests/golden/dequantize_test.zig` and was
approved. Every gate passed in both rounds; `product_diff_lines` 213; planner 3 106 s, implementer
1 110 s, evaluator 1 996 s.

## What went well

- The plan measured instead of recalling: it corrected the task text's own wrong numbers (`98 368`
  → 98 484 bytes, "four samples" → six, a `Walk` of 0 samples → of 1) and the shipped comments
  carry the measured values, not the quoted ones.
- The implementer caught a false fact the plan left in place (`k_quants.zig` "which the comptime
  block below checks", false once the T-033 cut landed), fixed it in scope, and declared it; the
  evaluator verified the fix was necessary. That is the deviation mechanism working.
- The evaluator covered the hole the tool left: `fitness/mutate.sh` planted **0** ("not applicable,
  no mutable src/ line changed") because the whole `src/` diff is comments and fixtures, so it
  hand-planted 13 mutants (round 1) and 23 (round 2), and for each survivor named a killing input
  it had verified in a scratch copy. Round 2 confirmed all three kills.
- Round 2 was surgical: `git diff --numstat` +21/−0 in one test file, nothing elsewhere.

## What went wrong

The three round-1 survivors were all *weakenings*, not absences: `walked.samples ==
sample_count_max` was fed 6 samples against a limit of 3, so `>` and `== max + 1` both stayed
green; `elements == 0` was fed only the degenerate `elements = 0, byte_count = 0` pair, so
`elements == 0 and byte_count == 0` stayed green; and `elements == 0` could move above the type
check with the suite green.

Why the plan missed it, in layers. It reasoned per guard about *one* counterfactual — "what an
absent guard gives (measured)" — and never asked which *weakened* guard its input would still
accept. The deeper trigger: this task handed the plan example inputs (`e.g. samples_f16 ++
samples_f16`), and an example chosen to make a guard *reachable* says nothing about where the
guard's bound sits. The operand lesson already in `factory/lessons.md` (T-008's
`index > count and count != 0`) is the same shape and did not fire, because the plan's guard table
had one measured counterfactual per row and the row read as complete. Cost: one whole round and
the 2 000 s of evaluation that had to find it.

Secondary, not this round's fault but worth recording: a task whose behavioural diff lives in
`tests/` leaves the mutation metric empty in `metrics.jsonl` (`planted: 0, survived: 0` reads like
a clean pass), so the trend cannot see the three real survivors. Both of this task's evaluations
raised the same note.

## Changes made

- `factory/lessons.md` (Planner): rewrote the operand bullet into "separate the guard from its
  *weakened* form" — for every guard a change adds or makes reachable, §Tests names the input that
  kills each of four weakenings (direction flipped, bound moved by one, an extra conjunct, the
  guard moved one slot along the chain), a limit needs cases on **both sides of the bound**, and a
  task text's example input only *reaches* its guard. Prevents: this round's three survivors and
  the round they cost.
- `factory/lessons.md` (merge/prune, to hold the 150-line limit): dropped the "restating a local"
  example (the `no-vacuous-asserts` gate measures that shape mechanically) and folded the
  guard-restatement example into the five-shape list that mentions it; moved the "`!=` needs a value
  on **each** side" rule from the harness-template bullet into the operand bullet, where it now
  reads as one of the four weakenings; shortened the T-033 "a green run prints 577 expected-mismatch
  lines" example, which item 1 of this task just made stale (a green run now prints none).
- `fitness/manifest.json`: unchanged. Nothing here is ratchetable: the run's mutation metric is
  empty rather than good, and every gate it did measure sits at a `fixed` style limit or an
  already-ratcheted hard zero.

## Proposals

1. `fitness/mutate.sh` plants only on the `src/` lines a task changed, so a task whose `src/` diff
   is comments and test fixtures prints `not applicable (no mutable src/ line changed…)` and
   `metrics.jsonl` records `planted: 0, survived: 0` — indistinguishable from a clean sweep — even
   when the task adds behavioural guards to `tests/`. T-048's three real survivors were found only
   by hand-planting, in both rounds. Please extend the pass to the `tests/` lines a task changed
   (the harness's guards and counters, not the `expectError` calls themselves), or at minimum make
   the Mutation section say "0 planted: the diff touches no src/ line" so an empty score is not
   read as a pass.
2. Backlog: `src/quant/iq_tables.zig:9` — "The grid entries hold four element values packed
   little-endian into one integer" is false for the u64 grid that joined that file (the lessons
   cite it as a live false comment). T-048's sweep covered the golden table's per-file counts only.
