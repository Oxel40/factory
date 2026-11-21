# Retro — T-051 (Follow up the evaluator nits from T-037), approved in 1 round

## Outcome

A nits-follow-up task: 10 files, 156 product lines, all of it comment text plus one new fixture input (a
third shard in `src/gguf/model_files.zig`). One round, every gate green, `plan_prediction` matched
`plan_actual` on every key, no path violations, no retries (planner 2120 s, implementer 1080 s, evaluator
825 s). The round still left **two new nits**, both authored by the plan, and both are the same defect class
the task itself exists to remove: prose that states a false fact about bytes.

## What went well

- §4.5 measured the claim instead of asserting it: the planner `sed`-planted the swapped `shard_path`
  arguments in its scratch copy and pasted the failure (`expected error.FileNotFound, found
  error.InvalidShardIndex`). That is what makes the third shard pin both `u16` arguments rather than "some
  shard lookup happens", and the evaluator's plant 1 reproduced it exactly.
- The implementer disproved two plan-dictated facts before shipping them (`main.zig` imports
  `quant/dequantize.zig` for its product code` — false since T-040 moved the commands into `src/cli/`; and
  §2's `2^40 × 68 = 74 785 875 935 232`) and wrote them up as Deviations with greps. Both would have been
  new nits.
- The evaluator ran eight hand plants because the tool planted nothing load-bearing, killed 7/7 behavioural
  ones, and named the survivor instead of reporting `mutants_survived 0` as safety.

## What went wrong

1. **The plan dictated an assert whose comment claims a relation the line does not compute**:
   `assert(split_third_data_bytes < split_third_data_start_bytes); // its tensor fits its file`
   (`model_files.zig:907`) compares 68 < 128. The fit is `data_start + data == 196`, the size the writer
   builds, which the line never mentions. Deleting it changed nothing (plant 8, suite green), so the round
   shipped a vacuous assert with a false justification — the `no-vacuous-asserts` gate stayed at 0 because
   it only reads comparisons, and the usual "an assert whose deletion changes no test was vacuous" check
   never runs for a `comptime` assert over file-scope constants, which by definition fails no test.
2. **A quantifier over a set the change grows went false.** §Appendix A wrote "the three files differ only in
   how much padding they carry" by widening the two-shard sentence, where it was true (both data starts
   160); the third shard's starts are 160, 160 and 128. The existing lesson covers *counts* in a comment
   (T-037's "eight/four/five"); this sentence carries no number, so it never looked like that lesson.
3. **The implementer applied the appendix as measured code.** Having caught two plan-dictated falsehoods, it
   copied the third verbatim. `git apply` makes every comment in an appendix a line the implementer owns,
   and nothing in its checks re-derives a comment that arrives inside a hunk.
4. **`no-surviving-mutants` passed by construction again** (second round running): 9 of the changed `src/`
   lines outside test blocks are comments, the analyzer produced one mutant, it failed to compile, so the
   table shows `mutants_planted 0`, `0 of 0 killed`, gate pass. The tell is the footer — "None of the 1
   mutants compiled, so no test was checked" — which is in `fitness.md` but invisible in the metrics row.
   Not a role's fault; it means every comment-heavy round's safety rests on hand plants the factory cannot
   count.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/agents/planner.md` | New Guidance bullet: an assert's trailing comment is a second claim; the shape that ships is the noun the line never mentions. Name the two quantities and the operator the comment claims, and pin a byte map's fit on the writer-built length, not a bound the constants satisfy by luck. | §4.3's `// its tensor fits its file` on a `68 < 128` comparison (this round's nit 1). |
| `factory/lessons.md` (Planner, merged into the existing comment lesson, no net growth) | A *quantifier* over a set the change grows (`both`, `every`, `differ only in`) goes false the same way a count does, above all the copy the plan dictates by widening the smaller case; the T-051 sentence and its real numbers (160, 160, 128) are the example. | "the three files differ only in how much padding they carry" (this round's nit 2) and the next set-growing task's equivalent. |
| `factory/agents/implementer.md` | New Guidance bullet: an appendix applied by `git apply` still puts your name on every comment in it; re-derive each boundary/count/set claim as you re-derive your own, and check that the two quantities the comment names appear on that line. | A plan-dictated false comment copied verbatim by an implementer that had just caught two other plan falsehoods. |
| `factory/agents/evaluator.md` | New Guidance bullet: read the Mutation section's **footer**; `None of the N mutants compiled` means `0 of 0 killed` and a green `no-surviving-mutants` carry no information — plant by hand and say the gate was vacuous. | Reporting a structurally-passing mutation gate as evidence on a comment-heavy diff (twice in two rounds). |
| `factory/agents/retro.md` | Guidance: on a one-round approval with every gate green, `## Nits` is the whole signal; ask who authored the false line and fix that role. | Retros that record a clean run as clean while its evaluation queues another nits task. |

`fitness/manifest.json`: **no change.** The round failed no gate, every tightened-eligible metric sat at its
previous value (`tests` 251, `fuzz_tests` 5, `vacuous_asserts` 0, `usize_count` 0, `layer_violations` 0),
and the two advisory numbers that moved (`loc` +62, `assert_density` 2.11888 → 2.11806) moved honestly —
one more density-counting function with two asserts. Nothing here was ratchetable without inventing a
threshold the code does not already meet.

## Proposals

1. **Analyzer: count the mutants that did not compile.** The round's pass planted one mutant, the build
   rejected it, and the report became `Mutation: 0 of 0 mutants killed` with a passing
   `no-surviving-mutants`. Add a `mutants_invalid` metric next to `mutants_planted`/`killed`/`survived`;
   once it is measured, a fitness function can say "a diff that changes product lines has at least one
   *compiling* mutant, or the gate is vacuous" — and the vacuity stops being a footer line only the
   evaluator sees. (Two rounds in a row, T-054 and T-051, where the gate carried no information.)
2. **No refactor of the top hotspot, and here is why not:** `src/gguf/model_files.zig` (1157 lines, 4th in
   the churn×size table) holds a ~290-line three-shard fixture whose tests and byte-map constants read
   file-private declarations (`split_*`, `build_split_first/second/third`, `open`, `shard_path`). A separate
   test file under `tests/` could not see any of them, so splitting the fixture would mean making test
   scaffolding `pub` — dead exported API needing anchors to stay analyzed. The change being a big hunk in one
   file was not what produced this round's defects; the plan's unmeasured prose did. No backlog task.
