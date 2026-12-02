# Retro T-140 — Replace the asserts that restate a guard (approved, 1 round)

## Outcome

A builder-pipeline session planned and built a 5-line diff: the four `guarded_asserts` offenders
deleted and one orphaned trailing comment reworded, no test touched. Every gate green first try,
`guarded_asserts` 4 → 0, `assert_density` 2.0066 → 2.0022, verdict APPROVE with `## Nits` None.
The plan's one designed replacement was written, measured and deleted again as a restatement the
task forbids, and the evaluator hand-planted it (824/824 green) to prove no test can pin it.

## What went well

- **Deviation 1 is the model case for a task about asserts.** The builder did not ship §4 item 4's
  `assert(ple.head_count <= ple.head_vocab_sizes.len);` because the two arrays are declared with one
  bound (`config_rules.zig:68,69`) and the file's own `comptime` block already asserts those lengths
  equal (`:75`), so no `Ple` satisfies one bound and fails the other. The evaluator planted the line
  and the whole suite stayed green — the deviation has machine evidence, not an argument.
- **Revisions stayed in the plan.** Five `Revised during the build:` notes keep the original
  sentences in place (plan.md:21, 43, 81, 134, 155), so all four deviations grep-hit in the file the
  evaluator judges. T-102's failure mode (deviations whose plan sentences had been retyped away) did
  not recur.
- **The `fitness-prediction` fence was pasted, not typed**: `plan_prediction_off: 0` across 45 keys —
  after four builder runs in a row whose fence was broken or absent (T-100, T-102 ×2, T-133).
- **The vacuous mutation section was named, not read as a pass.** The footer says nothing was planted
  (every changed line holds `assert(`), the report said `mutants_planted` is null rather than 0, and
  the evaluator ran ten hand plants — nine killed, including the two ordering and boundary ones —
  which is the round's real evidence.

## What went wrong

1. **The run's only `plan_problems` line is a citation form.** The plan cites its own §4 item 4 as
   `§4.4`, three times; the document check reads every `§N.M` as a heading reference and the builder's
   contract has sections 1–9 with no sub-headings, so the form can never be satisfied in a builder
   plan. `factory/agents/planner.md` has carried the fix for a while ("Cite a §Tests item as
   `§7 item 11`, never `§7.11`"); the builder prompt does not, and the builder is now the role that
   writes plans. Cost zero rounds, and left the humans a `plan_problems: 1` line on a flawless run —
   the fifth consecutive builder attempt to print a document-check line.
2. **Density numbers composed rather than measured, twice, in one run.** §8's typed
   `2.0044117647058822` matches neither tree that was actually run (`2.0044150110375276` with the
   added assert, `2.0022075055187636` shipped), and the report's Concern 1 calls `906/453`
   "1.9999779, below the gate" when it divides to exactly `2.0000000000000000` and passes. This is
   T-102's shape again, and it survived because the existing guidance is phrased about *retyping a
   patch*, not about predicting a ratio or stating headroom. Related: the plan priced the density row
   on one term only. `layer_kind`'s deletion took that function to 4 lines, so it left the
   denominator (`density_functions 454 → 453`) — `907/454 = 1.9978` would have failed the gate. Both
   disclosed, so no round was lost; the next assert task will compute it in its head again.

## Changes made

- `factory/agents/builder.md`, "when the build teaches you otherwise" bullet — added: in a revision
  note, cite an item as `§4 item 4`, never `§4.4`, with T-140 as the example. Prevents: a
  `plan_problems: 1` / "fails 1 document check(s)" line on a plan that is complete.
- `factory/agents/builder.md`, "Never compose a gate's ratio" bullet — now also forbids *predicting*
  a ratio, and says the two terms move independently: an assert deletion can take its function under
  `density_lines_min = 5` and out of the denominator (`454 → 453`, the only reason this gate passed).
  Prevents: an §8 "after" column no run printed, and a density row priced on one term.
- Same bullet — a headroom figure is the output of a division you ran (`awk 'BEGIN{print 906/453}'`).
  Prevents: a Concern telling the humans the floor is one assert away when it is two.
- `factory/lessons.md`: unchanged (1794/1800 words, and both fixes are builder-specific).
  `fitness/manifest.json`: unchanged — `comment_ratio` 0.303 against 0.307 is not margin, the length
  metrics are at their fixed limits, and the one advisory row worth gating is the humans' (below).

## Proposals

1. **Gate `no-guarded-asserts` — but decide the order first.** The task's own acceptance clause says
   the humans do this after T-140, and the row measures 0, so gating is a one-word manifest change.
   The catch: `fitness/analyzer/src/vacuous.zig` matches only the *token* complement in the same
   block, so gating now ratchets one spelling while the reworded family stays in the tree —
   `config_rules.zig:151,152` (`> 0` asserts under `== 0` guards), `:180`
   (`assert(ple.head_count == derived);` under `if (derived != @as(u64, ple.head_count))`), `:179`
   (`ple.ngram_size <= ple.layer_multipliers.len`, where `layer_multipliers` is
   `[ple_ngram_size_max]u64`, so it is that guard's complement with the length reworded),
   `config.zig:205`, `file.zig:137`; 60 comments in `src/` say `// Paired`. Either widen the matcher
   and then gate, or gate now and queue the sweep as a backlog task.
2. **`assert_density` headroom, and the metric's denominator.** The shipped tree is
   `907/453 = 2.0022075055187636` over a floor of 2 marked `fixed` — two assert-slots of headroom, and
   no factory role may raise the floor. A function that drops below `density_lines_min = 5`
   (`fitness/analyzer/src/main.zig:923`) leaves the denominator, which is what saved this round
   (`907/454 = 1.9977973568281939` fails). Decide whether a once-counted function stays in the
   denominator when it shrinks; and note that any task deleting the family in (1) must add a real
   assert per deletion or fail the floor.
3. **Or fix the checker instead of the prompt** (the prompt now has its half): `plan_problems` could
   accept `§N.M` where `§N` has a heading and item `M` is a numbered list item in it, since the
   builder contract defines no sub-headings at all.
