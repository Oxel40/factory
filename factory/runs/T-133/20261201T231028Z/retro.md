# T-133 retro — Split `src/cli/forward.zig`, with one synthetic model-image builder

Attempt `20261201T231028Z`, `pipeline: builder`, base `27239116b22b`. 2 rounds, APPROVE,
0 fitness-gate failures, no timeouts or stalls (compactions: builder 3, implementer 2,
evaluator 2).

## Outcome

The split itself was right the first time: `src/cli/forward.zig` 1 689 → 714 lines, its tests
into `src/cli/forward_test.zig` (1 911), one model-image writer into `src/model/testing.zig`
(+315/−5) shared by four former copies, and every moved block came out byte-identical — the
committed product diff is 6 files, 2 288 added / 1 965 removed. Round 1 passed every gate and was
still REVISE, for one item: the new writer had **no test of its own**, and its arithmetic survived
a hand-plant. Round 2 closed that item and the two wording items in one pass (2 553 s) and was
approved. Cost: 2 rounds, ~11 150 s of role time (builder 3 901, implementer 2 553, evaluators
1 514 + 3 182).

## What went well

- **The move was verified, not asserted.** The round-1 evaluator ran `appendix_extract` over §3's
  five fences and diffed each against the tree: empty for all four moved blocks, with one
  deliberate 28-line block deleted (`git diff --no-index -w` empty). The byte-identity acceptance
  clause was measured in the round that wrote it — the command's stdout compared before and after
  (84 records, 1 179 bytes at the base, 2 446 after the report change), plus a broken-capture
  control that prints nothing and exits 1. The `referenced-files` and `registered-files` gates were
  green after the split, so the new file is reached from `src/cli.zig`'s roots.
- **The REVISE was earned by measurement.** Three hand plants; the first,
  `image_row_bytes(row) { return @as(u64, row.bytes.len); }`, left 669/669 green, and the
  evaluator recorded *why the tool could not see it*: every function of the new writer carries the
  `/// Test helper:` doc comment the mutation tool skips
  (`fitness/analyzer/src/mutants.zig:541-548`; 39 of them in that file), so round 1 planted 4
  mutants, all in `forward.zig`'s guards, and nothing in the writer's ~140 new lines.
- **Round 2's fixes were exact.** Offsets pinned as literals 0/32/96 against sizes 24/40/52 with
  the padding bytes pinned to zero; `image_data_bytes`'s own table empty and one row too big; the
  false assert sentence replaced with arithmetic that reproduces
  (892 = 444 × 2.0045045045045045); the literal `28` restored; `weights.zig:843`'s stale comment
  corrected. `tests` 669 → 672, floor 561.

## What went wrong

1. **The builder wrote its §Tests after the measuring, and stopped early.** At 3 901 s of a 7 200 s
   cap (stop-editing line at second 5 400) it reported §7's two writer tests as "**not** written:
   the budget ended after the gate table was green" and called them "the first thing a later round
   should add". So the run spent a whole round (5 735 s of round-2 build plus evaluation) on tests
   its own §7 had dictated and could have written in the first hour. Root cause is order, not
   budget: the capture and the before/after gate table are the expensive part, and the prompt's
   clock rule says the *checks* come before the next case at the deadline — it never says the
   planned tests come before the capture.
2. **The `fitness-prediction` fence was the whole `run.sh` report, not its `.metrics` object**, so
   the document check read `pass`/`results`/`logs` instead of an object of numbers:
   `plan_problems: 1` and `plan_prediction: {}` in the metrics. T-133 measured every metric and
   wrote all 13 §8 rows, and none of them was ever compared with what the round produced — the
   third run to lose that row (T-100, T-102), and the first whose fence was *too large* rather than
   empty, which is why the existing guidance ("so is an *empty* fence") did not cover it.
3. **§7's per-file test counts were quoted, not measured** — "the 26 tests of `forward.zig`"
   against 24 at the base, "its 19 tests" for `weights_test.zig` against 21 — and its §8 prediction
   "669 → about 693" added the tests it was also *moving*. Round 1 measured 669, round 2 672. The
   round-1 report spent a Deviation reconciling the plan with itself, calling it a "false §7 count"
   when the plan was simply wrong about the base. Fourth run in that class (T-110's §9 exemptions,
   T-120's six §7 items, T-129's five `*.bin:N` needles); it cost no round because the implementer
   caught it, which is the argument for a checker, not a fifth paragraph.
4. **The reason for *not* claiming an equivalent mutant was arithmetic, and it was false.**
   Deviation 1 justified leaving the two `dims[i] >= 1` guards untested with "the pairing assert two
   lines below already refuses a zero dimension (0 against 24 bytes)". The round-2 evaluator
   measured the truth: for a self-consistent row (`.{ .dims = {0,1,1,1}, .bytes = &.{} }`) the
   pairing prices 0 against 0, `builder.zig:273` guards only `dimensions.len`, and deleting both
   guards leaves 672/672 green. Two guards in the new writer ship unfired, and the sentence that
   excused them was not run. Same shape as T-102's false "provably equivalent, the ids are
   distinct"; it cost a nit, not a round, and the nit is already in the backlog.
5. **Telemetry that does not reconcile.** `metrics.jsonl`'s T-133 row says `product_diff_files: 51,
   product_diff_lines: 5384` and `change_locality.files: 51`, while `git diff --numstat
   27239116b22b 927cb42 -- src tests bench build.zig build.zig.zon` prints 6 files and 4 253 lines;
   both round reports' `git diff --numstat 2174c8b` tables list T-102's files among 51 "changed"
   rows, and that hash now names `factory: T-133 done`. The row's mutation fields (4 planted,
   4 killed, 3 invalid, 54 s) match neither journal file (`round-1/fitness.json` has
   `"mutation": null` and its markdown says "not applicable: the tests fail before mutation can
   run" with `test_ok: 1`; `round-2/fitness.json` says 7 planted, 7 killed, 3 invalid, 18 s).
   Nothing in this run was judged wrongly because of it, but `change_locality` and the mutation
   trend are the numbers a later ratchet would be set against.

## Changes made

- `factory/agents/builder.md` — §Tests comes before the before/after capture and the gate table,
  with this run's price attached (3 901 s used of 7 200; the round cost 5 735 s). Prevents: a round
  spent on tests the plan already dictated, which was this run's only round.
- `factory/agents/builder.md` — the `fitness-prediction` fence is the run's `.metrics` object **and
  nothing else**. Prevents: `plan_prediction: {}` and the silently lost plan-vs-actual row.
- `factory/agents/builder.md` — a per-file test count quoted in §3/§7 is `grep -c '^test '` on that
  file at the task base, and a move adds no blocks. Prevents: §7's 26/19/693 and the Deviation
  spent reconciling them.
- `fitness/manifest.json` — two new gated functions over metrics the runner already measures:
  `forward-check-runs-gate` (`forward_ok == 1`) and `forward-layers-never-shrink`
  (`forward_layers`, `no_decrease`, 36 on main). Prevents: a round where `app forward --check`
  fails, or a computed layer goes back to `missing` while the run still exits 0, with every other
  gate green — T-133's central acceptance clause ("the bytes it prints do not change") had no gate
  behind it, only the plan's pasted capture and the evaluator's reading. This is T-099 proposal 2
  ("gate it once a later task merges a clean row"); T-102 and T-133 are two clean rows. The tracked
  rows are untouched, so `factory/ratchet.sh <old> <new>` exits 0, and the shape copies the existing
  `citations-bad` / `citations-never-grow` pair.
- `factory/agents/retro.md` — how to read a `pipeline: builder` run: there is no planner session,
  `plan_problems` is checked *after* round 1, so the fence's shape, §7's counts and any unwritten
  §7 test belong to one session that also owns the build, and the metrics line names `builder`
  (cap 7 200 s, stop-editing line 5 400 s), not `planner`. Trims elsewhere kept the section under
  its cap.
- `factory/lessons.md` — unchanged (1 794 of 1 800 words; the three fixes are builder-side and went
  into the builder's own Guidance).

The evaluator's three nits needed nothing from me: `nits_followup` already wrote them into
`BACKLOG.md` under `### Nits from T-133`.

## Proposals

1. **Make a vacuous mutation pass visible.** The `/// Test helper:` doc comment makes the analyzer
   skip the whole declaration (`fitness/analyzer/src/mutants.zig:541-548`), and
   `src/model/testing.zig` carries 39 of them, so nothing at all was planted in the ~140 lines of
   fixture arithmetic this task created, while the gate printed "7 of 7 killed". Please add to the
   mutation JSON, per file, how many mutable lines were skipped and under which rule, so
   `metrics.jsonl` can hold a `mutants_skipped` the way it holds `mutants_planted`; and decide
   whether arithmetic in `src/*/testing.zig` should be plantable at all — it prices every golden
   file's offsets, and the only thing that caught its bug was an evaluator planting it by hand.
2. **Extend the accepted plan-literal checker to per-file counts.** Same class as T-110, T-120,
   T-128 and T-129: the checker should also verify a count that §3/§7 quotes about one file against
   the base (`git show <base>:<file> | grep -c '^test '`, `wc -l`) and arithmetic on its own
   numbers (a move adds no blocks). Seconds of work; T-133's §7 had three such numbers wrong.
3. **Reconcile the run's diff and mutation telemetry.** `product_diff_files`,
   `product_diff_lines` and `change_locality` for T-133 (51 files, 5 384 lines) are not the task's
   diff (6 files, 4 253 lines from the recorded `base_commit`), and the row's mutation fields match
   no `round-*/fitness.json` in the journal, while `last_mutation` reads only the last round's
   file. Before anything is ratcheted on diff size or the mutation trend, one source should be
   canonical.
4. **Backlog, from `factory/hotspots.sh report . 20`: T-133 moved the hotspot rather than resolving
   it.** `src/model/testing.zig` is now the top "refactor" file — 874 lines, 3 tasks, 547 lines
   changed, complexity 127, max 20 per function — and it holds two unrelated fixture families: the
   `Fixture`/config metadata fixture, and the new model-image writer with its `fork`-based abort
   probes. T-103, T-104 and T-139 each add more fixtures to the same file. Propose a split task
   **before T-103** (metadata fixture vs image writer + probes), and a second for
   `src/cli/forward_test.zig` (1 911 lines; its own round-2 Concerns names three concerns inside it:
   capture fixtures, image tables, walk tests).

## Reverted by the orchestrator

- factory/agents/retro.md (over 4000 words)
