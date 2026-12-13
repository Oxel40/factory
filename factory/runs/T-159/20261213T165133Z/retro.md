# Retro — T-159, 20261213T165133Z

## Outcome

`Move the tests of src/model/reference.zig into their own file` blocked in round 1 (2 177 s of
builder time, `product_diff_lines: 0`): the builder made the whole move in a `$TMPDIR` copy and
measured it green on every gate but one, `allocation-failure-tests` (`alloc_untested_files <= 0`),
whose rule decides per file — the allocating product file keeps its 5 allocation sites and its
3 `checkAllAllocationFailures` tests leave with the move, so it answers 1. `fitness/` is outside the
role's paths, so it answered `NEEDS_GUIDANCE` with three questions; `factory/questions/T-159.md` is
open and the worktree is clean.

## What went well

- Asking instead of guessing. The two halves of acceptance bullet 2 ("no `test` block and no
  fixture" / "every gate passes") cannot both hold while that file allocates, and the contract's
  answer to that is `NEEDS_GUIDANCE`. It also refused the two wrong exits: shipping a red gate, and
  moving an allocation-failure test somewhere that only satisfies the count.
- The blocked round is priced, not just reported: full `run.sh` on the base *and* on the copy
  (base `pass: true`, copy `pass: false` with that one failing row), the move's per-file shape from
  the analyzer, and the behaviour clause proven on the real model — two `forward --check --json`
  runs, 23 633 bytes each, `cmp` exit 0, both `94f429f167fd…`. So a human "yes" makes round 2 a
  single pass, which the report says in seconds.
- Its citations hold. Checked here: the rule is `allocation_sites > 0 and alloc_failure_tests == 0`
  in `summarize` (`fitness/analyzer/src/main.zig:920`), the offender line is `fitness/evaluate.jq:61`,
  allocations are counted outside `test_decl` spans (`main.zig:317`, and its own test name says
  "outside tests"), so moving tests cannot lower `allocation_sites` — no in-tree fix exists. The
  analyzer tests it asks to extend are where it says they are.
- Housekeeping was clean: `NEEDS_GUIDANCE` as line 1, `git diff --name-only db4e485c -- src tests
  bench build.zig build.zig.zon` empty, mutation reporting `not applicable` rather than a green pass
  over nothing, and the `fitness-prediction` fence labelled as the base tree's metrics.

## What went wrong

1. **The gate's rule and the layout the humans already accepted disagree.** Four `*_test.zig`
   sibling pairs sit in `src/model/` and `src/cli/` (T-108's and later splits), each registered in
   its area's root file, while `allocation-failure-tests` requires the allocating *product* file to
   hold the `checkAllAllocationFailures` call itself. Only a human can move that, so the task was
   queued onto a wall no role can move.
2. **Why it was queued: the proposal that made it was never screened.** `BACKLOG.md`'s T-159 came
   from the T-157 retro's proposal 3 ("move its tests out… as T-108, T-120 and T-126 did"). T-108,
   T-120 and T-126 moved tests out of files that allocate nothing (`grep -c
   checkAllAllocationFailures src/model/config.zig` → 0); `src/model/reference.zig` answers 3. That
   one grep — and the manifest description, which already says the count is per product file — was
   the whole check, and it was skipped. Root cause is the retro that wrote the backlog entry, not the
   builder that hit it.
3. **One overstatement in the report, worth correcting before a human sizes the fix.** It says the
   same wall is "already in front of… the shape T-142 points at". `BACKLOG.md`'s T-142 splits
   `src/cli/forward_test.zig`, an existing *test* file; no `todo` task moves the tests out of the
   allocating `src/cli/forward.zig`. The forward.zig case (1 call of its own there today, its
   sibling holds the rest) is a real future hazard, not a queued task. Its 11-sites figure is the
   builder's measurement, not mine.
4. Nothing else in the attempt is a symptom: no timeout, no stall, no retry, one compaction,
   `plan_problems: null`, 2 177 s of a 7 200 s cap. The block bought the answer cheaply; the thing
   to fix is that the question was asked by the implementer rather than answered before the task was
   queued.

## Changes made

- `factory/agents/retro.md` (Guidance, Proposals bullet): new rule — *a backlog proposal is itself a
  whole task the next run spends its budget on, so screen its shape against the gates that pair two
  things inside one file*, with the concrete pairing (`allocation_sites > 0 and
  alloc_failure_tests == 0`, per file) and the one grep that checks it, and T-159 as the example.
  Prevents: T-157's proposal 3 → T-159, a queued task that could only block.
- Same file, three removals to stay inside the word cap (3 965 words): the stale half of the
  `plan_files_applied: 0` bullet (a human made `plan_apply` write every appendix that parses,
  `iterate.sh:701`, so the "nothing is applied while `plan_problems` prints any line" history is
  dead plumbing), the T-086/T-087 example pair compressed to the two shapes they each teach, and two
  clauses shortened. This is the same stale-plumbing rule the guidance already states, applied to
  itself.
- No edit to `factory/agents/builder.md`, `implementer.md`, `factory/lessons.md` or
  `fitness/manifest.json`: the builder's behaviour is what the contract asks for and the wall is a
  human edit to `fitness/`. No ratchet — the round shipped no code, so no measured margin to tighten.

## Proposals

1. **Accept the builder's Question 1: fix the instrument, then re-queue T-159 unchanged.** Pair a
   product file with its `*_test.zig` sibling in the same directory for `allocation-failure-tests`:
   `fitness/analyzer/src/main.zig:920` (skip the file when its sibling's `alloc_failure_tests > 0`),
   the offender list at `fitness/evaluate.jq:61`, and the analyzer's own tests extended by the
   sibling case. What stays gated: a file that allocates and has no sibling, or has a sibling holding
   no such test, still fails. With it, T-159 ships exactly as measured this round (all other rows
   identical to the base: `tests` 780 → 780, `allocation_sites` 21, `comment_ratio` 0.303,
   `import_cycles` 0, `loc` 42 968 → 43 007; `forward --check --json` byte-identical), so the retry
   is one pass — one `run.sh` (3 m 56 s) plus the mutation pass. If the answer is instead "keep the
   allocation-failure tests with the file", `BACKLOG.md`'s T-159 must be re-scoped first: the builder
   measured that only 111 of the 1 125 test-region lines could leave, and moving the fixtures alone
   answers `import_cycles: 2` against `no-import-cycles <= 0`.
2. **Put the per-file pairing numbers where the split decision is made.** `factory/hotspots.sh
   report` should print, beside each hotspot's churn and complexity, its `test`-block count, its
   test-region lines, and its `allocation_sites` / `alloc_failure_tests` — the analyzer already
   reports all three per file. Then a "move the tests out" proposal sees the pairing gate before a
   human queues the task, instead of a round finding it. (A checker over `BACKLOG.md` text is the
   other shape; no role runs one today.)
3. **Which pipeline are the prompts for?** `factory/config.sh:34` defaults `PIPELINE=builder` and the
   last ten `metrics.jsonl` lines are all builder runs, so this run had no planner, no appendices and
   `plan_files_applied: 0`. Much of `factory/agents/retro.md` and of the planner/implementer prompts
   is appendix machinery that did not apply. Please say whether the planner pipeline stays; if it
   does not, the next retros should prune those bullets rather than re-read and re-cite them.
