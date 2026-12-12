# T-157 round 1 — implementer

## Summary

`src/cli/forward.zig` is split: the walk stays, the checkpoint report moves to a new module
`src/cli/report.zig` (380 lines, `wc -l`), and `forward.zig` falls from 909 to 581 lines. The move is
a copy plus qualification: `report.zig` holds 11 declarations, `forward.zig` holds 18, and the only
dependency runs `forward.zig -> report.zig` (analyzer: `layer_violations 0`, `import_cycles 0`).

What moved, with its doc comments and asserts: the records `Checkpoint`, `Stage`, `Route`,
`Route_verdict`, the five checkpoint-name constants, and the comparison/printing/capture-reading
helpers `print_checkpoint`, `print_route`, `print_stage`, `print_ids`, `write_report`,
`read_residual`, `read_route`, `keeps_same_experts`, `route_checkpoint`, `ple_stage_diffs`. New in
`report.zig`: the module header, `pub fn missing_checkpoint(block: u64) Checkpoint`, and the `pub`
markers the module boundary needs. New in `forward.zig`: `fn walk_and_report(...)`, which takes the
tail of `check_model` — `block_diffs` over the blocks, then `report.write_report`, with the walk's
two lists freed on every path out — and whose two asserts are the one-checkpoint-per-block count and
`runs.residuals.residual.len == runs.residuals.captured.len`.

The move is verifiable, not asserted: normalized for `pub` and the `report.`/area qualifications,
`report.zig` adds 7 lines that the base file does not already contain — 4 header lines, the rewritten
two-line comment on the checkpoint names, and `missing_checkpoint`'s two doc lines and signature —
and its body lines are the base's own (its `return .{...}` is the no-mixer return `block_checkpoint`
used to hold inline).

Measured before → after (both from a `fitness/run.sh` pass in this session, the base one on the task
base and the last one on the shipped tree):

| metric | base | shipped |
|---|---|---|
| `fn_lines_max` (whole tree) | 70 | 65 |
| longest function in the two files (analyzer, per file) | 70 (`check_model`) | 52 (`forward.zig`), 49 (`report.zig`) |
| `assert_density` | 2.018552875695733 | 2.014787430683919 (1090 asserts / 541 functions) |
| `tests` | 761 | 761 |
| `loc` | 41091 | 41145 |
| `comment_ratio` | 0.305 | 0.305 |
| `line_citations` | 100 | 100 |
| `pub_undocumented` | 20 | 20 |
| `usize_count` | 0 | 0 |
| `allocation_sites` | 16 | 16 (`report.zig` 0, `forward.zig` 9 with 1 `checkAllAllocationFailures`) |
| `forward_layers` / `forward_ok` / `forward_routes_matched` | 36 / 1 / 3 | 36 / 1 / 3 |

Behavior: `app forward --check "$M3"` and `app forward --check "$M3" --json` were captured from the
task base (`$TMPDIR/before-check.txt`, `$TMPDIR/before-check.jsonl`) and re-run from the shipped
binary (`$TMPDIR/final-check.txt`, `$TMPDIR/final-check.jsonl`):

```
cmp "$TMPDIR/before-check.txt" "$TMPDIR/final-check.txt";       echo $?   -> 0 (5689 bytes both sides)
cmp "$TMPDIR/before-check.jsonl" "$TMPDIR/final-check.jsonl";   echo $?   -> 0 (11723 bytes both sides)
```

Both exit 0 with no output: every printed byte, text and JSON, is the same.

## Files changed

`git diff --numstat 271bbf3628335b3fc54123c8d7305ea95dd0cd89 -- src tests`, plus the new file:

```
1	0	src/cli.zig
57	386	src/cli/forward.zig
12	11	src/cli/forward_test.zig
380	src/cli/report.zig	(untracked, new)
```

- `src/cli/report.zig` (new): the checkpoint report — records, comparison against the capture's
  files, the text and `--json` lines, `write_report`, and `missing_checkpoint`.
- `src/cli/forward.zig`: the walk only — capture and shards opened, runs, blocks stepped in order,
  the command entry — plus `const report = @import("report.zig");` and `walk_and_report`.
- `src/cli.zig`: `_ = @import("cli/report.zig");` in its test block, so the file is registered and
  reachable.
- `src/cli/forward_test.zig`: header names both files; `Checkpoint`, `Route_verdict`, `Stage`,
  `keeps_same_experts`, `print_route`, `read_residual` and `write_report` are now imported from
  `report.zig`. No test block moved, changed or was deleted: 28 blocks in `forward_test.zig` and 1
  in `forward.zig`, as at the base.
- `factory/runs/T-157/20261212T215106Z/plan.md`: §8 rows updated to measured numbers, `Revised during
  the build` notes, and the `fitness-prediction` fence re-pasted from the last `run.sh`.

## Deviations from the plan

1. `missing_checkpoint`, `route_checkpoint` and `ple_stage_diffs` are marked `pub`. §4 dicts them as
   "`fn missing_checkpoint(block: u64) Checkpoint` -- the checkpoint of a block this build runs no
   mixer over", without the marker; across the module boundary `forward.zig` cannot call a file-local
   `fn`. The same note is in §4 of the plan.
2. §4 says "`block_checkpoint`'s seven-line no-mixer return becomes … : 51 lines." The analyzer
   measures `block_checkpoint` at 52 lines and `check_model` at 52, `walk_and_report` at 46 — all
   under the task's 55, and the plan now carries that correction.
3. §4 asks for "a 5-line file header saying what the module is for." The header is four `//!` lines
   (the fifth line is the blank that follows it). §8's `comment-ratio` row was corrected to name the
   three new comment groups rather than one.
4. The base's comment "The four checkpoint names the report prints. `layer` and `ffn` are the two
   printed with a number; the `ffn` line names the experts that block's router picked." moved with the
   constants. The count is wrong at the base — there are five constants — and the second clause does
   not hold of the code beside it: `print_stage` prints a block number on the `ple` line too, and the
   `ffn` line prints no `max_abs`/`rel_l2`. It was replaced by a claim measured on the real report —
   all 108 lines of `$TMPDIR/final-check.txt` start with one of the five names:
   `grep -cE "^(input|layer|ffn|ple|logits)"` = 108 of 108.
5. `const route: Route = try route_checkpoint(...)` became `const route = try
   report.route_checkpoint(...)`. With the type in the other module the annotation plus the
   qualification is 102 columns; re-wrapping the call one-argument-per-line would take
   `block_checkpoint` to 61 lines, past the 55 the task sets. TigerStyle has no rule on local
   annotations and no gate reads them; the callee's signature names the type.
6. `check_model`'s doc sentence "Each block's whole layer runs here" now reads "runs in
   `block_checkpoint`", because after the split the layer no longer runs in that body. The chain was
   read, not assumed: `block_checkpoint` calls `model_layer.step` and `model_ple` runs.
7. §7 said "the two `checkAllAllocationFailures` rows"; three tests call it over this command
   ("every allocation of the command's read is reported, and none of them leaks", "the command's walk
   frees everything it allocated when one of those allocations fails", "every allocation of a PLE run
   failing is reported, and none of them leaks"), and `forward.zig` keeps its own for `mixer_run`.
   All stayed in `forward.zig`, which is what the `allocation-failure-tests` gate reads for it
   (`alloc_failure_tests 1`, `allocation_sites 9`; `report.zig` has 0 sites, so it needs none).

## Feedback addressed

Round 1 — none.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` on the shipped tree: **`### Fitness: all
gates pass`**, exit 0. Every gated row passes, including `function-length` 65 (≤ 70), `line-length`
100 (≤ 100), `assertion-density` 2.014787430683919 (≥ 2), `tests-never-shrink` 761,
`explicit-int-sizes` 0, `layering` 0, `no-import-cycles` 0, `referenced-files` 0,
`registered-files` 0, `allocation-failure-tests` 0, `comment-ratio` 0.305 (≤ 0.307),
`line-citations-never-grow` 100, `pub-documented` 20, `forward-check-runs-gate` 1,
`forward-layers-never-shrink` 36, `real-model-inspect` 1, `no-vacuous-asserts` 0,
`no-guarded-asserts` 0, `fuzz` 1, `golden-regen` 1, `format` 1.

Mutation, against the task base as the prompt gives it
(`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 830 /home/erik/factory/fitness/mutate.sh .
"$TMPDIR/mutation" 271bbf3628335b3fc54123c8d7305ea95dd0cd89`), run last on the shipped tree:

```
### Mutation: 39 of 39 mutants killed (lines changed since `271bbf362833`)
14 did not compile and count for nothing; 543 s.
No mutant survived.
{"zig_files_changed":4,"mutants_generated":53,"mutants_planted":39,"mutants_killed":39,
 "mutants_survived":0,"mutants_equivalent":0,"mutants_invalid":14,"mutants_truncated":false}
```

`mutants_truncated: false` and the tool named no further `MUTANTS_OFFSET`, so one pass covered every
mutant; `analyzer --mutants src/cli/report.zig` alone generates 51 of the 53, so the new file was
mutated whole, not only its changed lines. Nothing survived, so
`tests/equivalent_mutants.jsonl` gained no claim.

Also run green on the shipped tree: `zig build` (into `$TMPDIR/zig-final`), `zig build test` (exit 0,
and the fitness pass re-ran it, `test_ok 1`), `zig build test -Doptimize=ReleaseSafe` at the base and
in the fitness pass (`test_releasesafe_ok 1`), `zig fmt src build.zig` (no further change), and
`fitness/run.sh`'s own `fuzz` (`fuzz_ok 1`, `fuzz_edges 867`).

## Concerns

- The task's 55-line ceiling holds per file (`forward.zig` 52, `report.zig` 49 by the analyzer), but
  the tree's `fn_lines_max` is now 65, from `src/ops/attention.zig:attention`. The next task that
  grows that function has 5 lines of headroom before the manifest's 70.
- `src/cli/report.zig` has no allocation site (`allocation_sites 0`), which is why the allocation
  gate stays at 0 untested files. If a later change allocates there it needs its own
  `checkAllAllocationFailures` test, and the fixture lives in `forward_test.zig`.
- The records `Checkpoint`, `Stage`, `Route` and the checkpoint names are now `pub` in `report.zig`.
  `pub-documented` stays 20, but each new public name is a surface a later task can reach; the walk's
  invariants (one checkpoint per block, `checkpoints.len <= 48`) are asserted in `forward.zig` and in
  `write_report`, not by the constructor.
- `readme`/docs naming `forward.zig` as the whole command were not swept beyond the two module doc
  comments; `grep -rn "cli/forward.zig" src tests` prints only those two and the test header, all
  still true.
