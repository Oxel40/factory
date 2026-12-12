# T-103 round 2 — implementer

## Summary

Round 1 failed two gates: `function-length` (89 > 70) and `no-surviving-mutants`
(`src/model/reference.zig:51 limit survives`). Both are fixed; the final
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit5"` run printed `### Fitness: all gates pass`
(exit 0, 17:39 UTC). Nothing in `src/`, `tests/` or `bench/` changed except the three files below.

Round-2 diff (`git diff --numstat HEAD`):

```
23	9	src/cli/forward.zig
34	25	src/cli/forward_test.zig
20	4	src/model/reference.zig
```

Task-wide diff against the task base `0f850e8f2eb0` (`git diff --numstat 0f850e8f2eb0 -- src tests`):

```
222	27	src/cli/forward.zig
458	2	src/cli/forward_test.zig
2	0	src/model.zig
184	7	src/model/layer.zig
328	0	src/model/ple.zig
317	0	src/model/ple_test.zig
55	0	src/model/reference.zig
17	0	src/model/testing.zig
3	0	src/ops.zig
1	1	src/ops/hyper.zig
71	1	src/ops/ple_rows.zig
142	0	src/ops/ple_score.zig
1	0	tests/equivalent_mutants.jsonl
```

## Files changed

- `src/cli/forward.zig` — `block_checkpoint` (79 lines) split: its routing half moved into a new
  `route_checkpoint` (the two id windows compared, the verdict chosen, the `Route` built).
  Measured by the analyzer: `block_checkpoint` 57 lines, `route_checkpoint` 31,
  `ple_stage_diffs` 49, `check_model` 70 (now the tree's longest, `fn_lines_max 70`).
- `src/cli/forward_test.zig` — `walk_ple_capture` (89 lines) split: the capture directory
  (residuals, routing, the ten PLE stage files and the digest list over them) moved into a new
  `write_ple_capture`. Measured: `walk_ple_capture` 48, `write_ple_capture` 41. No assertion,
  needle or fixture value was dropped or weakened in the move.
- `src/model/reference.zig` — the surviving limit mutant. `ple_stage_name_bytes_max` is now the
  exact width its own doc comment states: `ple_query_normed` (16 bytes, the longest stem), `-`, a
  two-digit block number, `.bin` — `23`, not `32`. New test
  `the PLE stage name bound is the length of the longest name it builds` calls the builder with a
  buffer whose width is written as the literal `[23]u8` (the pattern already used by
  `the block name is built into a buffer of the bound it is priced at` and
  `the routing name bound is the length of the longest name it builds`), pins
  `"ple_query_normed-47.bin"` and asserts `name.len == ple_stage_name_bytes_max`, and pins
  `"ple_embd.bin"` at 12 bytes for the stage the graph builds once. The `comptime` row at
  `reference.zig:381` reads `>=` (with `==` the mutant fails at comptime, and mutate.sh counts a
  mutant that does not compile as invalid and worth nothing).

## Deviations from the plan

1. Plan §3/§4 shipped `ple_stage_name_bytes_max: u64 = 32` with the comment "the longest stage
   name, a block number of two digits, the `-` and `.bin`" — words that derive `16 + 1 + 2 + 4 = 23`,
   not 32. Round 1's `limit` mutant (`32 → 33`) survived exactly because the extra slack is
   invisible to every input. I set the constant to the 23 the comment states and pinned it, so the
   claim is now checkable. Measured kill of that mutant: the analyzer prints the planted line as
   `pub const ple_stage_name_bytes_max: u64 = 24;`, and `zig build test` on the planted copy exits 1:

   ```
   error: 'model.reference.test.the PLE stage name bound is the length of the longest name it builds' terminated with signal ABRT with stderr:
          thread 417292 panic: reached unreachable code
   ```

2. Plan §8's `function-length` row gives base 69 and expected `<= 70`; the round-1 tree shipped 89.
   The two splits above are what the plan's own row asks for; no behaviour changed.

## Feedback addressed

- `function-length offenders: src/cli/forward.zig:570 block_checkpoint() is 79 lines` and
  `src/cli/forward_test.zig:2108 walk_ple_capture() is 89 lines` — both split as above; the gate now
  reports `function-length | fn_lines_max | 70 | <= 70 | pass` and no offenders are listed.
- `no-surviving-mutants offenders: src/model/reference.zig:51 limit survives` — killed by the new
  test (paste above), not claimed. I hand-planted it (restore point a `$TMPDIR` copy, verified
  restored: `sed -n '51p'` reads `= 23;` and `git status --short` lists only the three changed
  files).
- The round-1 claim in `tests/equivalent_mutants.jsonl`
  (`src/cli/forward.zig:389 statement-delete`, the `errdefer gpa.free(memory);`) is untouched and was
  counted equivalent again this round: `41 of 42 killed ... mutants_equivalent 1`.
- The evaluator did not run in round 1, so `round-1/evaluation.md` does not exist
  (`ls factory/runs/T-103/20261212T141713Z/round-1/` → `feedback.md fitness.json fitness.md`); the
  fitness table was the whole feedback.

## Fitness

`zig build && zig build test` exit 0; `zig fmt src build.zig` changed nothing after that;
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit5"` exit 0 at 17:39 UTC:
`### Fitness: all gates pass`. Metrics that moved:

```
| function-length | fn_lines_max | 70 | <= 70 | 65 | yes | pass |
| assertion-density | assert_density | 2.018552875695733 | >= 2 | 2.0251937984496124 | yes | pass |
| tests-never-shrink | tests | 760 | no_decrease - | 738 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.307 | 0.303 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | ... | no | pass |
| size | loc | 41066 | track - | 39301 | no | pass |
```

Every other gate row reads `pass`; the run listed no offenders section. The advisory real-model
block is unchanged from round 1 — the ten PLE stage lines and the routes line, from this run:

```
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 9.5367431640625E-7 rel_l2 1.0420741858877392E-7
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 0 rel_l2 0
ple max_abs 2.9802322387695312E-8 rel_l2 9.703632351821787E-8
ple max_abs 2.9802322387695312E-8 rel_l2 8.26171618001804E-8
routes: 48, matching the capture in order: 0
```

That run leaves `mutation_runs -` (no `FITNESS_MUTATION_BASE`), so the mutation pass was run
separately, as below.

### Mutation

`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh .
"$TMPDIR/mutation" 0f850e8f2eb064b96023a5ece81690763fccddc7` (the prompt's command, 608 s):

```
### Mutation: 41 of 42 mutants killed (lines changed since `0f850e8f2eb0`)
10 did not compile and count for nothing; 608 s. ... Only the first 52 of 105 ran.
No mutant survived.
```

The 600 s budget stopped it after 52 of the 105 generated mutants, so the tail was run in two more
passes over the files the budget left out (`mutate.sh` named-file mode), and the two single-line
mutants were hand-planted:

- `... mutate.sh . "$TMPDIR/mut-tail" 0f850e8f... src/ops/ple_score.zig src/model/ple_test.zig
  src/model/ple.zig` → `44 of 44 mutants killed (all of ...); 6 did not compile ... Only the first
  50 of 75 ran. No mutant survived.`
- `... mutate.sh . "$TMPDIR/mut-ple" 0f850e8f... src/model/ple.zig` → `42 of 42 mutants killed (all
  of `src/model/ple.zig`); 10 did not compile ... No mutant survived.` (all 52 of that file ran)
- hand plant `src/model/reference.zig:51` limit `= 23` → `= 24`: killed (paste above).
- hand plant `src/ops/ple_rows.zig:168` limit `= 760` → `= 761`: killed —
  `Build Summary: 29/31 steps succeeded (1 failed); 911/912 tests passed (1 crashed)`.

Per-file mutant counts of the changed lines (analyzer `--mutants`, changed-line lists from
`git diff --unified=0 0f850e8f2eb0`): `src/cli/forward.zig` 25, `src/cli/forward_test.zig` 3,
`src/model/ple.zig` 52, `src/model/ple_test.zig` 2, `src/model/reference.zig` 1,
`src/ops/ple_rows.zig` 1, `src/ops/ple_score.zig` 21, others 0 — 105 total. Every one was either
planted by one of the three passes or hand-planted by me; no mutant survived, and the single
equivalent is the round-1 claim.

## Concerns

- `assert_density` moved 2.0260 → 2.0186: the two splits add two functions to the density
  denominator. The margin over the 2.0 gate is now 0.0186 (~5 asserts). Any further split, or any
  assert deleted, should be checked against that gate.
- The 23-byte bound leaves no slack for a three-digit block number: `ple_stage_name`'s `bufPrint`
  uses `catch unreachable`, so a model with 100 or more blocks would panic there instead of
  refusing. I was cut at the stop-editing line while checking whether anything bounds
  `config.block_count` below 100 — the only hit is `src/cli/forward.zig:759`
  (`const blocks: u64 = @intCast(config.block_count);`), and I did not finish reading the loader —
  so this is unverified, not measured. The capture's record is 48 blocks and `forward.zig:199`
  asserts `checkpoints.len <= 48`.
- Each of the three `mutate.sh` passes was truncated by its own `MUTATION_BUDGET_S`; together they
  cover all 105 changed-line mutants, but a single run of this diff needs a budget around 1200 s
  (round 1's run took 1123 s for 104 generated).
- Plan §6 step 5's check (layers 0-2 at `rel_l2 <= 1e-3`) still fails, unchanged from round 1:
  layer 1 reads `0.0011942177019980756`, layer 2 `0.0033145187907724985`, while every PLE stage
  line is at rounding size (worst `9.5367431640625E-7` max_abs). The plan itself attributes that
  distance to the mixing and the mixer (T-140's delta-net), and `routes: 48, matching the capture
  in order: 0` — the plan's §1 goal "their routes must `match`" is not met by this tree.
