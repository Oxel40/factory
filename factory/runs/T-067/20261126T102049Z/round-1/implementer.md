# T-067 round 1 — implementer

## Summary

The plan's three files were already in the tree from the orchestrator's commit `0d075c8`, and that
commit is correct as written: I changed no line of `src/` in this round. What I did was run every
§6 step and §7 check against that tree and confirm each number the plan predicts, then run both
mutation runs. Every §6 check printed the number the plan predicted, and the two byte-diffs of §6
step 4 printed nothing, so the move is a move.

Final state, pasted after my last command (the tree is byte-identical to the orchestrator's commit):

```
$ zig build && zig build test; echo exit $?
exit 0
$ wc -l src/quant.zig src/quant/dequantize.zig src/quant/testing.zig
   37 src/quant.zig
  389 src/quant/dequantize.zig
  462 src/quant/testing.zig
$ diff <(git show 101001f:src/quant/dequantize.zig | sed -n '1,389p') src/quant/dequantize.zig
$ diff <(git show 101001f:src/quant/dequantize.zig | sed -n '403,841p') <(sed -n '24,462p' src/quant/testing.zig)
(both printed nothing)
```

Step 5 (no fixture symbol left in the product file; the kept one still used):
`grep -c 'attn_\|norm_\|fixture_data\|…\|Fixture' src/quant/dequantize.zig` → `0`, and
`grep -c 'fixture_block_bytes' src/quant/dequantize.zig` → `4`.

§7 items 9 and 12: `grep -c '\busize\b'` → `0` in `src/quant/testing.zig` and `0` in
`src/quant/dequantize.zig`; `awk 'length > 100' src/quant/testing.zig | wc -l` → `0`;
`grep -c 'assert('` → `src/quant/dequantize.zig:10`, `src/quant/testing.zig:24` (10 + 24 = 34, the
base file's count). The 11 `test` declarations split as §7 says: 5 in `dequantize.zig` at lines 141,
239, 260, 271, 294, and 6 in `testing.zig` at lines 176, 221, 264, 340, 388, 433 — the six names of
§7 items 1-6, in that order.

The acceptance's third clause, measured directly with the analyzer as well as by the mutation run.
`analyzer --mutants` on the three versions of the file counts these `limit` mutants:

```
== $TMPDIR/base_dequantize.zig (git show 101001f:src/quant/dequantize.zig)   7 limit
   attn_info_bytes attn_row_bytes attn_rows norm_offset norm_row_bytes norm_rows padding_fill
== src/quant/dequantize.zig (after the move)                                 0 limit
== src/quant/testing.zig                                                     7 limit
   attn_info_bytes attn_row_bytes attn_rows norm_offset norm_row_bytes norm_rows padding_fill
```

so the file the acceptance names now plants nothing in fixture code, and its seven fixture-constant
mutants live in the new file, where the whole-diff run below generated all seven, found 6 unable to
compile, and killed 1. That one killed mutant is the only line of the seven the `comptime` byte map
does not price — `testing.zig:38` `const padding_fill: u8 = 0xEE;` → `= 239` — and the test's two
`@as(u8, 0xEE)` gap needles read it off the parsed file without naming the constant.

No new entry in `tests/equivalent_mutants.jsonl` was needed: both runs report 0 survivors, and the
existing `src/quant/dequantize.zig:126` claim is still matched (pasted under Fitness).

## Files changed

Nothing by me. `git diff --numstat HEAD` (HEAD = the orchestrator's `0d075c8`) prints nothing, and
`git status --short` is empty. Against the task base, the three files of §3 are as planned:

```
$ git diff --numstat 101001f9d8d509dcf675e2a4d5c1ec8d4bbde90d
1	0	src/quant.zig
0	452	src/quant/dequantize.zig
462	0	src/quant/testing.zig
```

(The plan's §3 predicted `+1 −0`, `+0 −452` and a new 462-line file; the run also lists
`task.md`, `plan.md` and `orchestrator.md`, which are the orchestrator's own files under
`factory/runs/`, not mine. `dequantize.zig` is 452 lines shorter than its 841 at the task base,
above the 250 the acceptance asks for.)

`zig fmt src build.zig` changed nothing; `zig fmt --check src build.zig` is clean.

## Deviations from the plan

None. One note on how the two mutation commands had to be spelled, which is not a deviation in the
change: the plan's §6 steps 8-9 assume the work is unstaged and untracked, and the orchestrator
committed it, so `git diff --numstat` against `HEAD` is empty and step 9's run had to name the task
base, which my prompt already did (`101001f…`). Step 8's command needed no change, because
`fitness/mutate.sh`'s header says a file named after the base "is mutated whole, as if every line had
changed", so `HEAD` there only selects which claim file applies — the run below did mutate all of
the moved 389-line file, and it printed "all of `src/quant/dequantize.zig`".

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/f/fitness"` — exit 0, header line and the rows §6 step
7 pins:

```
### Fitness: all gates pass
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-never-shrink | tests | 459 | no_decrease - | 459 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| assertion-density | assert_density | 2.04296875 | >= 2 | 2.04296875 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 843 | no | pass |
| size | loc | 24451 | track - | 24439 | no | pass |
```

`tests` is 459 in this run with `previous` 459, so the count did not move. `fuzz_edges` came out 844
where §8 recorded 824 in the planner's session and 843 in `fitness/history.jsonl`; §8 says the
number tracks Zig's corpus cache, and the row is advisory and passing.

The round's mutation run (my prompt's command, all lines changed since the task base):

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 101001f9d8d509dcf675e2a4d5c1ec8d4bbde90d
### Mutation: 1 of 1 mutants killed (lines changed since `101001f9d8d5`)

6 did not compile and count for nothing; 3 s.

No mutant survived.
```

`mutation.json`: `zig_files_changed` 3, `mutants_generated` 7, `mutants_planted` 1,
`mutants_invalid` 6, `mutants_killed` 1, `mutants_survived` 0, `mutants_equivalent` 0, `seconds` 3.
§6 step 9 predicted the same, with "5 s" where this machine took 3 s. No survivor, so no claim.

The acceptance's own run, the file `task.md` names (197 s):

```
$ bash fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig
### Mutation: 24 of 25 mutants killed (all of `src/quant/dequantize.zig`)

1 did not compile and count for nothing; 197 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/quant/dequantize.zig:126` arithmetic: `const run_end: u64 = @intFromPtr(blocks.ptr) + @as(u64, blocks.len);` → `const run_end: u64 = @intFromPtr(blocks.ptr) - @as(u64, blocks.len);`: …
```

(the `…` is only my elision of the existing claim's reason text, which is unchanged in
`tests/equivalent_mutants.jsonl` and was not edited.) `mutation.json`: `mutants_generated` 26,
`mutants_planted` 25, `mutants_invalid` 1, `mutants_killed` 24, `mutants_survived` 0,
`mutants_equivalent` 1. I did not measure the plan's base-tree comparison ("25 of 26", "7 did not
compile"), so I claim nothing about it; the direct `analyzer --mutants` counts above are my evidence
for the fixture leaving the file.

All gates pass, both mutation runs report 0 survivors, and no equivalent-mutant claim was added.

## Concerns

- The task base is `101001f`, the orchestrator's code commit is `0d075c8`, and the plan's header
  cites `101001f` as "this session's `HEAD`". A later role that runs the acceptance command with
  `HEAD` gets the moved file (the run above did, and it is the right one), while a later role that
  runs the plan's §6 step 9 with `HEAD` would mutate nothing, since the three files are already
  committed at `HEAD`. Use `101001f` as the base for the whole-diff run.
- `dequantize.zig` remains the file the plan's §1 hotspot analysis cares about, and this move is
  what the task asked for: it drops 452 lines and its whole fixture. Nothing in `src/quant/`
  changed beyond the three files, and no test name, body, literal or comment moved with an edit —
  the two §6 step 4 byte-diffs are the proof, and they print nothing.
