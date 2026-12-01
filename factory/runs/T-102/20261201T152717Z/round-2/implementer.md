# T-102 round 2 — implementer

## Summary

Round 1 failed one gate, `no-surviving-mutants` (10 offenders); every other gate passed. This round
kills eight of them with new fixtures and tests and claims the two `errdefer` deletions as
equivalent. The final pass, over all four changed product files against the task base:

```
### Mutation: 60 of 62 mutants killed (lines changed since `e9eaa8da9e8e`)

20 did not compile and count for nothing; 100 s.

No mutant survived.
```

What each offender needed:

| offender | how it is answered now |
|---|---|
| `src/cli/forward.zig:451` boolean (`return false` → `true`, "this capture records no routing for this block") | new test `a block this build runs a layer over, with no routing in the capture, says missing`: `walk_image_capture` now takes `recorded: ?[]const u32`, and `null` writes no `ffn_moe_topk-0.bin` and leaves it out of the digest list. That test pins the whole report, whose block-0 route line is `ffn 0 route 0x1 x 2 missing` — the ids and their count with no verdict word. |
| `src/cli/forward.zig:504` arithmetic and operand (`run.ids[block * used ..]` → `block / used`, `block`) | new fixture `image_rows_two_delta` (three blocks, `full_attention_interval` 3, so blocks 0 and 1 are both recurrent) with `two_delta_ids_0 = {1, 0}` and `two_delta_ids_1 = {2, 0}`. Two gates, two different pairs, each compared in its own window: the report line is pinned per block (`ffn 0 route 1x0 x 2 match`, `ffn 1 route 2x0 x 2 match`). A window read at another block's offset meets the other block's list, and one of the two lines stops printing `match`. A `comptime` block next to the constants asserts the two id lists differ and the two residuals differ, so the fixture cannot quietly become two identical blocks. |
| `src/cli/forward.zig:505` arithmetic and operand (`run.expected[block * used ..]` → `block / used`, `block`) | same fixture and the same two pinned lines: the capture side is read through the mirrored window, `ffn_moe_topk-0.bin` holding `{1, 0}` and `ffn_moe_topk-1.bin` holding `{2, 0}`. |
| `src/cli/forward.zig:509` statement-delete (`model_delta_net.zero_state(blocks.mixer)`) | the same walk: block 0 leaves a non-zero wide state (both of its mixes norm their row, so its gate answers on a row above zero) and block 1 is recurrent too. A mixer that starts on block 0's state instead of a zeroed one changes block 1's residual, and the line `layer 1 max_abs 0e0 rel_l2 0e0` — pinned against `l_last-1.bin` — stops holding. |
| `src/model/layer.zig:297` statement-delete (`c.expert_feed_forward_length = 2;`) | `comptime { assert(keep_two.expert_feed_forward_length == small.ff_expert); }`: the fixture's `Derived` field is priced from that config key by `Binder.price_experts` (`src/model/weights.zig`), so a config that stops setting it no longer equals the `Derived` the layer's shapes are built from. |
| `src/model/layer.zig:298` statement-delete (`c.expert_shared_feed_forward_length = 1;`) | the second assert of the same `comptime` block. |
| `src/cli/forward.zig:321` statement-delete (`errdefer gpa.free(expected);`) | claimed in `tests/equivalent_mutants.jsonl`. |
| `src/cli/forward.zig:403` statement-delete (`errdefer layer.deinit(gpa);`) | claimed in `tests/equivalent_mutants.jsonl`. |

`image_two_delta_file_bytes_max` is a new constant of this round, so the tool planted a limit mutant on
it (`11268` → `11269`) that the round-1 pass never saw. It is killed by
`assert(paths.image_bytes == image_two_delta_file_bytes_max)` in `walk_two_delta_capture`: the
buffer's capacity is pinned to the image's own byte count rather than left as slack.

## Files changed

Round 2's diff, against round 1's HEAD (`9ce71e4 T-102: round 1 (REVISE)`), from `git diff --numstat`:

```
287	54	src/cli/forward.zig
7	0	src/model/layer.zig
2	0	tests/equivalent_mutants.jsonl
```

- `src/cli/forward.zig` — test helpers only, no product line changed: `image_delta_rows` became
  `fn image_delta_rows(comptime layer: []const u8)` so the same nine DeltaNet tensors can name a
  second block; `image_mix_rows_normed` and `norm_ones_bytes` norm both of a block's mixes; the new
  table `image_rows_two_delta`; `image_data_bytes` (the data-section walk, now over any table);
  `count`/`interval` parameters on `add_image_metadata`, `image_file` and `write_image_capture`;
  `image_paths.image_bytes`; `walk_two_delta_capture`; `walk_image_capture`'s `recorded` is now
  optional; two new test blocks (the file's `^test ` count goes 17 → 19, and the `tests` metric
  661 → 663).
- `src/model/layer.zig` — the `comptime` block of two asserts next to `keep_two`.
- `tests/equivalent_mutants.jsonl` — two appended lines (35 lines now).

## Deviations from the plan

- Plan §7's named cases are all present and none was weakened or removed. §7 does not ask for a
  second image fixture; the offset mutants cannot be killed without one, because the §7 image has
  exactly one FFN gate: with one block, `block * used`, `block / used` and `block` all read the same
  window. So `image_rows_two_delta` and `walk_two_delta_capture` are additions beyond §7, built to
  give the two gates their own windows and to run the recurrent mixer twice.
- `walk_image_capture` gained the `recorded == null` case. §7's "a block this build runs no layer
  over prints `missing` on both lines" is the attention block's route line; the boolean at
  `forward.zig:451` is the other cause of `missing` — a block that does run a layer, whose capture
  holds no routing file — and §7 names no input for it.
- `add_image_metadata`, `image_file` and `write_image_capture` took `count` and `interval`
  parameters. The second table needs `block_count` 3 with `full_attention_interval` 3, because
  `validate` refuses a count the interval does not divide: an earlier version of the fixture with
  `block_count` 2 and the same interval failed at
  `src/model/config_rules.zig:164:9: 0x140bf46 in validate` with `return error.BlockCountNotMultiple;`.
- The first image's norms are left all-zero, so its gate's three logits tie and the pinned route line
  reads `0x1`. Two of its existing pinned lines therefore changed meaning when I rewrote the
  `block_zero_logits`/`block_one_logits` doc comment: `block_one_logits` is now `.{0, 0, 1}`, not
  `.{1, 0, 1}`, because the second block of the new table routes and needs a pair of its own. Both
  pinned report texts of §7 (`0x1 x 2 match` and `0x1 x 2 differ`) still stand for the first image,
  where the mix norms are zero and every logit ties.
- No plan file of §3 is left untouched: `git diff --name-only e9eaa8da` lists
  `src/cli/forward.zig`, `src/model.zig`, `src/model/layer.zig`, `src/model/reference.zig` and
  `tests/equivalent_mutants.jsonl`.

## Feedback addressed

Round 2's feedback is the failing-gates table and the Mutation section only (the evaluator did not
run). Its one failing gate, `no-surviving-mutants`, and its ten listed offenders are the whole of
this round's work: eight killed with the inputs named above, two claimed with the measured reason
below. No other row of that table was touched.

The two claims, as appended (both end with the measurement `fitness/mutate.sh` planted the deletion
at that line and `zig build test` on the copy passed):

- `errdefer gpa.free(expected);` — the only fallible call after it in `layer_run` is
  `model_layer.Buffers.from_slice(memory, &shape)`, whose whole error set is `NoMemory` (needs
  `memory.len == 0`, impossible: `shape` asserts its part-sum exceeds `row_elements`) and
  `BufferLengthMismatch` (needs `memory.len` other than the sum of the same `parts_of` walk `shape`
  summed, which `from_slice` asserts equal before comparing). The `gpa.alloc` of `expected` itself
  fails before the `errdefer` is registered.
- `errdefer layer.deinit(gpa);` — it sits one line after the last `try` in `walk_run`; the four
  statements left are `assert`s over fields of `mixer`, `ffn`, `layer` and `residuals`, and the
  return is a struct literal of those four. No error path reaches it.

## Fitness

`zig fmt src build.zig` clean; `zig build` and `zig build test` exit 0:

```
$ zig build test --summary all | grep -E "tests passed|steps succeeded"
Build Summary: 31/31 steps succeeded; 495/495 tests passed
EXIT=0
```

The green tree still prints the usual `failed command:` golden-ulp noise, so the exit code and that
summary line are the check. The `tests` metric below (663) is the analyzer's static count of test
blocks; 495 is the number of blocks that ran across the 31 steps.

`FITNESS_MUTATION_BASE=e9eaa8da9e8ebe53b9ea42463cc0824e60f8d9bd /home/erik/factory/fitness/run.sh . "$TMPDIR/fit"`
→ `EXIT=0`, first line `### Fitness: all gates pass`. Gating rows:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.008968609865471 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 663 | no_decrease - | 646 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.315 | 0.305 | yes | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 20 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 62 | track - | 84 | no | pass |
```

Track rows that moved: `allocation_sites` 14, `doc_lines_deleted` 51 (comment rewrites, no doc line
removed), `fuzz_edges` 900, `loc` 33997.

Mutation, run as the prompt gives it, on the final tree:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/m102c" e9eaa8da9e8ebe53b9ea42463cc0824e60f8d9bd
### Mutation: 60 of 62 mutants killed (lines changed since `e9eaa8da9e8e`)
20 did not compile and count for nothing; 103 s.
No mutant survived.
```

Shipping modes, in a `$TMPDIR` copy of the final tree:

```
timeout 420 zig build -Doptimize=ReleaseFast  -> FAST_EXIT=0
timeout 300 zig build -Doptimize=ReleaseSmall -> SMALL_EXIT=0
-rwxr-xr-x 1 erik erik 257944 zig-out/bin/app
```

## Concerns

- The two `layer N max_abs 0e0 rel_l2 0e0` lines of the new test compare the walk's residual against
  `two_delta_after_0`/`two_delta_after_1`, and those constants are the bits this build's walk leaves,
  read off the fixture's own run — not against ggml. They pin the layer's output bits to a record
  taken from the same build, so a change in the layer or in the mixer fires them; they do not check
  the layer against the reference, which is what the golden captures and `golden-regen` do.
- Both equivalence claims are properties of those two bodies as they stand: `layer_run` has exactly
  one fallible call after `errdefer gpa.free(expected)` and `walk_run` has none after
  `errdefer layer.deinit(gpa)`. Adding a fallible call after either makes the claim false and the
  deletion a leak.
- `image_two_delta_file_bytes_max` (11268) is now pinned equal to the image's length, so adding a
  tensor to `image_rows_two_delta` fires that assert and the capacity has to be raised with it.
  The older `image_file_bytes_max` (8132) is not pinned that way; its doc comment no longer claims it
  is the widest image's length, because with the second table it is not.
- `image_delta_rows` is now a `comptime` function, so its three shape asserts are evaluated at compile
  time (a false one is a compile error, not a test failure); `image_data_bytes` carries
  `@setEvalBranchQuota(20000)` because the comptime walk over the wider table's rows otherwise fails
  with `error: evaluation exceeded 1000 backwards branches`.
</content>
