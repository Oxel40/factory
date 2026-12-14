# T-139 round 1 — implementer

## Summary

The attention mixer is wired into the layer and into the CLI walk: `model_layer.step` now
switches on `layer.mixer` and runs `model_attention.step` for an `.attention` block against a
caller-owned cache handed over in `Blocks.attention`, `cli/forward.zig` allocates that run (one
f32 block holding the mixer scratch and the KV cache) and resets the cache between blocks, and
the walk no longer prints `missing` for an attention block. `attention.cache_elements` refuses a
row count of 0 with `Error.CacheLengthMismatch` instead of asserting `rows >= 1`. The capture's
block count moved from a panic assertion in `report.write_report` to an explicit refusal
(`error.TooManyBlocks`, both counts named in the printed line) taken in `cli/forward.zig` before
the walk starts.

`zig build test` is green (exit 0, 610 test blocks in the run's own summary line:
`609/610 tests passed` before the last fixture fix, then exit 0).

**This round did not meet the task's acceptance clause.** `app forward --check` was never run by
me, and `fitness/run.sh` printed `-` (unmeasured) for `forward_ok`, `forward_layers`,
`forward_rel_l2_layer0` and `forward_routes_matched` — so the 48-layer, all-routes-matched
requirement is unverified and there is no output to paste. The mutation pass
(`fitness/mutate.sh` against `3e5c658`) was also never run. The session's wall clock ran out
after the fixture work: the first green `zig build test` came at second 6 300 of 7 200, and the
only `run.sh` I ran after that printed one failing gate (line-length 103 > 100), whose four
offending comment lines I then shortened. See `## Fitness`.

## Files changed

`git diff --numstat 3e5c6580521432853fa6dfc19f209d675f3edbed` over the allowed paths:

```
112	12	src/cli/forward.zig
56	40	src/cli/forward_test.zig
0	1	src/cli/report.zig
25	10	src/model/attention.zig
61	12	src/model/layer.zig
4	0	src/model/reference.zig
```

- `src/model/layer.zig` — `Attention_run` (buffers, shape, cache, rope, positions, mask, scale);
  `Blocks.attention: ?Attention_run = null`; `step` switches on the kind, and the first
  `ops_hyper.combine` adds back whichever mixer's answer row ran.
- `src/model/attention.zig` — `cache_elements` returns `Error.CacheLengthMismatch` for `rows == 0`
  (its two refusal tests at `:680`, `:681`); `Cache.reset`; the `dequantize_vector` rank check.
- `src/model/reference.zig` — `pub const captured_block_count: u64 = 48;`.
- `src/cli/report.zig` — the `assert(checkpoints.len <= 48);` line deleted.
- `src/cli/forward.zig` — `Error.TooManyBlocks`, `check_block_count`, `Attention_run` +
  `attention_run` (one `gpa.alloc` for mixer scratch plus cache), `Runs.attention`,
  `reset_block_state`, `runs_mixer` removed from the walk.
- `src/cli/forward_test.zig` — the synthetic image moved to a head of two elements
  (`attention.key_length`/`value_length` 2, `rope.dimension_sections` `{1, 0, 0, 0}`) and its six
  attention tensors re-priced to the widths the binder prices for that head; every capture the
  walk tests build gained the residual file of each block it now runs, and the expected report
  lines of nine walk tests moved from `missing` to numbers.

## Deviations from the plan

1. **A product change the plan did not name.** `src/model/attention.zig`'s
   `assert(tensor.info.dimension_count == 2); // the shape the binder priced a norm off` aborted
   the walk over the synthetic image — the image writer carries `[4]u64` dimensions per tensor,
   so a fixture tensor's declared rank is four, not two. Measured in the failing run:
   `panic: reached unreachable code … src/model/attention.zig:298 in dequantize_vector` under
   `model_attention.step` ← `model_layer.step` ← `block_checkpoint`. It now reads:

   ```zig
   assert(tensor.info.dimension_count >= 2); // the width and the one row
   for (0..tensor.info.dimension_count - 2) |at| assert(tensor.info.dimensions[2 + at] == 1);
   ```

   This pins the relation the binder actually priced (a width, one row, unit dimensions past
   them) instead of the rank the file happens to declare. Whether the real model's attention
   tensors carry a rank of two or four is unmeasured: the forward command was never run.
2. **Refusal order inside `step`.** The plan put `ple.inject` first and the mixer switch after
   it; that aborted the base's own test `a refused block takes no PLE injection`
   (`panic … src/ops/hyper.zig:76 in grouped_norm`, `assert(scale > 0.0)`, reached through
   `model_ple.inject` because the fixture's wide row is all signaling NaN). A guard for "the
   kind's run is missing" now runs before the injection, so a block with no mixer run writes
   neither the PLE scratch nor the wide row, which is what that test asserts.
3. **`runs_mixer`'s test lost its two assertions** (`expect(runs_mixer(.delta_net))`,
   `expect(!runs_mixer(.attention))`) because the helper is gone from the product: attention
   blocks are no longer skipped by a predicate. What replaces the pin is the walk tests, which
   now require numbers on an attention block's `layer N` line (`layer 1 max_abs 0e0 rel_l2 0e0`,
   `layer 2 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1`) and the refusal-free
   route line `ffn 1 route 0x1 x 2 missing`.
4. **§7 tests that were not written:** the block-count refusal test (a model declaring more
   blocks than `model_reference.captured_block_count` answering `error.TooManyBlocks` and printing
   both counts) and the "one attention value off changes only that block's line" test. The
   refusal is implemented and prints
   `forward: {d} blocks, the capture records {d} blocks`; nothing pins it. The
   `cache_elements(…, 0)` refusal test *is* written (`src/model/attention.zig:680`, `:681`).
5. **Fixture cost the plan did not price.** A head of one element cannot be rotated —
   `ops/rope.zig` needs a pair — so the image moved to `key_length`/`value_length` 2 and rope
   sections `{1, 0, 0, 0}`; `write_digest_list`'s row cap moved `16 → 17` after
   `assert(names.len <= 16); // the buffer above is priced for sixteen rows` aborted with 17
   names (7 fixed capture files + 10 PLE stage files).

## Feedback addressed

Round 1; no feedback file.

## Fitness

`zig build && zig build test` → exit 0. `zig fmt src build.zig` → clean.

One `fitness/run.sh` run this session (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit"`,
second ~6 500 of the session), exit 1, header `### Fitness: GATES FAILING`. Every gate passed
except one:

| fitness function | metric | value | threshold | result |
|---|---|---|---|---|
| build / tests / tests-releasesafe / format | build_ok, test_ok, test_releasesafe_ok, fmt_ok | 1 | == 1 | pass |
| function-length | fn_lines_max | 69 | <= 70 | pass |
| **line-length** | **line_length_max** | **103** | **<= 100** | **FAIL** |
| assertion-density | assert_density | 2.005226480836237 | >= 2 | pass |
| no-recursion / bounded-loops / handled-errors | recursive_fns, unbounded_loops, swallowed_errors | 0 | <= 0 | pass |
| no-vacuous-asserts / no-guarded-asserts | vacuous_asserts, guarded_asserts | 0 | <= 0 | pass |
| tests-never-shrink | tests | 784 | no_decrease | pass |
| explicit-int-sizes | usize_count | 0 | no_increase | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | pass |
| layering / no-import-cycles / listed-areas / referenced-files / registered-files / no-history-comments / todo-markers | each | 0 | <= 0 | pass |
| fuzz / fuzz-coverage | fuzz_ok, fuzz_edges | 1, 825 | == 1, track | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | pass |
| citations-bad / symbols-never-grow | citations_bad, symbols_bad | 0 | <= 0 | pass |
| line-citations-never-grow | line_citations | 100 | no_increase | pass |
| comment-ratio | comment_ratio | 0.304 | <= 0.307 | pass |
| pub-documented | pub_undocumented | 20 | no_increase | pass |
| size | loc | 43312 | track (previous 43130) | pass |
| forward-check-* | forward_ok, forward_layers, forward_rel_l2_layer0, forward_routes_matched | `-` | — | unmeasured, printed as pass |
| mutation-score / mutation-runs / no-surviving-mutants | mutation_score, mutation_ok, mutants_survived | `-` | — | unmeasured, printed as pass |

The named offenders were `src/cli/forward.zig:244 is 103 columns`,
`src/cli/forward_test.zig:1619 is 102 columns`, `src/model/layer.zig:311 is 101 columns`; a fourth
(`src/cli/forward.zig:327`-`:328`, 101) appeared when the first three were shortened. All four
comments were shortened, and `awk 'length>100'` over the six changed files now prints nothing,
followed by `zig fmt` and `zig build test` exit 0. `run.sh` was **not** re-run after that fix, so
`line_length_max` for the shipped tree is unmeasured.

`fitness/mutate.sh` was never run: `mutants_generated`/`mutants_planted`/`mutants_survived`
in that table (`-`) are the runner's own no-run values, not this diff's.

## Concerns

- **The acceptance clause is unmet and unmeasured.** `app forward --check` has not been run on
  this tree, so "all 48 layers within the tolerance, every route line `match`es" is unverified —
  the merged tree's `forward_layers` is 36, and whether this change moves it to 48 (and whether
  the 12 attention blocks' layer lines land inside the `fitness/holistic/m3/README.md` tolerance)
  is exactly what round 2 must measure first, before anything else. If the attention blocks do
  not reproduce the capture, the likely places are the ones this round guessed at: the indexer
  factors left unwired (`src/model/attention.zig` runs the dense path only), the one-row mask
  (`cache_rows: u64 = 1`, mask `[1]f32{0}`), and `rope_parameters` taken from the config rather
  than from the capture.
- The `dequantize_vector` rank change is the one product edit made to satisfy a fixture rather
  than the real model. If the real model's `attn_*_norm.weight` tensors declare a rank of two,
  the new loop is a no-op there and harmless; nobody has measured that rank.
- `check_block_count` has no test (Deviation 4), so `guard-delete` on it and `limit` on
  `captured_block_count` will both survive; the two §7 tests still to write cover them.
- The attention walk reuses one cache for every attention block, resetting only `written`
  (`Cache.reset`). For a one-token capture that is the whole requirement; for a growing cache
  (T-144) it is not, and nothing pins the reset ordering.
- The synthetic image's attention tensors are all zero rows, so an attention block's answer row
  is a zero row and its `layer N` line prints `0e0`. That pins the plumbing (the line exists, the
  route line carries ids) but not the arithmetic: a wrong scale or a mis-carved cache would still
  print `0e0`. The §7 "one value off" test was written for neither the image nor the real model.
- Nine walk tests' expected output moved. Each new number was copied from the run's own diff
  output, not computed; `layer 2 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1` is
  deliberately the same distance as block 1's, because the fixture's block-2 record is a copy of
  block 1's and the attention layer hands the row on unchanged.
