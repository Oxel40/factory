# T-030 round 1 — implementer

## Summary

The first dequantization path exists and is bit-exact against the three golden files.

- `src/quant/float.zig` — `dequantize_f32` / `dequantize_f16` / `dequantize_bf16`, each one
  `assert(blocks.len == out.len * <t>_element_bytes)` plus one `for (out, 0..)` loop;
  `f16_to_f32` is `ggml_compute_fp16_to_fp32` (`ggml-impl.h:396`) operation for operation (the
  `wide +% wide`, the `0xE0 << 23` / `0x1.0p-112` normal path, the `126 << 23` / `0.5`
  denormalized path, the `1 << 27` cutoff) with the two paired exponent-field assertions;
  `bf16_to_f32` is the single shift of `ggml-impl.h:611`; `dequantize_f32` copies, because the
  `type_traits` entry at `ggml.c:663` sets no `to_float`.
- `src/quant/dequantize.zig` — `pub fn dequantize(tensor_type, blocks, out) !void` in the planned
  order: `row_bytes` first (so `NotBlockAligned` / `TooManyElements` answer before `blocks` is
  read), then `if (blocks.len != expected_bytes) return error.SizeMismatch`, then the dispatch,
  with `else => return error.UnsupportedTensorType`. No runtime assert in `dequantize`; the file
  carries the cross-table `comptime` block and the `fixture_block_bytes == 210` /
  `block_bytes(.q6_k) == 210` pair.
- `src/quant.zig` — module root for the golden test: re-exports `TensorType`, `from_u32`,
  `row_bytes`, `dequantize`. No logic.
- `tests/golden/dequantize_test.zig` — `read_sample` / `compare_sample` / `check_file` in the
  template's guard order and error names, the `golden` table, the fixture-shape `comptime` block,
  and the four tests. All samples of all three files are walked and **24590** values compared by
  `@bitCast` (`8_192 + 8_199 + 8_199`, from the passing test 11 counts).
- `build.zig` — `quant_module` (root `src/quant.zig`) + `dequantize_tests` (root
  `tests/golden/dequantize_test.zig`), mirroring the existing `tensor_type` + `framing_test`
  block: +17 lines.
- `src/main.zig` — the anchor `test { _ = @import("quant/dequantize.zig"); _ =
  @import("quant/float.zig"); }`, after the `gguf/tensor_type.zig` block: +5 lines.

All 14 tests named in plan §7 are present with those names verbatim, plus the anchor block:
`grep -c '^test ' src/quant/float.zig src/quant/dequantize.zig tests/golden/dequantize_test.zig`
→ 5, 5, 4.

## Files changed

```
$ git status --porcelain
 M build.zig
 M src/main.zig
?? src/quant.zig
?? src/quant/
?? tests/golden/dequantize_test.zig

$ git diff --stat
 build.zig    | 17 +++++++++++++++++
 src/main.zig |  5 +++++
 2 files changed, 22 insertions(+)

$ wc -l src/quant/float.zig src/quant/dequantize.zig src/quant.zig tests/golden/dequantize_test.zig build.zig
  199 src/quant/float.zig
  169 src/quant/dequantize.zig
   13 src/quant.zig
  211 tests/golden/dequantize_test.zig
   60 build.zig
```

`src/quant/` holds only `float.zig` and `dequantize.zig`. Nothing else in the tree changed;
`src/gguf/tensor_type.zig`, `tests/golden/framing_test.zig`, `tests/golden/quant/*` and
`tests/golden/gen/*` are untouched.

## Deviations from the plan

1. **The fitness runner's output directory.** Step 8 says `fitness/run.sh . /tmp/fitness`; `/tmp`
   is read-only in this sandbox (`/bin/bash: line 1: /tmp/t1.log: Read-only file system`), so the
   run used the path my prompt names: `fitness/run.sh . "$TMPDIR/fitness"`
   (`$TMPDIR=/home/erik/.local/state/factory/tmp/implementer-20261119T223827Z`).
2. **`build.zig`'s starting length.** §8 predicts the file "is 79 lines today" and would become
   96. At the task base (`1e9a00c`) it is 43 lines; the 17-line addition the plan measures is
   exactly what landed, and the file is now 60 (`git diff --stat` above). No other file count is
   affected.
3. **Line counts, and `loc`.** §4.3 describes `src/quant.zig` as "a 9-line façade"; mine is 13
   (five doc lines rather than the plan's shorter wording, to say why the root exists).
   `float.zig` 199, `dequantize.zig` 169, `dequantize_test.zig` 211. The runner therefore reports
   `loc 7073` where the prediction was `7105`; `loc` is a tracked metric, not a gate. Every gated
   metric and `assert_density` came out at the predicted value (table below).
4. **Two asserts added and then removed.** I first added, to the golden test's fixture-shape
   `comptime` block, `assert(golden[0].samples == model_sample_count)` and
   `assert(golden[0].elements == model_sample_count * element_count_max)` — a note that `f32.bin`
   holds no synthetic sample. §9 forbids asserts beyond §4's, so both are gone from the final
   tree. `model_sample_count` still has a reader: it is the right-hand side of
   `sample_count_max = model_sample_count + 1`, as §4.4 writes it.
5. Nothing else: no extra formats, no extra files, no changed golden bytes, no `usize`, no
   allocation, no new tests beyond §7's fourteen.

## Feedback addressed

Not applicable — round 1, no feedback file.

## Fitness

```
$ zig build; echo "build exit=$?"
build exit=0
$ zig build test; echo "test exit=$?"      # second run; the first prints the mismatch lines below
test exit=0
$ zig fmt --check src build.zig tests/golden/dequantize_test.zig && echo "fmt clean"
fmt clean
$ awk 'length > 98 { print FILENAME": "FNR }' src/quant/*.zig src/quant.zig src/main.zig \
      tests/golden/dequantize_test.zig build.zig
(no output)
$ grep -rn "0x7[0-9a-f]\|0x3f800000" src/quant/ ; echo "exit=$?"
exit=1
$ grep -rn "0x7f800000\|0xffc00000\|0x7fc00000" tests/golden/ ; echo "exit=$?"
exit=1
$ grep -rn "pub fn dequantize_f32" src/quant/float.zig
34:pub fn dequantize_f32(blocks: []const u8, out: []f32) void {
$ grep -c assert src/quant/dequantize.zig
12
```

The mismatch lines the plan expects from tests 12 and 13 (a flipped value byte and a flipped
block byte, for each of the three files) — this is what `zig build test` shows when the step's
output is surfaced, and every one of them is an expected refusal, not a failure:

```
sample 1 element 4095: expected bd150000, dequantized bc150000
sample 2 element 6: expected 467fe000, dequantized 477fe000
sample 2 element 6: expected 7e7f0000, dequantized 7f7f0000
sample 0 element 0: expected 40038000, dequantized 400380ff
sample 0 element 0: expected 39d90000, dequantized 39c6e000
sample 0 element 0: expected 3b420000, dequantized 3bbd0000
```

`fitness/run.sh . "$TMPDIR/fitness"`:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 40 | <= 70 | 40 | yes | pass |
| line-length | line_length_max | 98 | <= 100 | 98 | yes | pass |
| assertion-density | assert_density | 2.2526315789473683 | >= 2 | 2.4022988505747125 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 148 | no_decrease - | 133 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | - | no | pass |
| size | loc | 7073 | track - | 6472 | no | pass |
```

Every gate passes. `tests` 133 → 148 (+14 named tests +1 anchor block), `assert_density`
2.2526315789473683 exactly as predicted, `line_length_max` 98, `fn_lines_max` 40 unchanged,
`vacuous_asserts` 0, `usize_count` 0, `history_refs` 0, `unbounded_loops` 0, `swallowed_errors`
0, `allocation_sites` 2, `todo_count` 0, `parse_errors` 0, `recursive_fns` 0.

## Concerns

1. **A Zig 0.17 `zig build` quirk, not a test failure — but it will look like one.** The first
   `zig build test` after a cold compile prints the step tree, the six expected mismatch lines,
   and then a line `failed command: …/test --cache-dir=… --seed=0x… --listen=-`, **while still
   exiting 0** and reporting success. I chased it because it read like a flaky test: it
   reproduces on the task base without any of my code. In a scratch copy of `1e9a00c`
   (`$TMPDIR/base`, since deleted) I appended one test to `tests/golden/framing_test.zig`:
   `std.debug.print("hello from a test\n", .{});` — and `zig build test` printed
   `hello from a test\n` followed by the same `failed command:` line, `exit=0`. So the line is
   what the build runner emits when a test binary writes to stderr, and it appears because
   tests 12 and 13 print their mismatches exactly as §4.4 asks. Nothing in `src/` or `tests/` is
   aborting: 50+ subsequent `zig build test` runs (each forced to re-run by touching a source
   file) exit 0 with no such line, and the runner's `tests` gate is green in every fitness run I
   made. If the evaluator sees that line in a log, the exit code beside it is the fact that
   matters.
2. **`grep -rn "pub fn dequantize_f32" src/quant/float.zig` now finds a definition**, which is
   what T-028's note promised would happen for this task — the string is a real function
   definition, not a comment, and the `no-history-comments` gate stays at 0.
3. The ten formats with no dequantizer are refused by test 7's table of ten triples, one row each.
   The follow-up tasks that implement one of them delete exactly one row of that table and one
   `else` case; nothing here needs restructuring for that.
4. `dequantize_f32`/`f16`/`bf16` in `float.zig` are `pub` but nothing in `src/` calls them
   directly — `dequantize` does, and the anchor in `src/main.zig` keeps both files analyzed, so
   no code is unreferenced. `src/quant.zig`'s four re-exports are read only by the golden test
   module; that is its whole reason to exist and is said in its doc comment.
