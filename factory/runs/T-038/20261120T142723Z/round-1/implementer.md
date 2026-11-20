# T-038 round 1 — implementer

## Summary

`dequantize_rows(tensor, first_row, out)` is in `src/quant/dequantize.zig`, and
`app dequantize <path-to-first-shard.gguf> <tensor> <row>` prints the first eight `{e}` values of
that tensor row. A row is `tensor.info.dimensions[0]` elements, its stride is
`tensor_type.row_bytes`, and the rows that exist are `tensor.data.len / row_bytes` — `tensor.data`,
not `info.offset` and not `info.dimensions`. `error.NotWholeRows` answers a run that is not a whole
number of rows (including a zero-length row); `error.RowOutOfRange` answers a `first_row` past the
last row of `tensor.data`, or a run that would cross the end. Both divisions are done as
`first_row > data_bytes / row_stride_bytes` and `rows > left_bytes / row_stride_bytes`, so no
product is formed before the guard that bounds it, and `first_row = maxInt(u64)` cannot overflow.
`out` is written by one `dequantize` call over the byte range, so a refusal never leaves a partial
row. `parse_args` now selects the command by the argument *count* (2 → `inspect`, 4 →
`dequantize`), keeps `.usage`/exit 2 for every malformed list, and leaves `TensorNotFound` and
`RowOutOfRange` as library errors the CLI reports as exit 1. Six new tests in
`src/quant/dequantize.zig` and two in `src/main.zig`; 202 → 210 tests. All fitness gates pass.

## Files changed

Only the two files §3 names (`git status --short`, `git diff --numstat`):

```
 M src/main.zig
 M src/quant/dequantize.zig
181	30	src/main.zig
482	0	src/quant/dequantize.zig
```

- `src/quant/dequantize.zig` — 349 → 831 lines. `const gguf_model =
  @import("../gguf/model_files.zig")` and `const Tensor = gguf_model.Tensor`;
  `pub fn dequantize_rows(tensor: Tensor, first_row: u64, out: []f32) !void` (26 lines, error set
  inferred as the plan requires, so `row_bytes`' `NotBlockAligned`/`TooManyElements` pass through);
  the two new error names; and a test section that writes a two-tensor GGUF with
  `gguf/builder.zig` and reads it back through `gguf/file.zig` and `gguf/model_files.zig`'s
  `find_tensor`. Fixture: `attn.weight` `.q8_0` dims `{64, 3}` (68-byte row, 3 rows, 204 bytes,
  data-section offset 0) and `norm.weight` `.f32` dims `{128, 2}` (512-byte row, 2 rows, 1024
  bytes, offset 224 = the next multiple of `gguf_file.alignment_default` = 32 past 204), 20 padding
  bytes filled with `0xEE`. Its asserts pin the *fixture* (`attn.data.len == 204`,
  `norm.data.len == 1024`, `data_start == 128`, `file_bytes == 1376`, and four bytes of the written
  data section at indices derived from the row map), and every refusal test prefills `out` with
  `unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF))`, a NaN no quant can produce, compared bit for
  bit by `expect_untouched`. Tests:
  `the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes`,
  `several rows at once come back contiguous, in the tensor's own order`,
  `rows past the tensor's last row are refused, and leave out untouched` (empty `out` at `first_row`
  3 = `rows_in_data` is accepted and writes nothing; `{attn, 3, 64}` and `{attn, 2, 2*64}` and the
  `f32` tensor's `{norm, 1, 128}` are refused),
  `an out that is not a whole number of rows is refused before the range is read` (63 and 127
  against rows of 64, plus the `row_bytes(attn_t, 63) == 68` difference case),
  `a corrupt row is refused as a row, before out or the range is read` (dims `{0, 4}` →
  `NotWholeRows`, dims `{63, 3}` → `NotBlockAligned`, both even for an empty `out`),
  `the rows of a tensor are the rows of the bytes handed with it`.
- `src/main.zig` — 572 → 723 lines. `command_dequantize`, `argument_count_dequantize`,
  `usage_buffer_bytes`, `values_printed: u8 = 8`, a two-line `usage_message`, `Request`,
  `Action.dequantize`, the count-first `parse_args` with the row parsed last, `print_row`, three new
  comptime asserts, and the two tests
  `a row request is the command, its two names, and its row number` and
  `the row command's count, name, empty names and non-numbers are all usage`. `inspect`'s output is
  byte-identical to `fitness/holistic/inspect.expected` (`diff -q` clean).

## Deviations from the plan

1. **The plan's pasted appendices are empty, and one does not exist.** §10's heading is the last
   line of the file and §11 is not in it at all — the whole tail of `plan.md` is:

   ```
   389:## 10. Appendix A — `src/quant/dequantize.zig` (finished additions, verbatim)
   390 factory/runs/T-038/20261120T142723Z/plan.md
   ```

   (the heading, one blank line, EOF). Both files were therefore written from §4's signatures and
   guard order, §5's template (`src/gguf/model_files.zig`'s test section: `Builder.init` →
   `add_tensor` → `finish` → `gguf_file.parse` → `find_tensor`), §6's step order and §7's test names
   and literals. No plan instruction was impossible; the gap was in the plan's content.
2. **§7 test 8 says "ten lists" and enumerates eleven distinct refusals.** I wrote all eleven
   (3-argument, 5-argument, 2-argument `dequantize`, 4-argument `inspect`, empty tensor name, empty
   path, `Dequantize`, `-1`, `0x10`, `" 0"`, `18446744073709551616`) and pinned the table's length,
   so a dropped row is a test failure rather than a silent count:
   `try std.testing.expectEqual(@as(u8, 11), @as(u8, @intCast(lists.len)));`.
3. **§7 test 7 lists `assert(data[137] == 0x42)`.** 137 is row 2's *first* block's scale byte; I
   assert row 2's *second* block's scale byte, written as arithmetic so the index follows from the
   row map instead of a typed-in offset:
   `assert(target[2 * attn_row_bytes + 34 + 1] == 0x42);` (171). Both hold `0x42`, the top byte of
   the f16 3.0 that scales attn's third row.
4. **Three comptime asserts in `src/main.zig`, not one.** §4.2 names
   `assert(usage_message.len <= usage_buffer_bytes)`; I also added
   `assert(command_dequantize.len > 0)` (the mirror of the file's existing `command_inspect` one)
   and `assert(argument_count_inspect != argument_count_dequantize)`, which pins the premise the
   new parser rests on — the count alone picks the command, so the two counts must differ.
   `parse_args` itself still has no asserts, as §4.2 requires.
5. **§6's predicted counts are off on the finished tree.** Measured here, in this worktree:

   ```
   --- step 1 (grep -n 'model_files' src/quant/dequantize.zig)
   17:const gguf_model = @import("../gguf/model_files.zig"); // a tensor: its info plus its own bytes
   28:const Tensor = gguf_model.Tensor; // the `model_files` pair of one tensor: info plus its bytes
   394:// `gguf/model_files.zig`'s tests build theirs, and then looked up by name through that file's
   503:/// `gguf/model_files.zig`'s `find_tensor` — one `ModelFiles` holding one parsed shard, the shape a
   --- step 2
   1          (grep -c 'pub fn dequantize_rows'; plan said 29 lines, this one is 26)
   26
   --- step 4
   11         (grep -c '^test ' src/quant/dequantize.zig)
   --- step 5
   0          (zig build test 2>&1 | grep -cE '^\S+ error:')
   --- step 6
   47         (grep -c 'dequantize' src/main.zig; plan said 20)
   --- step 7
   21         (grep -c '^test ' src/main.zig)
   --- wc -l
     831 src/quant/dequantize.zig    (plan said 821)
     723 src/main.zig                (plan said 698)
   ```

   `print_row` is 19 lines, not §8's 16; `loc` is 11213, not §8's 11178; `assert_density` is
   2.1666666666666665, not §8's 2.1795. None is a gate; all are inside the §8 margins.
6. **The 100-column `line_length_max` in §8's prediction is not from this change.** The file's
   longest new line is 99 columns in both files
   (`src/main.zig` max 99 at line 441, `src/quant/dequantize.zig` max 99 at line 811); the 100s the
   gate reports are pre-existing lines in `src/quant/iq3_xxs.zig` and `src/quant/iq2_s.zig`.

## Fitness

`zig fmt src build.zig`, `zig build` and `zig build test` exit 0. `fitness/run.sh . "$TMPDIR/fitness"`
prints `### Fitness: all gates pass`, exit 0:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1666666666666665 | >= 2 | 2.1964285714285716 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 210 | no_decrease - | 202 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | - | no | pass |
| size | loc | 11213 | track - | 10580 | no | pass |
```

§6 step 9's acceptance command, run against the real model (direct binary, `./zig-out/bin/app`):

```
$ ./zig-out/bin/app dequantize …/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf blk.0.attn_gate.weight 0
-1.5741348e-2
-1.5741348e-2
-4.0555e-3
7.630348e-3
7.630348e-3
-9.898424e-3
-4.0555e-3
1.3473272e-2
exit 0
```

— character for character the output §6 step 9 predicts. Step 10's checks, same way:

```
row 6144 exit 1; stderr: error: RowOutOfRange; stdout lines: 0
row 6143 exit 0; stdout lines: 8   (first two: -5.642414e-3, 1.6257286e-2)
nope.weight 0 exit 1; stderr: error: TensorNotFound
```

and the malformed row number `0x10` exits 2 with exactly the two usage lines on stderr (110 bytes:
`usage: app inspect <path-to-first-shard.gguf>` / `       app dequantize <path-to-first-shard.gguf>
<tensor> <row>`), stdout empty. No mutation pass was run, as §9 instructs; the score row above reads
`-` because `FITNESS_MUTATION_BASE` is unset.

## Concerns

- `print_row` allocates `dimensions[0]` f32 *before* `dequantize_rows` checks the row index, so a
  corrupt tensor with an enormous declared row makes the command fail with `OutOfMemory` where a
  well-formed file would answer `RowOutOfRange`. §4.2's `print_row` has that order; changing it
  needs a row-length query in `main` before the allocation, which §9 puts out of scope.
- `assert_density` at 2.1667 is closer to the 2.0 gate than the baseline's 2.196. The new product
  functions carry the three asserts §4.1 and §4.2 name and no more; a later task that adds
  assert-free product code will press on that margin.
- The plan's `assert(model.shard_count >= 1)` in `print_row` is kept as the §4.2 postcondition it
  claims to be (`model_files.zig`'s own test asserts the same for `open`); the mutation gate cannot
  see it, and it is the only assert in `print_row`.
- One row is dequantized even though eight values print, as §4.2 says. For this model's
  2048-element rows that is 8 KiB of work per call, fine for a CLI, and `dequantize_rows` itself
  asks for whole rows so a caller can batch.
