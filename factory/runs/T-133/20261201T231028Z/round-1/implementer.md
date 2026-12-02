# T-133 round 1 — implementer

## Summary

`src/cli/forward.zig` is now the command, the walk and the report only: 714 lines (base 2 613), with
no GGUF writer and no fixture table in it. Its tests and capture fixtures live in the new
`src/cli/forward_test.zig` (1 914 lines), which `src/cli.zig`'s area-root test block references, so
all 24 of those test blocks still run. The synthetic model image is written in one place,
`src/model/testing.zig`: `Image_row`, `Image`, `image_data_start`, `image_data_bytes`, `image_file`,
`image_name`, `image_zeros`, `zero_row` and the tiny-mixer counts `tiny_mixer` (706 lines, +147/-5).
`src/model/weights_test.zig` lost its own GGUF writer — `fix_align_up`, the `Builder` walk and the
`gguf/builder.zig` import are gone, and its 21 tests now build the same files through
`model_testing.image_file` (918 lines, +29/-29). `src/quant/testing.zig` is untouched.

The command's bytes did not move:

```
$ ./zig-out/bin/app forward --check /home/erik/.local/share/factory/reference/m3
forward exit 0
 5220 /home/erik/.local/state/factory/tmp/builder-20261201T231039Z/forward-before.txt
 5220 /home/erik/.local/state/factory/tmp/builder-20261201T231039Z/forward-after.txt
10440 total
IDENTICAL stdout bytes
0 /home/erik/.local/state/factory/tmp/builder-20261201T231039Z/forward-after.err
```

Both the before and after runs exited 0 with an empty stderr. `plan.md` holds both outputs verbatim
(§6) and the measured gate table (§8).

## Files changed

`git diff --numstat 27239116b22b7c00200ac73deeabee1241aed7f5 -- src tests build.zig`, plus the new
untracked file:

```
1	0	src/cli.zig
30	1929	src/cli/forward.zig
147	5	src/model/testing.zig
29	29	src/model/weights_test.zig
--- untracked new file ---
1914 src/cli/forward_test.zig
```

- `src/model/testing.zig` — the one model-image writer, plus `tiny_mixer` and the now-`pub`
  `Array_spec` / `Array_elements` its `Image` needs.
- `src/model/weights_test.zig` — `fix_file` replaced by `fix_write`, which fills a row table from the
  `Fix_row` fixtures and calls the shared writer.
- `src/cli/forward.zig` — product code; the test-only GGUF imports (`gguf/builder.zig`,
  `gguf/file.zig`, `gguf/tensor_info.zig`, `gguf/testing.zig`) are gone; the declarations
  `forward_test.zig` drives are `pub` (`Route_verdict`, `Checkpoint`, `Mixer_run`, `print_route`,
  `write_report`, `read_residual`, `runs_mixer`, `keeps_same_experts`, `mixer_run`, `check_model`);
  one allocation-failure test of its own (see Deviations 3).
- `src/cli/forward_test.zig` — new: 24 test blocks, the capture fixtures (`write_capture`,
  `write_layer_residual`, `write_routing`, `write_digest_list`), the image fixtures as tables
  (`image_rows`, `image_rows_two_delta`, `image_scalar_specs`, `image_array_specs`) and
  `walk_image_capture`. The image's two exact sizes are kept and still asserted exactly:
  `image_file_bytes_max: u64 = 8132` and `image_two_delta_file_bytes_max: u64 = 11268`.
- `src/cli.zig` — `_ = @import("cli/forward_test.zig");` in the area root's test block.

## Deviations from the plan

1. Plan §4 dictates the signature
   `pub fn image_file(buffer: []u8, image: Image) gguf_builder.Error![]const u8;`. Shipped with the
   caller's data-section buffer as its own argument:
   `pub fn image_file(buffer: []u8, scratch: []u8, image: Image) gguf_builder.Error![]const u8`.
   The two callers size that scratch differently (`image_data_bytes_max` for the `cli` image,
   `fix_data_bytes` in `weights_test.zig`), and the writer owning one of them would have to be the
   larger. `plan.md` §4 now carries a `Revised during the build:` note saying so.
2. Plan §4: "`src/model/weights_test.zig` keeps its `Fix_row` tables (name plus four dimensions) and
   gains one adapter, `fix_image(rows: []const Fix_row, scratch: []u8) -> model_testing.Image`,
   which takes each row's bytes out of one caller-owned scratch array." The adapter is `fix_write`
   (buffer, values, row table) `-> ![]const u8`: it fills the row table and calls
   `model_testing.image_file` in one step, so no `Image` value escapes into the tests. Its asserts
   are the two the plan names — every row's bytes end inside the scratch, and the cursor ends at the
   byte count `image_data_bytes` answers.
3. Plan §3: "`src/cli/forward.zig` | product code only: lines 1-690 unchanged, with the test-only
   imports dropped (`gguf/builder.zig`, `gguf/file.zig`, `gguf/tensor_info.zig`, `gguf/testing.zig`,
   `model/testing.zig`)". `forward.zig` keeps one test and one `model/testing.zig` import. The
   analyzer's `allocation-failure-tests` gate is per file (`if (file.allocation_sites > 0 and
   file.alloc_failure_tests == 0)` in `fitness/analyzer/src/main.zig`), so a file that moved every
   test out of itself fails it: the first fitness run after the move printed
   `src/cli/forward.zig allocates, and no test fails its allocations (checkAllAllocationFailures)`
   and `allocation-failure-tests | alloc_untested_files | 1 | <= 0 | ... | FAIL`. `mixer_run`'s
   allocation test (`mixer_run_with_allocator` and its `checkAllAllocationFailures` case) now lives
   in `forward.zig`, and the tiny mixer's counts moved to `model/testing.zig` as `tiny_mixer`, which
   `forward_test.zig` reads as `tiny_derived` — one fixture, not a second copy. That import is a
   numeric fixture only: `grep -n "gguf_builder|gguf/builder|builder\.|add_tensor|image_file"
   src/cli/forward.zig` prints nothing.
4. Plan §7 promised two tests in `src/model/testing.zig` — "the image writer puts every tensor at
   the offset its own table prices" and "the section the offsets price is the section the file
   holds". They were **not written**: the budget ended after the gate table was green, and the plan
   §8 table, the byte-identical `forward --check` capture and the mutation pass came first.
   `grep -c "^test " src/model/testing.zig` prints `0`. The writer is covered indirectly — the two
   exact image sizes above, and the 21 `weights_test.zig` tests that now build their files with it —
   and the mutation pass over its changed lines found no survivor, but its own asserts
   (`image.tensors.len > 0`, `dims[i] >= 1`, `bytes.len == product * image_f32_bytes`,
   `used == section_bytes`, `scratch.len >= section_bytes`) have no dedicated case. This is the
   first thing a later round should add.
5. Plan §7 says "`src/model/weights_test.zig` — its 19 tests" and "`src/cli/forward_test.zig` — the
   26 tests of `forward.zig`". Measured at the base and now: `grep -c '^test '` gives 21 in
   `weights_test.zig` (unchanged) and 24 in `src/cli/forward.zig` at the base, all 24 now in
   `forward_test.zig` plus the 1 new test in `forward.zig`.

## Fitness

`fitness/run.sh . "$TMPDIR/fitness2"` on the finished tree printed `### Fitness: all gates pass`,
exit 0. The gates this change could break, with the base column from the same command on the task
base:

```
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0022371364653244 | >= 2 | 2.0066518847006654 | yes | pass |
| tests-never-shrink | tests | 668 | no_decrease | 669 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase | 20 | no | pass |
| no-guarded-asserts | guarded_asserts | 4 | <= 0 | 4 | no | warn |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease | 6 | yes | pass |
| size | loc | 34178 | track | 34337 | no | pass |
```

The four `no-guarded-asserts` offenders are the base's own (`src/gguf/file.zig:138`,
`src/model/config_rules.zig:179,180,200`); the change adds none. `forward-check-*` metrics are
unchanged: `forward_ok 1`, `forward_layers 36`, `forward_rel_l2_layer0 0.010235526084745088`,
`forward_routes_matched 0`.

Mutation pass, one run over everything changed since the task base:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 fitness/mutate.sh . "$TMPDIR/mut" 27239116b22b7c00200ac73deeabee1241aed7f5
### Mutation: 4 of 4 mutants killed (lines changed since `27239116b22b`)
3 did not compile and count for nothing; 7 s.
No mutant survived.
```

`mut.json`: `mutants_generated 7`, `mutants_planted 4`, `mutants_killed 4`, `mutants_invalid 3`,
`mutants_survived 0`, `mutants_equivalent 0`, `mutation_score 1`, `zig_files_changed 5`,
`mutants_truncated false`. No equivalent mutant was claimed: `tests/equivalent_mutants.jsonl` is
unchanged. The pass plants little on a move this large (the changed lines are mostly comments, string
literals and table rows, which no operator touches), so a later evaluator plant over the writer's
arithmetic is worth expecting.

`zig fmt src build.zig` exits 0; `zig build` exits 0; `zig build test` exits 0.

## Concerns

- Deviation 4 is the one real gap: the shared writer has no test of its own. Its offsets and its
  byte-count asserts are pinned only by the two exact image-size literals and by
  `weights_test.zig`'s fixtures, so a writer bug that keeps a file at 8 132 bytes and still parses
  would be caught only by whatever the tensor offsets feed.
- `src/cli/forward_test.zig` is a 1 914-line file. It holds three concerns the next split can
  separate — capture fixtures, image fixtures, and the walk tests — and it is the only place the
  image tables now live, so it is long by construction rather than by drift.
- `assert_density` is 2.0067, a 3-assert margin. `src/model/testing.zig:zero_row` carries two asserts
  and `image_file` five; any new 5+-line function without two asserts pushes the tree under the
  floor.
- `forward.zig`'s import of `../model/testing.zig` is test-only but sits in a product file, which is
  how `cli/dequantize.zig`, `gguf/file.zig`, `model/reference.zig` and `ops/compare.zig` carry their
  own allocation tests today. If the reviewers would rather the file held no test at all, the
  allocation gate is per file and the alternative is duplicating the tiny-mixer counts.
