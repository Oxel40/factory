PLAN
## T-141: Split `src/model/testing.zig`: the config fixture apart from the model-image writer

Every number below comes from a command run in this session: the base tree is `a09188c`, and the
measured column is the same command on the finished tree. The change is a move.

## 1. Goal

`src/model/testing.zig` (891 lines at the base) holds two unrelated fixture families. Move the
synthetic model-image writer, its abort probes and its tests into a file of their own in
`src/model/`, so each file holds one family and a caller imports only what it uses.

## 2. Assumptions

- The new file is `src/model/image_writer.zig`: the task leaves the name to the plan, and the
  family is the one writer of a whole synthetic model image. Its callers alias it `model_image`.
- "No behaviour change" is measured by the one command the tree gates on the real model for this
  area: `app forward --check /home/erik/.local/share/factory/reference/m3`, plain output, no
  `--json`. Both outputs are pasted in §6 and must be byte-identical.
- The metadata-entry types (`Spec`, `Array_spec`, `Array_elements`) and the two entry writers stay
  with the config fixture, because `fixture_specs`, `array_specs` and `build_fixture` are built
  from them; the image writer already takes metadata as those rows. One private name, `write_entry`,
  becomes `pub` and nothing else changes visibility.
- `tiny_mixer` and `tiny_ple` move to the image writer. Neither family uses them: they are
  `weights.Derived` counts, and their only callers are `cli/forward.zig`'s allocation test and
  `cli/forward_test.zig`, where every value prices rows of a model image. `testing.zig` therefore
  stops importing `model/weights.zig` at all.
- No line inside a moved declaration changes by one character, so `doc_lines_deleted` counts the
  move as `moved`, not deleted. Only `testing.zig`'s three-line header paragraph about the image
  writer and the prose of four callers' comments change.

## 3. Files

| file | change |
|---|---|
| `src/model/image_writer.zig` | new: module header, the imports the moved code names, five aliases for the names it borrows from `testing.zig`, and lines 573-891 of `testing.zig` verbatim -- `image_f32_bytes`, `tiny_mixer`, `tiny_ple`, `Image_row`, `Image`, `image_data_start`, `image_row_bytes`, `image_data_bytes`, `image_file`, `image_name`, `image_zeros`, `zero_row`, the `probe_*` fixtures, `price_beta_short`, `price_beta_long`, `probe_aborts`, and the three tests |
| `src/model/testing.zig` | the config fixture only: lines 573-892 gone, its header paragraph about the image writer gone, the `model/weights.zig` import gone, and `write_entry` made `pub` |
| `src/model.zig` | one line in the area root's test block: `_ = @import("model/image_writer.zig");` |
| `src/cli/forward.zig` | the test-only import of `model/testing.zig` points at `model/image_writer.zig`, which is where the tiny mixer's counts now live |
| `src/cli/forward_test.zig` | imports both files: `model_testing` for the config fixture and the metadata-entry rows, `model_image` for the writer and the tiny counts; the three comments naming `model/testing.zig`'s image writer name the new file |
| `src/model/weights_test.zig` | its alias becomes `@import("image_writer.zig")` (it uses no config fixture), its calls qualify with `model_image`, and its header names the new file |

Nothing else changes. `build.zig` needs nothing: the unit-test module is rooted at `src/main.zig`
and reaches the new file through `src/model.zig`.

## 4. Design

No new types, no new functions, no signature changes. What moves, and the one visibility change:

- moved as they stand: `Image_row`, `Image`, `image_f32_bytes`, `tiny_mixer`, `tiny_ple`,
  `image_data_start(used: u64, alignment_bytes: u32) u64`, `image_row_bytes(row: Image_row) u64`,
  `image_data_bytes(tensors: []const Image_row, alignment_bytes: u32) u64`,
  `image_file(buffer: []u8, scratch: []u8, image: Image) gguf_builder.Error![]const u8`,
  `image_name`, `image_zeros`, `zero_row`, `probe_aborts(probe: fn () void) void`, and every
  `probe_*` fixture, whose limits stay as they are: `probe_alignment` 32 bytes,
  `probe_buffer_bytes` 500 bytes, `probe_section_bytes` 148 bytes, `probe_offsets` 0, 32, 96 bytes.
- stay in `testing.zig`: `Spec`, `Array_spec`, `Array_elements`, `fixture_specs`, `array_specs`,
  `Fixture`, `build_fixture`, `parse_fixture`, `config_of`, `expect_config_error`, `spec_bytes`,
  `spec_row`, `table_u32`, `has_fixture_key`, and the entry writers -- `write_array_entry` already
  public, and `write_entry(builder: *gguf_builder.Builder, key: []const u8, value: Value)
  gguf_builder.Error!void` becoming public: one private name the second file needs, and only that.
- the new file holds five aliases for what it borrows from `testing.zig` (`Spec`, `Array_spec`,
  `Array_elements`, `write_entry`, `write_array_entry`), the way `cli/forward_test.zig:1163-1166`
  already aliases the names it borrows, so no moved line is requalified.

The invariants that must hold after the move, each checked by a command in §6: the tree's test
blocks do not drop; each of the two fixture files is under 600 lines; `testing.zig` holds no
image-writer name and imports no `model/weights.zig`; `image_writer.zig` holds no config-fixture
name; the import direction inside the area is one way (`image_writer.zig` -> `testing.zig`), which
`no-import-cycles` measures.

## 5. Template

`src/gguf/testing.zig`'s module header -- what the file is a fixture for, and that tests are its
only callers. The alias-per-borrowed-name shape comes from
`src/cli/forward_test.zig:1163-1166`, and the caller side from `src/model/weights_test.zig:13`.

## 6. Steps

1. Base capture, before any edit, on a copy of `a09188c`: build it, then
   `timeout 840 "$TMPDIR/fitness-base/zig-out/bin/app" forward --check /home/erik/.local/share/factory/reference/m3 > "$TMPDIR/forward-base.txt"`
   and the base fitness run
   `/home/erik/factory/fitness/run.sh "$TMPDIR/base" "$TMPDIR/fitness-base"`. Both exit 0; the
   byte count and sha256 go in §6's captures and §8's rows.
2. Create `src/model/image_writer.zig`: header, imports, the five aliases, and lines 573-891 of
   `testing.zig` appended verbatim. `timeout 840 zig build test` green.
3. Cut `testing.zig` at line 572, drop its image-writer header paragraph and the
   `model/weights.zig` import, make `write_entry` `pub`. `zig build test` green.
4. Update `src/model.zig`, `src/cli/forward.zig`, `src/cli/forward_test.zig` and
   `src/model/weights_test.zig` to the new file. `zig build test` green with the base's block count.
5. `grep -rn 'model/testing.zig' src tests --include='*.zig'` prints no line whose sentence is
   about the image writer; `wc -l` answers under 600 for both fixture files; `grep -c '^test '`
   over `src tests` answers the base's count.
6. Re-run step 1's command on the finished tree into `"$TMPDIR/forward-after.txt"` and compare:
   `cmp` prints nothing, and the sha256 of the two files agree. Both outputs pasted below.
7. `zig fmt src build.zig`, the fitness run on the finished tree, then the mutation pass over
   every changed line, one `zig build test` each, until every mutant has run.

Before (base tree `a09188c`, built in a copy with `zig build --prefix "$TMPDIR/zig-out-base"`, run
as `"$TMPDIR/zig-out-base/bin/app" forward --check /home/erik/.local/share/factory/reference/m3`):
exit 0, stdout 12599 bytes into `$TMPDIR/forward-base.txt`, stderr 0 bytes, sha256
`7090546c2203f7fadfcb4a4cc2445c5ba20d5a1d99cbcf88db5f33a72c1c61d4`. Its first three and last three
lines:

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match
ffn 1 route 157x19x320x225x86x60x165x131x171x128 x 10 match
...
node 0104-hc_inject-1.bin max_abs 6.4849853515625e-5 rel_l2 2.444228089943949e-6
node 0105-l_last-1.bin max_abs 1.61806121468544e-4 rel_l2 1.194217504342637e-3
logits max_abs 7.698652029037476e0 rel_l2 6.459219603396198e-1 kl 9.915977834360061e-1 top1 220 reference_top1 220 match
```

After (finished tree, `"$TMPDIR/zig-out-after/bin/app"`, the same arguments): exit 0, stdout 12599
bytes into `$TMPDIR/forward-after.txt`, stderr 0 bytes, sha256
`7090546c2203f7fadfcb4a4cc2445c5ba20d5a1d99cbcf88db5f33a72c1c61d4` -- the same digest as the base
run's, and `cmp` between the two files prints nothing.

Revised during the build: step 1 expected to read the base capture from the base fitness run's own
`zig-out`; `fitness/run.sh` removes its temporary worktree on exit, so both binaries came from
separate `zig build --prefix` runs -- `$TMPDIR/zig-out-base` in the copy of `a09188c`, and
`$TMPDIR/zig-out-after` in the finished worktree. The 12599-byte stdout is the whole plain report;
§6 quotes its ends rather than all of it, and the two files are pinned by their shared digest.

## 7. Tests

No test is written or rewritten: the three test blocks of the moved family move verbatim, with the
fixtures they depend on. Each keeps what it pins --

- `the image writer puts every tensor at the offset its own table prices`: each row's name and its
  literal offset, its byte count against its own dimensions, the row's bytes and only they, the
  padding between rows holding nothing, and nothing after the last row.
- `the section the offsets price is the section the file holds`: `probe_section_bytes` (148) against
  the walk's own price, against the farthest end of the infos read back, and against the file's
  length minus `data_start`.
- `a row whose bytes do not fill its dimensions is refused`: the negative space -- 36 bytes and 44
  bytes against the 40 the middle row's dimensions price, each in a forked child, each asserted to
  have died on a signal rather than answered.

The `comptime` block of `testing.zig`, `array_elements_max` and every config-fixture test stay where
they are. The tree's test blocks stay at the base's 823 counted by `grep -rh '^test ' src tests |
wc -l`, and its fuzz tests at 9 counted by `grep -rh 'std.testing.fuzz' src tests | wc -l`.

## 8. Fitness risks

| gate (id) | metric | base | predicted | measured |
|---|---|---|---|---|
| `tests` (`tests-never-shrink`) | `tests` | 822 (analyzer); 823 by `grep -rh '^test ' src tests \| wc -l` | unchanged by a verbatim move | 822; grep 823, and `src/model/testing.zig` 0 + `src/model/image_writer.zig` 3 test blocks |
| `registered-files` | `unregistered_files` | 0 | 0: the new file gets its line in `src/model.zig` | 0 |
| `referenced-files` | `unreferenced_files` | 0 | 0: three callers import the new file | 0 |
| `no-import-cycles` | `import_cycles` | 0 | 0: the new file imports `testing.zig`, never the reverse | 0 |
| `layering` | `layer_violations` | 0 | 0: both files stay in the `model` area | 0 |
| `function-length` | `fn_lines_max` | 70 | unchanged: no function body changes | 70 |
| `assertion-density` | `assert_density` | 2.0067226890756302 (1194 asserts over 595 functions) | unchanged: every assert moves with its function | 2.0067226890756302 (1194 over 595) |
| `explicit-int-sizes` | `usize_count` | 0 | unchanged: no new `usize` | 0 |
| `comment-ratio` | `comment_ratio` | 0.302 (ceiling 0.305) | at most a hair above base: the new module header is the only comment added | 0.302 |
| `pub-documented` | `pub_undocumented` | 20 | unchanged: `write_entry` already carries a `///` line | 20 |
| `line-citations-never-grow` | `line_citations` | 100 | unchanged: no `path:N` written | 100 |
| `citations-never-grow`, `symbols-never-grow` | `citations_bad`, `symbols_bad` | 0, 0 | unchanged: no new citation and no new cited name | 0, 0 |
| `format` | `fmt_ok` | 1 | 1 | 1 (`zig fmt src build.zig` rewrote nothing) |
| `build`, `tests`, `tests-releasesafe` | `build_ok`, `test_ok`, `test_releasesafe_ok` | 1, 1, 1 | 1 | 1, 1, 1 |
| `real-model-inspect` | `inspect_real_ok` | 1 | 1: `inspect` is untouched | 1 |
| `forward-check-runs-gate`, `forward-layers-never-shrink` | `forward_ok`, `forward_layers` | 1, 36 | the base's row: no product line of the walk changes | 1, 36, with `forward_rel_l2_layer0` 7.8104485826178E-8 and `forward_routes_matched` 3, both equal to the base's |
| `golden-regen` | `golden_regen_ok` | 1 | unchanged: no golden and no generator touched | 1 |
| `fuzz`, `fuzz-tests-never-shrink` | `fuzz_ok`, `fuzz_tests` | 1, 6 blocks (9 `std.testing.fuzz` calls by grep) | unchanged | 1, 6 (grep 9); the advisory `fuzz_edges` 845 -> 867 |
| `mutation-score`, `no-surviving-mutants` | `mutation_score`, `mutants_survived` | the base run had `FITNESS_MUTATION_BASE` unset, so its `mutation_ok` is `null` | every mutant on a changed line dies in the test that moved with it, or is claimed | 3 mutants, 2 ran and both died, 1 did not compile, 0 survived; of the two hand plants the helper lines need, one died in the moved test and one survived, as the note below says |
| `size` | `loc` | 45264 | up by the new module header and alias lines | 45285 (+21) |
| `doc-lines-deleted` (advisory) | `doc_lines_deleted` | `null`: the runner takes a base revision, and this round's run passes `--dirty-diff` only | the move lists as `moved`; the real deletions are `testing.zig`'s four image-writer header lines, its `model/weights.zig` import line, and the comment prose of four callers rewritten | `null` in both runs |

The two rows above that no command priced at the base are the mutation rows and `doc_lines_deleted`:
the base fitness run left `FITNESS_MUTATION_BASE` unset, and the deletion audit takes a base
revision this round's runner does not pass. Both are measured on the finished tree as the rows say.

Revised during the build: the `mutation-score` row expected mutants on the moved lines. `mutate.sh`
reports `91 of the lines are in /// Test helper functions, which are never mutated
(src/cli/forward_test.zig 5, src/model/image_writer.zig 83, src/model/weights_test.zig 3)`: the
moved writer is a block of test helpers, so the tool plants three mutants in the whole diff. The
two hand plants in §6 step 7's spirit -- dropping the alignment step of `image_file`'s placement,
and dropping a dimension from `image_row_bytes` -- stand in for the helpers the tool skips; the
first dies in the moved test, the second survives because every fixture row's dimensions are
`.{ rows, cols, 1, 1 }`, which is true of the base tree's fixtures too.

```fitness-prediction
{
  "files": 89,
  "functions": 741,
  "tests": 822,
  "loc": 45285,
  "fn_lines_max": 70,
  "line_length_max": 100,
  "asserts": 1225,
  "assert_density": 2.0067226890756302,
  "density_asserts": 1194,
  "density_functions": 595,
  "recursive_fns": 0,
  "usize_count": 0,
  "todo_count": 0,
  "history_refs": 0,
  "parse_errors": 0,
  "unbounded_loops": 0,
  "swallowed_errors": 0,
  "allocation_sites": 28,
  "vacuous_asserts": 0,
  "guarded_asserts": 0,
  "layer_violations": 0,
  "import_cycles": 0,
  "unlisted_areas": 0,
  "alloc_untested_files": 0,
  "fuzz_tests": 6,
  "unreferenced_files": 0,
  "unregistered_files": 0,
  "build_ok": 1,
  "test_ok": 1,
  "test_releasesafe_ok": 1,
  "doc_lines_deleted": null,
  "fmt_ok": 1,
  "dependencies": 0,
  "inspect_real_ok": 1,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 867,
  "golden_regen_ok": 1,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.302,
  "pub_undocumented": 20,
  "forward_ok": 1,
  "forward_layers": 36,
  "forward_rel_l2_layer0": 7.8104485826178e-08,
  "forward_routes_matched": 3
}
```

## 9. Out of scope

No new test, no renamed declaration, no reworded fixture body, no change to any product function,
to `config.zig`'s read tables, to `gguf/builder.zig`, to the golden files, or to how any fixture
value is chosen. `testing.zig` stays over 500 lines: shrinking the config fixture, whose PLE value
arrays are literal rows in it, is a later task. Nothing is split further: a third file for the
metadata-entry types would move the config fixture's own rows out of the file that reads them.
