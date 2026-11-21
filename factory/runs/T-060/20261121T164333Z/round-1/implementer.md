# T-060 round 1 — implementer

## Summary

The one-shard GGUF fixture now lives in one place: `src/gguf/testing.zig`, registered from the
area root `src/gguf.zig`. It holds `fixture_tensor_name`, `fixture_row_elements`,
`fixture_shard_name`, `tmp_subdirectory`, `build_shard` and the path join `tmp_path`, all `pub`
and all declared `/// Test helper:` / test-only, with the file's `//!` header saying tests are its
only callers the way `src/gguf/builder.zig`'s does. `src/cli/inspect.zig`,
`src/cli/dequantize.zig` and `src/gguf/model_files.zig` lost their copies and call the shared
helpers through the `gguf_testing` alias. No assertion and no product statement changed: the only
non-test lines that moved are the imports, and the only new product-adjacent code is the file's own
declarations, which nothing outside a `test` block calls.

Every fitness gate passes, with and without the mutation pass; the single mutant the tool plants on
this diff is killed.

The plan's per-file line counts reproduce exactly:

```
12	34	src/cli/dequantize.zig
10	31	src/cli/inspect.zig
4	0	src/gguf.zig
9	32	src/gguf/model_files.zig
61 src/gguf/testing.zig      (wc -l; untracked, so it is not in --numstat)
```

`git status --short` after the work:

```
 M src/cli/dequantize.zig
 M src/cli/inspect.zig
 M src/gguf.zig
 M src/gguf/model_files.zig
?? src/gguf/testing.zig
```

Checks from §6, run here:

```
$ grep -n 'test {' src/gguf.zig | wc -l
10
$ grep -c 'gguf_testing' src/cli/inspect.zig src/cli/dequantize.zig src/gguf/model_files.zig
src/cli/inspect.zig:6
src/cli/dequantize.zig:8
src/gguf/model_files.zig:6
$ grep -n 'gguf_testing' src/gguf/model_files.zig
28:const gguf_testing = @import("testing.zig"); // test-only: the fixture path these tests open
980:    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
1061:    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
1105:    const path: []const u8 = gguf_testing.tmp_path(&path_buffer, &tmp, first_shard_name);
1129:    // `gguf_testing.tmp_subdirectory` names it relative to this process's working directory.
1132:        open(io, std.testing.allocator, gguf_testing.tmp_subdirectory),
$ grep -rn 'fixture_tensor_name\|fixture_row_elements\|fixture_shard_name' src/ | grep -v gguf_testing | grep -v src/gguf/testing.zig
(no output)
$ grep -rn 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/
src/gguf/testing.zig:23:pub const tmp_subdirectory: []const u8 = ".zig-cache/tmp";
src/gguf/testing.zig:30:pub fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
$ awk 'length > 100 {print FILENAME":"FNR":"length}' $(find src -name '*.zig')
(no output)
```

The four `model_files.zig` line numbers and the two acceptance-grep lines are the plan's measured
values, unchanged. The `grep -n … src/` form written in `task.md` still fails on this machine
(`grep: src/: Is a directory`, exit 2), as the plan's §2 states; the `-r` form above is the same
pattern and finds one definition of each, both in `src/gguf/testing.zig`.

## Files changed

- `src/gguf/testing.zig` (new, 61 lines): the fixture — 3 `fixture_*` constants, `tmp_subdirectory`,
  `build_shard` (one precondition assert, carried over verbatim), `tmp_path` (asserts in the plan's
  order: `name.len > 0`, `buffer.len >= join_bytes`, `written == join_bytes`,
  `buffer[written - 1] == name[name.len - 1]`). Its precondition is `join_bytes`, not
  `path_bytes_max`, and its last postcondition names `name`'s last byte, not `shard_extension` —
  both as §2 argues, to keep `testing.zig` off an import cycle with `model_files.zig`. No `test`
  block of its own.
- `src/gguf.zig`: +4 lines, the registration block `test { _ = @import("gguf/testing.zig"); }`
  after the `tensor_type.zig` one. `tests` 251 → 252.
- `src/gguf/model_files.zig`: import added; its `tmp_subdirectory` constant and `tmp_path` deleted;
  3 call sites and the `IsDir` test's path go through `gguf_testing`; the `IsDir` call wrapped onto
  four lines and the test's second comment line replaced as §3 states.
- `src/cli/inspect.zig`: `gguf_builder` import deleted (`gguf_file` kept — it is still read by the
  three `.alignment = gguf_file.alignment_default` lines of the later tests), `gguf_testing` added,
  fixture block (base 231–254) deleted, call sites rewritten, `writeFile` and `tmp_path` argument
  lists wrapped.
- `src/cli/dequantize.zig`: `gguf_builder` and `gguf_file` imports deleted, `gguf_testing` added,
  fixture block (base 104–127) deleted, call sites rewritten including
  `.name = gguf_testing.fixture_tensor_name,` in the `RowOutOfRange` call, same two wrappings.

Nothing else changed: `build.zig`, `build.zig.zon`, `tests/`, `bench/`, `fitness/`, `docs/` and
`BACKLOG.md` are untouched, and `tests/equivalent_mutants.jsonl` gained no claim (there is nothing
to claim, see Fitness).

## Deviations from the plan

Appendix A's fenced paste is 55 lines, not the 61 its heading, §3's table and §6 step 1's
`wc -l` Check state. Measured, not retyped:

```
$ awk '/^## Appendix A/{f=1} f && /^```zig$/{g=1;next} f && g && /^```$/{exit} f && g{print}' \
    factory/runs/T-060/20261121T164333Z/plan.md | wc -l
55
```

The paste simply omits the blank lines between the declarations. I took the Check as the claim
and the paste as the text, and wrote Appendix A's lines verbatim with six blank lines added where
the area's other files have them — after the `//!` header, between the `std` imports and the area
imports (`builder.zig`, `model_files.zig` both group them that way), and between the top-level
declarations. `wc -l src/gguf/testing.zig` → `61`, `zig fmt --check` silent, and every code and
comment line is Appendix A's, character for character. Nothing else deviates: the other four files
match Appendix B, whose diff applied to this tree without one line of adaptation (the `grep -n`
line numbers above are Appendix B's).

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

```
zig build            exit 0
zig build test       exit 0   (it prints "failed command: … --listen=-" because a test binary
                               writes usage text to stderr; the exit code is what counts)
zig fmt src build.zig  exit 0
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`. The
gates that moved:

```
| line-length          | line_length_max  | 100                  | <= 100  | 100                  | yes | pass |
| assertion-density    | assert_density   | 2.125874125874126    | >= 2    | 2.1180555555555554   | yes | pass |
| tests-never-shrink   | tests            | 252                  | no_dec. | 251                  | yes | pass |
| no-vacuous-asserts   | vacuous_asserts  | 0                    | <= 0    | 0                    | yes | pass |
| no-import-cycles     | import_cycles    | 0                    | <= 0    | 0                    | yes | pass |
| referenced-files     | unreferenced_files | 0                  | <= 0    | 0                    | yes | pass |
| registered-files     | unregistered_files | 0                  | <= 0    | 0                    | yes | pass |
| no-history-comments  | history_refs     | 0                    | <= 0    | 0                    | yes | pass |
| real-model-inspect   | inspect_real_ok  | 1                    | == 1    | 1                    | yes | pass |
| fuzz                 | fuzz_ok          | 1                    | == 1    | 1                    | yes | pass |
| size                 | loc              | 13280                | track   | 13280                | no  | pass |
```

Every other gate is at its base value (`build_ok 1`, `fmt_ok 1`, `fn_lines_max 48`,
`unbounded_loops 0`, `swallowed_errors 0`, `layer_violations 0`, `parse_errors 0`,
`recursive_fns 0`, `dependencies 0`, `todo_count 0`, `alloc_untested_files 0`,
`fuzz_tests 5`, `usize_count 0`, `allocation_sites 3`).

With mutation, `run.sh` exit 0 and every gate passing:

```
FITNESS_MUTATION_BASE=026cf554517cc336676e293f48c866fdcf24ea38 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass
### Mutation: 1 of 1 mutants killed (lines changed since `026cf554517c`)
0 did not compile and count for nothing; 1 s.
No mutant survived.
```

`fitmut.json` records `mutants_planted 1, mutants_killed 1, mutants_survived 0,
mutants_equivalent 0`. The one mutant, named by the analyzer against the changed lines:

```
$ analyzer --mutants src/gguf/testing.zig
{"line":17,"lines":1,"operator":"limit","text":"pub const fixture_row_elements: u64 = 13;"}
```

It is killed by `expectEqual(@as(u64, 144), @as(u64, shard_bytes.len))` in
`src/cli/dequantize.zig` (a 13-element row makes the shard 148 bytes). No survivor, so no entry in
`tests/equivalent_mutants.jsonl` — that file was not touched. The other four files' changed lines
are imports, `/// Test helper` bodies, declarations, and lines inside `test` blocks, which the tool
does not plant on; the pass was run once as the prompt shows, never whole-tree, never backgrounded
more than the single run.

## Concerns

- Mutation coverage over this diff is thin by construction (1 mutant): ~96 of the 97 changed lines
  are test code or imports, which `mutate.sh` skips. The real regression risk of a move like this —
  a moved assertion silently stopping firing — is outside what the tool plants here, so it is the
  evaluator's to judge. The moved `tmp_path` asserts do fire: the three `model_files.zig` tests that
  reach it open real files at the path it builds, and the `IsDir` test reaches `tmp_subdirectory`.
- `fuzz_edges` moved with cache warmth between runs (615 → 642 → 698); it is tracked, not gated, and
  the plan notes it.
- Two other areas build their own GGUF fixtures — `src/quant/dequantize.zig`
  (`build_fixture_file`, `fixture_data_bytes`, …) and `src/model/config.zig` (`build_fixture`,
  `fixture_buffer_bytes`, …). They are not the byte-identical copies this task names (different
  tensors, different sizes), so §9's out-of-scope list keeps them, but a later task that widens
  `src/gguf/testing.zig` should decide whether those belong in it too.
