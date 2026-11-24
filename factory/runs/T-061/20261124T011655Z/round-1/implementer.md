# T-061 round 1 — implementer

## Summary

The plan's four appendices were applied to `src/gguf/fuzz.zig` (A replaces base lines 1..6, B
replaces base lines 24..25, C adds one `@import`, D appends its 1132 lines after base line 411).
That section is the fuzz harness the task asks for: a `Shape`/`Fixture` model, `write_file` driving
`builder.zig` end to end, `check_file` reading the result back through `gguf_file.parse` and
comparing every field, a 73-row shape sweep, a pinned corpus entry, per-kind counters asserted after
the fuzz call, and the `comptime` block that prices the refusals.

**No `build.zig` change was made and none was needed.** The fuzz step already exists in this tree:
`build.zig:27-40` (`const fuzz_tests = b.addTest(...)` with `.root_source_file =
b.path("src/gguf.zig")` and `.use_llvm = true`, then `const fuzz_step = b.step("fuzz", ...)` and
`fuzz_step.dependOn(&b.addRunArtifact(fuzz_tests).step)`). Its root module is `src/gguf.zig`, the
GGUF area root; `src/gguf.zig:21` (`_ = @import("gguf/fuzz.zig");` inside a `test` block) already
registers the file, and `src/main.zig:24` (`_ = @import("gguf.zig");`) keeps it referenced, so
`referenced-files` and `registered-files` pass with no registration added.

One extra test was added by me, not by the plan, to kill the six `limit` mutants the mutation tool
planted on the section's bounds (`test "the widest shapes cost the bytes their bounds price"`,
`src/gguf/fuzz.zig:1552-1605`). See Deviations.

File size: `src/gguf/fuzz.zig` 411 -> **1605 lines**; `git diff --stat`:

```
 src/gguf/fuzz.zig | 1210 ++++++++++++++++++++++++++++++++++++++++++++++++++++-
 1 file changed, 1202 insertions(+), 8 deletions(-)
```

1202 = 9 (A) + 6 (B) + 1 (C) + 1132 (D) + 54 (my test); 8 deletions = the 6 replaced header lines
and the 2 replaced paragraph lines. The plan's own arithmetic (`plan.md:61`, `411 − 6 + 9 = 414;
− 2 + 6 = 418; + 1 = 419; + 1132 = 1551`) reproduces the file exactly as the appendices leave it; my
54-line test takes it to 1605.

Declaration lines in the finished file: the five existing byte-level fuzz tests at 394, 401, 406,
411, 416; the section's bound block at `comptime {` line 556; the corpus at 1440 with its own
`comptime {` at 1463; `test "fuzz the GGUF writer through the parser"` at 1487; my test at 1560.

### Test blocks: generated cases and counter values

`test "fuzz the GGUF writer through the parser"` (1487). Dumped with a temporary instrumented copy
of the file (prints only, reverted; `zig build test` exit 0 before and after — the tree's only
change is the one file):

* shape sweep (`run_sweep`, run before any generated input): **73 shapes** — `built=73 parsed=73
  refused=2`, i.e. 71 written and round-tripped and 2 refused. Counters at that point:

```
SWEEP runs=0 counts= built=73, parsed=73, refused=2, empty_files=1, value_tags=71, string_values=3,
scalar_values=36, array_element_types=19, array_counts=19, array_bytes=19, array_elements=72,
array_walks=19, entry_counts=73, tensor_counts=73, keys=58, dimension_counts=100,
dimension_values=262, spare_dimensions=138, tensor_names=100, type_ids=100, offsets=100,
data_lengths=100, data_bytes=77010, alignments=73, alignment_keys=13, alignment_values=13,
data_starts=73, file_lengths=73, gaps=12, overlaps=41, padded=37, single=26, several=18,
default_alignments=60, declared_alignments=13, narrow_alignments=1, wide_alignments=1,
empty_strings=1, empty_arrays=1, empty_keys=16
```

* after `std.testing.fuzz` returns (a non-fuzz run replays the corpus entry and generates one more:
  `runs=2`, so 75 shapes total):

```
ALL runs=2 counts= built=75, parsed=75, refused=2, empty_files=2, value_tags=84, string_values=4,
scalar_values=47, array_element_types=20, array_counts=20, array_bytes=20, array_elements=75,
array_walks=20, entry_counts=75, tensor_counts=75, keys=71, dimension_counts=106,
dimension_values=273, spare_dimensions=151, tensor_names=106, type_ids=106, offsets=106,
data_lengths=106, data_bytes=78140, alignments=75, alignment_keys=13, alignment_values=13,
data_starts=75, file_lengths=75, gaps=16, overlaps=41, padded=38, single=26, several=19,
default_alignments=62, declared_alignments=13, narrow_alignments=1, wide_alignments=1,
empty_strings=1, empty_arrays=1, empty_keys=16
```

Every one of those fields is above zero, so no `expect_counted` in the final block is vacuous: all
13 `entry_kinds`, all 13 `tensor_kinds` and all four `dimension_kinds` sub-counters are reached
(their `inline for` loops are at 1500, 1517 and 1521). Under the fuzz step the generated count is
the libFuzzer run count, not `runs`: `zig build fuzz --fuzz=100K` printed `Runs: 0 -> 600398` on the
first pass (the second pass in the same tree resumed the saved corpus: `Runs: 1801165 -> 2401558`).

`test "the widest shapes cost the bytes their bounds price"` (1560): **3 shapes**, each written,
parsed back through `check_file`, and timed in bytes — `entries_max` widest entries with no tensors
(3360 bytes), `tensors_max` widest infos of the widest type (4912), and `infos_at_data_bound` widest
infos with one `f32` block each (3364). Those three literals are what kill the limit mutants; see
Fitness.

The five existing byte-level fuzz tests are untouched.

### Fuzz coverage before and after

Base commit `fd0d051d` checked out into `$TMPDIR/base_copy` and run there, and the finished worktree,
both `zig build fuzz --fuzz=100K`, first pass in a fresh tree:

```
base:      Coverage: 0/13949 -> 639/13949 (4.58%)      Runs: 0 -> 500221
finished:  Coverage: 0/14971 -> 848/14971 (5.66%)      Runs: 0 -> 600398
```

The fitness runner's `fuzz-coverage` gate reports the same movement as `fuzz_edges 640 -> 852`
(that run resumed a saved corpus; the fresh-tree measurement is 848).

### Assertion density

`assert_density 2 -> 2.0104166666666665` (threshold `>= 2`, `previous 2`). `tests 331 -> 333`: the
plan's fuzz test plus my byte-length test. `tests/golden/` and everything else under `tests/` are
untouched — `git --no-pager diff --name-only -- tests` prints nothing, and
`git ls-files --others --exclude-standard` prints nothing.

## Files changed

* `src/gguf/fuzz.zig` — the only file changed (+1202 / −8). Header paragraph (A), the corpus prose
  paragraph (B), one added `const gguf_file = @import("file.zig");` (C), the 1132-line fuzz section
  (D), and my 54-line test at 1552-1605.

Nothing else. `build.zig` and `build.zig.zon` unchanged (the fuzz step already exists, above); no
`tests/` change; `tests/equivalent_mutants.jsonl` was **not** created — no mutant is claimed as
equivalent, all six planted ones are killed.

## Deviations from the plan

1. **One test the plan does not name was added** (54 lines, `src/gguf/fuzz.zig:1552-1605`). The
   first mutation pass planted 6 mutants on the section's bound constants and killed none of them:

   ```
   - `src/gguf/fuzz.zig:477` limit: `const entries_max: u64 = 16;` → `const entries_max: u64 = 17;`
   - `src/gguf/fuzz.zig:480` limit: `const tensors_max: u64 = 40;` → `const tensors_max: u64 = 41;`
   - `src/gguf/fuzz.zig:486` limit: `const key_bytes_max: u64 = 24;` → `const key_bytes_max: u64 = 25;`
   - `src/gguf/fuzz.zig:489` limit: `const string_bytes_max: u64 = 32;` → `const string_bytes_max: u64 = 33;`
   - `src/gguf/fuzz.zig:497` limit: `const name_bytes_max: u64 = 24;` → `const name_bytes_max: u64 = 25;`
   - `src/gguf/fuzz.zig:540` limit: `const infos_at_data_bound: u64 = 30;` → `const infos_at_data_bound: u64 = 31;`
   ```

   Those constants size the fixture arrays and the drawn ranges, so the sweep's accept/refuse
   outcomes are unchanged by ±1 of any of them — but the *bytes* they price are not. The new test
   asks `write_file` for the length of a shape that is exactly as wide as each bound and compares it
   to a literal (`3360`, `4912`, `3364`), the same convention `builder.zig` already uses for
   `example_file_bytes`. Each literal was measured, not computed: a `std.debug.print` of
   `write_file(...).len` in a `$TMPDIR/probe` copy printed
   `PROBE entries_only=3360 infos_only=4912 infos_at_bound=3364 bounds: entry=208 info=80
   widest_tensor=1680`, and those values are what the test's comments spell out
   (`24 + 16*208 = 3352, padded 8 to 3360`, etc.). Hand-planting each of the six rows in that copy
   and running `zig test --test-filter "the widest shapes cost the bytes their bounds price"
   src/gguf.zig` failed all six (`rc=1`, `10 passed; 0 skipped; 1 failed` each), e.g. for
   `entries_max = 17`:

   ```
   11/11 gguf.fuzz.test.the widest shapes cost the bytes their bounds price...expected 3360, found 3584
   FAIL (TestExpectedEqual)
   ```

2. **§7's corpus list does not match Appendix D's code, and Appendix D was pasted verbatim.** §7
   (plan.md, "## 7. Tests") says the test runs `std.testing.fuzz({}, fuzz_writer_shape, .{ .corpus
   = &.{"a", "", shape_corpus.bytes} })`; Appendix D — which plan.md:450 says to append "verbatim ...
   Do not rewrap, reorder or re-indent anything inside the fence" — passes one entry, and that is
   what is in the tree:

   ```
   1492:    const input: []const u8 = shape_corpus.bytes[0..shape_corpus.len];
   1493:    _ = try std.testing.fuzz({}, fuzz_writer_shape, .{ .corpus = &.{input} });
   ```

   Consequence for §7's prose: its claim that the `""` entry is "the only way the header-only shape
   is reached deterministically" is false here — `run_sweep`'s first row is the empty file
   (`src/gguf/fuzz.zig:1235`, `try expect_shape(&shape, false); // the empty file: a header, and
   nothing else to read back`), which is why the `SWEEP` dump above already reads `empty_files=1`
   before any corpus input. I did not add the two missing entries: the pinned entry plus the sweep
   reach every shape §7 names, and adding entries would have changed the pasted call the plan orders
   verbatim.

3. **Three line citations in §2 point somewhere else in this tree** (measured with `grep -n` here; I
   did not act on them, and no cited file was edited):
   * "the `fuzz` step at `build.zig:156-176`" — `sed -n '156,176p' build.zig` prints the
     `router_tests`/`conv1d_tests` golden-test block; the fuzz step is at `build.zig:27-40`.
   * "already registered by `src/gguf.zig:44`" — `src/gguf.zig:44` is the `test` block importing
     `gguf/testing.zig`; `gguf/fuzz.zig` is imported at `src/gguf.zig:21`.
   * "`finish`'s two `catch unreachable` sites (`src/gguf/builder.zig:225`, `:228`, on
     `add_int(key_general_alignment, …)`)" — `grep -n 'catch unreachable' src/gguf/builder.zig`
     prints nothing: that file contains no `catch unreachable` at all, and `finish` (line 239) uses
     `try` for the padding and the data. `builder.zig:225`/`:228` are `put_string`/`put_int` calls
     inside `add_tensor`. Nothing in the plan's code depended on that paragraph; the claim in §7
     item 9 that `default_alignments` "is what keeps `finish`'s `catch unreachable` sites out of
     reach" therefore has no such sites to keep out of reach. The counter itself is reached
     (`default_alignments=60` after the sweep).
4. §7 item 7 names the loop as `for (tensor_types) |kind|`; the pasted Appendix D final block uses
   `inline for (std.enums.values(gguf_tensor_type.TensorType)) |kind|` (`src/gguf/fuzz.zig:1517`).
   Same intent: one `expect_counted` per tensor type, all 13.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

All gates pass. Commands run from the worktree, in order, with the final bytes on disk:

```
zig fmt src build.zig                       # then: zig fmt --check src tests build.zig -> exit 0
zig build                                   # exit 0
zig build test                              # exit 0
zig build fuzz --fuzz=100K                  # exit 0
FITNESS_FUZZ_LIMIT=100K FITNESS_MUTATION_BASE=fd0d051d526c1a60d74d9bb9f733d04c1c986dff \
  /home/erik/factory/fitness/run.sh . "$TMPDIR/fit4"        # exit 0
MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation3" \
  fd0d051d526c1a60d74d9bb9f733d04c1c986dff                   # exit 0
```

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 56 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0104166666666665 | >= 2 | 2 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 333 | no_decrease - | 331 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 852 | track - | 640 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| size | loc | 17560 | track - | 16366 | no | pass |

### Mutation: 6 of 6 mutants killed (lines changed since `fd0d051d526c`)

3 did not compile and count for nothing; 4 s.

No mutant survived.
```

The 3 that did not compile are `limit` mutants of `array_count_max = 4`, `blocks_per_tensor_max = 4`
and `row_factor_max = 2`: each widens `widest_tensor_bytes` or `entry_bytes_widest` past a bound the
`comptime` block at line 556 asserts, so the tree stops building. Nothing is claimed as equivalent.

## Concerns

* **The per-kind counter asserts gate the sweep, not the libFuzzer loop.** In the fuzz step,
  libFuzzer exits inside `std.testing.fuzz`, so the `expect_counted` block after it runs only in the
  non-fuzz pass (`ALL runs=2` appears in the `zig build fuzz` log too, from that pass). The sweep's
  73 shapes are therefore what the counters prove; the generated inputs prove only what `run_shape`
  checks with `try` (a build that should succeed does, a refusal comes back as `error.BufferFull`,
  and no other error or panic is accepted). That is the plan's design ("The shape set is walked
  first, and its counters are the ones asserted below"), stated here so a later reader does not
  count 600k shapes against those counters.
* **The three byte literals are fixture geometry, deliberately pinned.** If a later task widens a
  bound (`key_bytes_max`, `name_bytes_max`, `entries_max`, `tensors_max`, `infos_at_data_bound`),
  `test "the widest shapes cost the bytes their bounds price"` fails and its literals must be
  re-measured — that is the mechanism that kills a stray `+1`, and it is the cost of having it.
* `fuzz-coverage` is a track gate, and the fuzz step resumes its saved corpus between runs (second
  pass started at 1,801,165 runs), so `fuzz_edges` depends on how many fuzz passes a tree has had:
  848 measured fresh, 852 in the fitness run.
* 71 of the added lines are 99–100 columns; `line_length_max` stays 100, which the base tree already
  had (277 base lines at 99–100 columns, max 100 in `src/cli/dequantize.zig`), so the gate value is
  unchanged.
* `tests` went 331 -> 333 (both new tests). If the evaluator wants the plan's literal test count of
  332, the extra declaration is Deviation item 1 and is the only addition beyond the appendices.
