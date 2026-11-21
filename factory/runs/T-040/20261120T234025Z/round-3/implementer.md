# T-040, round 3 — implementer report

## Summary

Round 2's code stood; the three unpinned sink-level statements it named are now pinned by tests, and
nothing else in the tree changed. Each fix is the test the feedback prescribed, in the file that owns
the statement:

| feedback item | statement | test that now pins it |
|---|---|---|
| 1 | `src/cli/run.zig:83` `try out.flush(); // flushed before the exit, or the line is lost` | `src/cli/run.zig:161` `test "the usage lines are in the file they are written to, not still in the buffer"` |
| 2 | `src/cli/dequantize.zig:62` `try out.flush(); // the values are buffered until here` | `src/cli/dequantize.zig:278` `test "a row written to a real file is in that file, not still in the buffer"` |
| 3 | `src/cli/inspect.zig:163` `defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does` | `src/cli/inspect.zig:254` `test "the shard a report is read from is unregistered even when the config is refused"` |

Three test declarations added (210 → 213 in the test artifact), three comment passages rewritten
where a new file-writing test had made them false (`src/cli/run.zig:117-120`,
`src/cli/inspect.zig:186-190`, `src/cli/dequantize.zig:256-259`), and one fixture helper pair
(`build_shard`, the `tmp_subdirectory` join) added to `src/cli/inspect.zig` next to the identical one
`src/cli/dequantize.zig` already had.

Each mutant was deleted in a scratch copy (`$TMPDIR/mut`, a copy of `src tests build.zig build.zig.zon`
with fresh `ZIG_GLOBAL_CACHE_DIR`/`ZIG_LOCAL_CACHE_DIR`) and the failure read there, then the line
restored; the unmutated scratch copy exits 0. Pasted proof, one per item:

```
=== usage flush (deleted src/cli/run.zig:83)
error: 'cli.run.test.the usage lines are in the file they are written to, not still in the buffer' failed:
       expected 110, found 0
EXIT: 1
=== row flush (deleted src/cli/dequantize.zig:62)
error: 'cli.dequantize.test.a row written to a real file is in that file, not still in the buffer' failed:
       expected 16, found 0
EXIT: 1
=== inspect close (deleted src/cli/inspect.zig:163)
error: 'cli.inspect.test.the shard a report is read from is unregistered even when the config is refused' leaked 1 allocations:
       [SafeAllocator] (err): leaked [addr: 7f6e06886010, len: 64 (0x40) align: 8] allocated at:
EXIT: 1
```

The feedback's note that the fixture must hold a tensor was re-measured, not copied: in the scratch
copy, with `build_shard` handed `Builder.init(buffer, 0, 0)` (no tensor, no entries) **and**
`inspect`'s `defer gguf_model.close(&model, io);` deleted, `zig build test` exits 0 — so the tensor
is what makes that deletion observable, which is what the new test's comment now claims.

## Files changed

Round 3's delta on the round-2 commit (`git diff --numstat`):

```
39	2	src/cli/dequantize.zig
63	1	src/cli/inspect.zig
37	3	src/cli/run.zig
```

- `src/cli/run.zig` — one test (`:161`): `write_usage(&out.interface)` through a
  `std.Io.File.Writer` over `tmp.dir.createFile(io, "usage.txt", .{})`, its buffer
  `[usage_message.len]u8` so nothing drains before the flush; read back with
  `tmp.dir.readFileAlloc(io, usage_file_name, std.testing.allocator, .limited(4096))`; asserts the
  file's own length first (`expectEqual(@as(u64, 110), @as(u64, written.len))`, 110 is the length of
  the two lines) and then `expectEqualStrings(usage_message, written)`. The section header
  (`:117-120`) no longer says "the only files these tests open are ones no operating system has" —
  one now opens a file it wrote.
- `src/cli/dequantize.zig` — one test (`:278`): one `write_row` call through a
  `std.Io.File.Writer` over a `tmpDir` file, 64-byte buffer (far longer than the four lines, so
  nothing drains before the flush), read back, `expectEqual(@as(u64, 16), @as(u64, written.len))`
  then `expectEqualStrings("1e0\n2e0\n3e0\n4e0\n", written)`. The end-to-end test's comment
  (`:256-259`) now says what a row prints is pinned "by the writer tests above and below this one —
  into a captured list, and into a real file"; the old sentence pointed at a captured writer only.
- `src/cli/inspect.zig` — `const gguf_builder = @import("../gguf/builder.zig"); // test-only: the
  fixture shard's writer` (`:13`), the fixture constants (`:232-234`, `:239`) and `build_shard`
  (`:246`), one test (`:254`): the 144-byte one-shard model of one F32 tensor of 12 elements (48
  bytes of data, no metadata entries) written to `std.testing.tmpDir`, `inspect` opened on it answers
  `error.MissingKey` (`check_architecture` at `src/model/config.zig:158` — `find_metadata` of
  `general.architecture` returns null), and the leak check does the rest. The section header
  (`:186-190`) no longer says "no test of this file reads a file".

No other file under `src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon` changed; nothing outside
them was touched.

## Deviations from the plan

`factory/runs/T-040/20261120T234025Z/plan.md` is a draft stub: `sed -n 1,34p` on it gives the §1 goal
line plus `- draft` under §2 Assumptions, §3 Files, §4 Design, §5 Template, §6 Steps, §7 Tests,
§8 Fitness risks and §9 Out of scope, and a `fitness-prediction` block of `{"tests": 0}`. It names no
test, no line and no literal, so there was nothing in it to deviate from: conformance was judged
against `task.md` and against round 2's `feedback.md`, as round 2's feedback item 4 instructed. The
`plan.md:50` / `:60` / `:74-77` citations in round 2's report are not re-cited here — they do not
exist, and this round's report cites only lines that `sed -n` finds in the tree at the revision being
written.

## Feedback addressed

1. **`src/cli/run.zig:83` flush** — done exactly as prescribed (`tmpDir` file, `File.Writer`, read
   back, length asserted before the strings). Proven above: `expected 110, found 0`.
2. **`src/cli/dequantize.zig:62` flush** — done as prescribed; `dequantize` now has a row that reaches
   a real file. Proven above: `expected 16, found 0`.
3. **`src/cli/inspect.zig:163` `defer close`** — done as prescribed: fixture built by
   `gguf/builder.zig` with one F32 tensor of 12 elements and 48 bytes of data, no metadata entries,
   written to `std.testing.tmpDir`, and `inspect` answers `error.MissingKey` with `close` already
   armed. Proven above: `leaked 1 allocations`.
4. **Report drift** — this report cites no invented plan text; the plan is named a stub above and its
   actual contents quoted; every number below is pasted from the command that printed it. The
   round-2 numbers quoted in round 2's report (25/24/24) were wrong against `round-2/fitness.json`
   (26 generated, 25 planted, 25 killed, 1 invalid); this round's are pasted, not retyped.

Two things the feedback listed as not queued were left alone: the `tmp_subdirectory` duplicate in two
files, and `inspect`'s subject sitting below its helpers.

## Fitness

`zig fmt src build.zig` clean, `zig build` clean, `zig build test` exit 0 — the artifact run
directly reports `All 213 tests passed.` (round 2: 210). `zig build test` prints `failed command: …
--listen=-` because the argument-list tests write the usage lines to standard error; the exit code is
0, and that has been true since round 1.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit-final-mut"` with
`FITNESS_MUTATION_BASE=648850487fb4e837b9203ca266d6ed582ad2355f` — **all gates pass**, verbatim:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0930232558139537 | >= 2 | 2.1707317073170733 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 230 | no_decrease - | 215 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 1 | no_increase - | 2 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 0 | no_decrease - | 0 | yes | pass |
| fuzz | fuzz_ok | - | == 1 | - | yes | pass |
| mutation-score | mutation_score | 1 | track - | - | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| size | loc | 12031 | track - | 11466 | no | pass |

### Mutation: 26 of 26 mutants killed (lines changed since `648850487fb4`)

1 did not compile and count for nothing; 34 s.

No mutant survived.
```

(The run without `FITNESS_MUTATION_BASE` printed the same table with `### Fitness: all gates pass` and
`mutation_score`, `mutation_ok`, `mutants_survived` showing `-` in the value column, i.e. not
measured.)

Mutation counters straight from `fit-final-mut.json`:

```
{'base': '648850487fb4e837b9203ca266d6ed582ad2355f', 'mutants_generated': 27,
 'mutants_planted': 26, 'mutants_killed': 26, 'mutants_survived': 0, 'mutants_equivalent': 0,
 'mutants_invalid': 1, 'mutation_score': 1}
```

`tests/equivalent_mutants.jsonl` gains no entry: no mutant survived, and the four existing entries are
in `src/gguf/model_files.zig`, untouched here. The tool's operators still plant no statement-deletion
and no call-argument-swap, which is why the three items above were hand-deleted and hand-measured
rather than left to the gate.

## Concerns

- What `run`'s usage arm picks as its sink is still unpinned: `src/cli/run.zig:70`
  `var stderr: std.Io.File.Writer = .init(.stderr(), io, &buffer);` could name `.stdout()` and every
  test would still pass. The new test pins `write_usage`'s flush, not the caller's choice of
  descriptor, and pinning the descriptor means redirecting the process's standard error, which the
  test runner also owns — so it stayed out of this round, where the verdict turned on the three items
  the feedback named.
- `src/cli/inspect.zig:183` `try out.flush(); // the whole report is buffered until here` is pinned
  only by the `real-model-inspect` gate (round 2 measured that deleting it makes `app inspect` print
  0 bytes). That gate does not run where the model is absent, so on such a machine this flush would be
  a free survivor. A `File.Writer` test for the whole report, like the two added here, is the obvious
  close; the feedback did not ask for it and it prints to standard output, which is the descriptor
  `--listen=-` uses, so the report would have to be captured rather than run end to end.
- `tmp_subdirectory`, `fixture_shard_name` and `build_shard` now exist twice, in `src/cli/inspect.zig`
  and `src/cli/dequantize.zig`, identically. A shared helper would need a non-test file under `src/`
  that both import, which is worse than the duplicate; the feedback called this "not worth a cycle".
</content>
