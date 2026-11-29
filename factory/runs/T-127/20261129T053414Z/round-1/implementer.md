# T-127 round 1 — implementer

## Summary

The plan's two whole-file appendices were already in the tree (`ec74b6f`), and they are the change:
`src/cli/inspect.zig` (`Request`, `inspect` + `write_report`, `type_name`, `print_entries`,
`print_entry`, `print_scalar`, `print_array`, `print_element`) and `src/cli/run.zig`
(`argument_count_inspect_metadata`, `flag_metadata`, the two comptime asserts, `[--metadata]` in the
usage line, `parse_inspect`/`parse_dequantize`). I did not rewrite them. What I checked and what I
changed is in `## Files changed`; every deviation is in `## Deviations from the plan`.

Verified against the plan before touching anything: all ten §7 test names exist in the two files
(`grep -c '^test "the dump prints one line per entry'` etc. — 9 dump/report tests in `inspect.zig`,
1 flag test in `run.zig`), §6 step 1's usage pin sits at `123` (`src/cli/run.zig:212`,
`grep -n 'u64, 110' src/cli/run.zig` prints nothing), and §7.11's two `inspect.zig` failure tests
carry `.metadata = false` and `.metadata = true`.

Real model, the acceptance paste (`app inspect <shard1> --metadata`):

```
$ wc -l plain3.txt meta3.txt
   41 plain3.txt
  291 meta3.txt
$ diff <(head -41 meta3.txt) plain3.txt      # no output, exit 0
$ diff plain3.txt fitness/holistic/inspect.expected   # no output
$ sed -n '78,79p' meta3.txt
qwen4exp.ple.ngram_size: u32 = 3
qwen4exp.ple.heads_per_ngram: u32 = 8
```

291 lines, of which the 41 the command always printed and the 250 metadata lines that follow them —
one per entry of shard 1, which is what `print_entries`'s `assert(printed == shard.entries.len)`
pins. Both PLE keys are in the dump; the first dump line is
`general.architecture: string = "qwen4exp"` and the last is
`general.tags: [string; 7] = "gguf", "gsq", "rco", "quantization", "mixed-precision", "ist-daslab", "moe"`
(line 289; the tail of the file is `split.count: u16 = 2`, `split.tensors.count: i32 = 1224`).

## Files changed

`git diff --numstat HEAD` (my edits, on top of the applied appendices):

```
67	5	src/cli/inspect.zig
6	4	src/cli/run.zig
1	0	tests/equivalent_mutants.jsonl
```

`git diff --numstat c34608067da6 -- src tests bench build.zig build.zig.zon` (the whole task):

```
532	11	src/cli/inspect.zig
93	34	src/cli/run.zig
1	0	tests/equivalent_mutants.jsonl
```

- `src/cli/inspect.zig` — one new test (§7.9's successor, see Deviation 1); a fixture-shape pin in
  `build_dump_fixture` (`expectEqual(@as(u64, 960), @as(u64, bytes.len))`); the doc comment that
  Appendix A left on the wrong declaration; one clause in the file header; the trailing blank line
  that made `zig fmt --check` refuse the file as applied.
- `src/cli/run.zig` — two comment sentences inside one existing test that `--metadata` makes false.
  No code line changed: the parse rules and §7.10's test are the fence's.
- `tests/equivalent_mutants.jsonl` — one appended claim (appended with `cat >>`, nothing rewritten).

## Deviations from the plan

1. **One test the plan does not name**, `test "every section of the report reaches the writer, in
   the report's own order"` in `src/cli/inspect.zig`. My first mutation pass planted 25 mutants and
   listed three survivors; two were statement deletes inside `write_report`:

   ```
   - `src/cli/inspect.zig:238` statement-delete: `try out.print("tensor_count = {d}\n", .{count_tensors(model)});` → `(line deleted)`
   - `src/cli/inspect.zig:242` statement-delete: `try collect_type_bytes(&totals, model);` → `(line deleted)`
   ```

   §8 says "the 8-vs-9 array pair and the per-element-type fixtures are what kill the count and
   format mutants"; they do not reach `write_report`'s own sections, because §7.9's fixture is
   reported with `tensors = &.{}` and only compared against itself. The new test hands
   `write_report` a hand-built model of three tensors of three types and two metadata entries and
   pins the report's first four lines, its last five (last config line, the three type rows in
   descending order, both dump lines) and its line count (33 = 3 counts + 25 config fields +
   3 type rows + 2 entries). Both survivors die on it; it also dies if `print_config` is dropped
   from `write_report` or printed after the table. `tests` measures 549, not §8's 548.
2. **`dump_buffer_bytes` is claimed equivalent** (third survivor,
   `limit: const dump_buffer_bytes: u64 = 8192;` → `8193`). It is capacity slack, never a bound: the
   name appears at container scope once and is read only as the size of two `shard_buffer` stack
   arrays and as `ensureTotalCapacity` hints; no comparison in the file mentions it. The fixture
   those arrays hold is 960 bytes, which is now pinned in `build_dump_fixture`. The claim is the
   appended line of `tests/equivalent_mutants.jsonl`, whose reason carries those numbers.
3. **Appendix A put `inspect`'s base doc comment above `Request`** (three lines, the first reading
   "`app inspect <path>`: open every shard, read the first shard's config, print the report." —
   a description of the command, sitting on a struct that does none of it). That line now sits on
   `inspect`, together with the flag clause; `Request` keeps its own two lines.
4. **Appendix B left two sentences the flag makes false**, both in
   `test "an empty path is usage; a flag is passed on as the path it is spelled like"`: "This CLI
   parses no flags" and "The only guard that looks at content". `parse_inspect` now reads
   `arguments[2]` for its content, so it is a second content guard and the CLI parses one flag. Both
   sentences now name that flag and its slot; the assertions are the fence's.
5. **Appendix A's file header never mentions the dump.** It lists what the report prints ("… the
   bytes of tensor data per tensor type in GiB, largest first.") with no `--metadata`; the clause
   "With `--metadata`, one line per metadata key of the first shard follows that report." is added.
6. **Appendix A as pasted ends in a blank line**, so the tree the orchestrator committed failed
   formatting: `zig fmt --check src build.zig` printed `src/cli/inspect.zig` and exited 1. `zig fmt`
   deleted that one line; it changed nothing else in the tree (`git diff --stat` at the time:
   `src/cli/inspect.zig | 1 -`).

## Feedback addressed

Round 1 — none given.

## Fitness

`zig build && zig build test` exit 0 (384 steps in the `src/` test binary; the "expected
error.TooManyExperts, found void" and "slices differ" lines in the log are the deliberate pins in
`src/model/config_validate_test.zig:531` and `src/gguf/fuzz.zig`, not failures), `zig fmt src
build.zig` clean.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"` → exit 0, `### Fitness: all gates pass`.
The rows this task moves:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.03680981595092 | >= 2 | 2.0923566878980893 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 549 | no_decrease - | 538 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.311 | <= 0.32 | 0.313 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| fuzz-coverage | fuzz_edges | 900 | track - | 823 | no | pass |
```

Mutation, the pass my prompt shows, run last on the final tree:

```
### Mutation: 24 of 25 mutants killed (lines changed since `c34608067da6`)

10 did not compile and count for nothing; 31 s.

No mutant survived.
```

(`mutants_generated 35, planted 25, killed 24, survived 0, equivalent 1, invalid 10`; the claimed
equivalent is the `dump_buffer_bytes` line in Deviation 2.)

## Concerns

- `symbols_bad` is 1 and pre-existing: `src/cli/inspect.zig:142` names `dual_hidden_size`, a
  hypothetical `Config` field in the base comment above `config_print_fields`. The gate is
  `no_increase` and the base is 1; touching that sentence is a prose change this task does not need.
- The `--metadata` output has no holistic fixture yet (§9 leaves it to the humans), so a regression
  in the real dump is caught only by the synthetic 26-entry fixture until they pin it. The plain
  report is covered by `fitness/holistic/inspect.expected`, and §7.9 pins that the flagged report
  starts with exactly those bytes.
- The round's one line no test protects is the `dump_buffer_bytes` claim in
  `tests/equivalent_mutants.jsonl`; if the evaluator rejects it, the fix is a lower literal there,
  not a test.
- `fuzz_edges` measured 900 here and 898 in an earlier run of the same tree (§8 said 895); it is a
  tracked corpus-warmth number, not a gate.
