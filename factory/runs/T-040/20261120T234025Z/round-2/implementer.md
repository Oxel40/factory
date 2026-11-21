# T-040, round 2 — implementer report

## Summary

Round 1 already moved the front end; round 2 did two things.

**1. Re-checked the plan against the tree**, because that is the whole of round 1's feedback
("`factory/runs/T-040/20261120T234025Z/round-1/feedback.md`", the only two lines):

```
VERDICT: REVISE
The evaluator failed twice; re-check the plan.
```

Every §3 file, §4 signature, §5 change, §6 step and §7 literal was re-read against the worktree and
the task base. The implementation matches the plan's *executable* content exactly — the five files,
the three entry points, and every §7 literal (the §7 test names
`no arguments, a bare program name and an unknown command each answer exit status 2`,
`the usage answer is both command lines, in full` and
`a well-formed command whose path names no file is a failure, not a usage answer` all run, and
§7's `try std.testing.expectEqualStrings(usage_text, written.items);` is at `src/cli/run.zig:106`).
Five statements in the plan are wrong; each is under *Deviations* with the command that shows it.
Nothing in the plan is left unimplemented.

**2. Closed the two coverage gaps the plan leaves open**, both in `src/cli/dequantize.zig`, the one
command the task says allocates and the one the task's checks name (`tensor data is converted and
printed`, `the library's errors for a missing tensor or row are reported as failures`):

* **Allocation-failure coverage for `write_row`** — `test "the row's allocation failing is reported
  and leaves nothing behind"`, through a new `write_row_with_allocator` helper over
  `Writer.Discarding`. `allocation-sites` counts this file as an allocating file and the tracked
  `allocation-failure-tests` gate was failing it: the run went from `alloc_untested_files 2` to
  `alloc_untested_files 1` (the remaining file is `src/gguf/model_files.zig`, off-limits).
* **A refusal through a shard this repository wrote** —
  `test "the command refuses through a shard this repository wrote, mapped and parsed whole"`,
  built by `gguf/builder.zig` (the writer `tests/golden/generate.zig` uses for `small.gguf`, which
  round 1 could not import: a `src/cli/` file may not import `tests/`), written to
  `std.testing.tmpDir`, and opened by `gguf/model_files.zig`'s `open` — real mapping and parse, no
  hand-assembled `ModelFiles`. Its two refusals answer `TensorNotFound` and `RowOutOfRange`.

The task's `main.zig:70` mutant stays killed: the mutation pass below plants 25 mutants on every
line changed since the task base and reports `mutants_survived 0`.

## Files changed

Round 2 changed one file:

```
 src/cli/dequantize.zig | 101 +++++++++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 101 insertions(+)
```

added: two test-only imports (`../gguf/builder.zig`, `../gguf/file.zig`, both marked
`// test-only:` in the style of `src/gguf/model_files.zig:10`), the fixture constants
`fixture_tensor_name`, `fixture_row_elements`, `fixture_shard_name`, `tmp_subdirectory`, the helpers
`build_shard` and `write_row_with_allocator`, and the two tests above.

The task as a whole (base `6488504` → worktree):

```
 src/cli.zig            |  11 +
 src/cli/dequantize.zig | 288 +++++++++++++++++++++
 src/cli/inspect.zig    | 485 +++++++++++++++++++++++++++++++++++
 src/cli/run.zig        | 297 +++++++++++++++++++++
 src/main.zig           | 679 +------------------------------------------------
 5 files changed, 1094 insertions(+), 666 deletions(-)
```

`src/main.zig` is 27 lines: the file doc comment, two imports, `main` (6 lines, body 2), and the
test-import block.

## Deviations from the plan

Each is a plan statement the tree contradicts; the implementation follows the tree.

1. **§Design (`plan.md:60`) is not valid Zig.** `std.process.exit(cli_run.run(init.io, init.gpa,
   argv)?);` — a postfix `?` after a call does not parse. Compiling that shape:

   ```
   t.zig:2:40: error: expected ';' after statement
   pub fn main() !void { const x: u8 = f()?; _ = x; }
   ```

   §3's own snippet (`plan.md:74-77`) uses `try` and is what the tree has
   (`src/main.zig:19`: `std.process.exit(try cli_run.run(init.io, init.gpa, argv));`).

2. **§Design (`plan.md:50`) names functions that do not exist.** It says "`cli/run.zig` contains
   `main()`, `usage()`, `parse_inspect()`, `parse_dequantize()`, and `main()`"; §4 then declares a
   different API (`run`, `Command`, `Args`, `parse`, `Args`). The tree follows §4:

   ```
   61:pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8 {
   ```

   and `grep -n "parse_inspect|parse_dequantize|usage()" src/cli/run.zig` returns nothing. (The
   §6 checks for `pub fn print_row` and `pub fn write_row` pass:
   `src/cli/inspect.zig:43`, `src/cli/inspect.zig:123`, `src/cli/dequantize.zig:37`,
   `src/cli/dequantize.zig:53`.)

3. **§Design (`plan.md:53-54`) asserts a tautology: `assert(@as(usize, 40) <=
   gguf_model.file_count_max);` with `file_count_max == 40`.** It cannot fire, and it is one of the
   four shapes the `no-vacuous-asserts` gate fails mechanically (a constant compared with the sum of
   the constants that define it). It is not implemented. `open` already refuses a count outside
   `1..file_count_max` with `error.TooManyShards`, tested in `src/gguf/model_files.zig`. The gate:
   `| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |`.

4. **§3's line counts for `main.zig` are wrong: "main is 4 lines, 11 total."** `main` is 6 lines
   including its comment (`src/main.zig:15-20`), and the file is 27 lines because §6 step 3's
   test-import block is 5 of them ("Until T-052 lands, areas without a root file are still
   referenced from `src/main.zig`", `AGENTS.md`). The line-count gate is `function-length` and it
   passes at 48 max.

5. **§5.2 says "`main.zig` keeps the `test` block that references the areas"; it does, unchanged**,
   but the plan's earlier claim that "`main.zig` currently contains only the CLI logic" is false at
   the task base — the base file also holds `test { _ = @import("gguf.zig"); … }`. Kept as-is; it is
   what makes every `src/cli/` test reachable.

Not a deviation but worth the evaluator's attention: the plan's §5 change 1 (`close` the mapping
when registration fails) is implemented with `mapped.destroy(io) catch {}`
(`src/gguf/model_files.zig:490-493`), not `close(&mapped, io)`. Round 1 found that `close` would
double-unmap: `destroy` was already reached by the `errdefer` at `:483`, so `close` fails with
`NotMapped` and the FD leaks (measured: `close -> error.NotMapped` and `open -> ok` instead of
`open -> error.TooManyShards` for a 41-shard model). The test that pins it,
`test "a model file too many refuses, unmaps, and closes the descriptors it opened"`
(`src/gguf/model_files.zig:520-548`), still returns `TooManyShards` and asserts every opened
descriptor is closed again.

## Feedback addressed

Round 1's feedback is one instruction — re-check the plan — and one verdict, REVISE, with no
reviewer checklist (`round-1/verdict.md` holds only `VERDICT: REVISE` and `All 42 mutants killed
(24 planted + 18 hand-planting experiments); no claims.`). What I could not re-check from the
feedback alone:

* **The plan's own arithmetic.** Its §6 `Check:` lines are prose in backticks, not commands, so they
  are checked by reading, and five of their statements are wrong (above).
* **Whether §5 change 1 was reachable at all.** Re-derived: the 41-shard fixture at
  `src/gguf/model_files.zig:520-548` reaches the registration failure (`split.count 41` is read
  before the file list is read, and `register_shard` fails on `TooManyShards` at `:485`), and the
  failure path is asserted at descriptor level.
* **Whether the task's own checks are covered.** Two were thin: the allocation path (`write_row`)
  and any execution of the moved code on a real parsed model. Both are covered now, and the
  `find_tensor` operand swap is demonstrably killed by the new end-to-end test — hand-planting
  `find_tensor(&model, request.name)` → `request.path` in a scratch copy of the tree:

  ```
  42:    const tensor: Tensor = gguf_model.find_tensor(&model, request.path) orelse
  MUTANT_TEST_EXIT=1
  12:       expected error.RowOutOfRange, found error.TensorNotFound
  ```

  that failure comes from the new test alone; no test before this round reached `find_tensor` with
  a mapped model.

The §7 tests, the §6 step order and the "run the commands in §6" instruction were already satisfied
in round 1 and re-verified now (`zig fmt --check src build.zig` clean; `zig build && zig build test`
exit 0 — see Fitness).

## Fitness

`zig build`, `zig build test`, `zig fmt src build.zig` all clean. Note that `zig build test` prints
`failed command: … --listen=-` because these tests write usage lines to stderr; its exit status is
0, and `tests` counts 227.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — **all gates pass**; the rows that moved:

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| tests-never-shrink | tests | 227 | no_decrease | 215 | yes | pass |
| assertion-density | assert_density | 2.1015625 | >= 2 | 2.1707317073170733 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 1 | no_increase | 2 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| real-model-command | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| size | loc | 11898 | track | 11466 | no | pass |

Every other gate (`build`, `tests`, `format`, `no-recursion`, `bounded-loops`, `handled-errors`,
`zero-dependencies`, `parse-errors`, `explicit-int-sizes`, `layering`, `no-import-cycles`,
`listed-areas`, `no-history-comments`, `todo-markers`, `fuzz-tests-never-shrink`, `fuzz`,
`mutation-runs`, `no-surviving-mutants`) reads `pass` with `0`/`1` as the manifest asks.
`assert_density` fell from 2.171 to 2.102 because the two new tests add functions; the gate is 2.0
fixed and it still clears.

Then the mutation pass, run exactly once as instructed:

```
FITNESS_MUTATION_BASE=648850487fb4e837b9203ca266d6ed582ad2355f /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
```

```
### Mutation: 25 of 25 mutants killed (lines changed since `648850487fb4`)

1 did not compile and count for nothing; 21 s.

No mutant survived.
```

`mutants_generated 25`, `mutants_planted 24`, `mutants_killed 24`, `mutants_survived 0`,
`mutants_equivalent 0`, `mutation_score 1`, `mutation_ok 1`. Nothing is claimed in
`tests/equivalent_mutants.jsonl` — it still holds round 1's four entries only, none added here.

## Concerns

* **The success path of `print_row` is not pinned at the level the task moved it.** It writes to the
  process's own standard output, and `zig build test` runs the test artifact with `--listen=-` over
  that same descriptor: a test that lets a command print does not fail the run, it hangs it. I
  measured this — with such a test in place, `zig build test` hit 120 s and 300 s timeouts with an
  empty log (fresh `ZIG_LOCAL_CACHE_DIR` both times), while the same test binary run directly passed
  `All 210 tests passed.` So the new end-to-end test drives the two refusals only, and the printed
  row stays pinned one call below through a captured writer (`write_row`'s tests) plus the holistic
  `inspect` golden. That is why `print_row`'s `defer gguf_model.close(&model, io)` is not tested
  either — deleting it would not be seen. If the harness ever gives tests a private stdout, the
  success case is the first thing to add.
* **The plan's §6 has no runnable checks.** Every `Check:` is backticked prose; a re-check of this
  plan can only be by reading, which is how the five wrong statements above survived.
* **`gguf/builder.zig` is now imported from a runtime file's tests** (`src/cli/dequantize.zig`), as
  `src/gguf/model_files.zig` already does, marked `// test-only:`. It is inside the layering rules
  (`cli` → `gguf`) and `no-import-cycles` reads 0, but it is a new edge in the graph: if a later task
  wants `src/cli/` free of `gguf/builder.zig`, the fixture will need to move to a shared test helper.
