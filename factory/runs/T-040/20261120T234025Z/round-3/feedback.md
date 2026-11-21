VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
`ZIG_GLOBAL_CACHE_DIR`/`ZIG_LOCAL_CACHE_DIR`: the clean tree runs `All 213 tests passed` at exit 0,
and `app inspect` on the real model prints 898 bytes that `diff` calls identical to
`fitness/holistic/inspect.expected`. Round 2's three named items are fixed by the tests it
prescribed, and every one of them I re-killed by hand in that copy.

## 1. Plan conformance

`plan.md` is a draft stub at every revision: `sed -n 1,34p` gives the §1 goal line and `- draft`
under §2–§9 plus `{"tests": 0}`. It names no test, file or literal, so conformance is judged
against `task.md`, as round 2's item 4 instructed — and this round's report says so plainly
("plan.md is a draft stub…", and its numbers are pasted: `round-3/fitness.json` says
`mutants_generated 27, mutants_planted 26, mutants_killed 26, mutants_invalid 1, mutants_survived 0,
mutants_equivalent 0`, exactly what the report quotes). Item 4 is answered.

`task.md` acceptance, checked myself:

- `run(io, gpa, argv: []const []const u8) !u8` exists at `src/cli/run.zig:61`; `main` is six lines
  (`src/main.zig:15-20`) plus its test block; the commands are `src/cli/run.zig`,
  `src/cli/inspect.zig`, `src/cli/dequantize.zig`, and `src/cli.zig` anchors the area's tests.
- `src/cli/run.zig:123` calls `run` with `&.{}` (no entries at all), `&.{"app"}` (name only) and an
  unknown command, and expects 2 from each. Deleting the status (`return exit_status_usage` →
  `return 0`) fails that test: `expected 2, found 0`.
- The real-model gate: byte-identical to `inspect.expected` (898 bytes, measured on a build from the
  scratch copy).
- The `main.zig:70` mutant is killed where it now lives: deleting `if (argv.len == 0) argv` at
  `src/cli/run.zig:64` panics the test (`start index 1 is larger than end index 0`).

Nothing beyond the task's scope is in the diff: five files, all `src/`.

## 2. Round 2's items

1. `src/cli/run.zig:83` — now pinned by `src/cli/run.zig:161`. I deleted the flush: the new test
   fails `expected 110, found 0`, `212 passed; 1 failed`, `zig build test` exit 1. The clean
   built binary answers usage as 110 bytes on **stderr**, 0 on stdout, exit 2.
2. `src/cli/dequantize.zig:62` — pinned by `src/cli/dequantize.zig:278`. Deleted: `expected 16,
   found 0`, exit 1.
3. `src/cli/inspect.zig:163` — pinned by `src/cli/inspect.zig:254`. Deleted: `1 tests leaked
   memory`, artifact exit 134. I also checked the comment's claim that the *tensor* is what makes
   this observable: `gguf/file.zig:93,101` allocate `[]Entry`/`[]TensorInfo` sized by the header,
   and a `alloc(T, 0)` takes no allocation, so a shard with no tensors and no entries leaks nothing.
   Removing `add_tensor` from `build_shard` fails the test too (`gguf/builder.zig:241` precondition
   panics), so the fixture cannot silently become tensor-free.
4. Report drift — answered (above).

## 3. Mutants I planted this session (11 product, 1 fixture; 0 silent survivors)

Killed by a test: the three flushes/`defer close` above; `argv.len == 0` guard deleted (panic);
`.path`/`.name` swapped in the `Request` at `src/cli/run.zig:113` (1 FAIL, the pointer-identity
assert); `defer gguf_model.close` deleted in `print_row` (`leaked` 2); the `arguments[1].len == 0`
guard deleted at `src/cli/run.zig:101`; the `arguments[2].len == 0` guard at `src/cli/run.zig:108`;
usage status 2 → 0. Killed by a gate, not a test: `src/cli/inspect.zig:183` `try out.flush()`
deleted leaves `All 213 tests passed` but `app inspect` on the real model prints **0 bytes**, so
`real-model-inspect` (a gate, and `inspect_real_ok` is 1 here) fails it. Fixture plant: deleting
`add_tensor` in `build_shard` fails the new inspect test.

The tool's own run stands (`round-3/fitness.json`: 26 planted, 26 killed, 0 survived, 0 equivalent),
and `tests/equivalent_mutants.jsonl` gains no entry in this change, so there is no equivalence claim
for me to judge.

One correction to the report's Concerns: `src/cli/run.zig:70` `.stderr()` → `.stdout()` is **not** a
silent survivor. In the scratch copy the plant made `zig build test` hang past 400 s — the usage
bytes land on the `--listen=-` channel the test runner owns — so the `tests` gate fails it. It costs
a hung build rather than passing, which is not a clean pin, but the gap the report describes is
smaller than stated.

## 4. Style and gaming

`zig fmt` clean, no line over 100 columns in the new files, longest function 48 lines, no history
references or task ids in the new lines (`grep -nE 'T-[0-9]{3}|mutant|evaluator|review'` over
`src/cli/*.zig src/main.zig` returns only "other way round" and `roundtrip.zig`). The new tests
assert read-back bytes and allocator leaks, not restatements of guards; the length asserts
(`110`, `16`, `144`) pin the fixture against an independent source (a file the OS wrote, the bytes
`builder.finish` produced), which is what T-007/T-031's rule asks for. Nothing is split to dodge a
length limit, and the three added declarations are behaviour tests, not anchors.

## Nits (non-blocking)

- `src/cli/inspect.zig:188-190` and `src/cli/dequantize.zig:66-67` both say a test-level negative
  that their own file disproves. `dequantize.zig:67` says "no test of this file reads a model file",
  but `src/cli/dequantize.zig:225-262` writes a whole one-shard GGUF with `gguf/builder.zig` to a
  `tmpDir` and has `print_row` map, parse and bound it; `inspect.zig:190` says "No test of this
  file reads a model" one line after saying the command-level call "opens a whole one-shard model
  that `gguf/builder.zig` wrote into a temporary directory". A reader who trusts either sentence
  believes the file's fixtures are all in memory and misses the one test that reaches `open`. Fix
  both copies in one edit to what is true: no test of these files opens one of the **real** model
  files under `models/`; each has one command-level test that opens a shard this repository built.

## Notes (not queued)

- `build_shard`, `fixture_tensor_name`, `fixture_row_elements`, `fixture_shard_name` and
  `tmp_subdirectory` are now identical in `src/cli/inspect.zig:232-251` and
  `src/cli/dequantize.zig:104-124`. Sharing them needs a non-test module under `src/` that both
  import; the duplicate is the lazier correct choice, as round 2 judged.
- `src/cli/inspect.zig` still puts `pub fn inspect` (line 161) below its six private functions,
  against "put the important things near the top of a file"; ordering only, already noted in round 2.
- The report's claim that `src/cli/inspect.zig:183`'s flush is pinned only by a gate that is absent
  where the model is missing is right, and it is a gate that runs on this host every round
  (`inspect_real_ok 1`); closing it needs a report-level `File.Writer` test, and `inspect` hardcodes
  `.stdout()`, so that would mean changing the command's signature — the task fixed the front end's
  shape, so not now.
- `allocation-failure-tests` improved 2 → 1 this change; the remaining untested allocating file is
  outside this diff (`src/gguf/`), and the metric is `no_increase`.
