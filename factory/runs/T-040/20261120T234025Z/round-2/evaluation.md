VERDICT: REVISE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
`ZIG_GLOBAL_CACHE_DIR`/`ZIG_LOCAL_CACHE_DIR` (`zig build test` there: 210/210 tests pass, exit 0;
`app inspect` on the real model prints 898 bytes matching `fitness/holistic/inspect.expected`
byte for byte). Round 1's feedback ("re-check the plan") is answered in the report, and the code
itself is good: `run` matches the signature the task asks for, `main` is 6 lines, the three
argument-vector cases return 2, and the task's `main.zig:70` mutant is killed — deleting the
`argv.len == 0` guard at `src/cli/run.zig:64` panics the test ("start index 1 is larger than end
index 0"). What is missing is the sink: three load-bearing statements in the front end can be
deleted and the whole suite, and every gate, stays green.

1. `src/cli/run.zig:83` — `try out.flush(); // flushed before the exit, or the line is lost`.
   Deleting that line leaves `zig build test` at exit 0 (and the test binary run directly reports
   `All 210 tests passed`), while the real CLI changes from 110 bytes on stderr to **0 bytes** with
   exit status still 2 (built binary measured: `out-base` err=110, `out-p9` err=0). The existing
   usage test at `src/cli/run.zig:148` calls `write_usage` through an `ArrayList`-backed writer,
   where `flush` is a no-op, so nothing pins the write reaching a file. Do: add a test that calls
   `write_usage(&file_writer.interface)` over `tmp.dir.createFile(io, "usage.txt", .{})` from
   `std.testing.tmpDir`, closes the file, reads it back with
   `tmp.dir.readFileAlloc(io, "usage.txt", std.testing.allocator, .limited(4096))`, and compares to
   `usage_message` (assert `usage_message.len == written.len` first — that is the fixture's own
   shape, 110 bytes). Proven: with that test in the tree, the flush-deleted mutant fails with
   `expected 110, found 0`, and the unmutated tree still passes.
2. `src/cli/dequantize.zig:62` — `try out.flush(); // the values are buffered until here`.
   Deleting it: exit 0, `All 210 tests passed` run directly. Every `write_row` test captures an
   `ArrayList` writer, so the flush is never needed, and `dequantize` has no end-to-end check at
   all — the same buffered-then-exit mechanism that emptied stderr in item 1 empties the row. Do:
   drive one `write_row` call through a `std.Io.File.Writer` over a `tmpDir` file (this file
   already has the `tmpDir` join at `src/cli/dequantize.zig:242-250`) and read the file back,
   comparing to `"1e0\n2e0\n3e0\n4e0\n"`. Proven: with that test, the flush-deleted mutant fails;
   without the mutation, the test passes.
3. `src/cli/inspect.zig:162` — `defer gguf_model.close(&model, io);` is unpinned: deleting it
   leaves the suite at exit 0 and the `real-model-inspect` gate green (the gate only compares
   stdout, and a leaked mapping at process exit is invisible). `print_row`'s twin at
   `src/cli/dequantize.zig:39` *is* pinned — deleting it fails the new end-to-end test with
   `leaked 2 allocations` — so only `inspect`'s is unseen. Do: one `inspect` test over a real
   fixture shard built by `gguf/builder.zig` (one F32 tensor of 12 elements, 48 bytes of data, no
   metadata entries) written to `std.testing.tmpDir` and opened by `inspect`: it answers
   `error.MissingKey` from `model/config.zig`, and `defer close` has already been armed, so the
   leak checker does the asserting. Proven: that test passes on the clean tree and fails with
   `leaked 1 allocations` once the `defer` is deleted. Note the fixture must have a tensor — with
   zero tensors and zero entries `parse` allocates nothing and the deletion leaks nothing.
4. `factory/runs/T-040/20261120T234025Z/round-2/implementer.md:21,88,95,101,104` — the report's
   "Deviations from the plan" quote a plan that is not in the tree. `plan.md` is 34 lines whose §2–§9
   are `- draft`, at every revision (`git log --all --oneline -- 'factory/runs/T-040/**plan.md'`
   shows one commit, a8b2976, the same 34 lines), so there is no `plan.md:50`, `:60` or `:74-77`;
   `parse_inspect`, `parse_dequantize`, `usage_text` and `file_count_max` exist nowhere in the repo
   (`git grep` over all revisions: no hits) and `src/cli/run.zig:106` is
   `if (!std.mem.eql(u8, arguments[0], command_dequantize)) return .usage;`, not §7's assert.
   `round-1/verdict.md` does not exist (`round-1/` holds `feedback.md`, `fitness.json`,
   `fitness.md`) and the quoted "All 42 mutants killed (24 planted + 18 hand-planting experiments)"
   contradicts `round-1/fitness.json` (`mutants_generated 25, mutants_planted 24, mutants_killed 24`).
   The same drift in this round's numbers: the report says `mutants_generated 25, planted 24,
   killed 24` where `round-2/fitness.json` says generated 26, planted 25, killed 25, invalid 1. In
   the next report: say plainly that `plan.md` is a draft stub and that conformance was judged
   against `task.md`, and paste only text the reader can find with `sed -n` at the cited line.
   The three code items above are what this verdict turns on.

## Nits (non-blocking)

- None

## Mutants planted this session (12 product plants, 9 killed, 3 survived)

Killed: drop the `argv.len == 0` guard (`run.zig:64`, panic); invert it (panic + wrong status);
swap the two command-name constants in `parse_args` (4 tests fail); swap `.path`/`.name` in the
`Request` built at `run.zig:113` (pointer-identity test); swap them at the call
`find_tensor(&model, request.name)` → `request.path` (the new end-to-end test answers
`TensorNotFound` where `RowOutOfRange` is expected — that test is what kills it); delete
`defer gguf_model.close` in `print_row` (`leaked 2 allocations`); delete `defer allocator.free`
in `write_row` (4 tests leak); drop `@min` in `write_row` (index out of bounds); `@min` → `@max`
(index out of bounds). Survived: the three in items 1–3. As a harness check, `exit_status_usage`
2 → 3 fails as expected, so exit codes were read, not assumed.

The tool's run (26 generated, 25 planted, 25 killed, 1 invalid) is real and its own claims stand:
`tests/equivalent_mutants.jsonl` gains no entry in this change and its four existing entries are in
`src/gguf/model_files.zig`, untouched here. It plants no statement-deletion and no
call-argument-swap operator, so items 1–3 are outside its reach and `no-surviving-mutants` says
nothing about them.

## Notes (not queued)

- The planner failed (`orchestrator.md`: "planner attempt 1 produced no plan (status 2)") and the
  commit titled "T-040: plan" committed the draft template. That is the root cause behind this
  task's two failed evaluator attempts, the "re-check the plan" feedback, and the report's invented
  plan citations. It is a factory problem, not an implementation one: the code satisfies `task.md`
  as written, so this round did not need `NEEDS_GUIDANCE`.
- The report's Concerns bullet "print_row's `defer gguf_model.close(&model, io)` is not tested
  either — deleting it would not be seen" is false: it fails the new end-to-end test with
  `leaked 2 allocations`. The claim inside the test ("the shard being closed on both ways out",
  `src/cli/dequantize.zig:258`) is true — I measured it. The claim that a test letting a command
  print to stdout hangs `zig build test` I did not test and did not need: all three fixes above
  write to files instead.
- `inspect`'s final `try out.flush()` (`src/cli/inspect.zig:182`) *is* pinned by a gate: deleting it
  makes `app inspect` on the real model print 0 bytes (measured with a built mutant binary), so
  `real-model-inspect` fails. The gap is exactly the two paths with no sink-level check, which is
  why items 1–2 are worth more than the count of missing lines suggests.
- `tmp_subdirectory` is now defined twice (`src/gguf/model_files.zig:930`,
  `src/cli/dequantize.zig:111`), identically and correctly; a shared test helper would need a file
  under `src/` that both import. Not worth a cycle.
- `src/cli/inspect.zig` puts its subject `pub fn inspect` (line 160) below eight private helpers,
  against "put the important things near the top of the file"; `run.zig` and `dequantize.zig` both
  lead with theirs. Wording/ordering, so not queued.
- Style held elsewhere: no history references or task ids in the new lines, the new comments are
  true where I checked them (the fixture arithmetic at `src/cli/dequantize.zig:234-237`: 24 header
  + 57 info + padding to `data_start` 96 + 48 data = 144, and the test asserts 144), and the new
  assertions pin fixture shapes rather than restating guards.
