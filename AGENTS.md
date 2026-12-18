# AGENTS.md

Context for every agent working in this repository: the factory's own agents (pi) and Claude
Code sessions used to steer it.

## What this repository is

A **software factory**: an autonomous loop that takes the top task from `BACKLOG.md`, plans it,
implements it, evaluates it against **fitness functions** and TigerStyle, revises for at most 5
rounds, merges on approval, and then runs a **retro** that improves the factory itself. The
product it builds is a Zig program in `src/`.

```
BACKLOG.md            prioritized tasks (file order is priority); humans own order and text
src/ tests/ bench/    the product (Zig 0.17, TigerStyle)
docs/TIGER_STYLE.md   the style contract
fitness/              fitness functions: manifest.json (thresholds), run.sh, analyzer/
fitness/history.jsonl product fitness after every merged task (temporal fitness functions)
factory/              the orchestrator (bash), agent prompts, lessons, run journals, metrics
factory/runs/<task>/  per-attempt journals: task, plan, rounds, fitness, verdicts, retro
factory/questions/    the factory's questions to the humans; answered under "## Answer"
factory/proposals/    retro proposals that need a human decision
factory/metrics.jsonl the factory's own fitness: rounds, outcomes, durations, models
```

## Commands

```sh
zig build                          # build the product
zig build test                     # run all tests
zig build run                      # run the product
zig fmt src build.zig              # format
fitness/run.sh . /tmp/fitness      # evaluate every fitness function; prints a table
```

In a read-only sandbox (the evaluator), `zig build` cannot write `zig-out/` in the tree.
Install elsewhere: `zig build run --prefix "$TMPDIR/zig-out" -- <args>`.

## Zig 0.17 notes

Zig 0.17 differs a lot from the Zig in most training data. When unsure, read the standard
library source: `zig env` prints `std_dir`; grep there for `pub fn <name>`.

- **Entry point:** `pub fn main(init: std.process.Init) !void`. `init.io` is the I/O interface,
  `init.gpa` a general-purpose allocator, `init.arena` a process-lifetime arena,
  `init.minimal.args.toSlice(arena)` the arguments.
- **I/O goes through `std.Io`:** files are `std.Io.File` and directories `std.Io.Dir`, and
  their functions take `io`, e.g. `std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(n))`.
- **Writers are buffered interfaces.** You must flush:
  ```zig
  var buffer: [4096]u8 = undefined;
  var stdout: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
  try stdout.interface.print("{d}\n", .{value});
  try stdout.interface.flush();
  ```
- **Containers are unmanaged:** `var list: std.ArrayList(u32) = .empty;` and every call takes
  the allocator: `try list.append(gpa, 1); list.deinit(gpa);`.
- `std.mem.find` is the new name of `std.mem.indexOf` (the old name is an alias).
- **Build API:** `b.addExecutable(.{ .name = ..., .root_module = b.createModule(.{ ... }) })`.
  See `build.zig`.
- **Tests of a new file only run if the file is referenced.** Zig compiles only what is
  reachable, so add each new file to the test block of its area's root file, next to the area's
  directory: `src/quant.zig` for `src/quant/`, `src/gguf.zig` for `src/gguf/`. A new area gets a
  root file, and `src/main.zig` references only the area roots. The `registered-files` gate
  checks both, and `referenced-files` fails any Zig file no `build.zig` root reaches: a scratch
  probe belongs in `$TMPDIR`, not in the tree.
- **A file belongs to one module.** Rooting it in a second module is a compile error (`file exists
  in modules 'a' and 'b'`), so a helper shared by test modules under `tests/` is reached by a
  relative `@import`. Its `test` blocks then run in every test binary that imports it, while the
  `tests` metric counts them once (`tests/golden/sample.zig`).
- **Allocation failure and fuzzing:** a product file that allocates needs a test that runs it
  under `std.testing.checkAllAllocationFailures`. Fuzz tests use `std.testing.fuzz` and run in
  the `zig build fuzz` step, whose test artifact needs `.use_llvm = true` (the self-hosted
  backend emits no fuzzing coverage). Zig's exit status does not report a fuzzer's find; the
  log does.
- **Memory-mapped files:** `std.Io.File.MemoryMap.create(io, file, options)`; see
  `std/Io/File/MemoryMap.zig`.

## The product: an LLM runtime

We are building a runtime for one model on one machine. **Read `docs/ROADMAP.md` first:** it
covers the model's architecture, the milestones, and how testing works under resource limits.
`docs/GGUF.md` describes the model file format, with exact type sizes.

- **The model files** (read-only, 83.6 GB, never copy them):
  `/home/erik/Documents/gits/Strata/data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf`
- **Reference implementations** to read and port from (MIT, never a build dependency):
  Strata at `/home/erik/Documents/gits/Strata/source`, and its ggml (llama.cpp's, frozen) at
  `/home/erik/Documents/gits/Strata/source/engine/third_party/strata-ggml/ggml/src` (`gguf.cpp`,
  `ggml-quants.c`, `ggml-cpu/`). This model's own rules are llama.cpp's `qwen4exp` graph, the
  source the M3 and M4 references were captured from, at
  `/home/erik/.local/share/factory/reference/strata-llama/src` (`models/qwen4exp.cpp`,
  `llama-kv-cache.cpp`, `llama-graph.cpp`; its `README.md` says where it came from). Strata's tree
  no longer holds it, and other llama.cpp checkouts on this host are other revisions, whose line
  numbers differ. When you port code, cite the source file and function once, in its doc
  comment, and never a line number (`docs/TIGER_STYLE.md`).
- **Tests never read the real model.** They build small synthetic inputs in memory, or use
  golden files under `tests/golden/`. Only CLI commands and holistic runs touch the real files.
- Layout: one directory per area under `src/` (`gguf/`, `tokenizer/`, `quant/`, `ops/`,
  `model/`), one concern per file. Areas are layered, lowest first: `gguf`, `tokenizer`,
  `quant`, `ops`, `model`, `cli`, `main`. A file imports only its own area and the areas
  below it, and never `tests/` (the `layering` gate). A new area is placed by the humans; ask
  instead of guessing.

## Rules for every agent

- Follow `docs/TIGER_STYLE.md`. The fitness functions in `fitness/manifest.json` must pass.
- Stay inside the paths your role's contract allows (the builder's include its `plan.md`, which it
  keeps true while it builds). The orchestrator reverts anything else.
- Write your one result file last, then stop.
- You are stopped when your session has been idle for 15 minutes: no command returned and no reply
  ended. Give any command that may run long a `timeout` of its own of at most 840 s (one above the
  idle limit kills the session before the command returns), and never start one that waits
  for input.
- Your session has 10 GB of memory. A command that exceeds it is killed with status 137 (`Killed`)
  and your session goes on. The model files are 83.6 GB: read their headers with the product's
  parser (`zig build run --prefix "$TMPDIR/zig-out" -- inspect`), not with one you write.
