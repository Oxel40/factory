## T-040: Give `main` a testable front
status: in-progress

`src/main.zig:70`, `if (argv.len == 0) &no_arguments else argv[1..]`, survives every
mutation: no test can reach `main`'s argument handling. Move everything after the argument
vector into `pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8`
returning the exit status, so that `main` only gathers its inputs and calls `run`.

Put `run` and the commands in `src/cli/`: `src/cli/run.zig` for `run` and the argument
parsing, and one file per command (`src/cli/inspect.zig`, `src/cli/dequantize.zig`), each with
its own tests. `src/main.zig` keeps only `main` and its test block. `main.zig` is the top hotspot
of the product (`factory/hotspots.sh report`): 10 of the last 20 tasks changed it, because it
holds the CLI and the test registry, and every new command would make that worse.

### Acceptance
- Tests call `run` with no arguments at all (an empty `argv`), with only the program name, and
  with an unknown command. Each returns exit status 2 and does not crash.
- `zig build run -- inspect <path>` on the real model still prints exactly
  `fitness/holistic/inspect.expected` (the `real-model-inspect` gate checks this).
- The `main.zig:70` mutant is killed.

