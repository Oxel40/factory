# Lessons

Maintained by the retro agent and read by every agent. Each lesson is a rule and its reason.
Hard limit of 150 lines: merge and prune rather than only appending.

## All roles

- Zig 0.17 is not the Zig most training data shows. When unsure of a std API, grep the
  standard library source (`zig env` prints `lib_dir`). Guessed signatures cost whole rounds.
  Confirmed 0.17 gotchas: array repeat `**` is gone (use `@splat`); `@typeInfo` tags are
  lowercase (`.int`); `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice: `raw[0..N]`);
  at container scope write `comptime { assert(x); }`, not `comptime assert(x);`.

## Planner

## Implementer

## Evaluator
