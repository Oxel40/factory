# Lessons

Maintained by the retro agent and read by every agent. Each lesson is a rule and its reason.
Hard limit of 150 lines: merge and prune rather than only appending.

## All roles

- Zig 0.17 is not the Zig most training data shows. When unsure of a std API, grep the
  standard library source (`zig env` prints `lib_dir`). Guessed signatures cost whole rounds.
  Confirmed 0.17 gotchas: array repeat `**` is gone (use `@splat`); `@typeInfo` tags are
  lowercase (`.int`); `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice: `raw[0..N]`);
  at container scope write `comptime { assert(x); }`, not `comptime assert(x);`. `zig fmt` never
  wraps long calls or trailing comments: keep every line ≤ 98 columns by hand and give a long
  call's arguments named locals (both tasks sat at exactly 98).
- An assert must pin something independent. `const n = 4 + 4 + 8 + 8; assert(n == 4 + 4 + 8 + 8);`
  restates the definition and pins nothing — write `assert(n == 24)`. A round-trip check that
  re-decodes with the same primitives it just encoded checks the std pair, not your layout; assert
  the literal bytes (`target[0] == 'G'`). Plans author these asserts into templates and the
  implementer copies them verbatim.

## Planner

## Implementer

## Evaluator
