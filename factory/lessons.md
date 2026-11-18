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
  call's arguments named locals (all three tasks so far sat at exactly 98).
- An assert must pin something independent. Before writing one, name the edit to the lines above it
  that would make it fire; if you cannot name one, delete it. Two shapes slip through: restating a
  local (`const n = 4 + 4 + 8 + 8;` then `assert(n == 4 + 4 + 8 + 8)` — write `assert(n == 24)`;
  `const bytes = buf[a..b];` then `assert(bytes.len == b - a)` and `assert(bytes.ptr ==
  buf.ptr + a)`),
  and restating a guard a few lines above (`if (count > max) return error.TooLong;` …
  `assert(count <= max);`). Round-trips that re-decode with the primitives they just encoded check
  the std pair, not your layout; assert the literal bytes (`target[0] == 'G'`). Plans author these
  into §Design and the implementer copies them verbatim, so fix them in the plan.

## Planner

- A test comment makes a claim; the input must distinguish it. "Refused *before* the count is read"
  needs a buffer that stops after the element id, so the other guard would have errored differently
  (`NestedArray`, not `Truncated`). "Elements are not validated" needs data a validating
  implementation would reject (`@splat(0)` passes either way). Otherwise the claim is decoration,
  the mutant survives, and the plan's kill claim is wrong.
- Nothing the plan declares may be inert: a constant no code reads (`array_header_size_bytes`) is
  dead code the implementer dutifully copies, exactly like an assert that cannot fire.

## Implementer

## Evaluator
