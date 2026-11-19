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
  call's arguments named locals (all four tasks so far sat at exactly 98).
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

- Every claim the plan makes needs an input that distinguishes it — in a test name, a test comment,
  or §Design prose that says one guard runs *before* another. "Refused *before* the count is read"
  needs a buffer that stops after the element id, so the other guard errors differently
  (`NestedArray`, not `Truncated`). "Elements are not validated" needs data a validating
  implementation would reject (`@splat(0)` passes either way). Two guards on one input need an input
  that trips **both** and expects the first guard's error: T-004's `row_bytes` tests fed only
  block-aligned over-limit counts ("so alignment cannot be the reason", said the plan), so the
  mutant moving `TooManyElements` below the alignment check passed all 42 tests; one added case,
  `row_bytes(.q4_k, row_elements_max + 1)` → `TooManyElements`, kills it (verified in a scratch
  copy). An input crafted so only one guard can fire proves the guard exists, never its position.
  Otherwise the claim is decoration, the mutant survives, and the plan's kill claim is wrong.
- Nothing the plan declares may be inert: a constant no code reads (`array_header_size_bytes`) is
  dead code the implementer dutifully copies, exactly like an assert that cannot fire. Check the
  constants table against the §4 code below it: T-004 listed `tensor_type_id_max` as read by "a
  `from_u32` postcondition" its `from_u32` does not contain, leaving `assert(tensor_type_id_max ==
  42)` — a constant compared to its own value, unfireable — as the only reader. The implementer
  repaired it by pairing the limit with something independent
  (`@backingInt(TensorType.q2_0) == tensor_type_id_max`); the plan should have written that.

## Implementer

## Evaluator
