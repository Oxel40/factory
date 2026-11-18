## Summary

Implemented `src/gguf/cursor.zig` exactly as plan §4 specifies: `pub const Cursor = struct { bytes:
[]const u8, position: u64 }` with the 13 named methods (`read_u8`/`u16`/`u32`/`u64`,
`read_i8`/`i16`/`i32`/`i64`, `read_f32`/`f64`, `read_bool`, `read_string`, `skip`), the named error
set `Error = error{ Truncated, InvalidBool, StringTooLong }`, and
`string_length_max: u64 = 1 << 20` plus the container-scope `comptime { assert(...) }` that makes
`8 + length` unoverflowable.

Private leaf helpers only: `limit`, `available`, `view`, `advance`, `read_int`. `view` is the single
bounds check and never advances, so every error path (including `InvalidBool` and `StringTooLong`)
is structurally position-safe; `available` computes `length - position` rather than
`position + count`, so no u64 addition overflows. `read_string` checks the length against
`string_length_max` *before* any sum, then does one bounds check, then advances and returns a slice
into the caller's buffer (no copy). Little-endian throughout via `std.mem.readInt(..., .little)` and
`@bitCast` for the floats.

The ten tests of plan §7 are at the bottom of the file, and `src/main.zig` got only the single
`test { _ = @import("gguf/cursor.zig"); }` line so their test declarations are compiled and
counted. `zig build test --summary all` reports 12/12 passing.

## Files changed

- `src/gguf/cursor.zig` (new, 355 lines): the cursor, its private helpers, its limits, its tests.
- `src/main.zig` (+4 lines): the `test { _ = @import("gguf/cursor.zig"); }` hook and a blank line.
- Nothing else. `build.zig`, `build.zig.zon`, `tests/`, `bench/` untouched (`git status` shows only
  `src/main.zig` modified and `src/gguf/` added).

## Deviations from the plan

- Test 3's mid-buffer case is `{ .bytes = &buffer, .position = 3 }` over the 8-byte buffer instead
  of `{ .bytes = buffer[0..5], .position = 3 }`. Both leave `available() == 5` against a `read_u64`
  of 8, so the same `error.Truncated` and the same position assertion are exercised; the shorter
  form avoids a second slice expression. Same coverage.
- One comment moved: in `view`, `// Bad input: an error, not an assert.` sat at 100 columns, so the
  wording ("Short input is an error, and nothing has advanced yet to undo.") went on the line above
  the `if` to keep every line ≤ 98 columns as plan §6 step 4 asks. No behaviour change.
- Measured metrics differ slightly from the §8 prediction, in the good direction:
  `assert_density` 2.375 (predicted 2.25 — the plan's own count of 18 asserts over 8 functions
  omitted one assert and included `main.zig`'s `main`), `loc` 380 for the whole tree (predicted 341; `cursor.zig` alone is 355 after `zig fmt` expanded the
one-line readers).
  `fn_lines_max` 15, `line_length_max` 98, `tests` 12, `usize_count` 0, `recursive_fns` 0,
  `parse_errors` 0 all match.

## Fitness

All gates pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, exit 0):

| function | metric | value | threshold | result |
|---|---|---|---|---|
| build | build_ok | 1 | == 1 | pass |
| tests | test_ok | 1 | == 1 | pass |
| format | fmt_ok | 1 | == 1 | pass |
| function-length | fn_lines_max | 15 | <= 70 | pass |
| line-length | line_length_max | 98 | <= 100 | pass |
| assertion-density | assert_density | 2.375 | >= 2.0 | pass |
| no-recursion | recursive_fns | 0 | <= 0 | pass |
| zero-dependencies | dependencies | 0 | <= 0 | pass |
| parse-errors | parse_errors | 0 | <= 0 | pass |
| tests-never-shrink | tests | 12 | no_decrease | pass |
| explicit-int-sizes | usize_count | 0 | no_increase | pass (advisory) |
| todo-markers | todo_count | 0 | no_increase | pass (advisory) |
| size | loc | 380 | track | pass (advisory) |

`zig build`, `zig build test --summary all` (12/12) and `zig fmt src build.zig` were run; the
`fitness/run.sh` run then re-checked `zig fmt --check`, `zig build` and
`zig build test --summary failures` itself.

## Concerns

- Slicing `self.bytes[self.position .. self.position + count]` relies on `u64` being `usize` on the
  target (x86_64, the one machine this runtime targets). A 32-bit build would need `@intCast`. No
  `usize` token appears in the file, so the advisory metric stays at 0.
- `Cursor.position` is `u64` while `bytes.len` is `usize`; `limit()` widens the length on every call
  and asserts against it, which is the intended invariant check but does mean the bounds logic is
  wider than the slice index type. Kept as the task dictates.
- Downstream (T-002 header, T-003 metadata) depends on `Error`, `string_length_max` and the
  position-preserving rule; all three are `pub` and named exactly as the task states.
