PLAN

## 1. Goal

Add `src/gguf/cursor.zig`: a bounds-checked, little-endian byte cursor (`Cursor = struct { bytes:
[]const u8, position: u64 }`) that every later GGUF parser reads through. A read either succeeds
and advances `position`, or returns an error and leaves `position` exactly where it was.

## 2. Assumptions

- **The invariant extends to every error, not only `error.Truncated`**: `error.InvalidBool` and
  `error.StringTooLong` also leave `position` unchanged. The task states the rule for `Truncated`;
  applying it to all errors is what makes the parsers in T-002..T-007 able to fail without
  unwinding. One test pins it for the two non-`Truncated` errors.
- A named error set `pub const Error = error{ Truncated, InvalidBool, StringTooLong };` is used
  for every method's return type (the task names the errors, not the set).
- No `init` function and no field defaults: callers write
  `Cursor{ .bytes = &bytes, .position = 0 }`, exactly the struct in the task text.
- Helpers stay private (`limit`, `available`, `view`, `advance`, `read_int`); only the 13 methods
  named in the task plus `Error` and `string_length_max` are `pub`.
- **Verified against Zig 0.17 by building this sketch** (see §8): `**` (array repeat) no longer
  parses — use `@splat`; `@typeInfo(T)` fields are lowercase (`.int`, not `.Int`); at container
  scope `comptime assert(x);` is a parse error, write `comptime { assert(x); }` and use `//`, not
  `///`, inside the block; `std.mem.readInt`/`writeInt` take a **fixed-size array pointer**
  (`*const [N]u8`), obtained from a slice with a comptime range `raw[0..N]`.
- Integer reads use `std.mem.readInt(T, ..., .little)` directly for signed types too; floats are
  read as the same-width integer and `@bitCast` (little-endian is explicit, no host-endianness
  assumptions).
- No allocation anywhere in the cursor, and no `usize` token in the file (advisory metric
  `usize_count` is 0 today; `@intCast` into a `u64`-annotated binding keeps it 0).

## 3. Files

- `src/gguf/cursor.zig` (new, ~340 lines incl. tests): the cursor, its private helpers, its
  constants and its tests (tests live in the file they test, per the repo's one-concern-per-file
  layout).
- `src/main.zig` (modify): append one line after the existing test, so Zig compiles the new file's
  tests: `test { _ = @import("gguf/cursor.zig"); }`
- Nothing else changes. `build.zig`/`build.zig.zon` untouched (the exe's root module already
  reaches `src/gguf/` through the import above).

## 4. Design

Module scope:

```zig
pub const Error = error{ Truncated, InvalidBool, StringTooLong };

/// Longest string `read_string` accepts. Units: bytes.
pub const string_length_max: u64 = 1 << 20; // 1048576

comptime {
    // `read_string` sums 8 + length; this bound makes that sum impossible to overflow.
    assert(string_length_max < std.math.maxInt(u64) - 8);
}
```

`Cursor` fields exactly as the task states: `bytes: []const u8`, `position: u64`.

**Invariant (holds at all times, asserted on every code path):** `position <= bytes.len`.

Private helpers (all leaf, all bounded, no loops):

```zig
fn limit(self: *const Cursor) u64;                  // bytes.len widened to u64 (3 lines, no assert)
fn available(self: *const Cursor) u64;              // bytes.len - position; 2 asserts
fn view(self: *const Cursor, count: u64) Error![]const u8;  // bytes at position, NO advance; 2 asserts
fn advance(self: *Cursor, count: u64) void;         // position += count; 2 asserts
fn read_int(self: *Cursor, comptime T: type) Error!T;       // T is a sized int type; 2 asserts
```

- `view` is the **only** bounds check for a read: `if (count > self.available()) return
  error.Truncated;`. It never advances, so a failed check has nothing to undo — that is the
  mechanism behind the position-preserving rule, not a cleanup step.
- `available` computes `length - self.position` (never `position + count` compared to `length`),
  so no u64 addition can overflow.
- `read_int`: `view(@sizeOf(T))` → `advance(@sizeOf(T))` →
  `std.mem.readInt(T, raw[0..@sizeOf(T)], .little)`.
- The ten integer/float readers are one-line delegations (`lines=3`, excluded from assertion
  density), e.g. `pub fn read_u32(self: *Cursor) Error!u32 { return self.read_int(u32); }`,
  `pub fn read_f32(self: *Cursor) Error!f32 { return @bitCast(try self.read_int(u32)); }`.

Public methods, exact signatures:

```zig
pub fn read_u8(self: *Cursor) Error!u8;    pub fn read_i8(self: *Cursor) Error!i8;
pub fn read_u16(self: *Cursor) Error!u16;  pub fn read_i16(self: *Cursor) Error!i16;
pub fn read_u32(self: *Cursor) Error!u32;  pub fn read_i32(self: *Cursor) Error!i32;
pub fn read_u64(self: *Cursor) Error!u64;  pub fn read_i64(self: *Cursor) Error!i64;
pub fn read_f32(self: *Cursor) Error!f32;  pub fn read_f64(self: *Cursor) Error!f64;
pub fn read_bool(self: *Cursor) Error!bool;
pub fn read_string(self: *Cursor) Error![]const u8;
pub fn skip(self: *Cursor, count: u64) Error!void;
```

`read_bool` — validate **before** advancing, so both error paths are structurally position-safe:

```zig
pub fn read_bool(self: *Cursor) Error!bool {
    const before: u64 = self.position;
    const raw = try self.view(1);
    assert(raw.len == 1);
    const byte: u8 = raw[0];
    if (byte > 1) return error.InvalidBool; // Nothing has advanced, so the cursor is intact.
    self.advance(1);
    assert(self.position == before + 1);
    return byte == 1;
}
```

`read_string` — order matters; state it exactly: (1) `view(8)` for the length prefix (Truncated, no
advance), (2) decode `length: u64` little-endian, (3) reject `length > string_length_max` **before**
any sum (so `length == maxInt(u64)` cannot overflow), (4) `total: u64 = 8 + length` (provably safe,
comptime assert above), (5) one bounds check `if (total > self.available()) return
error.Truncated` (nothing advanced yet), (6) `advance(total)`, (7) slice `bytes[before + 8 ..
before + total]` — a slice into `bytes`, no copy. `length == 0` gives an empty slice and advances 8.

```zig
pub fn read_string(self: *Cursor) Error![]const u8 {
    const before: u64 = self.position;
    const head = try self.view(8);
    assert(head.len == 8); // The length prefix is eight bytes, whatever the string is.
    const length: u64 = std.mem.readInt(u64, head[0..8], .little);
    if (length > string_length_max) return error.StringTooLong; // Checked before adding.
    const total: u64 = 8 + length; // Safe: length <= string_length_max, asserted at comptime.
    if (total > self.available()) return error.Truncated; // Still nothing advanced to undo.
    self.advance(total);
    const value = self.bytes[before + 8 .. before + total];
    assert(value.len == length); // Postcondition: exactly `length` bytes, no copy.
    assert(value.ptr == head.ptr + 8); // The body follows its prefix, in the caller's buffer.
    assert(self.position == before + total);
    return value;
}
```

`skip` — no advance on a short buffer:

```zig
pub fn skip(self: *Cursor, count: u64) Error!void {
    const before: u64 = self.position;
    const left: u64 = self.available();
    if (count > left) return error.Truncated; // Short buffer: `position` stays put.
    self.advance(count);
    assert(self.position == before + count); // Postcondition: exactly `count` bytes skipped.
    assert(self.available() == left - count); // Paired: what is left after the skip.
}
```

Assertions (≥2 in every counted function; each is a precondition, postcondition or the invariant,
never a tautology): `available` (invariant before, `left <= length` after), `view` (`slice.len ==
count`; `position + count <= limit` paired), `advance` (count fits, invariant after moving),
`read_int` (`comptime assert(@typeInfo(T) == .int)`; `raw.len == @sizeOf(T)`), `read_bool`
(`raw.len == 1`; `position == before + 1`), `read_string` (`head.len == 8`; `value.len == length`;
`value.ptr == head.ptr + 8`; position postcondition), `skip` (two postconditions). Bad input is an
error, never an assert.

## 5. Template

Nothing in `src/` resembles this yet (`src/main.zig` is only `main` plus one test). The code in §4
is the sketch; it is **a verbatim compile-and-test-verified implementation** from a scratch copy of
this repo under `$TMPDIR/proto` (all 12 tests passed, all fitness gates green — numbers in §8).
Copy it as written, including comments. Style to copy from `fitness/analyzer/src/main.zig`: file doc
comment first, `const assert = std.debug.assert;`, doc comments on every function, one trailing
`test "..."` block per behaviour at the bottom.

## 6. Steps

1. `mkdir src/gguf`; create `src/gguf/cursor.zig` with the doc comment, `Error`,
   `string_length_max`, and the container-scope `comptime { assert(...); }` from §4.
2. Add `Cursor` with the two public fields, then `limit`/`available`/`view`/`advance`/`read_int`.
3. Add the ten one-line readers, then `read_bool`, `read_string`, `skip` exactly as in §4.
4. `zig build` (compiles, no warnings). Expect `zig fmt` to expand the one-line readers; run
   `zig fmt src` and keep every line ≤ 98 columns (the gate is 100; this sketch maxes at 98).
5. Add the ten test blocks of §7 in the order listed, bottom of the file.
6. Append `test { _ = @import("gguf/cursor.zig"); }` to `src/main.zig`.
7. `zig build test --summary all` → 12/12 pass. Then `zig fmt src && fitness/run.sh .
   "$TMPDIR/fit"` → all gates pass.

## 7. Tests

All ten in `src/gguf/cursor.zig`, using `std.testing`. Every truncation/error test also asserts
`cursor.position` afterwards — that is the point of the file.

1. `test "mixed reads advance through known offsets"` — one 57-byte buffer, one read of every
   type in sequence. Assert each value **and** `cursor.position` after it. Byte layout with
   offsets (copy verbatim; the arithmetic is already done):

   | offset | bytes | read | expected | position after |
   |---|---|---|---|---|
   | 0 | `0x2a` | `read_u8` | 42 | 1 |
   | 1 | `0x01 0x02` | `read_u16` | 0x0201 | 3 |
   | 3 | `0x01 0x00 0x00 0x80` | `read_u32` | 0x8000_0001 | 7 |
   | 7 | `0x01..0x08` ascending | `read_u64` | 0x0807_0605_0403_0201 | 15 |
   | 15 | `0xff` | `read_i8` | -1 | 16 |
   | 16 | `0xff 0xff` | `read_i16` | -1 | 18 |
   | 18 | `0x00 0x00 0x00 0x80` | `read_i32` | -2_147_483_648 | 22 |
   | 22 | `0xff` ×8 | `read_i64` | -1 | 30 |
   | 30 | `0x00 0x00 0xc0 0x3f` | `read_f32` | 1.5 | 34 |
   | 34 | `0x00` x6 then `0x04 0x40` | `read_f64` | 2.5 | 42 |
   | 42 | `0x01` | `read_bool` | true | 43 |
   | 43 | `0x05` then 7×`0x00` | (length prefix of the string) | — | — |
   | 51 | `'h','e','l','l','o'` | `read_string` | `"hello"` (`expectEqualStrings`) | 56 |
   | 56 | `0x00` | `read_bool` | false | 57 |

   Add `comptime assert(bytes.len == 57);` so a typo in the table fails at compile time.
2. `test "multi-byte reads are little-endian"` — buffer
   `{ 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf1 }`: `read_u16` = 0x3412, `read_u32` =
   0x7856_3412, `read_u64` = 0xf1de_bc9a_7856_3412 (reset `cursor.position = 0` between them).
   Second buffer `{ 0xff, 0x80, 0xff, 0xff, 0xff, 0x80 }`: `read_i16` = -32_513 (0x80ff),
   `read_i32` = -2_130_706_433 (0x80ff_ffff).
3. `test "every width truncates one byte early and leaves position unchanged"` — fill
   `var buffer: [8]u8` with `for (&buffer, 0..) |*byte, index| byte.* = @truncate(index + 1);`.
   Then four positions: `bytes = buffer[0..0]` → `read_u8`, `read_i8`, `read_bool`, `skip(1)` all
   `error.Truncated`; `buffer[0..1]` → `read_u16`, `read_i16`, `skip(2)`; `buffer[0..3]` →
   `read_u32`, `read_i32`, `read_f32`; `buffer[0..7]` → `read_u64`, `read_i64`, `read_f64`,
   `read_string`. After each group assert `cursor.position == 0`. Finally the mid-buffer case:
   `{ .bytes = buffer[0..5], .position = 3 }` → `read_u64` is `error.Truncated` and position is
   still 3.
4. `test "read_bool accepts 0 and 1"` — `{ 0, 1 }` → false then true, positions 1 and 2; a third
   `read_bool` is `error.Truncated` with position still 2.
5. `test "read_bool rejects every other byte"` — `for ([_]u8{ 2, 3, 127, 128, 255 }) |byte|` over
   `{ byte, 0x2a }`: `error.InvalidBool` **and `position == 0`** (the position rule beyond
   `Truncated`).
6. `test "empty string"` — `const bytes: [8]u8 = @splat(0);` → `value.len == 0`,
   `cursor.position == 8`. (Do not write `[_]u8{0} ** 8`; `**` does not parse in Zig 0.17.)
7. `test "string of exactly string_length_max is returned without copying"` — allocate
   `8 + string_length_max` with `std.testing.allocator` (`defer free`),
   `std.mem.writeInt(u64, buffer[0..8], string_length_max, .little)`,
   `@memset(buffer[8..], 0xab)`. Assert `value.len == string_length_max`,
   `value[0] == 0xab`, `value[value.len - 1] == 0xab`, `cursor.position == 8 +
   string_length_max`, and no copy: `@intFromPtr(value.ptr) == @intFromPtr(buffer.ptr) + 8`.
8. `test "string longer than string_length_max is rejected before any advance"` — in a 16-byte
   buffer write length `string_length_max + 1` → `error.StringTooLong`, `position == 0`; then write
   length `std.math.maxInt(u64)` → `error.StringTooLong` (not `Truncated`, not a wrapped small
   read), `position == 0`. This pins the check-before-the-sum ordering.
9. `test "string truncated in its payload leaves position at the start of the read"` — 12-byte
   buffer, length prefix 10 (payload only 4 bytes) → `error.Truncated`, `position == 0`. Then
   rewrite the prefix to 4 and read **with the same cursor** → succeeds, `value.len == 4`,
   `position == 12` (works only because the failed read left position at 0).
10. `test "skip advances and refuses to run past the end"` — 8-byte buffer (`@splat(1)`):
    `skip(0)` → position 0; `skip(3)` → 3; `skip(5)` → 8 (exactly to the end); `skip(1)` →
    `error.Truncated`, position 8; then set `position = 4` and `skip(5)` → `error.Truncated`,
    position 4.

Negative space covered: every width one byte short, truncation mid-buffer, empty buffer, invalid
bool values, over-limit string length, `maxInt(u64)` length, string truncated in its payload,
skip past the end.

## 8. Fitness risks

Measured, not estimated: this plan's sketch was built and run in `$TMPDIR/proto` (copy of the repo
with `src/gguf/cursor.zig` and the `src/main.zig` import line) via `fitness/run.sh`.

- `assertion-density` (gate ≥ 2.0): the real risk. A naive cursor lands on exactly 2.0 or below
  (e.g. one assert in `skip`, none in `read_string`). The sketch is at **2.25** (18 asserts over 8
  functions of ≥5 lines). Keep the asserts §4 lists; do not add tautologies to pad.
- `function-length` (≤ 70): measured 15 (`read_string`). No risk.
- `line-length` (≤ 100) and `format`: risk is comment width. Keep comments so no line exceeds 98
  columns, and run `zig fmt src` before `fitness/run.sh` (it rewrites the one-line readers).
- `tests-never-shrink` (`no_decrease`): 10 new test blocks + the import hook raise 1 → 12. Never
  delete a test.
- `explicit-int-sizes` (`usize_count`, advisory, currently 0): keep it 0 — never write the token
  `usize`; widen with `const length: u64 = @intCast(self.bytes.len);` (target inferred from the
  annotation; `@intCast` inside a comparison does not infer and needs `@as`).
- `no-recursion`: the private `read_int` is called by wrappers; nothing calls itself. Measured 0.
- `build`/`tests`: the new file's tests only compile if `src/main.zig` imports it (step 6);
  forgetting that makes the new tests silently absent.
- Downstream: `Error`, `string_length_max` and the position-preserving rule are what T-002 (header)
  and T-003 (metadata) build on; keep those names exactly.

```fitness-prediction
{"fn_lines_max": 15, "line_length_max": 98, "assert_density": 2.25, "tests": 12, "loc": 341, "usize_count": 0, "recursive_fns": 0, "parse_errors": 0}
```

## 9. Out of scope

- No header parsing, no `Cursor.init`, no `remaining()`/`is_empty()`/seek/back helpers, no
  `CursorRef`, no generic `Cursor(buffer_size)` type, no allocator, no logging.
- Do not touch `src/main.zig`'s `main`, `build.zig`, `build.zig.zon`, `fitness/`, `docs/`, or
  `BACKLOG.md`. Only the single `test { _ = @import(...); }` line may change in `src/main.zig`.
- No tests that read the real model files, and no `tests/golden/` files — this task's tests are
  all in-memory byte arrays.
- No big-endian support, no unaligned/fast path, no SIMD, no benchmarks (`bench/` stays absent).
- Do not add error fields, stack traces, or `@panic` for bad input: corrupt input returns an error.
