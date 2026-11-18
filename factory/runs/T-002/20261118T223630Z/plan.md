PLAN

## 1. Goal

Add `src/gguf/header.zig`: the fixed 24-byte GGUF header (`Header` + `parse`) read through T-001's
`Cursor`, with the magic, the version and the two counts validated against named maxima.

## 2. Assumptions

- **A failed `parse` consumes nothing.** `cursor.position` is exactly where `parse` found it for
  *every* error it can return — `error.Truncated` passed through from the cursor as well as the
  four header errors. `Cursor` already guarantees this for its own errors; `parse` extends it with
  one `errdefer` (see §5) instead of a rewind per branch. Without it, truncation inside field 3
  would leave `position` at 8 and a bad magic would leave it at 24 — inconsistent with the cursor
  and a trap for T-003/T-007. This also honours T-001's evaluator nit 2 (carried forward, not
  changed in the cursor): the only value ever written to `position` here is one `parse` saved
  itself, never one read out of the file.
- The return type is a **named error set** `Error!Header` (same choice as T-001, whose task text
  also said `!Header`); T-007 needs to name it. `Header` keeps exactly the three fields the task
  lists — no `magic` field, no `size`, no methods.
- The maxima are **inclusive**: a count *equal* to the maximum is accepted, one over is rejected
  (the task says "over a limit"), and zero counts are accepted — the limits are upper bounds only.
- Checks run in file order (magic → version → tensor_count → metadata_count), so the reported
  error is the first broken field. One test pins that order.
- Tests live in `src/gguf/header.zig` (one concern per file, as in `cursor.zig`).
- **Zig 0.17 facts, measured by compiling §5** (a scratch copy at `$TMPDIR/t002`, then
  `fitness/run.sh` there):
  - Error-set union is `||`, **not** `++`. `gguf_cursor.Error ++ error{ B }` fails with
    `expected indexable; found 'type'`; `gguf_cursor.Error || error{ B }` compiles.
  - `errdefer { … }` (block form, multiple statements) compiles and runs on every error return.
  - `std.testing.expectError(error.X, parse(&cursor))` compiles with a non-void payload: 0.17's
    `expectError` prints the payload with `{any}`. No workaround needed.
  - `std.mem.writeInt`/`readInt` still take `*const [N]u8`; slice ranges `target[0..4]` of a `[]u8`
    work, and `std.mem.readInt(u32, "GGUF"[0..4], .little)` is callable at comptime.
  - At container scope: `comptime { assert(x); }` (not `comptime assert(x);`), `//` comments inside.
  - No `**` array repeat anywhere; `zig fmt` does **not** wrap long trailing comments, so the
    implementer must keep every line ≤ 98 columns by hand.
  - Zero `usize` tokens: compare against `@as(u64, …)` / `header_size_bytes` (already `u64`), never
    `@as(usize, …)`.

## 3. Files

- `src/gguf/header.zig` (new, ~256 lines incl. tests): `Error`, the five public constants,
  `Header`, `parse`, the test helper `write_header`, and 8 tests.
- `src/main.zig` (modify, +4 lines): append a second import test so Zig compiles the new file's
  tests:
  ```zig
  test {
      _ = @import("gguf/header.zig");
  }
  ```
- Nothing else. `build.zig` / `build.zig.zon` untouched (the exe's root module already reaches
  `src/gguf/`).

## 4. Design

Field layout, explicit (`docs/GGUF.md`, "Layout"), everything little-endian; units: bytes.

| offset | size | field | read by |
|---|---|---|---|
| 0 | 4 | magic `0x46554747` = `'G','G','U','F'` | `read_u32` |
| 4 | 4 | version `3` | `read_u32` |
| 8 | 8 | `tensor_count` | `read_u64` |
| 16 | 8 | `metadata_count` | `read_u64` |
| **24** | | `header_size_bytes = 4 + 4 + 8 + 8` | |

Module scope:

```zig
pub const Error = gguf_cursor.Error || error{
    InvalidMagic, UnsupportedVersion, TooManyTensors, TooManyMetadata,
};
pub const magic_gguf: u32 = 0x46554747;
pub const version_supported: u32 = 3;
pub const header_size_bytes: u64 = 4 + 4 + 8 + 8; // 24
pub const tensor_count_max: u64 = 4096;   // our model: 1223 in shard 1, 1 in shard 2
pub const metadata_count_max: u64 = 1024; // our model: 67 in shard 1, 3 in shard 2
```

Comptime assertions (container scope; not counted by the density metric, but required):

```zig
comptime {
    assert(magic_gguf == std.mem.readInt(u32, "GGUF"[0..4], .little)); // spells "GGUF", LE
    assert(header_size_bytes == 4 + 4 + 8 + 8);                        // the fields parse reads
    assert(tensor_count_max > 1223);                                   // covers docs/GGUF.md
    assert(metadata_count_max > 67);
}
```

Types and signatures (exact):

```zig
pub const Header = struct { version: u32, tensor_count: u64, metadata_count: u64 };
pub fn parse(cursor: *Cursor) Error!Header;                 // 32 lines, 5 asserts
fn write_header(                                            // test helper, 15 lines, 2 asserts
    target: []u8, magic: u32, version: u32,
    tensor_count: u64, metadata_count: u64,
) void;
```

Invariants and assertions:

- **Postcondition (the invariant that matters downstream):** a returned `Header` satisfies
  `version == version_supported`, `tensor_count <= tensor_count_max`,
  `metadata_count <= metadata_count_max`. That is what lets T-003 and T-005 loop over the counts
  without re-checking — the reason the limits live here at all.
- **Precondition:** `cursor` holds the cursor's own invariant (`position <= bytes.len`).
- `parse` asserts 5 times: (1) `cursor.position >= before` inside `errdefer` — the rewind cannot
  underflow because the cursor only moves forward; (2) `cursor.position == before +
  header_size_bytes` after the four reads; (3-5) the three postconditions on the `Header` about to
  be returned. Paired and split, never `assert(a and b)`.
- Corrupt input (`Truncated`, `InvalidMagic`, `UnsupportedVersion`, `TooManyTensors`,
  `TooManyMetadata`) is an **error**, never an assertion. `write_header`'s asserts are programmer
  errors (buffer too small), not input validation.
- No allocation, no loops, no recursion in the production code of `header.zig`.
- The import alias is `gguf_cursor` (`const Cursor = gguf_cursor.Cursor;`): naming it `cursor`
  would be shadowed by `parse`'s parameter of the same name.

## 5. Template

Structure to copy: `src/gguf/cursor.zig` — file doc comment, `pub const Error`, `pub const` limits
with units last, a `comptime { assert … }` block, one public type, private helpers, tests in the
same file with `comptime` length asserts.

**Verified sketch — this exact code compiled, passed its tests and passed every gate on the
scratch tree. Copy it verbatim**; only the tests are left to lay out from §7.

```zig
//! The fixed 24-byte GGUF header: the first thing every GGUF reader parses (`docs/GGUF.md`,
//! "Layout").
//!
//! The header holds nothing but a version and two counts, and those two counts are the only
//! thing that bounds the loops in T-003 (metadata entries) and T-005 (tensor infos). That is why
//! both are checked here against named maxima instead of being trusted: a corrupt count must
//! stop the parse before it becomes an unbounded loop.
//!
//! `parse` is all-or-nothing, like the cursor it reads through: on every error, its own
//! validation errors included, `cursor.position` is exactly where `parse` found it.

const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const Cursor = gguf_cursor.Cursor;

/// Every way `parse` can fail: the cursor's failures (notably `error.Truncated`) plus the
/// header's own. Corrupt input is an error, never an assertion.
pub const Error = gguf_cursor.Error || error{
    InvalidMagic,
    UnsupportedVersion,
    TooManyTensors,
    TooManyMetadata,
};

/// The four bytes "GGUF" as a little-endian `u32`, the value `docs/GGUF.md` states.
pub const magic_gguf: u32 = 0x46554747;

/// The only GGUF version this runtime reads. Version 1 and 2 files are refused outright.
pub const version_supported: u32 = 3;

/// Length of the fixed header. Units: bytes.
pub const header_size_bytes: u64 = 4 + 4 + 8 + 8;

/// Most tensors one shard may declare. Our model has 1,223 in shard 1 and 1 in shard 2.
pub const tensor_count_max: u64 = 4096;

/// Most metadata entries one shard may declare. Our model has 67 in shard 1 and 3 in shard 2.
pub const metadata_count_max: u64 = 1024;

comptime {
    // The constant really is the bytes "GGUF" read little-endian, not a mistyped number.
    assert(magic_gguf == std.mem.readInt(u32, "GGUF"[0..4], .little));
    // The size is the sum of the fields `parse` reads: magic, version, two u64 counts.
    assert(header_size_bytes == 4 + 4 + 8 + 8);
    // The limits have to cover the model this runtime is built for (docs/GGUF.md).
    assert(tensor_count_max > 1223);
    assert(metadata_count_max > 67);
}

/// A parsed and validated header. `version` is always `version_supported`; the two counts are
/// always within their maxima, which is what lets callers loop over them safely.
pub const Header = struct {
    version: u32,
    tensor_count: u64,
    metadata_count: u64,
};

/// Reads the 24-byte header at `cursor.position` and validates it. The fields are checked in the
/// order the file holds them, so the reported error is the first broken field, not an arbitrary
/// one.
pub fn parse(cursor: *Cursor) Error!Header {
    const before: u64 = cursor.position;
    // One mechanism makes the whole parse all-or-nothing, for the cursor's errors and ours alike:
    // nothing a failed parse read is left consumed, so a caller may reuse the cursor unchanged.
    errdefer {
        assert(cursor.position >= before); // The cursor moves forward only.
        cursor.position = before;
    }

    const magic = try cursor.read_u32();
    const version = try cursor.read_u32();
    const tensor_count = try cursor.read_u64();
    const metadata_count = try cursor.read_u64();
    assert(cursor.position == before + header_size_bytes); // Four fields, no more and no less.

    // Negative space: a header that is not ours is an error, and `errdefer` rewinds the cursor.
    if (magic != magic_gguf) return error.InvalidMagic;
    if (version != version_supported) return error.UnsupportedVersion;
    if (tensor_count > tensor_count_max) return error.TooManyTensors;
    if (metadata_count > metadata_count_max) return error.TooManyMetadata;

    const header: Header = .{
        .version = version,
        .tensor_count = tensor_count,
        .metadata_count = metadata_count,
    };
    // Positive space: what leaves this function is inside the bounds callers loop over.
    assert(header.version == version_supported);
    assert(header.tensor_count <= tensor_count_max);
    assert(header.metadata_count <= metadata_count_max);
    return header;
}

/// Test helper: the `header_size_bytes` header bytes for these field values, little-endian.
fn write_header(
    target: []u8,
    magic: u32,
    version: u32,
    tensor_count: u64,
    metadata_count: u64,
) void {
    assert(target.len >= header_size_bytes); // Precondition: room for a whole header.
    std.mem.writeInt(u32, target[0..4], magic, .little);
    std.mem.writeInt(u32, target[4..8], version, .little);
    std.mem.writeInt(u64, target[8..16], tensor_count, .little);
    std.mem.writeInt(u64, target[16..24], metadata_count, .little);
    // Paired: the field at offset 0 decodes back to what was just encoded.
    assert(std.mem.readInt(u32, target[0..4], .little) == magic);
}
```

## 6. Steps

1. Create `src/gguf/header.zig` with §5's code verbatim, then `zig fmt src`.
2. Add the import test to `src/main.zig` (§3). Without it the new tests never compile or run.
3. `zig build test` — expect 21 tests once §7 is done (12 existing + 8 new + the new import test).
4. Write the 8 tests of §7 one at a time, re-running `zig build test --summary all`. Byte values:
   `1223 = 0x4C7` → `0xc7, 0x04, 0, 0, 0, 0, 0, 0`; `67 = 0x43` → `0x43` then seven zeros.
5. Check lengths by hand: `awk 'length > 98 {print FILENAME":"NR": "length}' src/gguf/header.zig`
   prints nothing (zig fmt will not fix a long trailing comment).
6. `fitness/run.sh . "$TMPDIR/f"` — every gate passes and `usize_count` is still 0.
7. Stop. No other file changes.

## 7. Tests

All in `src/gguf/header.zig`; 8 new test declarations. Every failing case also asserts
`cursor.position == before` (0 unless stated) — the negative-space half of each test.

1. `test "valid header, built byte by byte, parses and consumes exactly 24 bytes"` — an explicit
   `[_]u8` literal of the 24 header bytes for the real shard-1 values (magic `'G','G','U','F'`;
   version `0x03,0,0,0`; tensor_count `0xc7,0x04,…`; metadata_count `0x43,0,…`) plus one trailing
   `0x2a`. `comptime { assert(bytes.len == header_size_bytes + 1); }`. Asserts `version == 3`,
   `tensor_count == 1223`, `metadata_count == 67`, and `position == header_size_bytes` (the 25th
   byte untouched).
2. `test "counts exactly at their maxima parse, and zero counts parse too"` —
   `tensor_count_max` / `metadata_count_max` accepted (boundary: the maximum itself is legal), then
   rewritten to `0` / `0` and accepted (there is no lower bound). Asserts the returned counts and
   `position == header_size_bytes` both times.
3. `test "wrong magic is rejected and consumes nothing"` — magics `0x00000000`, `0x47475546`
   (big-endian "GGUF", i.e. a v1 file), `0x46554746` (one bit off), `0x46554754`; each →
   `error.InvalidMagic`, position 0. In-loop `assert(magic != magic_gguf)`.
4. `test "version 2 and every other version are rejected"` — versions `0, 1, 2, 4, 255,
   maxInt(u32)`; each → `error.UnsupportedVersion`, position 0.
5. `test "tensor_count one over its maximum is rejected"` — `tensor_count_max + 1`, `1_000_000`,
   `maxInt(u64)`; each → `error.TooManyTensors`, position 0. `maxInt(u64)` is the overflow
   negative: it must be refused as itself, never wrapped into a small count.
6. `test "metadata_count one over its maximum is rejected"` — same shape on
   `metadata_count_max`, with `tensor_count` at its own maximum so only the second count can fail
   → `error.TooManyMetadata`, position 0.
7. `test "the first broken field is the one reported"` — all four fields broken →
   `error.InvalidMagic`; magic valid and the rest broken → `error.UnsupportedVersion`; magic and
   version valid, both counts over → `error.TooManyTensors`. Pins the check order.
8. `test "header truncated inside each field is rejected and consumes nothing"` — buffer lengths
   `{0, 1, 3}` cut inside magic, `{4, 7}` inside version, `{8, 15}` inside tensor_count,
   `{16, 23}` inside metadata_count; each → `error.Truncated` with position back to 0. Then the
   non-zero-start cases: in a `header_size_bytes + 6` buffer with the header at offset 6, a full
   parse succeeds and ends at position 30; with one byte shaved off the end
   (`padded[0 .. padded.len - 1]`) it fails `error.Truncated` with position back to **6**, not 0 —
   that is what the `errdefer` rewind buys.

## 8. Fitness risks

- **`line-length` (gate, ≤ 100)** — the real risk: `zig fmt` wraps calls but never comments, and
  several planned lines sit at 96-98 columns. Keep trailing comments short and put a long
  explanation on its own line above the statement (measured max 98 after step 5).
- **`assertion-density` (gate, ≥ 2.0)** — the helper `write_header` counts as a 15-line function
  and needs its 2 asserts (precondition + paired round-trip) or it dilutes the average; `parse`
  carries 5. Measured 2.6 tree-wide, up from 2.375.
- **`function-length` (gate, ≤ 50)** — `parse` is 32 lines; if anything grows, split validation
  into a leaf helper rather than inlining more reads.
- **`tests-never-shrink` (gate)** — 12 → 21. Do not fold cases into one test to save lines.
- **`explicit-int-sizes` (advisory, no_increase)** — keep `usize_count` at 0: `@as(u64, …)` in
  `expectEqual`, `header_size_bytes: u64` rather than an untyped comptime int, and no `usize` in
  test loops.
- **`build` / `tests` / `format` (gates)** — the two Zig 0.17 traps are `||` for the error set (not
  `++`) and the container-scope `comptime { … }` block; both are already right in §5.
- **Downstream** — T-003/T-005 lean on the returned counts being bounded; the three postcondition
  asserts are what stay true if a later task raises a limit.

Measured on the scratch tree with §5 plus the 8 tests applied (`$TMPDIR/final.json`; the analyzer
counts all of `src/`):

```fitness-prediction
{"files":3,"functions":21,"tests":21,"loc":647,"fn_lines_max":32,"line_length_max":98,"asserts":26,"assert_density":2.6,"density_functions":10,"recursive_fns":0,"usize_count":0,"todo_count":0,"parse_errors":0,"build_ok":1,"test_ok":1,"fmt_ok":1,"dependencies":0}
```

## 9. Out of scope

- Do not touch `src/gguf/cursor.zig` — not one line, including T-001's evaluator nits (those are
  T-011). Nit 2 is already honoured by the `errdefer` design here.
- Do not add fields to `Header` (`magic`, `size`, shard info) or any method to it: three fields,
  as in the task.
- No `init`, no `parse_from_bytes(bytes: []const u8)` convenience wrapper, no `validate()`, no
  metadata or tensor-info parsing (T-003, T-005), no builder (T-006), no file I/O or mmap (T-008),
  no CLI work in `main.zig` beyond the one import test.
- No allocation of any kind (no `std.testing.allocator` in these tests — 24-byte stack buffers are
  enough), no new files, and no changes to `fitness/`, `build.zig`, `build.zig.zon`, docs or
  `BACKLOG.md`.
