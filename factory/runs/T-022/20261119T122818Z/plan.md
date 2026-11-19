PLAN

# T-022 — Kill or explain every surviving mutant in M0

## 1. Goal

Add the tests that turn the 36 surviving mutants of a full-tree mutation run into killed
mutants, and write down a one-line verdict for every mutant that stays alive because it is
equivalent or unreachable from a unit test. No product behaviour changes: only test blocks, test
fixtures and test-fixture scaffolding change.

Baseline run measured **in this session** from this worktree
(`FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/mut"`, no base revision, all of
`src/`): **178 of 214 mutants killed, 13 did not compile, 36 survived, 505 s**. The 36 survivors
are numbered S1–S36 in §Tests below, in the order the report lists them.

## 2. Assumptions

- The mutation run the evaluator performs is the same command, over all of `src/`, with no base
  revision (the task says so; `fitness/mutate.sh` needs no new flag).
- "Tests only" includes the fixture scaffolding inside a file's test section
  (`build_fixture`, `parse_fixture`, `Fixture`, `write_entry_head`, …). The task's own wording
  ("or sit in test-only code") treats that code as tests, so it may be edited; nothing above the
  test section of any file changes, and no `pub` signature changes.
- A mutant that provably cannot be distinguished by any input (two guards returning the same
  error, an extra loop round that writes zero bytes) is *explained*, not tested. An input that
  distinguishes it exists → it is *killed*.
- `open`, `open_shard` and their mmap/path guards stay untested: every path to them needs a real
  file on disk and a real `std.Io` (`std.Io.Threaded`), and this repository's tests build their
  inputs in memory (`AGENTS.md`, "Tests never read the real model"). Those survivors are listed
  with a verdict, and §9 asks for a separate backlog task if the factory wants them covered.
- Zig 0.17: `std.math.maxInt(u64)`, `@splat`, `std.testing.expectEqual(@as(u64, n), …)`, and
  `comptime { assert(…); }` at container scope, as in the existing files.

## 3. Files

| File | Change |
|---|---|
| `src/gguf/header.zig` | new test: the two count limits as literal numbers, both sides inclusive |
| `src/gguf/tensor_info.zig` | new test: `byte_count`'s overflow boundary at the exact-fit factor |
| `src/gguf/file.zig` | new test: `tensor_data` on a `File` assembled by hand with an empty (and a short) data section |
| `src/gguf/model_files.zig` | new tests: `split_count` called directly on hand-built `File`s; `shard_path` with a `9` in the count field |
| `src/gguf/metadata.zig` | new test: nested array refused before the count is read; existing width test's elements become `0xff` |
| `src/model/config.zig` | new tests: signed zero accepted; two broken relations report the first; `parse_fixture` with one key dropped and with a byte map that moves. Fixture scaffolding gains one optional second replacement |
| `factory/runs/T-022/<stamp>/report.md` (implementer, not this plan) | the S-list with one line per surviving mutant |

No other file may change: not `build.zig`, not `fitness/`, not `src/` product code outside a test
section, not the model files.

## 4. Design

Everything new is a `test` block (or a change inside one), so no new product function and no new
product constant. Signatures reused exactly as they already exist:

```zig
// src/gguf/file.zig (product, unchanged)
pub fn tensor_data(file: *const File, info: *const TensorInfo) Error![]const u8
pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) Error!File
pub fn find_tensor(file: *const File, name: []const u8) ?TensorInfo

// src/gguf/model_files.zig (product, unchanged; private, callable from this file's tests)
fn split_count(file: *const File) OpenError!u16
pub fn shard_path(buffer: []u8, first: []const u8, index: u16, count: u16) Error![]const u8

// src/gguf/tensor_info.zig (product, unchanged)
pub fn byte_count(info: *const TensorInfo) Error!u64

// test helpers, unchanged unless noted
fn write_header(buffer: []u8, magic: u32, version: u32, tensor_count: u64, metadata_count: u64) void
fn write_entry_head(target: []u8, key: []const u8, type_id: u32) u64
fn write_array_head(target: []u8, element_id: u32, count: u64) void
fn build_acceptance(buffer: []u8, data: []u8) ![]const u8   // file.zig's fixture
fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File
```

### 4.1 `src/model/config.zig` scaffolding: one optional second replacement

The order of the three `validate` guards (S36) cannot be pinned with the current fixture, because
breaking two relations needs two different keys replaced. `Fixture` gains one optional pair
(kept optional so all 12 existing call sites compile untouched):

```zig
const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
};
```

In `build_fixture`'s write loop, one line after the existing replacement:

```zig
        if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
```

The two byte-map guards in `build_fixture` (line 404) and `parse_fixture` (line 419) each gain
`and fixture.replaced_key2 == null`, so they still speak only of the untouched fixture. Their
guards are what mutants S33–S35 move; §Tests (T9) adds the two fixture shapes that make a moved
guard panic, which is how those three die.

### 4.2 Byte maps the new tests depend on (measured, not hand-summed)

- `config.zig` fixture: 26 entries, infos end at **1202**, `data_start` (and the returned
  file's length) at **1216** with the default alignment 32. Any replacement whose entry changes
  size keeps the file at 1216 as long as infos end stays in `1185..1216`; it moves to **1184** or
  **1248** outside that window. `general.name`'s value is the 18-byte string
  `Qwen3.8-Flash-Next`; replacing it with `""` is −18 bytes → infos end 1184 → the file is 1184
  bytes, not 1216. (Implementer: assert these two lengths in the new tests, as written below; if
  the measured number differs from 1184, fix the test literal and note the deviation, do not
  touch the product.)
- `file.zig` acceptance fixture: `data_start == 288`, whole file 644 bytes, so `capacity` is
  356; the `blk.bias` info sits at offset 68. (Both already asserted by existing tests.)
- `metadata.zig`: an entry head for key `"k"` is **13** bytes (`assert(head == 13)` exists); an
  array value header is 4 (element id) + 8 (count) = 12 bytes, so an array entry with a *count
  field that is not there* ends at `head + 4 == 17` bytes.
- `tensor_info.zig`: `row_bytes(.q8_0, 32) == 34` (one Q8_0 block: 32 elements, 34 bytes), and
  `std.math.maxInt(u64) / 34 == 542_551_296_285_575_047`, whose exact product with 34 is
  `18_446_744_073_709_551_598 == maxInt(u64) - 17`. Write this as a `comptime` check in the test
  so the arithmetic is checked, not assumed:

```zig
comptime {
    // 34 bytes per Q8_0 block: the factor the guard divides by, and the product it must keep.
    assert(34 * 542_551_296_285_575_047 == std.math.maxInt(u64) - 17);
}
```

## 5. Template

- New `test "…"` blocks copy the shape of `src/gguf/file.zig:test "tensor_data hands out exactly
  the tensor's bytes"` (build fixture → parse → act → `expectEqual` on literals) and
  `src/model/config.zig:test "an integer key is accepted in every GGUF integer type"`
  (`for` over a `const cases = [_]struct{…}` table, `parse_fixture` → `from_metadata`).
- Hand-assembled-`File` tests copy `src/gguf/model_files.zig:test "find_tensor takes the earlier
  shard when two shards hold the same name"` — a `File` value assembled in the test, no `open`.
- Guard-order tests copy `src/gguf/metadata.zig:test "a nested array is rejected and consumes
  nothing"` (line 454) and `src/model/config.zig:test "a wrong architecture is UnsupportedArchitecture,
  before the missing key beside it is read"` — both build a file that trips **two** guards and
  expect the first guard's error.
- `split_count` needs no template; the closest is `src/gguf/model_files.zig:test
  "find_metadata …"`-style direct calls on a literal `File`. Use `empty_file` (already in the
  file) as the base and override `entries`.

## 6. Steps

1. `src/gguf/header.zig`: add T1 (literal limits). `zig build test`.
2. `src/gguf/tensor_info.zig`: add T2 (exact-fit factor), with the `comptime` product check of
   §4.2 at the file's existing `comptime` block or inside the test. `zig build test`.
3. `src/gguf/file.zig`: add T3 (hand-assembled `File`, capacity 0; then one byte short).
   `zig build test`.
4. `src/gguf/model_files.zig`: add T4 (`split_count` table) and T5 (count field with a `9`).
   `zig build test`.
5. `src/gguf/metadata.zig`: add T6 (nested array, truncated buffer) and change T7's fixture fill
   to `0xff`. `zig build test`.
6. `src/model/config.zig`: extend `Fixture` + `build_fixture` + the two byte-map guards (§4.1);
   add T8 (signed zeros), T9 (dropped key through `parse_fixture`, and a replacement that moves
   the byte map), T10 (two broken relations). `zig build test`.
7. `zig fmt src build.zig`; every line ≤ 98 columns (`zig fmt` does not wrap).
8. `fitness/run.sh . "$TMPDIR/f2"`; nothing in the manifest may regress
   (`assertion-density ≥ 2.0` over product functions, `fn_lines_max ≤ 44`, `line_length_max ≤
   100`, `tests-never-shrink`, `no-vacuous-asserts` no increase over the merged baseline).
9. Re-run the tool the evaluator uses, from the branch:
   `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh . "$TMPDIR/m2"` (no base revision). Expect
   the survivors of §Tests' S-list to be gone; the ones marked *explain* stay.
10. Write `report.md`: one line per still-surviving mutant (`file:line operator — why`), copying
    the wording of the Explain column in §Tests.

## 7. Tests

S-numbers are the survivors of the baseline run, in the report's order:
S1 `builder.zig:259`; S2 `file.zig:162`; S3 `file.zig:209 boundary`; S4 `file.zig:211 boundary`;
S5 `file.zig:140 guard-swap`; S6 `file.zig:209 guard-delete`; S7 `header.zig:37 limit`;
S8 `header.zig:40 limit`; S9 `model_files.zig:166 boundary`; S10 `model_files.zig:246 boolean`;
S11–S12 `model_files.zig:254 boolean ×2`; S13 `model_files.zig:255 boolean`;
S14 `model_files.zig:272 negate`; S15 `:274 boundary`; S16 `:275 boundary`; S17 `:288 boundary`;
S18–S19 `:299 arithmetic/operand`; S20–S21 `:301 arithmetic/operand`; S22 `:146 guard-swap`;
S23 `:272 guard-delete`; S24 `:274 guard-delete`; S25 `:275 guard-delete`; S26 `:274 guard-swap`;
S27 `:288 guard-delete`; S28 `:65 limit`; S29 `tensor_info.zig:171 boundary`;
S30 `tensor_info.zig:130 guard-swap`; S31 `main.zig:230 negate`; S32 `config.zig:201 boundary`;
S33–S35 `config.zig:419 negate/logic/negate`; S36 `config.zig:226 guard-swap`.

### T1 `src/gguf/header.zig` — "the two count limits are the literals 4096 and 1024"

`write_header(&buffer, magic_gguf, version_supported, tensor_count, metadata_count)` then
`parse` from a fresh `Cursor`. Four cases, all with literal numbers (never `*_max + 1`, which
moves with the constant — that is exactly why S7/S8 survived):

| tensor_count | metadata_count | expected |
|---|---|---|
| 4096 | 1024 | parses; `header.tensor_count == 4096`, `header.metadata_count == 1024` |
| 4097 | 1024 | `error.TooManyTensors` |
| 4096 | 1025 | `error.TooManyMetadata` |
| 1024 | 4096 | `error.TooManyMetadata` — the tensor field is legal at 4096 but the *entry* limit is 1024, so the two limits cannot be swapped |

Kills **S7** (limit 4096→4097: the 4097 case parses, the expectation fails), **S8** (same for
1025), and any operand mutant that compares a count against the other field's limit.

### T2 `src/gguf/tensor_info.zig` — "byte_count accepts the factor that fills a u64 exactly"

Hand-built `TensorInfo` (no parse), `.tensor_type = .q8_0`, `.dimensions = .{ 32, F, 1, 1 }`,
`.dimension_count = 4`, `.offset = 0`:

- `F = 542_551_296_285_575_047` (= `maxInt(u64) / 34`): `try std.testing.expectEqual(@as(u64,
  18_446_744_073_709_551_598), try byte_count(&fits));`. The guard is `bytes >
  maxInt(u64) / factor`, i.e. `34 > 34` is false, so the product is accepted. The `>=` mutant
  refuses it → **S29** dies here. This is the only shape that separates `>` from `>=` on that
  line: the two sides must be equal, which needs `maxInt(u64) % factor < factor`.
- `F + 1 = 542_551_296_285_575_048`: `try std.testing.expectError(error.Overflow,
  byte_count(&over));` — the partner of the boundary; without it, a mutant that simply removed
  the guard would still return a wrapped number instead of an error.
- `comptime { assert(34 * 542_551_296_285_575_047 == std.math.maxInt(u64) - 17); }` pins the
  arithmetic that makes the first case an *exact fit* rather than an arbitrary number.

### T3 `src/gguf/file.zig` — "tensor_data re-checks a File assembled by hand whose data section is empty or missing"

Build the acceptance fixture, `parse` it, then hand-assemble two `File`s from the same bytes by
copying the parsed one and shortening `bytes` (this is the case the file's own doc comment
promises: "a caller can assemble one by hand"):

```zig
    const bias: TensorInfo = find_tensor(&file, "blk.bias") orelse
        return error.TestUnexpectedResult; // the fixture holds this tensor

    // Capacity zero: the bytes stop exactly where the data section starts. A tensor of zero
    // elements at offset 0 is inside it, exactly on the boundary of both guards, which is the
    // only place `>` and `>=` on those two lines answer differently.
    var empty: File = file;
    empty.bytes = bytes[0..file.data_start]; // 288 bytes: every header, no data at all
    const zero: TensorInfo = .{
        .name = "zero", .dimensions = .{ 0, 1, 1, 1 }, .dimension_count = 1,
        .tensor_type = .q8_0, .offset = 0,
    };
    try std.testing.expectEqual(@as(u64, 288), empty.bytes.len); // fixture shape, literal
    try std.testing.expectEqual(@as(u64, 0), try gguf_tensor_info.byte_count(&zero));
    const slice: []const u8 = try tensor_data(&empty, &zero);
    try std.testing.expectEqual(@as(u64, 0), slice.len); // accepted, and empty

    // The last header byte gone: `data_start` (288) now points past the end (287), so `capacity`
    // = length - data_start would underflow if the guard that refuses it were not there.
    var broken: File = file;
    broken.bytes = bytes[0 .. file.data_start - 1];
    try std.testing.expectError(error.TensorOutOfBounds, tensor_data(&broken, &bias));
```

Kills **S3** (`data_start >= length` refuses the first case), **S4** (`offset >= capacity` refuses
it; here `offset == capacity == 0`), and **S6** (guard deleted → `length - data_start` underflows
→ "integer overflow" panic → the test fails). The `288` literal is pinned independently of the
slice expression, so neither `expectEqual` restates the assignment above it.

### T4 `src/gguf/model_files.zig` — "split_count reads the declared shard count and bounds it"

`split_count` is private and pure; a test in this file can call it. Base every case on
`empty_file` (already defined in the file) plus one hand-written metadata entry, so no file I/O:

| `split.count` value | expected |
|---|---|
| absent (`entries = &.{}`) | `1` — an unsplit model |
| `uint16 = 1` | `1` — the lower boundary is **inside** the limit; the `count <= 1` mutant refuses it (**S15**) |
| `uint16 = 8` (`shard_count_max`) | `8` — the upper boundary is inside; the `count >= shard_count_max` mutant refuses it (**S16**) |
| `uint16 = 0` | `error.InvalidSplitCount` — with the guard deleted (**S24**) `split_count` returns 0 and the expectation fails |
| `uint16 = 9` | `error.TooManyShards` — one past 8; kills **S25** (guard deleted → returns 9) and pins **S16**'s operand against `shard_count_max`, not against `shard_count_max - 1` |
| `uint32 = 2` | `error.InvalidSplitCount` — a count decoded wider than `u16` is refused, never truncated. Kills **S14** (negated tag guard: a real `uint16` case would then fail) and **S23** (guard deleted → an illegal union field read, which either panics or returns a count the test does not expect) |

Build the entry with `gguf_builder` if that is what `file.entries` needs, otherwise assemble the
`File` with `entries = &.{.key = key_split_count, .value = .{ .uint16 = 1 }}` — use whatever the
existing `File`/`Entry` literals in this file already do (`empty_file`, `test "find_metadata …"`).
The point is that the `Value` tag is written literally per case; do not share a `key_split_count`
constant on both sides of a fixture so a typo could agree with itself.

The guard-order mutant **S26** (`count > shard_count_max` before `count < 1`) is **explained**:
`count < 1` and `count > 8` cannot both hold of the same `u16`, so no input distinguishes the
order. Same argument for **S22** (`index < 1` vs `index > count` in `shard_path`, both returning
`error.InvalidShardIndex` with no side effect).

### T5 `src/gguf/model_files.zig` — "the count field of a shard name only has to be digits"

```zig
    var buffer: [path_bytes_max]u8 = undefined;
    const first: []const u8 = "model-00001-of-00090.gguf";
    const path: []const u8 = try shard_path(&buffer, first, 2, 8);
    try std.testing.expectEqualStrings("model-00002-of-00090.gguf", path);
```

`shard_path` validates the count field's *shape* (five digits), never its agreement with the
`count` argument — that is a real property of the function, and it is the only input that makes
the digit loop refuse a `9`: `digit > '9'` accepts it, the mutant `digit >= '9'` refuses it.
Kills **S9**. Add the negative pair in the same test, for the operand of the same comparison:
`"model-00001-of-000:0.gguf"` and `"model-00001-of-000/0.gguf"` → `error.InvalidShardName`
(`:` is `'9' + 1`, `/` is `'0' - 1`, so a shifted operand on either side dies too).

### T6 `src/gguf/metadata.zig` — "a nested array is refused before its element count is read"

The existing test (line 454) already says this in a comment but cannot show it: its buffer
*contains* a count, so moving the guard after `read_u64` changes nothing. The distinguishing
input has no count field at all:

```zig
    var buffer: [32]u8 = undefined;
    const head: u64 = write_entry_head(&buffer, "k", 9); // an array entry
    write_array_head(buffer[head..], 9, 1); // element id 9 = array; the count follows it
    assert(head == 13);

    // Only the element type is there: 13 bytes of head plus the 4-byte element id. An
    // implementation that read the u64 count first would run out of bytes and answer
    // `Truncated`, not `NestedArray` — that is the difference this input tells.
    var cursor: Cursor = .{ .bytes = buffer[0 .. head + 4], .position = 0 };
    try std.testing.expectError(error.NestedArray, parse_entry(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position); // and it consumes nothing
```

### T7 `src/gguf/metadata.zig` — "an array of every fixed element type…": the elements become `0xff`

Change `var buffer: [64]u8 = @splat(0);` to `@splat(0xff)` in that test (line 593). The two
`write_*` calls overwrite the 25 bytes of head and array header, so only the *element* bytes stay
`0xff`. Then the bool case (id 7, width 1, three elements of `0xff`) is a bool array holding
values that are not `0` or `1`: an implementation that validated array element values — which
this parser deliberately does not — would refuse the fixture it now accepts. Pin the fixture
shape next to it:

```zig
        // The elements are 0xff on purpose: not a valid bool, so a validating element loop fails
        // this fixture instead of agreeing with it.
        try std.testing.expectEqual(@as(u8, 0xff), buffer[end - 1]);
```

(The `array_header_bytes` case named in the task already exists at `metadata.zig:420` —
`write_array_head` asserts that the id's low byte and the count's low byte are paired, which is
the byte-level check the review asked for. Leave it; mention it in the report.)

### T8 `src/model/config.zig` — "an integer key accepts zero in every signed GGUF type"

Copy the table shape of `test "an integer key is accepted in every GGUF integer type"`, replacing
`qwen4exp.context_length` (the only required integer key with no relation in `validate`) with
`.{ .int8 = 0 }`, `.{ .int16 = 0 }`, `.{ .int32 = 0 }`, `.{ .int64 = 0 }`; each must give
`from_metadata` success with `config.context_length == 0`. Zero is the boundary the `< 0` guard
lets through: the mutant `value <= 0` answers `error.OutOfRange` → **S32** dies. Keep one
negative case (`.{ .int8 = -1 }` → `error.OutOfRange`) so the guard itself stays pinned.

### T9 `src/model/config.zig` — "the fixture's byte map moves with the fixture, and the helper's guard knows it"

Two calls of `parse_fixture` that no test makes today:

```zig
test "one key dropped through parse_fixture is MissingKey, and its byte map is not the plain one" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .omitted_key = "general.name",
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.MissingKey, from_metadata(&file)); // all 26 are required
}
```

and one whose replacement moves the file out of the alignment padding:

```zig
    .replaced_key = "general.name",
    .replacement = .{ .string = "" }, // 18 bytes of value gone: infos end 1202 - 18 = 1184
```

asserting `bytes.len == 1184` for that shape (via `build_fixture`, whose own byte-map guard the
§4.1 change keeps switched off for modified fixtures). Why these two kill **S33–S35**: those
three mutants move the `if (… == null and … == null)` that decides when the helper may assert
"the plain fixture is 1216 bytes". Today every modified fixture still lands inside the padding
window (`1185..1216`), so a guard that asserts at the wrong time never fires. A dropped key and
an 18-byte shorter value both leave that window, so each of the three mutants — one fires for a
dropped key, one for a replacement, one for either — panics on one of these two tests.

### T10 `src/model/config.zig` — "two broken relations report the first one: head count before experts"

With §4.1's second replacement:

```zig
        .replaced_key = "qwen4exp.head_count_kv", .replacement = .{ .uint32 = 3 }, // 32 not tiled by 3
        .replaced_key2 = "qwen4exp.expert_count", .replacement2 = .{ .uint32 = 1 }, // used > count
```

→ `try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));`. Both
conditions in `validate`'s first two guards are true, so the mutant that runs
`TooManyExperts` first answers the other error → **S36** dies. (`head_count` is 32 in the
fixture and `expert_used_count` is its fixture value ≥ 2, so check both fixture numbers with
`expectEqual` before the error case, and pick `expert_count = 1` only if the fixture's
`expert_used_count > 1`; read the spec table at `config.zig:281` and adjust if needed.)

### Explain column — the survivors that stay, and the line for the report

| S | file:line | report line |
|---|---|---|
| S1 | `builder.zig:259` | Equivalent: with `done == count` the extra round writes `@min(zeros_chunk_bytes, count - done) = 0` bytes, `put` of an empty slice leaves `position` alone, and the postcondition assert still holds. |
| S2 | `file.zig:162` | Equivalent (the task names it): at `info.offset == capacity` the next guard is `size > 0`, and every parsed info has `size >= 1` because `parse` refuses a zero dimension — both answers are `TensorOutOfBounds`. |
| S5 | `file.zig:140` | Equivalent: `!isPowerOfTwo` and `> alignment_max` return the same `error.InvalidAlignment` with no side effect between them, so no input can tell the order. |
| S10 | `model_files.zig:246` | Unreachable from a unit test: only `open`/`open_shard` read it, and they need a real path plus a real `std.Io`; no test in this repository performs file I/O (AGENTS.md). The CLI run against the real two-shard model exercises it. |
| S11, S12, S13 | `model_files.zig:254`, `:255` | Equivalent for anything the product can observe: `protection.read/write` and `populate` are `mmap` option flags; the bytes read back through the mapping are the same either way, so no test — not even one with real files — can tell them. |
| S17, S27, S28 | `model_files.zig:288`, `:65` | Unreachable from a unit test for the same reason as S10: the path-length guard is inside `open`, whose signature needs an `std.Io`; a test would need `std.Io.Threaded` and a 4097-byte path. |
| S18, S19, S20, S21 | `model_files.zig:299`, `:301` | Unreachable from a unit test: that loop is `open` opening shards 2..N, which needs two real GGUF files on disk under the right names. Killing it belongs to a file-level integration test (§9). |
| S22 | `model_files.zig:146` | Equivalent: `index < 1` and `index > count` both return `error.InvalidShardIndex`, and no state changes between the two lines. |
| S26 | `model_files.zig:274` | Equivalent: `count < 1` and `count > shard_count_max` cannot both be true of one `u16`, so the two guards' order is unobservable (their individual cases are pinned by T4). |
| S30 | `tensor_info.zig:130` | Equivalent, and provably so: when `dimension == 0` the product guard reads `0 > element_count_max / product`, and `product <= element_count_max` is invariant there, so the division is ≥ 1 and the comparison is false; when `dimension != 0` the zero guard is false. The two conditions are disjoint. |
| S31 | `main.zig:230` | Unreachable from a test: `main(init: std.process.Init)` is the process entry point; nothing in `zig build test` can call it. The CLI run is its only caller. |

After T1–T10 the only survivors should be S1, S2, S5, S10–S13, S17–S21, S22, S26, S28, S30, S31
(16 of them), all listed above with a verdict.

## 8. Fitness risks

- **`no-vacuous-asserts` (gate, no increase over the merged baseline).** Every new check is
  written as `std.testing.expectEqual` against an *independent* literal (`288`, `1184`,
  `542_551_296_285_575_047`, `18_446_744_073_709_551_598`) or against a fixture the test itself
  built (`buffer[end - 1] == 0xff`). No `assert(x == <the constants that define x>)`, no
  restated assignment (`empty.bytes.len` is checked against the literal 288, not against
  `file.data_start`), no `comptime` twin at runtime. The one `comptime` assert added (§4.2)
  compares a product with `maxInt(u64) - 17`, which is not how either number is defined.
- **`assertion-density` (≥ 2.0, product functions only) and `fn_lines_max` (≤ 44).** No product
  function gains or loses an assert, so both are untouched; the config scaffolding change adds a
  line to `build_fixture` (a test-section helper, 40+ lines today — check `fn_lines_max` in step
  8; it is a test helper and excluded from the metric, but if the analyzer counts it, keep the
  added line count at 1).
- **`line-length-max` (≤ 100, keep ≤ 98 by hand)** and **`zig fmt`**: run `zig fmt src` then
  re-check with `awk 'length > 98'`; the new `TensorInfo` literal and the two-replacement
  fixture are the lines most at risk — give them named locals instead of long calls.
- **`tests-never-shrink` / `test-pass` / `build`**: 9 tests added, none removed; T7's change is
  inside an existing test and must keep it passing (a `0xff` payload changes no width).
- **`loc` and `files_touched`**: tests live in `src/`, so `loc` grows by roughly 150 lines across
  6 files. `loc` has no upper threshold in `manifest.json` (only the per-function and per-line
  limits), and `files_touched` is a report, not a gate.
- Mutation itself gets slower only marginally: the fixture change in `config.zig` adds one
  mutated line (the new `if (matches(spec.key, fixture.replaced_key2))`), and the two byte-map
  guards keep their three mutants — which T9 kills.

```fitness-prediction
{"tests": 227, "loc_src": 1741, "fn_lines_max": 44, "line_length_max": 98, "assert_density": 2.28, "mutants_total": 219, "mutants_killed": 199, "mutants_surviving": 16, "invalid": 13}
```

Numbers to be replaced by the measured ones from step 8/9 (`fitness/run.sh` on the branch, and
the re-run of `fitness/mutate.sh`); the baseline measured in this session for the same metrics is
in §1 and `not run` for the post-change values.

## 9. Out of scope

- **No product change.** Not one line of `parse`, `check_data`, `tensor_data`, `split_count`,
  `open`, `open_shard`, `shard_path`, `validate`, `widen_signed`, `byte_count`, `parse_array`,
  `main`, `put_zeros`, or their doc comments. No constant may be retyped, renamed or removed to
  make a mutant die — that is the change the task forbids. If a test needs a product change to
  pass, the test is wrong; say so in the report instead.
- **No file-I/O tests.** Do not create temporary `.gguf` files, do not use `std.Io.Threaded`, do
  not touch the real 83.6 GB model, do not call `open`/`open_shard`/`openFile`. The 11
  `open`-only survivors stay explained. If the factory wants them covered, that is a new backlog
  task ("open a two-shard model built by `gguf_builder` from a temp directory").
- **No changes to `fitness/`, `factory/`, `docs/`, `BACKLOG.md`, `build.zig`, `build.zig.zon`.**
  In particular do not edit `fitness/mutate.sh` (no new operator, no exclusion list) and do not
  mark fixture helpers `/// Test helper` to make the tool skip them — that hides signal rather
  than killing mutants.
- No new tests beyond T1–T10, no refactoring of existing tests, no mutation runs by the
  implementer beyond step 9's single confirmation run, no rewriting of `fitness/history.jsonl`.
- Do not delete the existing NestedArray test (metadata.zig:454) or the width test (T7 edits it
  in place); T6 sits beside them.
