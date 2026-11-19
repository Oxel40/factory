PLAN

## 1. Goal

Add `src/gguf/builder.zig`: a small allocation-free GGUF **writer** (`pub const Builder`) that
builds a complete small GGUF file inside a caller-provided `[]u8`, so the parsers of T-002
(`header.zig`), T-001/T-003 (`cursor.zig`, `metadata.zig`) and T-005 (`tensor_info.zig`) can be
round-tripped against bytes this repository produced itself.

## 2. Assumptions

- The builder is product code under `src/` but is exercised only by tests; it is not wired into
  `main`. Nothing in `src/` imports it except the test reference added to `src/main.zig`.
- `init` is a **static** function returning a `Builder` value (the task gives no `self`), and every
  other method takes `self: *Builder`. `Builder` has no `deinit`: the buffer is the caller's.
- The only error is `error.BufferFull`. A write lands whole or does not happen at all (the cursor
  and the bytes are untouched), which is what makes "buffer one byte short" testable at *every*
  length below the file size.
- The declared counts (`tensor_count`, `metadata_count`) are a promise; a mismatch is a bug in the
  calling test, so `finish` **asserts** it (as the task says) rather than returning an error. The
  ordering rules (all metadata before all tensor infos) and the dimension-count range are
  asserted for the same reason. These asserts abort the process, so **no test can observe them**:
  this repository has no death-test harness. Do not add one, and do not turn them into errors.
- Value type ids come from `metadata.ValueType` (`@backingInt`), tensor type ids from
  `tensor_type.TensorType`. The builder never validates field *values*: the parsers do that.

## 3. Files

- `src/gguf/builder.zig` (new, ~245 lines of implementation + ~295 lines of tests): the writer,
  its constants, and its tests. One concern per file, and the file is the writer's mirror of
  `cursor.zig`'s reader.
- `src/main.zig` (modify): Zig only compiles reachable code, so add the file to the test block:

  ```zig
  test {
      _ = @import("gguf/builder.zig");
  }
  ```

Nothing else changes: no `build.zig`, no other `src/gguf/*.zig`, no `tests/golden/`, no `bench/`.

## 4. Design

### 4.1 Imports and module-level items

```zig
const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const gguf_header = @import("header.zig");
const gguf_metadata = @import("metadata.zig");
const gguf_tensor_info = @import("tensor_info.zig");
const gguf_tensor_type = @import("tensor_type.zig");

const Cursor = gguf_cursor.Cursor;
const ValueType = gguf_metadata.ValueType;
const TensorType = gguf_tensor_type.TensorType;

/// The only way a builder call fails: the caller's buffer ran out.
pub const Error = error{BufferFull};

/// Bytes of zero padding copied at a time. Units: bytes.
const zeros_chunk_bytes: u64 = 32;

comptime {
    // The four fields `init` writes (u32, u32, u64, u64) are exactly the header `header.parse`
    // reads: this file's field widths against that file's size.
    const fields: u64 = @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64) + @sizeOf(u64);
    assert(fields == gguf_header.header_size_bytes);
    // `put_zeros` advances by a whole chunk each round, so an empty chunk would spin forever.
    assert(zeros_chunk_bytes > 0);
}
```

Every module-level name above is read by the code below: `gguf_cursor` by `put_string`,
`gguf_header` by `init` and the comptime block, `gguf_metadata`/`gguf_tensor_type` by
`put_entry_head`/`add_string_array`/`add_tensor`, `gguf_tensor_info` by `finish` and
`add_tensor`, `zeros_chunk_bytes` by `put_zeros`. Do not add an unused constant.

### 4.2 `pub const Builder`

```zig
pub const Builder = struct {
    buffer: []u8,
    position: u64,
    tensor_count: u64,
    metadata_count: u64,
    tensors_written: u64,
    metadata_written: u64,
    ...
};
```

Invariants, true after every call that did not return an error:

1. `position <= buffer.len` (checked in `put`, before and after every copy).
2. `metadata_written <= metadata_count` and `tensors_written <= tensor_count`.
3. `metadata_written > 0` implies `tensors_written == 0` until `finish` (entries precede infos).
4. `position` equals the sum of the byte sizes of everything written so far — the sizes are the
   ones in `docs/GGUF.md`, and the parsers compute the same sums.

### 4.3 Functions (exact signatures, in this order, with the asserts to include)

Sizes: each metadata entry is `8 + key.len + 4` of head plus its value; a string value is
`8 + len`; a `u32` value is 4; a string array value is `4 + 8 + sum(8 + element.len)`; a tensor
info is `8 + name.len + 4 + 8 * dimensions.len + 4 + 8`.

```zig
fn put(self: *Builder, bytes: []const u8) Error!void
```
The one place that touches the buffer. `length: u64 = @intCast(self.buffer.len)`;
`left: u64 = length - self.position`; refuse when `@as(u64, bytes.len) > left` — compare
remaining bytes, never `position + len`, so no addition can overflow; the check runs **before**
`@memcpy`, so a refused write copies nothing. `end: u64 = self.position + @as(u64, bytes.len)`;
copy into `self.buffer[self.position..end]`; `self.position = end`.
Asserts: `assert(self.position <= length);` before the check (invariant) and the same after
updating the cursor (paired with the check — this is the pair `cursor.advance` uses).

```zig
fn put_int(self: *Builder, comptime T: type, value: T) Error!void
```
Mirrors `Cursor.read_int`. `comptime { assert(@typeInfo(T) == .int); }` (lowercase tag in 0.17).
`var raw: [@sizeOf(T)]u8 = undefined;` then `std.mem.writeInt(T, &raw, value, .little);` — note
`writeInt` takes `*const [N]u8`, hence `&raw`, not a slice. Then
`assert(raw[0] == @as(u8, @truncate(value)));` (the layout itself: the low byte is the first in
the file — this assert is what aborts, with a clear message, if the byte order is ever flipped),
then `try self.put(&raw);`.

```zig
fn put_string(self: *Builder, value: []const u8) Error!void
```
`assert(@as(u64, value.len) <= gguf_cursor.string_length_max);` (the writer refuses what T-001
refuses, paired with the two writes below), `put_int(u64, @intCast(value.len))`, `put(value)`.

```zig
fn put_entry_head(self: *Builder, key: []const u8, value_type: ValueType) Error!void
```
Shared by the three metadata adders, and the place the two layout orderings are enforced:
`assert(self.tensors_written == 0);` (no entry after an info) and
`assert(self.metadata_written < self.metadata_count);` (the header's count bounds the entries).
Then `put_string(key)`, `put_int(u32, @backingInt(value_type))`, `self.metadata_written += 1;`.

```zig
pub fn init(buffer: []u8, tensor_count: u64, metadata_count: u64) Error!Builder
```
Preconditions: `assert(tensor_count <= gguf_header.tensor_count_max);` and
`assert(metadata_count <= gguf_header.metadata_count_max);` — a builder only builds files its own
parsers accept. Initialize all six fields (`position = 0`, `*_written = 0`), then write
`put_int(u32, gguf_header.magic_gguf)`, `put_int(u32, gguf_header.version_supported)`,
`put_int(u64, tensor_count)`, `put_int(u64, metadata_count)`. Postcondition:
`assert(self.position == gguf_header.header_size_bytes);` — four fields of 4, 4, 8, 8 and nothing
else, so a reader lands exactly on the first entry. Return the struct by value.

```zig
pub fn add_u32(self: *Builder, key: []const u8, value: u32) Error!void
pub fn add_string(self: *Builder, key: []const u8, value: []const u8) Error!void
```
`put_entry_head(key, .uint32)` + `put_int(u32, value)`; and
`put_entry_head(key, .string)` + `put_string(value)`. Four lines each, all validation in the
helpers; keep both signatures on one line so the analyzer's function length stays small.

```zig
pub fn add_string_array(
    self: *Builder,
    key: []const u8,
    values: []const []const u8,
) Error!void
```
`put_entry_head(key, .array)`, then the array's own head: `put_int(u32, element_id)` with
`const element_id: u32 = @backingInt(ValueType.string);`, then
`put_int(u64, @intCast(values.len))`. Keep a running `element_bytes: u64 = 0` inside the element
loop (`element_bytes += 8 + @as(u64, value.len);` after each `put_string`). Postconditions, both
on bytes just written:
`assert(self.buffer[head] == @as(u8, @truncate(element_id)));` (`head: u64` captured before the
array head — fires if the id and the count are written in the wrong order) and
`assert(self.position == head + 12 + element_bytes);` (the twelve-byte array head plus exactly
the length-prefixed elements asked for). There is deliberately **no** `array_count_max` assert: a
caller would run out of buffer long before `1 << 24` elements; say so in the comment.

```zig
pub fn add_tensor(
    self: *Builder,
    name: []const u8,
    dimensions: []const u64,
    tensor_type: TensorType,
    offset: u64,
) Error!void
```
Preconditions: `assert(dimensions.len >= 1);`,
`assert(dimensions.len <= gguf_tensor_info.dimension_count_max);` (the range T-005 refuses
outside, so a built file always parses back), and
`assert(self.metadata_written == self.metadata_count);` (every entry precedes every info).
Capture `const before: u64 = self.position;` and `const count: u64 = @intCast(dimensions.len);`.
Writes: `put_string(name)`, `put_int(u32, @intCast(count))`, one
`put_int(u64, dimension)` per dimension in the given order,
`put_int(u32, @backingInt(tensor_type))`, `put_int(u64, offset)`. Then
`self.tensors_written += 1;`. Postcondition
`const info_size: u64 = 8 + @as(u64, name.len) + 4 + count * 8 + 4 + 8;` and
`assert(self.position == before + info_size);` — the same size `tensor_info.parse` derives when
it reads the info back. Offsets are written **as given**: the caller lays the file out, the
builder only moves bytes (it does not align tensors; `docs/GGUF.md` calls that T-009's job).

```zig
pub fn finish(self: *Builder, alignment: u32, data: []const u8) Error![]const u8
```
Preconditions: `assert(self.metadata_written == self.metadata_count);` and
`assert(self.tensors_written == self.tensor_count);` — the counts `init` wrote must match what was
actually added (the task's requirement; aborts, so untestable, see §2).
`const infos_end: u64 = self.position;`,
`const data_start: u64 = gguf_tensor_info.data_start(infos_end, alignment);` (reuse T-005's
rounding; it asserts `alignment > 0` itself, which is `finish`'s own precondition),
`try self.put_zeros(data_start - infos_end);` (always fewer than `alignment` bytes),
`try self.put(data);`. Postconditions:
`assert(data_start % @as(u64, alignment) == 0);` and
`assert(self.position == data_start + @as(u64, data.len));` (nearest multiple, not the next one).
Return `self.buffer[0..self.position]` — the whole file, not the whole buffer.

```zig
fn put_zeros(self: *Builder, count: u64) Error!void
```
`const before: u64 = self.position;`, `const zeros: [zeros_chunk_bytes]u8 = @splat(0);`
(`@splat`, not `**`, in 0.17), then
`var done: u64 = 0; while (done < count) : (done += zeros_chunk_bytes) { const step: u64 =
@min(zeros_chunk_bytes, count - done); try self.put(zeros[0..step]); assert(self.position ==
before + done + step); }` and after the loop
`assert(self.position == before + count);`. Writing the padding out (rather than only advancing
`position`) is deliberate: a built file is then the same bytes every run, and two tests check
those bytes are zero. Chunking keeps the stack array fixed-size.

## 5. Template

- `src/gguf/cursor.zig`: `Cursor.read_int` (comptime `@typeInfo(T) == .int` guard, fixed-width
  `raw` array, `raw[0] == @truncate(value)` layout assert), `Cursor.advance` (the
  "check before, assert after" pair), `Cursor.read_string` (the `string_length_max` pairing).
  `put_int`/`put`/`put_string` are these three, written backwards.
- `src/gguf/tensor_info.zig:data_start` — the padding rule `finish` calls and pins.
- `src/gguf/header.zig` — the `comptime { assert(...); }` block at module scope, and the
  "postcondition asserts the parsed position moved by exactly `header_size_bytes`" shape that
  `init`'s postcondition copies.
- For the tests: `src/gguf/tensor_info.zig`'s tests, which parse a byte array built by hand and
  then assert every field plus the cursor position.

## 6. Steps

1. Create `src/gguf/builder.zig` with the header comment, imports, `Error`,
   `zeros_chunk_bytes` and the comptime block of §4.1. `zig build test` still passes (nothing
   references the file yet).
2. Write `Builder`'s fields and `put`, `put_int`, `put_string`, `put_entry_head`, `put_zeros`
   (private helpers first). Still no tests to run.
3. Write `init`, `add_u32`, `add_string`, `add_string_array`, `add_tensor`, `finish` exactly as
   §4.3.
4. Add `test { _ = @import("gguf/builder.zig"); }` to `src/main.zig`; `zig build test` must still
   pass (no tests in the file yet).
5. Add the test constants and the two helpers of §7.1; check them with
   `expectEqual(example_file_bytes, file.len)` inside the first test.
6. Add the round-trip test (§7.2). Fix any *test* literal against the offset table of §7.2 — the
   implementation is correct here (measured), so a mismatch is a wrong literal.
7. Add the little-endian byte-offset test (§7.3), the alignment test (§7.4), the exact-fit and
   every-length-shorter test (§7.5), the refused-write test (§7.6), the empty-array test (§7.7),
   the empty-file test (§7.8), the too-small-header test (§7.9).
8. `zig fmt src`; then `awk 'length($0)>98 {print FILENAME":"FNR}' src/gguf/builder.zig` must
   print nothing (the analyzer's limit is 100; the tree sits at 98, and `zig fmt` never wraps a
   long call — give long calls named locals instead).
9. `zig build test` and `fitness/run.sh . "$TMPDIR/fitness"`: every gate green, 65 tests total.

## 7. Tests

All eight live in `src/gguf/builder.zig`. Every number below was obtained by compiling and running
this design in a scratch copy of the repository, not by mental arithmetic.

### 7.1 Constants and helpers (test area)

```zig
const example_tensor_count: u64 = 2;      // the acceptance file's header counts
const example_metadata_count: u64 = 3;
const example_alignment: u32 = 32;        // the default of docs/GGUF.md
const example_tokens = [_][]const u8{ "a", "bb", "ccc" };
const example_weight_dims = [_]u64{ 256, 2 }; // one Q4_K block a row, 2 rows
const example_bias_dims = [_]u64{64};         // two Q8_0 blocks
const example_bias_offset: u64 = 288;         // 144 * 2, a multiple of 32
const example_data_bytes: u64 = 288 + 68;     // the two tensors' own bytes
/// 24 header + 159 metadata (48 + 36 + 75) + 90 tensor infos (50 + 40)
/// + 15 padding up to 288 + 356 data. Units: bytes.
const example_file_bytes: u64 = 24 + 159 + 90 + 15 + 356; // 644

fn example_data(buffer: []u8) void {
    assert(buffer.len == example_data_bytes); // Precondition: exactly the data section.
    for (0..example_data_bytes) |index| buffer[index] = @truncate(index + 1);
    assert(buffer[0] == 1); // Paired: the pattern starts at 1 ...
    // ... and ends at 356, which is 100 once truncated to u8.
    assert(buffer[example_data_bytes - 1] == @as(u8, @truncate(example_data_bytes)));
}

/// The acceptance file into `buffer`. Every call that does not fit returns error.BufferFull, so
/// this one helper builds both the complete file and every truncated one.
fn build_example(buffer: []u8, alignment: u32, data: []const u8) Error![]const u8 {
    var builder: Builder = try Builder.init(buffer, 2, 3);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_u32("qwen4exp.block_count", 48);
    try builder.add_string_array("tokenizer.ggml.tokens", &example_tokens);
    try builder.add_tensor("blk.weight", &example_weight_dims, .q4_k, 0);
    try builder.add_tensor("blk.bias", &example_bias_dims, .q8_0, example_bias_offset);
    return builder.finish(alignment, data);
}
```

Entry sizes: `general.architecture` (20) → `8+20+4` head `+ 8+8` value = 48;
`qwen4exp.block_count` (20) → `32 + 4` = 36; `tokenizer.ggml.tokens` (21) → `8+21+4` head
`+ 4+8` array head `+ (9+10+11)` elements = 75. Tensor infos: `blk.weight` (10) →
`8+10+4+16+4+8` = 50; `blk.bias` (8) → `8+8+4+8+4+8` = 40.

### 7.2 `test "the acceptance file round-trips through the parsers of T-002, T-003 and T-005"`

Build into a buffer of exactly `example_file_bytes` with `example_alignment` (the exact fit must
succeed), then parse the result with `header.parse`, three `metadata.parse_entry` calls and two
`tensor_info.parse` calls. Asserts:

- `expectEqual(example_file_bytes, file.len)`; header `version`, `tensor_count == 2`,
  `metadata_count == 3`, and `cursor.position == gguf_header.header_size_bytes`.
- Entry 1: key `"general.architecture"`, `value.string` == `"qwen4exp"`.
- Entry 2: key, `value.uint32 == 48`.
- Entry 3: key, `value.array.element_type == ValueType.string`, `count == 3`,
  **`value.array.bytes.len == 30`** (the three elements' `9 + 10 + 11` bytes, prefix included);
  then walk those bytes with a local `Cursor` and `read_string` each of `example_tokens`, and
  `expectEqual(@as(u64, 30), element_cursor.position)`.
- Info 1: name, `dimension_count == 2`, `dimensions[0] == 256`, `dimensions[1] == 2`,
  `dimensions[2] == 1` (the spare slot holds T-005's contract value), `tensor_type == .q4_k`,
  `offset == 0`, and `byte_count == 288`.
- Info 2: name, `dimension_count == 1`, `dimensions[0] == 64`, `tensor_type == .q8_0`,
  `offset == 288`, `byte_count == 68`.
- `cursor.position == 273` after the two infos (24 + 159 + 90 — nothing extra between regions).
- The data section, computed **in the test**, not by `data_start`, so padding-to-the-next-multiple
  is caught: `remainder = 273 % 32`, `padding = if (remainder == 0) 0 else 32 - remainder`,
  `expected_start = 273 + padding`, with `expectEqual(@as(u64, 288), expected_start)`,
  `expected_start % 32 == 0`, `file.len - expected_start == example_data_bytes`,
  `buffer[273] == 0` and `buffer[287] == 0` (the 15 padding bytes were written),
  `expectEqualSlices(u8, &data, file[288..])`, `file[288 + 288] == 33` (`data[288]`, where
  `blk.bias` points) and `file[file.len - 1] == 100`.

### 7.3 `test "every field is written little-endian at the offsets docs/GGUF.md gives"`

Same file; assert raw bytes, not decoded values. Offsets (measured): header 0–23, entry 0 at 24,
entry 1 at 72, entry 2 at 108, info 0 at 183, info 1 at 233, padding 273–287, data from 288.

- `expectEqualStrings("GGUF", file[0..4])`, `file[4] == 3`, `file[7] == 0`,
  `file[8] == 2` (tensor count at 8), `file[15] == 0`, `file[16] == 3` (metadata count at 16).
- Entry 0: `file[24] == 20` (key length, low byte first), `file[32] == 'g'`,
  `file[52] == 8` (string type id), `file[55] == 0`, `file[56] == 8` (value length),
  `file[64] == 'q'`.
- Entry 1: `file[72] == 20`, `file[100] == 4` (uint32 id), `file[104] == 48`, `file[107] == 0`.
- Entry 2: `file[108] == 21`, `file[137] == 9` (array id), `file[141] == 8` (**the array's element
  id comes before its count**), `file[145] == 3` (count), `file[153] == 1` (element 0 length),
  `file[161] == 'a'`, `file[162] == 2` (element 1 length follows its payload), `file[182] == 'c'`.
- Infos: `file[183] == 10` (name length), `file[201] == 2` (dimension count as a u32),
  `file[205] == 0` and `file[206] == 1` (**256 written low-byte-first — the endianness proof**),
  `file[213] == 2`, `file[221] == 12` (Q4_K id), `file[233] == 8` (second info's name length),
  `file[261] == 8` (Q8_0 id), `file[265] == 32` and `file[266] == 1`
  (offset 288 = 0x120, low byte first), `file[273] == 0`, `file[287] == 0`.

### 7.4 `test "the data section starts at the nearest multiple of the alignment"`

Loop over `[_]u32{ 1, 2, 4, 8, 16, 32, 64, 4_096 }`, each round building a one-entry,
one-tensor file in a `var buffer: [4_100]u8 = @splat(0xa5);`:
`init(&buffer, 1, 1)`, `add_u32("general.alignment", alignment)`,
`add_tensor("t", &[_]u64{256}, .q4_k, 0)` (offset 0 is aligned for every alignment, so
`tensor_info.parse`'s own misalignment guard never fires), `finish(alignment, &data)` with
`const data = [_]u8{ 0xde, 0xad, 0xbe, 0xef };`. Then parse header, entry, info and assert the
round-tripped `entry.value.uint32 == alignment` and `cursor.position == 90` (24 + 33 + 33, the
same for every alignment). The expected start is computed in the test by the residue formula, not
by `data_start`; assert `expected_start % alignment == 0`,
`file.len == expected_start + data.len`, `padding == file.len - data.len - 90`,
`expectEqualSlices(u8, &data, file[expected_start..])`, and when `padding > 0` that
`buffer[90] == 0` (a hole punched by only moving the cursor fails here). Note `90 % 2 == 0`, so
alignments 1 and 2 exercise **zero** padding; 4_096 exercises 4_006 bytes, i.e. many
`zeros_chunk_bytes` rounds.

### 7.5 `test "a buffer one byte shorter than the file is error.BufferFull, at every length below it"`

The acceptance requirement, strengthened: build the file into `example_file_bytes` and assert
`file.len == 644` (the exact fit works). Then
`for (0..example_file_bytes) |length| { var short: [example_file_bytes]u8 = @splat(0xa5);
const view: []u8 = short[0..length]; const build = build_example(view, example_alignment, &data);
try std.testing.expectError(error.BufferFull, build);
try std.testing.expectEqual(@as(u8, 0xa5), short[length]); }` — every length from 0 to 643 is
refused (header, an entry mid-way, an info, the padding, the last data byte), and the byte just
past the caller's view is still the fill pattern, which pins "the fit is checked before the copy".

### 7.6 `test "a refused write leaves the write cursor exactly where it was"`

`var buffer: [48]u8 = @splat(0xa5);` and `Builder.init(&buffer, 0, 1)`; assert
`builder.position == 24`. Then `add_string("key", "0123456789ab")` must return
`error.BufferFull`: each individual write is whole, so the key's head (`24 + 8 + 3 + 4 = 39`) and
the value's length prefix (`39 + 8 = 47`) land, and the 12-byte payload (`47 + 12 = 59 > 48`)
does not. Assert `builder.position == 47`, `buffer[47] == 0xa5` (the refused write copied
nothing), `buffer[24] == 3`, `buffer[32] == 'k'`, `buffer[39] == 12`. Do not call `finish` on
this builder: its count asserts would abort.

### 7.7 `test "an empty string array takes twelve bytes and parses back as zero elements"`

`const no_tokens: [0][]const u8 = .{};`, `const no_data: [0]u8 = .{};`,
`init(&buffer, 0, 1)`, `add_string_array("tokens", &no_tokens)`, `finish(1, &no_data)`.
Assert `file.len == 54` (`24 + (8+6+4) + 12`), then parse: `element_type == .string`,
`count == 0`, `array.bytes.len == 0`, and `cursor.position == 54` (the empty array still consumed
the twelve-byte head).

### 7.8 `test "a file with no entries and no tensors is a header, padding and the data"`

`Builder.init(&buffer, 0, 0)` (both counts zero is legal) then `finish(32, &data)` with
`const data = [_]u8{'w','e','i','g','h','t'};`. Assert `file.len == 38` (32 + 6),
`buffer[24] == 0`, `buffer[31] == 0`, the slice `file[32..]` equals `data`; then parse the header
and assert both counts are 0 and `cursor.position == 24`.

### 7.9 `test "the header of a too-small buffer is refused before anything is written"`

`var short: [23]u8 = @splat(0xa5);` → `Builder.init(&short, 1, 1)` returns `error.BufferFull`,
`short[16] == 0xa5` (the field that did not fit copied nothing) and `short[0] == 'G'` (the writes
that did fit are real: each write is whole on its own). `var tiny: [1]u8 = @splat(0xa5);` →
BufferFull and `tiny[0] == 0xa5` (even the magic was refused). `var empty: [0]u8 = .{};` →
BufferFull.

### 7.10 What is deliberately not tested

The precondition/postcondition **asserts** in `init` (count limits), `put_entry_head` (ordering,
entry bound), `add_tensor` (dimension range, entries-before-infos) and `finish` (count equality)
abort the process, so no test can observe them without a death-test harness, which this repository
does not have. Verified in the scratch copy: deleting each of them leaves all 65 tests green
(mutants M24, M26) — that is expected and must not be "fixed" by weakening them into errors.

## 8. Fitness risks

- **function-length (≤ 45 lines)**: the longest new function is `init` at 23 lines; nothing here
  approaches the tree's current maximum of 40. Keep `add_u32`/`add_string` single-signature-line so
  they stay at 4.
- **line-length (≤ 100)**: `zig fmt` does not wrap. The design's longest line is 98 columns, and
  step 8 checks it with `awk`. Long calls get named locals (`view`, `build`, `data_start`).
- **assertion-density (≥ 2.2)**: the new file adds 27 `assert` calls over 11 functions, but the
  ~295 test lines dilute the tree ratio from 2.90 to **2.74**. Do not trim asserts from the
  implementation to "improve" this; do not add density-only tautologies either (no
  `assert(zeros_chunk_bytes == 32)`).
- **tests-never-shrink**: 56 → 65 (8 tests in the new file plus the `@import` test in `main.zig`).
  Without the `main.zig` reference the file's tests never run, and the count would stay at 57.
- **explicit-int-sizes (`usize` count must not increase)**: no `usize` anywhere; every length goes
  through `@intCast`/`@as(u64, ...)`. `bytes.len` is used only through `@as(u64, bytes.len)`.
- **zero-dependencies / parse-errors / no-recursion**: `std` plus the four sibling `gguf` files;
  no recursion (the module comment must not imply the builder calls itself).
- **Mutation evidence (scratch copy, `zig build test`)**: flipping `.little` to `.big` kills 8
  tests; removing `put_int`'s layout assert *and* flipping endianness still kills 8; copying
  before the fit check kills 2 (§7.6, §7.9); writing the dimension count as `u64` kills 4; the
  array element count off by one kills 3 (including §7.7); a `put_zeros` chunk that ignores
  `count - done` kills 5; `>=` instead of `>` in `put`'s fit check (refusing an exact fit) kills 4;
  padding to the *next* multiple when already aligned kills 2; swapping the header's two counts
  kills 2; tensor type id +1 kills 2; writing the dimension count before the name kills 3;
  `offset` as `u32` kills 4; skipping `put_zeros` (cursor only) kills 5; array element id written
  after the count kills 4; `version_supported + 1` kills 5; a `u32` string length prefix kills 6;
  returning `self.buffer` instead of `self.buffer[0..self.position]` kills 3.
- **Behavioural risk**: `put_zeros` with `count == 0` writes nothing (the `@min` clamp makes the
  loop safe at any bound); `finish` must not assert `data_start > infos_end` — equality is legal
  (§7.4's alignment 1 and 2 cases).

```fitness-prediction
{"fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.74, "tests": 65}
```

Measured in the scratch copy with exactly this design: all gates pass; `fn_lines_max` 40 (the tree
maximum, unchanged), `line_length_max` 98, `assert_density` 2.738095238095238, `tests` 65,
`recursive_fns` 0, `dependencies` 0, `parse_errors` 0, `usize_count` 0, `todo_count` 0, `loc`
2757.

## 9. Out of scope

- Do not modify `src/gguf/cursor.zig`, `header.zig`, `metadata.zig`, `tensor_type.zig`,
  `tensor_info.zig`, `fitness/*`, `build.zig`, `BACKLOG.md`, or `docs/*`.
- Do not make the builder allocate (`std.mem.Allocator`, `ArrayList`), and do not make it take an
  arena or a file. It writes into the caller's `[]u8` and nothing else.
- Do not add more value types (`u8`/`i32`/`f32`/arrays of numbers) "for completeness", and do not
  add a `add_tensor_data`, a tensor-info offset allocator, or GGUF *reading* helpers: T-007 (file
  loading) and T-009 (tensor data) own that.
- Do not validate field values in the builder (no key checks, no alignment-of-offset checks) and
  do not convert the count/ordering asserts into returned errors or add a death-test harness for
  them.
- Do not write golden files under `tests/golden/` and do not read the real 83.6 GB model.
- Do not touch `src/main.zig` beyond the one `test { _ = @import("gguf/builder.zig"); }` block.
