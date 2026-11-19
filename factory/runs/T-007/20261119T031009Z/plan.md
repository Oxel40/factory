PLAN

## 1. Goal

Add `src/gguf/file.zig`: parse a whole GGUF byte buffer (header + metadata + tensor infos) into
a `File` with exactly two allocations, and provide `find_metadata`, `find_tensor`,
`tensor_data`, `deinit`, rejecting any tensor whose bytes run past the end during `parse`.

This plan was **compiled and measured in a scratch copy** (`$TMPDIR/scratch` at plan time): all
80 tests pass, every fitness gate passes, and 9 mutants were run and killed. Follow it
closely; the open questions were already answered by experiment.

## 2. Assumptions

- Duplicate keys/names are legal GGUF: the **first** match wins for lookups and for
  `general.alignment`. Both copies stay in the arrays.
- `general.alignment` must be a `u32` entry (the type the key has in `docs/GGUF.md`), a power
  of two, and in 1..4096; anything else is `error.InvalidAlignment` (no silent fallback).
- "Tensor bytes run past the end" also covers a file cut off inside the padding before the
  data section (`data_start > bytes.len`): that is `TensorOutOfBounds` too, not `Truncated`.
- `File` borrows `bytes` (every key/name/array slice points into it); only the two arrays are
  owned. The caller keeps `bytes` alive.
- `tensor_data` re-checks bounds (same arithmetic as `check_data`) so a hand-built `File`
  cannot read out of bounds; its one assert pins the alignment precondition `parse` established.

## 3. Files

- `src/gguf/file.zig` (new, ~650 lines incl. tests) — everything below.
- `src/main.zig` — append the test reference so the file's tests compile and run:
  ```zig
  test {
      _ = @import("gguf/file.zig");
  }
  ```

No other file changes.

## 4. Design

### Imports and aliases (exact)

```zig
const std = @import("std");
const assert = std.debug.assert;
const gguf_builder = @import("builder.zig"); // test-only: the writer these tests build with
const gguf_cursor = @import("cursor.zig");
const gguf_header = @import("header.zig");
const gguf_metadata = @import("metadata.zig");
const gguf_tensor_info = @import("tensor_info.zig");
const gguf_tensor_type = @import("tensor_type.zig");

const Entry = gguf_metadata.Entry;
const Value = gguf_metadata.Value;
const TensorInfo = gguf_tensor_info.TensorInfo;
const TensorType = gguf_tensor_type.TensorType;

// Aliases, not wrappers: the no-recursion check flags any identifier matching the enclosing
// function's name followed by `(`. `parse` calling `gguf_header.parse(` reads as recursion.
const parse_header = gguf_header.parse;
const parse_tensor_info = gguf_tensor_info.parse;
```

**Verified hazard 1 (measured in scratch):** the analyzer (fitness/analyzer/src/main.zig:198)
flags a function as recursive when an identifier token equal to its own name is followed by
`(`. A function literally named `parse` that calls `gguf_header.parse(` /
`gguf_tensor_info.parse(` **fails the no-recursion gate**. The two aliases above are required;
do not "clean them up" into direct calls.

**Verified hazard 2 (measured):** `std.math.isPowerOfTwo(0)` **panics** in Zig 0.17
(std/math.zig asserts `int > 0`). The zero check must come before it.

**Verified hazard 3:** the `explicit-int-sizes` gate counts every written `usize` token
(baseline 0, gate no_increase). Write `u64` everywhere, even for `@intFromPtr` results and
slice indices — u64 works as a slice index in 0.17 (measured). Zero `usize` tokens.

### Error set

```zig
pub const Error = gguf_header.Error || gguf_metadata.Error || error{
    InvalidAlignment,
    InvalidDimensionCount,
    MisalignedTensor,
    NotBlockAligned,
    OutOfMemory,
    Overflow,
    TensorOutOfBounds,
    TooManyElements,
    UnsupportedTensorType,
    ZeroDimension,
};
```
(The tail is exactly the inferred error set of `gguf_tensor_info.parse` plus
`byte_count`'s, so every sub-parser's errors stay in the union.)

### Constants (all read by code or asserts — none inert)

| name | value | read by |
|---|---|---|
| `key_general_alignment` | `"general.alignment"` | `read_alignment`, `comptime` guard, tests |
| `alignment_default` | `32` (bytes) | `read_alignment`, `comptime` guard |
| `alignment_max` | `4_096` (bytes) | `read_alignment`, `comptime` guard |

Container-scope guard (0.17 form is `comptime { ... }`, not `comptime assert(...)`):

```zig
comptime {
    assert(std.math.isPowerOfTwo(alignment_default));
    assert(alignment_default <= alignment_max);
    assert(key_general_alignment.len > 0);
}
```

### Types

```zig
pub const File = struct {
    bytes: []const u8,
    alignment: u32,
    data_start: u64,
    entries: []Entry,
    tensors: []TensorInfo,
};
```

### Functions (exact signatures and order of guards)

```zig
pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) Error!File
fn read_alignment(entries: []const Entry) Error!u32
fn check_data(file: *const File) Error!void
fn find_entry(entries: []const Entry, key: []const u8) ?Entry
pub fn find_metadata(file: *const File, key: []const u8) ?Value
pub fn find_tensor(file: *const File, name: []const u8) ?TensorInfo
pub fn tensor_data(file: *const File, info: *const TensorInfo) Error![]const u8
pub fn deinit(file: *File, allocator: std.mem.Allocator) void
```

`parse` — ordered, each step checked:
1. `const length: u64 = @intCast(bytes.len);` cursor `{ .bytes = bytes, .position = 0 }`;
   `const header = try parse_header(&cursor);`
2. `entries = try allocator.alloc(Entry, header.metadata_count);` + `errdefer
   allocator.free(entries);` loop `for (entries) |*entry| entry.* = try
   gguf_metadata.parse_entry(&cursor);`
3. `const alignment: u32 = try read_alignment(entries);` — **before** any tensor info,
   because `tensor_info.parse` divides by it (mutant M2 "infos first with default 32" is
   killed by the order test, verified).
4. `tensors = try allocator.alloc(TensorInfo, header.tensor_count);` + errdefer; loop
   `try parse_tensor_info(&cursor, alignment);`
5. Build the `File` with `.data_start = gguf_tensor_info.data_start(cursor.position,
   alignment)`; `try check_data(&file);`
6. Postconditions: `assert(file.data_start % @as(u64, alignment) == 0);`
   `assert(file.data_start >= cursor.position);` `assert(file.data_start <= length);`

Exactly two `allocator.alloc` calls, no `append`/`resize` anywhere.

`read_alignment` — guard order is load-bearing:
```zig
var alignment: u32 = alignment_default;
const found: ?Entry = find_entry(entries, key_general_alignment);
if (found) |entry| {
    if (std.meta.activeTag(entry.value) != .uint32) return error.InvalidAlignment;
    alignment = entry.value.uint32;
}
if (alignment == 0) return error.InvalidAlignment; // MUST precede isPowerOfTwo (hazard 2)
if (!std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment; // 3, 6, 48, 4095
if (alignment > alignment_max) return error.InvalidAlignment; // 4097, 8192, maxInt(u32)
assert(alignment >= 1);
assert(alignment <= alignment_max);
return alignment;
```
Asserts: 3 (the two postconditions cover both the declared and default path; the third is the
comptime default guard). Mutants killed: type guard removed (M8, crash in wrong-type test),
zero guard removed (M9, panic in invalid-alignment + order tests), declared value ignored
(M4, 5 test failures).

`check_data`:
```zig
const length: u64 = @intCast(file.bytes.len);
if (file.data_start > length) return error.TensorOutOfBounds; // padding cut off
const capacity: u64 = length - file.data_start; // cannot underflow: guard above
assert(capacity < length); // headers (>= 24 B) are subtracted; pins the subtraction,
                           // not the guard above it
for (file.tensors) |info| {
    const size: u64 = try gguf_tensor_info.byte_count(&info);
    assert(size >= 1); // a parsed tensor is >= 1 whole block
    if (info.offset > capacity) return error.TensorOutOfBounds; // BEFORE the subtraction
    if (size > capacity - info.offset) return error.TensorOutOfBounds;
}
```
The offset guard before the subtraction is load-bearing: the offset-past test (patched
offset 1_048_576, still 32-aligned) crashes with an underflow panic if the guard is dropped
(mutant M1, verified killed).

`find_entry` / `find_tensor` — first-match-wins with the postcondition that pins it:
```zig
for (entries, 0..) |entry, index| {
    if (std.mem.eql(u8, entry.key, key)) {
        for (entries[0..index]) |earlier| assert(!std.mem.eql(u8, earlier.key, key));
        return entry;
    }
}
return null;
```
(`find_tensor` identical over `file.tensors` on `info.name`.) The duplicate-keys test
contains duplicated keys *and* two tensors sharing a name, so both asserts are reachable by a
last-wins mutant — both mutants verified killed (M3, M7).

`find_metadata`: `find_entry(file.entries, key) orelse return null;` then `return entry.value;`

`tensor_data`:
```zig
assert(info.offset % @as(u64, file.alignment) == 0); // precondition from parse
const size: u64 = try gguf_tensor_info.byte_count(info);
const length: u64 = @intCast(file.bytes.len);
if (file.data_start > length) return error.TensorOutOfBounds;
const capacity: u64 = length - file.data_start;
if (info.offset > capacity) return error.TensorOutOfBounds;
if (size > capacity - info.offset) return error.TensorOutOfBounds;
const first: u64 = file.data_start + info.offset;
assert(first >= file.data_start); // offsets add, never wrap or subtract
const data: []const u8 = file.bytes[first .. first + size];
assert(data.len + first <= @as(u64, file.bytes.len)); // the slice ends inside `bytes`
return data;
```
Mutant M6 (guards removed) killed by the hand-built-info test (verified).

`deinit`:
```zig
allocator.free(file.tensors);
allocator.free(file.entries);
file.entries.len = 0;
file.tensors.len = 0;
assert(file.entries.len == 0);
assert(file.tensors.len == 0);
```
The two asserts pin the assignments (free changes nothing in the slice headers), which is what
makes a post-`deinit` lookup return null rather than walk freed memory. Leak/double-free
checking is `std.testing.allocator`'s job in the deinit test.

### Test-fixture layout constants (computed, do not re-derive)

Builder acceptance file (`build_acceptance`, same 3 entries + 2 tensors as builder.zig's own
acceptance test — check `src/gguf/builder.zig` test "acceptance: a whole file..." and mirror
it: string entry, u32 entry, string-array entry with `{"a","bb","ccc"}`; tensors `blk.weight`
Q4_K dims {256,2} offset 0, `blk.bias` Q8_0 dims {64} offset 288; data byte `i` = `i+1`):

```
acceptance_data_bytes = 288 + 68 = 356   accept_infos_end = 273  (= 24 + 159 + 90)
acceptance_data_start = 288              (= 273 rounded up to 32)
acceptance_file_bytes = 288 + 356 = 644
```

One-tensor file with the alignment entry (`aligned_file`): entry `general.alignment` u32 is
33 bytes (8+17+4+4) at 24..57, so **the value's 4 bytes sit at offset 53** (`aligned_at: u64 =
53`, patched by three tests via `cut[aligned_at .. aligned_at + 4]`, u64 indices, no usize).
Tensor `"t"` IQ4_NL dims {256} offset 0 is 33 bytes (8+1+4+8+4+8) at 57..**90**.
At alignment 1 the file is `90 + 144 = 234` bytes.
`data_start` for that file: 96 (32), 128 (64), and `90 + (alignment - 90 % alignment)`
generally.

Duplicate file (`duplicate keys` test): 4 entries (`general.alignment`=64, `general.alignment`
=32, `"d"`=1, `"d"`=2) + **two tensors both named `"t"`** (IQ4_NL {256} at offsets 0 and 192 —
192 is the tensor *data* offset, a multiple of the file's 64-byte alignment; second tensor
needs data ≥ 192+144, use 336 bytes of pattern; buffer [700]u8). Entries are 33,33,17,17
bytes; infos end at `24+33+33+17+17+33+33 = 190`; both 64 and 32 round 190 up to 192
(`190 % 64 == 62`, `190 % 32 == 30`), so that test distinguishes entry precedence by
`file.alignment == 64` and the lookups, not by `data_start`.

## 5. Template

- Module structure, error-set composition, doc-comment style, per-function asserts + trailing
  tests: `src/gguf/metadata.zig` (`parse_entry`, its error union, its test section).
- Layout-arithmetic in tests with `comptime { assert(...) }` byte maps: `src/gguf/header.zig`
  tests and `src/gguf/tensor_info.zig` tests.
- Builder usage: `src/gguf/builder.zig`'s own tests (`Builder.init`, `add_*`, `finish`).

## 6. Steps

1. Create `src/gguf/file.zig` with imports, aliases, `Error`, constants, comptime guard,
   `File` (section 4 verbatim).
2. Write `parse`, `read_alignment`, `check_data`, `find_entry`, `find_metadata`,
   `find_tensor`, `tensor_data`, `deinit` exactly as section 4 (guard order included).
3. Add the test helpers and the layout constants of section 4's last block; every number in
   them is pre-computed — do not recompute.
4. Write the 14 tests of section 7.
5. Append the `test { _ = @import("gguf/file.zig"); }` block to `src/main.zig`.
6. `zig fmt src`, then `zig build test` — expect 80 tests passing (65 + 14 + the main.zig
   block). Fix until green.
7. Hand-check that no line exceeds 98 columns (`awk 'length > 98' src/gguf/file.zig` must be
   empty; `zig fmt` does not wrap) and that `grep -c usize src/gguf/file.zig` is 0.
8. `fitness/run.sh . /tmp/fitness` — all gates pass.

## 7. Tests (14; all pass in the scratch build)

Helpers: `write_pattern` (asserts target.len == 356; paired asserts on first/last byte),
`build_acceptance` (postassert `bytes.len == 644`), `aligned_file` (preassert `data.len ==
144`; postassert `bytes.len >= 90 + data.len`).

1. `the acceptance file parses into arrays of exactly the header's counts` — entries.len 3,
   tensors.len 2, every key/value/name in file order; `alignment == 32`,
   `data_start == 288`; keys are *views*: `entries[0].key.ptr == bytes.ptr + 32`,
   `entries[1].key.ptr == bytes.ptr + 80`.
2. `find_metadata finds every key by exact name and null for every near miss` — the three
   values; nulls for `""`, `"general"`, `"general.architectures"`, `"General.architecture"`,
   `"tokenizer.ggml.token"`, `"qwen4exp.block_count "`, `"blk.weight"`,
   `"general.alignment"` (absent here, file still parsed at the default).
3. `find_tensor finds every tensor by exact name and null for every near miss` — name, type
   (`TensorType.q4_k`/`.q8_0`), offsets 0/288, `dimensions[0] == 256`; the copy's name is a
   view (`bytes.ptr + 191`); nulls for `""`, `"blk"`, `"blk.weightx"`, `"blk.bia"`,
   `"BLK.WEIGHT"`, `"general.architecture"`.
4. `tensor_data returns exactly the bytes the builder wrote` — weight: 288 bytes equal
   `data[0..288]`, ptr == `bytes.ptr + 288`; bias: 68 bytes equal `data[288..]`, ptr ==
   weight ptr + 288, `bias_data[0] == 33`, `bias_data[67] == 100`.
5. `a file cut at any length is Truncated before the infos, TensorOutOfBounds after` — loop
   every `0..644`: `< 273` must give `Truncated` (a field is missing), `273..643`
   `TensorOutOfBounds` (273..287 cuts the padding: no section; 288..643 cuts tensor bytes);
   only length 644 parses. This pins that data checking happens for *every* tensor and that
   the boundary is past-the-end, not at-the-end.
6. `a tensor offset past the data section is TensorOutOfBounds, before any subtraction` —
   patched offset field at `cut[265..273] = 1_048_576` (32-aligned, alone over 356 bytes of
   capacity), asserts `cut[265] == 0` and `cut[272] == 0` (the patch landed).
7. `general.alignment = 64 moves the data section and re-governs the offsets` —
   `alignment == 64`, `data_start == 128` (`90 % 64 == 26`, pinned by comptime assert),
   tensor bytes correct; plus a file declaring 64 with a tensor at offset 32 →
   `MisalignedTensor` (the *declared* alignment guards infos, not 32).
8. `every power-of-two alignment up to alignment_max parses at its own data start` —
   {1,2,4,32,64,128,256,512,1024,2048,4096}: each parses, `data_start == 90 + (alignment -
   90 % alignment)`, bytes correct; `comptime assert(alignment_max == 4_096)`.
9. `a declared alignment that is zero, odd, or over alignment_max is InvalidAlignment` —
   patch byte 53 to each of {0, 3, 6, 48, 4095, 4097, 8192, 65536, maxInt(u32)} in the
   alignment-1 file (234 bytes, buffer [234]u8); the info's offset 0 is aligned for every
   value, so only the alignment rule can refuse these.
10. `the alignment entry is refused before the first tensor info is parsed` — file with
    alignment 1 and a tensor at offset **16** (aligned for 1, misaligned for 32); patch the
    entry to 0: must be `InvalidAlignment`, never `MisalignedTensor` or a divide-by-zero
    panic. Kills the "infos first" mutant (verified).
11. `a general.alignment entry of the wrong type is InvalidAlignment, whatever its value` —
    string entry `"64"` and a string-array entry under the same key.
12. `duplicate keys: the first entry wins, for lookups and for the alignment` — the 190-end
    file above: 4 entries kept, `alignment == 64`, `data_start == 192`, `find_metadata("d")
    == 1`, `find_metadata(key) == 64`, `find_tensor("t").offset == 0` (not 192) and its
    bytes are `data[0..144]`; `file.tensors[1].offset == 192` with bytes `data[192..]`.
13. `tensor_data re-checks the bounds of a hand-built info` — clone of bias with
    `offset = 1_048_576` (still 32-aligned) → `TensorOutOfBounds`; clone with
    `dimensions[0] = 2_048, dimension_count = 1` (64 Q8_0 blocks = 2176 bytes > 356−288 = 68
    left) → `TensorOutOfBounds`; untouched info still yields its 68 bytes.
14. `deinit frees both arrays and makes every lookup find nothing` — one `deinit` under
    `std.testing.allocator` (its leak/double-free detector is the memory check), then both
    lookups return null.

## 8. Fitness risks

- **no-recursion**: the analyzer's name+`(` token rule fires on `parse` calling
  `gguf_header.parse(`. The `parse_header` / `parse_tensor_info` aliases are mandatory
  (measured: they take `recursive_fns` 1 → 0).
- **assertion-density** (≥ 2.5): every function of ≥ 5 lines needs ~2.6 asserts on average;
  the per-function asserts in section 4 are what clears it (measured 2.596 vs a 2.46 build
  without them). Do not delete asserts "to simplify".
- **explicit-int-sizes**: zero `usize` tokens; `u64` is valid for `@intFromPtr` results and
  slice indices here (measured).
- **tests-never-shrink**: 65 → 80.
- **function-length / line-length**: unchanged (largest function stays 40 lines in existing
  files; new functions are smaller). Keep every line ≤ 98 by hand.
- **isPowerOfTwo(0) panics** — the zero guard ordering above; a misordered version crashes
  two tests (verified mutant).

```fitness-prediction
{"fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.596, "recursive_fns": 0, "tests": 80, "usize_count": 0, "loc": 3383}
```

All values measured by running `fitness/run.sh` on the scratch tree with this exact design
(80/80 tests, all gates green).

## 9. Out of scope

- Do not modify `cursor.zig`, `header.zig`, `metadata.zig`, `tensor_info.zig`,
  `tensor_type.zig`, `builder.zig`, `build.zig`, or any fitness file. Only `src/gguf/file.zig`
  and one test-import block in `src/main.zig`.
- No mmap, no file I/O, no CLI wiring, no real-model reading — that is later tasks.
- No memory-mapping helpers, no key iterators, no typed metadata getters, no "get by type"
  variants, no tensor-data streaming/quant access — just the six public items listed.
- Do not deep-decode array metadata (already raw views), do not sort/validate entries, do not
  check offsets for overlap or monotonicity (GGUF allows gaps/overlap; only bounds are ours).
- Do not replace the aliases with direct `gguf_header.parse(...)` calls (see Fitness risks).
