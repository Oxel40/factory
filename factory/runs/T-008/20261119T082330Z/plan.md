PLAN

# T-008: Model shard names and tensor lookup

## 1. Goal

Add `src/gguf/model_files.zig`: `shard_path` derives the file name of shard `index` from the first
shard's name, and `ModelFiles` + `find_tensor` look a tensor up across a set of parsed shards. No
file I/O, no memory mapping (that is T-018).

## 2. Assumptions

Decided here because the task does not say; none changes the shape of the API.

1. **`count == 1` copies the name verbatim, without validating it.** The task refuses a bad name
   only "while `count > 1`". A one-shard model's path may be anything at all.
2. **The first digit field must read `00001` exactly.** The task says `shard_path` is *given the
   first shard's path* and replaces `-00001-of-...`; so `model-00002-of-00002.gguf` as input is
   `error.InvalidShardName`, not silently renumbered.
3. **The `of-0000N` field is only required to be five ASCII digits, and is copied through
   unchanged.** It is *not* cross-checked against the `count` argument: the task names no error for
   that disagreement, and adding one invents a rule.
4. **`index` has to be a shard of this model: `1 <= index <= count`, else
   `error.InvalidShardIndex`.** The task lists no error for it, and an `assert` on a `pub fn`'s
   argument would turn a documented refusal into a panic, so this adds one error value to the file's
   own `Error` set. It is checked before the name is read.
5. **Guard order (each pinned by a test that trips two guards at once):** `TooManyShards` →
   `InvalidShardIndex` → `PathTooLong` → name validation. Rationale: the request (`count`, `index`)
   is refused before a byte of the name is looked at, and the buffer's capacity before the name's
   shape, because nothing may be written before it is known to fit.
6. **`ModelFiles` is a plain struct** (`File` itself is one): a fixed `[shard_count_max]File` plus a
   `u16` count, with zero-length sentinel defaults so `ModelFiles{}` is a valid empty model. No
   `add`/`deinit` — T-018 owns construction and unmapping.
7. **`find_tensor` calls `gguf_file.find_tensor` and `gguf_file.tensor_data`** rather than
   re-deriving offsets: those are already written and tested, and `parse`'s `check_data` bounds
   every tensor of a parsed `File`, which is the invariant that makes `?Tensor` (no error set) safe.
8. `gguf_builder` is imported test-only, exactly as `src/gguf/file.zig` does.

## 3. Files

| file | purpose |
|---|---|
| `src/gguf/model_files.zig` (new) | shard-name derivation (`shard_path`, `write_shard_digits`), `ModelFiles`, `Tensor`, `find_tensor`, and the in-memory two-shard fixture the tests build with `gguf_builder`. |
| `src/main.zig` (modify) | one added test block: `test { _ = @import("gguf/model_files.zig"); }` — without it Zig compiles none of the new file's tests. Append after the `gguf/file.zig` block. |

Nothing else changes: not `build.zig`, not `file.zig`, `builder.zig`, `tensor_info.zig`.

## 4. Design

Verified by compiling this exact code (production section, 195 lines, plus the tests of §7) in a
scratch copy of this tree; §8 gives the measured fitness numbers. Reproduce it as written.

### Types, constants, limits

```zig
pub const shard_count_max: u16 = 8; // shards; bounds ModelFiles' array and every loop over it
const shard_digits: u8 = 5; // digits of a shard number inside a name
const shard_index_first: []const u8 = "00001"; // the *first* shard's own field, matched verbatim
const shard_of: []const u8 = "-of-"; // between the two digit fields
const shard_extension: []const u8 = ".gguf"; // the GGUF extension
const index_field_offset: u64 = 1; // bytes from the suffix's start to each part
const of_field_offset: u64 = index_field_offset + shard_digits; // 6
const count_field_offset: u64 = of_field_offset + shard_of.len; // 10
const extension_offset: u64 = count_field_offset + shard_digits; // 15
const shard_suffix_bytes: u64 = extension_offset + shard_extension.len; // 20 bytes

pub const Error = error{
    InvalidShardIndex,
    InvalidShardName,
    PathTooLong,
    TooManyShards,
};

pub const ModelFiles = struct {
    files: [shard_count_max]File = @splat(empty_file), // `files[0]` is shard 1
    shard_count: u16 = 0, // how many slots hold a real parsed file
};

const empty_file: File = .{ // an unused slot: zero-length views, never read
    .bytes = &.{},
    .alignment = gguf_file.alignment_default,
    .data_start = 0,
    .entries = &.{},
    .tensors = &.{},
};

pub const Tensor = struct {
    info: TensorInfo, // a copy of the info; its `name` still views the shard's bytes
    data: []const u8, // a view into the same shard's bytes, never a copy
};
```

Every constant above is read by code below; none is decorative. The offsets are derived from the
literal parts, so editing a literal moves the offsets and the 20 with it, and the `comptime` block
below pins 20 against `docs/GGUF.md`'s written name.

Aliases at the top of the file, required by the `no-recursion` fitness function — it resolves a call
by the name it is written under, so a `find_tensor` that wrote `gguf_file.find_tensor(` reads as a
call cycle (`src/gguf/file.zig` does the same thing for `parse`):

```zig
const find_tensor_info = gguf_file.find_tensor;
const find_tensor_data = gguf_file.tensor_data;
```

### `shard_path`

```zig
pub fn shard_path(buffer: []u8, first: []const u8, index: u16, count: u16) Error![]const u8
```

Guards in this order, then the rewrite:

```zig
    if (count > shard_count_max) return error.TooManyShards; // before the name is looked at
    if (index < 1) return error.InvalidShardIndex; // shard numbers in names are 1-based
    if (index > count) return error.InvalidShardIndex; // not a shard of this many shards
    if (@as(u64, buffer.len) < @as(u64, first.len)) return error.PathTooLong; // nothing written

    @memcpy(buffer[0..first.len], first);
    const path: []u8 = buffer[0..first.len]; // a view into `buffer`, as long as `first`

    if (count == 1) return path; // unsplit: no shard field exists to validate or rewrite

    if (@as(u64, first.len) < shard_suffix_bytes) return error.InvalidShardName; // can't fit one
    const suffix_start: u64 = @as(u64, first.len) - shard_suffix_bytes; // cannot underflow
    const suffix: []const u8 = first[@intCast(suffix_start)..];
    if (suffix[0] != '-') return error.InvalidShardName; // the dash that opens the suffix
    if (!std.mem.eql(u8, suffix[index_field_offset..][0..shard_digits], shard_index_first)) {
        return error.InvalidShardName; // only the *first* shard's name is a valid input
    }
    if (!std.mem.eql(u8, suffix[of_field_offset..][0..shard_of.len], shard_of)) {
        return error.InvalidShardName; // not "-of-" between the two fields
    }
    for (suffix[count_field_offset..][0..shard_digits]) |digit| {
        if (digit < '0' or digit > '9') return error.InvalidShardName; // a count field of digits
    }
    if (!std.mem.eql(u8, suffix[extension_offset..][0..shard_extension.len], shard_extension)) {
        return error.InvalidShardName; // the name does not end in ".gguf"
    }

    const digits_start: u64 = suffix_start + index_field_offset;
    write_shard_digits(path[digits_start..][0..shard_digits], index);
    // The field that was rewritten, read back at the offset the suffix says it is at: five digits
    // zero-padded, and `index` <= `shard_count_max` means its only nonzero digit is the last.
    assert(path[digits_start] == '0');
    assert(path[digits_start + shard_digits - 1] == '0' + @as(u8, @truncate(index)));
    // Nothing but that field moved: the extension is still the last five bytes of the answer.
    assert(path[path.len - 1] == shard_extension[shard_extension.len - 1]);
    return path;
```

Why these three asserts and no others (each must be able to fire):

* `path[digits_start] == '0'` and the last-digit one fire if the five digits land one byte off
  (`digits_start` written as `suffix_start` leaves the old final `1` at `digits_start + 4`) or are
  written least-significant-first. They compare the caller's `buffer` against `index`, which nothing
  above them constrains.
* `path[path.len - 1] == 'f'` fires if the rewrite lands on the extension.
* Do **not** add `assert(path.len == first.len)` or `assert(suffix.len == shard_suffix_bytes)`: both
  restate the slice expression two lines above (the pattern the lessons name). The length claim is
  pinned instead by the exact-string expectations in §7's tests.

### `write_shard_digits`

```zig
fn write_shard_digits(target: []u8, value: u16) void {
    assert(target.len == shard_digits); // Precondition: the field width this file writes.
    assert(value >= 1); // Precondition: shard numbers are 1-based, never 0.
    assert(value <= shard_count_max); // Paired: inside the ceiling `shard_path` enforces.
    var number: u16 = value;
    for (0..shard_digits) |position| {
        const reverse: u8 = shard_digits - 1 - @as(u8, @intCast(position)); // last digit first
        target[reverse] = @as(u8, @intCast(number % 10)) + '0';
        number /= 10;
    }
    // Postconditions, and both fire if the digits were written the other way round: with a value
    // under 10 the leading digit is a pad zero and the final one is the value itself.
    assert(target[0] == '0');
    assert(target[target.len - 1] == '0' + @as(u8, @truncate(value)));
}
```

Bounded by `shard_digits` (5) iterations. No `usize` anywhere: the loop is over the `u8`
`shard_digits` and `@intCast` feeds the slice index (`usize_count` is currently 0 tree-wide and this
file keeps it at 0).

### `ModelFiles` and `find_tensor`

```zig
pub fn find_tensor(files: *const ModelFiles, name: []const u8) ?Tensor {
    assert(files.shard_count <= shard_count_max); // Invariant: the count bounds the fixed array.
    for (files.files[0..files.shard_count]) |*shard| {
        const info: TensorInfo = find_tensor_info(shard, name) orelse continue;
        // `parse` refused any tensor whose bytes ran past the buffer it was handed, so this
        // re-check cannot fail for a `File` that came from it: a hand-assembled one out of
        // bounds is a programmer error, and `?Tensor` has no error to report in any case.
        const data: []const u8 = find_tensor_data(shard, &info) catch unreachable;
        assert(std.mem.eql(u8, info.name, name)); // The info answers the name that was asked.
        // Both halves of the answer are views into *this* shard's bytes, the same non-copy
        // guarantee `gguf_file.parse` makes: nothing here is a copy, and nothing points into a
        // different shard. The upper bound is what a wrong shard would trip.
        const bytes_end: u64 = @intFromPtr(shard.bytes.ptr) + @as(u64, shard.bytes.len);
        assert(@intFromPtr(info.name.ptr) < bytes_end); // the name, inside this shard ...
        assert(@intFromPtr(data.ptr) + @as(u64, data.len) <= bytes_end); // ... and all of `data`
        return .{ .info = info, .data = data };
    }
    return null; // Negative space: no shard of this model holds this name.
}
```

* The loop is bounded by `shard_count_max` slots; `shard_count` is the count the caller sets, and
  the entry assert is the paired bound on the slice `files.files[0..files.shard_count]`.
* `catch unreachable` is deliberate, and is the only judgment call in this plan: the task fixes the
  return type at `?Tensor`, and the error it would report (`TensorOutOfBounds`, from
  `tensor_data`'s hand-built-`File` re-check) cannot occur for a `File` that came out of
  `gguf_file.parse` — `check_data` bounds every tensor at parse time. That is a programmer error,
  which TigerStyle allows to be asserted; the doc comment on `ModelFiles` states the precondition
  ("every one of them comes from `gguf_file.parse`"). The alternative — mapping the failure to
  `null` — would hide a corrupt model behind "no such tensor".
* `data` borrows the shard's bytes, which in T-018 are a memory map owned by `ModelFiles`; the doc
  comments on `ModelFiles`, `Tensor` and `find_tensor` all say the caller must keep them alive.

### comptime block

```zig
comptime {
    // The offsets above are the shape `docs/GGUF.md` writes down, and they are what the guards
    // slice by: a part moved in one of the literals moves the length with it, and the 20 below is
    // the length of the name in that document, counted, not derived.
    assert(shard_suffix_bytes == 20);
    assert(shard_index_first.len == shard_digits); // the field really is five digits wide
    assert(shard_of.len == 4); // the "-of-" between the two fields
    assert(shard_extension.len == 5); // and the extension
    // Every index this limit allows fits the five digits of a name, and every slot fits the
    // `u16` that counts them in `ModelFiles` and in `shard_path`.
    assert(@as(u64, shard_count_max) <= 99_999);
    assert(shard_count_max <= std.math.maxInt(u16)); // the width `shard_path` and `ModelFiles`
}
```

Each pins a literal against a separate constant (the shape the lessons allow); none compares a
constant with its own value.

## 5. Template

* `src/gguf/file.zig` — file layout overall: doc comment stating the invariants, `Error` union,
  the aliases-around-imports trick (`parse_header`, `parse_tensor_info`), `find_tensor`/`find_entry`
  as linear "first match wins" searches with the `for (x[0..index]) assert(!eql(...))` postcondition
  style, and the `acceptance_*`/`many_*` byte-map constants with `assert(builder.position == ...)`
  for the fixtures.
* `src/gguf/file.zig:build_acceptance` — the test helper shape to copy: takes the caller's buffer,
  drives `gguf_builder.Builder`, asserts `builder.position` against a counted constant, returns
  `builder.finish(alignment, data)`. §7's `build_first_shard`/`build_second_shard` copy it.
* `src/gguf/tensor_info.zig:write_info` — paired pre/postcondition asserts inside a small writer.

## 6. Steps

1. Create `src/gguf/model_files.zig` with the header doc comment, imports, aliases, constants,
   `comptime` block, `Error`, `ModelFiles`, `empty_file` and `Tensor` from §4. Check:
   `zig build` compiles it once `main.zig` references it (step 2), `zig fmt src` reports no change.
2. Add `test { _ = @import("gguf/model_files.zig"); }` to `src/main.zig`, after the `gguf/file.zig`
   block. Check: `zig build test` still passes (no tests in the new file yet).
3. Add `shard_path` and `write_shard_digits` exactly as §4. Check: `zig build` passes; every line
   ≤ 98 columns (`awk 'length > 98' src/gguf/model_files.zig` prints nothing — `zig fmt` does not
   wrap long lines).
4. Add the fixture constants of §7 (byte maps, names, salts) and the three test helpers
   (`build_first_shard`, `build_second_shard`, `write_data`). Check: the `comptime` fixture block
   compiles, which is what proves 207, 184, 224 and 192.
5. Add the seven `shard_path` tests of §7. Check: `zig build test` passes, 7 new test names run
   (`zig build test --test-name-prefix` is not available; run
   `zig build test 2>&1 | tail -3` and read the pass count: 102 + 10 = 112 total test
   declarations with `main.zig`'s import — see §8's measured 106, which counts `test` blocks
   differently; the count that matters is `tests` in `fitness/run.sh`).
6. Add the three `find_tensor` tests of §7. Check: `zig build test` passes, and
   `zig build test --summary all` shows no leak (the fixtures use `std.testing.allocator` with
   `defer gguf_file.deinit(...)`).
7. Run `fitness/run.sh . "$TMPDIR/fit"`; every gate passes and `usize_count` is still 0,
   `recursive_fns` 0, `swallowed_errors` 0, `unbounded_loops` 0.
8. No mutant runs in the implementer's round; §7 already names the negative and ordering cases.

## 7. Tests

Eleven test declarations (ten in `model_files.zig`, one `@import` in `main.zig`). All the byte
numbers below were **measured** by compiling this plan's code, not hand-computed.

Fixtures, as `const`s at the top of the test section (units: bytes):

```
entry_bytes          = 8 + 20 + 4 + (8 + 8) = 48   // "general.architecture" = "qwen4exp"
weight_info_bytes    = 8 + 10 + 4 + 2*8 + 4 + 8 = 50   // "blk.weight", 2 dims
bias_info_bytes      = 8 + 8 + 4 + 8 + 4 + 8 = 40      // "blk.bias", 1 dim
shared_info_bytes    = 8 + 13 + 4 + 8 + 4 + 8 = 45     // "shared.weight", 1 dim
embd_info_bytes      = 8 + 27 + 4 + 2*8 + 4 + 8 = 67   // "per_layer_token_embd.weight"
first_infos_bytes    = 24 + 48 + (50 + 40 + 45) = 207  // shard 0: header + 1 entry + 3 infos
second_infos_bytes   = 24 + 48 + (67 + 45) = 184       // shard 1: header + 1 entry + 2 infos
weight_bytes         = 288   // "blk.weight": 2 Q4_K rows of one 256-element block (2 x 144)
bias_bytes           = 68    // "blk.bias": 2 Q8_0 blocks (2 x 34)
first_shared_offset  = 384   // 288 + 68 = 356 rounded up to 32; 28 bytes of alignment padding
first_shared_bytes   = 102   // shard 0's "shared.weight": 3 Q8_0 blocks (3 x 34)
embd_bytes           = 72    // 4 IQ4_NL blocks of 32 elements (4 x 18)
second_shared_offset = 64    // past the embedding, a multiple of 32
second_shared_bytes  = 34    // shard 1's "shared.weight": 1 Q8_0 block
first_data_bytes     = 384 + 102 = 486
second_data_bytes    = 64 + 34 = 98
```

`comptime` block over the fixtures: `assert(first_infos_bytes == 207);
assert(second_infos_bytes == 184); assert(first_infos_bytes % 32 == 15); assert(second_infos_bytes
% 32 == 24); assert(weight_bytes + bias_bytes < first_shared_offset); assert(first_data_bytes ==
first_shared_offset + first_shared_bytes);` — the two residues are what make the data starts 224
and 192, and the strict `<` names the padding as padding.

Helpers (each 5+ lines, so 2 asserts each):

* `build_first_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8` —
  `Builder.init(buffer, 3, 1)` (tensor count first), one `add_string`, three `add_tensor`s
  (`"blk.weight"` q4_k `{256,2}` @0, `"blk.bias"` q8_0 `{64}` @288, `"shared.weight"` q8_0 `{96}`
  @384), `assert(builder.position == first_infos_bytes)` (a postcondition on the bytes the writer
  built), then `builder.finish(gguf_file.alignment_default, data)`. Precondition:
  `assert(@as(u64, data.len) == first_data_bytes);`
* `build_second_shard(buffer, data)` — same with `init(buffer, 2, 1)`,
  `"per_layer_token_embd.weight"` iq4_nl `{32,4}` @0 and `"shared.weight"` q8_0 `{32}` @64,
  `assert(builder.position == second_infos_bytes)`.
* `write_data(target: []u8, salt: u64) void` — `target[i] = @truncate(i + salt)`; shard 0 uses
  salt 1, shard 1 salt 200, so no byte range of one shard equals one of the other. Asserts:
  `target.len > 0` (a zero-length section would make every `expectEqualSlices` pass vacuously) and
  `target[0] == @as(u8, @truncate(salt))`.

### `shard_path`

1. `test "shard 1 and shard 2 of a two-shard name"` — `"model-00001-of-00002.gguf"` (25 bytes):
   index 1 → the identical 25 bytes; index 2 → `"model-00002-of-00002.gguf"` (exact-string
   comparison, which is what pins the digit positions). Asserts the result is the caller's buffer
   (`@intFromPtr(&buffer) == @intFromPtr(two.ptr)`), `two.len == first.len` (a rewrite, not an
   append), the 6-byte prefix `"model-"` and the 14 bytes from `digits + 5` on are unchanged, and
   that the field itself changed: `two[10] == '2'`, `two[6] == '0'`.
2. `test "the last shard of an 8-shard name keeps the count field verbatim"` —
   `"dir/sub/Qwen3.8-IQ3_S-00001-of-00008.gguf"` (41 bytes), index 8, count 8 →
   `"...-00008-of-00008.gguf"`; then indices `1, 2, 7, shard_count_max`, each expecting
   `path[digits + 4] == '0' + index` with `digits = first.len - shard_suffix_bytes +
   index_field_offset` (= 22 here) and the tail from `digits + 5` unchanged. The `of-00008` group is
   never rewritten, which is assumption 3 stated as a test.
3. `test "a non-split name with count 1 is returned unchanged, split or not"` —
   `"Qwen3.8-IQ3_S.gguf"` copies through (the same name is `InvalidShardName` for `count == 2`, which
   test 4 asserts); `"model-00001-of-00003.gguf"` with `count == 1, index == 1` is copied
   unchanged, including its digits — nothing validates or rewrites a field a one-shard model does
   not have; `""` with `count == 1` gives a zero-length answer, not an error.
4. `test "a malformed split name is InvalidShardName"` — a table of names, each failing exactly one
   clause, every one with `index 2, count 2` and a `buffer` longer than the name
   (`assert(@as(u64, name.len) < buffer.len)` so the capacity guard is provably not the reason):
   `"model.gguf"` (no field), `""` (shorter than the 20-byte pattern),
   `"model.ggufx.gg"`, `"model-0001-of-00002.gguf"` (four digits),
   `"model-0002-of-00002.gguf"` (**the second shard's own name is not a valid input** — assumption
   2), `"model-10000-of-00002.gguf"`, `"model-00001_of_00002.gguf"`,
   `"model-00001-of-0000x.gguf"`, `"model-00001-of-xxxxx.gguf"`,
   `"model-00001-of-00002.gguf."` (something after the extension),
   `"_00001-of-00002.gguf"` (20 bytes, wrong opening byte), `"-0001-of-00002.gguf"` (19 bytes).
   Then the positive edge: `"-00001-of-00002.gguf"` alone (`assert(...len == 20)`) is a valid name
   with an empty prefix → `"-00002-of-00002.gguf"`.
5. `test "count over shard_count_max is TooManyShards, before the name is read"` — counts
   `shard_count_max + 1, 9, 100, maxInt(u16)`, each **with the malformed name `"model.gguf"`**, and
   the expected error is `TooManyShards`: that input trips the count guard and the name guard, so
   this pins the order, not just the existence. `assert(count > shard_count_max)` per case is the
   negative space. Then `"model-00001-of-00008.gguf"` at `count == shard_count_max` parses and
   index `shard_count_max` yields `"model-00008-of-00008.gguf"` (inclusive ceiling), while
   `count == shard_count_max + 1` on that same valid name is `TooManyShards`.
6. `test "an index that is not a shard of this model is InvalidShardIndex"` — a *well-formed* name
   every time (`"model-00001-of-00002.gguf"`), so only the index can refuse: `0`, `3`, `65_535` with
   `count 2`, on a buffer pre-filled with `0xa5` and then `expectEqual(@as(u8, 0xa5), buffer[0])` —
   the refused call wrote nothing. Plus `"x.gguf"` with `index 2, count 1` (the index guard runs
   before the `count == 1` copy), and `"x.gguf"` with `index 3, count 2` → `InvalidShardIndex`, not
   `InvalidShardName`: both guards apply and the index is first.
7. `test "a buffer shorter than the path is PathTooLong, before the name is read"` — a 25-byte
   buffer holds `"model-00001-of-00002.gguf"` and yields `"model-00002-of-00002.gguf"`; a 24-byte
   one (the acceptance case, "one byte short") is `PathTooLong` and, pre-filled with `0xa5`, is
   asserted to have written nothing. Then the ordering case: a malformed `"model.gguf"` **and** a
   4-byte buffer → `PathTooLong` (capacity first, not `InvalidShardName`). Then every length
   `0..=25` for that name with `count == 1`: lengths ≥ 25 give a 25-byte answer, every shorter one
   gives `PathTooLong` (the boundary is the exact fit, not "room to spare").

### `find_tensor`

All three build shard 0 and shard 1 in stack buffers (`first_buffer` is
`first_infos_bytes + 32 + first_data_bytes` = 743 bytes, `second_buffer` is
`second_infos_bytes + 32 + second_data_bytes` = 314 — the 32 is the widest padding the alignment can
need) with the buffers pre-filled `0xa5`, parse both with `std.testing.allocator` and
`defer gguf_file.deinit(...)`, then set `files.files[0]`, `files.files[1]`, `files.shard_count = 2`.
Each test asserts `first_file.data_start == 224` and `second_file.data_start == 192` — the fixture
shape, derived from the 207/184 residues, independent of `find_tensor`.

8. `test "find_tensor finds a tensor in each of two shards and its data is that shard's bytes"` —
   over three cases (`"blk.weight"` → `first_data[0..288]`, `"blk.bias"` →
   `first_data[288..356]`, `"per_layer_token_embd.weight"` → `second_data[0..72]`): the lookup is
   non-null, `found.info.name` equals the name, and
   `expectEqualSlices(u8, case.data, found.data)` — the bytes are what the builder wrote, byte for
   byte, so a `data` slice built from the wrong offset or the wrong shard fails here. Then the view
   claims: the embedding's `data.ptr == @intFromPtr(second_bytes.ptr) + 192` and the weight's
   `== @intFromPtr(first_bytes.ptr) + 224`, i.e. the answer points into the *other* file's buffer,
   at that shard's own `data_start` plus its offset — this is the negative-space half of "searches
   every shard in order": shard 0's buffer is not silently used for shard 1's tensor.
9. `test "find_tensor takes the earlier shard when two shards hold the same name"` —
   `"shared.weight"` is in both shards, at different offsets and sizes. Built in **both orders**:
   `files = {first, second}` must return the shard-0 copy
   (`info.offset == first_shared_offset == 384`, `data` equals `first_data[384..486]`), and
   `files = {second, first}` must return the shard-1 copy (`offset == 64`, `data` equals
   `second_data[64..98]`). Without the reversed array, a search that scanned the shards backwards
   would pass; the two orders break the symmetry in both directions.
10. `test "find_tensor returns null for a name no shard holds"` — near misses against the two-shard
    fixture, each expected `null`: `""`, `"blk"`, `"blk.weightx"`, `"blk.bia"`, `"BLK.WEIGHT"`
    (wrong case), `"per_layer_token_embd.weight."` (one byte past a real name),
    `"shared.weigh"` (a prefix of a name in **both** shards), `"general.architecture"` (an entry key,
    not a tensor name). Then the empty-model case: `var empty: ModelFiles = .{}` with
    `expectEqual(@as(u16, 0), empty.shard_count)` and `null` for `"blk.weight"` and for `""` — the
    names that the fixture does hold are absent when no shard is registered, which is what makes
    "zero iterations" a tested path rather than an untested one. Then one shard only
    (`shard_count = 1`, holding shard 0): `"per_layer_token_embd.weight"` (which exists in shard 1)
    is `null`, while `"blk.bias"` is found with its 68 bytes.

## 8. Fitness risks

Measured in this session on a scratch copy of the current tree (`$TMPDIR/base`), with
`fitness/run.sh` — baseline first, then with this plan's code:

| metric | baseline | predicted (measured on the prototype) |
|---|---|---|
| `tests` | 95 | 106 |
| `assert_density` | 2.5538 | 2.5915 |
| `fn_lines_max` | 40 | 40 (this plan's longest function is `shard_path` at 40) |
| `line_length_max` | 98 | 98 (no line exceeds 98 in the prototype; `zig fmt` does not wrap) |
| `loc` | 4370 | 4928 (new file: 195 production + 359 test lines) |
| `files` / `functions` / `density_functions` | 9 / 82 / 65 | 10 / 88 / 71 |
| `usize_count` | 0 | 0 |
| `allocation_sites` | 2 | 2 |
| `recursive_fns`, `unbounded_loops`, `swallowed_errors`, `todo_count`, `parse_errors` | 0 | 0 |

Risks and how the plan avoids them:

* **`no-recursion`**: naming the lookup `find_tensor` while calling `gguf_file.find_tensor(` is read
  as a call cycle by the analyzer. The aliases (`find_tensor_info`, `find_tensor_data`) are required,
  not stylistic. Measured: `recursive_fns 0`.
* **`tests-never-shrink`**: satisfied (+10, +11 counted with `main.zig`'s import block).
* **`assertion-density`**: new functions carry 3–5 asserts each, so density rises. Do not add
  restatement asserts to raise it further — §4 names the two that must *not* be written.
* **`line-length` / `function-length`**: `shard_path` is 40 lines, at the current tree maximum; if it
  grows (e.g. a helper inlined), split the name validation into a leaf helper rather than nesting.
  Keep every line ≤ 98 by hand; `zig fmt` will not do it.
* **`explicit-int-sizes` (advisory)**: keeping `usize_count` at 0 means `@intCast` at the slice
  indices rather than `usize` locals.
* **`handled-errors`**: `catch unreachable` is not a swallowed error (the gate looks for
  `catch {}`/`catch |_| {}`), but it is the one place a reviewer may push back on; the doc comments
  state why it cannot happen. If the evaluator insists on an error path, the fallback is to keep
  `?Tensor` and re-check the bounds here with the `check_data` arithmetic, returning `null` — at the
  cost of hiding a corrupt model.
* Leaks: the `find_tensor` tests use `std.testing.allocator` for `parse` and `defer deinit`; a
  missing `deinit` fails those tests, not a gate.

```fitness-prediction
{"fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.5915, "tests": 106, "loc": 4928, "usize_count": 0, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0}
```

Checks actually run in this session: `zig build test` on the full prototype (all tests pass), and
`fitness/run.sh` on both the untouched copy (baseline) and the prototype (the predicted column).
Not run: mutation passes (the evaluator's job, and §7 names the ordering and operand cases it
should look for).

## 9. Out of scope

* **No file I/O at all**: no `open`, `close`, `std.Io.File`, `MemoryMap`, `Dir`, path existence or
  `split.no`/`split.count`/`split.tensors.count` metadata reading. That is T-018. Do not write a
  `shard_paths` iterator, a `ModelFiles.open`, or a `deinit`/`close` for `ModelFiles`.
* No changes to `src/gguf/file.zig`, `builder.zig`, `header.zig`, `tensor_info.zig`,
  `tensor_type.zig`, `metadata.zig`, `cursor.zig`, `src/model/config.zig`, `build.zig`,
  `build.zig.zon`, `fitness/**`, `docs/**`.
* No CLI work (T-010), nothing that reads the real 83.6 GB model, no `bench/`.
* Do not cross-check the name's `of-0000N` group against `count`, do not validate the shard
  *prefix*, and do not accept a non-`00001` first field (assumption 2) — inventing those rules adds
  errors the task does not name.
* Do not add `shard_count_max` validation inside `ModelFiles` beyond the entry assert in
  `find_tensor`, and do not make `ModelFiles` allocate (the array is fixed at `shard_count_max`).
* No TODO/FIXME markers (gate `todo-markers`); deferred work belongs in `BACKLOG.md`, which this
  task must not touch.
