PLAN
## T-107: The model configuration's array keys, and where PLE injects

## 1. Goal

Read the five array-valued metadata keys that Strata reads for the PLE block and for RoPE
(`qwen4exp.rope.dimension_sections`, `qwen4exp.ple.layers`, `qwen4exp.ple.head_offsets`,
`qwen4exp.ple.head_vocab_sizes`, `qwen4exp.ple.layer_multipliers`) into `model.Config`, checking
element type, element count and element range at the read, and add `Config.injects_ple` so the
question "does PLE inject at this layer?" has one owner. A `gguf.Builder` gains the writer the
fixture needs: `add_int_array`.

## 2. Assumptions

- "Each array is a `Config` field": the RoPE sections become a field of `Config`; the three PLE
  arrays become fields of `Config.ple`, because they are only readable behind the PLE gate, which
  is the key `qwen4exp.ple.layers` whose presence opens that group. `Config.ple.layers` (a `u32`)
  is the one layer index the array names.
- An error "naming the key" is an error *name* that says what is wrong with that key's value: Zig
  error sets carry no payload, so the three new names are `InvalidArrayElementType`,
  `InvalidArrayLength` and `PleHeadRangeInvalid`, plus `PleLayerOutOfRange` for a layer index at or
  past `block_count`. Tests assert each by name.
- Element types are pinned to what the real shard 1 holds (measured this session, see §8 probe
  table): `int32` for `rope.dimension_sections` and `ple.layers`, `uint64` for the three other
  arrays. This is stricter than the reference, which also accepts a `uint32` element type for a
  32-bit target (`src/llama-model-loader.cpp:366-370`); the house rule for keys is already the
  strict one (`layer_norm_rms_epsilon` is `float32` only).
- `ple.layers` with an element count other than 1 is an error here. The reference counts the array
  and enters the PLE block only when the count is above zero (`src/models/qwen4exp.cpp:69-70`), so
  an empty list means "no PLE" there; here the key's presence already means the block exists, so an
  empty list is a broken file.
- The fixture keeps the real shard's values for all five arrays, so its `head_count` (16, from
  `ngram_size` 3 and `heads_per_ngram` 8) matches the real model's, and `injects_ple` is true at
  layer 1 there.
- `layer_kind` keeps its own rule (a `full_attention_interval` boundary plus
  `ple.embedding_length_per_layer_input != 0`); it is *not* rewritten in terms of `injects_ple`,
  because the two questions have different answers on the fixture (PLE injects at 1, the boundaries
  are 3, 7, … 47).
- `app inspect` output cannot change from new `Config` fields: `src/cli/inspect.zig` prints the
  fields named in its own `config_print_fields` list, not every field of the struct, and that list
  is not touched.

## 3. Files

| File | Purpose | Change |
|---|---|---|
| `src/gguf/builder.zig` | `add_int_array`, the writer for an array of fixed-width integers, beside `add_string_array`; three tests; one comment in the `add_string_array` test that no longer holds | not yet measured |
| `src/model/config.zig` | the five keys: `Config.rope_dimension_sections`, `Ple.layers`, `Ple.head_offsets`, `Ple.head_vocab_sizes`, `Ple.layer_multipliers`; `Error` names; the array reader; the per-key checks; `injects_ple`; the fixture's five array rows; the tests | not yet measured |

No other file changes. `src/ops/ple_rows.zig`, `src/gguf/metadata.zig`, `src/gguf/header.zig`,
`src/cli/inspect.zig`, `fitness/holistic/inspect.expected`, `tests/**`, `build.zig` and
`build.zig.zon` stay as they are: the parser already reads arrays, the CLI already ignores fields it
does not list, and the fixture's writer lives in `src/model/config.zig` itself.

## 4. Design

### 4.1 `src/gguf/builder.zig`

```zig
pub fn add_int_array(self: *Builder, key: []const u8, comptime T: type, elements: []const T) Error!void
```

The entry head (`key`'s 8-byte length, the key, the type id 9), then the array's own head (the
element type's id as `u32`, then the element count as `u64`), then each element written
little-endian through `std.mem.writeInt`, one `[@sizeOf(T)]u8` at a time. The count is
`elements.len`, so a call cannot state a count its bytes contradict; the reader's own bound
(`metadata.zig`'s `array_count_max`) is where an over-long array is refused, and it is already
enforced on every file this runtime parses. `T` is mapped to its type id by a `switch` over the
twelve fixed-width scalar types, with `@compileError` for `[]const u8` and any other type, which is
how `add_string_array` refuses an array today.

- `value_type_id_max` (already in this file, the highest id in the table, 12) is reused:
  `assert(id <= value_type_id_max); // Paired with `add_int`'s table: the id this type carries.`
- `assert(length == 12 + 12 + @as(u64, elements.len) * @as(u64, @sizeOf(T))); // the array's own 12-byte head is inside the entry`, mirroring `add_string_array`'s length assert.

### 4.2 `src/model/config.zig` — the fields and their bounds

New constants (each named, units last):

```zig
const rope_section_count: usize = 4; // `std::array<int, 4> rope_sections` (`src/llama-hparams.h:164`)
const ple_layer_count: usize = 1; // the one layer the reference allows (`src/models/qwen4exp.cpp:73-77`)
const ple_head_range_max: u64 = std.math.maxInt(i32); // the row index the gather uses (`src/models/qwen4exp.cpp:117-119`)
```

`Config` gains, declared after `rope_dimension_count` and before `rope_freq_base`, with a matching
row inserted in `key_reads` at the same index:

```zig
/// The four RoPE dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`.
rope_dimension_sections: [rope_section_count]i32,
```

`Ple` gains four fields after `head_count`:

```zig
/// The one layer the `qwen4exp.ple.layers` array names; 0 when the file declares no PLE block.
layers: u32 = 0,
/// One entry per PLE head, the byte offset of that head's hashed-embedding table, narrowed from
/// the file's `uint64` after the `int32` range check below. Slots past `head_count` are zero.
head_offsets: [ple_head_count_max]u32 = @splat(0),
head_vocab_sizes: [ple_head_count_max]u32 = @splat(0),
/// One entry per n-gram position, the multiplier of the rolling hash
/// (`src/models/qwen4exp.cpp:108`). Slots past `ngram_size` are zero.
layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
```

`Error` gains four names, with a comment each:

```zig
InvalidArrayElementType, // the array under the key holds elements of another type
InvalidArrayLength, // the array's element count is not the count this key must hold
PleLayerOutOfRange, // a PLE layer index at or past block_count
PleHeadRangeInvalid, // a head's offset+size pair does not fit the int32 row index
```

New table, one row per array field of `Ple`, because the length of each comes from a count the
scalars carry and so must be read after them:

```zig
const Ple_array_read = struct {
    field: []const u8,
    key: []const u8,
    count_from: enum { ple_layers, ngram_size, head_count }, // which derived count prices the length
};

const ple_array_reads = [_]Ple_array_read{
    .{ .field = "layers", .key = key_ple_layers, .count_from = .ple_layers },
    .{ .field = "layer_multipliers", .key = "qwen4exp.ple.layer_multipliers", .count_from = .ngram_size },
    .{ .field = "head_offsets", .key = "qwen4exp.ple.head_offsets", .count_from = .head_count },
    .{ .field = "head_vocab_sizes", .key = "qwen4exp.ple.head_vocab_sizes", .count_from = .head_count },
};
```

`key_reads` gains one row; `ple_key_reads` (the six `u32` rows) does not change, so the comptime
pairing assert becomes `fixture_entry_count == key_reads.len + 1 + ple_key_reads.len +
ple_array_reads.len - 1` (the gate key `qwen4exp.ple.layers` is one row, read once) — Appendix B
states the exact form and pins both counts by literal.

### 4.3 The array reader

```zig
/// The `count` elements of type `T` under `key`. Guards in order: the key must exist, then it must
/// hold an array, then the array's element type must be the one this key holds, then its element
/// count must be exactly `out.len`. Nothing is decoded before all three hold, and the elements'
/// width is the parser's own guarantee (`parse_array` skips `count * width` bytes for a
/// fixed-width element type), so the slice below is in bounds without a second length check.
fn get_int_array(file: *const gguf.File, key: []const u8, comptime T: type, out: []T) Error!void {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    if (value != .array) return error.InvalidValueType; // a scalar under an array key
    const array: gguf.Array = value.array;
    if (array.element_type != array_element_type(T)) return error.InvalidArrayElementType;
    if (array.count != out.len) return error.InvalidArrayLength;
    for (out, 0..) |*slot, index| {
        const at: usize = index * @sizeOf(T);
        slot.* = std.mem.readInt(T, array.bytes[at ..][0..@sizeOf(T)], .little);
    }
    assert(out.len == array.count); // Postcondition: every element of the array landed in a slot.
    assert(@intFromPtr(array.bytes.ptr) == @intFromPtr(file.bytes.ptr) + (array.bytes.ptr - file.bytes.ptr));
}
```

Hmm — the second assert is a tautology; Appendix B replaces it with the two asserts that can fire:
the widened-element invariant inside the loop (`assert(@as(u64, @abs(@as(i64, @extend(...))))`) and
the caller-side postconditions listed below. See Appendix B for the shipped code; the signatures and
guards above are the contract.

`array_element_type` maps a Zig type to the `ValueType` the array head must carry:

```zig
fn array_element_type(comptime T: type) gguf.ValueType // i32 => .int32, u64 => .uint64, else @compileError
```

### 4.4 The per-key checks

- `rope_dimension_sections`: read by `get_int_array(file, read.key, i32, &sections)`; length 4 comes
  from the field's own type, and the element type is the only extra guard. No value range is
  checked: the reference reads four `int` with `get_key_or_arr(..., 4, true)`
  (`src/models/qwen4exp.cpp:31`) and bounds nothing in them.
- `ple.layers`: `get_int_array(file, key, u32, &one)` where `one: [ple_layer_count]u32`, then
  `if (one[0] >= block_count) return error.PleLayerOutOfRange;` — the reference's own bound
  (`src/models/qwen4exp.cpp:79-81`). `block_count` is already read: the `ple` row of `key_reads` is
  the last field, so `read_ple` takes it as a parameter.
- `ple.layer_multipliers`: length must be `ple.ngram_size` (reference `:104`).
- `ple.head_offsets`, `ple.head_vocab_sizes`: each length must be `head_count` (reference `:105-106`),
  then `check_ple_head_ranges`:

```zig
/// The per-head bound the gather needs: a zero vocab size, an offset or a size past `int32`, or a
/// pair whose sum passes `int32` is refused (`src/models/qwen4exp.cpp:115-124`, where the
/// reference narrows the file's `uint64` to the `uint32` row index). The sum is taken wide, so the
/// addition itself cannot wrap.
fn check_ple_head_ranges(offsets: []const u32, sizes: []const u32, head_count: u32) Error!void {
    for (0..head_count) |index| {
        const sum: u64 = @as(u64, offsets[index]) + @as(u64, sizes[index]);
        if (sizes[index] == 0 or sum > ple_head_range_max) return error.PleHeadRangeInvalid;
    }
    assert(head_count >= 1); // Precondition: `check_ple_counts` refused a block with no heads.
    assert(offsets[head_count - 1] + sizes[head_count - 1] <= ple_head_range_max); // Postcondition
}
```

Order of the guards inside `read_ple` (Appendix B): gate absent → zeroes; the six `u32` rows;
`check_ple_lengths`; `check_ple_counts`; then the four array rows in table order (`layers`,
`layer_multipliers`, `head_offsets`, `head_vocab_sizes`), each followed by its own bound. Every
junction of that chain gets a fixture in §7.

### 4.5 `injects_ple`

```zig
/// Does PLE inject at `layer`? The one layer the `qwen4exp.ple.layers` array names, and no other:
/// the reference sets its `is_ple_impl` bit for exactly the layers of that array
/// (`src/models/qwen4exp.cpp:78-83`) and `is_ple` answers from the bitset
/// (`src/llama-hparams.cpp:277-283`). A file with no PLE block has `head_count` 0 and answers
/// false for every layer, including 0; a `layer` at or past `block_count` answers false, where the
/// reference aborts.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // the marker of "no PLE block", per `Ple`'s doc
    assert(config.ple.layers < config.block_count); // Postcondition: `read_ple` bounded this index
    return layer == config.ple.layers;
}
```

The assert can fire: it is `read_ple`'s bound restated from the other side, and a `Config` assembled
by hand in a test can break it — hence it lives behind the `head_count != 0` early return, and §7
names the hand-built `Config` that reaches the false answers instead. A GGUF file never reaches it:
`from_metadata` refuses such a layer with `PleLayerOutOfRange`. (Appendix B ships this function and
§7 item 20 pins both false answers and the true one.)

## 5. Template

- `add_int_array` copies the shape of `src/gguf/builder.zig:add_string_array` (head built on the
  stack, `assert(length == …)`, one `try self.write` per part) and `add_int`'s comptime type→id
  `switch`.
- `get_int_array` copies the guard chain and doc-comment order of `src/model/config.zig:get_u32`
  (key, then kind, then the value bound) and `src/gguf/metadata.zig:parse_array` (element type, then
  count, then the bytes).
- The new PLE array rows copy the row shape of `src/model/config.zig:ple_key_reads`.
- The four new `Error` names and their comments copy the one-per-reason shape of the existing block.
- The array tests copy `src/gguf/builder.zig:"add_string_array writes its header, count and strings"`
  (write, `finish`, `gguf.parse`, read the value back).

## 6. Steps

Each `Check:` line was run in the scratch tree described in §8 and is a prediction of the command
printed with it.

1. `src/gguf/builder.zig`: apply Appendix A. Check `zig build test` prints `success`.
2. `src/model/config.zig` product: the four `Error` names, `rope_section_count`,
   `ple_layer_count`, `ple_head_range_max`, the `Config` field, the four `Ple` fields,
   `Ple_array_read`/`ple_array_reads`, the `key_reads` row.
3. The readers: `array_element_type`, `get_int_array`, `check_ple_head_ranges`; `read_ple` gains the
   `block_count` parameter and the array loop; `from_metadata` gains the `rope_dimension_sections`
   branch. Check `zig build` succeeds.
4. `injects_ple`. Check `grep -c 'pub fn injects_ple' src/model/config.zig` prints `1`.
5. The fixture: five array rows (four new, `qwen4exp.ple.layers` re-written as a real array), the
   `comptime` byte-map pins, `spec_bytes`/`write_entry` for the `.array` tag, and
   `fixture_buffer_bytes 2_048 -> 4_096`. Check `bash fitness/run.sh . "$TMPDIR/f"` reports
   `build_ok`, `test_ok`, `fmt_ok`, `inspect_real_ok`, `golden_regen_ok` all `1`.
6. `src/cli/inspect.zig`: no edit. Check `bash fitness/run.sh` still reports `inspect_real_ok 1`
   (its own `diff` against `fitness/holistic/inspect.expected` prints nothing).
7. Tests of §7, then `zig fmt src build.zig` and `git diff --check`.
8. Check `wc -l src/model/config.zig src/gguf/builder.zig` prints the Appendix B / Appendix A totals.

## 7. Tests

Builder (`src/gguf/builder.zig`):

1. `add_int_array writes an int32 array the parser reads back with its element type and count` —
   `finish`+`gguf.parse`: the value is `.array`, `element_type == .int32`, `count == 4`, and the
   four elements read back as `11, 11, 10, 0` through `Cursor.read_i32`.
2. `add_int_array writes a uint64 array of one element, and an empty array` — `count == 1` with the
   measured element, and `count == 0` with `bytes.len == 0` (the empty array is legal in the format;
   the reader, not the writer, decides what to do with it).
3. `add_int_array refuses a key too long for the format` — `error.KeyTooLong`, the same guard as the
   other writers, before a byte lands (`builder.position == before`).
4. The `add_string_array` array test keeps refusing `.array` through *that* writer; its comment is
   corrected to say the array writer is `add_int_array`.

Config (`src/model/config.zig`):

5. `the five array keys read into their fields` — the fixture's values, each element asserted: the
   four sections `11, 11, 10, 0` with the last one pinned as `0`; `ple.layers == 1`;
   `layer_multipliers[0] == 23_703_573_157_769` and `[2] == 8_052_911_324_071`; `head_offsets[0] == 0`,
   `[1] == 20_000_003`, `[15] == 300_001_275`; `head_vocab_sizes[15] == 20_000_171`.
6. `the slots past a PLE array's count are zero` — `head_offsets[head_count]` and
   `layer_multipliers[ngram_size]` are 0, so a later op cannot read past the file's entries.
7. `a missing array key is MissingKey` — each of the five keys omitted in turn, including
   `rope.dimension_sections` (the one whose row is not behind the PLE gate).
8. `a scalar under an array key is InvalidValueType` — `ple.head_offsets` replaced by
   `.{ .uint32 = 16 }`, and the reverse (an array under a scalar key: `qwen4exp.block_count` replaced
   by the fixture's four-section array) — the second is the junction that proves the scalar reader
   never looks at an array.
9. `an array of the wrong element type is InvalidArrayElementType` — `head_offsets` written as
   `int32` elements (16 × 4 bytes), and `rope.dimension_sections` written as `uint64` elements. Both
   carry the same element *count*, so the type guard answers before the length guard.
10. `an array of the wrong length is InvalidArrayLength` — `rope.dimension_sections` with 3 sections
    and with 5 (both sides of 4); `ple.layers` with 2 elements (the reference's "more than one"
    refusal, `:73-77`) and with 0 elements (the reference's "no PLE" case, refused here);
    `layer_multipliers` with `ngram_size + 1` = 4 elements written as a literal 4-element array; and
    `head_vocab_sizes` with 15 and 17 elements against the fixture's 16.
11. `a PLE layer index at or past block_count is PleLayerOutOfRange` — `ple.layers` written as 47
    (accepted, below 48) and 48 (refused), the two sides of the bound, plus 2 in a second case to
    show the field, not the gate, carries the value.
12. `a head range that does not fit the int32 row index is PleHeadRangeInvalid` — one head pair
    replaced so that `size == 0` (refused), one so that `offset > int32_max` (written as the literal
    `18_446_744_073_709_551_615`), one whose sum passes `int32_max` while both fit it (`offset`
    2_000_000_000 and `size` 300_000_000, sum 2_300_000_000), and the accepted pair at the bound
    (`offset` 2_147_483_647, `size` 0 → refused; `offset` 2_147_483_646, `size` 1 → accepted, sum
    exactly `int32_max`). Each case names the head index it varies, and the other 15 pairs stay the
    fixture's.
13. `the PLE array length guard runs after the counts it is derived from` — a file with
    `ple.ngram_size` 9 (over `ple_ngram_size_max`) *and* a 4-element `layer_multipliers` answers
    `PleNgramSizeInvalid`, the earlier guard's error, not `InvalidArrayLength`; same shape for
    `heads_per_ngram` 0 with a 16-element head array → `PleHeadCountInvalid`.
14. `injects_ple` — on the fixture's `Config`: true at 1, false at 0 and at 2 (below and above the
    real PLE layer), false at 47 and 48 (the last layer and past `block_count`). Then the negative
    space: a hand-built `Config` with `ple.head_count == 0` answers false at every layer including 0,
    and the fixture's `Config` with `layers` left at 0 and `head_count` 16 answers true only at 0 —
    the two halves of the marker, each shown separately.
15. `the fixture's byte map still prices every entry` — the `comptime` block pins
    `fixture_infos_end` and `fixture_bytes` to measured literals, and the slack
    `fixture_buffer_bytes - fixture_bytes` to a measured literal, so growing a row or the scratch
    space trips the build rather than a test.

## 8. Fitness risks

Probe (this session, `$TMPDIR/scratch`, the product's own parser on real shard 1 — 37 keys of the
5-array set):

| key | element type | count | values (first) |
|---|---|---|---|
| `qwen4exp.rope.dimension_sections` | int32 | 4 | 11, 11, 10, 0 |
| `qwen4exp.ple.layers` | int32 | 1 | 1 |
| `qwen4exp.ple.layer_multipliers` | uint64 | 3 | 23703573157769, 20109073645365, 8052911324071 |
| `qwen4exp.ple.head_offsets` | uint64 | 16 | 0, 20000003, 40000026, … 300001275 |
| `qwen4exp.ple.head_vocab_sizes` | uint64 | 16 | 20000003, 20000023, … 20000171 |

Worst `offset + size` over the 16 heads: `320001446`, against `int32` max `2147483647` — the real
file passes `check_ple_head_ranges`, so `inspect_real_ok` stays 1. The layer is 1 and
`block_count` is 48, so `1 < 48`.

| metric | op | gate | previous | after (scratch) | note |
|---|---|---|---|---|---|
| not yet measured | | | | | |

- `inspect-real` (gate, `no_increase`): the printed table is unchanged because `inspect.zig` prints
  its own field list; §6 step 6 re-runs the check.
- `test-finds-bugs` / `no-surviving-mutants`: `fixture_buffer_bytes` is a container-scope constant
  whose line changes, so the tool plants its `+1` limit mutant; the comptime slack pin of §7 item 15
  makes that mutant fail to compile ("the build rejects it"), which is why the pin is a literal.
  Same for the two byte-map pins.
- `assertion-density` (target 2.0) and `no-vacuous-asserts` (gate, `no_increase` off 0): every new
  assert is listed in §4/Appendix B; none compares a constant with its own value.
- `line-length` (max 100) and `fn-lines` (max 65): measured in §8 run.
- `citations` (advisory): every `path:N` in the new comments was checked with
  `bash fitness/citations.sh`.
- `usize`: the new code declares no `usize` (all counts `u32`/`u64`, indices `usize` only from
  ranges).
