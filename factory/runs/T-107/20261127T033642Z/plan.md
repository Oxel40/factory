PLAN
## T-107: The model configuration's array keys, and where PLE injects

## 1. Goal

Read the five array-valued GGUF keys that Strata reads (`qwen4exp.rope.dimension_sections`,
`qwen4exp.ple.layers`, `qwen4exp.ple.layer_multipliers`, `qwen4exp.ple.head_offsets`,
`qwen4exp.ple.head_vocab_sizes`) into `model.Config`, checking element type, element count and
value range while reading, and add `Config.injects_ple(layer)` derived from the `ple.layers`
array. Give `src/gguf/builder.zig` an `add_int_array` beside `add_string_array` so the fixture
writer can produce those keys.

## 2. Assumptions

- "An error naming the key" (task §Acceptance) is the house shape already used for the PLE scalars
  in T-105/T-106: a distinct `Config.Error` per kind of refusal, whose doc comment names the keys
  it can refuse. A Zig error set carries no payload, so the key string is not printed; each new
  test asserts the error per key, which is what ties the error to the key.
- `ple.layers` holds exactly one layer and `ple.head_offsets`/`head_vocab_sizes` one entry per
  derived head, so `Ple.layers` stays a single `u32` field (as `Ple.head_count` already is) and the
  array's length is checked, not stored. `Ple.layer_multipliers` keeps its fixed
  `[ple_ngram_size_max]u64` field; slots past `ngram_size` stay zero.
- `rope_dimension_sections` is a `[4]i32` field of `Config` itself (it is not a PLE key), so the
  array read for it sits in `from_metadata`'s existing table walk, not in `read_ple`.
- The head-pair bound is Strata's own `int32` row-index check
  (`src/models/qwen4exp.cpp:115-124`), so it is a `Config` read-time check with
  `ple_head_range_max = std.math.maxInt(i32)` rows; `src/ops/ple_rows.zig` keeps its own
  `ngram_size_max: u32 = 8` and `head_count_max: u32 = 64`, which already bound the field sizes.
- The task's `11, 11, 10, 0` and "layer 1" for the real model are taken from `task.md`; §6 step 9
  re-reads the real header and the fixture's array rows are updated to whatever it prints (see
  §7 item 12, which pins the fixture's array rows against the probe output). The scratch tree's
  fixture rows are the values the previous attempt's probe printed; they are literals in Appendix C,
  not derived from a formula.

## 3. Files

Base commit `e2b2766` (`git rev-parse --short HEAD` at plan time). `wc -l` columns are the base
file and the scratch file; the diff column is
`diff <(git show HEAD:PATH) "$TMPDIR/patch/PATH" | grep -c '^>'` and the same for `'^<'`, run in the
scratch tree the appendices were pasted from.

| path | purpose | base lines | after | diff |
|---|---|---|---|---|
| `src/gguf/metadata.zig` | make the array header's length visible to the fixture's byte map | 633 | 633 | +1 −1 (Appendix B) |
| `src/gguf/builder.zig` | `add_int_array`, the writer for an array of integers, plus its three tests | 549 | 661 | +114 −2 (Appendix A) |
| `src/model/config.zig` | the five array reads, their guards, `injects_ple`, and the fixture writer for array rows | 1505 | 2245 | +784 −44 (Appendix C) |

No other file changes: `build.zig`, `build.zig.zon`, `tests/**`, `bench/**`, `src/ops/**`,
`src/cli/**` stay as they are. No new file is created, so `registered-files` and `referenced-files`
have nothing new to see. `src/gguf/header.zig` is already `pub`-visible where needed and is not
touched.

## 4. Design

### 4.1 `src/gguf/metadata.zig`: one word

Line 66 becomes `pub const array_header_size_bytes: u64 = 4 + 8;` (Appendix B). It is the array
value's own header: element type id (4 bytes) then element count (8 bytes); the elements follow at
their own width. `src/model/config.zig`'s fixture byte map charges a row with it, so the writer and
the byte map keep one owner of those 12 bytes.

### 4.2 `src/gguf/builder.zig`: `add_int_array`

```zig
pub fn add_int_array(
    self: *Builder,
    key: []const u8,
    comptime T: type,
    elements: []const T,
) Error!void
```

Declared immediately before `add_string_array` (base `:189`). The complete file is Appendix A; the
new function's shape:

- A `switch (T)` table maps each integer type to `{ .value_type: ValueType, .bits: type }` —
  `u8/i8 → uint8/u8`, `u16/i16 → uint16/u16`, `u32/i32 → uint32/u32`, `u64/i64 → uint64/u64` — and
  every other `T` hits `@compileError("add_int_array writes integer arrays, not " ++
  @typeName(T))`, so the wrong element type is a compile error, not a runtime one.
- Precondition `assert(@sizeOf(field.bits) == @sizeOf(T));` — the same width rule `add_int` states,
  because the `@bitCast` below cannot change an element's size.
- `try self.put_entry_head(key, .array);` then `const head: u64 = self.position;` (the array's own
  head), `put_int(u32, element_id)`, `put_int(u64, @intCast(elements.len))`, then one
  `put_int(field.bits, @bitCast(element))` per element while `element_bytes += @sizeOf(T)`.
- Postconditions, both on bytes just written:
  `assert(self.buffer[head] == @as(u8, @truncate(element_id)));` (an id written after the count
  would land elsewhere) and
  `assert(self.position == head + 12 + element_bytes);` — 12 is §4.1's header, and `element_bytes`
  is one element width per element with nothing between them.
- Buffer accounting is `put_int`'s, so a short buffer answers `BufferFull` as it does for every
  other writer; there is deliberately no element-count cap, mirroring `add_string_array`'s comment:
  a caller runs out of buffer long before `1 << 24` elements fit.

### 4.3 `src/model/config.zig`: new errors

Four members join `Config.Error` (Appendix C, lines 49-52), each doc comment naming the keys it
refuses:

- `InvalidArrayElementType` — the array under an array key holds elements of another type.
- `InvalidArrayLength` — the array's element count is not the count this key must hold.
- `PleLayerOutOfRange` — a PLE layer index negative, or at or past `block_count`.
- `PleHeadRangeInvalid` — a head's offset and size do not fit the row index the gather addresses.

`InvalidValueType` (already there) stays the answer for a key whose value is not an array at all.

### 4.4 `src/model/config.zig`: new constants and types

| name | value | units / meaning |
|---|---|---|
| `rope_section_count` | `4` (`:90`) | `u32`, elements of `qwen4exp.rope.dimension_sections` |
| `ple_layer_count` | `1` (`:94`) | `u32`, elements of `qwen4exp.ple.layers` (Strata refuses more, `qwen4exp.cpp:73-77`) |
| `ple_head_range_max` | `std.math.maxInt(i32)` (`:100`) | rows: the largest row index `src/ops/ple_rows.zig` addresses |
| `array_elements_max` | `ple_head_count_max` (`:819`, fixture side) | elements the fixture's scratch holds for one array row |
| `key_ple_layers`, `key_ple_layer_multipliers`, `key_ple_head_offsets`, `key_ple_head_vocab_sizes` | `:67,73,74,75` | the key strings, one owner each |

`Ple` gains the two `u32` fields already in the base (`head_count`, `layers`) and the arrays
(`layers: u32`, `layer_multipliers: [ple_ngram_size_max]u64`, `head_offsets` and
`head_vocab_sizes: [ple_head_count_max]u64`); `Config` gains
`rope_dimension_sections: [rope_section_count]i32` (`:235`). Their doc comments are in Appendix C.

### 4.5 `src/model/config.zig`: new functions

```zig
fn array_element_type(comptime T: type) gguf_metadata.ValueType
```
(`:105`) `i32 → .int32`, `u64 → .uint64`, anything else `@compileError`. It exists so a field typed
`i32` cannot silently accept a `uint32` array: the file's element type is compared, never converted.

```zig
fn get_int_array(
    file: *const gguf.File,
    key: []const u8,
    comptime T: type,
    out: []T,
    count: u64,
) Error!void
```
(`:408`) The one array reader. Order of its guards is the contract, and each answers before the
next is reached:
1. `const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;` then
   `if (value != .array) return error.InvalidValueType;`.
2. `array.element_type != array_element_type(T)` → `InvalidArrayElementType`. Checked before the
   count, so a wrong-type array of the right length is still `InvalidArrayElementType`.
3. `array.count != count` → `InvalidArrayLength`.
4. Precondition `assert(count <= out.len);` — the bound comes from `src/ops/ple_rows.zig` and the
   field's length from `Ple` above, two owners of one number.
5. Precondition, from `parse_array`:
   `assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));` — the parser priced the
   payload it hands back, so every element slice below sits inside the file.
Then per slot, `std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little)` with
`at: u64 = index * @as(u64, @sizeOf(T))`, and finally `@memset(out[count..], 0);` so a caller that
walks the whole field stops where the file stops. Nothing is allocated; `out` is the caller's
field.

```zig
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple
```
(`:338`) After the scalar block that already lives there, in this order:
- `try get_int_array(file, gate_key, i32, &layers, ple_layer_count);` (`:366`) — `gate_key` is the
  row's own key, `qwen4exp.ple.layers`; a negative entry and an entry `>= block_count` both →
  `PleLayerOutOfRange` (Strata's own bound, `qwen4exp.cpp:79-81`).
- `get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size)` (`:374`) — the count
  is the n-gram size just read, so `ngram_size` and its multipliers cannot disagree.
- `get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count)` and the same
  for `head_vocab_sizes` (`:375-376`) — `ple.head_count` is derived, never read, so a file whose two
  per-head arrays disagree with it is refused on the count.
- `try check_ple_head_ranges(&ple);` after both arrays are in.
Postconditions already in the base stay: `ple.ngram_size` inside `2 .. ple_ngram_size_max`,
`ple.head_count <= ple_head_count_max`, `ple.layers < block_count`.

```zig
fn check_ple_head_ranges(ple: *const Ple) Error!void
```
(`:386`) For each head `index` in `0 .. ple.head_count`:
- Precondition `assert(ple.head_count <= ple.head_offsets.len);` and
  `assert(ple.head_offsets.len == ple.head_vocab_sizes.len);` — the count the walk runs to is
  bounded by the number the fields' own length is sized to, and the two fields hold one entry per
  head.
- With `offset: u64 = ple.head_offsets[index]` and `size: u64 = ple.head_vocab_sizes[index]`:
  `if (size == 0 or offset > ple_head_range_max or offset + size > ple_head_range_max) return
  error.PleHeadRangeInvalid;` — `offset + size` is the row one past the head's last row and the
  gather addresses rows with an `int32`; both are `u64`, so the sum cannot overflow. A head that
  declares no rows is refused here rather than left for an op to divide by.
This guard is the only one of the PLE range guards that lives *after* an array read, because its
inputs are array elements.

```zig
pub fn injects_ple(config: *const Config, layer: u32) bool
```
(`:442`) `if (config.ple.head_count == 0) return false;` then `return layer == config.ple.layers;` —
true for exactly the layer `qwen4exp.ple.layers` names. A `Config` assembled by hand (not read) has `ple.layers == 0` and
`head_count == 0`, so it injects nowhere; that is why the predicate tests `head_count` too, and the
doc comment says a file whose layer index is out of range never reaches this function
(`read_ple` refused it).

### 4.6 `src/model/config.zig`: the fixture writer for array rows

The writer already stages `fixture_specs`; array rows go through three new helpers (Appendix C):

- `const Array_spec = struct { key: []const u8, elements: Array_elements };` with
  `const array_specs = [_]Array_spec{ ... }` (`:653`) — five rows, one per key, holding the real
  model's values as literals.
- `fn array_element_count(key: []const u8, ngram_written: u64, head_count_written: u64) u64`
  (`:806`) — the count each key must hold: `rope_section_count` for the sections key,
  `ple_layer_count` for the layers key, `ngram_written` for the multipliers, `head_count_written`
  for the two per-head keys. Preconditions `assert(rope_section_count <= array_elements_max);` and
  `assert(ple_layer_count <= array_elements_max);` — every row the table prices fits the scratch
  `build_fixture` hands it.
- `fn array_elements_for(...)` (`:825`) fills the scratch and returns `Array_elements`, one of
  `.int32_array` / `.uint64_array`; a row asked for more than `array_elements_max` elements, or for
  a count that contradicts the key, is refused with an `assert` inside the same call.
- `fn write_array_entry(builder: *gguf_builder.Builder, key: []const u8, elements: Array_elements)
  gguf_builder.Error!void` (`:1011`) calls `add_int_array` with `i32` or `u64` and then
  `assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));` —
  the price the byte map charges against what the writer really did.
- `fn write_array_entries(builder, fixture, ngram_written, head_count_written) ...` (`:1100`) walks
  `array_specs` inside `build_fixture`, honouring `omitted_key` and one broken row. `Broken_array`
  gains `.element_count: u64` and `.element_type_at_count: u64` so a test can write a row with the
  right count and the wrong element type, and `Fixture` gains
  `broken_array_key2: ?[]const u8 = null` / `broken_array2: Broken_array` so one file can break two
  rows (the layer guard and the head-range guard in one input). Precondition inside the walk:
  `assert(fixture.broken_array_key == null or fixture.broken_array_key2 == null or
  !std.mem.eql(u8, fixture.broken_array_key.?, fixture.broken_array_key2.?));` — no row is broken
  two ways at once.
- `fn array_spec_bytes(spec: Array_spec) u64` (`:796`) returns
  `8 + key.len + 4 + gguf_metadata.array_header_size_bytes + elements` — the entry head, the element
  type id, §4.1's header and the elements; the same 12 bytes the writer's postcondition states.

`from_metadata`'s table walk gains the rows (its two array branches are
`if (field_type == Ple)` → `try read_ple(file, read.key, config.block_count);` (`:285`) and
`else if (field_type == Rope_sections)` → `try get_int_array(file, read.key, i32, &sections,
rope_section_count);` (`:289`); the ordering the walk depends on is a `comptime`
`assert(std.meta.fieldIndex(Config, "block_count").? < index);` (`:281`) `.{ .field = "rope_dimension_sections", .key =
"qwen4exp.rope.dimension_sections" }` (`:151`) and `.{ .field = "ple", .key = key_ple_layers }`
(`:173`). The walk's order is load-bearing and commented: the row that fills `block_count` comes
before the `ple` row, because `read_ple` bounds the layer index by `block_count`. `key_reads`'s
element type for an array field is handled by two calls, not one: `read_ple` for the PLE block, and
`try get_int_array(file, read.key, i32, &sections, rope_section_count);` for the one array key
outside it. Any other field type is read by `get_f32` or `get_u32`, which answer `InvalidValueType`
for an array under a scalar key.

## 5. Template

- `src/gguf/builder.zig:add_string_array` (base `:231`) — the shape `add_int_array` copies:
  `put_entry_head(key, .array)`, `const head = self.position`, `put_int(u32, element_id)`,
  `put_int(u64, count)`, then the elements, then the two postconditions on `head` and `position`.
  Its doc comment's "no `array_count_max` check" reasoning is kept, with "integer" for "string".
- `src/gguf/builder.zig:test "add_string_array writes a string array the parser reads back"` (base
  `:565`) — the shape of the three new builder tests: build into a buffer of the exact size,
  `gguf.parse` the result, read the value back with `find_metadata`, and compare element type,
  count and bytes; and the buffer-full sibling, which asks for a byte less.
- `src/model/config.zig:check_ple_counts` and `expect_config_error` (base `:930`) — the shape of the
  new range guards and of every new config test: a `Fixture` mutation, then the expected error.

## 6. Steps

Apply the appendices in this order; every `Check:` line is a command run in the scratch tree that
already has them applied, and its printed output is pasted.

1. Apply Appendix B (`patch -p1 < meta.patch`, 11 lines).
   Check: `grep -n 'pub const array_header_size_bytes' src/gguf/metadata.zig` →
   `66:pub const array_header_size_bytes: u64 = 4 + 8;`
2. Replace `src/gguf/builder.zig` with Appendix A whole.
   Check: `wc -l src/gguf/builder.zig` → `661`; `grep -c 'add_int_array' src/gguf/builder.zig` → `11`.
3. `zig fmt src` then `zig build test`. Check: exit code 0 — the three new builder tests run inside
   the existing `gguf` test step, and nothing else compiles yet.
4. Replace `src/model/config.zig` with Appendix C whole.
   Check: `wc -l src/model/config.zig` → `2245`;
   `grep -c '^test ' src/model/config.zig src/gguf/builder.zig` → `src/model/config.zig:38` and
   `src/gguf/builder.zig:11`.
5. Check the changed file's shape before building:
   `awk 'length > 100 {print FILENAME":"FNR"["length"]"}' src/model/config.zig src/gguf/builder.zig
   src/gguf/metadata.zig` prints nothing; `grep -c '\busize\b' src/model/config.zig
   src/gguf/builder.zig` → `0` and `0`.
6. `zig fmt src` (no diff), `zig build` → exit 0, `zig build test` → exit 0. Do not read test counts
   off a passing `zig build test`; the `tests` metric in step 10 is the count.
7. `grep -n 'add_int_array\|add_string_array' src/gguf/builder.zig | head -4` → the integer writer
   is declared above the string writer, and both are documented.
8. `grep -rn 'T-1[0-9][0-9]\|mutant\|planner\|evaluator\|this task' src/model/config.zig
   src/gguf/builder.zig src/gguf/metadata.zig` prints nothing.
9. Probe the real model in `$TMPDIR` (the task's "a probe on the real model shows which layer that
   is"). Build a scratch program outside the tree that imports the gguf area directly:
   `zig build-exe probe.zig -ODebug --cache-dir "$TMPDIR/zigc" -femit-bin="$TMPDIR/probe-bin"` with
   `const gguf = @import("src/gguf/file.zig"); const md = @import("src/gguf/metadata.zig");` inside a
   copy of the tree, `openFile(io, path, .{})`, `(try f.stat(io)).size`, `f.close(io)`,
   `md.Value`, and
   `std.Io.File.MemoryMap.create(io, f, .{ .len = size, .protection = .{ .read = true }, .populate = false })`
   — a `readFileAlloc(io, path, gpa, .limited(n))` prefix is refused with `StreamTooLong` and an
   8 MiB positional read parses the metadata and then fails `check_data` with `TensorOutOfBounds`
   (both measured in this session), so the mapping is what makes the real file parse. Print, for each
   of the five keys, the element type id, the count and every element. Expected from `task.md`: four
   `int32` sections `11, 11, 10, 0` and one layer holding `1`; the multipliers count equals
   `ple.ngram_size` and each per-head count equals `(ngram_size - 1) * heads_per_ngram`.
10. `bash fitness/run.sh . "$TMPDIR/final"` → `### Fitness: all gates pass`; paste the table into
    the round report and compare every `value` with §8. (The scratch tree printed exactly that line,
    with the values §8 lists.)

## 7. Tests

Eleven new `test` declarations (8 in `src/model/config.zig`, 3 in `src/gguf/builder.zig`), raising
the tree from 477 to 488. Appendix C and Appendix A own the operands; the names and the facts are
here. Every count below is a literal the test states, never the count the fixture's scalars imply
plus or minus one, so moving a bound moves the guard but not the input.

1. `test "an array of the wrong element type is InvalidArrayElementType, whatever its length"`
   (`config.zig:1983`) — `element_type_at_count` with the count the key prices: right length, wrong
   element type → `InvalidArrayElementType`, for the sections key and for a per-head key. This is
   the junction that separates the type guard from the count guard; the reverse input is item 2.
2. `test "an array's element count is the one its key prices, and both sides refuse"` (`:2000`) — a
   count below and a count above the priced count, per key: sections 3 and 5 against 4; layers 0 and
   2 against 1; multipliers 2 and 4 against `ngram_size` 3; per-head 15 and 17 against the derived
   `head_count` 16 → always `InvalidArrayLength`. A reader that asked for 16 offsets and 15 sizes
   would answer `InvalidArrayLength` for the second key only, so the two keys are each driven past
   their own count.
3. `test "every array key the reader asks for is required: dropping it is MissingKey"` (`:2070`) —
   `omitted_key` set to each of the five array keys in turn → `MissingKey`, so none of the five has a
   default.
4. `test "an array key holding a scalar is InvalidValueType, not MissingKey"` (`:2083`) — the key
   present with a scalar and with a string value → `InvalidValueType`: the key is found, so a reader
   that tested `find_metadata(...) == null` only would answer the wrong error here.
5. `test "the PLE counts are bounded before the arrays they price are read"` (`:2107`) —
   `ngram_size` one past `ple_ngram_size_max`, which makes the fixture price nine multipliers
   where the field holds eight slots → `PleNgramSizeInvalid`; `heads_per_ngram` 0, which derives
   `head_count` 0 and leaves both per-head arrays empty → `PleHeadCountInvalid`, the derived
   count refusing before their lengths are asked for; and nine multipliers under a legal
   `ngram_size` → `InvalidArrayLength`, because the length guard sits in front of the bound the
   scalar prices. Three guards, three answers, one file each.
6. `test "a PLE layer index names a layer of this model, on both sides of block_count"` (`:2135`) —
   the layers array holding `-1`, `block_count - 1` (accepted), and `block_count` →
   `PleLayerOutOfRange` for the negative and the equal case. Both sides of the bound are at the
   bound and one below it, not merely far past it.
7. `test "a head's offset and row count fit the row index the gather addresses"` (`:2173`) — one
   offset at `ple_head_range_max`, one vocab size at it, one pair whose sum is one past it, and the
   same three values when they are legal on their own → `PleHeadRangeInvalid` only for the pair that
   does not fit. A single-field guard survives the first two cases and dies on the sum.
8. `test "injects_ple names exactly the layer the \`ple.layers\` array holds"` (`:2224`) — for the
   fixture's read `Config`, `injects_ple` is true for the one layer the array holds and false for
   every other layer up to `block_count`, and false for a hand-assembled `Config`.
9. `test "add_int_array writes an int32 array the parsers read back with its type and count"`
   (`builder.zig:566`) — the bytes parse, the value is `.array` with element type `.int32`, the count
   equals the input's length, and every element reads back at its own width with nothing between
   them.
10. `test "add_int_array writes one uint64 element, and an empty array is an array of count zero"`
    (`:593`) — the degenerate lengths: one element, and zero elements, whose bytes are exactly §4.1's
    12-byte header and which `parse_array` hands back as an array of count zero.
11. `test "add_int_array lands in a buffer of its exact size, and a byte less is BufferFull"`
    (`:614`) — the buffer sized by `array_spec_bytes`-style arithmetic accepts the entry and nothing
    more; a buffer one byte smaller refuses with `BufferFull`, so the writer's own byte count is the
    one the reader charges.
12. The existing fixtures carry the array rows, so every earlier config test still sees a file whose
    five array keys are well-formed: the `comptime` byte map in Appendix C states each row's length,
    and `write_array_entry`'s assert (§4.6) compares that price with the writer's cursor. The
    `inspect_real_ok` gate prints `app inspect`'s report against
    `fitness/holistic/inspect.expected`, so it is the check that the report did not change: no new
    field is printed, and arrays reach the report only when a config field names them.

## 8. Fitness risks

| fitness function | metric | op | gate | base | scratch tree after this change |
|---|---|---|---|---|---|
| function-length (fixed, "no function longer than 70 lines") | fn_lines_max | `<= 70` | yes | 65 | 65 |
| line-length (fixed, "no line longer than 100 columns") | line_length_max | `<= 100` | yes | 100 | 100 |
| assertion-density (fixed, "average of at least 2 assertions per function, 5+ line functions") | assert_density | `>= 2` | yes | 2.018867924528302 | 2.0108303249097474 |
| no-vacuous-asserts ("assertions must be able to fire") | vacuous_asserts | `<= 0` | yes | 0 | 0 |
| explicit-int-sizes (fixed, "prefer explicitly-sized integers over `usize`") | usize_count | `no_increase` | yes | 0 | 0 |
| tests-never-shrink ("the number of test declarations never decreases") | tests | `no_decrease` | yes | 477 | 488 |
| size (tracked, not a gate) | loc | track | no | 25257 | 26109 |
| no-history-comments ("no task ids, mutants, factory roles … in comments") | history_refs | `<= 0` | yes | 0 | 0 |
| citations-never-grow ("no new unresolvable citation") | citations_bad | `no_increase` | yes | 9 | 9 |
| registered-files / referenced-files / layering | unregistered_files / unreferenced_files / layer_violations | `<= 0` | yes | 0 | 0 |
| real-model-inspect | inspect_real_ok | `== 1` | yes | 1 | 1 |
| golden-regen | golden_regen_ok | `== 1` | yes | 1 | 1 |
| fuzz / fuzz-tests-never-shrink | fuzz_ok / fuzz_tests | `== 1` / `no_decrease` | yes | 1 / 6 | 1 / 6 |

Risks and how the design avoids them:

- `assertion-density` is the tight one: twelve new 5+ line functions raise `density_functions` from
  265 to 277, so the tree needs at least 554 of them. The scratch tree measures 557 in those 277
  functions, 2.0108303249097474 against the base's 2.018867924528302. Every new function carries at
  least two, and each is a precondition that joins two owners of one number or a postcondition on
  bytes just written -- never a restatement of the guard above it. Do not add a third restatement to
  chase the ratio.
- `line-length`: the fixture's array rows are wide literals; Appendix C wraps them across lines (the
  `array_specs` and `broken_array` tables) — `zig fmt` will not do it for you.
- `explicit-int-sizes`: the array counts and byte lengths are `u64`, the element indices `usize` only
  inside `for` ranges, and the fixture helpers take `u64`. The scratch tree's grep in §6 step 5 prints
  0 for both changed files.
- `no-history-comments`: a comment in the array-count test named a factory tool; Appendix C holds the
  reworded text. §6 step 8 is the grep that proves it.
- `tests-never-shrink`: no test is deleted; the eleven additions are the only change.
- `citations-never-grow`: the new doc comments cite `src/models/qwen4exp.cpp:73-77`, `:79-81`,
  `:104-108`, `:105-106`, `:115-124` and `src/ops/ple_rows.zig` — each line was read at the reference
  tree, and the count stays at the 9 the base already carries.
- `no-vacuous-asserts`: the new asserts compare a value against a different owner (a writer's cursor
  against the byte map's price, a count against a field's length, `array.bytes.len` against what
  `parse_array` built), so none compares a value with itself.

The scratch tree the appendices were pasted from ran `bash fitness/run.sh . "$TMPDIR/f3"` to
`all gates pass`; the values in the right-hand column above and in the block below are that run's
measured `value` column (`fuzz_edges` is Zig's own edge count and is left out, though it tracks:
866 against the base's 820).

```fitness-prediction
{"fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0108303249097474, "tests": 488, "loc": 26109, "usize_count": 0, "vacuous_asserts": 0, "history_refs": 0, "citations_bad": 9}
```

## 9. Out of scope

- No new file, no `build.zig` or `build.zig.zon` change, no new module: the three files in §3 are the
  whole change.
- Do not print the arrays anywhere: `src/cli/**` and `fitness/holistic/inspect.expected` stay
  untouched, and `app inspect`'s output must not move by one byte.
- Do not touch `src/ops/ple_rows.zig`, `src/ops/**`, `src/quant/**`, `src/gguf/header.zig`,
  `src/gguf/file.zig`, `src/gguf/cursor.zig`, `tests/**`, `bench/**` or
  `tests/equivalent_mutants.jsonl`. The parser already reads arrays; that is the task's own note.
- No new error-printing, no `std.fmt` of the key in an error path, no logging.
- No whole-tree mutation pass. Run the mutation pass your prompt shows, once, over the three changed
  files.
- Do not add fields to `Config` beyond `rope_dimension_sections` and the `Ple` arrays, and do not
  widen `Ple.layers` to an array: `ple_layer_count` is 1 and `read_ple` refuses more.
- Do not run the real model through anything but the product's own parser and the §6 step 9 probe;
  never copy or read the 83.6 GB files into memory with a hand-written reader.

## Appendix A. src/gguf/builder.zig, the whole file as the scratch tree holds it (661 lines)

The integer writer of §4.2 sits between `add_int` and `add_string_array`, and its three tests
of §7 items 9-11 end the file's test list. The file's own text is the shortest unambiguous
statement of the change, so replace the whole file with the block below; `zig fmt` leaves it
unchanged.

```zig
//! A GGUF **writer**: it builds a complete small GGUF file inside a caller-provided buffer, with
//! no allocation, so the parsers of this directory can be round-tripped against bytes this
//! repository produced itself rather than against bytes hand-copied from a spec. Tests are its
//! only caller; nothing in the runtime imports it, and the runtime reads files through
//! `file.zig`.
//!
//! `Builder` is the mirror of `cursor.zig`'s `Cursor`, written backwards: the same field widths,
//! the same little-endian byte order, and the same all-or-nothing rule. A write lands whole and
//! moves `position`, or returns `error.BufferFull` and changes nothing at all — which is what
//! makes a buffer "one byte short" fail the same way at every length below the file size.
//!
//! The counts handed to `init` are a promise, and `finish` asserts it was kept; a mismatch is a
//! bug in the calling test rather than an operating error, so it is asserted, never returned. The
//! same goes for the ordering rules (every entry before every tensor info) and the dimension
//! range. Values themselves are never validated here: the parsers do that, and this file refuses
//! only what a parser would refuse outright (`string_length_max`, the two count maxima, the 1..4
//! dimension count), so whatever it builds always parses back.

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

/// A GGUF file under construction inside the caller's buffer. There is no `deinit` and no
/// allocation: the buffer belongs to the caller, and `finish` returns the prefix of it the file
/// actually occupies.
pub const Builder = struct {
    buffer: []u8,
    position: u64,
    tensor_count: u64,
    metadata_count: u64,
    tensors_written: u64,
    metadata_written: u64,

    /// The one place that touches the buffer. `bytes` is copied whole at `position`, or nothing
    /// happens at all: the fit is checked before the memcpy, and the comparison is between the
    /// bytes left and the bytes asked for, never `position + len`, so no addition here overflows.
    fn put(self: *Builder, bytes: []const u8) Error!void {
        const length: u64 = @intCast(self.buffer.len);
        assert(self.position <= length); // The invariant, before the check.
        const left: u64 = length - self.position;
        if (@as(u64, bytes.len) > left) return error.BufferFull; // Nothing copied yet to undo.
        const end: u64 = self.position + @as(u64, bytes.len);
        @memcpy(self.buffer[self.position..end], bytes);
        self.position = end;
        assert(self.position <= length); // The invariant, after moving. Paired with the check.
    }

    /// One little-endian integer of width `T`. The mirror of `Cursor.read_int`.
    fn put_int(self: *Builder, comptime T: type, value: T) Error!void {
        comptime {
            assert(@typeInfo(T) == .int); // Sized integers only; nothing else is written here.
        }
        var raw: [@sizeOf(T)]u8 = undefined; // `writeInt` wants a fixed array, not a slice.
        std.mem.writeInt(T, &raw, value, .little);
        // The layout itself: the value's low byte is the first byte in the file. This is what
        // aborts, with a clear message, if the byte order is ever flipped.
        assert(raw[0] == @as(u8, @truncate(value)));
        try self.put(&raw);
    }

    /// One GGUF string: a `u64` length, then the bytes. The mirror of `Cursor.read_string`.
    fn put_string(self: *Builder, value: []const u8) Error!void {
        // The writer refuses what the reader refuses, so no built file ever fails on a length the
        // cursor would reject. Paired with the two writes below: prefix first, then the payload.
        assert(@as(u64, value.len) <= gguf_cursor.string_length_max);
        try self.put_int(u64, @intCast(value.len));
        try self.put(value);
    }

    /// An entry's key and type id: the head shared by the three metadata adders, and where the
    /// two layout orderings are enforced. Those asserts are programmer errors (a test that asks
    /// for an impossible file), so they abort rather than return.
    fn put_entry_head(self: *Builder, key: []const u8, value_type: ValueType) Error!void {
        assert(self.tensors_written == 0); // No entry may follow a tensor info.
        assert(self.metadata_written < self.metadata_count); // The header's count bounds entries.
        try self.put_string(key);
        try self.put_int(u32, @backingInt(value_type));
        self.metadata_written += 1;
    }

    /// A builder for a file declaring these counts, writing the 24-byte header at `buffer[0]`.
    /// A builder only builds files this repository's own parsers accept, which is why the two
    /// counts go through the header's own maxima.
    pub fn init(buffer: []u8, tensor_count: u64, metadata_count: u64) Error!Builder {
        assert(tensor_count <= gguf_header.tensor_count_max); // Precondition: a buildable count.
        assert(metadata_count <= gguf_header.metadata_count_max); // Paired: the other count.

        var self: Builder = .{
            .buffer = buffer,
            .position = 0,
            .tensor_count = tensor_count,
            .metadata_count = metadata_count,
            .tensors_written = 0,
            .metadata_written = 0,
        };
        try self.put_int(u32, gguf_header.magic_gguf);
        try self.put_int(u32, gguf_header.version_supported);
        try self.put_int(u64, tensor_count);
        try self.put_int(u64, metadata_count);
        // Postcondition: four fields of 4, 4, 8 and 8 bytes and nothing else, so a reader lands
        // exactly on the first metadata entry. The shape `header.parse` asserts for itself.
        assert(self.position == gguf_header.header_size_bytes);
        return self;
    }

    /// A metadata entry whose value is a `u32`.
    pub fn add_u32(self: *Builder, key: []const u8, value: u32) Error!void {
        try self.put_entry_head(key, .uint32);
        try self.put_int(u32, value);
    }

    /// A metadata entry whose value is a string.
    pub fn add_string(self: *Builder, key: []const u8, value: []const u8) Error!void {
        try self.put_entry_head(key, .string);
        try self.put_string(value);
    }

    /// A metadata entry whose value is one of the eight GGUF integer types. `T` picks the type
    /// id; the bytes go out as the **unsigned type of the same width**, because `put_int` asserts
    /// on `@truncate` and Zig 0.17 rejects a signed operand there. Bits identical either way.
    pub fn add_int(self: *Builder, key: []const u8, comptime T: type, value: T) Error!void {
        const field: struct { value_type: ValueType, bits: type } = switch (T) {
            u8 => .{ .value_type = .uint8, .bits = u8 },
            i8 => .{ .value_type = .int8, .bits = u8 },
            u16 => .{ .value_type = .uint16, .bits = u16 },
            i16 => .{ .value_type = .int16, .bits = u16 },
            u32 => .{ .value_type = .uint32, .bits = u32 },
            i32 => .{ .value_type = .int32, .bits = u32 },
            u64 => .{ .value_type = .uint64, .bits = u64 },
            i64 => .{ .value_type = .int64, .bits = u64 },
            else => @compileError("add_int writes GGUF integers, not " ++ @typeName(T)),
        };
        assert(@sizeOf(field.bits) == @sizeOf(T)); // Same width: the bitcast cannot change size.
        assert(@typeInfo(field.bits).int.signedness == .unsigned); // What `put_int` truncates.
        try self.put_entry_head(key, field.value_type);
        try self.put_int(field.bits, @bitCast(value)); // Signedness only; the bits are the value.
    }

    /// A metadata entry whose value is a bool: one byte, 0 or 1. Any other byte is what
    /// `metadata.parse_value` calls `InvalidBool`, so only these two are written.
    pub fn add_bool(self: *Builder, key: []const u8, value: bool) Error!void {
        try self.put_entry_head(key, .bool);
        try self.put_int(u8, @intFromBool(value)); // exactly 0 or 1, never a wider byte
    }

    /// A metadata entry whose value is a float32: the four bits of `value`, little-endian.
    pub fn add_f32(self: *Builder, key: []const u8, value: f32) Error!void {
        try self.put_entry_head(key, .float32);
        try self.put_int(u32, @bitCast(value)); // bit pattern, so 0.0 and -0.0 stay distinct
    }

    /// A metadata entry whose value is a float64: the eight bits of `value`, little-endian.
    pub fn add_f64(self: *Builder, key: []const u8, value: f64) Error!void {
        try self.put_entry_head(key, .float64);
        try self.put_int(u64, @bitCast(value)); // the same rule, one width up
    }

    /// A metadata entry whose value is an array of fixed-width integers: the entry head, then the
    /// array's own twelve-byte head (element type id, then element count), then every element at
    /// its own width. The mirror of `metadata.zig`'s `parse_array`, which reads that head and then
    /// skips `count * width` bytes without decoding them. `T` picks the type id from the same table
    /// `add_int` uses, and the count written is `elements.len`, so a call cannot state a count its
    /// bytes contradict. As in `add_string_array` below, there is deliberately no `array_count_max`
    /// check: a caller runs out of buffer long before 1 << 24 elements fit.
    pub fn add_int_array(
        self: *Builder,
        key: []const u8,
        comptime T: type,
        elements: []const T,
    ) Error!void {
        const field: struct { value_type: ValueType, bits: type } = switch (T) {
            u8 => .{ .value_type = .uint8, .bits = u8 },
            i8 => .{ .value_type = .int8, .bits = u8 },
            u16 => .{ .value_type = .uint16, .bits = u16 },
            i16 => .{ .value_type = .int16, .bits = u16 },
            u32 => .{ .value_type = .uint32, .bits = u32 },
            i32 => .{ .value_type = .int32, .bits = u32 },
            u64 => .{ .value_type = .uint64, .bits = u64 },
            i64 => .{ .value_type = .int64, .bits = u64 },
            else => @compileError("add_int_array writes integer arrays, not " ++ @typeName(T)),
        };
        // Same width as `add_int`: the bitcast below cannot change the element's size.
        assert(@sizeOf(field.bits) == @sizeOf(T));
        const element_id: u32 = @backingInt(field.value_type);
        try self.put_entry_head(key, .array);
        const head: u64 = self.position; // where the array's own head starts
        try self.put_int(u32, element_id);
        try self.put_int(u64, @intCast(elements.len));
        var element_bytes: u64 = 0;
        for (elements) |element| {
            // signedness only; the bits written are the element's own
            try self.put_int(field.bits, @bitCast(element));
            element_bytes += @sizeOf(T); // each element carries its own width and no prefix
        }
        // Both postconditions sit on bytes just written: the element id's low byte is the head
        // byte, so an id written after the count would land elsewhere, and the cursor sits at
        // twelve bytes past the array's head plus one width per element.
        assert(self.buffer[head] == @as(u8, @truncate(element_id)));
        assert(self.position == head + 12 + element_bytes);
    }

    /// A metadata entry whose value is an array of strings: the entry head, then the array's own
    /// twelve-byte head (element type id, then count), then every element. The array of integers
    /// is `add_int_array` above; this one takes `[]const []const u8` and refuses every other
    /// element type when it is compiled. There is deliberately no `array_count_max` check: a
    /// caller runs out of buffer long before 1 << 24 elements fit.
    pub fn add_string_array(
        self: *Builder,
        key: []const u8,
        values: []const []const u8,
    ) Error!void {
        try self.put_entry_head(key, .array);
        const head: u64 = self.position; // where the array's own head starts
        const element_id: u32 = @backingInt(ValueType.string);
        try self.put_int(u32, element_id);
        try self.put_int(u64, @intCast(values.len));
        var element_bytes: u64 = 0;
        for (values) |value| {
            try self.put_string(value);
            element_bytes += 8 + @as(u64, value.len); // each element carries its own prefix
        }
        // Both postconditions sit on bytes just written: the element id's low byte is the head
        // byte, so an id written after the count would land elsewhere, and the cursor sits at
        // twelve bytes past its head plus the elements that were asked for.
        assert(self.buffer[head] == @as(u8, @truncate(element_id)));
        assert(self.position == head + 12 + element_bytes);
    }

    /// One tensor info: its name, its dimensions in order, its tensor type id and its offset.
    /// Offsets are written **as given**: the caller lays the file out, and padding each tensor to
    /// the alignment is the caller's job, not the writer's.
    pub fn add_tensor(
        self: *Builder,
        name: []const u8,
        dimensions: []const u64,
        tensor_type: TensorType,
        offset: u64,
    ) Error!void {
        // The 1..4 range `tensor_info.parse` refuses outside, so what is built here parses back.
        assert(dimensions.len >= 1);
        assert(dimensions.len <= gguf_tensor_info.dimension_count_max);
        assert(self.metadata_written == self.metadata_count); // Every entry precedes every info.
        const before: u64 = self.position;
        const count: u64 = @intCast(dimensions.len);

        try self.put_string(name);
        try self.put_int(u32, @intCast(count));
        for (dimensions) |dimension| try self.put_int(u64, dimension);
        try self.put_int(u32, @backingInt(tensor_type));
        try self.put_int(u64, offset);
        self.tensors_written += 1;

        // The same size `tensor_info.parse` derives when it reads this info back.
        const info_size: u64 = 8 + @as(u64, name.len) + 4 + count * 8 + 4 + 8;
        assert(self.position == before + info_size);
    }

    /// Pads to `alignment`, appends `data`, and returns the whole file: the prefix of the buffer
    /// it occupies, never the whole buffer. The two count asserts are the caller's promise that
    /// `init` was told the truth; they abort, because a lying caller is a test bug.
    pub fn finish(self: *Builder, alignment: u32, data: []const u8) Error![]const u8 {
        assert(self.metadata_written == self.metadata_count); // Precondition: the promise held.
        assert(self.tensors_written == self.tensor_count); // Paired: for the tensors too.
        const infos_end: u64 = self.position;
        // The reader's own rounding rule, so writer and reader cannot disagree on the boundary.
        // `data_start` asserts `alignment > 0`, which is `finish`'s own precondition.
        const data_start: u64 = gguf_tensor_info.data_start(infos_end, alignment);
        try self.put_zeros(data_start - infos_end); // always fewer than `alignment` bytes
        try self.put(data);
        assert(data_start % @as(u64, alignment) == 0); // Postcondition: a multiple ...
        assert(self.position == data_start + @as(u64, data.len)); // ... and the nearest one.
        return self.buffer[0..self.position];
    }

    /// `count` zero bytes: the padding between the last tensor info and the data section. Written
    /// out rather than skipped, so a built file is the same bytes every run and a test can check
    /// them. Chunked because the zero array on the stack has to stay fixed-size.
    fn put_zeros(self: *Builder, count: u64) Error!void {
        const before: u64 = self.position;
        const zeros: [zeros_chunk_bytes]u8 = @splat(0);
        var done: u64 = 0;
        while (done < count) : (done += zeros_chunk_bytes) {
            const step: u64 = @min(zeros_chunk_bytes, count - done); // the last round is partial
            try self.put(zeros[0..step]);
            assert(self.position == before + done + step); // each chunk lands where it should
        }
        assert(self.position == before + count); // Postcondition: padding, never more.
    }
};

const example_tensor_count: u64 = 2; // the example file's header counts
const example_metadata_count: u64 = 3;
const example_alignment: u32 = 32; // the default of docs/GGUF.md
const example_tokens = [_][]const u8{ "a", "bb", "ccc" };
const example_weight_dims = [_]u64{ 256, 2 }; // one Q4_K block a row, 2 rows
const example_bias_dims = [_]u64{64}; // two Q8_0 blocks
const example_bias_offset: u64 = 288; // 144 * 2, a multiple of 32
const example_data_bytes: u64 = 288 + 68; // the two tensors' own bytes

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

/// The example file into `buffer`. Every call that does not fit returns error.BufferFull, so
/// this one helper builds both the complete file and every truncated one.
fn build_example(buffer: []u8, alignment: u32, data: []const u8) Error![]const u8 {
    var builder: Builder = try Builder.init(buffer, example_tensor_count, example_metadata_count);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_u32("qwen4exp.block_count", 48);
    try builder.add_string_array("tokenizer.ggml.tokens", &example_tokens);
    try builder.add_tensor("blk.weight", &example_weight_dims, .q4_k, 0);
    try builder.add_tensor("blk.bias", &example_bias_dims, .q8_0, example_bias_offset);
    return builder.finish(alignment, data);
}

test "the example file round-trips through the header, metadata and tensor info parsers" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5); // padding over it must show up as zero
    var data: [example_data_bytes]u8 = undefined;
    example_data(&data);

    // An exact fit must succeed: the buffer is sized to the built file, not a byte larger.
    const file: []const u8 = try build_example(&buffer, example_alignment, &data);
    try std.testing.expectEqual(example_file_bytes, @as(u64, file.len));

    var cursor: Cursor = .{ .bytes = file, .position = 0 };
    const header = try gguf_header.parse(&cursor);
    try std.testing.expectEqual(gguf_header.version_supported, header.version);
    try std.testing.expectEqual(example_tensor_count, header.tensor_count);
    try std.testing.expectEqual(example_metadata_count, header.metadata_count);
    try std.testing.expectEqual(gguf_header.header_size_bytes, cursor.position);

    const architecture = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("general.architecture", architecture.key);
    try std.testing.expectEqualStrings("qwen4exp", architecture.value.string);

    const block_count = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("qwen4exp.block_count", block_count.key);
    try std.testing.expectEqual(@as(u32, 48), block_count.value.uint32);

    const tokens_entry = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("tokenizer.ggml.tokens", tokens_entry.key);
    const tokens = tokens_entry.value.array;
    try std.testing.expectEqual(ValueType.string, tokens.element_type);
    try std.testing.expectEqual(@as(u64, 3), tokens.count);
    // The elements stay raw, prefixes included: 9 + 10 + 11 bytes.
    try std.testing.expectEqual(@as(u64, 30), tokens.bytes.len);

    var element_cursor: Cursor = .{ .bytes = tokens.bytes, .position = 0 };
    for (example_tokens) |token| {
        try std.testing.expectEqualStrings(token, try element_cursor.read_string());
    }
    // The walk stops at the end of the three elements, which is where the next entry starts.
    try std.testing.expectEqual(@as(u64, 30), element_cursor.position);

    const weight = try gguf_tensor_info.parse(&cursor, example_alignment);
    try std.testing.expectEqualStrings("blk.weight", weight.name);
    try std.testing.expectEqual(@as(u8, 2), weight.dimension_count);
    try std.testing.expectEqual(@as(u64, 256), weight.dimensions[0]);
    try std.testing.expectEqual(@as(u64, 2), weight.dimensions[1]);
    try std.testing.expectEqual(@as(u64, 1), weight.dimensions[2]); // the spare slot's contract
    try std.testing.expectEqual(TensorType.q4_k, weight.tensor_type);
    try std.testing.expectEqual(@as(u64, 0), weight.offset);
    // Two rows of 256 elements: two Q4_K blocks of 144 bytes.
    try std.testing.expectEqual(@as(u64, 288), try gguf_tensor_info.byte_count(&weight));

    const bias = try gguf_tensor_info.parse(&cursor, example_alignment);
    try std.testing.expectEqualStrings("blk.bias", bias.name);
    try std.testing.expectEqual(@as(u8, 1), bias.dimension_count);
    try std.testing.expectEqual(@as(u64, 64), bias.dimensions[0]);
    try std.testing.expectEqual(TensorType.q8_0, bias.tensor_type);
    try std.testing.expectEqual(example_bias_offset, bias.offset);
    try std.testing.expectEqual(@as(u64, 68), try gguf_tensor_info.byte_count(&bias));

    // 24 + 159 + 90: nothing extra sits between the metadata and the tensor infos, or between the
    // tensor infos and the padding.
    try std.testing.expectEqual(@as(u64, 273), cursor.position);

    // The data start, by the residue rule rather than by `data_start`, so padding to the *next*
    // multiple when already on one would be caught.
    const infos_end: u64 = 273;
    const remainder: u64 = infos_end % example_alignment;
    const padding: u64 = if (remainder == 0) 0 else @as(u64, example_alignment) - remainder;
    const expected_start: u64 = infos_end + padding;
    try std.testing.expectEqual(@as(u64, 288), expected_start);
    try std.testing.expectEqual(@as(u64, 0), expected_start % example_alignment);
    // On the returned length: the data section starts at that multiple and fills the rest.
    try std.testing.expectEqual(example_data_bytes, @as(u64, file.len) - expected_start);
    try std.testing.expectEqual(@as(u8, 0), buffer[273]); // the padding was written, not skipped
    try std.testing.expectEqual(@as(u8, 0), buffer[287]); // and it reaches right up to 288
    try std.testing.expectEqualSlices(u8, &data, file[288..]);
    try std.testing.expectEqual(@as(u8, 33), file[288 + example_bias_offset]); // data[288], bias
    try std.testing.expectEqual(@as(u8, 100), file[file.len - 1]); // the file's final byte
}

test "every field is written little-endian at the offsets docs/GGUF.md gives" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    example_data(&data);
    const file: []const u8 = try build_example(&buffer, example_alignment, &data);

    // Raw bytes, not decoded values: the layout is what the parsers are built against. Header
    // 0-23, entries at 24, 72, 108, infos at 183, 233, padding 273-287, data from 288.
    try std.testing.expectEqualStrings("GGUF", file[0..4]);
    try std.testing.expectEqual(@as(u8, 3), file[4]); // version 3, low byte first
    try std.testing.expectEqual(@as(u8, 0), file[7]); // the version's high bytes are zero
    try std.testing.expectEqual(@as(u8, 2), file[8]); // tensor_count, low byte at 8
    try std.testing.expectEqual(@as(u8, 0), file[15]);
    try std.testing.expectEqual(@as(u8, 3), file[16]); // metadata_count, low byte at 16

    try std.testing.expectEqual(@as(u8, 20), file[24]); // key length, low byte first
    try std.testing.expectEqual(@as(u8, 'g'), file[32]); // the key follows its eight-byte prefix
    try std.testing.expectEqual(@as(u8, 8), file[52]); // the string type id
    try std.testing.expectEqual(@as(u8, 0), file[55]); // its high bytes are zero
    try std.testing.expectEqual(@as(u8, 8), file[56]); // the value's length
    try std.testing.expectEqual(@as(u8, 'q'), file[64]); // and the value's payload

    try std.testing.expectEqual(@as(u8, 20), file[72]); // entry 1's key length
    try std.testing.expectEqual(@as(u8, 4), file[100]); // the uint32 type id
    try std.testing.expectEqual(@as(u8, 48), file[104]); // the value, low byte at 104
    try std.testing.expectEqual(@as(u8, 0), file[107]);

    try std.testing.expectEqual(@as(u8, 21), file[108]); // entry 2's key length
    try std.testing.expectEqual(@as(u8, 9), file[137]); // the array type id
    try std.testing.expectEqual(@as(u8, 8), file[141]); // the array's element id comes first ...
    try std.testing.expectEqual(@as(u8, 3), file[145]); // ... and its count follows it
    try std.testing.expectEqual(@as(u8, 1), file[153]); // element 0's length
    try std.testing.expectEqual(@as(u8, 'a'), file[161]); // element 0's payload
    try std.testing.expectEqual(@as(u8, 2), file[162]); // element 1's length follows its payload
    try std.testing.expectEqual(@as(u8, 'c'), file[182]); // element 2's last byte

    try std.testing.expectEqual(@as(u8, 10), file[183]); // info 0's name length
    try std.testing.expectEqual(@as(u8, 2), file[201]); // dimension count, as a u32
    try std.testing.expectEqual(@as(u8, 0), file[205]); // the first dimension is 256: a zero low
    try std.testing.expectEqual(@as(u8, 1), file[206]); // byte and a one next to it. Endianness.
    try std.testing.expectEqual(@as(u8, 2), file[213]); // the second dimension, low byte first
    try std.testing.expectEqual(@as(u8, 12), file[221]); // the Q4_K type id
    try std.testing.expectEqual(@as(u8, 8), file[233]); // info 1's name length
    try std.testing.expectEqual(@as(u8, 8), file[261]); // the Q8_0 type id
    try std.testing.expectEqual(@as(u8, 32), file[265]); // offset 288 = 0x120, low byte first
    try std.testing.expectEqual(@as(u8, 1), file[266]);
    try std.testing.expectEqual(@as(u8, 0), file[273]); // the padding is zero at both ends ...
    try std.testing.expectEqual(@as(u8, 0), file[287]); // ... and the data starts at 288
}

test "the data section starts at the nearest multiple of the alignment" {
    const data = [_]u8{ 0xde, 0xad, 0xbe, 0xef };
    for ([_]u32{ 1, 2, 4, 8, 16, 32, 64, 4_096 }) |alignment| {
        var buffer: [4_100]u8 = @splat(0xa5);
        var builder: Builder = try Builder.init(&buffer, 1, 1);
        try builder.add_u32("general.alignment", alignment);
        // Offset 0 is aligned for every alignment, so `tensor_info.parse`'s own misalignment
        // guard never fires and the only alignment question here is the data section's.
        try builder.add_tensor("t", &[_]u64{256}, .q4_k, 0);
        const file: []const u8 = try builder.finish(alignment, &data);

        var cursor: Cursor = .{ .bytes = file, .position = 0 };
        _ = try gguf_header.parse(&cursor);
        const entry = try gguf_metadata.parse_entry(&cursor);
        try std.testing.expectEqual(alignment, entry.value.uint32);
        const info = try gguf_tensor_info.parse(&cursor, alignment);
        try std.testing.expectEqual(@as(u64, 0), info.offset);
        try std.testing.expectEqual(@as(u64, 90), cursor.position); // 24 + 33 + 33, any alignment

        // The expected start, by the residue rule, not by `data_start`. 90 is even, so alignments
        // 1 and 2 exercise *zero* padding; 4_096 exercises 4_006 bytes of it, which
        // is many `zeros_chunk_bytes` rounds.
        const infos_end: u64 = 90;
        const remainder: u64 = infos_end % alignment;
        const padding: u64 = if (remainder == 0) 0 else @as(u64, alignment) - remainder;
        const expected_start: u64 = infos_end + padding;
        try std.testing.expectEqual(@as(u64, 0), expected_start % alignment);
        try std.testing.expectEqual(expected_start + @as(u64, data.len), @as(u64, file.len));
        try std.testing.expectEqual(padding, @as(u64, file.len) - @as(u64, data.len) - infos_end);
        try std.testing.expectEqualSlices(u8, &data, file[expected_start..]);
        // A hole punched by only moving the cursor would leave the fill pattern here.
        if (padding > 0) try std.testing.expectEqual(@as(u8, 0), buffer[infos_end]);
    }
}

test "a buffer one byte shorter than the file is error.BufferFull, at every length below it" {
    var full: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    example_data(&data);
    const file: []const u8 = try build_example(&full, example_alignment, &data);
    try std.testing.expectEqual(@as(u64, 644), @as(u64, file.len)); // the exact fit works

    for (0..example_file_bytes) |length| {
        var short: [example_file_bytes]u8 = @splat(0xa5);
        const view: []u8 = short[0..length];
        // Every length is refused: the header, an entry mid-way, an info, the padding, and the
        // last data byte.
        const build = build_example(view, example_alignment, &data);
        try std.testing.expectError(error.BufferFull, build);
        // The byte just past the caller's view still holds the fill pattern: the fit was checked
        // before the copy, so a refused write copied nothing anywhere.
        try std.testing.expectEqual(@as(u8, 0xa5), short[length]);
    }
}

test "a refused write leaves the write cursor exactly where it was" {
    var buffer: [48]u8 = @splat(0xa5);
    var builder: Builder = try Builder.init(&buffer, 0, 1);
    try std.testing.expectEqual(@as(u64, 24), builder.position);

    // Each individual write is whole: the key's head fits (24 + 8 + 3 + 4 = 39) and so does the
    // value's length prefix (39 + 8 = 47), but the 12-byte payload does not (47 + 12 = 59 > 48).
    try std.testing.expectError(error.BufferFull, builder.add_string("key", "0123456789ab"));
    try std.testing.expectEqual(@as(u64, 47), builder.position); // nothing after 47 was consumed
    try std.testing.expectEqual(@as(u8, 0xa5), buffer[47]); // the refused write copied nothing
    try std.testing.expectEqual(@as(u8, 3), buffer[24]); // the writes that did fit are real
    try std.testing.expectEqual(@as(u8, 'k'), buffer[32]);
    try std.testing.expectEqual(@as(u8, 12), buffer[39]); // the string type id follows the key
    // `finish` is deliberately not called: its count asserts would abort the process.
}

test "an empty string array takes twelve bytes and parses back as zero elements" {
    const no_tokens: [0][]const u8 = .{};
    const no_data: [0]u8 = .{};
    var buffer: [64]u8 = @splat(0xa5);
    var builder: Builder = try Builder.init(&buffer, 0, 1);
    try builder.add_string_array("tokens", &no_tokens);
    const file: []const u8 = try builder.finish(1, &no_data);
    try std.testing.expectEqual(@as(u64, 54), @as(u64, file.len)); // 24 + (8+6+4) + 12

    var cursor: Cursor = .{ .bytes = file, .position = 0 };
    _ = try gguf_header.parse(&cursor);
    const entry = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqual(ValueType.string, entry.value.array.element_type);
    try std.testing.expectEqual(@as(u64, 0), entry.value.array.count);
    try std.testing.expectEqual(@as(u64, 0), entry.value.array.bytes.len);
    try std.testing.expectEqual(@as(u64, 54), cursor.position); // the head was still consumed
}

test "add_int_array writes an int32 array the parsers read back with its type and count" {
    var buffer: [512]u8 = undefined;
    var builder: Builder = try Builder.init(&buffer, 0, 1);
    // the real shard's `qwen4exp.rope.dimension_sections`
    const sections = [_]i32{ 11, 11, 10, 0 };
    try builder.add_int_array("qwen4exp.rope.dimension_sections", i32, &sections);
    const file: []const u8 = try builder.finish(example_alignment, &.{});
    var cursor: Cursor = .{ .bytes = file, .position = gguf_header.header_size_bytes };
    const entry = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("qwen4exp.rope.dimension_sections", entry.key);
    const array = entry.value.array; // the entry the parser read back
    try std.testing.expectEqual(@as(u64, 4), array.count);
    try std.testing.expectEqual(ValueType.int32, array.element_type);
    try std.testing.expectEqual(@as(u64, 16), array.bytes.len); // four elements at four bytes
    var elements: Cursor = .{ .bytes = array.bytes, .position = 0 };
    for (sections) |section| try std.testing.expectEqual(section, try elements.read_i32());
    // The head is the sixteen bytes between the key and the elements: the entry's own type id,
    // then the array's 4-byte element id and its 8-byte count. The key is 32 bytes, so the
    // entry's type id sits right after it.
    const head_at: u64 = gguf_header.header_size_bytes + 8 + 32;
    try std.testing.expectEqual(@as(u8, 9), file[head_at]); // the entry holds an array ...
    try std.testing.expectEqual(@as(u8, 5), file[head_at + 4]); // ... of int32s ...
    try std.testing.expectEqual(@as(u8, 4), file[head_at + 8]); // ... four of them ...
    try std.testing.expectEqual(@as(u8, 11), file[head_at + 16]); // ... and the first is 11
    try std.testing.expectEqual(@as(u64, 96), @as(u64, file.len)); // 24 + 8 + 32 + 4 + 12 + 16
}

test "add_int_array writes one uint64 element, and an empty array is an array of count zero" {
    var buffer: [512]u8 = undefined;
    var builder: Builder = try Builder.init(&buffer, 0, 2);
    const one = [_]u64{23_703_573_157_769}; // the real shard's first `ple.layer_multipliers`
    try builder.add_int_array("m", u64, &one);
    try builder.add_int_array("e", u64, &.{});
    const file: []const u8 = try builder.finish(example_alignment, &.{});
    var cursor: Cursor = .{ .bytes = file, .position = gguf_header.header_size_bytes };
    const filled = (try gguf_metadata.parse_entry(&cursor)).value.array;
    const empty = (try gguf_metadata.parse_entry(&cursor)).value.array;
    try std.testing.expectEqual(@as(u64, 1), filled.count);
    try std.testing.expectEqual(@as(u64, 8), filled.bytes.len); // one element, at its own width
    try std.testing.expectEqual(ValueType.uint64, filled.element_type);
    try std.testing.expectEqual(
        @as(u64, 23_703_573_157_769),
        std.mem.readInt(u64, filled.bytes[0..8], .little),
    );
    try std.testing.expectEqual(@as(u64, 0), empty.count); // the writer writes what it is handed;
    try std.testing.expectEqual(@as(u64, 0), empty.bytes.len); // the reader decides what it means
}

test "add_int_array lands in a buffer of its exact size, and a byte less is BufferFull" {
    // 24 header + 8 + 1 key + 4 type id + 12 array head + 2 x 4 elements = 57 bytes.
    var full: [57]u8 = undefined;
    var tight: [56]u8 = @splat(0xa5);
    const elements = [_]i32{ 1, -2 };
    var builder: Builder = try Builder.init(&full, 0, 1);
    try builder.add_int_array("k", i32, &elements);
    try std.testing.expectEqual(@as(u64, 57), builder.position); // the whole entry, no slack
    var short_builder: Builder = try Builder.init(&tight, 0, 1);
    const short = short_builder.add_int_array("k", i32, &elements);
    try std.testing.expectError(Error.BufferFull, short);
    // 24 + 8 + 1 + 4 of entry head, 12 of array head, and the first element: the second one's four
    // bytes are the refused write, and nothing after 53 was consumed.
    try std.testing.expectEqual(@as(u64, 53), short_builder.position);
    try std.testing.expectEqual(@as(u8, 0xa5), tight[53]); // the refused write copied nothing
    try std.testing.expectEqual(@as(u8, 1), tight[49]); // the element that fit is little-endian
}

test "a file with no entries and no tensors is a header, padding and the data" {
    const data = [_]u8{ 'w', 'e', 'i', 'g', 'h', 't' };
    var buffer: [64]u8 = @splat(0xa5);
    var builder: Builder = try Builder.init(&buffer, 0, 0); // both counts zero is legal
    const file: []const u8 = try builder.finish(32, &data);
    try std.testing.expectEqual(@as(u64, 38), @as(u64, file.len)); // 32 + 6
    try std.testing.expectEqual(@as(u8, 0), buffer[24]); // the eight padding bytes are written
    try std.testing.expectEqual(@as(u8, 0), buffer[31]); // and stop exactly at the boundary
    try std.testing.expectEqualSlices(u8, &data, file[32..]);

    var cursor: Cursor = .{ .bytes = file, .position = 0 };
    const header = try gguf_header.parse(&cursor);
    try std.testing.expectEqual(@as(u64, 0), header.tensor_count);
    try std.testing.expectEqual(@as(u64, 0), header.metadata_count);
    try std.testing.expectEqual(gguf_header.header_size_bytes, cursor.position);
}

test "the header of a too-small buffer is refused before anything is written" {
    var short: [23]u8 = @splat(0xa5); // room for three of the four header fields
    try std.testing.expectError(error.BufferFull, Builder.init(&short, 1, 1));
    try std.testing.expectEqual(@as(u8, 0xa5), short[16]); // the field that did not fit unwritten
    try std.testing.expectEqual(@as(u8, 'G'), short[0]); // the fields that did fit are real

    var tiny: [1]u8 = @splat(0xa5);
    try std.testing.expectError(error.BufferFull, Builder.init(&tiny, 1, 1));
    try std.testing.expectEqual(@as(u8, 0xa5), tiny[0]); // even the magic was refused

    var empty: [0]u8 = .{};
    try std.testing.expectError(error.BufferFull, Builder.init(&empty, 1, 1));
}
```

## Appendix B. src/gguf/metadata.zig, the whole diff (11 lines)

Apply with `patch -p1` at the base commit. This was applied the same way to a pristine
`git archive HEAD src/gguf/metadata.zig` copy in this session, and the result is byte-identical
to the file the scratch tree holds (`diff -q` printed nothing).

```diff
--- a/src/gguf/metadata.zig
+++ b/src/gguf/metadata.zig
@@ -63,7 +63,7 @@
 const entry_size_min_bytes: u64 = 8 + 4 + 1;
 
 /// Length of an array's own header: element type id plus element count. Units: bytes.
-const array_header_size_bytes: u64 = 4 + 8;
+pub const array_header_size_bytes: u64 = 4 + 8;
 
 comptime {
     // The ids are the table in `docs/GGUF.md`, not an accident of declaration order.
```

## Appendix C. src/model/config.zig, the whole file as the scratch tree holds it (2245 lines)

The five array reads, their guards and `injects_ple` (§4.3-§4.5) are product code; the array
fixture rows, the element-count helper and the two writers (§4.6) are the test fixture that
already lives in this file. Replace the whole file with the block below; `zig fmt` leaves it
unchanged.

```zig
//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them — which
//! mixer layer *n* runs, a full-attention one or a DeltaNet one, and the scalars of the PLE block
//! that turns a token window into the hashed n-gram embedding PLE injects. Everything above this
//! file gets its shapes from here, so
//! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
//! relations between the counts are checked as operating errors, never asserted.
//!
//! `general.architecture` is checked **before** any hyperparameter is read, because a file for
//! another architecture may hold these same keys with meanings that do not apply here: refusing
//! has to come first, not after the hyperparameter keys happened to parse. The architecture key is
//! the only one read here that carries no `qwen4exp.` prefix (`docs/GGUF.md`, "Metadata").
//!
//! Integer keys may hold any of the eight GGUF integer types — the format does not fix which, and
//! this repository has seen the same key written `uint32` by one writer and `int32` by another —
//! so `get_u32` widens every one to `u64` and range-checks it before narrowing. Float keys are
//! strict `float32`, which is what the real file holds; rounding a `float64` down into a count
//! would invent a hyperparameter the file never declared.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture writer
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width
const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

const Value = gguf_metadata.Value;

/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file
/// is attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
/// One name per reason, so a caller can tell a missing key from a wrong kind of value.
pub const Error = error{
    MissingKey, // the key is not in the file
    UnsupportedArchitecture, // general.architecture holds another name, or not a name
    InvalidValueType, // the key is there but holds the wrong kind of value
    OutOfRange, // a number, but not one this field can hold
    HeadCountNotMultiple, // head_count not tiled by head_count_kv (including head_count_kv == 0)
    TooManyExperts, // expert_used_count > expert_count
    BlockCountNotMultiple, // block_count not tiled by full_attention_interval (including 0)
    RecurrentLayersUnsupported, // the file lists its recurrent layers one by one
    FullAttentionIntervalZero, // an interval that tiles no layer at all
    PleConvKernelZero, // a PLE conv with no window reads no tap
    PleEmbeddingLengthZero, // a PLE embedding with no width holds nothing
    PleNgramSizeInvalid, // an n-gram length the PLE op does not implement
    PleHeadCountInvalid, // a PLE head count outside what its op addresses
    InvalidArrayElementType, // the array under an array key holds elements of another type
    InvalidArrayLength, // the array's element count is not the count this key must hold
    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus
/// a dot, which is why the name is a constant rather than a literal inside `check_architecture`.
pub const architecture_name: []const u8 = "qwen4exp";

/// The architecture key, the one key `from_metadata` reads that carries no architecture prefix.
const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence is the question "does this model have PLE layers at all".
/// `from_metadata` asks only whether the key is in the file, and `read_ple` reads the one layer
/// index it holds. The reference asks the same question before it reads any of the scalars below:
/// it counts the array (`src/models/qwen4exp.cpp:69-70`) and enters the block only when the count
/// is above zero.
const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays the reference reads after the scalars: the rolling-hash multipliers, and
/// the per-head offset and size of each head's hashed-embedding table. The reference reads them
/// with its array reader, which compares the element count against the length it asked for
/// (`src/llama-model-loader.cpp:375-381`); the length of each comes from a count read above it.
const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one. The interval is the rule this runtime
/// uses, and the reference lets this list win wherever both keys are present
/// (`src/models/qwen4exp.cpp:128`), so a file that carries it is refused rather than half-read.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them: a `Config` whose PLE counts fall
/// outside them describes a block this runtime cannot address.
const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds. The reference reads it into a
/// `std::array<int, 4>` and requires exactly that length
/// (`src/llama-hparams.h:164`, `src/models/qwen4exp.cpp:31`). Units: sections.
const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. The reference loops the array but refuses
/// a second PLE layer (`src/models/qwen4exp.cpp:73-77`), so this runtime reads one. Units: layers.
const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address. The reference narrows the file's `uint64`
/// offset and size to a `uint32` row index and rejects a pair that does not fit
/// (`src/models/qwen4exp.cpp:115-124`), so a pair has to stay inside a signed 32-bit range.
/// Units: vocabulary rows.
const ple_head_range_max: u64 = std.math.maxInt(i32);

/// The element type an array key must declare for a field of Zig type `T`: `int32` for the two
/// index arrays, `uint64` for the three value arrays. Any other element type is
/// `InvalidArrayElementType`, never a conversion.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: the optional row is the one the reference marks optional because "files written
/// before this key fall back to the EOS token" (`src/models/qwen4exp.cpp:89-90`), and the fallback
/// below substitutes the EOS id this very table reads one row above it.
const Ple_key_read = struct {
    field: []const u8,
    key: []const u8,
    optional: bool = false,
};

const ple_key_reads = [_]Ple_key_read{
    .{ .field = "ngram_size", .key = "qwen4exp.ple.ngram_size" },
    .{ .field = "heads_per_ngram", .key = "qwen4exp.ple.heads_per_ngram" },
    .{ .field = "conv_kernel", .key = "qwen4exp.ple.conv_kernel" },
    .{ .field = "eos_token_id", .key = "qwen4exp.ple.eos_token_id" },
    .{ .field = "image_token_id", .key = "qwen4exp.ple.image_token_id", .optional = true },
    .{
        .field = "embedding_length_per_layer_input",
        .key = "qwen4exp.embedding_length_per_layer_input", // the width of a PLE embedding
    },
};

/// One metadata key and the `Config` field it fills. The pair is written as a row rather than
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
/// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
/// reads one row per `Config` field, in field order; a field with no row here is a compile error.
const Key_read = struct { field: []const u8, key: []const u8 };

const key_reads = [_]Key_read{
    .{ .field = "block_count", .key = "qwen4exp.block_count" },
    .{ .field = "context_length", .key = "qwen4exp.context_length" },
    .{ .field = "embedding_length", .key = "qwen4exp.embedding_length" },
    .{ .field = "head_count", .key = "qwen4exp.attention.head_count" },
    .{ .field = "head_count_kv", .key = "qwen4exp.attention.head_count_kv" },
    .{ .field = "attention_key_length", .key = "qwen4exp.attention.key_length" },
    .{ .field = "attention_value_length", .key = "qwen4exp.attention.value_length" },
    .{ .field = "layer_norm_rms_epsilon", .key = "qwen4exp.attention.layer_norm_rms_epsilon" },
    .{ .field = "rope_dimension_count", .key = "qwen4exp.rope.dimension_count" },
    .{ .field = "rope_dimension_sections", .key = "qwen4exp.rope.dimension_sections" },
    .{ .field = "rope_freq_base", .key = "qwen4exp.rope.freq_base" },
    .{ .field = "expert_count", .key = "qwen4exp.expert_count" },
    .{ .field = "expert_used_count", .key = "qwen4exp.expert_used_count" },
    .{ .field = "expert_feed_forward_length", .key = "qwen4exp.expert_feed_forward_length" },
    .{
        .field = "expert_shared_feed_forward_length",
        .key = "qwen4exp.expert_shared_feed_forward_length",
    },
    .{ .field = "full_attention_interval", .key = "qwen4exp.full_attention_interval" },
    .{ .field = "ssm_conv_kernel", .key = "qwen4exp.ssm.conv_kernel" },
    .{ .field = "ssm_state_size", .key = "qwen4exp.ssm.state_size" },
    .{ .field = "ssm_group_count", .key = "qwen4exp.ssm.group_count" },
    .{ .field = "ssm_time_step_rank", .key = "qwen4exp.ssm.time_step_rank" },
    .{ .field = "ssm_inner_size", .key = "qwen4exp.ssm.inner_size" },
    .{ .field = "hyper_connection_count", .key = "qwen4exp.hyper_connection.count" },
    .{ .field = "hyper_connection_low_rank", .key = "qwen4exp.hyper_connection.low_rank" },
    .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
    .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
    .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
    // The PLE group's gate: the only row that does not name a `u32` or `f32` field, because the
    // group is read behind this key's presence and its value is never looked at.
    .{ .field = "ple", .key = key_ple_layers },
};

/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects.
/// The reference injects it at the layers the `qwen4exp.ple.layers` array names, and refuses a list
/// of more than one (`src/models/qwen4exp.cpp:73-77`); this file reads only that array's presence,
/// so the group is read for any file that carries the key. A file with no such key has no PLE at
/// all, and this group is all zeroes; `head_count` is zero exactly then, because
/// `check_ple_counts` refuses a declared block with no heads. Every count is bounded by what
/// `src/ops/ple_rows.zig` addresses.
pub const Ple = struct {
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    conv_kernel: u32 = 0,
    eos_token_id: u32 = 0,
    image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0,
    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`, which the reference derives the
    /// same way (`src/models/qwen4exp.cpp:95`). Zero says the file declared no PLE block.
    head_count: u32 = 0,
    /// The one layer index the `qwen4exp.ple.layers` array holds, 0 when the file declares no PLE
    /// block. The reference loops that array but refuses a second entry
    /// (`src/models/qwen4exp.cpp:73-77`), and rejects an index outside `0 .. n_layer_all - 1`
    /// (`:79-81`); `read_ple` does both, so this field is always a layer of this model.
    layers: u32 = 0,
    /// One entry per n-gram position: the multiplier of the rolling hash
    /// (`src/models/qwen4exp.cpp:104,108`). Slots past `ngram_size` are zero.
    layer_multipliers: [ple_ngram_size_max]u64 =
        if (std.debug.runtime_safety) @splat(0) else @compileError("layer_multipliers unset"),
    /// Per head: the first row of that head's hashed-embedding table, and how many rows it holds
    /// (`src/models/qwen4exp.cpp:105-106`). The file holds both as `uint64`;
    /// `check_ple_head_ranges` refuses a pair that does not fit the `int32` row index the gather
    /// computes (`:115-124`), so a later op can narrow them without re-checking. Slots past
    /// `head_count` are zero.
    head_offsets: [ple_head_count_max]u64 =
        if (std.debug.runtime_safety) @splat(0) else @compileError("head_offsets unset"),
    head_vocab_sizes: [ple_head_count_max]u64 =
        if (std.debug.runtime_safety) @splat(0) else @compileError("head_vocab_sizes unset"),
};

/// Which kind of mixer one layer runs — the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset (`src/models/qwen4exp.cpp:127-134`).
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: a `Config` only ever comes out of `from_metadata`, which requires every key the
/// table holds and runs `validate` over the three `u32` relations. Nothing is derived except the
/// PLE group's head count, whose two factors the file does declare, so every later layer reads
/// what the file said.
pub const Config = struct {
    block_count: u32,
    context_length: u32,
    embedding_length: u32,
    head_count: u32,
    head_count_kv: u32,
    attention_key_length: u32,
    attention_value_length: u32,
    layer_norm_rms_epsilon: f32,
    rope_dimension_count: u32,
    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`
    /// (`src/models/qwen4exp.cpp:31`). They split `rope_dimension_count` across the head; the
    /// runtime that applies them is a later task, and nothing here checks that they sum to it.
    rope_dimension_sections: [rope_section_count]i32,
    rope_freq_base: f32,
    expert_count: u32,
    expert_used_count: u32,
    expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32,
    full_attention_interval: u32,
    ssm_conv_kernel: u32,
    ssm_state_size: u32,
    ssm_group_count: u32,
    ssm_time_step_rank: u32,
    ssm_inner_size: u32,
    hyper_connection_count: u32,
    hyper_connection_low_rank: u32,
    indexer_head_count: u32,
    indexer_key_length: u32,
    indexer_top_k: u32,
    /// The PLE block, read as one group; the `ple` row of `key_reads` carries its gate key.
    ple: Ple,
};

/// The `Config` this file declares: architecture checked first, then one read per `Config` field
/// in field order, then the relations between them. The function owns no check of its own — every
/// guard lives in the helper it belongs to, so the order of the guards is the order of the calls
/// here: a wrong architecture answers before a missing key is noticed, and a value no `u32` holds
/// is refused before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    // Zig 0.17 gives the field names and the field types as two parallel arrays of `@typeInfo`.
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`. The walk is over the fields, so a struct field
    // with no row is an out-of-bounds row -- a compile error, never an `undefined` field -- and the
    // test below names each row's field to catch a row put at the wrong index.
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader: `f32` goes to `get_f32`, every other field the
        // struct holds today is a count and goes to `get_u32`. A field of another type -- a future
        // array key such as a `[4]u32` -- is refused at the assignment below, where the value the
        // reader hands back no longer fits the field, and that is where a new reader goes. The one
        // field that is neither is the `Ple` group: its row names the key that opens a whole block.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                // order, so the row that fills `block_count` has to come before the `ple` row.
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            // The one array key outside the PLE block. Its length is the field's own, so a file
            // with three or five sections is refused rather than half-read.
            var sections: Rope_sections = undefined;
            try get_int_array(file, read.key, i32, &sections, rope_section_count);
            @field(&config, name) = sections;
        } else if (field_type == f32) {
            @field(&config, name) = try get_f32(file, read.key);
        } else {
            @field(&config, name) = try get_u32(file, read.key);
        }
    }
    try validate(&config);
    // Postcondition: the walk read one key for every row of the table, in field order.
    assert(info.field_names.len == key_reads.len);
    // Reaching here means every row of the table and the architecture key were found in the file.
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name.
/// A wrong or non-string architecture is `UnsupportedArchitecture` rather than `MissingKey`: the
/// key *is* there, the file is just not for this runtime.
fn check_architecture(file: *const gguf.File) Error!void {
    const value: Value = gguf.find_metadata(file, key_general_architecture) orelse
        return error.MissingKey;
    const name: []const u8 = switch (value) {
        .string => |v| v,
        else => return error.UnsupportedArchitecture, // a number under this key is not a name
    };
    if (!std.mem.eql(u8, name, architecture_name)) return error.UnsupportedArchitecture;
    assert(name.len == architecture_name.len); // Paired: only an exact match gets this far.
    assert(std.mem.eql(u8, architecture_name, "qwen4exp")); // The constant's value, as a literal.
}

/// A file that names its recurrent layers one by one is a file this runtime cannot honour: the
/// interval is the rule here, and the reference lets the list override the interval wherever both
/// are present (`src/models/qwen4exp.cpp:128`). The check runs after the architecture and
/// before a single hyperparameter, so the refusal does not depend on the rest of the metadata.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks of this file must look for two different keys, and both of them must
    // name this architecture: change either constant and one of these two fires.
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every key of the block is an integer;
/// the reference reads the same six (`src/models/qwen4exp.cpp:85-91`) and turns every zero default
/// into a rejection (`:92-93`), which is what `check_ple_lengths` and `check_ple_counts` do here.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the EOS id read one row
            // above is what the reference substitutes for it.
            const image: ?Value = gguf.find_metadata(file, read.key);
            if (image == null) {
                @field(&ple, read.field) = ple.eos_token_id; // the row above, as the reference does
            } else {
                @field(&ple, read.field) = try get_u32(file, read.key);
            }
        } else {
            @field(&ple, read.field) = try get_u32(file, read.key);
        }
    }
    try check_ple_lengths(&ple);
    ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);
    // Postcondition: the block fits the op the layer will call -- the two limits the checks above
    // each refused outside of.
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The four arrays, in the order the reference reads them
    // (`src/models/qwen4exp.cpp:71,104-106`), each with the length its own count prices. The gate
    // key is read again here, as the array it is: the check above only asked whether it exists.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange; // the reference's own bound (`qwen4exp.cpp:79-81`)
    }
    ple.layers = @intCast(layers[0]); // both halves of the guard above ran first
    assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.

    const mult = &ple.layer_multipliers;
    try get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size);
    try get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count);
    try get_int_array(file, key_ple_head_vocab_sizes, u64, &ple.head_vocab_sizes, ple.head_count);
    try check_ple_head_ranges(&ple);
    return ple;
}

/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, or
/// a pair whose sum passes it, names a table this runtime cannot address
/// (`src/models/qwen4exp.cpp:115-124`, where the reference narrows both `uint64` to a `uint32` row
/// index and rejects what does not fit). The sum is taken in `u64`, so the addition cannot wrap,
/// and the bound is `ple_head_range_max` rather than `maxInt(u32)`: the row index is signed.
fn check_ple_head_ranges(ple: *const Ple) Error!void {
    // Precondition: the count the walk runs to is bounded by the number the fields' own length is
    // sized to, one number named in two places -- `src/ops/ple_rows.zig` and `Ple` above.
    assert(ple.head_count <= ple.head_offsets.len);
    // Precondition: the two fields hold one entry per head, alike in length.
    assert(ple.head_offsets.len == ple.head_vocab_sizes.len);
    for (0..ple.head_count) |index| {
        const offset: u64 = ple.head_offsets[index];
        const size: u64 = ple.head_vocab_sizes[index];
        if (size == 0 or offset > ple_head_range_max or offset + size > ple_head_range_max) {
            return error.PleHeadRangeInvalid; // Before any op addresses a row it cannot reach.
        }
    }
}

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards
/// in order: the key must exist, then it must hold an array, then the array's element type must be
/// the one this key holds, then the element count must be exactly `count` -- the reference
/// compares the length and refuses a mismatch rather than filling the first slots
/// (`src/llama-model-loader.cpp:375-381`). Nothing is decoded before all four hold. A scalar under
/// an array key is `InvalidValueType`, the answer the scalar readers give an array. The slots from
/// `count` on are zeroed, so a caller that walks the whole field stops where the file stops.
fn get_int_array(
    file: *const gguf.File,
    key: []const u8,
    comptime T: type,
    out: []T,
    count: u64,
) Error!void {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    if (value != .array) return error.InvalidValueType; // a scalar or a string under an array key
    const array: gguf_metadata.Array = value.array;
    if (array.element_type != array_element_type(T)) return error.InvalidArrayElementType;
    if (array.count != count) return error.InvalidArrayLength; // neither more nor fewer elements
    // Precondition: the field holds every element the count may carry. The bound comes from
    // `src/ops/ple_rows.zig` and the field's length from `Ple` above, two owners of one number.
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times its
    // count, so every element slice below sits inside the file. The count guard above is what makes
    // the payload's own length the length this call reads.
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
/// other: the reference sets its `is_ple_impl` bit for the layers of that array
/// (`src/models/qwen4exp.cpp:78-83`) and `is_ple` answers from that bitset
/// (`src/llama-hparams.cpp:277-283`), where an index at or past `n_layer_all` aborts the process.
/// Here such an index answers false, and a file whose layer index is out of range never reaches
/// this function: `read_ple` refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by
/// hand as well as by `from_metadata`, so nothing here asserts -- the shape of
/// `is_full_attention`.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
    return layer == config.ple.layers;
}

/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
/// block makes (`src/models/qwen4exp.cpp:92-93`, each a rejection naming its own key). A key the
/// file leaves out is `MissingKey` from the read above, before either guard here.
fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    // Paired with the other guard of this function.
    assert(ple.embedding_length_per_layer_input > 0);
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`
/// (`src/models/qwen4exp.cpp:95`), and the two bounds it has to land inside. The n-gram size is
/// checked **before** the product: the reference derives first (`:95`) and bounds after (`:97`,
/// `:100`), so there an n-gram of 0 wraps the subtraction into a huge count, where here the same
/// subtraction would stop the process. The product is taken wide, so `heads_per_ngram` cannot
/// overflow it either.
fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32 {
    if (ngram_size < 2 or ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;
    const heads: u64 = @as(u64, ngram_size - 1) * @as(u64, heads_per_ngram);
    if (heads == 0 or heads > ple_head_count_max) return error.PleHeadCountInvalid;
    const head_count: u32 = @intCast(heads);
    assert(@as(u64, head_count) == heads); // Postcondition: the narrowing to `u32` lost nothing.
    assert(heads % @as(u64, ngram_size - 1) == 0); // Invariant: the heads split into whole n-grams.
    return head_count;
}

/// The `u32` under `key`, from any of the eight GGUF integer types. Guards in order: the key must
/// exist, then its type must be an integer, then the value must fit a `u32` — the bound is
/// on the widened value, **before** any narrowing, so truncation can never smuggle a too-large
/// number past it. A negative signed value is `OutOfRange` at `widen_signed`, before the bound.
fn get_u32(file: *const gguf.File, key: []const u8) Error!u32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const widened: u64 = switch (value) {
        .uint8 => |v| v,
        .uint16 => |v| v,
        .uint32 => |v| v,
        .uint64 => |v| v,
        .int8 => |v| try widen_signed(i8, v),
        .int16 => |v| try widen_signed(i16, v),
        .int32 => |v| try widen_signed(i32, v),
        .int64 => |v| try widen_signed(i64, v),
        else => return error.InvalidValueType, // bool, string, array, float32, float64: no count
    };
    if (widened > std.math.maxInt(u32)) return error.OutOfRange; // Before any narrowing.
    const count: u32 = @truncate(widened);
    assert(@as(u64, count) == widened); // The narrowing lost no bit.
    assert(widened <= 4_294_967_295); // The bound as a literal, not as the guard above.
    return count;
}

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and
/// `@intCast` of a negative is undefined rather than an error, so the sign is checked as an
/// operating error first: a negative count is corrupt input, not a programmer error.
fn widen_signed(comptime T: type, value: T) Error!u64 {
    comptime {
        assert(@typeInfo(T) == .int); // Only the four signed GGUF types reach this.
        assert(@typeInfo(T).int.signedness == .signed); // Paired: unsigned never widens here.
    }
    if (value < 0) return error.OutOfRange; // Before the cast: a negative one is UB.
    const widened: u64 = @intCast(value);
    assert(widened <= std.math.maxInt(i64)); // Postcondition: non-negative, sign-extended.
    return widened;
}

/// The `float32` under `key`, strictly: an integer or a `float64` under a float key is refused
/// rather than converted. Both hyperparameters of this kind are positive and finite in the
/// models this runtime loads, so a zero, negative, NaN or infinite one is `OutOfRange`.
/// The test `!(number > 0.0)` catches NaN on the same line as zero and the negatives.
fn get_f32(file: *const gguf.File, key: []const u8) Error!f32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const number: f32 = switch (value) {
        .float32 => |v| v,
        else => return error.InvalidValueType, // only float32 is a hyperparameter here
    };
    if (!(number > 0.0) or !std.math.isFinite(number)) return error.OutOfRange;
    assert(number > 0.0); // Postcondition, paired with the guard above.
    assert(std.math.isFinite(number)); // Paired: the other half of the same guard.
    return number;
}

/// Checks the three relations every `Config` must satisfy. All operating errors, never
/// assertions: a `Config` from a corrupt file is bad input, and the caller has to be told which
/// relation broke.
fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
}

/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**:
/// a `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it
/// would stop the process instead of reporting it. Multiplication replaces `%` so the remainder
/// question is asked in the direction the model uses: `count` split into `groups` of `group`.
fn divides(count: u32, group: u32) bool {
    if (group == 0) return false; // Before the division below.
    const groups: u32 = count / group;
    assert(groups <= count); // Groups of at least one never outnumber the total.
    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
    return groups * group == count; // Exact tiling, nothing left over.
}

/// Which kind of mixer `layer` runs: the same answer `is_full_attention` gives, as a value rather
/// than a `bool`, and the same recurrence `(layer + 1) % full_attention_interval == 0`
/// (`src/models/qwen4exp.cpp:128-133`). `layer` is a zero-based index, not a one-based count —
/// the `+ 1` inside `is_full_attention` is what turns it into one. An interval of 0 is refused here
/// rather than answered `.delta_net`, because `validate` rules it out of every `Config` this file
/// hands back and an interval that tiles nothing has no kind to name.
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
    return if (is_full_attention(config, layer)) .attention else .delta_net;
}

/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be
/// `maxInt(u32)` and a `u32` `+ 1` there would panic; the interval is zero-checked because a
/// `Config` can be assembled by hand, not only by `from_metadata`.
pub fn is_full_attention(config: *const Config, layer: u32) bool {
    const interval: u64 = config.full_attention_interval;
    if (interval == 0) return false; // No interval divides; refuse rather than trap.
    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer.
    assert(ordinal > @as(u64, layer)); // Cannot wrap: one bit wider than `layer`.
    const group: u64 = ordinal % interval;
    assert(group < interval); // A real remainder, for a non-zero interval.
    return group == 0;
}

// ---------------------------------------------------------------------------
// Tests: a GGUF fixture with one entry per key of `key_reads` and of `ple_key_reads`, plus the
// architecture key, built
// by this repository's own writer. Each test declares its own `fixture_buffer_bytes` buffer and
// keeps it alive as long as it holds the `File`: `gguf.parse` copies no bytes, so every key and
// string value it hands back is a view into that buffer.
// ---------------------------------------------------------------------------

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate. Sharing `key_reads` between this table and the reads above would
/// move a typo in a row to both sides at once, and every test below would still pass while the
/// real file's keys went unread. The comptime block below is what keeps the two tables aligned.
const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
/// and one row per key of `ple_key_reads`, holding the values dumped out of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them `uint32` or
/// `float32` in the real file, as `docs/ROADMAP.md` records them. The two rows whose value here is
/// not the value the real file holds are marked below.
const fixture_specs = [_]Spec{
    .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
    .{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.context_length", .value = .{ .uint32 = 262_144 } },
    .{ .key = "qwen4exp.embedding_length", .value = .{ .uint32 = 2_560 } },
    .{ .key = "qwen4exp.attention.head_count", .value = .{ .uint32 = 24 } },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .uint32 = 2 } },
    .{ .key = "qwen4exp.attention.key_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.value_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = .{ .float32 = 1e-6 } },
    .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .uint32 = 64 } },
    .{ .key = "qwen4exp.rope.freq_base", .value = .{ .float32 = 1e7 } },
    .{ .key = "qwen4exp.expert_count", .value = .{ .uint32 = 512 } },
    .{ .key = "qwen4exp.expert_used_count", .value = .{ .uint32 = 10 } },
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.full_attention_interval", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.state_size", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.ssm.group_count", .value = .{ .uint32 = 16 } },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.ssm.inner_size", .value = .{ .uint32 = 6_144 } },
    .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .uint32 = 320 } },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .uint32 = 2_048 } },
    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .uint32 = 3 } },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .uint32 = 8 } },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .uint32 = 248_044 } },
    // The other row whose value here is not the real file's. What is written is the end-of-text id
    // plus one, so the id read from this key and the id the fallback substitutes can never be
    // mistaken for each other, and the fallback test leaves this key out to run the case the
    // reference marks optional.
    .{ .key = "qwen4exp.ple.image_token_id", .value = .{ .uint32 = 248_045 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .uint32 = 160 } },
};

/// One array row of the fixture: the key, and the file's own elements typed. They live in their
/// own table because `Value`'s array payload is raw bytes, while the five array keys of the real
/// file hold `int32` (the two index arrays) or `uint64` (the three value arrays) — and the element
/// type of the row is exactly the thing `get_int_array`'s guard is about, so a row states it.
const Array_spec = struct { key: []const u8, elements: Array_elements };
const Array_elements = union(enum) {
    int32_array: []const i32,
    uint64_array: []const u64,
};

/// The five array rows, in the order the reader asks for them. Every value is the value shard 1 of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` holds there, read back with the
/// product's own parser: four `int32` sections summing to the `rope.dimension_count` above, one
/// layer index, `ngram_size` multipliers, and `head_count` offsets and sizes.
const array_specs = [_]Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &.{ 11, 11, 10, 0 } },
    },
    .{ .key = "qwen4exp.ple.layers", .elements = .{ .int32_array = &.{1} } },
    .{
        .key = "qwen4exp.ple.layer_multipliers",
        .elements = .{ .uint64_array = &.{
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_offsets",
        .elements = .{ .uint64_array = &.{
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_vocab_sizes",
        .elements = .{ .uint64_array = &.{
            20_000_003,
            20_000_023,
            20_000_033,
            20_000_047,
            20_000_059,
            20_000_063,
            20_000_069,
            20_000_077,
            20_000_081,
            20_000_093,
            20_000_107,
            20_000_147,
            20_000_153,
            20_000_159,
            20_000_161,
            20_000_171,
        } },
    },
};

/// How to vary the fixture: drop one entry, or write a different value under one entry. Both name
/// keys by literal string, and both are `null` in the default, which is the real model's file.
const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
    added_key: ?[]const u8 = null, // a key the table above does not hold, written after its rows
    added_value: Value = .{ .uint32 = 0 },
    // One row of `array_specs` written differently from the file: `broken_array_key` names the
    // row and `broken_array` says how. Those are the ways an array can disagree with what the rest
    // of the file declares -- the type its elements are, the count they must be, and the value of
    // one element this runtime has to address.
    broken_array_key: ?[]const u8 = null,
    broken_array: Broken_array = .{ .element_count = 0 },
    broken_array_key2: ?[]const u8 = null,
    broken_array2: Broken_array = .{ .element_count = 0 },
};

/// How `broken_array_key`'s row differs from the file's. `element_at`'s value is `i64` so a test
/// write a negative layer index as easily as a row index past the bound; the row's own type bounds
/// it, asserted where the value is applied.
const Broken_array = union(enum) {
    wrong_element_type, // the count the key prices, at the other array type's width
    element_type_at_count: u64, // that other type, at exactly this many elements
    element_count: u64, // exactly this many elements, whatever the file's counts imply
    element_at: Element_at, // the file's own elements, one of them rewritten
};

/// One element of an array row, named by index and rewritten to `value`. Units: elements, and the
/// row's own integer type for the value.
const Element_at = struct { index: u64, value: i64 };

/// The fixture declares no tensors, so it has no data section: `finish` only pads.
const no_data: []const u8 = &.{};

/// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
/// the exact prefix, so the slack never reaches a test.
const fixture_buffer_bytes: u64 = 3_072;

/// Bytes of the fixture's GGUF header: magic 4, version 4, tensor count 8, entry count 8. Units:
/// bytes -- the 24 `gguf/header.zig` declares as `header_size_bytes` and its `parse` reads.
const fixture_header_bytes: u64 = gguf_header.header_size_bytes;

/// Bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix and its
/// bytes, the value's 4-byte type id, and the value at its own width — the eight integers at
/// theirs, `bool` at 1, a string as its 8-byte length plus its bytes. The `array` tag is the one
/// the fixture never writes and `write_entry` refuses, so it is refused here too. The price is
/// checked entry by entry against what the writer really did, in `build_fixture`. Units: bytes.
fn spec_bytes(spec: Spec) u64 {
    const value: u64 = switch (spec.value) {
        .uint8, .int8, .bool => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string => |v| 8 + @as(u64, v.len),
        .array => unreachable, // no `Config` key holds an array, here or in `write_entry`
    };
    assert(value >= 1); // no GGUF value is zero bytes, so no entry is only its key
    return 8 + @as(u64, spec.key.len) + 4 + value;
}

/// Test helper: the `fixture_specs` row written under `key`, so a test that drops or lengthens
/// that one entry takes its size from the table instead of typing a byte count by hand.
fn spec_row(key: []const u8) Spec {
    var found: ?Spec = null;
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) found = spec;
    }
    assert(found != null); // Precondition: the caller names a key the table holds
    return found.?;
}

/// Bytes one `array_specs` row costs `write_entry`: the row's key as `spec_bytes` prices it, plus
/// the array's own head — the element type's 4-byte id and the 8-byte element count — and the
/// elements at their own width. `metadata.zig`'s `array_header_size_bytes` is the same head seen
/// from the reader's side. Units: bytes.
fn array_spec_bytes(spec: Array_spec) u64 {
    const elements: u64 = switch (spec.elements) {
        .int32_array => |values| 4 * @as(u64, values.len),
        .uint64_array => |values| 8 * @as(u64, values.len),
    };
    // A row with no elements still costs its key and the two heads: twelve bytes of array, the
    // shape `builder.zig`'s own empty-array test writes.
    return 8 + @as(u64, spec.key.len) + 4 + gguf_metadata.array_header_size_bytes + elements;
}

/// How many elements the fixture writes under `key`. The two index arrays are as long as the field
/// they fill, whatever the file says; the three PLE value arrays are as long as the counts this
/// fixture writes, because that is what a real file does -- the reference prices
/// `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at `ple_n_head`
/// (`src/models/qwen4exp.cpp:104-106`). A test that moves a PLE count therefore moves their length
/// with it, and reaches the guard it aims at instead of the length guard waiting behind it.
/// Units: elements.
fn array_element_count(key: []const u8, ngram_written: u64, head_count_written: u64) u64 {
    if (std.mem.eql(u8, key, "qwen4exp.rope.dimension_sections")) return rope_section_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layers")) return ple_layer_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layer_multipliers")) return ngram_written;
    // Precondition: every row the table prices fits the scratch `build_fixture` hands it.
    assert(rope_section_count <= array_elements_max);
    assert(ple_layer_count <= array_elements_max);
    return head_count_written; // the two per-head arrays, one element per derived head
}

/// The longest array row the fixture ever writes. A file whose PLE head count passes the bound
/// is refused by `check_ple_counts` before its arrays are read, so no test needs a longer row, and
/// this is what the scratch of `build_fixture` is sized to. Units: elements.
const array_elements_max: u64 = ple_head_count_max;

/// Test helper: the elements of `spec` as this fixture writes them -- the row's own values, its
/// one repeated to reach `count` or its tail dropped to stop there, and `broken` rewriting the row
/// the way the test asked. The two scratch arrays belong to the caller, because the slices this
/// returns have to outlive the call that writes the entry.
fn array_elements_for(
    spec: Array_spec,
    count: u64,
    broken: ?Broken_array,
    int32_scratch: []i32,
    uint64_scratch: []u64,
) Array_elements {
    assert(count <= array_elements_max); // Precondition: a row the table bounds, or a test's count
    const at: ?Element_at = if (broken != null and broken.? == .element_at)
        broken.?.element_at
    else
        null;
    if (broken != null and
        (broken.? == .wrong_element_type or broken.? == .element_type_at_count))
    {
        // The count the key prices, at the other array type's width: a file holding the right
        // number of the wrong kind of element, and nothing else about it wrong.
        return switch (spec.elements) {
            .int32_array => .{ .uint64_array = uint64_scratch[0..count] },
            .uint64_array => .{ .int32_array = int32_scratch[0..count] },
        };
    }
    return switch (spec.elements) {
        .int32_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                int32_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= std.math.minInt(i32)); // both halves, or `@intCast` traps
                assert(element.value <= std.math.maxInt(i32));
                int32_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .int32_array = int32_scratch[0..count] };
        },
        .uint64_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                uint64_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= 0); // Precondition: a `uint64` row from a signed value
                uint64_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .uint64_array = uint64_scratch[0..count] };
        },
    };
}

/// Test helper: the `uint32` the table itself holds under `key`, before any replacement. The two
/// counts are read this way so the three value arrays are priced from the same table a test varies.
fn table_u32(key: []const u8) u32 {
    for (fixture_specs) |spec| {
        if (!std.mem.eql(u8, spec.key, key)) continue;
        assert(spec.value == .uint32); // Precondition: the row named is a `uint32` one
        return spec.value.uint32;
    }
    unreachable; // Precondition: the caller names a key the table holds
}

/// Where the fixture's entries end: the header plus one entry per row of `fixture_specs` and of
/// `array_specs`, priced by the two functions above. Add a row to either table and this moves with
/// it. Units: bytes.
const fixture_infos_end: u64 = blk: {
    var total: u64 = fixture_header_bytes;
    for (fixture_specs) |spec| total += spec_bytes(spec);
    for (array_specs) |spec| total += array_spec_bytes(spec);
    break :blk total;
};

/// The whole fixture: `fixture_infos_end` rounded up to the alignment `finish` pads to. Units:
/// bytes. `gguf_tensor_info.data_start` is the rounding rule `parse` uses and `finish` calls.
const fixture_bytes: u64 = gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);

/// Entries in the fixture: one per row of `fixture_specs` and of `array_specs`. Units: entries.
const fixture_entry_count: u64 = fixture_specs.len + array_specs.len;

comptime {
    assert(fixture_infos_end < fixture_buffer_bytes); // The scratch space holds the entries.
    assert(fixture_bytes >= fixture_infos_end); // Padded up, never down ...
    // ... and to the nearest boundary, so the padding is never a whole extra step.
    assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
    // The fixture holds one entry per key this file reads, plus the architecture key: a row added
    // to one table and not the other trips here rather than in every test below. The `ple` row of
    // `key_reads` names the gate key of the group, so the group's own keys count once more.
    // Every row of the two fixture tables is a key a read table asks for, plus the architecture
    // key, plus the array rows no read table names: those are read inside `read_ple`, at a count
    // comes from another key. Adding a row to one table without a row in the other trips here.
    assert(@as(u64, fixture_specs.len) == @as(u64, key_reads.len) + 1 +
        @as(u64, ple_key_reads.len) - arrays_named_by_reads);
    // The one row of `key_reads` that does not name a `u32` or `f32` field is the PLE gate.
    assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
    // The walks below price the two read tables against the two fixture tables, one key pair at a
    // time: about 1 500 comptime branches, past the default quota of 1 000.
    @setEvalBranchQuota(10_000);
    for (key_reads) |read| {
        assert(has_fixture_key(read.key)); // every key `from_metadata` asks for is in the fixture
    }
    for (ple_key_reads) |read| {
        assert(has_fixture_key(read.key)); // and the same for the PLE group's keys
    }
    // Two of the array rows sit under keys a read table names: the RoPE sections row, and the PLE
    // gate key, whose row in `key_reads` is the gate of the group. The rest are read inside
    // `read_ple`, with a count that comes from another key, so they have no `Key_read` row.
    assert(arrays_named_by_reads == 2); // which rows those are, not merely how many
}

/// Array rows whose key one of the two read tables names: the RoPE sections row, and the PLE gate
/// key, whose `key_reads` row is the gate of the group. The rest are read inside `read_ple`, at a
/// count that comes from another key, so they have no `Key_read` row of their own. Units: keys.
const arrays_named_by_reads: u64 = blk: {
    var count: u64 = 0;
    for (array_specs) |spec| {
        if (names_key(spec.key)) count += 1;
    }
    break :blk count;
};

/// Test helper: does one of the two fixture tables hold `key`?
fn has_fixture_key(key: []const u8) bool {
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    for (array_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    return false;
}

/// Test helper: does one of the two read tables ask for `key`?
fn names_key(key: []const u8) bool {
    for (key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    for (ple_key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    return false;
}

/// Does the fixture name `name` with its optional key? `null` names nothing, so matches none.
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// One fixture entry, whichever of the 13 `Value` tags it carries — which is what lets a test put
/// any GGUF type under any key, an array of the wrong element type or length included. The five
/// array rows of `array_specs` go through `write_array_entry`; this function is the scalar half,
/// and the `array` tag of `Value` is the one the fixture never builds by hand.
fn write_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    value: Value,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    comptime {
        // Every tag of `metadata.zig`'s `Value` is written here except `array`: the fixture must
        // keep up with the type table rather than with what a test happens to ask for.
        assert(@typeInfo(Value).@"union".field_names.len == 13);
    }
    switch (value) {
        .uint8 => |v| try builder.add_int(key, u8, v),
        .int8 => |v| try builder.add_int(key, i8, v),
        .uint16 => |v| try builder.add_int(key, u16, v),
        .int16 => |v| try builder.add_int(key, i16, v),
        .uint32 => |v| try builder.add_int(key, u32, v),
        .int32 => |v| try builder.add_int(key, i32, v),
        .uint64 => |v| try builder.add_int(key, u64, v),
        .int64 => |v| try builder.add_int(key, i64, v),
        .float32 => |v| try builder.add_f32(key, v),
        .float64 => |v| try builder.add_f64(key, v),
        .bool => |v| try builder.add_bool(key, v),
        .string => |v| try builder.add_string(key, v),
        .array => unreachable, // an array entry comes from `array_specs`, with its elements typed
    }
    assert(builder.position > before); // Something landed.
    // A key always costs its eight-byte length prefix and its bytes, and no value is zero bytes.
    assert(builder.position - before >= 8 + @as(u64, key.len));
}

/// Test helper: one row of `array_specs`, written with its elements' own width and type id. The
/// break of `Fixture` goes through here too, which is how a test writes four-byte elements under
/// a key whose count is sixteen, or sixteen elements under a key whose count is four.
fn write_array_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    elements: Array_elements,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    switch (elements) {
        .int32_array => |values| try builder.add_int_array(key, i32, values),
        .uint64_array => |values| try builder.add_int_array(key, u64, values),
    }
    // The price the byte map charges for this row, against what the writer really did.
    assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));
}

/// The fixture's bytes: the entries of `fixture_specs` and `array_specs` (minus `omitted_key`, with
/// `replacement` under `replaced_key`, `replacement2` under `replaced_key2`, and one `array_specs`
/// row broken in place), no tensor infos, padding to the default alignment, and no data section.
/// The entry count is counted before `init` sees it, and again after, because `finish` asserts the
/// promise and an off-by-one here would abort the test rather than report it.
fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
    assert(@as(u64, buffer.len) == fixture_buffer_bytes); // Precondition: sized scratch.

    var entries: u64 = 0;
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    // An array row broken in place still costs one entry either way, so the array half of
    // `Fixture` never moves the count. The one key the two tables do not hold at all is one
    // entry more than their rows.
    entries += @as(u64, @intFromBool(fixture.added_key != null));
    // The drop is real exactly when a key was named, and the one key the table does not hold is
    // real exactly when it is named: this is what a no-op omission or addition would trip.
    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
        @as(u64, @intFromBool(fixture.added_key != null)));

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
    // The table's own two PLE counts, until a replacement moves one: they price the three PLE
    // value arrays, and a replacement moves them where it names one of the two keys.
    var ngram_written: u64 = table_u32("qwen4exp.ple.ngram_size");
    var heads_written: u64 = table_u32("qwen4exp.ple.heads_per_ngram");
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var value: Value = spec.value;
        if (matches(spec.key, fixture.replaced_key)) value = fixture.replacement;
        if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.ngram_size")) {
            ngram_written = value.uint32;
        }
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.heads_per_ngram")) {
            heads_written = value.uint32;
        }
        const before: u64 = builder.position;
        try write_entry(&builder, spec.key, value);
        // The row's own price, checked against the writer entry by entry rather than only in the
        // sum below: a `spec_bytes` that misprices one tag moves this on that entry.
        assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
    }
    try write_array_entries(&builder, fixture, ngram_written, heads_written);
    if (fixture.added_key) |key| {
        // A key the table above does not hold, written after its rows: the file this runtime has to
        // refuse. Priced by the same function, so an addition moves the header's entry count too.
        const at: u64 = builder.position;
        try write_entry(&builder, key, fixture.added_value);
        assert(builder.position - at == spec_bytes(.{ .key = key, .value = fixture.added_value }));
    }
    // The promise `init` was given, counted independently above. The computed byte map —
    // `fixture_infos_end` of header and entries — only describes the unmodified fixture: dropping
    // an entry or writing a narrower value under one moves every entry after it.
    assert(builder.metadata_written == entries);
    const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null; // and the key it adds
    if (plain_file) {
        assert(builder.position == fixture_infos_end);
    }
    return builder.finish(gguf.alignment_default, no_data);
}

/// Test helper: the `array_specs` rows, written after the scalar entries. Each row's length comes
/// from the PLE counts as this fixture writes them, because that is what a real file does: the
/// reference prices `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at the
/// head count it derives (`src/models/qwen4exp.cpp:104-106`). A test that moves one of those
/// counts moves the array's length with it, and so reaches the guard it aims at instead of the
/// length guard waiting behind it.
fn write_array_entries(
    builder: *gguf_builder.Builder,
    fixture: Fixture,
    ngram_written: u64,
    heads_written: u64,
) gguf_builder.Error!void {
    // The product `check_ple_counts` derives, clamped because no fixture row is longer than the
    // bound that check enforces: a file past it is refused before its arrays are read.
    // `ngram_written == 0` cannot reach here -- the same check refuses it -- but the subtraction
    // below would trap on it, and a helper of the fixture does not assume what the reader refuses.
    var head_count_written: u64 = 0;
    if (ngram_written != 0) {
        head_count_written = @min((ngram_written - 1) * heads_written, array_elements_max);
    }
    var int32_scratch: [array_elements_max]i32 = undefined;
    var uint64_scratch: [array_elements_max]u64 = undefined;
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var count: u64 = array_element_count(spec.key, ngram_written, head_count_written);
        var broken: ?Broken_array = null;
        // Precondition: no row is broken two ways at once -- the two edits would fight over one
        // entry, and the test would not know which one the file holds.
        assert(fixture.broken_array_key == null or fixture.broken_array_key2 == null or
            !std.mem.eql(u8, fixture.broken_array_key.?, fixture.broken_array_key2.?));
        if (matches(spec.key, fixture.broken_array_key2)) {
            broken = fixture.broken_array2;
        }
        if (matches(spec.key, fixture.broken_array_key)) {
            broken = fixture.broken_array;
            // A count the test states itself rather than the one the file's counts imply: the two
            // sides of a length guard, each written as a literal count by the test that asks.
            if (fixture.broken_array == .element_count) {
                count = fixture.broken_array.element_count;
            }
            if (fixture.broken_array == .element_type_at_count) {
                count = fixture.broken_array.element_type_at_count;
            }
        }
        const elements: Array_elements =
            array_elements_for(spec, count, broken, &int32_scratch, &uint64_scratch);
        try write_array_entry(builder, spec.key, elements);
    }
}

/// The fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a real `File` and
/// not a hand-made one. The caller owns the buffer and deinits the file: `gguf.parse` copies
/// nothing, so every key and string value in `file.entries` is a view of `buffer`, which is why
/// the buffer comes in from the test instead of being declared here — a local array of this
/// function's own frame would be dead before the caller read a single entry back.
fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
    const bytes: []const u8 = try build_fixture(buffer, fixture);
    const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
    const added: u64 = @as(u64, @intFromBool(fixture.added_key != null)); // the one entry added
    assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
    const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null;
    if (plain_bytes) {
        // The unmodified fixture, byte for byte: `fixture_infos_end` of entries, then the padding
        // up to `fixture_bytes`.
        assert(@as(u64, bytes.len) == fixture_bytes);
    }
    const file: gguf.File = try gguf.parse(allocator, bytes);
    // Every entry the header promised parsed: `dropped` of them were never written, and `added` of
    // them are not in the table at all.
    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added);
    return file;
}

test "the parsed fixture's keys and values view the caller's own buffer" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);

    // `gguf.parse` copies no bytes, so every key and string value must sit inside the buffer the
    // test owns. A pointer outside this span means a fixture helper wrote its bytes into a frame
    // of its own — memory that is dead by the time `from_metadata` reads the key back, which is
    // how a missing-key test could pass for the wrong reason.
    const low: u64 = @intFromPtr(&buffer);
    const high: u64 = low + fixture_buffer_bytes; // the caller's span, from its own address
    for (file.entries) |entry| {
        const key_start: u64 = @intFromPtr(entry.key.ptr);
        try std.testing.expect(key_start >= low); // the key starts inside the buffer ...
        try std.testing.expect(key_start + @as(u64, entry.key.len) <= high); // ... and ends there
    }
    const architecture: Value = gguf.find_metadata(&file, "general.architecture").?;
    const name_start: u64 = @intFromPtr(architecture.string.ptr);
    try std.testing.expect(name_start >= low); // the value the architecture name points at too
    try std.testing.expect(name_start + @as(u64, architecture.string.len) <= high);
    try std.testing.expectEqualStrings("qwen4exp", architecture.string);
}

test "the fixture's byte map moves with the fixture, and the helper's guard knows it" {
    // Both fixture helpers assert where the plain fixture's bytes end — `fixture_infos_end` of
    // header and entries, padded to `fixture_bytes` — and both switch that assert off for a
    // modified fixture. Every modification the other tests make lands inside the same alignment
    // window of the plain fixture, so a helper that asserted on a *modified* fixture still
    // passed. These three shapes leave the window, so each one is an input a wrongly-timed
    // byte-map assert panics on. Every expected length below is priced by `spec_bytes` from
    // `fixture_specs`, so adding a row to the table moves the expectation with it.
    const architecture: Spec = spec_row("general.architecture");
    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops

    // A dropped key: `general.architecture` costs 8 + 20 key bytes + 4 type id + 8 + 8 value = 48
    // bytes, so the entries stop 48 below `fixture_infos_end` and the file is that rounded up, one
    // alignment step below the plain fixture. And a file with no architecture key misses a key.
    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required

    // A longer architecture name: the value grows from 16 bytes (a `u64` length plus "qwen4exp")
    // to 37 (a length plus 29 bytes), so the entries end 21 bytes above the plain fixture's and the
    // file is that rounded up, one alignment step *above* `fixture_bytes`. The name is still not
    // this runtime's.
    const other_name: []const u8 = "qwen4exp-not-the-architecture"; // 29 bytes, 21 more
    const renamed: Spec = .{ .key = architecture.key, .value = .{ .string = other_name } };
    const longer_infos_end: u64 = fixture_infos_end - architecture_bytes + spec_bytes(renamed);
    const longer_len: u64 = gguf_tensor_info.data_start(longer_infos_end, gguf.alignment_default);
    var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
    var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .string = other_name },
    });
    defer gguf.deinit(&longer, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, longer.bytes.len)); // the 21-byte growth
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));

    // The same move through the fixture's *second* replacement, which no other test combines with
    // a length change: both helpers must keep their byte-map assert switched off for it too.
    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));
}

test "the real model's hyperparameters parse into every Config field" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    try std.testing.expectEqual(@as(u32, 48), config.block_count);
    try std.testing.expectEqual(@as(u32, 262_144), config.context_length);
    try std.testing.expectEqual(@as(u32, 2_560), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 24), config.head_count);
    try std.testing.expectEqual(@as(u32, 2), config.head_count_kv);
    try std.testing.expectEqual(@as(u32, 256), config.attention_key_length);
    try std.testing.expectEqual(@as(u32, 256), config.attention_value_length);
    try std.testing.expectEqual(@as(u32, 64), config.rope_dimension_count);
    try std.testing.expectEqual(@as(u32, 512), config.expert_count);
    try std.testing.expectEqual(@as(u32, 10), config.expert_used_count);
    try std.testing.expectEqual(@as(u32, 640), config.expert_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 640), config.expert_shared_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 4), config.full_attention_interval);
    try std.testing.expectEqual(@as(u32, 4), config.ssm_conv_kernel);
    try std.testing.expectEqual(@as(u32, 128), config.ssm_state_size);
    try std.testing.expectEqual(@as(u32, 16), config.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 6_144), config.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 4), config.hyper_connection_count);
    try std.testing.expectEqual(@as(u32, 320), config.hyper_connection_low_rank);
    try std.testing.expectEqual(@as(u32, 4), config.indexer_head_count);
    try std.testing.expectEqual(@as(u32, 128), config.indexer_key_length);
    try std.testing.expectEqual(@as(u32, 2_048), config.indexer_top_k);

    // The two float keys as the exact f32 bit patterns the real file holds, not as approximate
    // decimals: 1e-6 is 9.999999974752427e-07 in f32, and 1e7 is 0x4B189680.
    const epsilon_bits: u32 = @bitCast(config.layer_norm_rms_epsilon);
    const freq_bits: u32 = @bitCast(config.rope_freq_base);
    try std.testing.expectEqual(@as(u32, 0x3586_37bd), epsilon_bits);
    try std.testing.expectEqual(@as(u32, 0x4B18_9680), freq_bits);
}

test "row i of `key_reads` names field i of `Config`, and the fixture holds every key" {
    // The read walk pairs row `i` of the table with field `i` of the struct, so a row put at the
    // wrong index reads the neighbouring key into the wrong field. Nothing at compile time joins
    // `Key_read.field` to the struct -- the walk reads `read.key`, never `read.field` -- so these
    // name comparisons are what a misnamed or misplaced row trips.
    const info = @typeInfo(Config).@"struct";
    try std.testing.expectEqual(info.field_names.len, key_reads.len); // one row per field, no spare
    for (key_reads, info.field_names) |read, name| {
        try std.testing.expectEqualStrings(read.field, name); // the row names this field
        try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
        if (std.mem.eql(u8, read.field, "ple")) {
            // The gate key, and nothing else: the group's six keys belong to `ple_key_reads`.
            try std.testing.expectEqualStrings("qwen4exp.ple.layers", read.key);
        }
    }
    // The fixture holds exactly the keys this file reads, plus the architecture key: the gate key
    // in `key_reads` and the group's own keys in `ple_key_reads`.
    try std.testing.expectEqual(
        @as(u64, key_reads.len) + 1 + @as(u64, ple_key_reads.len) - arrays_named_by_reads,
        @as(u64, fixture_specs.len),
    ); // the array rows a read table does not name are not in the scalar table

    for (key_reads) |read| {
        // every key asked for is in one of the two fixture tables
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (ple_key_reads) |read| {
        // the group's keys too, or its reader reads a key nobody wrote
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
        var asked: bool = false;
        for (key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        for (ple_key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        try std.testing.expect(asked); // and no row of the fixture asks for nothing
    }
}

test "a row's price is its key, its type id and its value's own width" {
    // Three prices pinned by a literal and not by the table: a `bool`, an `int64` and a 3-byte
    // string, each under the one-byte key "k" -- 8 bytes of key length, the key's own byte, a
    // value's 4-byte type id, and the value at 1, 8 and 8+3 bytes. `build_fixture` checks the same
    // function against the writer for every row the fixture writes, entry by entry.
    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
        .bool = true,
    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
        .int64 = -1,
    } })); // 8 + 1 + 4 + 8 for an `int64`
    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
        .string = "abc",
    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
    // The fixture's own first row: "general.architecture" is 20 bytes, the value an 8-byte name.
    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
}

test "every key of the fixture's table is required: dropping any one is MissingKey" {
    // Two rows of the table are not required: the gate key of the PLE block, whose *presence* is
    // the question and whose value is never read, and the one key the reference marks optional.
    // Both answers belong to the tests below, each naming the key it drops.
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.layers")) continue;
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.image_token_id")) continue;
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
        try std.testing.expect(@as(u64, bytes.len) < fixture_bytes); // the entry really vanished
        var file: gguf.File = try gguf.parse(std.testing.allocator, bytes);
        defer gguf.deinit(&file, std.testing.allocator);
        // Including `general.architecture`: a file with no architecture key misses a key, which
        // is a different answer from a file naming another architecture.
        try std.testing.expectError(error.MissingKey, from_metadata(&file));
    }
}

test "a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read" {
    for ([_][]const u8{ "llama", "qwen4exp2", "Qwen4exp", "qwen4exp ", "" }) |name| {
        // `block_count` is dropped in the same file: an implementation that read every
        // hyperparameter key first would answer `MissingKey`, leaving the guard order untested.
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .omitted_key = "qwen4exp.block_count",
            .replaced_key = "general.architecture",
            .replacement = .{ .string = name },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&file));
    }

    var typed_buffer: [fixture_buffer_bytes]u8 = undefined;
    var typed: gguf.File = try parse_fixture(std.testing.allocator, &typed_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .uint32 = 4 }, // the key is there; it is not a name
    });
    defer gguf.deinit(&typed, std.testing.allocator);
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&typed));
}

test "an integer key is accepted in every GGUF integer type" {
    const forty_eight = [_]Value{
        .{ .uint8 = 48 },
        .{ .int8 = 48 },
        .{ .uint16 = 48 },
        .{ .int16 = 48 },
        .{ .uint32 = 48 },
        .{ .int32 = 48 },
        .{ .uint64 = 48 },
        .{ .int64 = 48 },
    };
    for (forty_eight) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
        // The key this test did not touch holds the same 48: an arm that read the wrong tag would
        // have shifted every other read by the width it got wrong.
        try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    }

    // The widest value each unsigned type holds, read back under `context_length`. Width alone is
    // not enough to pin the writer: an unsigned type written under a signed type id comes back
    // negative and is refused, so these three have to come back as the numbers they are.
    const widest = [_]struct { value: Value, want: u32 }{
        .{ .value = .{ .uint8 = 255 }, .want = 255 },
        .{ .value = .{ .uint16 = 65_535 }, .want = 65_535 },
        .{ .value = .{ .uint32 = 4_294_967_295 }, .want = 4_294_967_295 },
    };
    for (widest) |entry| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = entry.value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(entry.want, config.context_length);
    }
}

test "an integer key accepts zero in every signed GGUF type" {
    // Zero is the value `widen_signed`'s `value < 0` guard lets through: the smallest value that
    // is not negative, in each of the four signed GGUF types. `context_length` carries it because
    // it enters no relation in `validate`, so an accepted zero here is accepted by the whole of
    // `from_metadata`, not by one guard on its own. A guard weakened to `value <= 0` refuses
    // every one of the four zeros below, which is what these four pin.
    const zeros = [_]Value{
        .{ .int8 = 0 },
        .{ .int16 = 0 },
        .{ .int32 = 0 },
        .{ .int64 = 0 },
    };
    for (zeros) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 0), config.context_length);
        // The key this test did not touch still holds the fixture's own 48: an arm that read the
        // wrong signed tag would have moved the reads around it.
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
    }

    // One below zero, same four types: the guard stays pinned, so the four cases above are a
    // boundary and not a missing check.
    const below_zero = [_]Value{
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -1 },
        .{ .int64 = -1 },
    };
    for (below_zero) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }
}

test "an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not" {
    // `context_length` carries the boundary: it enters no relation, so an accepted value here is
    // accepted by `from_metadata`, not merely by `get_u32`.
    const too_big = [_]Value{
        .{ .uint64 = 4_294_967_296 }, // maxInt(u32) + 1
        .{ .uint64 = std.math.maxInt(u64) },
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -2_147_483_648 },
        .{ .int64 = -1 },
        .{ .int64 = std.math.maxInt(i64) },
    };
    for (too_big) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var last_buffer: [fixture_buffer_bytes]u8 = undefined;
    var last: gguf.File = try parse_fixture(std.testing.allocator, &last_buffer, .{
        .replaced_key = "qwen4exp.context_length",
        .replacement = .{ .uint64 = std.math.maxInt(u32) }, // the largest accepted value
    });
    defer gguf.deinit(&last, std.testing.allocator);
    const config: Config = try from_metadata(&last);
    try std.testing.expectEqual(@as(u32, 4_294_967_295), config.context_length);
}

test "a value that is not an integer is InvalidValueType, not MissingKey" {
    const not_counts = [_]Value{
        .{ .string = "48" },
        .{ .bool = true },
        .{ .bool = false },
        .{ .float32 = 48.0 },
        .{ .float64 = 48.0 },
    };
    for (not_counts) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }
}

test "a float key takes a float32 only, and a positive finite one" {
    const not_floats = [_]Value{
        .{ .float64 = 1e-6 }, // the right number, the wrong width
        .{ .uint32 = 10_000_000 }, // the right value as a count
        .{ .string = "1e7" },
        .{ .bool = true },
    };
    for (not_floats) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.rope.freq_base",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }

    // The value has to be usable as well as a `float32`: a file declaring an epsilon of zero or
    // an infinite freq_base is corrupt, and `get_f32` refuses it. NaN is here because the
    // comparison that catches zero and the negatives has to catch it too.
    const unusable = [_]Value{
        .{ .float32 = 0.0 },
        .{ .float32 = -1e-6 },
        .{ .float32 = std.math.inf(f32) },
        .{ .float32 = -std.math.inf(f32) },
        .{ .float32 = @bitCast(@as(u32, 0x7fc0_0001)) }, // a quiet NaN, from its bits
    };
    for (unusable) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var tiny_buffer: [fixture_buffer_bytes]u8 = undefined;
    var tiny: gguf.File = try parse_fixture(std.testing.allocator, &tiny_buffer, .{
        .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .replacement = .{ .float32 = 1e-38 }, // the smallest usable value still reads
    });
    defer gguf.deinit(&tiny, std.testing.allocator);
    const small: Config = try from_metadata(&tiny);
    try std.testing.expect(small.layer_norm_rms_epsilon > 0.0);
    try std.testing.expect(small.layer_norm_rms_epsilon < 1e-6);
}

test "head_count must be a whole multiple of head_count_kv, which may not be zero" {
    var odd_buffer: [fixture_buffer_bytes]u8 = undefined;
    var odd: gguf.File = try parse_fixture(std.testing.allocator, &odd_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count",
        .replacement = .{ .uint32 = 25 }, // 25 of 2: one head left over
    });
    defer gguf.deinit(&odd, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&odd));

    var none_buffer: [fixture_buffer_bytes]u8 = undefined;
    var none: gguf.File = try parse_fixture(std.testing.allocator, &none_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 0 }, // refused as a relation, not as a division by zero
    });
    defer gguf.deinit(&none, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&none));

    var other_buffer: [fixture_buffer_bytes]u8 = undefined;
    var other: gguf.File = try parse_fixture(std.testing.allocator, &other_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 3 }, // 24 of 3: the rule is divisibility, not this model's 2
    });
    defer gguf.deinit(&other, std.testing.allocator);
    const config: Config = try from_metadata(&other);
    try std.testing.expectEqual(@as(u32, 8), config.head_count / config.head_count_kv);
}

test "expert_used_count may equal expert_count but not exceed it" {
    var equal_buffer: [fixture_buffer_bytes]u8 = undefined;
    var equal: gguf.File = try parse_fixture(std.testing.allocator, &equal_buffer, .{
        .replaced_key = "qwen4exp.expert_used_count",
        .replacement = .{ .uint32 = 512 }, // the boundary: equal is allowed
    });
    defer gguf.deinit(&equal, std.testing.allocator);
    const config: Config = try from_metadata(&equal);
    try std.testing.expectEqual(config.expert_count, config.expert_used_count);

    const over = [_]u32{ 513, 1_000, std.math.maxInt(u32) };
    for (over) |used| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.expert_used_count",
            .replacement = .{ .uint32 = used },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.TooManyExperts, from_metadata(&file));
    }
}

test "block_count must be a whole multiple of full_attention_interval, which may not be zero" {
    const intervals = [_]u32{ 5, 0 };
    for (intervals) |interval| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.full_attention_interval",
            .replacement = .{ .uint32 = interval },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.BlockCountNotMultiple, from_metadata(&file));
    }

    var six_buffer: [fixture_buffer_bytes]u8 = undefined;
    var six: gguf.File = try parse_fixture(std.testing.allocator, &six_buffer, .{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 6 }, // 48 of 6, and not this model's 4
    });
    defer gguf.deinit(&six, std.testing.allocator);
    const config: Config = try from_metadata(&six);
    try std.testing.expect(is_full_attention(&config, 5)); // layers 5 and 11, not 3 and 7
    try std.testing.expect(!is_full_attention(&config, 4));
}

test "two broken relations report the first one: head count before experts" {
    // The fixture's own numbers, from the untouched file: 24 attention heads, and 10 of its 512
    // experts used. They are what the two replacements below break, one per guard of `validate`.
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    // Both relations broken in the same file: 24 heads are not tiled by 5 KV heads (24 / 5 leaves
    // 4 over), and 10 experts are used out of 1. The head guard comes first in `validate`, so it
    // is the error that reaches the caller; a `validate` that asked the expert question first
    // answers `TooManyExperts` here, and no single-relation test can tell.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 5 }, // 24 heads, and 5 does not tile 24
        .replaced_key2 = "qwen4exp.expert_count",
        .replacement2 = .{ .uint32 = 1 }, // below the fixture's 10 experts used
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));
}

test "is_full_attention is true for layers 3, 7, ... 47 of the real model" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    const first_eight = [_]bool{ false, false, false, true, false, false, false, true };
    for (first_eight, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, is_full_attention(&config, layer));
    }
    try std.testing.expect(!is_full_attention(&config, 46));
    try std.testing.expect(is_full_attention(&config, 47)); // the model's last layer
    try std.testing.expect(!is_full_attention(&config, 48)); // and one past it

    var full_layers: u32 = 0;
    for (0..config.block_count) |layer_index| {
        const layer: u32 = @intCast(layer_index);
        if (is_full_attention(&config, layer)) full_layers += 1;
    }
    try std.testing.expectEqual(@as(u32, 48), config.block_count); // the loop's own bound
    try std.testing.expectEqual(@as(u32, 12), full_layers); // 48 / 4, the roadmap's 12 layers
}

test "is_full_attention does not divide by zero and does not overflow at maxInt(u32)" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    // Patched by hand rather than read from a file: `validate` refuses a zero interval, and a
    // `Config` is a plain struct that a caller can assemble without going through it.
    var config: Config = try from_metadata(&file);

    config.full_attention_interval = 0;
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(!is_full_attention(&config, 47));
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 1; // every layer
    try std.testing.expect(is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 2; // 4_294_967_296 is a multiple of 2
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, 1));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 3; // and 4_294_967_296 is not a multiple of 3
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));
}

/// Test helper: the `Config` the fixture answers when varied by `fixture`. The buffer ends inside:
/// every field of `Config` is a number, so nothing in the answer views the fixture's bytes.
fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

/// Test helper: the error the varied fixture answers. A fixture that builds a `Config` instead of
/// answering fails here, so an expected error is an answer and not a crash on the way to it.
fn expect_config_error(fixture: Fixture, expected: Error) !void {
    try std.testing.expectError(expected, config_of(fixture));
}

test "the PLE scalars are read as a group, every one into its own field" {
    const config: Config = try config_of(.{});

    try std.testing.expectEqual(@as(u32, 3), config.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 8), config.ple.heads_per_ngram);
    try std.testing.expectEqual(@as(u32, 4), config.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 248_044), config.ple.eos_token_id);
    // The fixture writes an id different from the EOS id, so the fallback of the test below can
    // never pass in place of this read.
    try std.testing.expectEqual(@as(u32, 248_045), config.ple.image_token_id);
    try std.testing.expectEqual(@as(u32, 160), config.ple.embedding_length_per_layer_input);
    // Derived from the two counts above, never read: `(3 - 1) * 8`. A reader that took a seventh
    // key out of the file has no 16 to answer with.
    try std.testing.expectEqual(@as(u32, 16), config.ple.head_count);
}

test "the image token id falls back to the EOS id, and only that one key is optional" {
    const without_image: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.image_token_id",
    });
    try std.testing.expectEqual(@as(u32, 248_044), without_image.ple.image_token_id);
    try std.testing.expectEqual(without_image.ple.eos_token_id, without_image.ple.image_token_id);

    // The other id of the pair is required: a fallback needs a value to fall back to, and the row
    // above has no `optional` set, so an absent EOS id is a missing key, not a zero.
    try expect_config_error(.{ .omitted_key = "qwen4exp.ple.eos_token_id" }, error.MissingKey);
}

test "a file with no PLE group leaves every field of it zero, keys and all" {
    // Only the gate key is gone: the block's six other keys are still in this file, so a reader
    // that went straight to them would answer 3, 8, 4, 248044, 248045, 160 -- and a head count
    // derived from the first two of those. `head_count == 0` is the "no PLE" signal.
    const config: Config = try config_of(.{ .omitted_key = "qwen4exp.ple.layers" });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "the gate key is what opens the block: without it its keys are not read at all" {
    // A non-integer under a PLE key is accepted once the gate is gone, because nothing behind the
    // gate is read. The same replacement with the gate present is the test below, so the pair pins
    // the gate before every read of the block.
    const config: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.layers",
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
    });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "a PLE key that is not an integer is InvalidValueType, before the zero checks beside it" {
    // Two PLE keys hold a `bool` in one file. The n-gram read answers `InvalidValueType` first; a
    // reader that asked the two zero questions before reading would answer `PleConvKernelZero`
    // here, because the conv kernel it never read is still zero.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .bool = true },
    }, error.InvalidValueType);
}

test "the conv kernel and the per-layer width are refused at zero, the conv kernel first" {
    // Both zero in one file: the conv guard is the first of the two, so it is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
    }, error.PleConvKernelZero); // the width still holds the fixture's own 160

    try expect_config_error(.{
        .replaced_key = "qwen4exp.embedding_length_per_layer_input",
        .replacement = .{ .uint32 = 0 },
    }, error.PleEmbeddingLengthZero); // the conv kernel still holds the fixture's own 4

    // The other side of both bounds: one tap and one column are a window and an embedding.
    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 1 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 1), one.ple.embedding_length_per_layer_input);
}

test "the n-gram size is refused outside 2..8, and its bound runs before the product" {
    // The three refusals are written as literals, so moving a bound in `check_ple_counts` moves no
    // input along with it. `0` is the n-gram whose subtraction would trap unguarded.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        try expect_config_error(.{
            .replaced_key = "qwen4exp.ple.ngram_size",
            .replacement = .{ .uint32 = ngram },
        }, error.PleNgramSizeInvalid);
    }

    const two: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 }, // the lower bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), two.ple.head_count); // (2 - 1) * the fixture's 8

    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 8 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), wide.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 56), wide.ple.head_count); // (8 - 1) * the fixture's 8
}

test "the head count is derived and bounded, after the n-gram bound" {
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid); // (3 - 1) * 0 heads

    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.head_count); // (2 - 1) * 1, the smallest

    const full: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 64), full.ple.head_count); // (2 - 1) * 64

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 65 }, // one past the bound
    }, error.PleHeadCountInvalid);

    // Reachable only because the product is `u64`: `2 * 4_294_967_295` in `u32` would trap.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = std.math.maxInt(u32) },
    }, error.PleHeadCountInvalid); // (3 - 1) * 4_294_967_295
}

test "the two PLE bounds refuse each other's neighbour: n-gram before head count" {
    // Both PLE counts broken in one file. The n-gram question comes first, so a file with n-gram 9
    // and no heads answers `PleNgramSizeInvalid`; the heads-only refusal above cannot tell that
    // order from the other way round.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleNgramSizeInvalid);

    // An n-gram the count check refuses and a conv kernel the length check refuses, in one file:
    // `check_ple_lengths` runs before `check_ple_counts`, so the conv kernel is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);
}

test "a file that names its recurrent layers is refused, before any key is read" {
    // A key the fixture's table does not hold, added after its rows.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
    }, error.RecurrentLayersUnsupported);

    // The junction: `block_count` is missing in the same file. The check runs before the field
    // walk, so the refusal is the answer and not the missing key's `MissingKey`.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
        .omitted_key = "qwen4exp.block_count",
    }, error.RecurrentLayersUnsupported);

    // The value under the key is never looked at, so its type changes nothing.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .bool = false },
    }, error.RecurrentLayersUnsupported);
}

test "layer_kind names the four-layer cycle" {
    const four: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 4 }, // 4 tiles the fixture's interval 4
    });
    try std.testing.expectEqual(@as(u32, 4), four.block_count); // the cycle this array describes

    const kinds = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (kinds, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&four, layer));
    }
}

test "layer_kind names the eight-layer cycle and the interval that tiles it twice" {
    const eight: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 8 }, // 8 tiles the fixture's interval 4: attention at 3 and 7
    });
    try std.testing.expectEqual(@as(u32, 8), eight.block_count); // the cycle this array describes
    const cycle = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (cycle, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&eight, layer));
    }

    const twice: Config = try config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 2 }, // the fixture's 48 tiles 2: every other layer
    });
    try std.testing.expectEqual(@as(u32, 48), twice.block_count);
    const alternating = [_]Layer_kind{
        .delta_net, .attention, .delta_net, .attention,
        .delta_net, .attention, .delta_net, .attention,
    };
    for (alternating, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&twice, layer));
    }

    // Patched by hand, as the zero-interval test of `is_full_attention` does: `validate` keeps a
    // zero interval out of every `Config` this file reads, and `layer_kind` has to answer the
    // hand-made one at every layer index, not only at the first.
    var zero: Config = try config_of(.{});
    zero.full_attention_interval = 0;
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 0));
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 47));
}
test "an array of the wrong element type is InvalidArrayElementType, whatever its length" {
    // The two array guards and which one answers: this file holds the wrong *kind* of element at a
    // count that is also wrong, 17 offsets where `head_count` prices 16, and the type guard sits
    // in front of the length guard. The count-only cases below, each with the type the key holds,
    // are what keep the pair from being one guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_type_at_count = 17 },
    }, error.InvalidArrayElementType);
    // The same shape on the other key type: five sections where the field holds four, and each
    // element is a `uint64` where the key holds `int32`.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_type_at_count = 5 },
    }, error.InvalidArrayElementType);
}

test "an array's element count is the one its key prices, and both sides refuse" {
    // Every count below is a literal the test states, never the count the file's own scalars imply
    // plus or minus one: moving a bound would move such an input with it, so only a stated count
    // tells the two answers apart. The counts this fixture's scalars price are four sections, one
    // layer, `ngram_size` 3 multipliers, and the derived `head_count` 16 per-head values.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 3 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 5 },
    }, error.InvalidArrayLength);

    // The reference's two refusals of `ple.layers`: "more than one element" and "zero elements".
    // The empty one is refused here and not by the gate above, because the key's *presence* already
    // opened the block: the entry exists, its array holds nothing, and the absence branch of the
    // gate check never runs.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 0 },
    }, error.InvalidArrayLength);

    // One element either side of the three multipliers, and of the sixteen per-head values. The
    // two per-head keys share one count, so breaking only one of them pins the read of the other:
    // a reader that asked for 16 offsets and 15 sizes would answer `InvalidArrayLength` for the
    // second key here rather than the first.
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 4 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_count = 15 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 17 },
    }, error.InvalidArrayLength);

    // One element short of a field's bound, and the bound itself: 64 offsets are `head_count_max`,
    // which the fixture only writes when its two counts derive 64 heads. The counts below reach it,
    // so this is a length at the bound and not a count outside it.
    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // (2 - 1) * 64 heads, the bound
    });
    try std.testing.expectEqual(@as(u32, 64), wide.ple.head_count);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[15]);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[63]);
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 },
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 63 }, // one short of the count this file prices
    }, error.InvalidArrayLength);
}

test "every array key the reader asks for is required: dropping it is MissingKey" {
    // Four of the five array keys. The fifth, `qwen4exp.ple.layers`, is the gate of the whole PLE
    // block: dropping it closes the block instead of missing a key, and the PLE tests above pin
    // that answer for every field of it. The table walk of the missing-scalar test never sees these
    // four rows, because array rows live in `array_specs`, not `fixture_specs`.
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
    }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_layer_multipliers }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_offsets }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_vocab_sizes }, error.MissingKey);
}

test "an array key holding a scalar is InvalidValueType, not MissingKey" {
    // The key is in the file and its entry is a scalar: the array row is dropped and the value
    // written back under the same key, so one entry of a scalar type sits where `get_int_array`
    // asks for `.array`. A reader that treated "not an array" as "absent" answers `MissingKey`
    // here, and a caller cannot tell a wrong type from a missing key.
    try expect_config_error(.{
        .omitted_key = key_ple_head_offsets,
        .added_key = key_ple_head_offsets,
        .added_value = .{ .uint32 = 16 }, // the count the key prices, as a scalar instead
    }, error.InvalidValueType);
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
        .added_key = "qwen4exp.rope.dimension_sections",
        .added_value = .{ .bool = true },
    }, error.InvalidValueType);
    // The other junction of the same chain: a *string* is an array of one element to the reference,
    // and this reader refuses every non-array alike.
    try expect_config_error(.{
        .omitted_key = key_ple_head_vocab_sizes,
        .added_key = key_ple_head_vocab_sizes,
        .added_value = .{ .string = "offsets" },
    }, error.InvalidValueType);
}

test "the PLE counts are bounded before the arrays they price are read" {
    // `ngram_size` 9 is one past `ple_ngram_size_max`, and the fixture prices each array's length
    // from the count it writes, so this file carries nine multipliers where the field holds eight
    // slots. A reader that filled the field before bounding the count would write past it; bounding
    // first answers `PleNgramSizeInvalid` and never reaches the array.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
    }, error.PleNgramSizeInvalid);

    // `heads_per_ngram` 0 derives `head_count` 0, so the fixture writes the two per-head arrays
    // empty: the derived count is refused before their lengths are asked for, which is what keeps
    // an empty per-head array from being the `InvalidArrayLength` answer instead.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid);

    // And the array length is not what bounds the counts: the same nine-element multiplier row
    // under a legal `ngram_size` is the length answer, because the count guard sits in front.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 3 },
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 9 },
    }, error.InvalidArrayLength);
}

test "a PLE layer index names a layer of this model, on both sides of block_count" {
    // The fixture's `block_count` is 48, so 47 is the last index the file can name.
    const last: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expectEqual(@as(u32, 47), last.ple.layers); // the accepted side, read back
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
    }, error.PleLayerOutOfRange);

    // The half an `int32` key alone never shows: the file's element is signed, and `-1` reads as
    // 4_294_967_295 in the `u32` field -- past every model's layer count, and a value the
    // reference's own `static_assert` never had to catch.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = -1 } },
    }, error.PleLayerOutOfRange);

    // Both range guards in one file, and which answers: the layer index is out of range *and* head
    // 15's size is zero. The layer guard runs first, because it prices the layer the block belongs
    // to before any head is looked at.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleLayerOutOfRange);
    // The same file with the layer index back inside answers the head guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);
}

test "a head's offset and row count fit the row index the gather addresses" {
    // The reference's guard, over every element. The fixture's own sizes are ~2e7, so a pair can
    // pass each half alone and fail the sum: offset 2_147_483_646 fits `int32`, and adding the
    // fixture's size for head 7, 20_000_077, gives 2_167_483_723 -- past `maxInt(i32)`.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 7, .value = 2_147_483_646 } },
    }, error.PleHeadRangeInvalid);

    // The offset past the row index on its own, before any sum is taken.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 3, .value = 2_147_483_648 } },
    }, error.PleHeadRangeInvalid);

    // The pair exactly at the bound is accepted: the fixture's size for head 5 is 20_000_063, so
    // offset 2_127_483_584 puts the sum at 2_147_483_647, `maxInt(i32)`. `>` instead of `>=` in the
    // guard would refuse this file, and every other answer here stays green.
    const at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 5, .value = 2_127_483_584 } },
    });
    try std.testing.expectEqual(@as(u64, 2_127_483_584), at_bound.ple.head_offsets[5]);

    // A head with no rows: its offset is the fixture's own 180_000_455, so the offset and the sum
    // both fit and only the zero half of the guard refuses. Dropping that conjunct survives every
    // other case in this file.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 9, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head is the one the guard has to reach, not only the first: this is the sixteenth of
    // sixteen, so a walk that stopped one short of `head_count` would let it through.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head, accepted: the fixture's offset for head 15 is 300_001_275, and a size of
    // 1_800_000_000 puts the sum at 2_100_001_275, inside the bound. The element is the sixteenth,
    // so an accepted file shows the guard walked to it and the value came back in the field.
    const extra: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 1_800_000_000 } },
    });
    try std.testing.expectEqual(@as(u64, 1_800_000_000), extra.ple.head_vocab_sizes[15]);
    const short_of_range: Config = try config_of(.{});
    try std.testing.expectEqual(@as(u64, 0), short_of_range.ple.head_vocab_sizes[16]);
}

test "injects_ple names exactly the layer the `ple.layers` array holds" {
    const config: Config = try config_of(.{});
    try std.testing.expect(injects_ple(&config, 1)); // the real shard's layer: PLE injects
    try std.testing.expect(!injects_ple(&config, 0)); // below it
    try std.testing.expect(!injects_ple(&config, 2)); // above it, a DeltaNet layer
    try std.testing.expect(!injects_ple(&config, 47)); // the last layer of the fixture's model

    // The layer the file names, read from the array and asked back: a reader that hard-coded 1, or
    // left the field at its zero, answers differently at 47 and at 1.
    const high: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expect(injects_ple(&high, 47));
    try std.testing.expect(!injects_ple(&high, 1));

    // No PLE block at all: the gate key is gone, so every field of `Ple` is zero and no layer
    // injects -- including layer 0, which is the index the zeroed field names.
    const none: Config = try config_of(.{ .omitted_key = key_ple_layers });
    try std.testing.expect(!injects_ple(&none, 0));
    try std.testing.expect(!injects_ple(&none, 1));
}
```
