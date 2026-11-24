PLAN
## T-061: Fuzz the GGUF writer through the parser

## 1. Goal

Add one `std.testing.fuzz` test to `src/gguf/fuzz.zig` whose input is the **shape** of a GGUF file —
entry count, each entry's key length, value kind and length, tensor count, each info's name length,
dimension count and dimensions, tensor type, and the file's declared alignment — built into one fixed
buffer by this area's own writer (`src/gguf/builder.zig`) and read back by `src/gguf/file.zig`'s
`parse`. A shape the writer accepts must round-trip field for field; a shape it refuses must answer
`error.BufferFull`; no shape may reach a `Builder` assertion, which is what the section's `comptime`
block proves.

## 2. Assumptions

- **One file changes: `src/gguf/fuzz.zig`.** `build.zig` needs no edit: the file is already the root
  of the `gguf_fuzz` module (the `fuzz` step at `build.zig:156-176`) and is already registered by
  `src/gguf.zig:44` and referenced from `src/main.zig`, so `referenced-files` and `registered-files`
  stay at 0 and a new test inside it appears in `zig build fuzz` by itself.
- `std.testing.Smith` yields *payload bytes*, not an arbitrary reader, so the shape is drawn from a
  fixed-size little-endian payload of `shape_input_bytes_max` bytes (see §4). `Smith.read` is
  "always succeeds, even if it has to make up bytes", so every payload is a usable shape and a short
  corpus entry cannot make the test vacuous.
- "Writer error" in the task means `gguf_builder.Error`. The design makes every member of that set
  except `error.BufferFull` unreachable: the `comptime` block bounds keys and names by
  `gguf_cursor.string_length_max`, the counts by `gguf_header.metadata_count_max` /
  `gguf_header.tensor_count_max`, the dimensions by `gguf_tensor_type.row_elements_max`, and no entry
  uses the key `general.alignment`. `run_shape` (Appendix D) turns any other error into a test
  failure rather than accepting it as "a writer error".
- `finish`'s two `catch unreachable` sites (`src/gguf/builder.zig:225`, `:228`, on
  `add_int(key_general_alignment, …)`) are reachable **only** when a file declares no alignment entry
  *and* the alignment needs a wider type than `u32` — impossible here because `write_file` always
  passes a `u32` and `builder.zig:158-171` only widens for `i64`/`u64`. `shape_alignment` returns
  `gguf_file.alignment_default` (32) for a shape with no alignment entry, so the shape space never
  touches either site. Nothing in this plan edits `builder.zig`.
- A tensor's *data bytes* are not part of what `Builder.add_tensor` takes (it takes only
  `data.len`; `src/gguf/builder.zig:185` writes the offset and `:203` sums the sizes), so the test
  owns the data buffer, fills it with its own bytes, and compares what `tensor_info.tensor_data`
  hands back for each tensor.
- Everything added is test or `/// Test helper:` code inside a test-only section at the foot of a
  test-only file: the 1132 appended lines are a fuzz harness, not product logic, so the contract's
  300-line product limit does not apply to them.

## 3. Files

| path | action | measured size |
|---|---|---|
| `src/gguf/fuzz.zig` | modify: four edits, all in Appendix A-D | `git diff --no-index --numstat` on the scratch tree prints `1148  8`; `wc -l` 411 -> 1551 |
| `build.zig` | **unchanged** | — |

The four edits, in file order (ranges are line numbers of the *finished* file, measured against the
base file at `fd0d051d526c`, `git show fd0d051d526c:src/gguf/fuzz.zig | wc -l` = 411):

| appendix | replaces base lines | inserts finished-file lines | added | removed |
|---|---|---|---|---|
| Appendix A | 1..6 | 1..9 | 9 | 6 |
| Appendix B | 24..25 | 27..32 | 6 | 2 |
| Appendix C | (insert after base line 35) | 43 | 1 | 0 |
| Appendix D | (append after base line 411) | 420..1551 | 1132 | 0 |

Arithmetic to check the paste: 411 − 6 + 9 = 414; − 2 + 6 = 418; + 1 = 419; + 1132 = **1551**.

## 4. Design

### 4.1 Named bounds (all at container scope, all `u64` unless a bit width is named)

| constant | value | unit / meaning |
|---|---|---|
| `file_bytes_max` | `6 * 1024` | bytes of `Builder`'s one buffer; `data` is a `*const [file_bytes_max]u8`, so the buffer size *is* a type-level bound |
| `data_bytes_max` | `file_bytes_max / 3` = 2048 | bytes the test's own data section may reach |
| `entries_max` | 16 | metadata entries a shape may declare |
| `tensors_max` | 40 | tensor infos a shape may declare |
| `key_bytes_max` | 24 | bytes of an entry key (letters only) |
| `string_bytes_max` | 32 | bytes of one string value or one array element |
| `array_count_max` | 4 | elements of an array value (also the fixture's second dimension) |
| `name_bytes_max` | 24 | bytes of a tensor name |
| `blocks_per_tensor_max` | 4 | blocks in the first dimension |
| `row_factor_max` | 2 | a second dimension as a whole multiple of one row |
| `widest_type` | `widest_block_type:` block — the `TensorType` with the largest `block_bytes` | measured: `ggml_type_traits` gives Q5_K 176 bytes/256 elements |
| `block_bytes_widest` | `gguf_tensor_type.block_bytes(widest_type)` | bytes in a block of that type |
| `widest_tensor_bytes` | `blocks_per_tensor_max * block_bytes_widest * row_factor_max` | bytes one tensor of the widest type at the widest row occupies |
| `infos_at_data_bound` | 30 | infos that fit behind widest entries, where the *data section* is what overflows (the pair of `comptime` lines in Appendix D reads this bound from both sides) |
| `alignment_shift_max` | `std.math.log2_int(u64, gguf_file.alignment_max)` = 5 | exponent of the alignment a shape may declare, so it can never exceed `gguf_file.alignment_max` = 1048576 |
| `shape_words` | `3 + 4 * entries_max + 5 * tensors_max` = 243 | eight-byte words of one input payload |
| `shape_input_bytes_max` | `8 * shape_words` = 1944 | bytes of one input payload |
| `tensor_type_count` | `@intCast(std.enums.values(gguf_tensor_type.TensorType).len)` = 13 | members of the tensor-type enum |
| `value_kind_count` | `@intCast(std.enums.values(gguf_metadata.ValueType).len)` = 13 | members of the value-type enum |
| `value_kinds`, `tensor_types` | `std.enums.values(...)` | the two enums as slices, at container scope so the sweep and the corpus index them the same way |

The section's `comptime` block (Appendix D, the second one) pins, and the units are stated: the
widest entry stream alone fits with a whole data section on top; the widest info stream alone does
too; widest in **both** counts at once overflows the buffer before any data; `infos_at_data_bound`
fits before data but not once `widest_tensor_bytes` is added; `widest_tensor_bytes <=
data_bytes_max`; `entries_max <= gguf_header.metadata_count_max` and `tensors_max <=
gguf_header.tensor_count_max`; `blocks_per_tensor_max * gguf_tensor_type.block_elements_max <=
gguf_tensor_type.row_elements_max`; `key_bytes_max <= gguf_cursor.string_length_max` and likewise
for `name_bytes_max`; `element_length(maxInt(u64), step) == string_bytes_max` for every element
index; `1 << alignment_shift_max == gguf_file.alignment_max`; `tensor_bytes` for `dimension_count ==
1` is `tensor_bytes` at `dimension_count == 0`.

### 4.2 Types

```zig
const EntryShape = struct { key_length: u64 = 0, kind: gguf_metadata.ValueType = .u8,
    length: u64 = 0, bits: u64 = 0 }; // length: array elements, or bytes of a string value
const TensorShape = struct { name_length: u64 = 0, blocks: u64 = 1, row_factor: u64 = 1,
    dimension_count: u64 = 0, tensor_type: gguf_tensor_type.TensorType = .f32 };
const Shape = struct { entries: u64 = 0, tensor: [tensors_max]TensorShape = ...,
    alignment: u64 = 0, entry: [entries_max]EntryShape = ... }; // alignment 0 = no entry declared
const Outcome = enum { written, refused };
const Fixture = struct { buffer: [file_bytes_max]u8, data: [data_bytes_max]u8, data_total: u64,
    keys: [entries_max][key_bytes_max]u8, names: [tensors_max][name_bytes_max]u8,
    elements: [entries_max][array_count_max][string_bytes_max]u8, // raw array element bytes
    lengths: [entries_max][array_count_max]u64, // each element's length in bytes
    slices: [entries_max][array_count_max][]const u8, // the same bytes as the writer saw them
    values: [entries_max]gguf_metadata.Value, offsets: [tensors_max]u64, sizes: [tensors_max]u64 }
const Counts = struct { built: u64 = 0, parsed: u64 = 0, refused: u64 = 0, /* … 40 fields, listed
    in Appendix D */ };
var counts: Counts = .{};
```

Ownership, stated because a returned `File` borrows: `write_file` returns a window into
`item.buffer`, and every `Fixture.slices` entry borrows `item.elements` / `item.data`. `item` is one
`Fixture` in `run_shape`'s frame and lives longer than the `gguf_file.File` that views it, so no
value outlives the bytes it points at; `Fixture` holds no slice of a caller's frame.

### 4.3 Function signatures (exact, from the finished file; every one is `/// Test helper:`)

```zig
fn key_byte(entry: u64, at: u64) u8              // one byte of an entry key: letters, unique per position
fn name_byte(tensor: u64, at: u64) u8            // one byte of a tensor name: capitals
fn element_byte(element: u64, at: u64) u8        // one byte of a string value or array element
fn data_byte(at: u64) u8                         // one byte of the data section, by position in it
fn draw_shape(raw: *const [shape_input_bytes_max]u8, into: *Shape) void
fn word(raw: *const [shape_input_bytes_max]u8, index: u64) u64
fn shape_alignment(shape: *const Shape) u64
fn element_length(bits: u64, element: u64) u64   // six bits of entry.bits -> 0..string_bytes_max
fn tensor_bytes(item: *const TensorShape) u64
fn place_tensors(item: *Fixture) void
fn value_from(entry: *const EntryShape, item: *const Fixture, entry_index: u64) gguf_metadata.Value
fn prepare(item: *Fixture) void
fn write_entry(item: *const Fixture, builder: *gguf_builder.Builder, index: u64) gguf_builder.Error!void
fn write_file(item: *Fixture) ![]const u8
fn compare_u64(counter: *u64, expected: u64, actual: u64) !void
fn compare_bytes(counter: *u64, expected: []const u8, actual: []const u8) !void
fn value_bits(value: anytype) u64
fn compare_array(item: *const Fixture, index: u64, entry: *const EntryShape,
    got: gguf_metadata.Array) !void
fn compare_value(item: *const Fixture, index: u64, entry: *const EntryShape,
    got: gguf_metadata.Entry) !void
fn compare_tensor(item: *const Fixture, index: u64, got: gguf_tensor_info.TensorInfo) !void
fn compare_data(item: *const Fixture, file: *const gguf_file.File) !void
fn check_file(item: *const Fixture, written: []const u8) !void
fn count_kinds(item: *const Fixture) void
fn run_shape(shape: *const Shape) !Outcome
fn expect_shape(shape: *const Shape, refused: bool) !void
fn run_sweep() !void
fn sweep_shapes() !void
fn sweep_bounds() !void
fn fuzz_writer_shape(_: void, smith: *std.testing.Smith) !void
fn corpus_word(value: u64) [8]u8
const ShapeEntry = struct { entries: u64, tensors: u64, alignment_shift: u6,
    kind: gguf_metadata.ValueType, tensor_type: gguf_tensor_type.TensorType }
fn shape_entry_bytes(shape: *const ShapeEntry) [shape_input_bytes_max]u8
const ShapeCorpus = struct { /* builder over the 14 pinned shapes; `bytes` is the concatenated payload */ }
fn expect_counted(total: u64, comptime label: []const u8) !void
```

`write_file`'s return type is the plain `![]const u8`: Zig *infers* the error set from the builder
calls, and naming `gguf_builder.Error` would be a claim the implementer must not have to defend
(the inferred set is exactly that set today, but the annotation is what fails to compile if a later
task widens it). Do not annotate it.

### 4.4 The four write sites and the one refusal

`write_file` calls `builder.init`, then per entry `add_string`/`add_int`/`add_float`/`add_bool`/
`add_string_array` via `write_entry`, then `add_tensor` per tensor, then `finish`. Any of them may
answer `error.BufferFull`; `run_shape` maps `error.BufferFull` to `Outcome.refused` and every other
error to a test failure naming the error. `expect_shape(shape, true)` then requires the refusal
outright (`std.testing.expectError(error.BufferFull, run_shape(shape))`), so an accepted shape that
should have been refused is a failure exactly as a wrong refusal is.

### 4.5 Assertions (pre / post / invariant), as they appear in Appendix D

- `draw_shape`: post — `shape.entries <= entries_max`, `shape.tensors <= tensors_max`, each key
  length `<= key_bytes_max`, each `dimension_count <= dimension_count_max`; invariant — the drawn
  alignment is a power of two (`alignment & (alignment - 1) == 0`) and `<= alignment_max`.
- `element_length`: pre — `element < array_count_max`.
- `word`: post — `at + 8 <= shape_input_bytes_max`, and `at <= shape_words`.
- `place_tensors`: pre — `item.sizes` are all `<= widest_tensor_bytes`; post — every
  `offset + size <= data_bytes_max`; invariant — an offset is either aligned or 0 (a tensor that had
  to restart because the section filled).
- `value_from`: pre — `entry_index < entries_max`, and an array's `length <= array_count_max`.
- `prepare`: pre — index bounds; post — every key byte is a letter, every tensor name is non-empty,
  `item.data_total <= data_bytes_max`, and every element length `<= string_bytes_max`.
- `write_entry`: post — `list.count <= array_count_max` before it is handed to the writer.
- `write_file`: pre — `entries_max`/`tensors_max` bounds and `alignment <= gguf_file.alignment_max`.
- `value_bits`: post — the two `@typeInfo` width assertions that say the value it was handed is one
  of the scalar kinds the enum lists.
- `compare_array` / `compare_value` / `compare_tensor` / `compare_data`: pre — index bounds, and for
  `compare_value` the fixture's own value tag equals the drawn `entry.kind` (a kind that drifted
  between writing and comparing is caught here, not by a wrong byte later); post for
  `compare_data` — `item.offsets[i] + item.sizes[i] <= item.total`.
- `check_file`: post — the parsed entry count, tensor count and data start are within the bounds the
  shape drew.
- `count_kinds`: invariant — every counted index is inside the array it indexes.
- `expect_shape`: pre — the row's own counts are within `entries_max` / `tensors_max`.
- `corpus_word`: post — `bytes[0] == @truncate(value)` **and** `bytes[7] == @truncate(value >> 56)`,
  which is the byte order the corpus's own length prefix depends on.
- `shape_entry_bytes`: post — the payload it builds is `shape_input_bytes_max` bytes and its count
  words are the ones asked for.
- The two `comptime` blocks: the bound pairs of §4.1, plus the base file's own corpus assertions.

Measured whole-tree result of this assert set: `asserts` 344 -> 394, `density_functions` 168 -> 192,
`assert_density` 2 -> 2.0104166666666665 (gate `>= 2`), `vacuous_asserts` 0 (gate `<= 0`, and the
scratch `fitness/run.sh` reports the `no-vacuous-asserts` gate as pass).

## 5. Template

`src/gguf/fuzz.zig:fuzz_file` (base lines 366-390) is the shape to copy: a `fuzz` driver function
`(void, *std.testing.Smith) !void`, one `*_hits` counter bumped inside the check it guards, a
`comptime`-built corpus, and the closing `std.testing.expect(hits > 0)`. `src/gguf/fuzz.zig:
SmithEntry` / `write_smith_entry` (base lines 46-119) is the corpus pattern: a `struct` whose
comptime initializer runs this area's own `Builder` and slices the result, and whose `bytes` field
the `corpus = &.{...}` list holds — the new `ShapeCorpus` copies that structure, with `bytes` being
the concatenated fixed-width payloads rather than GGUF bytes.

The counter idea comes from that template's `file_parse_hits`; the new section generalises it to one
field per shape kind in `Counts`, because the task requires "pin each shape kind with counters
asserted above 0" and deleting a comparison must be *reachable* by a failing assertion rather than
by an unrelated mismatch.


## 6. Steps

Each Check is a command, run in the tree *after* that step; the expected output was produced in the
scratch copy of the task base and is what the finished file must print.

1. **Appendix A**: replace lines 1..6 of `src/gguf/fuzz.zig` with Appendix A's 9 lines (the `//!`
   header's first paragraph, which now describes six tests instead of five).
   Check: `wc -l src/gguf/fuzz.zig` -> `414`
2. **Appendix B**: replace the two header lines that begin `//! A finding here is a bug in a parser`
   with Appendix B's 6 lines.
   Check: `wc -l src/gguf/fuzz.zig` -> `418`
3. **Appendix C**: insert the one import line after `const gguf_tensor_info = @import("tensor_info.zig");`.
   Check: `grep -c 'gguf_tensor_type = @import' src/gguf/fuzz.zig` -> `1`; `wc -l` -> `419`
4. **Appendix D**: append its 1132 lines after the file's last line (the `}` of
   `test "fuzz gguf file.parse on arbitrary bytes"`). Paste the block whole; do not retype it.
   Check: `wc -l src/gguf/fuzz.zig` -> `1551`; `zig ast-check src/gguf/fuzz.zig` prints nothing.
5. `zig fmt src/gguf/fuzz.zig build.zig && zig fmt --check src tests bench build.zig` prints nothing
   (gate `fmt_ok == 1`). `zig build` exits 0.
6. `zig build test > "$TMPDIR/test.log" 2>&1; echo exit=$?` -> `exit=0`. Read the exit code: a test
   binary that writes to stderr makes the build print `failed command: … --listen=-` while still
   exiting 0. Then `zig build test 2>&1 | grep -c 'fuzz the GGUF writer through the parser'` ->
   the declaration name appears (it is compiled into the `test` step through `src/gguf.zig:44`).
7. Coverage before and after, the task's acceptance evidence, both at the same limit:
   ```sh
   fitness/run.sh "$TMPDIR/base_copy" "$TMPDIR/fit_base"   # tree at fd0d051d526c
   fitness/run.sh . "$TMPDIR/fit_fin"                      # tree after step 6
   ```
   with `FITNESS_FUZZ_LIMIT=100K`, and report the `Coverage:` line each `fuzz` step prints plus the
   `fuzz_tests` and `fuzz_edges` rows. Measured in the scratch tree at this limit: base
   `Coverage: 0/13949 -> 639/13949 (4.58%)`, after `Coverage: 0/14938 -> 834/14938 (5.58%)`;
   `fuzz_tests` 5 -> 6. Report what the run prints; do not copy these numbers into the report if the
   run prints others.
8. `fitness/run.sh . "$TMPDIR/fit"` -> every gate `pass` (the whole table, not just the first rows).
9. Negative check the task asks for — the counters, not a source edit: delete one comparison line in
   `check_file` / `compare_tensor` (for instance the `offsets` line) and confirm the **fuzz** step
   fails, then put the line back. Do the deletion in a scratch copy, not in the deliverable.
   Expected (measured): `error: 'gguf.fuzz.test.fuzz the GGUF writer through the parser' failed:
   error.CounterNeverMoved`, with the printed line naming the counter that never moved, e.g.
   `fuzz shape: a tensor's offset into the data section: never compared`.

## 7. Tests

One new `test` declaration: **`test "fuzz the GGUF writer through the parser"`** (`src/gguf/fuzz.zig`,
inside the new section). It runs `std.testing.fuzz({}, fuzz_writer_shape, .{ .corpus =
&.{"a", "", shape_corpus.bytes} })` and then asserts, once per shape kind, that its counter moved.
The three corpus entries and why they are there:

- `""` — the empty corpus entry. A zero-length entry is **not** a zero-length input: `Smith` pads
  reads with 0 bytes, so this input draws the empty file (0 entries, 0 infos, no alignment entry),
  which is the only way the header-only shape is reached deterministically.
- `"a"` — kept from the file's existing convention (every corpus list in this file starts with it);
  it exercises the short-input path, where `Smith` makes up 1943 of the 1944 payload bytes.
- `shape_corpus.bytes` — 14 pinned entries of `shape_entry_bytes`, each exactly
  `shape_input_bytes_max` bytes, so the replay under `zig build test` reproduces every shape the
  task names: the empty file; each of the 13 value kinds at its widest length; each of the 13 at zero
  length; every kind at once; one tensor at one block of each tensor type; each dimension count 1..4;
  each alignment a power of two up to `alignment_max`; no alignment entry; the widest entry stream
  alone; the widest info stream alone; `infos_at_data_bound` infos behind widest entries (refused);
  both counts widest (refused).

What each assertion pins (the negative space, and the input that reaches it):

1. `expect_counted(counts.built, "…")` — at least one shape was written; the input that reaches it is
   the empty file. `counts.parsed` — the same shape was read back whole.
2. `expect_counted(counts.refused, "…")` — at least one shape was **refused**, at the *metadata* write
   site or the *tensor info* write site or at `finish`: reached by the both-counts-widest row and by
   the `infos_at_data_bound` row. Without this assertion the whole refusal path could be dead.
3. `entry_kinds[k] > 0` for every one of the 13 `value_kinds`, each reached by the corpus entry that
   puts that kind in one entry at `string_bytes_max` bytes, **and** a second counter per kind at zero
   length (`empty_strings`, `empty_arrays`): an empty string value and an empty array are shapes no
   other case feeds, and `@splat(0)` data would let a parser that ignores lengths pass.
4. `array_element_types`, `array_counts`, `array_bytes`, `array_elements`, `array_walks` — the four
   counters of `compare_array`: an element type that came back wrong, a count that came back wrong,
   the raw byte total, and a walk that ends exactly at the end of the elements. Reached by the array
   entries only.
5. `keys`, `string_values`, `scalar_values`, `value_tags` — a key compared byte for byte (keys are
   letters unique per entry and position, so an off-by-one that swaps two keys' bytes fails), a
   string value compared byte for byte, the nine scalar kinds compared as bits, and the *type tag*
   itself compared. `empty_keys` — the corpus row of 13 entries at key length 0 pins that a zero
   length key round-trips rather than being skipped.
6. `dimension_kinds[0..3] > 0` — one assertion **per dimension count**, each reached by the corpus
   entry with exactly that count; the four together pin `dimensions_count` 1, 2, 3 and 4 and leave
   the parser's own 0-count path to the sweep's "no dimensions" row.
7. `tensor_kinds[type.id] > 0` for **all 13** tensor types — the loop `for (tensor_types) |kind|` in
   the test's final block, so an unreadable type that dropped out of the sweep shows as a failing
   assertion naming that type. `type_ids` — the id `parse` answers with.
8. `offsets` — a tensor's offset into the data section, the comparison the task's mutation check
   deletes (§6 step 9); `data_lengths` — the length `tensor_data` answers with; `data_bytes` — the
   section compared byte for byte through `tensor_data`.
9. `alignments`, `alignment_keys`, `alignment_values`, `data_starts` — the alignment `parse` resolved,
   the key of the entry that carried it, its `u32` value, and the offset of the data section.
   `default_alignments` / `declared_alignments` — one shape with no `general.alignment` entry and one
   with it: both must be reached, because the first is the only path through
   `shape_alignment`'s default arm and is what keeps `finish`'s `catch unreachable` sites out of
   reach. `narrow_alignments` (1) and `wide_alignments` (`alignment_max`) — the two boundary values
   of `check_alignment`'s loop, reached at *both* ends, not one under the bound.
10. `gaps`, `overlaps`, `padded`, `single`, `several`, `file_lengths` — the three layout shapes the
    sweep's alignment rows build (a hole between two tensors, two tensors sharing bytes because the
    section filled and restarted, a section ending off a 32-byte boundary), one tensor vs several,
    and the length the writer returned.
11. `expect_shape(&shape, true)` for the two over-capacity rows and `expect_shape(&shape, false)` for
    every other row — this is the guard that turns "accepted although it should have been refused"
    and "refused although it should have fit" into the same failure shape, and each row states which
    one it expects, so moving a bound by one shows up on the row at that bound rather than on a row
    far past it.
12. `empty_files`, `entry_counts`, `tensor_counts`, `dimension_counts`, `dimension_values`,
    `spare_dimensions`, `tensor_names` — the header's two counts against what `parse` returned, the
    declared dimension count, each declared dimension, and each slot *past* the count, which the
    parser leaves at 1 (`spare_dimensions` is the only counter that sees
    `src/gguf/tensor_info.zig`'s filling loop).

The five existing `fuzz` tests keep their assertions unchanged, so `fuzz_tests` 5 -> 6 and no
existing test loses a check.

## 8. Fitness risks

- **`assertion-density` (`>= 2`, and the base sits exactly at 2.0).** This is the gate most at risk:
  every new helper of 5 lines or more that carries no `assert` lowers the tree-wide mean. The section
  is written with the asserts of §4.5 for that reason, and the measured result is 2.0104. If a later
  edit drops one, the gate fails — do not "fix" it with a restatement (the `no-vacuous-asserts` gate
  and the reviewer both reject those).
- **`no-vacuous-asserts` (`vacuous_asserts <= 0`, baseline 0).** Every assert here compares something
  the writes cannot force: drawn bounds against the named constants, fixture bytes against the byte
  functions, `offsets[i] + sizes[i] <= total` (which a change to `place_tensors` breaks), the two
  byte-order claims of `corpus_word`. No assert compares a constant with its own value, and no assert
  restates the comparison two lines above it — the `comptime` bound pairs in §4.1 are the one place a
  constant-vs-constant pair appears, and each compares two constants from **different** files
  (`entries_max` against `gguf_header.metadata_count_max`), which the checker sees as fireable.
- **`function-length` (`<= 70`).** The sweep is split into `sweep_shapes` and `sweep_bounds`, and the
  longest function in the tree becomes 56 lines (measured, base 48). Do not merge them back together:
  `run_sweep` plus one sweep body reaches 73 lines (measured when a variant was tried).
- **`line-length` (`<= 100`).** The tree is already at 100. `zig fmt` does not re-wrap comments, so
  the header and doc comments in the appendices are already wrapped by hand; keep them as pasted.
- **`tests-never-shrink` / `fuzz-tests-never-shrink`.** 331 -> 332 test declarations, 5 -> 6 fuzz
  tests (measured). Adding a `test { _ = &f; }` anchor is *not* how this file is reached: the file is
  already registered and referenced, and the fuzz test's own declarations are compiled by both the
  `test` and `fuzz` steps.
- **`referenced-files` / `registered-files`.** No new file, so both stay 0. Do not add a
  `src/gguf/fuzz_shape.zig`: a new file needs `src/gguf.zig` registration, and the task's scope is
  the fuzz section.
- **`mutation-score` / `mutation-runs`.** Every added line is a `test` block, a `comptime` block or a
  `/// Test helper:` body, so the round's pass plants nothing there and reports "not applicable"; the
  12 mutants of the untouched product lines still have to be killed, and this plan changes no product
  line.
- **`real-model-inspect`** and the `fuzz` step's runtime: the new test builds at most 16+40 small
  files per fuzz case into a 6 KiB buffer, so the fuzz step stays far below the 120 s
  `timeout_default` (the scratch `fitness/run.sh` runs the whole step in seconds).
- **Watchdog:** do not run a whole-tree mutation pass. This plan needs none.

```fitness-prediction
{"fn_lines_max": 56, "line_length_max": 100, "assert_density": 2.0104166666666665, "asserts": 394, "density_functions": 192, "vacuous_asserts": 0, "tests": 332, "fuzz_tests": 6, "loc": 17506, "functions": 247, "files": 44, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "parse_errors": 0, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "usize_count": 0, "todo_count": 0, "allocation_sites": 3, "alloc_untested_files": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "fuzz_ok": 1, "dependencies": 0}
```

Measured on the scratch tree of the task base with `FITNESS_FUZZ_LIMIT=100K fitness/run.sh`; every
gate printed `pass`. `fuzz_edges` is deliberately left out of the block: it tracks (640 -> 827 for
the same two trees in this session's runs), and it is Zig's own edge count, which moves between runs
of the same tree.

## 9. Out of scope

- **`build.zig`** — no change; the `fuzz` step, the `gguf_fuzz` module and the `--fuzz` option already
  exist. Only `src/gguf/` and `build.zig` are in scope at all, and only `src/gguf/fuzz.zig` changes.
- **No change to `builder.zig`, `file.zig`, `header.zig`, `metadata.zig`, `tensor_info.zig`,
  `tensor_type.zig`, `cursor.zig`** — including their limits (`string_length_max`,
  `metadata_count_max`, `tensor_count_max`, `alignment_max`, `row_elements_max`): this plan bounds
  the fuzzed shapes by those constants, never edits them. The one exception the task does *not*
  grant: do not add a guard or an assertion to `builder.zig` to make the fuzz test pass. If a shape
  panics inside `Builder`, that is the finding — report it, do not paper over it.
- **The five existing fuzz tests and their corpora**: unchanged. Not "improved", not re-wrapped.
- **No second fuzz test**, no `zig build fuzz` wiring, no `.corpus` file on disk, no change to
  `tests/`, `bench/`, `fitness/`, `docs/` or `factory/` (beyond this plan file).
- **No whole-tree mutation run**, and no mutation run at all in the implementation steps except the
  one deletion of §6 step 9, done in a scratch copy.
- **No new file** under `src/`, and no import of `src/gguf/testing.zig` from the new section (it is
  the unit-test fixture; the section builds its own shapes).


## Appendix A: the header paragraph that replaces base lines 1..6 (9 lines, finished-file lines 1..9)

Replace lines 1..6 of `src/gguf/fuzz.zig` with exactly these 9 lines (the base file is 411 lines at the task base commit; these are lines 1..9 of the finished file, pasted from the scratch tree that was measured above).

```zig
//! Fuzzing of this area from both ends: arbitrary bytes into each reader, and an arbitrary file
//! *shape* into this area's writer. Five `std.testing.fuzz` tests drive the five read entry points
//! of this area — the cursor's reads, `header.parse`, `metadata.parse_entry`,
//! `tensor_info.parse` and `gguf_file.parse` — with bytes, and each asserts what must hold for
//! *every* input: the entry point answers with a value or an error and never panics, and a
//! `Cursor` never ends up past the end of the bytes it reads. The sixth test, in the section at
//! the foot of this file, instead lets the input say how many entries a file has, of which kinds
//! and of which lengths, how many tensors, with which dimensions, types and alignment: it builds
//! that file with `builder.zig`, and requires `file.zig`'s `parse` to hand every field of it back.
```

## Appendix B: the header paragraph that replaces base lines 24..25 (6 lines, finished-file lines 27..32)

Replace the two base lines that begin `//! A finding here is a bug in a parser` with exactly these 6 lines.

```zig
//! A finding in the five byte tests is a bug in a parser, never in this file: an input that
//! panics says a bounds check is missing or sits after the read it should guard, and the fix goes
//! into the parser. A finding in the shape test is a bug in the parser that refused a file this
//! area wrote, in the field it read back wrong, or in one of the bounds that section draws with a
//! named constant — its own `comptime` block is what says no drawn shape can reach a `Builder`
//! assertion at all.
```

## Appendix C: the one import line (1 line, finished-file line 43)

Insert this single line after `const gguf_tensor_info = @import("tensor_info.zig");`.

```zig
const gguf_tensor_type = @import("tensor_type.zig");
```

## Appendix D: the fuzz section appended after base line 411 (1132 lines, finished-file lines 420..1551)

Append these 1132 lines, verbatim, after the last line of `src/gguf/fuzz.zig` (`}` of `test "fuzz gguf file.parse on arbitrary bytes"`). They are finished-file lines 420..1551 of the scratch tree, which is the tree every number in this plan was measured on; the first appended line is blank and the last closes `test "fuzz the GGUF writer through the parser"`. Do not rewrap, reorder or re-indent anything inside the fence.

```zig

// ---------------------------------------------------------------------------------------------
// A fuzz test whose input is the **shape** of a file rather than its bytes: the input says how many
// entries there are, which value kinds and which lengths, how many tensors, which dimensions, which
// tensor type and which alignment; `builder.zig` builds that file into a fixed buffer; and
// `file.zig`'s `parse` has to read every field of it back. A shape the buffer cannot hold is
// refused with `error.BufferFull`. `Builder`'s `assert`s — the two header counts, the
// entry-before-info ordering, the 1..4 dimension count, the non-empty name, the power-of-two
// alignment — are unreachable from here: every drawn field is inside the bounds below, which the
// comptime block checks, so no input that reaches one of them can be generated at all.
// ---------------------------------------------------------------------------------------------

/// Test helper: one byte of an entry key: letters only, and different for every position of every
/// entry, so a parser that hands back the wrong key, or the wrong slice of one, is caught.
fn key_byte(entry: u64, at: u64) u8 {
    return @intCast('a' + (entry +% at) % 26);
}

/// Test helper: one byte of a tensor name, one letter set up: capitals, so a key and a name that
/// happen to have the same length still hold different bytes.
fn name_byte(tensor: u64, at: u64) u8 {
    return @intCast('A' + (tensor +% at) % 26);
}

/// Test helper: one byte of a string value or of an array element: the element number leads, so two
/// elements of the same length never hold the same bytes.
fn element_byte(element: u64, at: u64) u8 {
    return @intCast('a' + (element *% 3 +% at) % 26);
}

/// Test helper: one byte of the data section, by its position in it. Two tensors that share the
/// section each read back the bytes at their own offsets, and no shift of under 256 bytes leaves
/// every byte where this formula says it is.
fn data_byte(at: u64) u8 {
    return @truncate(at *% 251 +% 9);
}

/// Bytes in the buffer one fuzzed file is built into. Units: bytes.
const file_bytes_max: u64 = 6 * 1024;

/// Bytes of the widest metadata entry a shape can write: the widest key, a type id, and an array of
/// `array_count_max` strings of `string_bytes_max` bytes each, every element carrying its own
/// eight-byte length prefix (`cursor.zig`'s string rule). Units: bytes.
const entry_bytes_widest: u64 = 8 + key_bytes_max + 4 +
    (4 + 8 + array_count_max * (8 + string_bytes_max));

/// Bytes of the widest tensor info a shape can write: the widest name, a dimension count, four
/// dimensions, a type id and an offset. Units: bytes.
const info_bytes_widest: u64 = 8 + name_bytes_max + 4 +
    8 * @as(u64, gguf_tensor_info.dimension_count_max) + 4 + 8;

/// Bytes in the data section one fuzzed file holds. Units: bytes: a quarter of the buffer, so the
/// header plus the widest entry stream, or the widest info stream, still leaves room for it.
const data_bytes_max: u64 = file_bytes_max / 3;

/// Metadata entries one fuzzed file declares. Units: entries. Part of the sum that overflows
/// `file_bytes_max` in the comptime block below, which is what makes a refusal reachable.
const entries_max: u64 = 16;

/// Tensor infos one fuzzed file declares. Units: infos: the same two rules.
const tensors_max: u64 = 40;

/// Bytes of an entry key. Units: bytes. A key holds letters only, so no generated key can be
/// `general.alignment` — which holds a `.` — and no shape can declare the alignment twice:
/// `file.zig`'s `find_entry` asserts that a key has no earlier duplicate, and a shape that tripped
/// that assert would be a panic, not an error.
const key_bytes_max: u64 = 24;

/// Bytes of a string value, and of each element of a string array. Units: bytes.
const string_bytes_max: u64 = 32;

/// Elements in a string array. Units: elements, far under `gguf_metadata.array_count_max`, which
/// the buffer reaches long before.
const array_count_max: u64 = 4;

/// Bytes of a tensor name. Units: bytes. `add_tensor` asserts a name is not empty, so the shortest
/// name a shape writes is one byte and the longest is this.
const name_bytes_max: u64 = 24;

/// Whole blocks of its type in a tensor's first dimension. Units: blocks.
const blocks_per_tensor_max: u64 = 4;

/// What a second dimension may multiply the first row by. Units: dimensions.
const row_factor_max: u64 = 2;

/// The tensor type with the widest block, for the widest shape the sweep builds: its data is the
/// least that shape can need, which is what makes the refusal arithmetic below exact.
const widest_type: gguf_tensor_type.TensorType = widest_block_type: {
    var best: gguf_tensor_type.TensorType = .f32;
    for (std.enums.values(gguf_tensor_type.TensorType)) |kind| {
        if (gguf_tensor_type.block_bytes(kind) > gguf_tensor_type.block_bytes(best)) best = kind;
    }
    break :widest_block_type best;
};

/// Bytes of the widest block of `widest_type`, the type a shape packs its data with. Units: bytes.
const block_bytes_widest: u64 = gguf_tensor_type.block_bytes(widest_type);

/// Input words one fuzzed shape is drawn from: the two counts, the alignment, then four words per
/// entry (key length, kind, length, value bits) and five per tensor (name length, blocks, row
/// factor, dimension count, type). Units: eight-byte words.
const shape_words: u64 = 3 + 4 * entries_max + 5 * tensors_max;

/// Bytes of one fuzz input: `shape_words` words, and the same limit the fuzz step generates up to.
/// Units: bytes.
const shape_input_bytes_max: u64 = 8 * shape_words;

/// The widest alignment a shape may declare is `1 << alignment_shift_max`, the parser's own
/// maximum. Units: shift.
const alignment_shift_max: u6 = std.math.log2_int(u64, gguf_file.alignment_max);

/// Bytes one tensor of the widest shape occupies in the data section: `blocks_per_tensor_max`
/// blocks of the widest block, times the row factor. This is the least a tensor of that shape
/// costs, because `place_tensors` sends a tensor that would pass the end of this file's data
/// array back to offset 0, where it still occupies its whole width. Units: bytes.
const widest_tensor_bytes: u64 = blocks_per_tensor_max * block_bytes_widest * row_factor_max;

/// Tensor infos that still fit behind widest entries, so that the data section is what the writer
/// runs out of buffer on. Units: infos: `infos_at_data_bound * info_bytes_widest` is the count the
/// comptime block below checks against `file_bytes_max` from both sides.
const infos_at_data_bound: u64 = 30;

/// Tensor types a shape may pick: all of them, in the order the enum lists them. Units: types.
const tensor_type_count: u64 = @intCast(std.enums.values(gguf_tensor_type.TensorType).len);

/// The value kinds a shape may put in an entry, in the order the enum lists them. The list is
/// container scope because `draw_shape`, the sweep and the corpus all pick from it.
const value_kinds: []const gguf_metadata.ValueType = std.enums.values(gguf_metadata.ValueType);

/// The tensor types a shape may pick, in the order the enum lists them.
const tensor_types: []const gguf_tensor_type.TensorType =
    std.enums.values(gguf_tensor_type.TensorType);

/// Value kinds a shape may put in an entry: all thirteen. Units: kinds.
const value_kind_count: u64 = @intCast(std.enums.values(gguf_metadata.ValueType).len);

comptime {
    // The widest entry stream, and the widest info stream, each fit the buffer with a whole data
    // section on top of them: a shape widest in only one of its two counts is a shape the writer
    // accepts, so the round trip is reachable at the top of each count. Units: bytes.
    assert(entries_max * entry_bytes_widest + gguf_header.header_size_bytes + data_bytes_max <=
        file_bytes_max);
    assert(tensors_max * info_bytes_widest + gguf_header.header_size_bytes + data_bytes_max <=
        file_bytes_max);
    // Widest in both counts at once, before a byte of data, overflows the buffer. The entries are
    // written first and fit (the line above), so this is the shape that is refused part way through
    // the tensor infos: the refusal path is reachable at all.
    assert(entries_max * entry_bytes_widest + tensors_max * info_bytes_widest +
        gguf_header.header_size_bytes > file_bytes_max);
    // Widest entries behind as many widest infos as still fit the buffer, and the first tensor's
    // data alone tips it over: the shape that is refused at `finish`, after every entry and every
    // info went in. The two lines are one bound read from both sides.
    assert(entries_max * entry_bytes_widest + infos_at_data_bound * info_bytes_widest +
        gguf_header.header_size_bytes <= file_bytes_max);
    assert(entries_max * entry_bytes_widest + infos_at_data_bound * info_bytes_widest +
        gguf_header.header_size_bytes + widest_tensor_bytes > file_bytes_max);
    // One tensor's data always fits this file's own data array, so `place_tensors` only restarts a
    // tensor at 0 for the shape that packs `tensors_max` of them in.
    assert(widest_tensor_bytes <= data_bytes_max);
    // Both counts stay inside the header's own maxima: `Builder.init`'s two count assertions, and
    // the two allocations of `gguf_file.parse`, are out of a drawn shape's reach.
    assert(entries_max <= gguf_header.metadata_count_max);
    assert(tensors_max <= gguf_header.tensor_count_max);
    // A first dimension is a whole number of blocks of its type, so `row_bytes` is never handed a
    // row over `row_elements_max`, nor one that is not a whole number of blocks.
    assert(blocks_per_tensor_max * @as(u64, gguf_tensor_type.block_elements_max) <=
        gguf_tensor_type.row_elements_max);
    // Keys and names stay inside the cursor's own string bound, so nothing this file writes as a
    // key or a name is refused for its length.
    assert(key_bytes_max <= gguf_cursor.string_length_max);
    assert(name_bytes_max <= gguf_cursor.string_length_max);
    // `std.math.maxInt(u64)` is the value bits a sweep row hands a widest array, and every element
    // of such an array is `string_bytes_max` bytes long: that is what makes `entry_bytes_widest`
    // the size of the entries those rows write.
    for (0..array_count_max) |step| {
        assert(element_length(std.math.maxInt(u64), @intCast(step)) == string_bytes_max);
    }
    // The alignment a shape may declare reaches the parser's own maximum exactly: `alignment_max`
    // itself is drawn, and one step past it is not.
    assert(@as(u64, 1) << @intCast(alignment_shift_max) == gguf_file.alignment_max);
    // Generated keys and names are letters: never the `.`, `-` or `_` that `general.alignment` is
    // made of, so no shape can declare the alignment by accident, nor declare it twice.
    for (0..26) |step| {
        assert(key_byte(0, @intCast(step)) >= 'a');
        assert(key_byte(0, @intCast(step)) <= 'z');
        assert(name_byte(0, @intCast(step)) >= 'A');
        assert(name_byte(0, @intCast(step)) <= 'Z');
    }
    // One input fits the `u32` length Smith reads, and the thirteen value kinds are the whole
    // enum: the counter array that a kind indexes has room for each of them.
    assert(shape_input_bytes_max <= std.math.maxInt(u32));
    assert(value_kind_count == @as(u64, gguf_metadata.value_type_id_max) + 1);
    // Tensor type ids run to 42 with gaps, and the counter array is sized by the id.
    assert(tensor_type_count <= @as(u64, gguf_tensor_type.tensor_type_id_max) + 1);
}
/// Test helper: the shape one input says. Each field is one eight-byte little-endian word of the
/// input, reduced into its own bound by a remainder — never a multiply, so the whole `u64` range a
/// generated input can hold, `maxInt(u64)` included, lands inside the bounds above. Words past the
/// end of the input read as zero, because the buffer they are read in is zeroed first: a short
/// input is the empty file, not a trap. The alignment is 0 for no `general.alignment` entry at all,
/// or a power of two up to the parser's maximum: any other value is written and then refused by
/// `gguf_file.parse` with `InvalidAlignment`, and a file that does not parse is not a shape this
/// test can ask to round-trip.
fn draw_shape(raw: *const [shape_input_bytes_max]u8, into: *Shape) void {
    into.* = .{};
    into.entries = word(raw, 0) % (entries_max + 1);
    into.tensors = word(raw, 1) % (tensors_max + 1);
    const alignment_word: u64 = word(raw, 2);
    const shift: u64 = (alignment_word >> 1) % (@as(u64, alignment_shift_max) + 1);
    into.alignment = if (alignment_word & 1 == 0) 0 else @as(u64, 1) << @intCast(shift);
    for (0..into.entries) |index| {
        const entry: *EntryShape = &into.entry[index];
        entry.key_length = word(raw, 3 + 4 * index) % (key_bytes_max + 1);
        entry.kind = value_kinds[@intCast(word(raw, 4 + 4 * index) % value_kind_count)];
        const width: u64 = if (entry.kind == .array) array_count_max else string_bytes_max;
        entry.length = word(raw, 5 + 4 * index) % (width + 1);
        entry.bits = word(raw, 6 + 4 * index);
    }
    for (0..into.tensors) |index| {
        const tensor: *TensorShape = &into.tensor[index];
        const base: u64 = 3 + 4 * entries_max + 5 * index;
        tensor.name_length = 1 + word(raw, base) % name_bytes_max;
        tensor.blocks = 1 + word(raw, base + 1) % blocks_per_tensor_max;
        tensor.row_factor = 1 + word(raw, base + 2) % row_factor_max;
        const dim_max: u64 = gguf_tensor_info.dimension_count_max;
        tensor.dimension_count = 1 + word(raw, base + 3) % dim_max;
        tensor.tensor_type = tensor_types[@intCast(word(raw, base + 4) % tensor_type_count)];
    }
    assert(into.entries <= entries_max); // postcondition: the entry words are inside the input
    assert(into.tensors <= tensors_max); // and so are the tensor words
    assert(into.alignment == 0 or std.math.isPowerOfTwo(into.alignment)); // a shift of one bit
    assert(into.alignment <= gguf_file.alignment_max); // which is what the width cast below needs
    for (0..into.entries) |index| {
        assert(into.entry[index].key_length <= key_bytes_max); // each field inside its own array
    }
    for (0..into.tensors) |index| {
        // `add_tensor` asserts that a count is one to four: drawn, it never reaches that assert.
        assert(into.tensor[index].dimension_count <= gguf_tensor_info.dimension_count_max);
    }
}

/// Test helper: word `index` of the input, in the file's own byte order. Every caller counts up to
/// `entries_max` or `tensors_max`, which is what `shape_words` is made of, and the assert holds
/// that arithmetic on every read: a word that would run past the buffer is a bug in this function's
/// caller, not an out-of-bounds read.
fn word(raw: *const [shape_input_bytes_max]u8, index: u64) u64 {
    const at: u64 = index *% 8;
    assert(at + 8 <= shape_input_bytes_max);
    return std.mem.readInt(u64, raw[@intCast(at)..][0..8], .little);
}

/// Test helper: one metadata entry as the input draws it. Units on each field.
const EntryShape = struct {
    key_length: u64 = 0, // bytes of the key: 0 (an empty key) to `key_bytes_max`
    kind: gguf_metadata.ValueType = .uint8, // one of the thirteen value types
    length: u64 = 0, // string bytes, or array elements; the scalars ignore it
    bits: u64 = 0, // the value's bit pattern, read as whichever type `kind` says
};

/// Test helper: one tensor info as the input draws it. The first dimension is always a whole number
/// of blocks of its type, which is what `tensor_type.row_bytes` asks of a row.
const TensorShape = struct {
    name_length: u64 = 1, // bytes of the name: 1 to `name_bytes_max`
    blocks: u64 = 1, // whole blocks of its type in the first dimension
    row_factor: u64 = 1, // the second dimension; ignored when there is only one
    dimension_count: u64 = 1, // 1 to `gguf_tensor_info.dimension_count_max`
    tensor_type: gguf_tensor_type.TensorType = .f32,
};

/// Test helper: the shape of one fuzzed file: the header's two counts, the alignment it declares in
/// metadata (0 says it declares none and gets the parser's default), the kind and lengths of every
/// entry and the dimensions, type and name length of every tensor. The arrays hold at most
/// `entries_max` entries and `tensors_max` infos, and the fields past a count are never read.
const Shape = struct {
    entries: u64 = 0, // metadata entries, beside an alignment entry
    tensors: u64 = 0, // tensor infos
    alignment: u64 = 0, // a `general.alignment` value, or 0 to declare no such entry
    entry: [entries_max]EntryShape = @splat(EntryShape{}),
    tensor: [tensors_max]TensorShape = @splat(TensorShape{}),
};

/// Test helper: one shape, the bytes it is written from, and the buffer it is written into, kept
/// together so that the `File` the parser returns — whose keys, names and array bytes borrow the
/// file, and whose file is this buffer — cannot outlive any of them. `offsets`, `sizes` and `total`
/// are the data section the shape asked the writer to lay out, and the round trip compares against
/// them rather than against anything it recomputes. Units: bytes per field.
const Fixture = struct {
    shape: Shape = .{},
    buffer: [file_bytes_max]u8 = @splat(0xa5), // a hole the writer left shows up as 0xa5
    data: [data_bytes_max]u8 = @splat(0),
    keys: [entries_max][key_bytes_max]u8 = undefined,
    names: [tensors_max][name_bytes_max]u8 = undefined,
    elements: [entries_max][array_count_max][string_bytes_max]u8 = undefined,
    lengths: [entries_max][array_count_max]u64 = @splat(@splat(@as(u64, 0))), // as written
    slices: [entries_max][array_count_max][]const u8 = undefined, // the bytes the writer is handed
    values: [entries_max]gguf_metadata.Value = undefined,
    offsets: [tensors_max]u64 = @splat(0), // each tensor's offset into the data section
    sizes: [tensors_max]u64 = @splat(0), // each tensor's own bytes
    total: u64 = 0, // the data section: the last tensor's end, holes included
};

/// Test helper: what one shape test counted. Container scope because the count is what survives
/// from one input to the next. Every counter moves inside the same call as the comparison it
/// belongs to, so deleting one round-trip comparison — the tensor offset, say — leaves its counter
/// at zero and the `expect` at the end of the test fails. Units: comparisons, files, refusals.
const Counts = struct {
    built: u64 = 0, // files the writer finished
    parsed: u64 = 0, // files the parser read back whole
    refused: u64 = 0, // files the writer would not build, at whatever call ran out of buffer
    empty_files: u64 = 0, // a file with no entries and no infos
    entry_kinds: [value_kind_count]u64 = @splat(0), // per value type: an entry of that kind
    value_tags: u64 = 0, // an entry's value type, as the file says it
    string_values: u64 = 0, // string values, byte for byte
    scalar_values: u64 = 0, // the eight integers, the two floats and the bool, as bits
    array_element_types: u64 = 0, // an array's element type id
    array_counts: u64 = 0, // an array's element count
    array_bytes: u64 = 0, // an array's raw element bytes, total length
    array_elements: u64 = 0, // each element, read back out of those raw bytes
    array_walks: u64 = 0, // a walk of an array's bytes ends exactly at their end
    entry_counts: u64 = 0, // the header's entry count against the entries parsed
    tensor_counts: u64 = 0, // the header's tensor count against the infos parsed
    keys: u64 = 0, // entry keys, byte for byte
    dimension_kinds: [gguf_tensor_info.dimension_count_max]u64 = @splat(0), // per count, 1 to 4
    // Per tensor type, indexed by its GGUF id: those ids run to `tensor_type_id_max` with gaps, so
    // the array has room for the widest one and only the 13 the enum lists are ever reached.
    tensor_kinds: [gguf_tensor_type.tensor_type_id_max + 1]u64 = @splat(0),
    dimension_counts: u64 = 0, // how many dimensions an info declares
    dimension_values: u64 = 0, // each declared dimension
    spare_dimensions: u64 = 0, // each slot past the count, which the parser leaves at one
    tensor_names: u64 = 0, // tensor names, byte for byte
    type_ids: u64 = 0, // a tensor's type id
    offsets: u64 = 0, // a tensor's offset into the data section
    data_lengths: u64 = 0, // the byte count `tensor_data` answers with
    data_bytes: u64 = 0, // the data section, byte for byte
    alignments: u64 = 0, // the alignment `parse` resolved for the file
    alignment_keys: u64 = 0, // the key of the `general.alignment` entry, byte for byte
    alignment_values: u64 = 0, // that entry's value, as the `u32` the writer was given
    data_starts: u64 = 0, // where the data section begins
    file_lengths: u64 = 0, // the length the writer returned
    gaps: u64 = 0, // a file whose tensors leave an aligned hole between them
    overlaps: u64 = 0, // a file whose tensors share data-section bytes
    padded: u64 = 0, // a file whose data section ends off a 32-byte boundary
    single: u64 = 0, // one tensor info
    several: u64 = 0, // more than one tensor info
    default_alignments: u64 = 0, // no `general.alignment` entry at all
    declared_alignments: u64 = 0, // one that declares the alignment
    narrow_alignments: u64 = 0, // the narrowest alignment there is: one byte
    wide_alignments: u64 = 0, // `gguf_file.alignment_max`: the widest the parser allows
    empty_strings: u64 = 0, // an entry whose string value is empty
    empty_arrays: u64 = 0, // an array with no elements
    empty_keys: u64 = 0, // an entry whose key is empty
};

var counts: Counts = .{};

/// Test helper: the alignment one shape's file is laid out with: what it declares, or the parser's
/// own default when it declares none. The same value goes to `add_u32`, to `finish`, and to the
/// offset arithmetic below.
fn shape_alignment(shape: *const Shape) u64 {
    return if (shape.alignment == 0) @as(u64, gguf_file.alignment_default) else shape.alignment;
}

/// Test helper: the length of element `element` of a drawn array value: six bits of the entry's
/// 64 value bits per element, clamped at `string_bytes_max` so that the widest array element is
/// reachable (all-ones `bits`) and so no element ever exceeds the bound `entry_bytes_widest`
/// prices. Units: bytes.
fn element_length(bits: u64, element: u64) u64 {
    assert(element < array_count_max); // precondition: the caller loops over the drawn count
    const shift: u6 = @intCast(6 *% element); // four elements of six bits, never a wide shift
    const field: u64 = @truncate(bits >> shift); // the six bits this element's length comes from
    return @min(@as(u64, string_bytes_max), field); // the clamp, so 63 answers the maximum
}

/// Test helper: the bytes one tensor of this shape occupies: its blocks times its type's block
/// width, times the row factor when the shape declares a second dimension.
fn tensor_bytes(item: *const TensorShape) u64 {
    const row: u64 = item.blocks *% @as(u64, gguf_tensor_type.block_bytes(item.tensor_type));
    return if (item.dimension_count >= 2) row *% item.row_factor else row;
}

/// Test helper: where the tensors of `item` go in the data section. Each one starts at the next
/// multiple of the file's alignment after the previous one ends, the padding rule of `docs/GGUF.md`
/// that `gguf_file.parse` checks offset by offset, and a tensor that would run past this file's own
/// data array starts again at 0. Overlapping tensors are legal GGUF (`file.zig` never asks two of
/// them to be disjoint) and the parser still has to read every offset back.
fn place_tensors(item: *Fixture) void {
    const alignment: u64 = shape_alignment(&item.shape);
    var end: u64 = 0; // where the previous tensor's bytes ended
    var largest: u64 = 0; // the section's length so far
    for (0..item.shape.tensors) |index| {
        const size: u64 = tensor_bytes(&item.shape.tensor[index]);
        assert(size >= 1); // every type is one block wide at least, every tensor one block long
        assert(size <= data_bytes_max); // the bound `blocks_per_tensor_max` and friends give
        const residue: u64 = end % alignment;
        var offset: u64 = if (residue == 0) end else end + alignment - residue;
        if (offset + size > data_bytes_max) offset = 0; // start over: a legal overlapping file
        item.offsets[index] = offset;
        item.sizes[index] = size;
        end = offset + size;
        largest = @max(largest, end);
    }
    item.total = largest;
    assert(item.total <= data_bytes_max); // postcondition: the array below never overflows
    for (0..item.shape.tensors) |index| {
        assert(item.offsets[index] % alignment == 0); // what `MisalignedTensor` would refuse
    }
}

/// Test helper: the value one entry holds, from the kind and the 64 bits the input drew for
/// it: each arm says the width those bits are read as. The writer's typed call and the round trip's
/// comparison both read this one union, so the two cannot drift apart.
fn value_from(
    entry: *const EntryShape,
    item: *const Fixture,
    entry_index: u64,
) gguf_metadata.Value {
    assert(entry_index < entries_max); // precondition: the fixture's arrays are indexed by it
    assert(entry.kind != .array or entry.length <= array_count_max); // the count the writer gets
    return switch (entry.kind) {
        .string => .{ .string = item.slices[entry_index][0] },
        .array => .{ .array = .{ .element_type = .string, .count = entry.length, .bytes = &.{} } },
        .bool => .{ .bool = entry.bits & 1 != 0 },
        .uint8 => .{ .uint8 = @truncate(entry.bits) },
        .int8 => .{ .int8 = @bitCast(@as(u8, @truncate(entry.bits))) },
        .uint16 => .{ .uint16 = @truncate(entry.bits) },
        .int16 => .{ .int16 = @bitCast(@as(u16, @truncate(entry.bits))) },
        .uint32 => .{ .uint32 = @truncate(entry.bits) },
        .int32 => .{ .int32 = @bitCast(@as(u32, @truncate(entry.bits))) },
        .uint64 => .{ .uint64 = entry.bits },
        .int64 => .{ .int64 = @bitCast(entry.bits) },
        .float32 => .{ .float32 = @bitCast(@as(u32, @truncate(entry.bits))) },
        .float64 => .{ .float64 = @bitCast(entry.bits) },
    };
}

/// Test helper: the bytes the entries, the infos and the data section are written from, filled in
/// before the writer sees them and kept for the round trip to compare against. The writer borrows
/// the keys, the names and the array elements, and the parser hands back slices into the bytes the
/// writer built: the comparison is between the two, not between two copies of one formula.
fn prepare(item: *Fixture) void {
    for (0..item.shape.entries) |index| {
        assert(index < entries_max); // precondition: the shape's count stays inside the fixture
        const entry: *const EntryShape = &item.shape.entry[index];
        for (0..entry.key_length) |at| item.keys[index][at] = key_byte(index, at);
        for (0..entry.key_length) |at| {
            // Postcondition: a key is letters, so no key of any shape spells the one key `finish`
            // writes for itself, and two shapes' keys of the same length still differ byte by byte.
            assert(item.keys[index][at] >= 'a' and item.keys[index][at] <= 'z');
        }
        for (0..array_count_max) |element| {
            // No element of any value this shape writes is longer than the bound
            // `entry_bytes_widest` prices: that is what keeps the widest entry's price honest.
            assert(item.lengths[index][element] <= string_bytes_max);
        }
        if (entry.kind == .string) {
            item.lengths[index][0] = entry.length;
            for (0..entry.length) |at| item.elements[index][0][at] = element_byte(0, at);
            item.slices[index][0] = item.elements[index][0][0..entry.length];
        } else if (entry.kind == .array) {
            for (0..entry.length) |element| {
                // Every element of an array has its own length, and the lengths differ: an array of
                // four equal strings cannot show a lost or a misread length prefix.
                const length: u64 = element_length(entry.bits, element);
                item.lengths[index][element] = length;
                for (0..length) |at| {
                    item.elements[index][element][at] = element_byte(element, at);
                }
                item.slices[index][element] = item.elements[index][element][0..length];
            }
        }
        item.values[index] = value_from(entry, item, index);
    }
    for (0..item.shape.tensors) |index| {
        for (0..item.shape.tensor[index].name_length) |at| {
            item.names[index][at] = name_byte(index, at);
        }
        assert(item.shape.tensor[index].name_length >= 1); // `add_tensor` asserts a non-empty name
    }
    place_tensors(item); // the layout, and the data section is filled against it
    // Precondition of the fill below, and of every offset the round trip reads back.
    assert(item.total <= data_bytes_max);
    for (0..item.total) |at| item.data[at] = data_byte(at);
}

/// Test helper: one entry, written by this area's writer: its key, then its value of the kind the
/// shape chose.
fn write_entry(
    item: *const Fixture,
    builder: *gguf_builder.Builder,
    index: u64,
) gguf_builder.Error!void {
    assert(index < entries_max); // precondition: the fixture's arrays are indexed by it
    const key: []const u8 = item.keys[index][0..item.shape.entry[index].key_length];
    const value: gguf_metadata.Value = item.values[index];
    switch (value) {
        .string => |text| try builder.add_string(key, text),
        .array => |list| {
            assert(list.count <= array_count_max); // the drawn count stays inside the element array
            try builder.add_string_array(key, item.slices[index][0..list.count]);
        },
        .bool => |yes| try builder.add_bool(key, yes),
        .float32 => |number| try builder.add_f32(key, number),
        .float64 => |number| try builder.add_f64(key, number),
        inline else => |integer| try builder.add_int(key, @TypeOf(integer), integer),
    }
}

/// Test helper: the file `item`'s shape describes, built by this area's writer into `item.buffer`.
/// Each refusal is counted at the call that hit it, and the error is returned for `run_shape` to
/// judge: the writer's whole error set is `error.BufferFull`, so any other error that comes back is
/// a bug in the bounds of this file, and fails the test rather than being swallowed by it.
fn write_file(item: *Fixture) ![]const u8 {
    const declared: bool = item.shape.alignment != 0;
    assert(item.shape.entries + @intFromBool(declared) <= gguf_header.metadata_count_max);
    assert(item.shape.tensors <= gguf_header.tensor_count_max); // what `init` asserts, held earlier
    assert(shape_alignment(&item.shape) <= gguf_file.alignment_max); // the width of the u32 below
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(
        &item.buffer,
        item.shape.tensors,
        item.shape.entries + @intFromBool(declared),
    );
    if (declared) {
        const width: u32 = @intCast(shape_alignment(&item.shape));
        try builder.add_u32(gguf_file.key_general_alignment, width);
    }
    for (0..item.shape.entries) |index| try write_entry(item, &builder, index);
    for (0..item.shape.tensors) |index| {
        const tensor: *const TensorShape = &item.shape.tensor[index];
        var dimensions: [gguf_tensor_info.dimension_count_max]u64 = @splat(1);
        const per_block: u64 = gguf_tensor_type.block_elements(tensor.tensor_type);
        dimensions[0] = tensor.blocks *% per_block;
        dimensions[1] = tensor.row_factor;
        const name: []const u8 = item.names[index][0..tensor.name_length];
        try builder.add_tensor(
            name,
            dimensions[0..tensor.dimension_count],
            tensor.tensor_type,
            item.offsets[index],
        );
    }
    const width: u32 = @intCast(shape_alignment(&item.shape));
    return builder.finish(width, item.data[0..item.total]);
}

/// Test helper: a `u64` compared, and counted as compared: the counter moves inside the same
/// call as the comparison, so a caller that stops calling this one stops counting too.
fn compare_u64(counter: *u64, expected: u64, actual: u64) !void {
    counter.* += 1;
    try std.testing.expectEqual(expected, actual);
}

/// Test helper: two byte slices compared, and counted; the same rule as `compare_u64`.
fn compare_bytes(counter: *u64, expected: []const u8, actual: []const u8) !void {
    counter.* += 1;
    try std.testing.expectEqualSlices(u8, expected, actual);
}

/// Test helper: the bits of a scalar value, whatever width or signedness its type has, so that a
/// `f32` and a `u64` are each compared as the pattern the file holds. A NaN bit pattern round-trips
/// against bits, and never against `==`, which would say it differs from itself.
fn value_bits(value: anytype) u64 {
    const Value = @TypeOf(value);
    comptime {
        assert(@sizeOf(Value) <= 8); // every arm below returns the value's own bits, never wider
        assert(@typeInfo(Value) == .bool or @typeInfo(Value) == .int or @typeInfo(Value) == .float);
    }
    const info = @typeInfo(Value);
    switch (info) {
        .bool => return @intFromBool(value),
        .int => switch (info.int.bits) {
            64 => return @as(u64, @bitCast(value)),
            else => return @as(u64, @bitCast(@as(i64, value))), // a negative one keeps its bits
        },
        .float => switch (info.float.bits) {
            32 => return @as(u64, @intCast(@as(u32, @bitCast(value)))),
            64 => return @as(u64, @bitCast(value)),
            else => @compileError("value_bits reads a float of 32 or 64 bits"),
        },
        else => @compileError("value_bits reads an integer, a float or a bool"),
    }
}

/// Test helper: an array value: its element type, its count, the total length of its raw elements,
/// and then every element read back out of those bytes with a cursor of its own, the walk
/// `metadata.zig`'s doc comment tells a caller to do, and what pins the elements' order.
fn compare_array(
    item: *const Fixture,
    index: u64,
    entry: *const EntryShape,
    got: gguf_metadata.Array,
) !void {
    assert(index < entries_max); // precondition: the fixture's arrays are indexed by it
    assert(entry.length <= array_count_max); // and the element array by the count the shape drew
    const string_id: u32 = @backingInt(gguf_metadata.ValueType.string);
    try compare_u64(&counts.array_element_types, string_id, @backingInt(got.element_type));
    try compare_u64(&counts.array_counts, entry.length, got.count);
    var expected_bytes: u64 = 0;
    for (0..entry.length) |element| expected_bytes += 8 + item.lengths[index][element];
    try compare_u64(&counts.array_bytes, expected_bytes, got.bytes.len);
    var cursor: Cursor = .{ .bytes = got.bytes, .position = 0 };
    for (0..entry.length) |element| {
        // Each element was written for its own index, so a reordered or truncated array shows up as
        // the wrong bytes rather than as a total length that still adds up.
        const want: []const u8 = item.elements[index][element][0..item.lengths[index][element]];
        try compare_bytes(&counts.array_elements, want, try cursor.read_string());
    }
    try compare_u64(&counts.array_walks, got.bytes.len, cursor.position);
}

/// Test helper: one metadata value against the entry that was written for it. The kind is compared
/// first, and this stops there if it differs, so no payload is read out of the wrong variant of the
/// union the parser returned.
fn compare_value(
    item: *const Fixture,
    index: u64,
    entry: *const EntryShape,
    got: gguf_metadata.Entry,
) !void {
    assert(index < entries_max); // precondition: the fixture's arrays are indexed by it
    const drawn: []const u8 = @tagName(std.meta.activeTag(item.values[index]));
    // The fixture's own value has the kind the shape says: what the parser answers with is compared
    // against that value below, and this says the value came from the right arm in the first place.
    assert(std.mem.eql(u8, drawn, @tagName(entry.kind)));
    counts.entry_kinds[@backingInt(entry.kind)] += 1;
    const want_id: u32 = @backingInt(entry.kind);
    const got_id: u32 = @backingInt(std.meta.activeTag(got.value));
    try compare_u64(&counts.value_tags, want_id, got_id);
    switch (item.values[index]) {
        .string => {
            try compare_bytes(&counts.string_values, item.slices[index][0], got.value.string);
        },
        .array => try compare_array(item, index, entry, got.value.array),
        inline else => |want, tag| try compare_u64(
            &counts.scalar_values,
            value_bits(want),
            value_bits(@field(got.value, @tagName(tag))),
        ),
    }
}

/// Test helper: one tensor info: name, dimension count, every declared dimension, the slots past
/// the count that `tensor_info.parse` promises to hold at one, the type id, and the offset into the
/// data section that the writer was asked to give it.
fn compare_tensor(item: *const Fixture, index: u64, got: gguf_tensor_info.TensorInfo) !void {
    assert(index < tensors_max); // precondition: the fixture's arrays are indexed by it
    const tensor: *const TensorShape = &item.shape.tensor[index];
    assert(tensor.dimension_count <= gguf_tensor_info.dimension_count_max); // the loop below reads
    const name: []const u8 = item.names[index][0..tensor.name_length];
    try compare_bytes(&counts.tensor_names, name, got.name);
    try compare_u64(&counts.dimension_counts, tensor.dimension_count, got.dimension_count);
    counts.dimension_kinds[tensor.dimension_count - 1] += 1;
    var dimensions: [gguf_tensor_info.dimension_count_max]u64 = @splat(1);
    const per_block: u64 = gguf_tensor_type.block_elements(tensor.tensor_type);
    dimensions[0] = tensor.blocks *% per_block;
    dimensions[1] = tensor.row_factor;
    for (0..tensor.dimension_count) |at| {
        try compare_u64(&counts.dimension_values, dimensions[at], got.dimensions[at]);
    }
    const slots: u64 = gguf_tensor_info.dimension_count_max;
    for (tensor.dimension_count..slots) |at| {
        // The contract of `read_dimensions`: the slots the file did not carry hold one, not zero.
        try compare_u64(&counts.spare_dimensions, 1, got.dimensions[at]);
    }
    const want_id: u32 = @backingInt(tensor.tensor_type);
    counts.tensor_kinds[@backingInt(tensor.tensor_type)] += 1;
    try compare_u64(&counts.type_ids, want_id, @backingInt(got.tensor_type));
    try compare_u64(&counts.offsets, item.offsets[index], got.offset);
}

/// Test helper: the data section of a parsed file, tensor by tensor: the bytes `tensor_data`
/// answers with for one info are the bytes at that info's offset in the section written. A
/// wrong offset or a wrong length answers with bytes from somewhere else in the file, and that is
/// what this compares against.
fn compare_data(item: *const Fixture, file: *const gguf_file.File) !void {
    for (0..item.shape.tensors) |index| {
        assert(index < tensors_max); // precondition: the fixture's arrays are indexed by it
        const info: *const gguf_tensor_info.TensorInfo = &file.tensors[index];
        // The bytes this info points at lie inside the data section as this file laid it out.
        assert(item.offsets[index] + item.sizes[index] <= item.total);
        const bytes: []const u8 = try gguf_file.tensor_data(file, info);
        try compare_u64(&counts.data_lengths, item.sizes[index], bytes.len);
        for (bytes, 0..) |byte, at| {
            counts.data_bytes += 1;
            try std.testing.expectEqual(data_byte(item.offsets[index] +% at), byte);
        }
    }
}

/// Test helper: parse what the writer built and compare every field of it against the shape: the
/// two counts, the alignment and the start of the data section, then each entry, each tensor and
/// each byte of the data section. `file` borrows `written`, which borrows `item.buffer`, and all
/// three live in `run_shape`'s frame, which also holds the keys and names the parser borrows.
fn check_file(item: *const Fixture, written: []const u8) !void {
    const declared: bool = item.shape.alignment != 0;
    var file: gguf_file.File = try gguf_file.parse(std.testing.allocator, written);
    defer gguf_file.deinit(&file, std.testing.allocator);
    assert(written.len <= file_bytes_max); // precondition: it is a file this section's buffer holds
    counts.parsed += 1;
    const entries: u64 = item.shape.entries + @intFromBool(declared);
    assert(file.entries.len <= entries_max + 1); // postcondition: parse read no more than it wrote
    assert(file.tensors.len <= tensors_max);
    try compare_u64(&counts.entry_counts, entries, file.entries.len);
    try compare_u64(&counts.tensor_counts, item.shape.tensors, file.tensors.len);
    try compare_u64(&counts.alignments, shape_alignment(&item.shape), file.alignment);
    // The writer's own length, less the data section it was handed, is where that section begins;
    // `parse` works it out the other way round, from the end of the last tensor info.
    const start: u64 = @as(u64, written.len) - item.total;
    try compare_u64(&counts.data_starts, start, file.data_start);
    // The bytes the parser reports are the whole file the writer returned, not a prefix of it: the
    // lengths of the two are what a `File` that stopped short would differ in.
    try compare_u64(&counts.file_lengths, written.len, file.bytes.len);
    var declared_entries: []gguf_metadata.Entry = file.entries;
    if (declared) {
        // The first entry is the one this shape asked the writer to add: the parser's own key, and
        // the width it resolved the file's alignment from. The shape's own entries follow it.
        const declared_entry: *const gguf_metadata.Entry = &file.entries[0];
        try compare_bytes(
            &counts.alignment_keys,
            gguf_file.key_general_alignment,
            declared_entry.key,
        );
        const want_id: u32 = @backingInt(gguf_metadata.ValueType.uint32);
        const got_tag: u32 = @backingInt(std.meta.activeTag(declared_entry.value));
        try compare_u64(&counts.value_tags, want_id, got_tag);
        const got_alignment: u64 = declared_entry.value.uint32;
        try compare_u64(&counts.alignment_values, shape_alignment(&item.shape), got_alignment);
        declared_entries = file.entries[1..];
    }
    for (declared_entries, 0..) |got, index| {
        // One entry: its key, then its value. Two entries' keys differ, so a parser that hands back
        // the wrong one is caught by the key and not only by the value.
        const entry: *const EntryShape = &item.shape.entry[index];
        try compare_bytes(&counts.keys, item.keys[index][0..entry.key_length], got.key);
        try compare_value(item, index, entry, got);
    }
    for (file.tensors, 0..) |info, index| try compare_tensor(item, index, info);
    try compare_data(item, &file);
}

/// Test helper: what one shape ended as: the writer finished a file, or the writer refused it.
const Outcome = enum { written, refused };

/// Test helper: the shape kinds one written file reached, counted. A fuzz run that never got as far
/// as a file with two tensors, a hole between them, or an alignment entry shows up as a zero in the
/// `expect`s at the end of the test rather than as a green run that never built one.
fn count_kinds(item: *const Fixture) void {
    assert(item.total <= data_bytes_max); // the layout this counts over is inside the data array
    if (item.shape.entries == 0 and item.shape.tensors == 0) counts.empty_files += 1;
    if (item.shape.tensors == 1) counts.single += 1;
    if (item.shape.tensors > 1) counts.several += 1;
    if (item.shape.alignment == 0) counts.default_alignments += 1;
    if (item.shape.alignment == 1) counts.narrow_alignments += 1;
    if (item.shape.alignment == gguf_file.alignment_max) counts.wide_alignments += 1;
    if (item.shape.alignment != 0) counts.declared_alignments += 1;
    if (item.total % gguf_file.alignment_default != 0) counts.padded += 1;
    var index: u64 = 1;
    while (index < item.shape.tensors) : (index += 1) {
        const previous_end: u64 = item.offsets[index - 1] + item.sizes[index - 1];
        assert(previous_end <= data_bytes_max); // the layout's end stays inside the data array
        if (item.offsets[index] > previous_end) counts.gaps += 1;
        if (item.offsets[index] < previous_end) counts.overlaps += 1;
    }
    for (0..item.shape.entries) |entry_index| {
        const entry: *const EntryShape = &item.shape.entry[entry_index];
        if (entry.key_length == 0) counts.empty_keys += 1;
        if (entry.kind == .string and entry.length == 0) counts.empty_strings += 1;
        if (entry.kind == .array and entry.length == 0) counts.empty_arrays += 1;
    }
}

/// Test helper: one shape, end to end: build it with this area's writer, and when the writer
/// finished a file, parse those bytes and compare every field of them. A shape the buffer cannot
/// hold must be refused with `error.BufferFull`; any other error, and any assertion, is a bug, in
/// the parser if it comes from `parse` and in the bounds of this file if it comes from the writer.
fn run_shape(shape: *const Shape) !Outcome {
    var item: Fixture = .{};
    item.shape = shape.*;
    prepare(&item);
    const written: []const u8 = write_file(&item) catch |err| {
        if (err != error.BufferFull) return err; // any other error is a bug in the bounds above
        counts.refused += 1; // the writer's only answer to a shape its buffer cannot hold
        return .refused;
    };
    counts.built += 1;
    assert(written.len >= item.total); // postcondition: the data section is inside the file
    assert(written.len >= gguf_header.header_size_bytes); // and so is the header it begins with
    count_kinds(&item);
    try check_file(&item, written);
    return .written;
}

/// Test helper: one shape of the sweep, with whether this file promises the writer refuses it. The
/// promise is checked: a shape promised to fit must parse and round-trip, and one promised to be
/// refused must be refused. If `Builder` ever stops refusing a file that does not fit, or starts
/// refusing one that does, the row that promises the other outcome is what says so.
fn expect_shape(shape: *const Shape, refused: bool) !void {
    assert(shape.entries + @intFromBool(shape.alignment != 0) <= gguf_header.metadata_count_max);
    assert(shape.tensors <= gguf_header.tensor_count_max); // the two counts a row hands to `init`
    assert(shape.alignment == 0 or std.math.isPowerOfTwo(shape.alignment)); // what `add_u32` needs
    const outcome: Outcome = try run_shape(shape);
    if (refused) {
        try std.testing.expectEqual(Outcome.refused, outcome);
        return;
    }
    try std.testing.expectEqual(Outcome.written, outcome);
}

/// Test helper: the shape set every run of this test walks once, before any generated input. A
/// generated input covers whatever it happens to cover, and this set is what pins each shape kind
/// to a comparison at all: every value type at its widest length and at zero length, every tensor
/// type at one block and at the widest row, every dimension count, every power of two the file's
/// alignment may take and no alignment entry at all, and both count bounds at once, which is the
/// shape the buffer cannot hold. Each row states the outcome this file promises for it.
fn run_sweep() !void {
    var shape: Shape = .{};
    try expect_shape(&shape, false); // the empty file: a header, and nothing else to read back
    try sweep_shapes();
    try sweep_bounds();
}

/// Test helper: the rows that vary a file's contents: each of the thirteen value kinds alone, at
/// its widest length and empty, then every kind at once with an empty key each; then each tensor
/// kind at one block and at the widest row, and dimension counts one to four over two tensors of
/// twelve bytes each, which is the pair with a hole between them; then every power of two the
/// file's alignment may take, each with two tensors whose ends fall between those boundaries.
fn sweep_shapes() !void {
    var shape: Shape = .{};
    for (std.enums.values(gguf_metadata.ValueType)) |kind| {
        shape = .{}; // each kind on its own, at the widest length that kind has
        shape.entries = 1;
        shape.entry[0].kind = kind;
        shape.entry[0].key_length = key_bytes_max;
        shape.entry[0].length = if (kind == .array) array_count_max else string_bytes_max;
        shape.entry[0].bits = 0x0123_4567_89ab_cdef;
        try expect_shape(&shape, false);
        shape.entry[0].length = 0; // and again empty: an empty string, or an empty array
        try expect_shape(&shape, false);
    }
    shape = .{}; // every entry at once, each with an empty key, the kinds cycling
    shape.entries = entries_max;
    for (&shape.entry, 0..) |*entry, index| {
        entry.kind = value_kinds[@intCast(index % value_kind_count)];
        entry.length = array_count_max;
        entry.bits = 0xff00_ff00_ff00_ff01;
    }
    try expect_shape(&shape, false);
    // The tensor rows follow the entry rows, and each row starts from an empty shape.
    shape = .{};
    for (std.enums.values(gguf_tensor_type.TensorType)) |kind| {
        shape = .{}; // each tensor type on its own, at one block and at the widest row
        shape.tensors = 1;
        shape.tensor[0].tensor_type = kind;
        try expect_shape(&shape, false);
        shape.tensor[0].blocks = blocks_per_tensor_max;
        shape.tensor[0].dimension_count = gguf_tensor_info.dimension_count_max;
        shape.tensor[0].row_factor = row_factor_max;
        try expect_shape(&shape, false);
    }
    shape = .{}; // dimension counts 1 to 4, two tensors of twelve bytes each: hole and gap
    shape.tensors = 2;
    for (0..gguf_tensor_info.dimension_count_max) |at| {
        shape.tensor[at].dimension_count = at + 1;
        shape.tensor[at].blocks = 3;
        try expect_shape(&shape, false);
    }
    for (0..@intCast(alignment_shift_max + 1)) |shift| { // every power of two, and none at all
        shape = .{};
        shape.alignment = @as(u64, 1) << @intCast(shift);
        shape.tensors = 2;
        shape.tensor[0].blocks = 3;
        shape.tensor[1].blocks = 5;
        try expect_shape(&shape, false);
    }
}

/// Test helper: the rows at the count bounds, where the buffer runs out: the widest entry stream
/// alone fits, the widest infos alone fit, the two together do not, and `infos_at_data_bound` is
/// last number of widest infos that still leaves room for their bytes. Units: entries, tensors.
fn sweep_bounds() !void {
    var shape: Shape = .{};
    shape = .{}; // widest entries and widest infos at once: the buffer cannot hold both
    shape.entries = entries_max;
    shape.tensors = tensors_max;
    for (&shape.entry) |*entry| {
        entry.kind = .array;
        entry.key_length = key_bytes_max;
        entry.length = array_count_max;
        entry.bits = std.math.maxInt(u64); // every element at `string_bytes_max`: entry is widest
    }
    for (&shape.tensor) |*tensor| {
        tensor.name_length = name_bytes_max;
        tensor.blocks = blocks_per_tensor_max;
        tensor.row_factor = row_factor_max;
        tensor.dimension_count = gguf_tensor_info.dimension_count_max;
        tensor.tensor_type = widest_type;
    }
    try expect_shape(&shape, true);
    shape = .{}; // infos at their bound, each widest, of the widest type: these fit, data too
    shape.tensors = tensors_max;
    for (&shape.tensor) |*tensor| {
        tensor.name_length = name_bytes_max;
        tensor.blocks = blocks_per_tensor_max;
        tensor.row_factor = row_factor_max;
        tensor.dimension_count = gguf_tensor_info.dimension_count_max;
        tensor.tensor_type = widest_type;
    }
    try expect_shape(&shape, false);
    shape = .{}; // widest entries, then as many widest infos as still fit: the data is refused
    shape.entries = entries_max;
    shape.tensors = infos_at_data_bound;
    for (&shape.entry) |*entry| {
        entry.kind = .array;
        entry.key_length = key_bytes_max;
        entry.length = array_count_max;
        entry.bits = std.math.maxInt(u64); // every element at `string_bytes_max`: entry is widest
    }
    for (0..infos_at_data_bound) |index| {
        shape.tensor[index].name_length = name_bytes_max;
        shape.tensor[index].blocks = blocks_per_tensor_max;
        shape.tensor[index].row_factor = row_factor_max;
        shape.tensor[index].dimension_count = gguf_tensor_info.dimension_count_max;
        shape.tensor[index].tensor_type = widest_type;
    }
    try expect_shape(&shape, true);
    shape = .{}; // entries at their bound, each the widest: the widest entry stream alone does fit
    shape.entries = entries_max;
    for (&shape.entry) |*entry| {
        entry.kind = .array;
        entry.key_length = key_bytes_max;
        entry.length = array_count_max;
        entry.bits = std.math.maxInt(u64); // every element at `string_bytes_max`: entry is widest
    }
    try expect_shape(&shape, false); // the widest entry stream alone: it fits
}

/// Test helper: one fuzzed shape, drawn from one input of `shape_input_bytes_max` bytes. The input
/// is words, not bytes of a file: this test asks what happens to a file of this shape, and the
/// answer is either a file that reads back field for field or a refusal.
fn fuzz_writer_shape(_: void, smith: *std.testing.Smith) !void {
    // A short input leaves the words past what Smith filled at zero, so it draws the empty file.
    var raw: [shape_input_bytes_max]u8 = @splat(0);
    _ = smith.sliceWithHash(&raw, 0); // Smith fills a prefix of it and returns that length
    var shape: Shape = .{};
    draw_shape(&raw, &shape);
    assert(shape.entries + @intFromBool(shape.alignment != 0) <= gguf_header.metadata_count_max);
    _ = try run_shape(&shape);
}

/// Test helper: one word of the corpus entry, little-endian. A function, not a `for`, because
/// `@embedFile` of a `const` array built by a block cannot see a local variable.
fn corpus_word(value: u64) [8]u8 {
    var bytes: [8]u8 = @splat(0);
    std.mem.writeInt(u64, &bytes, value, .little);
    // Little-endian, the order `Smith` reads a payload length in: the low byte comes first and the
    // high byte last, which is the claim the corpus's own length prefix depends on.
    assert(bytes[0] == @as(u8, @truncate(value)));
    assert(bytes[7] == @as(u8, @truncate(value >> 56)));
    return bytes;
}

/// Test helper: the shape of the corpus entry: a `ShapeEntry`'s own payload. One entry of every
/// value kind in turn, six tensors, and an alignment entry, all of it small enough to fit the
/// buffer: the shape the writer accepts and the parser reads back whole. Units: bytes, words.
const ShapeEntry = struct {
    entries: u64, // metadata entries, beside the alignment entry this entry always declares
    tensors: u64, // tensor infos
    alignment: u64, // the `general.alignment` value this entry declares
    entry: [entries_max]EntryShape = @splat(EntryShape{}),
    tensor: [tensors_max]TensorShape = @splat(TensorShape{}),
};

/// Test helper: the bytes of one corpus shape, as the words `draw_shape` reads: the three header
/// words, then four per entry and five per tensor. A corpus entry of this test reaches the code
/// before the fuzzer generates a single input, and it is shaped for `Smith`, which reads a
/// little-endian `u32` payload length from an entry's first four bytes and hands out what follows.
fn shape_entry_bytes(shape: *const ShapeEntry) [shape_input_bytes_max]u8 {
    var raw: [shape_input_bytes_max]u8 = @splat(0);
    var at: u64 = 0; // the word being written
    inline for (.{ shape.entries, shape.tensors, shape.alignment }) |field| {
        raw[@intCast(at * 8)..][0..8].* = corpus_word(field);
        at += 1;
    }
    for (0..shape.entries) |index| {
        assert(at + 4 <= shape_words); // the four words of this entry are inside the payload
        const entry: *const EntryShape = &shape.entry[index];
        const fields = .{ entry.key_length, @backingInt(entry.kind), entry.length, entry.bits };
        inline for (fields) |field| {
            raw[@intCast(at * 8)..][0..8].* = corpus_word(field);
            at += 1;
        }
    }
    for (0..shape.tensors) |index| {
        assert(at + 5 <= shape_words); // and the five words of this tensor info are inside it too
        const tensor: *const TensorShape = &shape.tensor[index];
        const fields = .{
            tensor.name_length,
            tensor.blocks,
            tensor.row_factor,
            tensor.dimension_count,
            @backingInt(tensor.tensor_type),
        };
        inline for (fields) |field| {
            raw[@intCast(at * 8)..][0..8].* = corpus_word(field);
            at += 1;
        }
    }
    // Postcondition: what this writes is a payload the fuzz step itself would accept.
    assert(at <= shape_words);
    return raw;
}

/// Test helper: a corpus entry of this test: the four-byte little-endian payload length that
/// `Smith` reads first, then the shape's words, and the length of the whole entry.
const ShapeCorpus = struct {
    bytes: [4 + shape_input_bytes_max]u8 = @splat(0), // prefix, then the payload
    len: u64 = 4 + shape_input_bytes_max, // prefix and payload together, in bytes
};

/// Test helper: the corpus entry, one shape: `Smith` takes the payload length from the entry's
/// first four bytes and hands out what follows, so the entry carries that prefix.
const shape_corpus: ShapeCorpus = corpus_entry: {
    var shape: ShapeEntry = .{ .entries = 13, .tensors = 6, .alignment = 256 };
    for (0..shape.entries) |index| {
        const kinds: []const gguf_metadata.ValueType = std.enums.values(gguf_metadata.ValueType);
        shape.entry[index].kind = kinds[index];
        shape.entry[index].key_length = 4 + index;
        shape.entry[index].length = if (shape.entry[index].kind == .array) 3 else 7 + index;
        shape.entry[index].bits = 0x3f80_0000_0000_0001 +% @as(u64, index) *% 0x9e37_79b9_7f4a_7c15;
    }
    for (0..shape.tensors) |index| {
        shape.tensor[index].name_length = 3 + index;
        shape.tensor[index].blocks = 1 + index;
        shape.tensor[index].row_factor = 1 + (index % 3);
        shape.tensor[index].dimension_count = 1 + (index % gguf_tensor_info.dimension_count_max);
        shape.tensor[index].tensor_type = tensor_types[index];
    }
    const words: [shape_input_bytes_max]u8 = shape_entry_bytes(&shape);
    var entry: ShapeCorpus = .{};
    std.mem.writeInt(u32, entry.bytes[0..4], shape_input_bytes_max, .little);
    @memcpy(entry.bytes[4..entry.len], &words);
    break :corpus_entry entry;
};

comptime {
    // The corpus entry says its own length, and that length is what `draw_shape` reads whole: a
    // payload of any other size would hand the shape's words to the fuzzer cut short or overrun.
    assert(std.mem.readInt(u32, shape_corpus.bytes[0..4], .little) == shape_input_bytes_max);
    // Its counts are inside the bounds every drawn shape is checked against, so replaying it cannot
    // be a shape the writer refuses: it is the one shape this test promises round-trips in full.
    assert(std.mem.readInt(u64, shape_corpus.bytes[4..12], .little) <= entries_max);
    assert(std.mem.readInt(u64, shape_corpus.bytes[12..20], .little) <= tensors_max);
    // The replayed entry is 13 entries, which is one of each value kind: every `entry_kinds` slot
    // this test asserts on gets a hit from an input of fixed bytes, before the fuzzer runs at all.
    assert(std.mem.readInt(u64, shape_corpus.bytes[4..12], .little) == value_kind_count);
}

/// Test helper: a counter that this test promises one shape kind moved. A zero says either that no
/// input ever built that shape or that the comparison the counter lives in is gone, and the label
/// says which counter it was: a bare `expect` failure names neither.
fn expect_counted(total: u64, comptime label: []const u8) !void {
    if (total != 0) return; // the counter moved: this shape kind was compared at least once
    std.debug.print("{s}: never compared\n", .{label}); // the label says which comparison is gone
    return error.CounterNeverMoved;
}

// Fuzzes the shape of a file: `builder.zig` builds it, `file.zig`'s `parse` has to read every field
// of it back, and a shape the buffer cannot hold has to come back as `error.BufferFull`.
test "fuzz the GGUF writer through the parser" {
    // The shape set is walked first, and its counters are the ones asserted below: they promise
    // this test compares each shape kind at all, whatever the fuzzer then reaches. The corpus
    // entry is what reaches each of the thirteen value kinds.
    try run_sweep();
    const input: []const u8 = shape_corpus.bytes[0..shape_corpus.len];
    _ = try std.testing.fuzz({}, fuzz_writer_shape, .{ .corpus = &.{input} });
    // The two halves of the writer's answer, and each of the four calls that can refuse a file.
    try expect_counted(counts.built, "built");
    try expect_counted(counts.parsed, "parsed");
    try expect_counted(counts.refused, "refused");
    // Every value kind, at least one of each: an entry of that type, its tag read back, and its
    // payload compared by the rules of that kind.
    inline for (std.enums.values(gguf_metadata.ValueType)) |kind| {
        try expect_counted(counts.entry_kinds[@backingInt(kind)], "value kind " ++ @tagName(kind));
    }
    try expect_counted(counts.value_tags, "value tags");
    try expect_counted(counts.scalar_values, "scalar values");
    try expect_counted(counts.string_values, "string values");
    try expect_counted(counts.array_element_types, "array element types");
    try expect_counted(counts.array_bytes, "array bytes");
    try expect_counted(counts.array_elements, "array elements");
    try expect_counted(counts.array_walks, "array walks");
    try expect_counted(counts.array_counts, "array counts");
    try expect_counted(counts.keys, "keys");
    try expect_counted(counts.empty_strings, "empty strings");
    try expect_counted(counts.empty_arrays, "empty arrays");
    try expect_counted(counts.empty_keys, "empty keys");
    // Every tensor type, and each dimension count, each compared against the shape that asked for
    // it: name, dimensions, the slots past the count, type id and offset.
    inline for (std.enums.values(gguf_tensor_type.TensorType)) |kind| {
        const label: []const u8 = "tensor type " ++ @tagName(kind);
        try expect_counted(counts.tensor_kinds[@backingInt(kind)], label);
    }
    inline for (0..gguf_tensor_info.dimension_count_max) |at| {
        const line: []const u8 = std.fmt.comptimePrint("dimension count {d}", .{at + 1});
        try expect_counted(counts.dimension_kinds[at], line);
    }
    try expect_counted(counts.dimension_counts, "dimension counts");
    try expect_counted(counts.dimension_values, "dimension values");
    try expect_counted(counts.spare_dimensions, "spare dimensions");
    try expect_counted(counts.tensor_names, "tensor names");
    try expect_counted(counts.offsets, "offsets");
    try expect_counted(counts.data_lengths, "data lengths");
    try expect_counted(counts.data_bytes, "data bytes");
    // The file-level fields a shape chooses: the counts, the alignment it declared or left out, and
    // where the data section begins.
    try expect_counted(counts.entry_counts, "entry counts");
    try expect_counted(counts.tensor_counts, "tensor counts");
    try expect_counted(counts.alignments, "alignments");
    try expect_counted(counts.alignment_keys, "alignment key");
    try expect_counted(counts.alignment_values, "alignment value");
    try expect_counted(counts.data_starts, "data starts");
    try expect_counted(counts.file_lengths, "file lengths");
    try expect_counted(counts.empty_files, "empty files");
    try expect_counted(counts.single, "single");
    try expect_counted(counts.several, "several");
    try expect_counted(counts.gaps, "gaps");
    try expect_counted(counts.overlaps, "overlaps");
    try expect_counted(counts.padded, "padded");
    try expect_counted(counts.default_alignments, "default alignments");
    try expect_counted(counts.declared_alignments, "declared alignments");
    try expect_counted(counts.narrow_alignments, "narrow alignments");
    try expect_counted(counts.wide_alignments, "wide alignments");
}
```
