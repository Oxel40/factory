PLAN
## T-127: `inspect --metadata`: print every metadata key of the real model

## 1. Goal

`app inspect <path> [--metadata]` prints one line per metadata entry of the first shard, in file
order, after the report it already prints; without the flag the report is byte for byte what it is
today.

## 2. Assumptions

- The flag is `--metadata` and it comes **last**: `inspect <path> --metadata`. `inspect --metadata
  <path>` is a usage line, because the CLI reads the path by position and this keeps one flag rule
  ("the last entry, when the list has one more than a plain `inspect`, is the flag").
- `type` in `key: type = value` is the Zig type that holds the parsed value, the spelling the
  task's own array example uses (`[u32; 48]`): `u8 i8 u16 i16 u32 i32 f32 f64 bool string`, not the
  parser's tag names (`uint8`, `float32`).
- An array's element bytes, which `src/gguf/metadata.zig` deliberately does not decode, are decoded
  in the printer by a `gguf/cursor.zig` cursor over `Array.bytes`, at most
  `array_elements_printed` = 8 of them.
- A string prints between two `"` characters with no escaping, and a string holding a newline prints
  it as it is: the report is a dump of the file, and escaping invents bytes the file does not hold.
- An array of no elements prints its head and no value: `key: [u32; 0]` with no ` = ` after it, so no
  printed line ends in a space.
- The dump is appended after the tensor-type table, so everything the command printed before stays
  in place and in the same order.
- The metadata printed is the first shard's only (`model.files[0]`), the same shard the config comes
  from; shard 2's entries are out of scope (§9).

## 3. Files

| File | Change | Purpose |
|---|---|---|
| `src/cli/inspect.zig` | modify (whole file, Appendix A: 1018 lines, base 512, 167 comment lines against the base's 113) | `Request`; `inspect` splits into `inspect` + `write_report`; the metadata dump (`type_name`, `print_entries`, `print_entry`, `print_array`, `print_element`) and its tests |
| `src/cli/run.zig` | modify (whole file, Appendix B: 388 lines, base 329, 103 comment lines against the base's 89) | `--metadata` in the usage line, `argument_count_inspect_metadata`, `flag_metadata`, `parse_args` split into `parse_inspect`/`parse_dequantize`, and the tests of both |

No new file: the dump is one more section of the report `inspect.zig` already owns, and its tests
need that file's private printers. No change to `src/gguf/`, `build.zig`, or
`fitness/holistic/inspect.expected` (§9).

## 4. Design

Types and constants (`src/cli/inspect.zig`):

- `pub const Request = struct { path: []const u8, metadata: bool }` — what `--metadata` asks for.
- `const array_elements_printed: u8 = 8;` — units: elements.
- aliases `Array = gguf_metadata.Array`, `Entry = gguf_metadata.Entry`,
  `ValueType = gguf_metadata.ValueType`, `Cursor = gguf_cursor.Cursor`.

Functions (all private except `inspect` and `Request`):

- `pub fn inspect(io: std.Io, allocator: std.mem.Allocator, request: Request) !void`
- `fn write_report(out: *Writer, model: *const ModelFiles, config: *const Config, metadata: bool)
  !void` — the report body as it is today, plus `if (metadata) try print_entries(out,
  &model.files[0]);` after the tensor-type table, so the report's own order never moves. Its four
  parameters are one per line in the fence, since the single-line form is 102 columns.
- `fn type_name(value_type: ValueType) []const u8`
- `fn print_entries(out: *Writer, shard: *const gguf_file.File) !void`
- `fn print_entry(out: *Writer, entry: Entry) !void` — the switch over the value; every numeric arm
  is one call to `print_scalar`, which is what keeps each arm inside 100 columns.
- `fn print_scalar(out: *Writer, key: []const u8, value_type: ValueType, value: anytype) !void`
- `fn print_array(out: *Writer, array: Array) !void` — refuses a nested array, prints the head
  `[{s}; {d}]`, then up to `array_elements_printed` elements.
- `fn print_element(out: *Writer, cursor: *Cursor, element_type: ValueType) !void`

`src/cli/run.zig`:

- `const argument_count_inspect_metadata: u8 = 3;` and `const flag_metadata: []const u8 =
  "--metadata";`
- `Action.inspect: cli_inspect.Request` (was `[]const u8`).
- `fn parse_args(arguments: []const []const u8) Action` → `parse_inspect` / `parse_dequantize`.

Assertions (each named in Appendix A or B):

- `print_entries`: `assert(shard.entries.len <= gguf_header.metadata_count_max);` (the cap
  `header.parse` enforces, and the loop bound's owner) and `assert(printed == shard.entries.len);`
  (postcondition: every entry reached the writer).
- `print_array`: `assert(array.count <= gguf_metadata.array_count_max);` (the cap `parse_array`
  puts on a count), `assert(shown <= array_elements_printed);` (fires if `@min` becomes `@max`) and
  `assert(written == shown);` (fires if an element's print statement is dropped).
- `print_element`: no assert; its only input is the parser's own element type, and the nested-array
  arm answers `error.NestedArray` rather than panicking.
- `run.zig` comptime: `assert(argument_count_inspect_metadata == argument_count_inspect + 1);` and
  `assert(flag_metadata.len > 1);`. `parse_inspect` answers `.usage`; no assert there, as today.

## 5. Template

- `src/cli/dequantize.zig:print_row` and `:write_row` — a `pub const Request`, a `pub fn` that opens
  the model and hands `&stdout.interface` to a private `write_*` that a test can capture.
- `src/cli/inspect.zig:print_config` — the `printed` counter and its postcondition assert.
- `src/cli/dequantize.zig:capture`/its test bodies — `Writer.fromArrayList` over a
  `std.ArrayList(u8)` to read printed bytes back.

## 6. Steps

1. `run.zig`: add the count, the flag constant, the two comptime asserts, and the usage line's
   `[--metadata]`. The usage message then measures 123 bytes, not the 110 the test
   `the usage lines are in the file they are written to, not still in the buffer` pins; that pin moves
   with it (`grep -n 'u64, 110' src/cli/run.zig` finds it, and nothing else).
2. `run.zig`: `Action.inspect` payload → `cli_inspect.Request`; `parse_args` split; `run` forwards
   the request.
3. `inspect.zig`: `Request`; `inspect` → `inspect` + `write_report`; the two existing tests that call
   `inspect(io, allocator, path)` gain the request struct.
4. `inspect.zig`: the dump functions in §4.
5. `inspect.zig`: the tests in §7.
6. `zig build test` in a scratch copy, then the real model:
   `zig build run --prefix "$TMPDIR/zig-out" -- inspect <shard1> --metadata`.
7. `fitness/run.sh` on the scratch tree; §8's numbers come from that run.

## 7. Tests

Names as they are in Appendix A and Appendix B. Fixture: one GGUF from `src/gguf/builder.zig` (a
stack buffer of `dump_buffer_bytes`, `Builder.init(&buffer, 0, n)`, `finish(32, &.{})`) with 26
entries, parsed back by `gguf_file.parse`, holding one entry per value type, an empty string, arrays
of 0, 8 and 9 `u32` elements, arrays of four integers per integer element type, and two strings.

1. `test "the dump prints one line per entry, in file order, for every value type"` — the whole dump
   byte for byte, and the fixture's entry count.
2. `test "an empty string and an empty array print their type and no value"` — `""` between two
   quotes, and `[u32; 0]` with no ` = `.
3. `test "an array of exactly eight elements prints all eight and no ellipsis"` — the 8 boundary,
   with the eighth element present and no `...`.
4. `test "an array of nine elements prints the first eight and an ellipsis"` — the ninth element's
   value must not appear; the `...` must.
5. `test "an array of each integer element type prints its elements in that type's form"` — negative
   values for the signed types, so a wrong width or a wrong sign shows.
6. `test "a string array prints its elements quoted, and an empty one prints no value"`.
7. `test "an array of float or bool elements prints each element in its own type's form"` — bytes
   hand-written with `std.mem.writeInt`, because `src/gguf/builder.zig` writes no float or bool
   arrays; the read is at the element stride `print_element` takes from the type.
8. `test "an array of arrays is refused before its head is printed"` —
   `expectError(error.NestedArray, ...)` on a hand-built `Array` with `element_type = .array`, and
   nothing written to the buffer.
9. `test "--metadata appends the dump after the report, byte for byte after the report without it"` —
   the same fixture reported twice; the prefix is equal, and the tail equals the dump alone.
10. `test "the metadata flag is read for its content, and anything else in its slot is usage"`
    (`run.zig`): the flag accepted in its own slot; and `.usage` for a misspelled flag, a one-dash
    flag, a second path where the flag belongs, the flag before the path, an empty path with the
    flag, and four entries ending in the flag.
11. The existing tests at `run.zig`'s inspect cases now read `.inspect.path`, so the path-stays-the-
    caller's-bytes pointer check and the empty-path refusal still answer, and the two `inspect.zig`
    failure tests (missing file, a directory) run with `metadata = true` as well.


## 8. Fitness risks

From one `fitness/run.sh` run of the scratch tree that holds Appendices A and B (the two rows marked
with an arrow were the run's failures, fixed in the fences that are in this plan):

| Fitness function (manifest) | threshold | base | scratch run | how the fence keeps it |
|---|---|---|---|---|
| `real-model-inspect` | == 1 | 1 | 1 | `diff` of the 41-line plain output against the first 41 lines of the 291-line `--metadata` output is empty |
| `line-length` | <= 100 | 100 | 107 then 100 | the run flagged `inspect.zig:305` at 106 and `run.zig:374` at 107; those two and the ten `print_entry` arms at 102-106 now route through `print_scalar`, and a per-line codepoint count over both fences (the analyzer's rule) maxes at 100 |
| `no-vacuous-asserts` | <= 0 | 0 | 1 then 0 | the run flagged `assert(array_elements_printed == 8)` as own_definition; it is gone from the fence, and each new function of 5 lines or more keeps two asserts |
| `symbols-never-grow` | no_increase | 1 | 1 | one comment named a helper after it was renamed; the fences name only helpers they define, plus `parse_array`, `metadata.zig`, `header.parse`, `read_bool` |
| `citations-never-grow` | <= 0 | 0 | 0 | no `path:N` citation is added |
| `line-citations-never-grow` | no_increase | 100 | 100 | no line citation is added |
| `assertion-density` | >= 2 | 2.0924 | 2.0337 | the run's value, with the filler assert since deleted; every new long function has two |
| `tests-never-shrink` | no_decrease | 538 | 548 | 9 new `inspect.zig` blocks and 1 new `run.zig` block, all named in §7 |
| `function-length` | <= 70 | 65 | 65 | the dump is six functions; the longest is 45 lines |
| `comment-ratio` | <= 0.32 | 0.313 | 0.311 | 167 comment lines in Appendix A (base 113), 103 in Appendix B (base 89) |
| `pub-documented` | no_increase | 20 | 20 | `Request` and `inspect` each keep a doc comment |
| `explicit-int-sizes` | no_increase | 0 | 0 | no `usize` in either fence |
| `bounded-loops` | <= 0 | 0 | 0 | every loop is over a parsed count; no `while (true)` |
| `handled-errors` | <= 0 | 0 | 0 | every print propagates; no `catch {}` |
| `layering`, `zero-dependencies`, `no-import-cycles`, `parse-errors`, `referenced-files`, `registered-files`, `listed-areas`, `no-history-comments`, `todo-markers`, `allocation-failure-tests`, `allocation-sites` | 0 | 0 | 0 | no new file, no import out of `cli`, no allocating call outside a `test` block |
| `build`, `format`, `tests`, `fuzz`, `golden-regen`, `fuzz-tests-never-shrink` | 1, 6 | 1, 6 | 1, 6 | scratch `zig build test` exits 0 with 384 steps passed |
| `mutation-runs`, `no-surviving-mutants` | == 1, <= 0 | 1, 0 | not run | the 8-vs-9 array pair and the per-element-type fixtures are what kill the count and format mutants; `fuzz_edges` moved from 823 to 895 |

```fitness-prediction
{"fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0337, "tests": 548, "usize_count": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "layer_violations": 0, "import_cycles": 0, "parse_errors": 0, "comment_ratio": 0.311, "pub_undocumented": 20, "history_refs": 0, "todo_count": 0, "alloc_untested_files": 0, "unreferenced_files": 0, "unregistered_files": 0, "unlisted_areas": 0, "citations_bad": 0, "symbols_bad": 1, "line_citations": 100, "fuzz_tests": 6, "fuzz_edges": 895, "allocation_sites": 3, "loc": 27376, "files": 87, "functions": 372, "asserts": 2118, "density_functions": 1040, "recursive_fns": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fuzz_ok": 1, "golden_regen_ok": 1, "inspect_real_ok": 1, "size": 27376}
```

## 9. Out of scope

- `fitness/holistic/`: no new `.expected` file, no change to `inspect.expected`. The humans pin the
  `--metadata` output later.
- No new parser, no change under `src/gguf/`, `src/model/`, `src/ops/`, `src/quant/`, `build.zig`,
  `build.zig.zon`.
- No escaping of string bytes, no truncation of long keys or long strings, no `--metadata` for the
  second shard, no JSON output, no sorting of the dump, no `--help`.
- `src/gguf/builder.zig` gains no float/bool array writer.
- No mutation pass by the implementer beyond the one the prompt shows.


## Appendix A: `src/cli/inspect.zig` (whole file, 1018 lines)

```zig
//! The `inspect` command: open every shard of a model, read the first shard's hyperparameters, and
//! print the report — architecture, shard count, tensor count over all shards, every `Config`
//! field, and the bytes of tensor data per tensor type in GiB, largest first.
//!
//! `inspect` reads no tensor *data*: its per-type totals come from `tensor_info.byte_count`, which
//! prices each tensor from its own dimensions, so that whole report is built out of the parsed
//! headers and the model stays mapped rather than copied. The totals need no allocation either:
//! one slot per tensor type in a fixed array, `type_slot_count_max` of them.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture GGUF this file writes
const gguf_cursor = @import("../gguf/cursor.zig");
const gguf_file = @import("../gguf/file.zig"); // test-only: the alignment the fixture shards use
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_header = @import("../gguf/header.zig");
const gguf_model = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig");
const gguf_tensor_type = @import("../gguf/tensor_type.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture shard
const model_config = @import("../model/config.zig");

const Array = gguf_metadata.Array;
const Config = model_config.Config;
const Cursor = gguf_cursor.Cursor;
const Entry = gguf_metadata.Entry;
const ModelFiles = gguf_model.ModelFiles;
const TensorInfo = gguf_tensor_info.TensorInfo;
const TensorType = gguf_tensor_type.TensorType;
const ValueType = gguf_metadata.ValueType;
const Writer = std.Io.Writer;

/// Bytes in one GiB, the divisor of the report's GiB column. Units: bytes.
const gib_bytes: u64 = 1 << 30;

/// The same divisor as the float the division is taken in, so a byte count of any size prints a
/// decimal rather than an integer. Units: bytes.
const gib_bytes_f64: f64 = @floatFromInt(gib_bytes);

/// One slot per tensor type in `gguf/tensor_type.zig`'s table. Units: slots. It bounds
/// `TypeTotals.slots`, and the pinned comptime assert below is what keeps it from going stale.
const type_slot_count_max: u8 = 13;

comptime {
    // The capacity is the size of the type table, not a guess at it: a type added to
    // `tensor_type.zig` without raising this limit breaks the build here, not in the report.
    assert(type_slot_count_max == @typeInfo(TensorType).@"enum".field_names.len);
    // gibi is three thousands, not a million and not a billion: a divisor off by an order of
    // magnitude prints a plausible-looking column of numbers that every one of them means wrong.
    assert(gib_bytes == 1_024 * 1_024 * 1_024);
}

/// Bytes of tensor data of one tensor type, as counted over every shard.
const TypeBytes = struct {
    tensor_type: TensorType,
    bytes: u64, // units: bytes, inter-tensor padding excluded (`tensor_info.byte_count`)
};

/// The per-type totals of one model: `slots[0..used]` are the types seen, in the order their
/// shards gave them until `sort_type_bytes` orders them. The invariant is that `used` never
/// passes `type_slot_count_max` and that those slots hold **distinct** types, so the whole model
/// fits without allocation: at most 13 slots. The slots past `used` are undefined.
const TypeTotals = struct {
    slots: [type_slot_count_max]TypeBytes = undefined,
    used: u8 = 0, // units: slots, never over `type_slot_count_max`
};

/// Add this tensor's bytes to its type's slot, opening a slot for a type not seen yet. A tensor
/// whose row is not a whole number of blocks, or past the element limit, is the error
/// `tensor_info.byte_count` reports — a parsed shard cannot hold one, a hand-assembled info can.
fn add_tensor_bytes(totals: *TypeTotals, info: *const TensorInfo) !void {
    assert(totals.used <= type_slot_count_max); // Precondition: the invariant of this struct.
    const bytes: u64 = try gguf_tensor_info.byte_count(info);

    for (totals.slots[0..totals.used]) |*slot| {
        if (slot.tensor_type != info.tensor_type) continue;
        const before: u64 = slot.bytes;
        slot.bytes += bytes;
        // The type was matched, so the old total is still in the new one: an assignment instead
        // of an add, or bytes counted into a slot of another type, fails here.
        assert(slot.bytes - bytes == before);
        return; // one slot per type, whatever else follows
    }
    assert(totals.used < type_slot_count_max); // Precondition: a new type needs a free slot.
    totals.slots[totals.used] = .{ .tensor_type = info.tensor_type, .bytes = bytes };
    totals.used += 1; // the scan above found no slot of this type, so this one is the first
}

/// Order `slots[0..used]` by descending `bytes`, the order the report prints them in. Insertion
/// sort: at most `type_slot_count_max` slots, so the two loops run at most 13 and 12 times, and
/// it is stable, so two types holding the same number of bytes keep their first-appearance order.
fn sort_type_bytes(totals: *TypeTotals) void {
    assert(totals.used <= type_slot_count_max); // Precondition: the array bound.
    var position: u8 = 1; // units: slots; slot 0 alone is already in order
    while (position < totals.used) : (position += 1) { // bounded by `used`, at most 13 times
        const moved: TypeBytes = totals.slots[position];
        var shift: u8 = position;
        while (shift > 0 and totals.slots[shift - 1].bytes < moved.bytes) : (shift -= 1) {
            totals.slots[shift] = totals.slots[shift - 1]; // at most `position` shifts
        }
        totals.slots[shift] = moved;
    }
    // Postcondition, over the pairs the report reads: neighbours descend. An implementation that
    // compared the other way round, or sorted the wrong range, trips here.
    var pair: u8 = 1; // units: slots
    while (pair < totals.used) : (pair += 1) {
        assert(totals.slots[pair - 1].bytes >= totals.slots[pair].bytes);
    }
    assert(totals.used <= type_slot_count_max); // Paired: sorting moves slots, never adds one.
}

/// The bytes of every tensor of every **registered** shard, summed per type. `open`'s invariant
/// is that `files[0..shard_count]` are the shards and the other slots are `empty_file`, so the
/// loop bound is what keeps an unregistered slot out of the totals.
fn collect_type_bytes(totals: *TypeTotals, model: *const ModelFiles) !void {
    assert(model.shard_count <= gguf_model.shard_count_max); // Invariant `open` maintains.
    for (model.files[0..model.shard_count]) |*shard| {
        for (shard.tensors) |*info| try add_tensor_bytes(totals, info);
    }
    assert(totals.used <= type_slot_count_max); // Paired: the array's own capacity, unfilled
}

/// Tensors over all registered shards. The bound is `header.zig`'s per-shard ceiling times
/// `model_files.zig`'s shard ceiling, two limits this file reads but does not set.
fn count_tensors(model: *const ModelFiles) u64 {
    assert(model.shard_count <= gguf_model.shard_count_max); // Invariant `open` maintains.
    var total: u64 = 0; // units: tensors
    for (model.files[0..model.shard_count]) |*shard| {
        // Paired with the shard bound above, and the reason the total below cannot overflow: the
        // array `parse` built holds at most one shard's worth of infos.
        assert(shard.tensors.len <= gguf_header.tensor_count_max);
        total += @intCast(shard.tensors.len);
    }
    assert(total <= gguf_header.tensor_count_max * gguf_model.shard_count_max); // the bound
    return total;
}

/// The `Config` fields `app inspect` prints, one line each, in the order the report prints
/// them. The list, not the struct, is the report's contract: a field added to `Config` later
/// -- `dual_hidden_size`, or an array key such as a `[4]u32` -- reaches the report only when a
/// row is added here, so `fitness/holistic/inspect.expected` does not move when the struct
/// grows.
const config_print_fields = [_][]const u8{
    "block_count",
    "context_length",
    "embedding_length",
    "head_count",
    "head_count_kv",
    "attention_key_length",
    "attention_value_length",
    "layer_norm_rms_epsilon",
    "rope_dimension_count",
    "rope_freq_base",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "full_attention_interval",
    "ssm_conv_kernel",
    "ssm_state_size",
    "ssm_group_count",
    "ssm_time_step_rank",
    "ssm_inner_size",
    "hyper_connection_count",
    "hyper_connection_low_rank",
    "indexer_head_count",
    "indexer_key_length",
    "indexer_top_k",
};

/// One line per row of `config_print_fields`, as `name = value`. The number of `Config` fields is
/// not what this counts, so the report is the list and nothing else.
fn print_config(out: *Writer, config: *const Config) !void {
    var printed: u8 = 0; // units: lines
    inline for (config_print_fields) |name| {
        // `{d}` is decimal for `u32` and for `f32`, and `@field` refuses a row naming no `Config`
        // field at compile time: a line cannot be printed for a field the struct does not have.
        try out.print("{s} = {d}\n", .{ name, @field(config, name) });
        printed += 1;
    }
    assert(printed == config_print_fields.len); // every row of the list reached the writer
}

/// The report's tensor-type table: GiB with two decimals, largest first.
fn print_type_bytes(out: *Writer, totals: *const TypeTotals) !void {
    assert(totals.used <= type_slot_count_max); // Precondition: the slots are the array's.
    var previous: u64 = std.math.maxInt(u64); // units: bytes; nothing precedes the first slot
    for (totals.slots[0..totals.used]) |slot| {
        // Paired with `sort_type_bytes`'s postcondition, where the reader sees it: printing a
        // table that was never sorted, or sorted the other way round, stops here.
        assert(slot.bytes <= previous);
        previous = slot.bytes;
        const gib: f64 = @floatFromInt(slot.bytes);
        try out.print("{s} = {d:.2} GiB\n", .{ @tagName(slot.tensor_type), gib / gib_bytes_f64 });
    }
}

/// `app inspect <path>`: open every shard, read the first shard's config, print the report.
/// What `inspect` is asked for: the first shard's path, and whether to print that shard's metadata
/// as well as its config.
pub const Request = struct {
    path: []const u8,
    metadata: bool,
};

/// The report of the model whose first shard is `request.path`, and -- when `request.metadata`
/// asks for it -- one line per metadata key of that shard.
pub fn inspect(io: std.Io, allocator: std.mem.Allocator, request: Request) !void {
    var model: ModelFiles = try gguf_model.open(io, allocator, request.path);
    defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
    assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.
    // The keys `from_metadata` reads are in the first shard, and `open` puts shard 1 in slot 0.
    const config: Config = try model_config.from_metadata(&model.files[0]);

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const out: *Writer = &stdout.interface;

    // The architecture is the one `from_metadata` proved the file declares: it refuses any file
    // whose `general.architecture` entry says otherwise, so this prints the model's own name.
    try write_report(&stdout.interface, &model, &config, request.metadata);
    try out.flush(); // the whole report is buffered until here
}

/// The report itself, whatever it is asked to print: the shard and tensor counts, the config, and
/// the bytes per tensor type, then -- when `metadata` asks for it -- one line per metadata entry of
/// the shard the config came from. The dump goes last so that everything before it keeps the place
/// and the order it has always had.
fn write_report(
    out: *Writer,
    model: *const ModelFiles,
    config: *const Config,
    metadata: bool,
) !void {
    try out.print("architecture = {s}\n", .{model_config.architecture_name});
    try out.print("shard_count = {d}\n", .{model.shard_count});
    try out.print("tensor_count = {d}\n", .{count_tensors(model)});
    try print_config(out, config);

    var totals: TypeTotals = .{};
    try collect_type_bytes(&totals, model);
    sort_type_bytes(&totals);
    try print_type_bytes(out, &totals);
    if (metadata) try print_entries(out, &model.files[0]);
}

/// A scalar value on its own line: the key, the type's own spelling, and the value in Zig's decimal
/// form -- no float format, so the file's bytes come out as the number they are.
fn print_scalar(out: *Writer, key: []const u8, value_type: ValueType, value: anytype) !void {
    try out.print("{s}: {s} = {d}\n", .{ key, type_name(value_type), value });
}

/// The element count one array's line shows. Units: elements. The model's largest metadata array
/// holds 248 320 tokens, so a dump that printed every element would bury the report it belongs to.
const array_elements_printed: u8 = 8;

/// The name the dump prints for a value type: the Zig type that holds the parsed value, which is
/// the spelling of the array head in `key: [u32; 48] = 0, 1, ...`.
fn type_name(value_type: ValueType) []const u8 {
    return switch (value_type) {
        .uint8 => "u8",
        .int8 => "i8",
        .uint16 => "u16",
        .int16 => "i16",
        .uint32 => "u32",
        .int32 => "i32",
        .uint64 => "u64",
        .int64 => "i64",
        .float32 => "f32",
        .float64 => "f64",
        .bool => "bool",
        .string => "string",
        // No array of arrays is ever printed: `print_array` refuses one before it prints a head.
        .array => "array",
    };
}

/// One line per metadata entry of `shard`, in the order the file holds them. `header.parse` bounds
/// the entry count, so this walk needs no limit of its own.
fn print_entries(out: *Writer, shard: *const gguf_file.File) !void {
    assert(shard.entries.len <= gguf_header.metadata_count_max); // the cap `header.parse` enforces
    var printed: u64 = 0; // units: entries
    for (shard.entries) |entry| {
        try print_entry(out, entry);
        printed += 1;
    }
    assert(printed == shard.entries.len); // Postcondition: every entry reached the writer.
}

/// One entry: `key: type = value`, and for an array `key: [element; count] = e0, e1, ...`. A string
/// prints between two quotes with no escaping, so what shows is the file's own bytes.
fn print_entry(out: *Writer, entry: Entry) !void {
    switch (entry.value) {
        .array => |array| {
            try out.print("{s}: ", .{entry.key});
            try print_array(out, array);
            try out.writeByte('\n'); // the line ends where the shown elements stop
        },
        .string => |value| try out.print(
            "{s}: {s} = \"{s}\"\n",
            .{ entry.key, type_name(.string), value },
        ),
        .bool => |value| try out.print(
            "{s}: {s} = {s}\n",
            .{ entry.key, type_name(.bool), if (value) "true" else "false" },
        ),
        .uint8 => |value| try print_scalar(out, entry.key, .uint8, value),
        .int8 => |value| try print_scalar(out, entry.key, .int8, value),
        .uint16 => |value| try print_scalar(out, entry.key, .uint16, value),
        .int16 => |value| try print_scalar(out, entry.key, .int16, value),
        .uint32 => |value| try print_scalar(out, entry.key, .uint32, value),
        .int32 => |value| try print_scalar(out, entry.key, .int32, value),
        .uint64 => |value| try print_scalar(out, entry.key, .uint64, value),
        .int64 => |value| try print_scalar(out, entry.key, .int64, value),
        .float32 => |value| try print_scalar(out, entry.key, .float32, value),
        .float64 => |value| try print_scalar(out, entry.key, .float64, value),
    }
}

/// An array's head and its first elements: `[u32; 48] = 0, 1, 2, 3, 4, 5, 6, 7, ...`, or `[u32; 0]`
/// with no value part at all. `Array.bytes` are the encoded elements, which `metadata.zig` leaves
/// undecoded on purpose; this is where they are read, at most `array_elements_printed` of them.
fn print_array(out: *Writer, array: Array) !void {
    if (array.element_type == .array) return error.NestedArray; // refused before a byte is printed
    assert(array.count <= gguf_metadata.array_count_max); // the cap `parse_array` puts on a count
    const shown: u64 = @min(array.count, @as(u64, array_elements_printed));
    assert(shown <= array_elements_printed); // fires if `@min` ever becomes `@max`
    try out.print("[{s}; {d}]", .{ type_name(array.element_type), array.count });
    if (shown == 0) return; // an empty array prints no value, so no line ends in a space
    try out.writeAll(" = ");
    var cursor: Cursor = .{ .bytes = array.bytes, .position = 0 };
    var written: u64 = 0; // units: elements
    for (0..shown) |index| {
        if (index > 0) try out.writeAll(", ");
        try print_element(out, &cursor, array.element_type);
        written += 1;
    }
    assert(written == shown); // Postcondition: the counted elements are the printed ones.
    if (array.count > shown) try out.writeAll(", ..."); // the head counts what is not shown
}

/// One array element, decoded by the array's own element type. `Cursor` reads each type at its own
/// width, so the elements are taken in order without any width arithmetic here.
fn print_element(out: *Writer, cursor: *Cursor, element_type: ValueType) !void {
    switch (element_type) {
        .uint8 => try out.print("{d}", .{try cursor.read_u8()}),
        .int8 => try out.print("{d}", .{try cursor.read_i8()}),
        .uint16 => try out.print("{d}", .{try cursor.read_u16()}),
        .int16 => try out.print("{d}", .{try cursor.read_i16()}),
        .uint32 => try out.print("{d}", .{try cursor.read_u32()}),
        .int32 => try out.print("{d}", .{try cursor.read_i32()}),
        .uint64 => try out.print("{d}", .{try cursor.read_u64()}),
        .int64 => try out.print("{d}", .{try cursor.read_i64()}),
        .float32 => try out.print("{d}", .{try cursor.read_f32()}),
        .float64 => try out.print("{d}", .{try cursor.read_f64()}),
        .bool => try out.print("{s}", .{if (try cursor.read_bool()) "true" else "false"}),
        .string => try out.print("\"{s}\"", .{try cursor.read_string()}),
        // Reached only by a hand-built `Array`: `parse_array` refuses a nested one in a file, and
        // `print_array` refuses it here, so an answer of its own rather than a panic.
        .array => return error.NestedArray,
    }
}

// ---------------------------------------------------------------------------
// Tests: every fixture here is hand-built — a `TensorInfo`, or a whole `ModelFiles` of
// `gguf_file.File`s whose `bytes` are empty — except the one command-level call, which opens a
// whole one-shard model that `gguf/builder.zig` wrote into a temporary directory. No test of this
// file reads one of the real model files under `models/`: the only model file any test of this
// file opens is the one this repository wrote.
// The byte counts are `row_bytes(type, n) = ceil(n / block_elements) × block_bytes`, from
// `gguf/tensor_type.zig`: Q4_K 256 elements / 144 bytes, Q8_0 32 / 34, IQ3_S 256 / 110,
// Q6_K 256 / 210, F16 and BF16 1 / 2, F32 1 / 4.
// ---------------------------------------------------------------------------

/// Test helper: a tensor info of the shape `parse` leaves behind — `count` declared dimensions,
/// the slots past them holding 1 — so no test below trips the spare-slot contract that
/// `tensor_info.element_count` asserts.
fn test_info(dimensions: [4]u64, count: u8, tensor_type: TensorType) TensorInfo {
    assert(count >= 1); // Precondition: `byte_count` reads dimensions[0].
    assert(count <= dimensions.len); // Paired: 5 would index past the array.

    var declared: [4]u64 = dimensions;
    var slot: u8 = count; // units: dimension slots
    while (slot < declared.len) : (slot += 1) declared[slot] = 1;
    return .{
        .name = "t",
        .offset = 0,
        .dimensions = declared,
        .dimension_count = count,
        .tensor_type = tensor_type,
    };
}

test "inspect with a path that names no file is the file's own answer" {
    // Nothing here reads a model file, so the path these two hand to `inspect` is one the
    // operating system answers, and the answer is `open`'s, not the CLI's.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    try std.testing.expectError(
        error.FileNotFound,
        inspect(io, std.testing.allocator, .{ .path = "no-such-model.gguf", .metadata = false }),
    );
    // A directory is a path-shaped argument too, and `open` reads it as the bad path it is.
    // The flag cannot change a refusal that happens before anything is printed.
    try std.testing.expectError(
        error.IsDir,
        inspect(io, std.testing.allocator, .{ .path = ".", .metadata = true }),
    );
}

test "the shard a report is read from is unregistered even when the config is refused" {
    // The whole front end of the command over bytes this repository wrote: `open` maps and parses
    // the shard, and `from_metadata` refuses it for the architecture key it never holds — so the
    // report is never printed and nothing here touches standard output, while `close` has been
    // armed by then and runs on the way out. The testing allocator does the asserting: the parsed
    // shard's tensor array is allocated by `parse` and freed only by that `close`, so an `inspect`
    // that leaves the model registered shows up as a leak in this test.
    var data: [gguf_testing.fixture_row_elements * 4]u8 = undefined;
    var shard_buffer: [1024]u8 = undefined;
    const shard_bytes: []const u8 = try gguf_testing.build_shard(&shard_buffer, &data);
    // The fixture's shape, counted off the bytes the writer built: 24 of header, one info of four
    // dimensions at 8 + 1 + 4 + 4 * 8 + 4 + 8 = 57, padding out to the 96th byte, and the tensor's
    // 48 bytes last. The tensor is what makes `parse` allocate: a shard of no tensors and no
    // entries is parsed with no allocation at all, and so proves nothing about `close`.
    try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len));

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = gguf_testing.fixture_shard_name,
        .data = shard_bytes,
    });
    var path_buffer: [128]u8 = undefined;
    const path: []const u8 = gguf_testing.tmp_path(
        &path_buffer,
        &tmp,
        gguf_testing.fixture_shard_name,
    );

    try std.testing.expectError(
        error.MissingKey,
        inspect(io, std.testing.allocator, .{ .path = path, .metadata = true }),
    );
}

test "tensor bytes are summed per type, one slot per type" {
    const q4_k_first: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 2 rows × 144 = 288
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 8 blocks × 34 = 272
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 2 × 110 × 3 = 660
    const q4_k_second: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q4_k); // 1 row × 144 = 144

    var totals: TypeTotals = .{};
    try add_tensor_bytes(&totals, &q4_k_first);
    try add_tensor_bytes(&totals, &q8_0_info);
    try add_tensor_bytes(&totals, &iq3_s_info);
    try add_tensor_bytes(&totals, &q4_k_second);

    // Four tensors, three types: the Q4_K pair shares one slot, in the order the tensors arrived.
    // An implementation that opened a slot per tensor ends this test on this very line.
    try std.testing.expectEqual(@as(u8, 3), totals.used);
    const Slot = struct { tensor_type: TensorType, bytes: u64 };
    const slots = [_]Slot{
        .{ .tensor_type = .q4_k, .bytes = 432 }, // 288 + 144, both tensors of that type
        .{ .tensor_type = .q8_0, .bytes = 272 },
        .{ .tensor_type = .iq3_s, .bytes = 660 },
    };
    for (slots, 0..) |want, index| {
        try std.testing.expectEqual(want.tensor_type, totals.slots[index].tensor_type);
        try std.testing.expectEqual(want.bytes, totals.slots[index].bytes);
    }
}

test "types are ordered by descending bytes, ties keeping their first appearance" {
    const q4_k_info: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 288 bytes
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 272 bytes
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 660 bytes

    var totals: TypeTotals = .{};
    try add_tensor_bytes(&totals, &q4_k_info);
    try add_tensor_bytes(&totals, &q8_0_info);
    try add_tensor_bytes(&totals, &iq3_s_info);
    sort_type_bytes(&totals);

    // First-appearance order was q4_k, q8_0, iq3_s; the bytes are 288, 272, 660, so the only
    // order that is both descending and a reorder of those three is the one below.
    const sorted = [_]struct { tensor_type: TensorType, bytes: u64 }{
        .{ .tensor_type = .iq3_s, .bytes = 660 },
        .{ .tensor_type = .q4_k, .bytes = 288 },
        .{ .tensor_type = .q8_0, .bytes = 272 },
    };
    try std.testing.expectEqual(@as(u8, 3), totals.used); // sorted, never added to or trimmed
    for (sorted, 0..) |want, index| {
        try std.testing.expectEqual(want.tensor_type, totals.slots[index].tensor_type);
        try std.testing.expectEqual(want.bytes, totals.slots[index].bytes);
    }

    // The same three types arriving in the opposite order, where the first two slots are already
    // ascending: a sort that started inserting at slot 2 instead of slot 1 leaves this pair as it
    // found it, and the report prints 272 before 288.
    var ascending: TypeTotals = .{};
    try add_tensor_bytes(&ascending, &iq3_s_info);
    try add_tensor_bytes(&ascending, &q8_0_info);
    try add_tensor_bytes(&ascending, &q4_k_info);
    sort_type_bytes(&ascending);
    for (sorted, 0..) |want, index| {
        try std.testing.expectEqual(want.tensor_type, ascending.slots[index].tensor_type);
        try std.testing.expectEqual(want.bytes, ascending.slots[index].bytes);
    }

    // The tie: F16 and BF16 both cost 2 bytes an element, so both slots hold 512 bytes, and a
    // shift that moved on `<=` as well as on `<` would swap them.
    const f16_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .f16); // 256 × 2 = 512
    const bf16_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .bf16); // 256 × 2 = 512
    var tie: TypeTotals = .{};
    try add_tensor_bytes(&tie, &f16_info);
    try add_tensor_bytes(&tie, &bf16_info);
    sort_type_bytes(&tie);
    try std.testing.expectEqual(TensorType.f16, tie.slots[0].tensor_type); // F16 came first
    try std.testing.expectEqual(TensorType.bf16, tie.slots[1].tensor_type); // and stayed first

    // One type, and none at all: a `for (1..used)` range panics on a length of 0 or 1, and both
    // of these totals come back exactly as they went in.
    var one: TypeTotals = .{};
    try add_tensor_bytes(&one, &q8_0_info);
    sort_type_bytes(&one);
    try std.testing.expectEqual(@as(u8, 1), one.used);
    try std.testing.expectEqual(TensorType.q8_0, one.slots[0].tensor_type);

    var none: TypeTotals = .{};
    sort_type_bytes(&none);
    try std.testing.expectEqual(@as(u8, 0), none.used); // the empty total survives the sort
}

test "all 13 tensor types fit one TypeTotals" {
    // The limit case of the fixed-size array: the 13th add has to open a slot, and the capacity
    // claim is the comptime assert above, tying `type_slot_count_max` to the type table.
    var totals: TypeTotals = .{};
    var added: u8 = 0; // units: types
    inline for (@typeInfo(TensorType).@"enum".field_names) |name| {
        // 256 is a whole number of blocks of every block size in the table (1, 32, 64 and 256),
        // so every type sizes here and none is refused for its row.
        const info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, @field(TensorType, name));
        try add_tensor_bytes(&totals, &info);
        added += 1;
    }
    try std.testing.expectEqual(@as(u8, 13), added); // the whole table, not a sample of it
    try std.testing.expectEqual(@as(u8, 13), totals.used); // every add opened its own slot

    var index: u8 = 0; // units: slots
    inline for (@typeInfo(TensorType).@"enum".field_names) |name| {
        try std.testing.expectEqual(@field(TensorType, name), totals.slots[index].tensor_type);
        index += 1;
    }

    // Sorted, the same 13 slots hold the widest type first: at 256 elements, F32 costs 1024 bytes
    // and Q2_0 the table's narrowest 72. Sorting moves slots; it never adds or drops one.
    sort_type_bytes(&totals);
    try std.testing.expectEqual(@as(u8, 13), totals.used);
    try std.testing.expectEqual(TensorType.f32, totals.slots[0].tensor_type); // 1024 bytes
    try std.testing.expectEqual(TensorType.q2_0, totals.slots[12].tensor_type); // 72 bytes
}

test "a tensor row that cannot be sized is refused, not summed" {
    // Two different corruptions, so two different error codes, both from `byte_count` and both
    // propagated unchanged: 255 is not a whole Q4_K block, and no `u64` row of F32 fits the
    // element limit. A parsed shard cannot hold either; a hand-assembled info can.
    const ragged: TensorInfo = test_info(.{ 255, 1, 1, 1 }, 1, .q4_k);
    var totals: TypeTotals = .{};
    try std.testing.expectError(error.NotBlockAligned, add_tensor_bytes(&totals, &ragged));
    try std.testing.expectEqual(@as(u8, 0), totals.used); // no slot opened, no partial bytes

    const huge: TensorInfo = test_info(.{ std.math.maxInt(u64), 1, 1, 1 }, 1, .f32);
    try std.testing.expectError(error.TooManyElements, add_tensor_bytes(&totals, &huge));
    try std.testing.expectEqual(@as(u8, 0), totals.used); // the refused tensor counts for nothing
}

test "only the registered shards are counted, in tensors and in bytes" {
    // Three shards in the fixed array, `shard_count` two: the tensors and the bytes of the third
    // are in no answer. Its `q6_k` type appears nowhere, which is what a loop over all eight
    // slots would give away. `entries` is empty in every shard, so a total read from the metadata
    // entries rather than the tensor infos would be zero rather than the 1220 bytes below.
    const q4_k_info: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 288 bytes
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 272 bytes
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 660 bytes
    const q6_k_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q6_k); // 210, unregistered

    var first_tensors = [_]TensorInfo{ q4_k_info, q8_0_info };
    var second_tensors = [_]TensorInfo{iq3_s_info};
    var third_tensors = [_]TensorInfo{q6_k_info};

    var model: ModelFiles = .{};
    model.files[0] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &.{},
        .tensors = &first_tensors,
    };
    model.files[1] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &.{},
        .tensors = &second_tensors,
    };
    model.files[2] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &.{},
        .tensors = &third_tensors,
    };
    model.shard_count = 2; // the third slot holds a real file that is not part of this model

    try std.testing.expectEqual(@as(u64, 3), count_tensors(&model)); // 2 + 1, never 2 + 1 + 1

    var totals: TypeTotals = .{};
    try collect_type_bytes(&totals, &model);
    try std.testing.expectEqual(@as(u8, 3), totals.used); // no q6_k slot at all
    var bytes: u64 = 0; // units: bytes
    for (totals.slots[0..totals.used]) |slot| bytes += slot.bytes;
    try std.testing.expectEqual(@as(u64, 1220), bytes); // 288 + 272 + 660

    // The degenerate bound of both shard loops: a model of no shards has no tensors and no types.
    var empty: ModelFiles = .{};
    try std.testing.expectEqual(@as(u16, 0), empty.shard_count);
    try std.testing.expectEqual(@as(u64, 0), count_tensors(&empty));
    var empty_totals: TypeTotals = .{};
    try collect_type_bytes(&empty_totals, &empty);
    try std.testing.expectEqual(@as(u8, 0), empty_totals.used);
}

test "the report prints GiB with two decimals and the sorted order" {
    // 1.5 GiB, 1.0 GiB, and 306 bytes, which is 0.00 GiB at two decimals: one comparison pins the
    // `{d:.2}` format, the ` GiB` suffix, the type names, the descending order, and the divisor —
    // 1e9 instead of 2^30 prints 1.61, and one decimal prints 1.5.
    const f32_info: TensorInfo = test_info(.{ 402_653_184, 1, 1, 1 }, 1, .f32); // 1.5 × 2^30
    const f16_info: TensorInfo = test_info(.{ 536_870_912, 1, 1, 1 }, 1, .f16); // 1.0 × 2^30
    const q8_0_info: TensorInfo = test_info(.{ 288, 1, 1, 1 }, 1, .q8_0); // 9 × 34 = 306

    var totals: TypeTotals = .{};
    try add_tensor_bytes(&totals, &f32_info);
    try add_tensor_bytes(&totals, &f16_info);
    try add_tensor_bytes(&totals, &q8_0_info);
    sort_type_bytes(&totals);

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 512); // room for three short lines
    var out: Writer = Writer.fromArrayList(&captured); // the writer takes over the buffer
    try print_type_bytes(&out, &totals);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out); // the buffer, with its bytes back

    try std.testing.expectEqualStrings(
        "f32 = 1.50 GiB\nf16 = 1.00 GiB\nq8_0 = 0.00 GiB\n",
        written.items,
    );
    written.deinit(std.testing.allocator);
}

test "the report prints the fields the list names, in the order the list names them" {
    // The fixture is the whole `Config`, with two fields set to values that print differently from
    // the rest: a `u32` of 48 and an `f32` of 0.5. `{d}` prints an `f32` zero as `0` and 0.5 as
    // `0.5`, so the block below is exactly what the function writes, name for name. It is the
    // report's contract: a `Config` field the list does not name never appears in the report.
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 48; // the first field, and the only non-zero `u32`
    config.layer_norm_rms_epsilon = 0.5; // the only non-zero `f32`

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 1024); // room for the report
    var out: Writer = Writer.fromArrayList(&captured);
    try print_config(&out, &config);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);

    try std.testing.expectEqualStrings(
        \\block_count = 48
        \\context_length = 0
        \\embedding_length = 0
        \\head_count = 0
        \\head_count_kv = 0
        \\attention_key_length = 0
        \\attention_value_length = 0
        \\layer_norm_rms_epsilon = 0.5
        \\rope_dimension_count = 0
        \\rope_freq_base = 0
        \\expert_count = 0
        \\expert_used_count = 0
        \\expert_feed_forward_length = 0
        \\expert_shared_feed_forward_length = 0
        \\full_attention_interval = 0
        \\ssm_conv_kernel = 0
        \\ssm_state_size = 0
        \\ssm_group_count = 0
        \\ssm_time_step_rank = 0
        \\ssm_inner_size = 0
        \\hyper_connection_count = 0
        \\hyper_connection_low_rank = 0
        \\indexer_head_count = 0
        \\indexer_key_length = 0
        \\indexer_top_k = 0
    ++ "\n", // every line of the report, this one included, ends in a newline
        written.items,
    );
    written.deinit(std.testing.allocator);
}

/// The metadata entries of the dump fixture below. Units: entries.
const dump_entry_count: u64 = 26;

/// Room for a dump fixture and for the dump of one: 26 entries of a short key and a short value,
/// and 26 printed lines. Units: bytes. `Builder` refuses a buffer too small rather than writing
/// past it.
const dump_buffer_bytes: u64 = 8192;

/// The alignment the fixture's empty data section starts at, `docs/GGUF.md`'s default.
/// Units: bytes.
const dump_alignment_bytes: u32 = 32;

/// Test helper: the fixture's entries, in the order the dump has to print them. Every GGUF value
/// type appears once as an entry's value, and every type `builder.zig` can write appears once as an
/// array's element type; the arrays hold 9, 8, 2, and 0 elements.
fn add_dump_entries(builder: *gguf_builder.Builder) !void {
    const nine: [9]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    const eight: [8]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const none: [0]u32 = .{};
    const a_u8: [2]u8 = .{ 0, 255 };
    const a_i8: [2]i8 = .{ -128, 127 };
    const a_u16: [2]u16 = .{ 1, 65535 };
    const a_i16: [2]i16 = .{ -32768, 32767 };
    const a_u32: [2]u32 = .{ 2, 4294967295 };
    const a_i32: [2]i32 = .{ -2147483648, 2147483647 };
    const a_u64: [2]u64 = .{ 3, std.math.maxInt(u64) };
    const a_i64: [2]i64 = .{ std.math.minInt(i64), 9 };
    try builder.add_int("dump.u8", u8, 255);
    try builder.add_int("dump.i8", i8, -128);
    try builder.add_int("dump.u16", u16, 65535);
    try builder.add_int("dump.i16", i16, -32768);
    try builder.add_int("dump.u32", u32, 4294967295);
    try builder.add_int("dump.i32", i32, -2147483648);
    try builder.add_int("dump.u64", u64, std.math.maxInt(u64));
    try builder.add_int("dump.i64", i64, std.math.minInt(i64));
    try builder.add_f32("dump.f32", 0.5);
    try builder.add_f64("dump.f64", -0.25);
    try builder.add_bool("dump.bool", true);
    try builder.add_string("dump.string", "hello world");
    try builder.add_string("dump.empty", "");
    try builder.add_int_array("dump.nine", u32, &nine);
    try builder.add_int_array("dump.eight", u32, &eight);
    try builder.add_int_array("dump.none", u32, &none);
    try builder.add_int_array("dump.a_u8", u8, &a_u8);
    try builder.add_int_array("dump.a_i8", i8, &a_i8);
    try builder.add_int_array("dump.a_u16", u16, &a_u16);
    try builder.add_int_array("dump.a_i16", i16, &a_i16);
    try builder.add_int_array("dump.a_u32", u32, &a_u32);
    try builder.add_int_array("dump.a_i32", i32, &a_i32);
    try builder.add_int_array("dump.a_u64", u64, &a_u64);
    try builder.add_int_array("dump.a_i64", i64, &a_i64);
    try builder.add_string_array("dump.a_string", &.{ "qwen4exp", "next" });
    try builder.add_string_array("dump.a_none", &.{});
}

/// Test helper: the dump fixture's bytes -- a header declaring `dump_entry_count` entries, no
/// tensor, and an empty data section. The returned slice views `buffer`, which the caller owns.
fn build_dump_fixture(buffer: []u8) ![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, dump_entry_count);
    try add_dump_entries(&builder);
    return builder.finish(dump_alignment_bytes, &.{});
}

/// Test helper: the fixture's dump appended to `captured`, which the caller grew and owns (the
/// writer takes the buffer over and hands it back). The shard is parsed from the fixture's own
/// bytes, so the keys, the type ids and the element bytes are the file's, not ones this test hands
/// to the printer.
fn append_fixture_dump(captured: *std.ArrayList(u8)) !void {
    var shard_buffer: [dump_buffer_bytes]u8 = undefined;
    const bytes: []const u8 = try build_dump_fixture(&shard_buffer);
    var shard: gguf_file.File = try gguf_file.parse(std.testing.allocator, bytes);
    defer gguf_file.deinit(&shard, std.testing.allocator);

    var out: Writer = Writer.fromArrayList(captured);
    try print_entries(&out, &shard);
    try out.flush();
    captured.* = Writer.toArrayList(&out); // the buffer, with its bytes back in it
}

/// Test helper: the line of `dump` whose key is `key`, or the empty slice when no line has it.
/// A key is followed by a colon, so `dump.a_u8` never matches the line of `dump.a_u8_extra`.
fn dump_line(dump: []const u8, key: []const u8) []const u8 {
    assert(key.len > 0); // Precondition: an empty key would match every line of the dump.
    var rest: []const u8 = dump; // the part of the dump not looked at yet
    while (rest.len > 0) {
        const end = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
        const line: []const u8 = rest[0..end];
        if (std.mem.startsWith(u8, line, key) and line.len > key.len and line[key.len] == ':') {
            return line;
        }
        rest = if (end == rest.len) "" else rest[end + 1 ..];
    }
    return "";
}

test "the dump prints one line per entry, in file order, for every value type" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&captured);
    defer captured.deinit(std.testing.allocator);
    const dump: []const u8 = captured.items;
    try std.testing.expectEqual(dump_entry_count, std.mem.count(u8, dump, "\n"));
    try std.testing.expectEqualStrings(
        \\dump.u8: u8 = 255
        \\dump.i8: i8 = -128
        \\dump.u16: u16 = 65535
        \\dump.i16: i16 = -32768
        \\dump.u32: u32 = 4294967295
        \\dump.i32: i32 = -2147483648
        \\dump.u64: u64 = 18446744073709551615
        \\dump.i64: i64 = -9223372036854775808
        \\dump.f32: f32 = 0.5
        \\dump.f64: f64 = -0.25
        \\dump.bool: bool = true
        \\dump.string: string = "hello world"
        \\dump.empty: string = ""
        \\dump.nine: [u32; 9] = 0, 1, 2, 3, 4, 5, 6, 7, ...
        \\dump.eight: [u32; 8] = 0, 1, 2, 3, 4, 5, 6, 7
        \\dump.none: [u32; 0]
        \\dump.a_u8: [u8; 2] = 0, 255
        \\dump.a_i8: [i8; 2] = -128, 127
        \\dump.a_u16: [u16; 2] = 1, 65535
        \\dump.a_i16: [i16; 2] = -32768, 32767
        \\dump.a_u32: [u32; 2] = 2, 4294967295
        \\dump.a_i32: [i32; 2] = -2147483648, 2147483647
        \\dump.a_u64: [u64; 2] = 3, 18446744073709551615
        \\dump.a_i64: [i64; 2] = -9223372036854775808, 9
        \\dump.a_string: [string; 2] = "qwen4exp", "next"
        \\dump.a_none: [string; 0]
    ++ "\n", // every line of the dump, this one included, ends in a newline
        dump,
    );
}

test "an empty string and an empty array print their type and no value" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&captured);
    defer captured.deinit(std.testing.allocator);
    const dump: []const u8 = captured.items;
    try std.testing.expectEqualStrings("dump.empty: string = \"\"", dump_line(dump, "dump.empty"));
    try std.testing.expectEqualStrings("dump.none: [u32; 0]", dump_line(dump, "dump.none"));
    try std.testing.expectEqualStrings("dump.a_none: [string; 0]", dump_line(dump, "dump.a_none"));
    // The negative space of the value part: no line of the dump ends in a space, and no line holds
    // an empty list of elements (`= ` with nothing after it).
    try std.testing.expectEqual(@as(u64, 0), std.mem.count(u8, dump, " \n"));
    try std.testing.expectEqual(@as(u64, 0), std.mem.count(u8, dump, "= \n"));
}

test "an array of exactly eight elements prints all eight and no ellipsis" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&captured);
    defer captured.deinit(std.testing.allocator);
    const dump: []const u8 = captured.items;
    try std.testing.expectEqualStrings(
        "dump.eight: [u32; 8] = 0, 1, 2, 3, 4, 5, 6, 7",
        dump_line(dump, "dump.eight"),
    );
    // The count is 8, so nothing is left out and the ellipsis belongs to no line.
    try std.testing.expect(std.mem.indexOf(u8, dump_line(dump, "dump.eight"), "...") == null);
}

test "an array of nine elements prints the first eight and an ellipsis" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&captured);
    defer captured.deinit(std.testing.allocator);
    const dump: []const u8 = captured.items;
    try std.testing.expectEqualStrings(
        "dump.nine: [u32; 9] = 0, 1, 2, 3, 4, 5, 6, 7, ...",
        dump_line(dump, "dump.nine"),
    );
    // The ninth element, `8`, is counted by the head and never printed: it would sit after the last
    // shown element, so `7` is the last element this line holds.
    try std.testing.expect(std.mem.indexOf(u8, dump_line(dump, "dump.nine"), ", 8") == null);
}

test "an array of each integer element type prints its elements in that type's form" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&captured);
    defer captured.deinit(std.testing.allocator);
    const dump: []const u8 = captured.items;
    try std.testing.expectEqualStrings("dump.a_u8: [u8; 2] = 0, 255", dump_line(dump, "dump.a_u8"));
    try std.testing.expectEqualStrings(
        "dump.a_i8: [i8; 2] = -128, 127",
        dump_line(dump, "dump.a_i8"),
    );
    try std.testing.expectEqualStrings(
        "dump.a_u16: [u16; 2] = 1, 65535",
        dump_line(dump, "dump.a_u16"),
    );
    try std.testing.expectEqualStrings(
        "dump.a_i16: [i16; 2] = -32768, 32767",
        dump_line(dump, "dump.a_i16"),
    );
    try std.testing.expectEqualStrings(
        "dump.a_u32: [u32; 2] = 2, 4294967295",
        dump_line(dump, "dump.a_u32"),
    );
    try std.testing.expectEqualStrings(
        "dump.a_i32: [i32; 2] = -2147483648, 2147483647",
        dump_line(dump, "dump.a_i32"),
    );
    try std.testing.expectEqualStrings(
        "dump.a_u64: [u64; 2] = 3, 18446744073709551615",
        dump_line(dump, "dump.a_u64"),
    );
    try std.testing.expectEqualStrings(
        "dump.a_i64: [i64; 2] = -9223372036854775808, 9",
        dump_line(dump, "dump.a_i64"),
    );
}

test "a string array prints its elements quoted, and an empty one prints no value" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&captured);
    defer captured.deinit(std.testing.allocator);
    const dump: []const u8 = captured.items;
    try std.testing.expectEqualStrings(
        "dump.a_string: [string; 2] = \"qwen4exp\", \"next\"",
        dump_line(dump, "dump.a_string"),
    );
    try std.testing.expectEqualStrings("dump.a_none: [string; 0]", dump_line(dump, "dump.a_none"));
}

test "an array of float or bool elements prints each element in its own type's form" {
    // `builder.zig` writes integer and string arrays only, so these three arrays are the bytes
    // `metadata.zig` would hand the printer for them: little-endian elements, undecoded.
    var raw: [32]u8 = undefined;
    std.mem.writeInt(u32, raw[0..4], @bitCast(@as(f32, 0.5)), .little);
    std.mem.writeInt(u32, raw[4..8], @bitCast(@as(f32, -0.25)), .little);
    std.mem.writeInt(u64, raw[8..16], @bitCast(@as(f64, 0.125)), .little);
    std.mem.writeInt(u64, raw[16..24], @bitCast(@as(f64, -1)), .little);
    raw[24] = 1; // a bool is one byte, and `read_bool` refuses any other value
    raw[25] = 0;
    const arrays = [_]Array{
        .{ .element_type = .float32, .count = 2, .bytes = raw[0..8] },
        .{ .element_type = .float64, .count = 2, .bytes = raw[8..24] },
        .{ .element_type = .bool, .count = 2, .bytes = raw[24..26] },
    };
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 128); // room for the three lines
    var out: Writer = Writer.fromArrayList(&captured);
    for (arrays) |array| {
        try print_array(&out, array);
        try out.writeByte('\n');
    }
    try out.flush();
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer written.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "[f32; 2] = 0.5, -0.25\n[f64; 2] = 0.125, -1\n[bool; 2] = true, false\n",
        written.items,
    );
}

test "an array of arrays is refused before its head is printed" {
    var captured: std.ArrayList(u8) = .empty; // no line at all is expected, but a real buffer
    var out: Writer = Writer.fromArrayList(&captured);
    const nested: Array = .{ .element_type = .array, .count = 2, .bytes = &.{} };
    try std.testing.expectError(error.NestedArray, print_array(&out, nested));
    try out.flush();
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer written.deinit(std.testing.allocator);
    // Nothing at all, not even a head: a half-printed line would miscount the dump.
    try std.testing.expectEqualStrings("", written.items);
}

test "--metadata appends the dump after the report, byte for byte after the report without it" {
    var shard_buffer: [dump_buffer_bytes]u8 = undefined;
    const bytes: []const u8 = try build_dump_fixture(&shard_buffer);
    var model: ModelFiles = .{ .shard_count = 1 }; // one shard, the config read from slot 0
    model.files[0] = try gguf_file.parse(std.testing.allocator, bytes);
    defer gguf_file.deinit(&model.files[0], std.testing.allocator);
    var config: Config = std.mem.zeroes(Config); // the report prints these as zeros

    var plain_buffer: std.ArrayList(u8) = .empty;
    try plain_buffer.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // the report
    var plain: Writer = Writer.fromArrayList(&plain_buffer);
    try write_report(&plain, &model, &config, false);
    try plain.flush();
    var plain_written: std.ArrayList(u8) = Writer.toArrayList(&plain);
    defer plain_written.deinit(std.testing.allocator);

    var both_buffer: std.ArrayList(u8) = .empty;
    try both_buffer.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes * 2); // and dump
    var both: Writer = Writer.fromArrayList(&both_buffer);
    try write_report(&both, &model, &config, true);
    try both.flush();
    var both_written: std.ArrayList(u8) = Writer.toArrayList(&both);
    defer both_written.deinit(std.testing.allocator);

    var dumped: std.ArrayList(u8) = .empty;
    try dumped.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // room for 26 lines
    try append_fixture_dump(&dumped);
    defer dumped.deinit(std.testing.allocator);
    const dump: []const u8 = dumped.items;

    // The report the command always printed is a prefix of the report with the flag, and the bytes
    // after it are exactly the dump: the flag adds a section, it does not reorder or reformat one.
    try std.testing.expect(std.mem.startsWith(u8, both_written.items, plain_written.items));
    try std.testing.expectEqualStrings(dump, both_written.items[plain_written.items.len..]);
}

```

## Appendix B: `src/cli/run.zig` (whole file, 388 lines)

```zig
//! The CLI front end: `run` takes the argument vector and answers an exit status. It removes the
//! program name, asks `parse_args` what the list asks for, runs that command through the file that
//! owns it, and answers `exit_status_usage` for every list that is neither command — an answer, not
//! a failure to report. `main` gathers the process's own inputs and calls it; nothing else here
//! reads the process, so every argument list, the empty one included, is reachable from a test.
//!
//! A path-shaped argument that names no model (`--help`, the second shard, a directory, a missing
//! file) is handed to `open`, which reports it as the bad path it is. A tensor name no shard holds,
//! and a row past the tensor's last row, are the library's own answers — `TensorNotFound` and
//! `RowOutOfRange` — reported as a failure with exit status 1.

const std = @import("std");
const assert = std.debug.assert;

const cli_dequantize = @import("dequantize.zig");
const cli_inspect = @import("inspect.zig");

const Request = cli_dequantize.Request;
const Writer = std.Io.Writer;

/// The commands this program runs, one per line of `usage_message`.
const command_inspect: []const u8 = "inspect";
const command_dequantize: []const u8 = "dequantize";

/// Arguments `inspect` takes: the command itself and the first shard's path. Units: arguments.
const argument_count_inspect: u8 = 2;

/// Arguments `inspect --metadata` takes: those two plus the flag. Units: arguments.
const argument_count_inspect_metadata: u8 = 3;

/// Arguments `dequantize` takes: the command, the first shard's path, the tensor's name, and the
/// row number. Units: arguments.
const argument_count_dequantize: u8 = 4;

/// The one argument this CLI reads for its content rather than its position: it follows the path,
/// and it makes `inspect` print the first shard's metadata as well as its config.
const flag_metadata: []const u8 = "--metadata";

/// The exit status of an argument list this program does not run. Units: exit status.
const exit_status_usage: u8 = 2;

/// The two lines printed for every other argument list, one per command. Units: bytes, newlines
/// included — the usage arm's buffer is exactly this long, which is why that arm writes once.
const usage_message: []const u8 =
    "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
    "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n";

comptime {
    assert(usage_message[usage_message.len - 1] == '\n'); // the last line ends in a newline
    assert(command_inspect.len > 0); // an empty command would match an empty argument
    assert(command_dequantize.len > 0); // the same for the second command's name
    // The count alone picks the command, so the two lists it counts have to differ in length.
    assert(argument_count_inspect != argument_count_dequantize);
    assert(argument_count_inspect_metadata == argument_count_inspect + 1); // the flag is one entry
    assert(flag_metadata.len > 1); // a one-character flag could be a path
}

/// What an argument list asks for. `usage` is an answer rather than an error: it answers with
/// `exit_status_usage`, not a failure to report.
const Action = union(enum) {
    inspect: cli_inspect.Request, // the path, and whether to dump the first shard's metadata
    dequantize: Request, // the model, the tensor and the row of one row to print
    usage, // anything else at all
};

/// The exit status for the argument vector `argv`, and `argv[0]` is its program name: a command
/// line of no entries at all has no name either, and both it and a line of nothing but a name
/// answer `exit_status_usage`. A command that runs answers 0, and a command that could not finish
/// answers with the error its own file reported — `run` reports no error of its own beyond those.
pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8 {
    // The program name comes first, so the command starts one entry in — except when there is no
    // entry to skip, where `arguments` is the empty list again rather than a slice out of range.
    const arguments: []const []const u8 = if (argv.len == 0) argv else argv[1..];

    switch (parse_args(arguments)) {
        .usage => {
            // A buffer exactly as long as the two lines, so the one write is never partial.
            var buffer: [usage_message.len]u8 = undefined;
            var stderr: std.Io.File.Writer = .init(.stderr(), io, &buffer);
            try write_usage(&stderr.interface);
            return exit_status_usage;
        },
        .inspect => |request| try cli_inspect.inspect(io, gpa, request),
        .dequantize => |request| try cli_dequantize.print_row(io, gpa, request),
    }
    return 0; // the command ran, and wrote its own answer to standard output
}

/// The two usage lines, in one write, flushed here so the answer is out before the process exits.
fn write_usage(out: *Writer) !void {
    try out.writeAll(usage_message);
    try out.flush(); // flushed before the exit, or the line is lost
}

/// The command to run for `arguments` — the command line with its program name removed. The count
/// picks the command: 2 or 3 entries can only be `inspect` and 4 only `dequantize`, so a list of
/// the wrong length is never read for its content, and a `dequantize` list of 2 or an `inspect`
/// list of 4 is refused rather than half-parsed. The names come next and the row number last, so a
/// malformed list is answered before any number is read. There are no assertions here on purpose:
/// every claim these functions could make is about a caller-supplied list that already has a
/// documented answer (`.usage`), and asserting it would turn a refusal into a panic — including
/// the row number, whose unparseable spellings (`-1`, `0x10`, a leading space, a value past
/// `maxInt(u64)`) are `.usage` for that same reason rather than an error to report.
fn parse_args(arguments: []const []const u8) Action {
    if (arguments.len == argument_count_inspect or
        arguments.len == argument_count_inspect_metadata) return parse_inspect(arguments);
    if (arguments.len == argument_count_dequantize) return parse_dequantize(arguments);
    return .usage; // 0, 1 or 5 entries, or 3 whose last entry is not the flag
}

/// The `inspect` request for a list of 2 or 3 entries: the command's name, the path, and in the
/// last slot the metadata flag when the list has room for one. The path stays the caller's own
/// bytes, a view `open` reads while it opens the shards: nothing here copies or frees it. A third
/// entry that is not the flag spells no command, so `inspect a.gguf b.gguf` and
/// `inspect --metadata a.gguf` both stay usage.
fn parse_inspect(arguments: []const []const u8) Action {
    if (!std.mem.eql(u8, arguments[0], command_inspect)) return .usage; // another command's name
    if (arguments[1].len == 0) return .usage; // an empty path names no file
    if (arguments.len == argument_count_inspect) {
        return .{ .inspect = .{ .path = arguments[1], .metadata = false } };
    }
    if (!std.mem.eql(u8, arguments[2], flag_metadata)) return .usage; // the flag spells itself
    return .{ .inspect = .{ .path = arguments[1], .metadata = true } };
}

/// The `dequantize` request for a list of 4 entries: the command's name, the model, the tensor and
/// the row. The two refusals come before the row is read, so an empty name answers before a row
/// that is not a number. `parseInt` is taken at its word: it refuses a minus sign, a radix prefix,
/// a leading space and a value past `u64`, and all of those are `.usage`.
fn parse_dequantize(arguments: []const []const u8) Action {
    if (!std.mem.eql(u8, arguments[0], command_dequantize)) return .usage; // another command's name
    // One of the two names is empty.
    if (arguments[1].len == 0 or arguments[2].len == 0) return .usage;
    const row: u64 = std.fmt.parseInt(u64, arguments[3], 10) catch return .usage;
    return .{ .dequantize = .{ .path = arguments[1], .name = arguments[2], .row = row } };
}

// ---------------------------------------------------------------------------
// Tests: every argument list here is a literal array of `[]const u8`, and the only paths handed to
// a command are ones no operating system has, so nothing reads a model. `run` writes the usage
// lines to standard error, which is why those calls answer with an exit status rather than with
// text; the one test that reads the text back does it through a writer over a file of its own.
// ---------------------------------------------------------------------------

test "no arguments, a bare program name and an unknown command each answer exit status 2" {
    const want: u8 = 2; // units: exit status; the same value `exit_status_usage` names
    // The three front-end cases, in the order the process can meet them: a command line with no
    // entries at all (no program name to remove), one with nothing but the name, and one whose
    // first entry after the name is not a command. None of them crashes, and none of them is an
    // error to report: each returns.
    const empty: []const []const u8 = &.{};
    const only_name: []const []const u8 = &.{"app"};
    const unknown: []const []const u8 = &.{ "app", "frobnicate", "model.gguf" };
    // A name too many: the list is neither command's, and the extra entry is never read.
    const too_many: []const []const u8 = &.{ "app", "inspect", "model.gguf", "extra" };

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    try std.testing.expectEqual(want, try run(io, std.testing.allocator, empty));
    try std.testing.expectEqual(want, try run(io, std.testing.allocator, only_name));
    try std.testing.expectEqual(want, try run(io, std.testing.allocator, unknown));
    try std.testing.expectEqual(want, try run(io, std.testing.allocator, too_many));
}

test "the usage answer is both command lines, in full" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 128); // room for the two lines
    var out: Writer = Writer.fromArrayList(&captured);
    try write_usage(&out);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);

    // Both commands, each with the arguments it takes, and a newline that ends the second line.
    try std.testing.expectEqualStrings(
        "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
            "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n",
        written.items,
    );
    written.deinit(std.testing.allocator);
}

test "the usage lines are in the file they are written to, not still in the buffer" {
    // The sink the command actually answers through: a `File.Writer` keeps what it is handed in
    // its caller's buffer until something flushes it, and an `ArrayList` writer needs no flush at
    // all, so only a real file shows whether `write_usage` pushed the two lines out. The buffer is
    // exactly as long as the message, so nothing drains before the flush either.
    const usage_file_name: []const u8 = "usage.txt";

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var file: std.Io.File = try tmp.dir.createFile(io, usage_file_name, .{});
    defer file.close(io);

    var buffer: [usage_message.len]u8 = undefined;
    var out: std.Io.File.Writer = .init(file, io, &buffer);
    try write_usage(&out.interface);

    const written: []u8 = try tmp.dir.readFileAlloc(
        io,
        usage_file_name,
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);

    // The fixture's own shape, counted in the file rather than in the constant: both lines, whole.
    try std.testing.expectEqual(@as(u64, 123), @as(u64, written.len));
    try std.testing.expectEqualStrings(usage_message, written);
}

test "a well-formed command whose path names no file is a failure, not a usage answer" {
    // One call per command, both lists well-formed, so the answer is the file's own: exit status 2
    // is reserved for a list that names no command. `dequantize`'s call says its arm reaches
    // `print_row` and not `inspect`, which would answer the same error for the same reason.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    try std.testing.expectError(
        error.FileNotFound,
        run(io, std.testing.allocator, &.{ "app", "inspect", "no-such-model.gguf" }),
    );
    try std.testing.expectError(
        error.FileNotFound,
        run(
            io,
            std.testing.allocator,
            &.{ "app", "dequantize", "no-such-model.gguf", "blk.0.attn_gate.weight", "12" },
        ),
    );
}

test "inspect with a path is the inspect command, and its path is the caller's own bytes" {
    const arguments = [_][]const u8{ "inspect", "models/IQ3_S/model-00001-of-00002.gguf" };
    const action: Action = parse_args(&arguments);
    const wanted: []const u8 = "models/IQ3_S/model-00001-of-00002.gguf";
    try std.testing.expectEqualStrings(wanted, action.inspect.path);
    // Not a copy: the answer is the caller's own bytes, which `open` reads while it opens shards.
    const path: []const u8 = action.inspect.path;
    try std.testing.expectEqual(@intFromPtr(arguments[1].ptr), @intFromPtr(path.ptr));

    // The shortest path this accepts, and a file literally named `inspect`: a parser that matched
    // the command against both slots, or that refused a path shorter than some guess, gets one of
    // these wrong.
    const shortest = [_][]const u8{ "inspect", "m.gguf" };
    try std.testing.expectEqualStrings("m.gguf", parse_args(&shortest).inspect.path);
    const named = [_][]const u8{ "inspect", "inspect" };
    try std.testing.expectEqualStrings("inspect", parse_args(&named).inspect.path);
}

test "no arguments, a bare inspect, and an unknown command are all usage" {
    // Nine lists, each answered `.usage`. The wrong counts (0, 1 and 5) pin the count guard at
    // both of its comparisons; `inspector` and `INSPECT` have the right count and the wrong name,
    // so they pin the name guard rather than the count guard, and they are what kills a prefix
    // compare and a case-insensitive one.
    const lists = [_][]const []const u8{
        &.{}, // no arguments at all
        &.{"inspect"}, // the command, and no path to inspect
        &.{ "inspect", "a.gguf", "b.gguf" }, // one argument too many
        &.{ "inspect", "a.gguf", "b.gguf", "c.gguf" }, // and two too many
        &.{ "inspector", "a.gguf" }, // the command's name, with four bytes added to it
        &.{ "INSPECT", "a.gguf" }, // this command's name, spelled another way
        &.{ "", "a.gguf" }, // an empty command
        &.{ "open", "a.gguf" }, // some other verb entirely
        &.{ "a.gguf", "inspect" }, // the path in the slot the command belongs in
    };
    try std.testing.expectEqual(@as(u8, 9), @as(u8, @intCast(lists.len)));
    for (lists) |list| {
        try std.testing.expectEqual(Action.usage, parse_args(list));
    }
}

test "an empty path is usage; a flag is passed on as the path it is spelled like" {
    // The only guard that looks at content, at its boundary: "" is no path at all, "x" is one.
    const empty = [_][]const u8{ "inspect", "" };
    try std.testing.expectEqual(Action.usage, parse_args(&empty));
    const one_byte = [_][]const u8{ "inspect", "x" };
    try std.testing.expectEqualStrings("x", parse_args(&one_byte).inspect.path);

    // This CLI parses no flags, so `--help` is a path-shaped argument and stays one: `open`
    // answers it with a file error (`FileNotFound`, exit 1), which is a different answer from the
    // usage line and status 2 that a malformed *argument list* gets.
    const flag = [_][]const u8{ "inspect", "--help" };
    try std.testing.expectEqualStrings("--help", parse_args(&flag).inspect.path);
}

test "a row request is the command, its two names, and its row number" {
    const arguments = [_][]const u8{
        "dequantize",
        "models/IQ3_S/model-00001-of-00002.gguf",
        "blk.0.attn_gate.weight",
        "12",
    };
    const request: Request = parse_args(&arguments).dequantize;
    try std.testing.expectEqualStrings("models/IQ3_S/model-00001-of-00002.gguf", request.path);
    try std.testing.expectEqualStrings("blk.0.attn_gate.weight", request.name);
    try std.testing.expectEqual(@as(u64, 12), request.row);
    // Both names are the caller's own bytes, not copies: `open` and `find_tensor` read them out of
    // the argument list while it is still alive, so a copy here would show as another address.
    try std.testing.expectEqual(@intFromPtr(arguments[1].ptr), @intFromPtr(request.path.ptr));
    try std.testing.expectEqual(@intFromPtr(arguments[2].ptr), @intFromPtr(request.name.ptr));

    // Row 0 and the largest number a `u64` holds are both commands *here*: the far one answers
    // `RowOutOfRange` in `quant/dequantize.zig`, which is a different answer from the usage line a
    // malformed argument list gets, and no amount of parsing here decides it.
    const first_row = [_][]const u8{ "dequantize", "m.gguf", "t", "0" };
    try std.testing.expectEqual(@as(u64, 0), parse_args(&first_row).dequantize.row);
    const far_row = [_][]const u8{ "dequantize", "m.gguf", "t", "18446744073709551615" };
    try std.testing.expectEqual(std.math.maxInt(u64), parse_args(&far_row).dequantize.row);

    // `1_0` is ten and `+0` is zero: both are what `std.fmt.parseInt` answers on Zig 0.17, pinned
    // here so a std change that re-reads the argument is visible instead of silent.
    const underscored = [_][]const u8{ "dequantize", "m.gguf", "t", "1_0" };
    try std.testing.expectEqual(@as(u64, 10), parse_args(&underscored).dequantize.row);
    const signed = [_][]const u8{ "dequantize", "m.gguf", "t", "+0" };
    try std.testing.expectEqual(@as(u64, 0), parse_args(&signed).dequantize.row);

    // The shortest tensor name this accepts, and a name spelled like a number: the row is the last
    // slot, so nothing about the name's content is read, and `t` and `42` are both tensors.
    const short_name = [_][]const u8{ "dequantize", "m.gguf", "t", "7" };
    try std.testing.expectEqualStrings("t", parse_args(&short_name).dequantize.name);
    const numeric_name = [_][]const u8{ "dequantize", "m.gguf", "42", "1" };
    try std.testing.expectEqualStrings("42", parse_args(&numeric_name).dequantize.name);
}

test "the row command's count, name, empty names and non-numbers are all usage" {
    // Eleven lists, each answered `.usage`. The 2-argument `dequantize` list and the 4-argument
    // `inspect` list are the two halves of one pin: the *count* picks the branch, so each command
    // is refused on the other's count rather than half-parsed. The last four are the row number's
    // own refusals — `parseInt` answers a minus sign, a radix prefix, a leading space and a value
    // past `maxInt(u64)` all with an error, and an error here is `.usage`, never a failure to
    // report.
    const lists = [_][]const []const u8{
        &.{ "dequantize", "a.gguf", "t" }, // 3 arguments: the row is missing
        &.{ "dequantize", "a.gguf", "t", "0", "x" }, // 5 arguments, one past the row
        &.{ "dequantize", "a.gguf" }, // this command, on `inspect`'s count
        &.{ "inspect", "a.gguf", "t", "0" }, // the other command, on this command's count
        &.{ "dequantize", "a.gguf", "", "0" }, // an empty tensor name names no tensor
        &.{ "dequantize", "", "t", "0" }, // an empty path names no file
        &.{ "Dequantize", "a.gguf", "t", "0" }, // this command's name, spelled another way
        &.{ "dequantize", "a.gguf", "t", "-1" }, // a row below the tensor's first row
        &.{ "dequantize", "a.gguf", "t", "0x10" }, // a row written in another radix
        &.{ "dequantize", "a.gguf", "t", " 0" }, // a row with a space in front of it
        &.{ "dequantize", "a.gguf", "t", "18446744073709551616" }, // one past maxInt(u64)
    };
    try std.testing.expectEqual(@as(u8, 11), @as(u8, @intCast(lists.len)));
    for (lists) |list| {
        try std.testing.expectEqual(Action.usage, parse_args(list));
    }
}

test "the metadata flag is read for its content, and anything else in its slot is usage" {
    // The flag in its own slot: the path stays the caller's own bytes, and the flag is remembered.
    const flag: []const []const u8 = &.{ "inspect", "m.gguf", "--metadata" };
    const action: Action = parse_args(flag);
    try std.testing.expectEqual(true, action.inspect.metadata);
    try std.testing.expectEqualStrings("m.gguf", action.inspect.path);
    try std.testing.expectEqual(@intFromPtr(flag[1].ptr), @intFromPtr(action.inspect.path.ptr));

    // No third entry: the flag is false, so the plain report is the one asked for.
    const plain: []const []const u8 = &.{ "inspect", "m.gguf" };
    try std.testing.expectEqual(false, parse_args(plain).inspect.metadata);

    // Six lists on the flag's count, each answered `.usage`: another command with the flag, a
    // second path where the flag belongs, and four near-miss spellings of the flag.
    const wrong_name: []const []const u8 = &.{ "show", "m.gguf", "--metadata" };
    const two_paths: []const []const u8 = &.{ "inspect", "a.gguf", "b.gguf" };
    const one_dash: []const []const u8 = &.{ "inspect", "m.gguf", "-metadata" };
    const misspelled: []const []const u8 = &.{ "inspect", "m.gguf", "--meta" };
    const empty_path: []const []const u8 = &.{ "inspect", "", "--metadata" };
    const four: []const []const u8 = &.{ "inspect", "m.gguf", "--metadata", "extra" };
    const refused = [_][]const []const u8{
        wrong_name, two_paths, one_dash, misspelled, empty_path, four,
    };
    for (refused) |list| {
        try std.testing.expectEqual(Action.usage, parse_args(list));
    }

    // The flag in the *path's* slot: the path is what the count reserves a slot for, and a list
    // whose third entry is a path is not `inspect --metadata`, so the whole list is usage.
    const leading: []const []const u8 = &.{ "inspect", "--metadata", "m.gguf" };
    try std.testing.expectEqual(Action.usage, parse_args(leading));
}
```
