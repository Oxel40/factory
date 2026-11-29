//! The `inspect` command: open every shard of a model, read the first shard's hyperparameters, and
//! print the report — architecture, shard count, tensor count over all shards, every `Config`
//! field, and the bytes of tensor data per tensor type in GiB, largest first. With `--metadata`,
//! one line per metadata key of the first shard follows that report.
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

/// What `inspect` is asked for: the first shard's path, and whether to print that shard's metadata
/// as well as its config.
pub const Request = struct {
    path: []const u8,
    metadata: bool,
};

/// `app inspect`: open every shard, read the first shard's config, print the report -- and, when
/// `request.metadata` asks for it, one line per metadata key of that shard as well.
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
    const bytes: []const u8 = try builder.finish(dump_alignment_bytes, &.{});
    // The fixture's own size, counted in the bytes the writer built: the header, 26 entries, and
    // no tensor info.
    try std.testing.expectEqual(@as(u64, 960), @as(u64, bytes.len));
    return bytes;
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

test "every section of the report reaches the writer, in the report's own order" {
    // A model of three tensors of three types and two metadata entries, so each of the report's
    // sections has a line of its own to print: the prefix pins the counts and the first config
    // line, the suffix pins the last config line, the whole type table and the whole dump, and the
    // count pins how many lines there are between them. A count line that is never printed, a
    // total that collects nothing, or a config printed after the table fails one of the three.
    const q4_k_info: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 2 rows × 144 = 288
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 8 blocks × 34 = 272
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 2 × 110 × 3 = 660
    var tensors = [_]TensorInfo{ q4_k_info, q8_0_info, iq3_s_info };
    var entries = [_]Entry{
        .{ .key = "report.u32", .value = .{ .uint32 = 4294967295 } },
        .{
            .key = "report.pair",
            .value = .{ .array = .{
                .element_type = .uint8,
                .count = 2,
                .bytes = &.{ 0, 255 },
            } },
        },
    };

    var model: ModelFiles = .{};
    model.files[0] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &entries,
        .tensors = &tensors,
    };
    model.shard_count = 1; // the one shard whose tensors and entries the report reads
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 48; // the config's first line, and its only non-zero field

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, dump_buffer_bytes); // the whole report
    var out: Writer = Writer.fromArrayList(&captured);
    try write_report(&out, &model, &config, true);
    try out.flush();
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer written.deinit(std.testing.allocator);

    try std.testing.expect(std.mem.startsWith(
        u8,
        written.items,
        "architecture = qwen4exp\nshard_count = 1\ntensor_count = 3\nblock_count = 48\n",
    ));
    try std.testing.expect(std.mem.endsWith(
        u8,
        written.items,
        "indexer_top_k = 0\n" ++
            "iq3_s = 0.00 GiB\nq4_k = 0.00 GiB\nq8_0 = 0.00 GiB\n" ++
            "report.u32: u32 = 4294967295\nreport.pair: [u8; 2] = 0, 255\n",
    ));
    // 3 counts, 25 config fields, 3 type rows and 2 entries: a section printed twice, or a row
    // that printed nothing, lands on this number.
    try std.testing.expectEqual(@as(u64, 33), @as(u64, std.mem.count(u8, written.items, "\n")));
}
