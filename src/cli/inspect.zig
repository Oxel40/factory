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

const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture shard's writer
const gguf_file = @import("../gguf/file.zig"); // test-only: the alignment the fixture shards use
const gguf_header = @import("../gguf/header.zig");
const gguf_model = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig");
const gguf_tensor_type = @import("../gguf/tensor_type.zig");
const model_config = @import("../model/config.zig");

const Config = model_config.Config;
const ModelFiles = gguf_model.ModelFiles;
const TensorInfo = gguf_tensor_info.TensorInfo;
const TensorType = gguf_tensor_type.TensorType;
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

/// Every `Config` field, one per line, as `name = value`. The names come from the struct itself,
/// so a field added to `Config` is printed without editing this function — and the count below
/// says it was printed.
fn print_config(out: *Writer, config: *const Config) !void {
    var printed: u8 = 0; // units: lines
    inline for (@typeInfo(Config).@"struct".field_names) |name| {
        // `{d}` is decimal for `u32` and for `f32`: a field of any other type is a format error
        // at compile time, never a line printed wrong.
        try out.print("{s} = {d}\n", .{ name, @field(config, name) });
        printed += 1;
    }
    assert(printed == 25); // the 25 hyperparameters of `docs/ROADMAP.md`, counted as printed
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
pub fn inspect(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void {
    var model: ModelFiles = try gguf_model.open(io, allocator, path);
    defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
    assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.
    // The 26 entries of this model are in the first shard, and `open` puts shard 1 in slot 0.
    const config: Config = try model_config.from_metadata(&model.files[0]);

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const out: *Writer = &stdout.interface;

    // The architecture is the one `from_metadata` proved the file declares: it refuses any file
    // whose `general.architecture` entry says otherwise, so this prints the model's own name.
    try out.print("architecture = {s}\n", .{model_config.architecture_name});
    try out.print("shard_count = {d}\n", .{model.shard_count});
    try out.print("tensor_count = {d}\n", .{count_tensors(&model)});
    try print_config(out, &config);

    var totals: TypeTotals = .{};
    try collect_type_bytes(&totals, &model);
    sort_type_bytes(&totals);
    try print_type_bytes(out, &totals);
    try out.flush(); // the whole report is buffered until here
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
        inspect(io, std.testing.allocator, "no-such-model.gguf"),
    );
    // A directory is a path-shaped argument too, and `open` reads it as the bad path it is.
    try std.testing.expectError(error.IsDir, inspect(io, std.testing.allocator, "."));
}

/// The one tensor of the fixture shard built by `build_shard` below, and that shard's name. Units
/// of `fixture_row_elements`: elements in that tensor's row.
const fixture_tensor_name: []const u8 = "t";
const fixture_row_elements: u64 = 12;
const fixture_shard_name: []const u8 = "model.gguf";

/// Where `std.testing.tmpDir` writes, relative to the process's working directory
/// (`std/testing.zig`, `tmpDir`), and the directory `gguf/model_files.zig`'s `open` resolves a
/// path against: the same working directory. Joining these names the file a test just wrote.
const tmp_subdirectory: []const u8 = ".zig-cache/tmp";

/// Test helper: the whole one-shard model of the test below, built into `buffer` by
/// `gguf/builder.zig`: the 24-byte header, no metadata entries, one F32 tensor info of
/// `fixture_row_elements` elements at offset 0, padding out to the default alignment, then the
/// tensor's own bytes. A file with no `split.count` entry is a model of one shard, so `open` opens
/// this path and no other, and a file with no metadata entries has no `general.architecture`.
fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    // Precondition: F32 prices four bytes an element, so this is the whole data section.
    assert(@as(u64, data.len) == fixture_row_elements * 4);
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 0);
    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
    return builder.finish(gguf_file.alignment_default, data);
}

test "the shard a report is read from is unregistered even when the config is refused" {
    // The whole front end of the command over bytes this repository wrote: `open` maps and parses
    // the shard, and `from_metadata` refuses it for the architecture key it never holds — so the
    // report is never printed and nothing here touches standard output, while `close` has been
    // armed by then and runs on the way out. The testing allocator does the asserting: the parsed
    // shard's tensor array is allocated by `parse` and freed only by that `close`, so an `inspect`
    // that leaves the model registered shows up as a leak in this test.
    var data: [fixture_row_elements * 4]u8 = undefined;
    var shard_buffer: [1024]u8 = undefined;
    const shard_bytes: []const u8 = try build_shard(&shard_buffer, &data);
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
    try tmp.dir.writeFile(io, .{ .sub_path = fixture_shard_name, .data = shard_bytes });
    var path_buffer: [128]u8 = undefined;
    const path: []const u8 = try std.fmt.bufPrint(
        &path_buffer,
        "{s}/{s}/{s}",
        .{ tmp_subdirectory, &tmp.sub_path, fixture_shard_name },
    );

    try std.testing.expectError(
        error.MissingKey,
        inspect(io, std.testing.allocator, path),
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

test "the report prints every Config field, in the order the struct declares them" {
    // The fixture is the whole `Config`, with two fields set to values that print differently from
    // the rest: a `u32` of 48 and an `f32` of 0.5. `{d}` prints an `f32` zero as `0` and 0.5 as
    // `0.5`, so these 25 lines are what the function writes, name for name.
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 48; // the first field, and the only non-zero `u32`
    config.layer_norm_rms_epsilon = 0.5; // the only non-zero `f32`

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 1024); // room for 25 short lines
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
