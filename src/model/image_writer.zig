//! The one writer of a whole synthetic model image: the metadata entries, one tensor info per row
//! of a tensor table, and the aligned data section those offsets price. The metadata entries are
//! `testing.zig`'s rows, written by its entry writers; the tensor table is this file's. Tests are
//! its only callers -- `cli/forward_test.zig` and `model/weights_test.zig` build their fixtures on
//! it, and `cli/forward.zig` takes the tiny mixer's counts from here.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the writer of the whole image
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule

const model_testing = @import("testing.zig"); // test-only: the metadata entries an image carries
const weights = @import("weights.zig"); // test-only: the struct the tiny mixer's counts fill

const Value = gguf_metadata.Value;
const Spec = model_testing.Spec;
const Array_spec = model_testing.Array_spec;
const Array_elements = model_testing.Array_elements;
const write_entry = model_testing.write_entry;
const write_array_entry = model_testing.write_array_entry;

// --- One whole synthetic model image: metadata, tensor infos, aligned tensor data -------------

/// The width of the only element type a model image holds: every image tensor is `f32`.
/// Units: bytes per element.
const image_f32_bytes: u64 = 4;

/// Test helper: the counts of a tiny DeltaNet mixer, as `model/weights.zig` prices them: an
/// embedding of 2, a convolution of 6 channels of 2 taps, one state matrix of 2 by 2, a time-step
/// rank of 1 and one value head of 2. The `cli` tests run a mixer over these counts.
pub const tiny_mixer: weights.Derived = blk: {
    var derived: weights.Derived = std.mem.zeroes(weights.Derived);
    derived.n_embd = 2;
    derived.conv_columns = 6;
    derived.value_dim = 2;
    derived.state_size = 2;
    derived.time_step_rank = 1;
    derived.conv_kernel = 2;
    break :blk derived;
};

/// Test helper: `tiny_mixer` with the counts a model that injects PLE fills: four hyper-connection
/// streams, a per-layer embedding as wide as the model's own embedding, and a convolution of three
/// taps. `model_ple.shape` prices one gathered row per head over `ple_dim` values.
/// `bind_ple_table` asks for a table storing at least `ple_rows_min` rows; a row it then reaches
/// past the bytes that tensor came with is `error.RowOutOfRange` from
/// `quant/dequantize.zig`'s `dequantize_rows`, whose bound is a byte length, not a row count. The
/// walk fixture below declares the head these counts stand for.
pub const tiny_ple: weights.Derived = blk: {
    var derived: weights.Derived = tiny_mixer;
    derived.hc = 4; // units: hyper-connection streams, one gate score for each
    derived.hc_dim = 8; // units: values in the wide row, `n_embd` times `hc`
    derived.ple_dim = 2; // `embedding_length_per_layer_input`, the width of one gathered row
    derived.ple_conv_kernel = 3; // `ple_conv_kernel`, the tap count of the convolution
    derived.ple_rows_min = 7; // rows the table the head gathers from holds at least
    break :blk derived;
};

/// One tensor of a model image: the name `model/weights.zig` looks up, the dimensions
/// `gguf/tensor_info.zig` stores, and the bytes its data section holds. `rank` is how many of the
/// four the file declares; the real model stores a head norm as one dimension and a projection as
/// two, and every slot past the rank holds one, as `tensor_info.zig`'s reader leaves it.
pub const Image_row = struct {
    name: []const u8,
    dims: [4]u64,
    bytes: []const u8,
    rank: u8 = 4,
};

/// A whole synthetic model: the metadata entries and the array entries in the order the file holds
/// them, the tensor table in the order its data section holds them, and the alignment every tensor
/// starts at. No `entries` and no `arrays` is a model that declares no metadata at all, which is
/// what a test handing `weights.zig`'s binder its own `Config` writes.
pub const Image = struct {
    entries: []const Spec,
    arrays: []const Array_spec,
    tensors: []const Image_row,
    alignment_bytes: u32,
};

/// Test helper: the offset a tensor starts at when the data section has used `used` bytes: the next
/// multiple of `alignment_bytes`, which is `gguf/tensor_info.zig`'s `data_start` rule with the
/// alignment this file declares. Units: bytes.
pub fn image_data_start(used: u64, alignment_bytes: u32) u64 {
    assert(alignment_bytes >= 1); // Precondition: a file declares an alignment, never zero
    const start: u64 = gguf_tensor_info.data_start(used, alignment_bytes);
    assert(start >= used); // Postcondition: rounding up never moves a tensor backwards
    return start;
}

/// Test helper: the bytes one row's four dimensions price, and the bytes it holds agree.
/// Units: bytes.
fn image_row_bytes(row: Image_row) u64 {
    assert(row.rank >= 1 and row.rank <= 4); // the file declares 1 to 4 dimensions
    assert(row.dims[0] >= 1 and row.dims[1] >= 1); // a stored dimension holds an element
    assert(row.dims[2] >= 1 and row.dims[3] >= 1); // ... and so does each of the other two
    var elements: u64 = 1;
    for (row.dims) |dimension| elements *= dimension;
    const bytes: u64 = elements * image_f32_bytes; // units: the row's own width in the section
    assert(@as(u64, row.bytes.len) == bytes); // Paired: the bytes hold the whole tensor
    return bytes;
}

/// Test helper: bytes the data section of `tensors` holds: every row placed after the aligned end
/// of the one before it. Units: bytes.
pub fn image_data_bytes(tensors: []const Image_row, alignment_bytes: u32) u64 {
    @setEvalBranchQuota(20000); // the comptime walk over the widest image's rows
    assert(tensors.len > 0); // a table of no tensors places no section at all
    var used: u64 = 0; // units: bytes of the section the walk has placed
    for (tensors) |row| used = image_data_start(used, alignment_bytes) + image_row_bytes(row);
    assert(used >= @as(u64, tensors.len) * image_f32_bytes); // every row weighs a value at least
    return used;
}

/// Test helper: the whole model image `image` describes, as the bytes `gguf/file.zig`'s `parse`
/// takes: the metadata entries, then one tensor info per row of the table at its own aligned
/// offset, then the data section those offsets price. `scratch` holds that section while it is
/// assembled, and the answer views `buffer`, which the caller keeps alive.
pub fn image_file(
    buffer: []u8,
    scratch: []u8,
    image: Image,
) gguf_builder.Error![]const u8 {
    assert(image.tensors.len > 0); // Precondition: a model with no tensors walks no section
    const entries: u64 = image.entries.len + image.arrays.len; // units: metadata entries
    const section_bytes: u64 = image_data_bytes(image.tensors, image.alignment_bytes);
    assert(@as(u64, scratch.len) >= section_bytes); // Precondition: the scratch holds the section

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(
        buffer,
        image.tensors.len,
        entries,
    );
    for (image.entries) |entry| try write_entry(&builder, entry.key, entry.value);
    for (image.arrays) |entry| try write_array_entry(&builder, entry.key, entry.elements);
    assert(builder.metadata_written == entries); // one entry written per row of the two tables

    @memset(scratch[0..section_bytes], 0); // the gaps between aligned rows hold nothing
    var used: u64 = 0; // units: bytes of the section the walk has placed
    for (image.tensors) |row| {
        const start: u64 = image_data_start(used, image.alignment_bytes);
        try builder.add_tensor(row.name, row.dims[0..row.rank], .f32, start);
        @memcpy(scratch[start..][0..row.bytes.len], row.bytes);
        used = start + image_row_bytes(row);
    }
    assert(builder.tensors_written == image.tensors.len); // one info per row of the table
    assert(used == section_bytes); // the offsets and the section are the same walk
    return builder.finish(image.alignment_bytes, scratch[0..section_bytes]);
}

/// Test helper: `blk.<layer>.<leaf>`, the name `model/weights.zig`'s `name_of` builds for a block.
/// `layer` is written as digits, because that is how the name holds them.
pub fn image_name(comptime layer: []const u8, comptime leaf: []const u8) []const u8 {
    return "blk." ++ layer ++ "." ++ leaf;
}

/// Test helper: the bytes of an `f32` tensor of `values` elements that weighs nothing.
pub fn image_zeros(comptime values: u64) [values * image_f32_bytes]u8 {
    return @splat(0);
}

/// Test helper: a row of `columns` by `rows` `f32` values, every one zero.
pub fn zero_row(
    comptime name: []const u8,
    comptime columns: u64,
    comptime rows: u64,
) Image_row {
    const row: Image_row = .{
        .name = name,
        .dims = .{ columns, rows, 1, 1 },
        .bytes = &image_zeros(columns * rows),
    };
    assert(@as(u64, row.bytes.len) > 0); // a row of at least one element weighs at least one
    assert(image_row_bytes(row) == row.bytes.len); // the four dimensions price exactly those bytes
    return row;
}

// --- the tests of the writer above ------------------------------------------------------------

/// Test helper: the alignment of the image these tests write. Units: bytes.
const probe_alignment: u32 = 32;

/// Test helper: the bytes the three rows below hold, each filled with a byte of its own so a byte
/// that lands in the wrong row shows as a different value. Units: bytes, 24, 40 and 52.
const probe_alpha_bytes: [24]u8 = @splat(0xa1);
const probe_beta_bytes: [40]u8 = @splat(0xb2);
const probe_gamma_bytes: [52]u8 = @splat(0xc3);

/// Test helper: a tensor table of unequal rows, the first two ending off the alignment so the
/// section holds padding after them. The last row is the rank-1 head norm: its four dimensions
/// price its bytes, but the file declares only the first of them.
const probe_rows = [_]Image_row{
    .{ .name = "alpha.weight", .dims = .{ 3, 2, 1, 1 }, .bytes = &probe_alpha_bytes },
    .{ .name = "beta.weight", .dims = .{ 5, 2, 1, 1 }, .bytes = &probe_beta_bytes },
    .{
        .name = "attn_q_norm.weight",
        .dims = .{ 13, 1, 1, 1 },
        .bytes = &probe_gamma_bytes,
        .rank = 1,
    },
};

/// Test helper: the same table with the middle row's bytes four bytes short of the dimensions it
/// stores (one element of `f32`), and the same again four bytes over. Both are refused; they are
/// here to be seen being refused.
const probe_rows_beta_short = [_]Image_row{
    probe_rows[0],
    .{ .name = "beta.weight", .dims = .{ 5, 2, 1, 1 }, .bytes = &probe_beta_short_bytes },
    probe_rows[2],
};
const probe_rows_beta_long = [_]Image_row{
    probe_rows[0],
    .{ .name = "beta.weight", .dims = .{ 5, 2, 1, 1 }, .bytes = &probe_beta_long_bytes },
    probe_rows[2],
};
const probe_beta_short_bytes: [36]u8 = @splat(0xb2);
const probe_beta_long_bytes: [44]u8 = @splat(0xb2);

/// Test helper: the offsets the table above prices, counted from the start of the data section.
/// Units: bytes: 24 then 8 of padding, 40 then 24 of padding, 52.
const probe_offsets = [_]u64{ 0, 32, 96 };

/// Test helper: bytes in the data section those three rows price. Units: bytes.
const probe_section_bytes: u64 = 148;

/// Test helper: the room the image of `probe_rows` needs, and no more: `probe_parse` asserts the
/// writer's answer fills it. Units: bytes — the header, the two metadata tables, the tensor table
/// and the data section the offsets price.
const probe_buffer_bytes: u64 = 468;

/// Test helper: the image's metadata: one scalar entry, which `gguf/file.zig` reads back as the
/// file's alignment, and one array entry, so both metadata tables are written and read.
const probe_entries = [_]Spec{
    .{ .key = "general.alignment", .value = .{ .uint32 = probe_alignment } },
};
const probe_array_elements = [_]i32{ 2, 1, 1, 0 };
const probe_arrays = [_]Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &probe_array_elements },
    },
};

/// Test helper: the bytes those four `int32` elements take in the file: little-endian, in order.
/// Units: bytes, four per element.
const probe_array_bytes = [_]u8{ 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 };

/// Test helper: the image of `probe_rows` written into the caller's two buffers.
fn probe_file(buffer: []u8, scratch: []u8) ![]const u8 {
    assert(probe_rows[0].bytes.len < probe_rows[1].bytes.len); // the fixture's point: the rows
    assert(probe_rows[1].bytes.len < probe_rows[2].bytes.len); // hold three different sizes
    return image_file(buffer, scratch, .{
        .entries = &probe_entries,
        .arrays = &probe_arrays,
        .tensors = &probe_rows,
        .alignment_bytes = probe_alignment,
    });
}

/// Test helper: the image above built and parsed back by `gguf/file.zig`. The caller keeps both
/// buffers alive as long as it holds the `File`, whose names and values view them.
fn probe_parse(allocator: std.mem.Allocator, buffer: []u8, scratch: []u8) !gguf.File {
    const bytes: []const u8 = try probe_file(buffer, scratch);
    assert(@as(u64, bytes.len) == @as(u64, buffer.len)); // the image fills its buffer exactly
    return gguf.parse(allocator, bytes);
}

test "the image writer puts every tensor at the offset its own table prices" {
    var buffer: [probe_buffer_bytes]u8 = @splat(0xa5); // an unwritten byte still reads 0xa5 here
    var scratch: [probe_section_bytes]u8 = undefined; // padding is written, never left over
    var file: gguf.File = try probe_parse(std.testing.allocator, &buffer, &scratch);
    defer gguf.deinit(&file, std.testing.allocator);

    try std.testing.expectEqual(@as(u64, probe_offsets.len), file.tensors.len);
    try std.testing.expectEqual(@as(u64, probe_entries.len + probe_arrays.len), file.entries.len);
    try std.testing.expectEqual(probe_alignment, file.alignment); // the scalar entry was read back
    const written: ?Value = gguf.find_metadata(&file, "qwen4exp.rope.dimension_sections");
    try std.testing.expect(written != null); // and so was the array entry
    const array: gguf_metadata.Array = written.?.array;
    try std.testing.expectEqual(@as(u64, 4), array.count); // one element per value written
    try std.testing.expectEqual(gguf_metadata.ValueType.int32, array.element_type); // as written
    try std.testing.expectEqualSlices(u8, &probe_array_bytes, array.bytes); // little-endian

    var previous_end: u64 = 0; // units: bytes of the section already read back
    for (file.tensors, probe_offsets, probe_rows) |info, offset, row| {
        try std.testing.expectEqualStrings(row.name, info.name);
        try std.testing.expectEqual(offset, info.offset); // a literal, not a second walk
        try std.testing.expectEqual(@as(u8, row.rank), info.dimension_count); // as many as declared
        const size: u64 = try gguf_tensor_info.byte_count(&info);
        try std.testing.expectEqual(@as(u64, row.bytes.len), size); // its own dimensions price it
        const placed: []const u8 = file.bytes[file.data_start + info.offset ..][0..size];
        try std.testing.expectEqualSlices(u8, row.bytes, placed); // the row's bytes, and only they
        // Padding sits between the end of the row before and this offset, and it holds nothing.
        for (file.bytes[file.data_start + previous_end .. file.data_start + info.offset]) |pad| {
            try std.testing.expectEqual(@as(u8, 0), pad);
        }
        previous_end = info.offset + size;
    }
    // The last row is the rank-1 head norm, the way the model file stores one: the file declares
    // its single dimension, and the reader leaves 1 in the three slots it did not declare.
    const norm: gguf_tensor_info.TensorInfo = file.tensors[2];
    try std.testing.expectEqualStrings("attn_q_norm.weight", norm.name);
    try std.testing.expectEqual(@as(u8, 1), norm.dimension_count); // the rank the row asked for
    try std.testing.expectEqual(@as(u64, 13), norm.dimensions[0]); // the one declared dimension
    for (norm.dimensions[1..]) |slot| {
        try std.testing.expectEqual(@as(u64, 1), slot); // past the rank: 1, never 13
    }
    // The last row ends at the last byte of the file: nothing trails the section.
    try std.testing.expectEqual(@as(u64, file.bytes.len), file.data_start + previous_end);
}

test "the section the offsets price is the section the file holds" {
    var buffer: [probe_buffer_bytes]u8 = @splat(0xa5);
    var scratch: [probe_section_bytes]u8 = undefined;
    var file: gguf.File = try probe_parse(std.testing.allocator, &buffer, &scratch);
    defer gguf.deinit(&file, std.testing.allocator);

    // The end of the last tensor, measured out of the infos the file itself holds.
    var last_end: u64 = 0; // units: bytes from the start of the data section
    for (file.tensors) |info| {
        const end: u64 = info.offset + try gguf_tensor_info.byte_count(&info);
        if (end > last_end) last_end = end; // the farthest end of the infos read so far
    }
    const priced: u64 = image_data_bytes(&probe_rows, probe_alignment);
    try std.testing.expectEqual(probe_section_bytes, priced); // the table's own pricing
    try std.testing.expectEqual(probe_section_bytes, last_end); // one walk, not two that drifted
    try std.testing.expectEqual(probe_section_bytes, @as(u64, file.bytes.len) - file.data_start);
}

/// Test helper: the section of a table whose middle row's bytes fall short of its dimensions.
fn price_beta_short() void {
    _ = image_data_bytes(&probe_rows_beta_short, probe_alignment);
}

/// Test helper: the same, for the row whose bytes run past its dimensions.
fn price_beta_long() void {
    _ = image_data_bytes(&probe_rows_beta_long, probe_alignment);
}

/// Test helper: `probe` in a forked child, and an assert that the child died on a signal rather
/// than answering. The guards of this writer are `assert`s, and a fired assert takes the whole
/// test binary down with it, so a child is the only place one can be seen to fire: it allocates
/// nothing, prints nothing, and reaches the exit call only when `probe` returned.
fn probe_aborts(comptime probe: fn () void) void {
    const pid: u64 = std.os.linux.fork();
    if (pid == 0) {
        probe(); // the guard fires here, and the signal it raises ends the child
        std.os.linux.exit_group(0);
    }
    assert(pid > 0); // Precondition: a child id, never a negated errno
    var status: i32 = 0; // units: the wait status; its low 7 bits name the signal
    _ = std.os.linux.waitpid(@intCast(pid), &status, 0);
    assert(status & 0x7f != 0); // ended by a signal: the guard was there to fire
    assert(status >> 8 == 0); // and it never reached the exit, which sets the high byte
}

test "a row whose bytes do not fill its dimensions is refused" {
    probe_aborts(price_beta_short); // 36 bytes against the 40 its dimensions price
    probe_aborts(price_beta_long); // 44 bytes against the same 40
}
