//! The one entry point a tensor row's bytes go through on their way to f32. `dequantize` prices
//! a row with `gguf/tensor_type.zig`, refuses a byte count that is not that price, and hands it
//! to the dequantizer of its own format. Every format reaches f32 through here, so the size
//! relation of `row_bytes` is checked once rather than once per format, and a format whose
//! dequantizer does not exist yet answers instead of doing nothing.
//!
//! The row functions of `quant/float.zig` are what the ops area will call directly once it has
//! priced a row itself; this is the entry point that has not priced anything yet.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");

const TensorType = tensor_type_module.TensorType;

/// The f32 values of one contiguous tensor row, written to `out`.
///
/// `blocks` must be exactly `row_bytes(tensor_type, out.len)` bytes, else `error.SizeMismatch`. A
/// row length that is not a whole number of blocks is `error.NotBlockAligned`, and one past
/// `row_elements_max` is `error.TooManyElements`: both are answers of `row_bytes`, and both are
/// given before `blocks` is read at all. A format with no dequantizer yet is
/// `error.UnsupportedTensorType`, which is the answer for a whole tensor rather than a partial
/// one: `out` is left untouched by a refusal. Nothing is allocated and no view of `blocks`
/// outlives the call, so `blocks` may be a window into a mapped shard instead of a copy of one.
pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void {
    // No assertion here: every claim this function could make about its arguments is already a
    // documented error answer below, and asserting one would turn a refusal into a panic. The
    // claims that do not depend on caller-supplied values are the comptime block at the end.
    const expected_bytes: u64 = try tensor_type_module.row_bytes(tensor_type, out.len);
    if (blocks.len != expected_bytes) return error.SizeMismatch;
    switch (tensor_type) {
        .f32 => float.dequantize_f32(blocks, out),
        .f16 => float.dequantize_f16(blocks, out),
        .bf16 => float.dequantize_bf16(blocks, out),
        else => return error.UnsupportedTensorType,
    }
}

comptime {
    // `float.zig` and `tensor_type.zig` hold the same widths in two tables; each float format's
    // block is one element, so its element width is its block width. An unimplemented format is
    // priced the same way, so `dequantize` compares byte counts before it refuses the format.
    assert(float.f32_element_bytes == tensor_type_module.block_bytes(.f32));
    assert(float.f16_element_bytes == tensor_type_module.block_bytes(.f16));
    assert(float.bf16_element_bytes == tensor_type_module.block_bytes(.bf16));
    assert(tensor_type_module.block_elements(.f32) == 1);
    assert(tensor_type_module.block_elements(.f16) == 1);
    assert(tensor_type_module.block_elements(.bf16) == 1);
}

/// Bytes of the widest row buffer a test here needs: one block of the widest block in the table,
/// which holds a whole row of any format whose rows are one block long. Units: bytes.
const fixture_block_bytes: u32 = tensor_type_module.block_bytes_max;

comptime {
    assert(fixture_block_bytes == 210); // Q6_K, the widest block of the 13
    assert(tensor_type_module.block_bytes(.q6_k) == 210);
}

test "blocks one byte short, or one byte long, are refused for every supported format" {
    var blocks: [fixture_block_bytes]u8 = undefined;
    var values: [8]f32 = undefined;

    // Four F16 elements cost eight bytes: that row is taken, and both of its neighbours are not.
    try dequantize(.f16, blocks[0..8], values[0..4]);
    const f16_short = dequantize(.f16, blocks[0..7], values[0..4]);
    const f16_long = dequantize(.f16, blocks[0..9], values[0..4]);
    try std.testing.expectError(error.SizeMismatch, f16_short);
    try std.testing.expectError(error.SizeMismatch, f16_long);

    // F32: one element prices four bytes, and two elements price eight. A block section of three
    // bytes and one of four are both the wrong count for the row asked for.
    const f32_short = dequantize(.f32, blocks[0..3], values[0..1]);
    const f32_long = dequantize(.f32, blocks[0..4], values[0..2]);
    try std.testing.expectError(error.SizeMismatch, f32_short);
    try std.testing.expectError(error.SizeMismatch, f32_long);

    // BF16: two elements price four bytes, so one byte and five are both refused.
    const bf16_short = dequantize(.bf16, blocks[0..1], values[0..2]);
    const bf16_long = dequantize(.bf16, blocks[0..5], values[0..2]);
    try std.testing.expectError(error.SizeMismatch, bf16_short);
    try std.testing.expectError(error.SizeMismatch, bf16_long);
}

test "a format with no dequantizer yet is refused at its exact row size" {
    // One whole block of each of the ten formats with no dequantizer: elements and bytes come
    // from the table of `gguf/tensor_type.zig`, so every row here is exactly `row_bytes` of its
    // format and only the dispatch can refuse it.
    const Case = struct { kind: TensorType, elements: u32, bytes: u32 };
    const cases = [_]Case{
        .{ .kind = .q8_0, .elements = 32, .bytes = 34 },
        .{ .kind = .iq4_nl, .elements = 32, .bytes = 18 },
        .{ .kind = .q2_0, .elements = 64, .bytes = 18 },
        .{ .kind = .q4_k, .elements = 256, .bytes = 144 },
        .{ .kind = .q5_k, .elements = 256, .bytes = 176 },
        .{ .kind = .q6_k, .elements = 256, .bytes = 210 },
        .{ .kind = .iq3_xxs, .elements = 256, .bytes = 98 },
        .{ .kind = .iq3_s, .elements = 256, .bytes = 110 },
        .{ .kind = .iq2_s, .elements = 256, .bytes = 82 },
        .{ .kind = .iq4_xs, .elements = 256, .bytes = 136 },
    };
    comptime {
        assert(cases.len == 10); // every format but the three floats
    }

    var blocks: [fixture_block_bytes]u8 = undefined;
    var values: [256]f32 = undefined;
    for (cases) |case| {
        const refused = dequantize(case.kind, blocks[0..case.bytes], values[0..case.elements]);
        try std.testing.expectError(error.UnsupportedTensorType, refused);
    }
}

test "the size answer comes first, and the row answer before it" {
    var blocks: [fixture_block_bytes]u8 = undefined;
    var values: [256]f32 = undefined;

    // 256 Q4_K elements price 144 bytes, and 143 of them is the wrong count for that row. A
    // dispatch above the size check would answer `UnsupportedTensorType` here instead.
    const wrong_count = dequantize(.q4_k, blocks[0..143], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, wrong_count);

    // 255 elements is not a whole number of Q4_K blocks, so the row is refused even with the 144
    // bytes of exactly one block handed to it: the row answer precedes the byte comparison.
    const unaligned = dequantize(.q4_k, blocks[0..144], values[0..255]);
    try std.testing.expectError(error.NotBlockAligned, unaligned);

    // F32's block is one element, so no element count is ever unaligned: two elements and seven
    // bytes can only be a size answer.
    const f32_cut = dequantize(.f32, blocks[0..7], values[0..2]);
    try std.testing.expectError(error.SizeMismatch, f32_cut);
}

test "an empty row dequantizes to nothing, supported or not" {
    const no_blocks: [0]u8 = .{};
    var no_values: [0]f32 = .{};
    inline for ([_]TensorType{ .f32, .f16, .bf16 }) |tensor_type| {
        try dequantize(tensor_type, &no_blocks, &no_values);
    }
    // Zero elements is a legal row of zero bytes of every format, so an unimplemented format is
    // refused as a format rather than as a size.
    const refused = dequantize(.q4_k, &no_blocks, &no_values);
    try std.testing.expectError(error.UnsupportedTensorType, refused);
}

test "the dispatch writes every element of out, in the file's byte order" {
    const blocks = [_]u8{ 0x00, 0x3C, 0x00, 0xC0, 0xFF, 0x7B, 0x01, 0x00 };
    const made = [_]u32{ 0x3F80_0000, 0xC000_0000, 0x477F_E000, 0x3380_0000 };
    var values: [made.len]f32 = undefined;
    try dequantize(.f16, &blocks, &values);
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }

    // -0.0 in the wider formats: the sign bit sits in the last byte of each stored word, so an
    // element written out of order or a big-endian read loses it.
    const f32_blocks = [_]u8{ 0x00, 0x00, 0x00, 0x80 };
    const bf16_blocks = [_]u8{ 0x00, 0x80 };
    var single: [1]f32 = undefined;
    try dequantize(.f32, &f32_blocks, &single);
    const copied: u32 = @bitCast(single[0]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), copied);
    try dequantize(.bf16, &bf16_blocks, &single);
    const shifted: u32 = @bitCast(single[0]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), shifted);
}
