//! The first step of a forward pass: the wide residual a block starts with. The checkpoint
//! `fitness/holistic/m3/README.md` describes holds it before block 0, and `cli/forward.zig` builds
//! it here rather than in the CLI so that its two rules -- one row of the embedding, then `hc`
//! copies of that row -- have a test of their own. Ported from the `hc_init` node of the
//! `qwen4exp` graph constructor in src/models/qwen4exp.cpp, which repeats the embedding's one row
//! over the hyper-connection streams.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");

const Tensor = gguf_model_files.Tensor;

/// f32 values of the widest wide residual a caller may ask for. The real model's is
/// `2560 * 4 = 10 240` values, 40 KiB, which a caller keeps on the stack; the cap leaves room for a
/// wider checkpoint and keeps that stack frame bounded. Units: f32 values.
pub const residual_elements_max: u64 = 16_384;

/// Why the residual was not built.
pub const Error = error{
    /// A side of the request has no width, or `dest` is not exactly `streams` rows of the
    /// embedding: copying would run past it or leave a stream unwritten.
    WidthMismatch,
    /// `row * streams` passes `residual_elements_max`: no caller here has room for it.
    WidthTooWide,
};

/// Elements of the wide residual of a row `row` wide repeated `streams` times, refused rather than
/// overflowing `u64` or passing `residual_elements_max`. Units: f32 values.
pub fn residual_width(row: u64, streams: u64) Error!u64 {
    // a residual of no values compares nothing
    if (row == 0 or streams == 0) return error.WidthMismatch;
    if (streams > residual_elements_max / row) return error.WidthTooWide; // priced by division
    const width: u64 = row * streams;
    assert(width >= row and width >= streams); // the product is at least each factor
    assert(width <= residual_elements_max); // it fits what a caller may keep on its stack
    return width;
}

/// The wide residual for `token`: the row of `embedding` the token indexes, copied into every one
/// of the `streams` hyper-connection streams of `dest`, which must be exactly `streams` rows of
/// `embedding` wide (`residual_width` sizes it). The row is dequantized once and the copies are
/// made from it, so every stream holds bit-identical values -- which is what the reference's
/// `hc_init.bin` holds too. A token past the embedding's last row answers `RowOutOfRange`.
pub fn init_wide_residual(embedding: Tensor, token: u64, streams: u64, dest: []f32) !void {
    const row: u64 = embedding.info.dimensions[0]; // the embedding's width, the model's `n_embd`
    const width: u64 = try residual_width(row, streams);
    // the caller's buffer is not exactly `streams` rows
    if (@as(u64, dest.len) != width) return error.WidthMismatch;

    try quant_dequantize.dequantize_rows(embedding, token, dest[0..@intCast(row)]);

    var stream: u64 = 1; // units: hyper-connection streams filled so far
    while (stream < streams) : (stream += 1) {
        @memcpy(dest[@intCast(stream * row)..][0..@intCast(row)], dest[0..@intCast(row)]);
    }

    for (0..streams) |copy| {
        // Postcondition: every stream is the dequantized row, byte for byte. This walks the copies
        // rather than trusting the loop above, so a stream skipped or written from the wrong offset
        // is caught here rather than reaching the comparison as a difference.
        const copy_row: []const f32 = dest[@intCast(copy * row)..][0..@intCast(row)];
        assert(std.mem.eql(f32, copy_row, dest[0..@intCast(row)]));
    }
    assert(@as(u64, dest.len) == streams * row); // the streams fill the buffer exactly
}

/// Test helper: a one-row f32 tensor of `values`, the shape `gguf/model_files.zig`'s `Tensor` holds
/// and `quant/dequantize.zig` reads. `data` holds the bytes and outlives the answer, which views
/// it. The values count from 1.0 up, so a copy made from the wrong offset is visible.
fn test_tensor(values: []const f32, data: []u8) Tensor {
    assert(@as(u64, data.len) >= @as(u64, values.len) * 4); // the bytes hold every value written
    assert(@as(u64, values.len) > 0); // a tensor of no elements has no row for a caller to read
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, data[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    return .{
        .info = .{
            .name = "token_embd.weight",
            .dimensions = .{ @intCast(values.len), 1, 1, 1 },
            .dimension_count = 1,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = data,
    };
}

test "one row of a one-row embedding repeated four times" {
    var data: [4 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 1, 2, 3, 4 }, &data);
    var dest: [16]f32 = @splat(0);
    try init_wide_residual(embedding, 0, 4, &dest);

    const want = [_]f32{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    try std.testing.expectEqualSlices(f32, &want, &dest);
}

test "the row of the token asked for, not always the first one" {
    // Two rows of 3: token 1 is the second row, and a residual built from row 0 again would print
    // 1, 2, 3 in both streams.
    var data: [6 * 4]u8 = undefined;
    const values = [_]f32{ 1, 2, 3, 4, 5, 6 };
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, data[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    const embedding: Tensor = .{
        .info = .{
            .name = "token_embd.weight",
            .dimensions = .{ 3, 2, 1, 1 },
            .dimension_count = 2,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = &data,
    };

    var dest: [6]f32 = @splat(0);
    try init_wide_residual(embedding, 1, 2, &dest);
    const want = [_]f32{ 4, 5, 6, 4, 5, 6 };
    try std.testing.expectEqualSlices(f32, &want, &dest);
}

test "one stream is the row alone, with no copy made" {
    var data: [2 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 7, 8 }, &data);
    var dest: [2]f32 = @splat(0);
    try init_wide_residual(embedding, 0, 1, &dest);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 7, 8 }, &dest);
}

test "a buffer that is not a whole number of rows is refused" {
    var data: [3 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 1, 2, 3 }, &data);
    var dest: [8]f32 = @splat(0); // three rows of 3 is 9, and two rows of 3 is 6
    try std.testing.expectError(error.WidthMismatch, init_wide_residual(embedding, 0, 3, &dest));
    try std.testing.expectError(error.WidthMismatch, init_wide_residual(embedding, 0, 2, &dest));
    var empty: [0]f32 = .{};
    try std.testing.expectError(error.WidthMismatch, init_wide_residual(embedding, 0, 1, &empty));
}

test "the width a caller sizes its buffer by" {
    try std.testing.expectEqual(@as(u64, 10_240), try residual_width(2_560, 4)); // the real model's
    try std.testing.expectEqual(@as(u64, residual_elements_max), try residual_width(4_096, 4));
    try std.testing.expectEqual(@as(u64, 1), try residual_width(1, 1));
}

test "a width past the cap, and a width of nothing, are both refused" {
    // One row wider than the cap refuses on its own; four rows of a quarter of it is the last
    // width that fits, and one more value than that is the first that does not.
    try std.testing.expectError(error.WidthTooWide, residual_width(residual_elements_max + 1, 1));
    try std.testing.expectError(error.WidthTooWide, residual_width(4_097, 4));
    try std.testing.expectError(error.WidthMismatch, residual_width(0, 4));
    try std.testing.expectError(error.WidthMismatch, residual_width(2_560, 0));
}

test "a token past the embedding's last row is out of range, not zeroed" {
    var data: [3 * 4]u8 = undefined;
    const embedding: Tensor = test_tensor(&[_]f32{ 1, 2, 3 }, &data);
    var dest: [6]f32 = @splat(0);
    try std.testing.expectError(error.RowOutOfRange, init_wide_residual(embedding, 1, 2, &dest));
}

test "three streams of a two-value row, each stream the row itself" {
    // A row of two different values, so a stream copied from the wrong offset reads differently:
    // with the row `1, 2`, a stream that started one element late would hold `2, 1`, and the
    // element-by-element assert inside the builder would fire before this line is reached.
    var data: [2 * 4]u8 = undefined; // the fixture's bytes: two f32 values
    const embedding: Tensor = test_tensor(&.{ 1, 2 }, &data);
    var dest: [3 * 2]f32 = @splat(0); // three streams of a row two values wide
    try init_wide_residual(embedding, 0, 3, &dest);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 1, 2, 1, 2 }, &dest);
}
