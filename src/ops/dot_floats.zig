//! The one-row dot of a weight row with the row of the input that format's `vec_dot_type` gives
//! it, for the three float formats: `ggml_vec_dot_f32`, `ggml_vec_dot_f16` and
//! `ggml_vec_dot_bf16` of `ggml-cpu/vec.cpp`, in the branch those goldens were made with. The
//! generator's flags (`-mno-sse3` among them, `tests/golden/gen/run.sh`) leave `GGML_SIMD`
//! undefined, so the sum runs in `ggml_float` - `double`, in `ggml-cpu/vec.h` - one f32 product at
//! a time, and that double is rounded to f32 once, at the end.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("../quant/float.zig");

/// Bytes of one stored F32, F16 or BF16. Units: bytes.
const f32_bytes: u64 = 4;
const f16_bytes: u64 = 2;

comptime {
    // One element is one block of these three types, so the table's block width is its element
    // width.
    assert(tensor_type_module.block_elements(.f32) == 1);
    assert(f32_bytes == tensor_type_module.block_bytes(.f32));
    assert(f16_bytes == tensor_type_module.block_bytes(.f16));
    assert(f16_bytes == tensor_type_module.block_bytes(.bf16));
}

/// The dot of one row of F32 weights with one row of F32 input: `ggml_vec_dot_f32`. Each of the
/// two rows is `elements` stored f32s, little-endian, and the two must hold the same count.
pub fn dot_f32(weights: []const u8, input: []const u8) !f32 {
    const elements = try element_count(weights, input, f32_bytes);
    // `element_count` prices both rows: the count times the element width is each row's length.
    assert(elements * f32_bytes == weights.len and elements * f32_bytes == input.len);
    var sum: f64 = 0.0;
    var at: u64 = 0;
    while (at < elements) : (at += 1) {
        sum += @as(f64, f32_at(weights, at) * f32_at(input, at));
    }
    return @floatCast(sum);
}

/// The dot of one row of F16 weights with one row of F16 input: `ggml_vec_dot_f16`. The reference
/// converts both operands to f32 and multiplies them there.
pub fn dot_f16(weights: []const u8, input: []const u8) !f32 {
    const elements = try element_count(weights, input, f16_bytes);
    // `element_count` prices both rows: the count times the element width is each row's length.
    assert(elements * f16_bytes == weights.len and elements * f16_bytes == input.len);
    var sum: f64 = 0.0;
    var at: u64 = 0;
    while (at < elements) : (at += 1) {
        const x = float.f16_to_f32(u16_at(weights, at));
        const y = float.f16_to_f32(u16_at(input, at));
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// The dot of one row of BF16 weights with one row of BF16 input: `ggml_vec_dot_bf16`.
pub fn dot_bf16(weights: []const u8, input: []const u8) !f32 {
    const elements = try element_count(weights, input, f16_bytes);
    // `element_count` prices both rows: the count times the element width is each row's length.
    assert(elements * f16_bytes == weights.len and elements * f16_bytes == input.len);
    var sum: f64 = 0.0;
    var at: u64 = 0;
    while (at < elements) : (at += 1) {
        const x = float.bf16_to_f32(u16_at(weights, at));
        const y = float.bf16_to_f32(u16_at(input, at));
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// Elements in each of the two rows, which must be whole elements of `bytes_per_element` each and
/// hold the same count. A row of no elements is refused: it prices no dot.
fn element_count(weights: []const u8, input: []const u8, comptime bytes_per_element: u64) !u64 {
    if (weights.len == 0 or weights.len % bytes_per_element != 0) return error.NotBlockAligned;
    if (input.len == 0 or input.len % bytes_per_element != 0) return error.NotBlockAligned;
    const row_elements: u64 = @divTrunc(weights.len, bytes_per_element);
    if (row_elements != @divTrunc(input.len, bytes_per_element)) return error.SizeMismatch;
    return row_elements;
}

/// The `at`th stored f32 of a row, little-endian.
fn f32_at(bytes: []const u8, at: u64) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[at * f32_bytes ..][0..f32_bytes], .little));
}

/// The `at`th stored half of a row, little-endian.
fn u16_at(bytes: []const u8, at: u64) u16 {
    return std.mem.readInt(u16, bytes[at * f16_bytes ..][0..f16_bytes], .little);
}

// Test helper: an F32 row holding `values`, little-endian, and nothing else.
fn f32_row(row: []u8, values: []const f32) void {
    assert(row.len == values.len * f32_bytes); // Precondition: room for exactly these elements
    assert(values.len > 0);
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, row[at * f32_bytes ..][0..f32_bytes], @bitCast(value), .little);
    }
}

// Test helper: a row of the two-byte float formats holding the stored halves `halves`,
// little-endian.
fn f16_row(row: []u8, halves: []const u16) void {
    assert(row.len == halves.len * f16_bytes); // Precondition: room for exactly these halves
    assert(halves.len > 0);
    for (halves, 0..) |half, at| {
        std.mem.writeInt(u16, row[at * f16_bytes ..][0..f16_bytes], half, .little);
    }
}

// F16's patterns for 1.0, 2.0 and 4.0, and BF16's for the same three values. The two formats agree
// only on 2.0.
const f16_one: u16 = 0x3C00;
const f16_two: u16 = 0x4000;
const f16_four: u16 = 0x4400;
const bf16_one: u16 = 0x3F80; // read as F16 this is 1.875
const bf16_two: u16 = 0x4000;
const bf16_four: u16 = 0x4080; // read as F16 this is 2.25

test "dot_f32 reads one block, the last block of a row, and a row of several blocks" {
    var weights: [3 * f32_bytes]u8 = @splat(0);
    var input: [3 * f32_bytes]u8 = @splat(0);
    // One block, which for these three formats is one element: 1.0 * 2.0.
    f32_row(weights[0..f32_bytes], &.{1.0});
    f32_row(input[0..f32_bytes], &.{2.0});
    try std.testing.expectEqual(@as(f32, 2.0), try dot_f32(
        weights[0..f32_bytes],
        input[0..f32_bytes],
    ));

    // A row of three blocks whose products differ: a loop that stopped after the first element, or
    // read element 0 three times, answers 2.0 or 6.0, not 14.0.
    f32_row(&weights, &.{ 1.0, 2.0, 4.0 });
    f32_row(&input, &.{ 2.0, 2.0, 2.0 });
    try std.testing.expectEqual(@as(f32, 14.0), try dot_f32(&weights, &input));

    // The last block of that row on its own: 4.0 * 2.0, the part of 14.0 that block carries.
    try std.testing.expectEqual(@as(f32, 8.0), try dot_f32(
        weights[2 * f32_bytes ..],
        input[2 * f32_bytes ..],
    ));

    // Three identical blocks: three times the one-block value, which a stride that ignored the
    // block index would not give.
    f32_row(&weights, &.{ 1.0, 1.0, 1.0 });
    try std.testing.expectEqual(@as(f32, 6.0), try dot_f32(&weights, &input));
}

test "dot_f16 and dot_bf16 read one block, the last block, and a row of several blocks" {
    var weights: [3 * f16_bytes]u8 = @splat(0);
    var input: [3 * f16_bytes]u8 = @splat(0);
    var twice: [3 * f16_bytes]u8 = @splat(0);
    f16_row(&twice, &.{ f16_two, f16_two, f16_two }); // 2.0 in both formats

    f16_row(weights[0..f16_bytes], &.{f16_one});
    f16_row(input[0..f16_bytes], &.{f16_two});
    try std.testing.expectEqual(@as(f32, 2.0), try dot_f16(
        weights[0..f16_bytes],
        input[0..f16_bytes],
    ));

    f16_row(&weights, &.{ f16_one, f16_one, f16_one });
    f16_row(&input, &.{ f16_two, f16_two, f16_four });
    try std.testing.expectEqual(@as(f32, 8.0), try dot_f16(&weights, &input));
    // The last block alone is 1.0 * 4.0, the part of 8.0 that block carries.
    try std.testing.expectEqual(@as(f32, 4.0), try dot_f16(
        weights[2 * f16_bytes ..],
        input[2 * f16_bytes ..],
    ));
    f16_row(&weights, &.{ f16_one, f16_one, f16_one });
    try std.testing.expectEqual(@as(f32, 6.0), try dot_f16(&weights, &twice));

    // The same three shapes in BF16, whose patterns for 1.0 and 4.0 are different: 1.875 and 2.25
    // are what the F16 conversion makes of them, so these fixtures tell the two conversions apart.
    f16_row(weights[0..f16_bytes], &.{bf16_one});
    f16_row(input[0..f16_bytes], &.{bf16_two});
    try std.testing.expectEqual(@as(f32, 2.0), try dot_bf16(
        weights[0..f16_bytes],
        input[0..f16_bytes],
    ));
    f16_row(&weights, &.{ bf16_one, bf16_one, bf16_one });
    f16_row(&input, &.{ bf16_two, bf16_two, bf16_four });
    try std.testing.expectEqual(@as(f32, 8.0), try dot_bf16(&weights, &input));
    try std.testing.expectEqual(@as(f32, 4.0), try dot_bf16(
        weights[2 * f16_bytes ..],
        input[2 * f16_bytes ..],
    ));
    f16_row(&weights, &.{ bf16_one, bf16_one, bf16_one });
    try std.testing.expectEqual(@as(f32, 6.0), try dot_bf16(&weights, &twice));
}

test "the float dots refuse an empty row, a part element, and two rows of different counts" {
    var weights: [4 * f32_bytes]u8 = @splat(0);
    var input: [4 * f32_bytes]u8 = @splat(0);
    f32_row(&weights, &.{ 1.0, 1.0, 1.0, 1.0 });
    f32_row(&input, &.{ 2.0, 2.0, 2.0, 2.0 });
    try std.testing.expectError(error.NotBlockAligned, dot_f32(&.{}, input[0..f32_bytes]));
    try std.testing.expectError(error.NotBlockAligned, dot_f32(weights[0..f32_bytes], &.{}));
    try std.testing.expectError(error.NotBlockAligned, dot_f32(
        weights[0 .. 3 * f32_bytes + 1],
        input[0..],
    ));
    try std.testing.expectError(error.NotBlockAligned, dot_f32(
        weights[0 .. 2 * f32_bytes],
        input[0 .. 2 * f32_bytes + 3],
    ));
    try std.testing.expectError(error.SizeMismatch, dot_f32(
        weights[0..f32_bytes],
        input[0 .. 2 * f32_bytes],
    ));
    // The same rows at their whole lengths answer values, which is what makes each refusal above a
    // matter of length and not of what the row holds.
    try std.testing.expectEqual(@as(f32, 2.0), try dot_f32(
        weights[0..f32_bytes],
        input[0..f32_bytes],
    ));
    try std.testing.expectEqual(@as(f32, 8.0), try dot_f32(&weights, &input));

    var h_weights: [3 * f16_bytes]u8 = @splat(0);
    var h_input: [3 * f16_bytes]u8 = @splat(0);
    f16_row(&h_weights, &.{ f16_one, f16_one, f16_one });
    f16_row(&h_input, &.{ f16_two, f16_two, f16_two });
    try std.testing.expectError(error.NotBlockAligned, dot_f16(&.{}, &.{}));
    try std.testing.expectError(error.NotBlockAligned, dot_f16(h_weights[0..3], h_input[0..2]));
    try std.testing.expectError(error.NotBlockAligned, dot_f16(h_weights[0..2], h_input[0..3]));
    try std.testing.expectError(error.SizeMismatch, dot_f16(h_weights[0..4], h_input[0..6]));
    try std.testing.expectEqual(@as(f32, 6.0), try dot_f16(&h_weights, &h_input));
    // The same three refusals and the same whole-length value, over a row BF16 reads as three 1.0s
    // against three 2.0s.
    f16_row(&h_weights, &.{ bf16_one, bf16_one, bf16_one });
    f16_row(&h_input, &.{ bf16_two, bf16_two, bf16_two });
    try std.testing.expectError(error.NotBlockAligned, dot_bf16(&.{}, h_input[0..2]));
    try std.testing.expectError(error.NotBlockAligned, dot_bf16(h_weights[0..5], h_input[0..6]));
    try std.testing.expectError(error.SizeMismatch, dot_bf16(h_weights[0..2], h_input[0..6]));
    try std.testing.expectEqual(@as(f32, 6.0), try dot_bf16(&h_weights, &h_input));
}
