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

/// Test helper: one F32 row of `count` copies of `value`. Units: elements.
fn f32_row(count: u64, value: f32, row: []u8) void {
    assert(row.len == count * f32_bytes); // Precondition: room for exactly `count` elements
    assert(count > 0);
    const bits: u32 = @bitCast(value);
    for (0..count) |at| std.mem.writeInt(u32, row[at * f32_bytes ..][0..f32_bytes], bits, .little);
}

/// Test helper: the value `dot_f32` answers for `count` elements of `1.0 * 2.0` each, and for the
/// same row cut to one element and to its last element alone.
test "dot_f32 reads one element, the last element of a row, and a row of several" {
    var weights: [4 * f32_bytes]u8 = undefined;
    var input: [4 * f32_bytes]u8 = undefined;
    f32_row(1, 1.0, weights[0..f32_bytes]);
    f32_row(1, 2.0, input[0..f32_bytes]);
    try std.testing.expectEqual(@as(f32, 2.0), dot_f32(weights[0..f32_bytes], input[0..f32_bytes]));
    // Several elements, the last one a different value: a loop that stopped short or read the same
    // element twice answers 4.0 + 4.0 + 4.0, not this.
    f32_row(3, 1.0, weights[0..]);
    f32_row(2, 2.0, input[0..2 * f32_bytes]);
    f32_row(1, 8.0, input[2 * f32_bytes ..]);
    try std.testing.expectEqual(@as(f32, 12.0), dot_f32(weights[0..], input[0..]));
    // The row's last element on its own: the same value the three-element row gains from it.
    try std.testing.expectEqual(@as(f32, 8.0), dot_f32(weights[2 * f32_bytes ..], input[2 *
        f32_bytes ..]));
}

/// Test helper fixture: an F16 row of `count` copies of the stored pattern `bits`.
fn f16_row(count: u64, bits: u16, row: []u8) void {
    assert(row.len == count * f16_bytes); // Precondition: room for exactly `count` halves
    assert(count > 0);
    for (0..count) |at| std.mem.writeInt(u16, row[at * f16_bytes ..][0..f16_bytes], bits, .little);
}

test "dot_f16 and dot_bf16 read one element, the last, and a row of several" {
    var weights: [3 * f16_bytes]u8 = undefined;
    var input: [3 * f16_bytes]u8 = undefined;
    // 0x3C00 is f16 1.0 and 0x4000 is f16 2.0; BF16 spells the same two values 0x3F80 and 0x4000.
    f16_row(3, 0x3C00, &weights);
    f16_row(2, 0x4000, input[0..2 * f16_bytes]);
    f16_row(1, 0x4200, input[2 * f16_bytes ..]); // f16 32.0
    try std.testing.expectEqual(@as(f32, 36.0), dot_f16(&weights, &input));
    // The same bytes as BF16: 1.0 + 1.0 + 128.0, since 0x4200 there is f32 128.0.
    try std.testing.expectEqual(@as(f32, 130.0), dot_bf16(&weights, &input));
    // The last element alone.
    try std.testing.expectEqual(@as(f32, 32.0), dot_f16(weights[2 * f16_bytes ..], input[2 *
        f16_bytes ..]));
    try std.testing.expectEqual(@as(f32, 128.0), dot_bf16(weights[2 * f16_bytes ..], input[2 *
        f16_bytes ..]));
}

test "the float dots refuse an empty row, a part element, and two rows of different counts" {
    var weights: [8 * f32_bytes]u8 = undefined;
    var input: [8 * f32_bytes]u8 = undefined;
    f32_row(8, 1.0, &weights);
    f32_row(8, 1.0, &input);
    try std.testing.expectError(error.NotBlockAligned, dot_f32(&.{}, &.{ 0, 0, 0, 0 }));
    try std.testing.expectError(error.NotBlockAligned, dot_f32(weights[0..3], input[0..4]));
    try std.testing.expectError(error.NotBlockAligned, dot_f32(weights[0..4], input[0..7]));
    try std.testing.expectError(error.SizeMismatch, dot_f32(weights[0..4], input[0..8]));
    try std.testing.expectError(error.NotBlockAligned, dot_f16(&.{}, &.{}));
    try std.testing.expectError(error.NotBlockAligned, dot_f16(weights[0..3], input[0..2]));
    try std.testing.expectError(error.SizeMismatch, dot_f16(weights[0..4], input[0..6]));
    try std.testing.expectError(error.SizeMismatch, dot_bf16(weights[0..4], input[0..6]));
    // The same fixtures at their whole length answer a value, which is what makes each refusal
    // above the length and not the format.
    try std.testing.expectEqual(@as(f32, 1.0), dot_f32(weights[0..4], input[0..4]));
    try std.testing.expectEqual(@as(f32, 1.0), dot_f16(weights[0..2], input[0..2]));
}
