//! One row of Q8_0 weights dotted with a row of Q8_0, and one row of Q2_0 weights dotted with the
//! same row as Q8_0: ports of `ggml_vec_dot_q8_0_q8_0` and `ggml_vec_dot_q2_0_q8_0` of
//! `ggml/src/ggml-cpu/quants.c`, in the `_generic` form these goldens were made with (no `GGML_*`
//! SIMD macro, `tests/golden/ops/README.md`). Both keep the same shape: the int32 sum of one
//! block's quant products is scaled once by the two stored f16 scales of that block and added to
//! the running f32 total, so `sumf += d * sumi` is one multiply and one add per block. Q2_0's
//! weights hold two bits per element, and its four codes stand for -1, 0, +1 and +2, so the bias
//! comes off the code before it multiplies; its 64-element block is two Q8_0 blocks wide, and each
//! half keeps its own stored scale and its own int32 partial.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const TensorType = tensor_type_module.TensorType;
const float = @import("../quant/float.zig");

/// Elements and bytes of one Q8_0 block. Units: elements, bytes. `QK8_0`, `sizeof(block_q8_0)`.
const q8_0_elements: u32 = 32;
const q8_0_block_bytes: u32 = 34;
/// Elements and bytes of one Q2_0 block. Units: elements, bytes. `QK2_0`, `sizeof(block_q2_0)`.
const q2_0_elements: u32 = 64;
const q2_0_block_bytes: u32 = 18;
/// Bytes of the stored f16 scale that starts every block of both formats. Units: bytes.
const scale_bytes: u32 = 2;
/// Where the quants of each format start, and how many elements share a Q2_0 quant byte.
/// Units: bytes, elements per byte.
const q8_0_quants_at: u32 = scale_bytes;
const q2_0_quants_at: u32 = scale_bytes;
const elements_per_byte: u32 = 4;
const bits_per_element: u32 = 2;
/// Q8_0 blocks one Q2_0 block spans, since its 64 elements are twice the 32 of a Q8_0 block.
/// Units: blocks. `QK2_0/QK1_0`.
const scale_groups: u32 = q2_0_elements / q8_0_elements;
/// The code `00` stands for this value less: the four codes are -1, 0, +1, +2. Units: none.
const code_bias: i8 = 1;
/// Largest magnitude one quant of either format carries, and one Q2_0 code. Units: quants, codes.
const quant_max: u32 = 127;
const q2_code_max: u32 = 2;
/// Most the int32 partial of one block (Q8_0) or one scale group (Q2_0) holds. A partial past it
/// answers `error.RangeExceeded`: the fold turns it into an f32, and an f32 holds an int32 exactly
/// only up to 2^24. Units: products.
const q8_0_term_bound: u32 = q8_0_elements * quant_max * quant_max;
const q2_0_term_bound: u32 = q8_0_elements * q2_code_max * quant_max;

comptime {
    assert(q8_0_block_bytes == scale_bytes + q8_0_elements);
    assert(q2_0_block_bytes == scale_bytes + @divExact(q2_0_elements, elements_per_byte));
    assert(scale_groups * q8_0_elements == q2_0_elements);
    assert(q8_0_elements == tensor_type_module.block_elements(.q8_0));
    assert(q2_0_elements == tensor_type_module.block_elements(.q2_0));
    assert(q8_0_block_bytes == tensor_type_module.block_bytes(.q8_0));
    assert(q2_0_block_bytes == tensor_type_module.block_bytes(.q2_0));
}

/// A row of weights and its Q8_0 partner must hold whole blocks of their formats and price the
/// same element count: an empty row, or one cut inside a block, answers `error.NotBlockAligned`,
/// and two rows of different element counts answer `error.SizeMismatch`.
fn blocks_of(weights: []const u8, input: []const u8, comptime kind: TensorType) !u32 {
    const weight_bytes = tensor_type_module.block_bytes(kind);
    const weight_elements = tensor_type_module.block_elements(kind);
    if (weights.len == 0 or weights.len % weight_bytes != 0) return error.NotBlockAligned;
    if (input.len == 0 or input.len % q8_0_block_bytes != 0) return error.NotBlockAligned;
    const weight_blocks = @divExact(weights.len, weight_bytes);
    if (weight_blocks * weight_elements !=
        @divExact(input.len, q8_0_block_bytes) * q8_0_elements) return error.SizeMismatch;
    return @intCast(weight_blocks);
}

/// Stored f16 scale of the block of `block_bytes` that starts at `at`.
fn stored_scale(row: []const u8, at: u64) f32 {
    return float.f16_to_f32(std.mem.readInt(u16, row[at..][0..scale_bytes], .little));
}

/// The dot of one row of Q8_0 weights with the same row as Q8_0: ggml's int32 sum of the quant
/// products per block, scaled by the two stored f16 scales and added to an f32 running total. A
/// block whose products pass the bound that keeps that fold exact answers `error.RangeExceeded`.
pub fn dot_q8_0(weights: []const u8, input: []const u8) !f32 {
    const blocks = try blocks_of(weights, input, .q8_0);
    // The loop steps both rows by one Q8_0 block per iteration without a bounds check, so these
    // are the lengths its reads stay inside.
    assert(@as(u64, blocks) * q8_0_block_bytes == weights.len); // whole blocks of weights
    assert(@as(u64, blocks) * q8_0_block_bytes == input.len); // and the same count of Q8_0 quants
    var sumf: f32 = 0.0;
    for (0..blocks) |block| {
        const at = block * q8_0_block_bytes;
        var sumi: i32 = 0;
        for (0..q8_0_elements) |element| {
            const w: i8 = @bitCast(weights[at + q8_0_quants_at + element]);
            const v: i8 = @bitCast(input[at + q8_0_quants_at + element]);
            sumi += @as(i32, w) * @as(i32, v);
        }
        if (@abs(@as(i64, sumi)) > q8_0_term_bound) return error.RangeExceeded; // exact as its f32
        sumf += stored_scale(weights, at) * stored_scale(input, at) *
            @as(f32, @floatFromInt(sumi));
    }
    return sumf;
}

/// The dot of one row of Q2_0 weights with the same row as Q8_0: two Q8_0 blocks of products per
/// Q2_0 block, each kept as its own int32 partial against its own stored scale, and the pair
/// scaled once by the Q2_0 block's scale at the end. A group whose products pass that same bound
/// answers `error.RangeExceeded`.
pub fn dot_q2_0(weights: []const u8, input: []const u8) !f32 {
    const blocks = try blocks_of(weights, input, .q2_0);
    // One Q2_0 block of weights meets `scale_groups` Q8_0 blocks of input, and the reads below
    // step both rows by that pairing without a bounds check.
    assert(@as(u64, blocks) * q2_0_block_bytes == weights.len); // whole blocks of weights
    assert(@as(u64, blocks) * scale_groups * q8_0_block_bytes == input.len); // its Q8_0 partner
    var sumf: f32 = 0.0;
    for (0..blocks) |block| {
        const at = block * q2_0_block_bytes;
        var sumi: f32 = 0.0;
        for (0..scale_groups) |group| {
            const aux: u64 = @intCast((scale_groups * block + group) * q8_0_block_bytes);
            var sumi_block: i32 = 0;
            for (0..@divExact(q8_0_elements, elements_per_byte)) |byte| {
                const bits: u8 = weights[
                    at + q2_0_quants_at +
                        group * @divExact(q8_0_elements, elements_per_byte) + byte
                ];
                for (0..elements_per_byte) |quarter| {
                    const shift: u3 = @intCast(quarter * bits_per_element);
                    const code: i8 = @as(i8, @intCast((bits >> shift) & 0x03)) - code_bias;
                    sumi_block += @as(i32, code) *
                        @as(i32, @intCast(@as(i8, @bitCast(input[
                            aux + q8_0_quants_at +
                                quarter + byte * elements_per_byte
                        ]))));
                }
            }
            if (@abs(@as(i64, sumi_block)) > q2_0_term_bound) return error.RangeExceeded;
            sumi += stored_scale(input, aux) * @as(f32, @floatFromInt(sumi_block));
        }
        sumf += stored_scale(weights, at) * sumi;
    }
    return sumf;
}

/// Test helper: `row` filled with whole Q8_0 blocks of f32 scale 1.0, every quant `quant`, and
/// every 16-quant group sum written as `group_sum`. Its own scale is the f16 `stored_d`.
fn fill_q8_0(row: []u8, stored_d: u16, quant: i8) void {
    assert(row.len > 0 and row.len % q8_0_block_bytes == 0); // whole blocks, as the dots require
    assert(row.len / q8_0_block_bytes <= 16); // the fixture stays a fixed-size array
    for (0..@divExact(row.len, q8_0_block_bytes)) |block| {
        const at = block * q8_0_block_bytes;
        std.mem.writeInt(u16, row[at..][0..scale_bytes], stored_d, .little);
        @memset(row[at + q8_0_quants_at ..][0..q8_0_elements], @bitCast(quant));
    }
}

/// Test helper: `row` filled with whole Q2_0 blocks of f16 scale `stored_d` and every two-bit code
/// `code`.
fn fill_q2_0(row: []u8, stored_d: u16, code: u8) void {
    assert(row.len > 0 and row.len % q2_0_block_bytes == 0); // whole blocks, as the dots require
    assert(code <= 3); // two bits each, so a fixture code above 3 would be silently truncated
    for (0..@divExact(row.len, q2_0_block_bytes)) |block| {
        const at = block * q2_0_block_bytes;
        std.mem.writeInt(u16, row[at..][0..scale_bytes], stored_d, .little);
        const quants = row[at + q2_0_quants_at ..][0..@divExact(q2_0_elements, elements_per_byte)];
        @memset(quants, code | (code << 2) | (code << 4) | (code << 6));
    }
}

test "dot_q8_0 keeps one int32 partial and one f32 fold per block" {
    // d 2.0 x d 1.0 x 32 products of 1 x 1 = 64 for one block; the same three times; then only the
    // last of three blocks carries quants, and three blocks whose scales are 1.0, 2.0 and 4.0.
    var weights: [3 * q8_0_block_bytes]u8 = @splat(0);
    var input: [3 * q8_0_block_bytes]u8 = @splat(0);
    fill_q8_0(input[0..], 0x3C00, 1); // stored f16 1.0
    fill_q8_0(weights[0..q8_0_block_bytes], 0x4000, 1); // stored f16 2.0
    fill_q8_0(weights[q8_0_block_bytes..], 0x4000, 1);

    try std.testing.expectEqual(@as(f32, 64.0), try dot_q8_0(
        weights[0..q8_0_block_bytes],
        input[0..q8_0_block_bytes],
    ));
    try std.testing.expectEqual(@as(f32, 192.0), try dot_q8_0(weights[0..], input[0..]));

    @memset(weights[0..][0 .. 2 * q8_0_block_bytes], 0); // only the last block is left non-zero
    try std.testing.expectEqual(@as(f32, 64.0), try dot_q8_0(weights[0..], input[0..]));

    fill_q8_0(weights[0..], 0x3C00, 1);
    fill_q8_0(weights[q8_0_block_bytes..][0..q8_0_block_bytes], 0x4000, 1);
    fill_q8_0(weights[2 * q8_0_block_bytes ..], 0x4400, 1); // stored f16 4.0
    try std.testing.expectEqual(@as(f32, 32.0 + 64.0 + 128.0), try dot_q8_0(
        weights[0..],
        input[0..],
    ));
}

test "dot_q2_0 reads two Q8_0 blocks per Q2_0 block and biases each code by one" {
    // Code 3 stands for +2, so one Q8_0 half sums 32 products of 2 x 1 = 64 against its own
    // stored f16 1.0, the two halves make 128, and the Q2_0 scale 2.0 folds it to 256.
    var weights: [3 * q2_0_block_bytes]u8 = @splat(0);
    var input: [6 * q8_0_block_bytes]u8 = @splat(0);
    fill_q8_0(input[0..], 0x3C00, 1);
    fill_q2_0(weights[0..q2_0_block_bytes], 0x4000, 0x03);
    fill_q2_0(weights[q2_0_block_bytes..], 0x4000, 0x03);

    try std.testing.expectEqual(@as(f32, 256.0), try dot_q2_0(
        weights[0..q2_0_block_bytes],
        input[0 .. 2 * q8_0_block_bytes],
    ));
    try std.testing.expectEqual(@as(f32, 768.0), try dot_q2_0(weights[0..], input[0..]));

    @memset(weights[0..][0 .. 2 * q2_0_block_bytes], 0); // only the last block is left non-zero
    try std.testing.expectEqual(@as(f32, 256.0), try dot_q2_0(weights[0..], input[0..]));

    fill_q2_0(weights[0..q2_0_block_bytes], 0x3C00, 0x03);
    fill_q2_0(weights[q2_0_block_bytes..][0..q2_0_block_bytes], 0x4000, 0x03);
    fill_q2_0(weights[2 * q2_0_block_bytes ..], 0x4400, 0x03);
    try std.testing.expectEqual(@as(f32, 128.0 + 256.0 + 512.0), try dot_q2_0(
        weights[0..],
        input[0..],
    ));
}

test "a Q8_0 dot folds the largest block partial, and refuses the one past it" {
    var weights: [q8_0_block_bytes]u8 = undefined;
    var input: [q8_0_block_bytes]u8 = undefined;
    // Every quant at the 127 the bound is priced from: 32 x 127 x 127 = 516_128 to the block, the
    // bound itself, and an integer an f32 carries exactly.
    fill_q8_0(weights[0..], 0x3C00, 0x7F); // stored f16 1.0
    fill_q8_0(input[0..], 0x3C00, 0x7F);
    try std.testing.expectEqual(@as(f32, 516_128.0), try dot_q8_0(weights[0..], input[0..]));
    // A quant byte past that magnitude: 32 x 128 x 128 = 524_288 is above it.
    fill_q8_0(weights[0..], 0x3C00, -128); // every quant past the 127 the bound prices
    fill_q8_0(input[0..], 0x3C00, -128);
    try std.testing.expectError(error.RangeExceeded, dot_q8_0(weights[0..], input[0..]));
}

test "a Q2_0 dot folds the largest group partial, and refuses the one past it" {
    var weights: [q2_0_block_bytes]u8 = undefined;
    var input: [scale_groups * q8_0_block_bytes]u8 = undefined;
    // Every code the raw 3 that stands for +2, and every quant at 127: 32 x 2 x 127 = 8_128 to a
    // group of 32 elements, the bound, and 16_256 for the block's two groups.
    fill_q2_0(weights[0..], 0x3C00, 3); // stored f16 1.0
    fill_q8_0(input[0..], 0x3C00, 0x7F);
    try std.testing.expectEqual(@as(f32, 16_256.0), try dot_q2_0(weights[0..], input[0..]));
    // A quant past that magnitude: 32 x 2 x 128 = 8_192 to the group, above the bound.
    fill_q8_0(input[0..], 0x3C00, -128);
    try std.testing.expectError(error.RangeExceeded, dot_q2_0(weights[0..], input[0..]));
}
