//! One Q8_K: the 256-element block a matvec's input vector becomes when the K-quantized side of
//! the dot needs it, `vec_dot_type` of the K quants' ggml-cpu traits. The format stores an `f32`
//! scale, 256 signed byte quants and 16 signed sums, each one group of 16 quants added up, which
//! is what a dot that sums 256 products in one `i32` keeps its partial results in.
//!
//! Unlike `q8_0.zig`, nothing here reads a GGUF tensor: the real model stores no Q8_K, and the id
//! that a golden's `vec_dot_type` field carries is refused by `gguf/tensor_type.zig` on purpose.
//! So no `row_bytes` price is defined for it and the byte layout lives beside the code that writes
//! it: `ops/matvec.zig` prices a quantized input row with the two constants below.

const std = @import("std");
const assert = std.debug.assert;

/// Elements in one Q8_K block. Units: elements. `QK_K` of `ggml-common.h`.
pub const block_elements: u32 = 256;
/// Bytes in one Q8_K block. Units: bytes. `sizeof(block_q8_K)` of `ggml-common.h`.
pub const block_bytes: u32 = 292;
/// Bytes of the stored f32 scale at the front of a block. Units: bytes.
const scale_bytes: u32 = 4;
/// The byte a block's quants start at. Units: bytes.
const quants_at: u32 = 4;
/// The byte a block's 16 sums start at. Units: bytes.
const sums_at: u32 = 260;
/// Bytes of one stored sum. Units: bytes.
const sum_bytes: u32 = 2;
/// Sums in one block, one per group of `sum_elements` quants. Units: sums.
const sum_count: u32 = 16;
/// Quants one block sum adds up. Units: elements.
const sum_elements: u32 = 16;
/// The largest magnitude one Q8_K quant holds. Units: quants.
const quant_max: u8 = 127;
/// The same magnitude in the f32 a quant is rounded from, which is what the clamp below holds it
/// to. Units: quants.
const quant_max_f32: f32 = 127.0;
/// The f32 `nearest_int` adds: `1.5 * 2^23`, the value whose one-ulp step is exactly 1.0.
/// Units: none.
const magic_bias: f32 = 12582912.0;
/// The bits of that sum which hold the rounded value. Units: bits.
const mantissa_mask: u32 = 0x007F_FFFF;
/// What those bits carry for `magic_bias` itself, the offset `nearest_int` subtracts back off.
/// Units: none.
const round_bias: i32 = 4_194_304;

comptime {
    // The scale, one signed byte per element and two bytes per sum are the whole block.
    assert(scale_bytes + block_elements + sum_count * sum_bytes == block_bytes);
    assert(sums_at == quants_at + block_elements); // the sums follow the quants, with no gap
    assert(sum_count * sum_elements == block_elements); // every quant is in exactly one sum's group
    assert(@as(f32, @floatFromInt(quant_max)) == quant_max_f32); // one number, two names
    assert(@as(u32, @bitCast(magic_bias)) & mantissa_mask == @as(u32, @bitCast(round_bias)));
    assert(@as(u32, @bitCast(magic_bias)) & 0x7F80_0000 == 0x4B00_0000); // the window ulp 1.0
}

/// The round-to-nearest of ggml-quants.c, `nearest_int`: `magic_bias` moves the value to an
/// exponent whose f32 ulp is 1.0, the addition itself does the rounding, and the mantissa of the
/// sum holds the result offset by `round_bias`. A tie goes to the even neighbour, which is what
/// separates it from `@round`, the `roundf` the Q8_0 quantizer rounds with. Units: none.
fn nearest_int(value: f32) i32 {
    const biased: f32 = value + magic_bias;
    const bits: u32 = @bitCast(biased);
    assert(bits & 0x7F80_0000 == 0x4B00_0000); // the sum stayed in the window whose ulp is 1.0
    const result: i32 = @as(i32, @intCast(bits & mantissa_mask)) - round_bias;
    assert(@abs(@as(f32, @floatFromInt(result)) - value) <= 1.0); // nearest, not a neighbour
    return result;
}

/// The row `x` quantized into whole Q8_K blocks written to `blocks`: `x.len` must be a whole
/// number of `block_elements` and `blocks.len` `block_count` times `block_bytes`, else
/// `error.NotBlockAligned` and `error.SizeMismatch` answer before any byte is written. A value of
/// `x` that is not finite answers `error.NonFiniteActivation`, also before a byte is written. `x`
/// is only read and nothing is allocated.
///
/// Ported from ggml-quants.c, `quantize_row_q8_K_ref`, the `from_float` of the Q8_K CPU traits. Its
/// scale is signed: the block's largest magnitude is kept with the sign of the element it came
/// from, the reciprocal is `-127` over that signed value, and the stored scale is the reciprocal
/// of the reciprocal, so it is that f32 and not `amax / 127`, which is a different float. Each sum
/// adds up the quants as they are stored, which is why the sums come after the quant loop. A block
/// whose reciprocal is not finite -- no magnitude, or a magnitude so small the division overflows
/// -- is stored as the same 292 zero bytes an all-zero block stores.
pub fn quantize_q8_k(x: []const f32, blocks: []u8) !void {
    if (x.len % block_elements != 0) return error.NotBlockAligned; // a cut block is a wrong row
    const block_count = @divExact(x.len, block_elements);
    if (blocks.len != block_count * block_bytes) return error.SizeMismatch; // the caller's price
    for (x) |value| {
        if (!std.math.isFinite(value)) return error.NonFiniteActivation; // no float cast of a value
    }

    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const elements: []const f32 = x[block_index * block_elements ..][0..block_elements];

        var amax: f32 = 0.0;
        var largest: f32 = 0.0; // the element `amax` was taken from, sign and all: ggml's `max`
        for (elements) |value| {
            const magnitude: f32 = @abs(value);
            if (magnitude > amax) { // strictly: the first element of a magnitude is the one kept
                amax = magnitude;
                largest = value;
            }
        }

        const reciprocal: f32 = -quant_max_f32 / largest;
        if (!std.math.isFinite(reciprocal)) {
            // The scale this block stores is 1/reciprocal, so an infinite reciprocal is a block of
            // no magnitude, or one whose magnitude is too small for -127 / largest to be a finite
            // f32: either way, 292 zero bytes.
            @memset(blocks[base..][0..block_bytes], 0);
            continue;
        }

        var largest_quant: u8 = 0;
        for (elements, 0..) |value, index| {
            // ggml's own cap on the way to the byte, taken on the value before it is rounded: it is
            // the magnitude the signed byte below is total over.
            const bounded: f32 = std.math.clamp(reciprocal * value, -quant_max_f32, quant_max_f32);
            const quant: i8 = @intCast(nearest_int(bounded));
            blocks[base + quants_at + index] = @bitCast(quant);
            const magnitude: u8 = @abs(quant);
            if (magnitude > largest_quant) largest_quant = magnitude;
        }
        assert(largest_quant == quant_max); // the element the scale was made from became a 127

        for (0..sum_count) |group| {
            const group_at = base + quants_at + group * sum_elements; // this group's first quant
            var sum: i32 = 0;
            for (0..sum_elements) |part| {
                const quant_byte: i8 = @bitCast(blocks[group_at + part]);
                sum += quant_byte; // the quant as it is stored, sign and all
            }
            const sum_word: u16 = @bitCast(@as(i16, @intCast(sum)));
            const at = base + sums_at + group * sum_bytes;
            std.mem.writeInt(u16, blocks[at..][0..sum_bytes], sum_word, .little);
            assert(sum_word == std.mem.readInt(u16, blocks[at..][0..sum_bytes], .little));
        }

        const scale: f32 = 1.0 / reciprocal;
        const stored_scale: u32 = @bitCast(scale);
        std.mem.writeInt(u32, blocks[base..][0..scale_bytes], stored_scale, .little);
        assert(stored_scale == std.mem.readInt(u32, blocks[base..][0..scale_bytes], .little));
    }
}

/// Test helper: the quant a block stores for element `index`.
fn stored_quant(block: []const u8, index: u32) i8 {
    return @bitCast(block[quants_at + index]);
}

/// Test helper: the sum a block stores for group `group`.
fn stored_sum(block: []const u8, group: u32) i16 {
    return std.mem.readInt(i16, block[sums_at + group * sum_bytes ..][0..sum_bytes], .little);
}

/// Test helper: the bits of the f32 scale a block stores.
fn stored_scale_bits(block: []const u8) u32 {
    return std.mem.readInt(u32, block[0..scale_bytes], .little);
}

/// Test helper: `block_elements` zeros with the named elements set to the named values.
fn row_with(pairs: []const struct { index: u32, value: f32 }) [block_elements]f32 {
    var values: [block_elements]f32 = @splat(0);
    for (pairs) |pair| values[pair.index] = pair.value;
    return values;
}

test "a Q8_K block stores the scale that is the reciprocal of the one it inverted" {
    // The block scales by `iscale = -127/11` and stores `1/iscale`: 0xBDB162C5. Dividing the
    // largest magnitude by 127 instead answers 0xBDB162C6, one ulp away, so these bytes pin which
    // of the two orders the block carries. Both are far from the value a wrong sign would give.
    const x = row_with(&.{
        .{ .index = 0, .value = 11.0 },
        .{ .index = 1, .value = -11.0 },
        .{ .index = 2, .value = 5.5 },
        .{ .index = 3, .value = -5.5 },
        .{ .index = 4, .value = 1.0 },
    });
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    try std.testing.expectEqual(@as(u32, 0xBD_B162_C5), stored_scale_bits(&made));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 0));
    try std.testing.expectEqual(@as(i8, 127), stored_quant(&made, 1)); // same magnitude, other sign
    try std.testing.expectEqual(@as(i8, -64), stored_quant(&made, 2)); // 5.5 of this scale is 63.5
    try std.testing.expectEqual(@as(i8, -12), stored_quant(&made, 4)); // 1.0 is 11.5454/127 of it
    try std.testing.expectEqual(@as(i16, -12), stored_sum(&made, 0)); // -127+127-64+64-12
    for (1..sum_count) |index| {
        const group: u32 = @intCast(index);
        try std.testing.expectEqual(@as(i16, 0), stored_sum(&made, group)); // group 0 alone
    }
}

test "the 16 sums add up each group of 16 stored quants, at the block's own stride" {
    // Four values, one per group 0, 0, 3 and 15, so each sum names its own group: a sum read from
    // the wrong stride, or quants added over the wrong 16, moves one of these four numbers.
    const x = row_with(&.{
        .{ .index = 0, .value = -127.0 },
        .{ .index = 7, .value = 100.0 },
        .{ .index = 53, .value = -60.0 },
        .{ .index = 255, .value = 7.0 },
    });
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    // The largest magnitude is 127.0, so iscale is -1.0 and the scale it stores is +1.0.
    try std.testing.expectEqual(@as(u32, 0x3F80_0000), stored_scale_bits(&made));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 0));
    try std.testing.expectEqual(@as(i8, 100), stored_quant(&made, 7));
    try std.testing.expectEqual(@as(i8, -60), stored_quant(&made, 53));
    try std.testing.expectEqual(@as(i8, 7), stored_quant(&made, 255));
    try std.testing.expectEqual(@as(i16, -27), stored_sum(&made, 0)); // -127 + 100, both in group 0
    try std.testing.expectEqual(@as(i16, -60), stored_sum(&made, 3)); // element 53 is in group 3
    try std.testing.expectEqual(@as(i16, 7), stored_sum(&made, 15)); // element 255 is in group 15
    for (1..3) |index| {
        const group: u32 = @intCast(index);
        try std.testing.expectEqual(@as(i16, 0), stored_sum(&made, group)); // 1 and 2 are empty
    }
    for (4..15) |index| {
        const group: u32 = @intCast(index);
        try std.testing.expectEqual(@as(i16, 0), stored_sum(&made, group)); // and 4 through 14 too
    }
}

test "an all-zero Q8_K block writes 292 zero bytes, and the next block starts after them" {
    // ggml's own zero branch leaves the 32 sum bytes as it found them; its from_float is handed a
    // zeroed row buffer, where the answer below is the same, and writing zeros is what keeps a
    // previous block's sums out of a block that has none.
    var x: [2 * block_elements]f32 = @splat(0);
    x[256] = 1e-3;
    x[263] = 5.0;
    x[300] = -4.0;
    var made: [2 * block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    const zero: [block_bytes]u8 = @splat(0);
    try std.testing.expectEqualSlices(u8, &zero, made[0..block_bytes]);
    const second = made[block_bytes..];
    try std.testing.expectEqual(@as(u32, 0xBD21_4285), stored_scale_bits(second));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(second, 7)); // the 5.0, 292 bytes in
    try std.testing.expectEqual(@as(i8, 102), stored_quant(second, 44)); // -4.0 times -127/5
    try std.testing.expectEqual(@as(i8, 0), stored_quant(second, 0)); // 1e-3 quantizes to nothing
    try std.testing.expectEqual(@as(i16, -127), stored_sum(second, 0));
    try std.testing.expectEqual(@as(i16, 102), stored_sum(second, 2)); // element 44 is in group 2
}

test "a Q8_K block whose largest magnitude is negative stores the scale of that magnitude" {
    // The largest element is -5.0, and ggml divides -127 by it, so the scale is positive: the sign
    // of the stored scale is the sign of the largest element negated, not its own.
    const x = row_with(&.{
        .{ .index = 10, .value = -5.0 },
        .{ .index = 200, .value = 5.0 },
        .{ .index = 100, .value = 2.5 },
        .{ .index = 101, .value = -2.5 },
    });
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    try std.testing.expectEqual(@as(u32, 0x3D21_4285), stored_scale_bits(&made));
    try std.testing.expect(std.math.signbit(@as(f32, @bitCast(stored_scale_bits(&made))) * -1.0));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 10)); // the element that set it
    try std.testing.expectEqual(@as(i8, 127), stored_quant(&made, 200)); // its equal, other sign
    try std.testing.expectEqual(@as(i8, 64), stored_quant(&made, 100)); // 2.5 * 127/5 = 63.5, even
    try std.testing.expectEqual(@as(i16, -127), stored_sum(&made, 0));
    try std.testing.expectEqual(@as(i16, 127), stored_sum(&made, 12));
}

test "the first element of a magnitude is the one a Q8_K block scales by" {
    // The two rows hold the same two magnitudes in the other order, and only the scale's sign
    // differs: taking the last of a magnitude, not the first, would swap these two bit patterns.
    const negative_first = row_with(&.{
        .{ .index = 0, .value = -127.0 },
        .{ .index = 128, .value = 127.0 },
    });
    const positive_first = row_with(&.{
        .{ .index = 0, .value = 127.0 },
        .{ .index = 128, .value = -127.0 },
    });
    var made_a: [block_bytes]u8 = @splat(0xFF);
    var made_b: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&negative_first, &made_a);
    try quantize_q8_k(&positive_first, &made_b);

    try std.testing.expectEqual(@as(u32, 0x3F80_0000), stored_scale_bits(&made_a));
    try std.testing.expectEqual(@as(u32, 0xBF80_0000), stored_scale_bits(&made_b));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made_a, 0));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made_b, 0)); // the quants do not move
    try std.testing.expectEqual(@as(i16, -127), stored_sum(&made_a, 0));
    try std.testing.expectEqual(@as(i16, 127), stored_sum(&made_a, 8)); // element 128 is group 8's
}

test "a Q8_K tie goes to the even neighbour, away from what roundf would answer" {
    // iscale is exactly -1.0 here, so each product is the negation of its value and every half is
    // exact: ggml's magic-constant add answers 0, -2, -2, 0, 2 where `roundf` answers -1, -2, -3,
    // 1, 3. A Q8_0 block of the same values takes the roundf column (see quant/q8_0.zig).
    const x = row_with(&.{
        .{ .index = 255, .value = 127.0 },
        .{ .index = 0, .value = 0.5 },
        .{ .index = 1, .value = 1.5 },
        .{ .index = 2, .value = 2.5 },
        .{ .index = 3, .value = -0.5 },
        .{ .index = 4, .value = -2.5 },
    });
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    try std.testing.expectEqual(@as(u32, 0xBF80_0000), stored_scale_bits(&made));
    try std.testing.expectEqual(@as(i8, 0), stored_quant(&made, 0)); // -0.5 to the even 0
    try std.testing.expectEqual(@as(i8, -2), stored_quant(&made, 1));
    try std.testing.expectEqual(@as(i8, -2), stored_quant(&made, 2)); // -2.5 to the even -2
    try std.testing.expectEqual(@as(i8, 0), stored_quant(&made, 3)); // 0.5 to the even 0
    try std.testing.expectEqual(@as(i8, 2), stored_quant(&made, 4)); // 2.5 to the even 2
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 255));
    try std.testing.expectEqual(@as(i16, -2), stored_sum(&made, 0)); // the quants, not the values
    try std.testing.expectEqual(@as(i16, -127), stored_sum(&made, 15));
}

test "nearest_int rounds a half to the even neighbour and leaves a whole number alone" {
    // The five halves below are the whole of the difference between this rounding and `roundf`:
    // every other value in the window answers the same integer either way.
    try std.testing.expectEqual(@as(i32, 0), nearest_int(-0.5));
    try std.testing.expectEqual(@as(i32, 0), nearest_int(0.5));
    try std.testing.expectEqual(@as(i32, 2), nearest_int(1.5));
    try std.testing.expectEqual(@as(i32, 2), nearest_int(2.5));
    try std.testing.expectEqual(@as(i32, -2), nearest_int(-2.5));
    try std.testing.expectEqual(@as(i32, 64), nearest_int(63.5));
    try std.testing.expectEqual(@as(i32, -64), nearest_int(-63.5));
    try std.testing.expectEqual(@as(i32, 127), nearest_int(127.0));
    try std.testing.expectEqual(@as(i32, -127), nearest_int(-127.0));
    try std.testing.expectEqual(@as(i32, 4), nearest_int(4.49999));
    try std.testing.expectEqual(@as(i32, 5), nearest_int(4.50001));
    try std.testing.expectEqual(@as(i32, 0), nearest_int(0.0));
    for ([_]f32{ -0.5, 0.5, 2.5, -2.5 }) |half| {
        const roundf_answer: i32 = @intFromFloat(@round(half));
        try std.testing.expect(nearest_int(half) != roundf_answer); // not roundf's answer
    }
}

test "a Q8_K input that is not a whole block, and a buffer that is not a whole row, are refused" {
    var short: [block_elements - 1]f32 = @splat(1.0);
    var over: [block_elements + 1]f32 = @splat(1.0);
    var buffer: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_k(&short, &buffer));
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_k(&over, &buffer));
    const filler: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectEqualSlices(u8, &filler, &buffer);

    const one: [block_elements]f32 = @splat(1.0);
    var too_small: [block_bytes - 1]u8 = @splat(0xFF);
    var too_large: [block_bytes + 1]u8 = @splat(0xFF);
    try std.testing.expectError(error.SizeMismatch, quantize_q8_k(&one, &too_small));
    try std.testing.expectError(error.SizeMismatch, quantize_q8_k(&one, &too_large));
    const small_filler: [block_bytes - 1]u8 = @splat(0xFF);
    const large_filler: [block_bytes + 1]u8 = @splat(0xFF);
    try std.testing.expectEqualSlices(u8, &small_filler, &too_small);
    try std.testing.expectEqualSlices(u8, &large_filler, &too_large);

    // Two blocks cost 584 bytes, so 583 and 585 are refused while 584 is the accepted price.
    const two: [2 * block_elements]f32 = @splat(1.0);
    var off_by_one_low: [2 * block_bytes - 1]u8 = @splat(0xFF);
    var off_by_one_high: [2 * block_bytes + 1]u8 = @splat(0xFF);
    try std.testing.expectError(error.SizeMismatch, quantize_q8_k(&two, &off_by_one_low));
    try std.testing.expectError(error.SizeMismatch, quantize_q8_k(&two, &off_by_one_high));
    var fits: [2 * block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&two, &fits);
    for (0..2) |index| {
        const block = fits[index * block_bytes ..][0..block_bytes];
        try std.testing.expectEqual(@as(u32, 0xBC01_0204), stored_scale_bits(block)); // 1/(-127/1)
        try std.testing.expectEqual(@as(i8, -127), stored_quant(block, 0)); // every 1.0 of this row
        try std.testing.expectEqual(@as(i16, -2032), stored_sum(block, 0)); // 16 quants of -127
    }

    const empty: [0]f32 = .{};
    var none: [0]u8 = .{};
    try quantize_q8_k(&empty, &none);
    var stranded: [block_bytes]u8 = @splat(0xFF);
    const stranded_filler: [block_bytes]u8 = @splat(0xFF);
    try std.testing.expectError(error.SizeMismatch, quantize_q8_k(&empty, &stranded));
    try std.testing.expectEqualSlices(u8, &stranded_filler, &stranded);
}

test "a Q8_K block of 1e-38 values writes 292 zero bytes, and the next block keeps its own" {
    // -127 / 1e-38 is -inf, so this block's scale, 1/reciprocal, is no number at all: 292 zero
    // bytes, and the block after it is quantized as if nothing had happened.
    var x: [2 * block_elements]f32 = @splat(1e-38);
    x[256] = 1e-3;
    x[263] = 5.0;
    x[300] = -4.0;
    var made: [2 * block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    const zero: [block_bytes]u8 = @splat(0);
    try std.testing.expectEqualSlices(u8, &zero, made[0..block_bytes]);
    const second = made[block_bytes..];
    try std.testing.expectEqual(@as(u32, 0xBD21_4285), stored_scale_bits(second));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(second, 7));
    try std.testing.expectEqual(@as(i16, -127), stored_sum(second, 0));
}

test "a Q8_K block of f32 subnormals writes 292 zero bytes" {
    // 32 blocks' worth of the smallest value f32 holds: a value, not a refusal, and their
    // reciprocal overflows, so the block is empty.
    const smallest: f32 = @bitCast(@as(u32, 1)); // 1.4e-45
    const x: [block_elements]f32 = @splat(smallest);
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);
    const zero: [block_bytes]u8 = @splat(0);
    try std.testing.expectEqualSlices(u8, &zero, &made);
}

test "a Q8_K block whose reciprocal overflows writes 292 zero bytes" {
    // -127 / -3e-37 is +inf where -127 / -4e-37 (the test below) is a finite 3.18e38: the two
    // fixtures straddle the point where the division stops being a number.
    const x: [block_elements]f32 = row_with(&.{.{ .index = 7, .value = -3e-37 }});
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);
    const zero: [block_bytes]u8 = @splat(0);
    try std.testing.expectEqualSlices(u8, &zero, &made);
}

test "a Q8_K block whose scale is a subnormal f32 is quantized, reciprocal finite and all" {
    // ggml's `quantize_row_q8_K_ref` on these two values answers the scale bits 0x00224BD2, a
    // -127 for the -4e-37 that set it, a 64 for the 2e-37, and the two sums they belong to.
    const x: [block_elements]f32 = row_with(&.{
        .{ .index = 7, .value = -4e-37 },
        .{ .index = 20, .value = 2e-37 },
    });
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    try std.testing.expectEqual(@as(u32, 0x0022_4BD2), stored_scale_bits(&made));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 7));
    try std.testing.expectEqual(@as(i8, 64), stored_quant(&made, 20));
    try std.testing.expectEqual(@as(i16, -127), stored_sum(&made, 0));
    try std.testing.expectEqual(@as(i16, 64), stored_sum(&made, 1));
    for (0..block_elements) |index| {
        try std.testing.expect(@abs(stored_quant(&made, @intCast(index))) <= quant_max);
    }
}

test "a Q8_K block of the largest finite f32 keeps its scale, which an f32 can hold" {
    // Q8_K stores an f32, so the scale -2.68e36 that Q8_0 could not store survives here: the
    // reference answers these bytes, and the guard that zeroes a Q8_0 block does not fire.
    const x: [block_elements]f32 = @splat(std.math.floatMax(f32));
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &made);

    try std.testing.expectEqual(@as(u32, 0xFC01_0204), stored_scale_bits(&made));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 0));
    try std.testing.expectEqual(@as(i8, -127), stored_quant(&made, 255));
    try std.testing.expectEqual(@as(i16, -2032), stored_sum(&made, 0));
    try std.testing.expectEqual(@as(i16, -2032), stored_sum(&made, 15));
}

test "a NaN, an infinity and a negative infinity in a Q8_K block are refused" {
    const filler: [block_bytes]u8 = @splat(0xFF);
    const values = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (values, 0..) |value, case| {
        const at: u32 = @intCast(case * 100); // the first, a middle and the last element
        const x: [block_elements]f32 = row_with(&.{.{ .index = at, .value = value }});
        var made: [block_bytes]u8 = @splat(0xFF);
        try std.testing.expectError(error.NonFiniteActivation, quantize_q8_k(&x, &made));
        try std.testing.expectEqualSlices(u8, &filler, &made);
    }
}

test "a non-finite element of the second Q8_K block writes no byte of the row" {
    // The scan is over the row: the ordinary block that comes first is not quantized either.
    var x: [2 * block_elements]f32 = @splat(0);
    x[0] = 5.0;
    x[300] = -4.0;
    x[2 * block_elements - 1] = std.math.nan(f32);
    var made: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectError(error.NonFiniteActivation, quantize_q8_k(&x, &made));
    const filler: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectEqualSlices(u8, &filler, &made);
}

test "a Q8_K size guard answers before the non-finite scan of the row" {
    var short: [block_elements - 1]f32 = @splat(1.0);
    short[0] = std.math.nan(f32);
    var buffer: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_k(&short, &buffer));
    const filler: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectEqualSlices(u8, &filler, &buffer);

    const one: [block_elements]f32 = row_with(&.{.{ .index = 255, .value = std.math.inf(f32) }});
    var too_small: [block_bytes - 1]u8 = @splat(0xFF);
    try std.testing.expectError(error.SizeMismatch, quantize_q8_k(&one, &too_small));
    const small_filler: [block_bytes - 1]u8 = @splat(0xFF);
    try std.testing.expectEqualSlices(u8, &small_filler, &too_small);
}
