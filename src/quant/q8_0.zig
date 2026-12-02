//! One Q8_0 tensor row dequantized to f32: a port of `dequantize_row_q8_0`
//! (`ggml/src/ggml-quants.c:553`). Its `block_q8_0` (`ggml/src/ggml-common.h:252`) is one stored
//! f16 scale followed by `QK8_0` = 32 signed-byte quants, so a block costs 34 bytes and holds 32
//! elements. The scale is converted once per block by the same f16 conversion `quant/float.zig`
//! uses, and every element is that scale times the converted quant: the C function's float
//! operations in its order, no fused multiply-add and nothing reassociated, so each value is
//! bit-identical to the one ggml writes. A quant is signed, so the byte `0x80` is -128 and the
//! byte `0x7F` is 127.
//!
//! `quant/dequantize.zig` prices the row before handing it here, so both arguments arrive with
//! their sizes already agreed on. The two asserts below check that agreement instead of answering
//! with an error, exactly as the row functions of `quant/float.zig` do.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");

/// Elements in one Q8_0 block. Units: elements. `QK8_0` of `ggml-common.h`.
const block_elements: u32 = 32;
/// Bytes in one Q8_0 block. Units: bytes. `sizeof(block_q8_0)` of `ggml-common.h`.
const block_bytes: u32 = 34;
/// Bytes of the stored f16 scale at the front of a block. Units: bytes.
const scale_bytes: u32 = 2;
/// The largest magnitude one Q8_0 quant holds. Units: quants.
const quant_max: u8 = 127;
/// What a block's largest magnitude is divided by to become its scale. Units: none.
const scale_divisor: f32 = 127.0;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q8_0));
    assert(block_bytes == tensor_type_module.block_bytes(.q8_0));
    // The scale and one signed byte per element are the whole block, so the byte the quant
    // loop stops at is the byte the next block starts at.
    assert(block_bytes == scale_bytes + block_elements);
    assert(@as(f32, @floatFromInt(quant_max)) == scale_divisor); // one number, two names
}

/// Test helper: a NaN that no quant of a block can produce, so a test can tell an element
/// the row function never wrote from one it wrote as zero. Units: none.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Every element of one contiguous row of Q8_0 blocks, each block's own scale times each of its
/// own quants. `out` has `out.len` elements and every one of them is written.
pub fn dequantize_q8_0(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes); // the caller's price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_scale: u16 = std.mem.readInt(u16, blocks[base..][0..scale_bytes], .little);
        const scale: f32 = float.f16_to_f32(stored_scale);
        for (0..block_elements) |element_index| {
            const quant: i8 = @bitCast(blocks[base + scale_bytes + element_index]);
            out[block_index * block_elements + element_index] =
                @as(f32, @floatFromInt(quant)) * scale;
        }
    }
}

/// The row `x` quantized into whole Q8_0 blocks written to `blocks`: `x.len` must be a whole
/// number of `block_elements` and `blocks.len` the price of that row in `block_bytes`, else
/// `error.NotBlockAligned` and `error.SizeMismatch` answer before any byte is written. `x` is only
/// read and nothing is allocated.
///
/// Ported from ggml-quants.c, `quantize_row_q8_0_ref`, the `from_float` of the Q8_0 CPU traits.
/// Its rounding is `roundf`, so a tie goes away from zero; Q8_K's `nearest_int` sends a tie to the
/// even neighbour, which is why the two formats do not share a rounding step. A block of no
/// A block of no magnitude needs no branch of its own: its scale and quants are all 0.
pub fn quantize_q8_0(x: []const f32, blocks: []u8) !void {
    if (x.len % block_elements != 0) return error.NotBlockAligned; // a cut block is not a row
    const block_count = @divExact(x.len, block_elements);
    if (blocks.len != block_count * block_bytes) return error.SizeMismatch; // the caller's price

    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const elements: []const f32 = x[block_index * block_elements ..][0..block_elements];

        var amax: f32 = 0.0;
        for (elements) |value| {
            const magnitude: f32 = @abs(value);
            if (magnitude > amax) amax = magnitude;
        }
        const scale: f32 = amax / scale_divisor;
        const reciprocal: f32 = if (scale == 0.0) 0.0 else 1.0 / scale;

        const stored_scale: u16 = @bitCast(@as(f16, @floatCast(scale)));
        std.mem.writeInt(u16, blocks[base..][0..scale_bytes], stored_scale, .little);
        assert(stored_scale == std.mem.readInt(u16, blocks[base..][0..scale_bytes], .little));

        var largest_quant: u8 = 0;
        for (elements, 0..) |value, index| {
            const quant: i8 = @intFromFloat(@round(value * reciprocal));
            blocks[base + scale_bytes + index] = @bitCast(quant);
            const magnitude: u8 = @abs(quant);
            if (magnitude > largest_quant) largest_quant = magnitude;
        }
        // The block's own largest element is the one the scale was made from, so a block of any
        // magnitude holds a 127 and a block of none holds nothing but zeros.
        if (scale == 0.0) assert(largest_quant == 0) else assert(largest_quant == quant_max);
    }
}

test "a Q8_0 quant is a signed byte, from -128 to 127" {
    // One block: the f16 scale 1.0 at bytes 0 and 1, then the quants from byte 2 on.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // 0x3C00 is f16 1.0
    blocks[2] = 0x80; // -128, the one a read of an unsigned byte turns into +128
    blocks[3] = 0x7F; // 127
    blocks[4] = 0xFF; // -1
    blocks[5] = 0x01; // 1
    blocks[6] = 0x00; // 0
    blocks[7] = 0x80;
    blocks[8] = 0x7F;

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q8_0(&blocks, &values);

    const made = [_]u32{
        0xC300_0000, 0x42FE_0000, 0xBF80_0000, 0x3F80_0000, 0x0000_0000, 0xC300_0000,
        0x42FE_0000,
    };
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // The block's other 25 quants are zero bytes, and their elements still get written: an
    // unwritten one keeps the NaN it started as.
    for (values[made.len..]) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0x0000_0000), bits);
    }
    // The sign of the value is the sign of the byte, not of the scale.
    try std.testing.expect(std.math.signbit(values[0]));
    try std.testing.expect(!std.math.signbit(values[1]));
}

test "the Q8_0 scale is the f16 at the block's front, converted before it multiplies" {
    // The scale read little-endian is 0x2E66, f16 0.0999755859375: neither an f32 word read at
    // byte 0, nor a big-endian 0x662E, nor the raw pattern taken as an f32 gives these products.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[0] = 0x66;
    blocks[1] = 0x2E;
    blocks[2] = 0x80; // -128
    blocks[3] = 0x7F; // 127
    blocks[4] = 0x01; // +1
    blocks[5] = 0xFF; // -1

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q8_0(&blocks, &values);

    const made = [_]u32{ 0xC14C_C000, 0x414B_2680, 0x3DCC_C000, 0xBDCC_C000 };
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // +1 and -1 of this block differ in no bit but the sign one, which is what one converted
    // scale per block and a sign-free quant give.
    const plus_one: u32 = @bitCast(values[2]);
    const minus_one: u32 = @bitCast(values[3]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), plus_one ^ minus_one);
}

test "every block of a Q8_0 row uses its own scale and its own 34 bytes" {
    // Three blocks: byte 0, byte 34 and byte 68, with scales 1.0, 2.0 and 0.5. Two quants of
    // each block are non-zero, and the stride each value lands on is the one this format has.
    var blocks: [3 * block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // 1.0
    blocks[2] = 0x01;
    blocks[3] = 0x02;
    blocks[34] = 0x00;
    blocks[35] = 0x40; // 2.0
    blocks[36] = 0x7F; // 127
    blocks[37] = 0x80; // -128
    blocks[68] = 0x00;
    blocks[69] = 0x38; // 0.5
    blocks[70] = 0x7F; // 127
    blocks[71] = 0x01; // 1

    var values: [3 * block_elements]f32 = @splat(unwritten);
    dequantize_q8_0(&blocks, &values);

    const at = [_]u8{ 0, 1, 32, 33, 64, 65 };
    const made = [_]u32{
        0x3F80_0000, 0x4000_0000, 0x437E_0000, 0xC380_0000, 0x427E_0000, 0x3F00_0000,
    };
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // The 90 quants that no case above names are zero bytes, and all 96 elements are written.
    for (values, 0..) |value, index| {
        if (index % block_elements < 2) continue;
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0x0000_0000), bits);
    }
}

/// Test helper: the f16 scale of the block's first scale, as the bits the caller sees.
fn block_scale(block: []const u8) u16 {
    return std.mem.readInt(u16, block[0..scale_bytes], .little);
}

/// Test helper: the quant a Q8_0 block stores for one element of its block.
fn block_quant(block: []const u8, index: u32) i8 {
    return @bitCast(block[scale_bytes + index]);
}

test "amax over 127 becomes the f16 scale, and every value is rounded against its reciprocal" {
    // ggml's `quantize_row_q8_0_ref` on these 32 values answers the 34 bytes below, and they are
    // the whole claim of this test: the scale at bytes 0 and 1 is f16 of 3.0/127, the largest
    // magnitude here, and every quant is `roundf` of the value times the reciprocal of that scale.
    var x: [block_elements]f32 = @splat(0);
    x[0] = 3.0;
    x[1] = -1.5;
    x[2] = 0.25;
    x[3] = -0.125;
    x[4] = 1.0;
    x[5] = 2.5;
    x[6] = -2.75;
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);

    const want = [_]u8{
        0x0C, 0x26, 0x7F, 0xC0, 0x0B, 0xFB, 0x2A, 0x6A, 0x8C, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    try std.testing.expectEqualSlices(u8, &want, &made);
    // 0x260C is f16 0.023620605, the nearest f16 to 3.0/127: an f32 scale written as four bytes,
    // or 3.0/128, or 3.0 itself, all give other bytes at the block's front.
    try std.testing.expectEqual(@as(u16, 0x260C), block_scale(&made));
    try std.testing.expectEqual(@as(i8, 127), block_quant(&made, 0)); // the largest element
    try std.testing.expectEqual(@as(i8, -5), block_quant(&made, 3)); // -0.125 scaled
    try std.testing.expectEqual(@as(u8, 127), @abs(@as(i8, @bitCast(made[scale_bytes]))));
    for (made[scale_bytes..]) |byte| {
        try std.testing.expect(@abs(@as(i8, @bitCast(byte))) <= quant_max); // inside the range
    }
}

test "an all-zero Q8_0 block stores a zero scale and zero quants" {
    const x: [block_elements]f32 = @splat(0);
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);
    const want: [block_bytes]u8 = @splat(0);
    try std.testing.expectEqualSlices(u8, &want, &made);
    try std.testing.expectEqual(@as(u16, 0x0000), block_scale(&made));
}

test "a Q8_0 block's largest magnitude may be negative and its scale stays positive" {
    var x: [block_elements]f32 = @splat(0);
    x[0] = -5.0;
    x[1] = 4.0;
    x[2] = 4.5;
    x[3] = -4.5;
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);

    const want = [_]u8{
        0x0A, 0x29, 0x81, 0x66, 0x72, 0x8E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    try std.testing.expectEqualSlices(u8, &want, &made);
    // The scale is the magnitude, not the element it came from: 0x290A is positive, and the -5.0
    // that set it quantizes to -127 while 4.5 quantizes to 114. Q8_K signs its scale by the element
    // and would answer the other byte here.
    try std.testing.expectEqual(@as(u16, 0x290A), block_scale(&made));
    try std.testing.expect(!std.math.signbit(float.f16_to_f32(0x290A)));
    try std.testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(made[2])));
    try std.testing.expectEqual(@as(i8, 114), @as(i8, @bitCast(made[4])));
}

test "values that round to exactly plus or minus 127" {
    // The block's largest magnitude is 127.0 and the value 127.0 itself is absent, so the cap this
    // test pins is the values' own: nothing clamps a quant that is already inside it.
    var x: [block_elements]f32 = @splat(0);
    x[0] = -127.0;
    x[1] = -126.4;
    x[2] = 126.4;
    x[3] = 0.5;
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);

    const want = [_]u8{
        0x00, 0x3C, 0x81, 0x82, 0x7E, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    try std.testing.expectEqualSlices(u8, &want, &made);
    try std.testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(made[2])));
    try std.testing.expectEqual(@as(i8, -126), @as(i8, @bitCast(made[3])));
    try std.testing.expectEqual(@as(i8, 126), block_quant(&made, 2)); // the same size, other sign
    try std.testing.expectEqual(@as(u16, 0x3C00), block_scale(&made));
}

test "a Q8_0 tie rounds away from zero" {
    // amax is exactly 127.0, so the scale is exactly 1.0 as an f16 and every product is the value
    // itself: these five ties answer `roundf`, and Q8_K's `nearest_int` answers 0, 2, 2 and 0 for
    // the first four of them.
    var x: [block_elements]f32 = @splat(0);
    x[0] = 127.0;
    x[1] = 0.5;
    x[2] = 1.5;
    x[3] = 2.5;
    x[4] = -0.5;
    x[5] = -2.5;
    x[6] = -1.5;
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);

    const want = [_]u8{
        0x00, 0x3C, 0x7F, 0x01, 0x02, 0x03, 0xFF, 0xFD, 0xFE, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    try std.testing.expectEqualSlices(u8, &want, &made);
    try std.testing.expectEqual(@as(i8, 1), block_quant(&made, 1)); // 0.5 is 1 here, 0 to Q8_K
    try std.testing.expectEqual(@as(i8, 3), block_quant(&made, 3)); // 2.5 goes to 3, not 2
    try std.testing.expectEqual(@as(i8, -3), @as(i8, @bitCast(made[7]))); // and -2.5 to -3
    try std.testing.expectEqual(@as(i8, -1), block_quant(&made, 4)); // -0.5, where Q8_K answers 0
}

test "the f16 scale is rounded, and the block's largest value still reaches 127" {
    // 127.5/127 is not an f16: it stores as 1.00390625, below itself, so the reciprocal is a
    // little over 127/127.5 and the largest product is a little over 127 - still 127 after
    // rounding, which is why no quant needs a clamp on the way to the byte.
    var x: [block_elements]f32 = @splat(0);
    x[0] = 127.0;
    x[1] = -127.0;
    x[2] = 126.4;
    x[3] = -126.4;
    x[4] = 127.5;
    var made: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);

    const want = [_]u8{
        0x04, 0x3C, 0x7F, 0x81, 0x7E, 0x82, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    try std.testing.expectEqualSlices(u8, &want, &made);
    const stored: f32 = float.f16_to_f32(std.mem.readInt(u16, made[0..scale_bytes], .little));
    try std.testing.expectEqual(@as(u16, 0x3C04), block_scale(&made));
    try std.testing.expect(stored < 127.5 / 127.0); // the f16 went down, and the quant still fits
    try std.testing.expectEqual(@as(i8, 127), @as(i8, @bitCast(made[scale_bytes + 4])));
}

test "a Q8_0 row of two blocks costs 68 bytes, and a short row or buffer is refused" {
    // Two blocks of one row: the second is priced 34 bytes after the first and takes its own
    // scale, and every refusal below leaves the buffer exactly as it was handed over.
    var x: [2 * block_elements]f32 = @splat(0);
    x[0] = 2.0;
    x[1] = -3.0;
    x[2] = -0.75;
    x[35] = 0.5;
    x[42] = -0.25;
    x[52] = 7.0;
    x[53] = -7.0;
    var made: [2 * block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &made);

    const want = [_]u8{
        0x0C, 0x26, 0x55, 0x81, 0xE0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x2B, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFB, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x7F, 0x81, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    try std.testing.expectEqualSlices(u8, &want, &made);
    try std.testing.expectEqual(@as(u16, 0x2B0E), std.mem.readInt(u16, made[34..36], .little));
    try std.testing.expectEqual(@as(i8, 127), @as(i8, @bitCast(made[34 + 20 + 2])));
    try std.testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(made[34 + 21 + 2])));

    const filler: [2 * block_bytes]u8 = @splat(0xFF);
    var short: [block_elements - 1]f32 = @splat(1.0);
    var over: [block_elements + 1]f32 = @splat(1.0);
    var buffer: [2 * block_bytes]u8 = @splat(0xFF);
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_0(&short, &buffer));
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_0(&over, &buffer));
    try std.testing.expectEqualSlices(u8, &filler, &buffer);

    const one: [block_elements]f32 = @splat(1.0);
    var too_small: [block_bytes - 1]u8 = @splat(0xFF);
    var too_large: [block_bytes + 1]u8 = @splat(0xFF);
    try std.testing.expectError(error.SizeMismatch, quantize_q8_0(&one, &too_small));
    try std.testing.expectError(error.SizeMismatch, quantize_q8_0(&one, &too_large));
    const too_small_filler: [block_bytes - 1]u8 = @splat(0xFF);
    const too_large_filler: [block_bytes + 1]u8 = @splat(0xFF);
    try std.testing.expectEqualSlices(u8, &too_small_filler, &too_small);
    try std.testing.expectEqualSlices(u8, &too_large_filler, &too_large);

    // No row at all is a row of no blocks: accepted, and it writes nothing. A buffer with bytes in
    // it and no elements behind them is the one refusal that has no input to blame.
    const empty: [0]f32 = .{};
    var none: [0]u8 = .{};
    try quantize_q8_0(&empty, &none);
    var stranded: [block_bytes]u8 = @splat(0xFF);
    const stranded_filler: [block_bytes]u8 = @splat(0xFF);
    try std.testing.expectError(error.SizeMismatch, quantize_q8_0(&empty, &stranded));
    try std.testing.expectEqualSlices(u8, &stranded_filler, &stranded);
    // One block of zeros beside one of values, and the zero block keeps its own 34 bytes.
    var mixed: [2 * block_elements]f32 = @splat(0);
    mixed[32] = 1.0;
    var mixed_made: [2 * block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&mixed, &mixed_made);
    const zero_block: [block_bytes]u8 = @splat(0);
    try std.testing.expectEqualSlices(u8, &zero_block, mixed_made[0..block_bytes]);
    try std.testing.expectEqual(@as(i8, 127), block_quant(mixed_made[block_bytes..], 0));
}
