//! One Q8_K block row of an input vector, quantized the way ggml-cpu's Q8_K `from_float` does: a
//! port of `quantize_row_q8_K_ref` (`ggml/src/ggml-quants.c`). `block_q8_K` of `ggml-common.h` is
//! one f32 scale, `QK_K` = 256 signed-byte quants and 16 `i16` sums, so a block is 292 bytes and
//! holds 256 elements. Each sum is one run of 16 of the block's own quants added up.
//!
//! The scale is priced by the block's largest magnitude with its sign: `iscale` is -127 over that
//! signed value and the stored scale is `1.0 / iscale`, not 127 over the unsigned magnitude. So a
//! block whose widest value is negative stores a scale of the opposite sign, and the sign of a
//! quant is that of its value times the sign of that scale. Each quant is `nearest_int` of the
//! scaled value, the magic-number rounding of the same C file, which breaks a half to even. The
//! rounding Q8_0 uses, `roundf`, breaks a half away from zero: at 0.5 and 2.5 the two answers
//! differ, at 1.5 they agree.
//!
//! Q8_K is deliberately absent from `gguf/tensor_type.zig`, the table of tensor row types: nothing
//! in the runtime reads a Q8_K tensor row yet, and the sizes below are pinned to the ggml struct
//! instead.

const std = @import("std");
const assert = std.debug.assert;

/// Elements in one Q8_K block. Units: elements. `QK_K` of `ggml-common.h`.
const block_elements: u32 = 256;
/// Bytes in one Q8_K block. Units: bytes. `sizeof(block_q8_K)` of `ggml-common.h`.
const block_bytes: u32 = 292;
/// Bytes of the stored f32 scale at the front of a block. Units: bytes.
const scale_bytes: u32 = 4;
/// Bytes of one stored sum of quants. Units: bytes. One `i16`.
const sum_bytes: u32 = 2;
/// Sums in one block. Units: sums per block.
const sum_count: u32 = 16;
/// Quants one sum adds up. Units: quants per sum.
const sum_elements: u32 = 16;
/// The largest magnitude a quant holds. Units: none. The `127` of the reference's `MIN(127, v)`.
const quant_limit: i32 = 127;
/// The same limit in the f32 the block's multiplier is priced in. Units: none.
const scale_limit: f32 = 127.0;

comptime {
    // The scale, one signed byte per element and one `i16` per sum are the whole struct.
    assert(block_bytes == scale_bytes + block_elements + sum_count * sum_bytes);
    assert(sum_count * sum_elements == block_elements); // the sums cover every quant once
    assert(scale_bytes == @sizeOf(f32)); // `block_q8_K.d` is a float
    assert(sum_bytes == @sizeOf(i16)); // `block_q8_K.bsums` is an i16
    assert(quant_limit == std.math.maxInt(i8));
    assert(scale_limit == @as(f32, @floatFromInt(quant_limit)));
    // The widest sum of one group of quants fits the i16 the block stores it in.
    assert(@as(i32, sum_elements) * quant_limit <= std.math.maxInt(i16));
}

/// The `int` the reference rounds a float to: `nearest_int` of `ggml-quants.c` adds a magic
/// constant that puts the value in a range where one ulp is one, and reads the low mantissa bits
/// back as the rounded number. The addition rounds to nearest, so a half goes to the even one
/// — `roundf` sends it away from zero, and this is not the same function.
fn nearest_int(value: f32) i32 {
    assert(@abs(value) <= 4194303.0); // 2^22 - 1, the bound the reference puts on its own trick
    const shifted: f32 = value + 12582912.0; // 1.5 * 2^23: one ulp of the sum is one
    const bits: u32 = @bitCast(shifted);
    return @as(i32, @intCast(bits & 0x007F_FFFF)) - 0x0040_0000;
}

/// Quantize `x` into `blocks` as the Q8_K `from_float` of `ggml-cpu` does, block by block: the
/// largest magnitude of the block with its sign prices the scale, and every value is scaled,
/// rounded and capped at that limit. `x.len` is a whole number of blocks of `block_elements`
/// elements and `blocks.len` is exactly `x.len / block_elements × block_bytes` bytes, of which
/// every one is written. Nothing is allocated: the caller owns `blocks`.
///
/// A value that is not finite has no quant, and a block whose widest value is so small that
/// `-scale_limit / signed_max` does not fit f32 has no multiplier to scale its values by, so both
/// answer with an error instead of the reference's conversion of an unrepresentable product to
/// `int`.
pub fn quantize_q8_k(x: []const f32, blocks: []u8) !void {
    if (x.len % block_elements != 0) return error.NotBlockAligned;
    const block_count = @divExact(x.len, block_elements);
    if (blocks.len != block_count * block_bytes) return error.SizeMismatch;

    for (0..block_count) |index| {
        const base = index * block_bytes;
        const elements = x[index * block_elements ..][0..block_elements];
        var signed_max: f32 = 0.0; // the widest value itself, sign and all
        var largest: f32 = 0.0; // and its magnitude
        for (elements) |value| {
            if (!std.math.isFinite(value)) return error.NotFinite;
            const magnitude = @abs(value);
            if (magnitude > largest) {
                largest = magnitude;
                signed_max = value;
            }
        }
        assert(@abs(signed_max) == largest); // one scan kept both halves of the same value

        if (largest == 0.0) {
            // The reference's all-zero branch zeroes the scale and the quants; these are the sums
            // of the zero quants it just stored.
            write_scale(blocks[base..][0..scale_bytes], 0.0);
            @memset(blocks[base + scale_bytes ..][0..block_elements], 0);
            @memset(blocks[base + scale_bytes + block_elements ..][0 .. sum_count * sum_bytes], 0);
            continue;
        }

        const iscale: f32 = -scale_limit / signed_max;
        if (!std.math.isFinite(iscale)) return error.ScaleNotFinite;
        const quants = blocks[base + scale_bytes ..][0..block_elements];
        for (quants, 0..) |*slot, position| {
            const rounded = nearest_int(iscale * elements[position]);
            assert(rounded >= -quant_limit and rounded <= quant_limit); // the cap never caps
            slot.* = @bitCast(@as(i8, @truncate(@min(quant_limit, rounded))));
        }
        for (0..sum_count) |group| {
            var sum: i32 = 0;
            for (0..sum_elements) |part| {
                sum += @as(i8, @bitCast(quants[group * sum_elements + part]));
            }
            const at = base + scale_bytes + block_elements + group * sum_bytes;
            std.mem.writeInt(i16, blocks[at..][0..sum_bytes], @intCast(sum), .little);
        }
        write_scale(blocks[base..][0..scale_bytes], 1.0 / iscale);
    }
}

/// The block's scale, as the four bytes `block_q8_K.d` stores it.
fn write_scale(at: []u8, scale: f32) void {
    std.mem.writeInt(u32, at[0..scale_bytes], @bitCast(scale), .little);
}

test "a Q8_K block prices its own largest magnitude and writes d, 256 quants and 16 sums" {
    // 256 values in 16 groups of 16: every value of group g is +(g+1) for odd g and -(g+1) for an
    // even one, and element 0 replaces the first of group 0 with 127.0, the widest value, so
    // `iscale` is -1.0.
    var x: [block_elements]f32 = undefined;
    for (0..block_elements) |position| {
        const group = position / sum_elements;
        const magnitude: f32 = if (position == 0) 127.0 else @floatFromInt(group + 1);
        const sign: f32 = if (group % 2 == 1 or position == 0) 1.0 else -1.0;
        x[position] = magnitude * sign;
    }
    var blocks: [block_bytes]u8 = @splat(0xFF); // a row the quantizer leaves alone stays 0xFF
    try quantize_q8_k(&x, &blocks);

    // The scale is 1.0 / iscale = -1.0: negative, because the widest value is positive.
    const scale_bytes_want = [_]u8{ 0x00, 0x00, 0x80, 0xBF };
    for (scale_bytes_want, 0..) |want, position| {
        try std.testing.expectEqual(want, blocks[position]);
    }

    // Every quant of group g is the same byte, the group's value times -1; element 0 holds the
    // block's widest value and becomes -127.
    const group_quant = [_]u8{
        0x01, 0xFE, 0x03, 0xFC, 0x05, 0xFA, 0x07, 0xF8,
        0x09, 0xF6, 0x0B, 0xF4, 0x0D, 0xF2, 0x0F, 0xF0,
    };
    for (0..block_elements) |position| {
        const want: u8 = if (position == 0) 0x81 else group_quant[position / sum_elements];
        try std.testing.expectEqual(want, blocks[scale_bytes + position]);
    }
    // The widest quant the block reaches is -127, and nothing passes 127 in either direction.
    var widest: i32 = 0;
    for (0..block_elements) |position| {
        const quant: i8 = @bitCast(blocks[scale_bytes + position]);
        const signed: i32 = quant;
        const magnitude: i32 = if (signed < 0) -signed else signed;
        try std.testing.expect(magnitude <= 127);
        if (magnitude > widest) widest = magnitude;
    }
    try std.testing.expectEqual(@as(i32, 127), widest);

    // Each sum is its group's 16 quants added up: group 0 is -127 and fifteen 1s, and every other
    // group is 16 copies of one quant.
    const sums_want = [_]i16{
        -112, -32,  48,  -64,  80,  -96,  112, -128,
        144,  -160, 176, -192, 208, -224, 240, -256,
    };
    for (sums_want, 0..) |want, group| {
        const at = scale_bytes + block_elements + group * sum_bytes;
        const stored: i16 = std.mem.readInt(i16, blocks[at..][0..sum_bytes], .little);
        try std.testing.expectEqual(want, stored);
    }
}

test "a Q8_K block whose largest magnitude is negative prices it with a signed max" {
    // Two blocks holding the same pair in the other order. The reference keeps the first of two
    // values of equal magnitude, so the first block is priced by -8.0 and the second by 8.0, and
    // the two scales differ in the sign bit alone.
    var x: [2 * block_elements]f32 = @splat(0.0);
    x[0] = -8.0;
    x[1] = 8.0;
    x[block_elements] = 8.0;
    x[block_elements + 1] = -8.0;
    var blocks: [2 * block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &blocks);

    const first_scale: u32 = std.mem.readInt(u32, blocks[0..scale_bytes], .little);
    const second_at = blocks[block_bytes..][0..scale_bytes];
    const second_scale: u32 = std.mem.readInt(u32, second_at, .little);
    // 1.0 / (127.0 / 8.0): the scale of the block priced by -8.0, bits and all.
    try std.testing.expectEqual(@as(u32, 0x3D81_0204), first_scale);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), first_scale ^ second_scale);
    try std.testing.expect(!std.math.signbit(@as(f32, @bitCast(first_scale))));
    try std.testing.expect(std.math.signbit(@as(f32, @bitCast(second_scale))));

    // Each block's widest value carries its sign into the scale, so the value that prices a block
    // becomes -127 and the one of the other sign becomes 127 whichever order they are in.
    const quant_at = [_]u32{ scale_bytes, scale_bytes + 1 };
    const quants_want = [_]u8{ 0x81, 0x7F }; // -127, 127
    for (quant_at, quants_want) |at, want| {
        try std.testing.expectEqual(want, blocks[at]);
        try std.testing.expectEqual(want, blocks[block_bytes + at]);
    }
    // And the sums of the two blocks are equal, because their quants are.
    for (0..sum_count) |group| {
        const at = scale_bytes + block_elements + group * sum_bytes;
        const first: i16 = std.mem.readInt(i16, blocks[at..][0..sum_bytes], .little);
        const second: i16 = std.mem.readInt(
            i16,
            blocks[block_bytes + at ..][0..sum_bytes],
            .little,
        );
        try std.testing.expectEqual(first, second);
        try std.testing.expectEqual(@as(i16, 0), first);
    }
    // The 508 zero values of both blocks became zero quants, so each sum above adds up only the
    // two named values.
    for (2..block_elements) |position| {
        try std.testing.expectEqual(@as(u8, 0), blocks[scale_bytes + position]);
        try std.testing.expectEqual(@as(u8, 0), blocks[block_bytes + scale_bytes + position]);
    }
}

test "an all-zero Q8_K block gets a zero scale, zero quants and zero sums" {
    const x: [block_elements]f32 = @splat(0.0);
    var blocks: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &blocks);
    for (blocks) |byte| {
        try std.testing.expectEqual(@as(u8, 0), byte); // all 292 of them, sums included
    }
    // The zero scale is +0.0 and not -0.0: the two compare equal and store different bits.
    try std.testing.expectEqual(@as(u32, 0x0000_0000), first_scale_of(&blocks));
    try std.testing.expect(!std.math.signbit(@as(f32, @bitCast(first_scale_of(&blocks)))));
}

/// Test helper: the f32 scale of the first block of a Q8_K row, as its stored bits.
fn first_scale_of(blocks: []const u8) u32 {
    assert(blocks.len >= scale_bytes); // Precondition: the block's scale lies in these bytes
    return std.mem.readInt(u32, blocks[0..scale_bytes], .little);
}

test "nearest_int breaks a half to even, where roundf breaks it away from zero" {
    // 127.0 is the widest value, so iscale is exactly -1.0 and each quant is `nearest_int` of the
    // value with its sign flipped, which sends a half to the even neighbour. roundf does not: it
    // sends 0.5 and 2.5 away from zero.
    const values = [_]f32{ 127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5 };
    var x: [block_elements]f32 = @splat(0.0);
    for (values, 0..) |value, position| x[position] = value;
    var blocks: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_k(&x, &blocks);

    const halves = [_]u8{ 0x81, 0x00, 0x00, 0xFE, 0x02, 0xFE, 0x02 }; // -127, 0, 0, -2, 2, -2, 2
    for (halves, 0..) |want, position| {
        try std.testing.expectEqual(want, blocks[scale_bytes + position]);
    }
    for (values.len..block_elements) |position| {
        try std.testing.expectEqual(@as(u8, 0), blocks[scale_bytes + position]);
    }
    // Group 0's sum is the seven named quants; the other groups hold only zero quants.
    const stored: i16 = std.mem.readInt(
        i16,
        blocks[scale_bytes + block_elements ..][0..sum_bytes],
        .little,
    );
    try std.testing.expectEqual(@as(i16, -127), stored);
}

test "Q8_K refuses an input that is not a whole block, and a row of the wrong width" {
    const x: [block_elements + 1]f32 = @splat(1.0);
    var blocks: [block_bytes + sum_bytes]u8 = @splat(0xFF);
    // One element short of a block and one past it: both refused, and 256 elements not.
    try std.testing.expectError(
        error.NotBlockAligned,
        quantize_q8_k(x[0 .. block_elements - 1], &blocks),
    );
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_k(&x, &blocks));
    // A row one sum short of what the input prices, and one sum longer: both refused, and the
    // width the input prices not.
    try std.testing.expectError(
        error.SizeMismatch,
        quantize_q8_k(x[0..block_elements], blocks[0 .. block_bytes - sum_bytes]),
    );
    try std.testing.expectError(
        error.SizeMismatch,
        quantize_q8_k(x[0..block_elements], &blocks),
    );
    // Every refusal wrote nothing: the buffer still holds a byte no quant of these fixtures is.
    for (blocks) |byte| {
        try std.testing.expectEqual(@as(u8, 0xFF), byte);
    }
    try quantize_q8_k(x[0..block_elements], blocks[0..block_bytes]);
    // The block of 1.0s prices itself at -127: `iscale` is -127.0 / 1.0 and the quant is that times
    // the value.
    try std.testing.expectEqual(@as(u8, 0x81), blocks[scale_bytes]);
}

test "Q8_K refuses a value that is not finite, and a block too small to price" {
    var x: [block_elements]f32 = @splat(1.0);
    var blocks: [block_bytes]u8 = @splat(0xFF);
    const nan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    for ([_]f32{ nan, std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        @memset(&x, 1.0);
        x[block_elements - 1] = bad; // the last value, so the scan meets it wherever it stops
        try std.testing.expectError(error.NotFinite, quantize_q8_k(&x, &blocks));
    }
    // -127 / 1e-37 does not fit f32, so this block has no scale; 1e-37 is refused whole.
    @memset(&x, 1e-37);
    try std.testing.expectError(error.ScaleNotFinite, quantize_q8_k(&x, &blocks));
    // Nothing above wrote anything: every refusal answers before the block is touched.
    for (blocks) |byte| {
        try std.testing.expectEqual(@as(u8, 0xFF), byte);
    }
    // 1e-36 sits on the other side of that boundary, and its block is written whole.
    @memset(&x, 1e-36);
    try quantize_q8_k(&x, &blocks);
    try std.testing.expectEqual(@as(u32, 0x8055_BD8E), first_scale_of(&blocks)); // 1.0 / iscale
    for (0..block_elements) |position| {
        try std.testing.expectEqual(@as(u8, 0x81), blocks[scale_bytes + position]); // -127
    }
    for (0..sum_count) |group| {
        const at = scale_bytes + block_elements + group * sum_bytes;
        const stored: i16 = std.mem.readInt(i16, blocks[at..][0..sum_bytes], .little);
        try std.testing.expectEqual(@as(i16, -2032), stored); // 16 quants of -127
    }
    // The whole row was written: 0xFF is the byte the buffer started as, and this fixture leaves it
    // nowhere in the row.
    for (blocks) |byte| {
        try std.testing.expect(byte != 0xFF);
    }
}
