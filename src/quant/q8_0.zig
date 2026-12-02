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
//!
//! `quantize_q8_0` writes that block from f32 values: a port of `quantize_row_q8_0_ref` of the
//! same C file. It prices a block by its widest magnitude divided by 127, stores that scale
//! narrowed to f16, and rounds each value by the reciprocal of that scale with `roundf`, a half
//! going away from zero. `quant/q8_k.zig` keeps the other rounding of that file, `nearest_int`,
//! which sends a half to the even neighbour, so the two are not interchangeable. A value of the
//! block times the reciprocal of the block's own scale never passes 127, so a quant fits a byte.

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
/// The largest magnitude a quant holds. Units: none. The `(1 << 7) - 1` the widest magnitude of a
/// block is divided by to price its scale.
const quant_limit: i32 = 127;
/// The same limit in the type that division is done in. Units: none.
const scale_limit: f32 = 127.0;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q8_0));
    assert(block_bytes == tensor_type_module.block_bytes(.q8_0));
    // The scale and one signed byte per element are the whole block, so the byte the quant
    // loop stops at is the byte the next block starts at.
    assert(block_bytes == scale_bytes + block_elements);
    assert(scale_bytes == @sizeOf(f16)); // `block_q8_0.d` is an f16
    assert(quant_limit == std.math.maxInt(i8));
    assert(scale_limit == @as(f32, @floatFromInt(quant_limit)));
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

/// `x` quantized into `blocks` as the Q8_0 `from_float` of `ggml-cpu` does, block by block: the
/// widest magnitude of a block prices its scale, and every value of that block is rounded once by
/// the reciprocal of that scale. `x.len` is a whole number of `block_elements`-element blocks,
/// `blocks.len` is exactly `x.len / block_elements × block_bytes` bytes, and every one of them is
/// written. Nothing is allocated: the caller owns `blocks`.
///
/// A value that is not finite has no quant, and a block so small that the reciprocal of its scale
/// does not fit f32 has no scale to multiply by, so both answer with an error instead of the
/// reference's conversion of an unrepresentable product to `int`.
pub fn quantize_q8_0(x: []const f32, blocks: []u8) !void {
    if (x.len % block_elements != 0) return error.NotBlockAligned;
    const block_count = @divExact(x.len, block_elements);
    if (blocks.len != block_count * block_bytes) return error.SizeMismatch;

    for (0..block_count) |index| {
        const base = index * block_bytes;
        const elements = x[index * block_elements ..][0..block_elements];
        var largest: f32 = 0.0; // the widest magnitude of this block, signless
        for (elements) |value| {
            if (!std.math.isFinite(value)) return error.NotFinite;
            const magnitude = @abs(value);
            if (magnitude > largest) largest = magnitude;
        }
        const scale: f32 = largest / scale_limit;
        const reciprocal: f32 = if (scale == 0.0) 0.0 else 1.0 / scale;
        if (!std.math.isFinite(reciprocal)) return error.ScaleNotFinite;
        const stored: u16 = @bitCast(@as(f16, @floatCast(scale)));
        std.mem.writeInt(u16, blocks[base..][0..scale_bytes], stored, .little);
        for (elements, 0..) |value, position| {
            assert(@abs(value) <= largest); // the scale was priced by this block's widest value
            const rounded: f32 = @round(value * reciprocal); // a half goes away from zero here
            assert(rounded >= -scale_limit and rounded <= scale_limit); // so it fits one byte
            blocks[base + scale_bytes + position] = @bitCast(@as(i8, @intFromFloat(rounded)));
        }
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

test "a Q8_0 block prices itself by its widest magnitude and writes an f16 scale and 32 quants" {
    // 127.0 is the widest value, so the scale is 127.0 / 127.0 = 1.0 and its f16 is exact; every
    // quant below is one rounding of the value itself. 126.6 and -126.6 round to 127 and -127.
    const values = [_]f32{ 127.0, -127.0, 126.6, -126.6, 0.4, 0.6, -0.6, 63.5, -63.5 };
    var x: [block_elements]f32 = @splat(0.0);
    for (values, 0..) |value, position| x[position] = value;
    var blocks: [block_bytes]u8 = @splat(0xFF); // a row the quantizer leaves alone stays 0xFF
    try quantize_q8_0(&x, &blocks);

    try std.testing.expectEqual(@as(u8, 0x00), blocks[0]); // f16 1.0 = 0x3C00, little-endian
    try std.testing.expectEqual(@as(u8, 0x3C), blocks[1]);
    const quants_want = [_]u8{ 0x7F, 0x81, 0x7F, 0x81, 0x00, 0x01, 0xFF, 0x40, 0xC0 };
    for (quants_want, 0..) |want, position| {
        try std.testing.expectEqual(want, blocks[scale_bytes + position]);
    }
    for (values.len..block_elements) |position| {
        try std.testing.expectEqual(@as(u8, 0), blocks[scale_bytes + position]);
    }
    // The widest quant the block reaches is 127, and no quant passes it in either direction.
    var widest: i32 = 0;
    for (0..block_elements) |position| {
        const quant: i8 = @bitCast(blocks[scale_bytes + position]);
        const signed: i32 = quant;
        const magnitude: i32 = if (signed < 0) -signed else signed;
        try std.testing.expect(magnitude <= 127);
        if (magnitude > widest) widest = magnitude;
    }
    try std.testing.expectEqual(@as(i32, 127), widest);
}

test "an all-zero Q8_0 block gets a zero scale and 32 zero quants" {
    const x: [block_elements]f32 = @splat(0.0);
    var blocks: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &blocks);
    for (blocks) |byte| {
        try std.testing.expectEqual(@as(u8, 0), byte); // the scale is +0.0, and so is every quant
    }
    const stored_scale: u16 = std.mem.readInt(u16, blocks[0..scale_bytes], .little);
    try std.testing.expectEqual(@as(u16, 0x0000), stored_scale);
}

test "Q8_0 breaks a half away from zero, where Q8_K breaks it to even" {
    // The scale is 1.0 again, so each quant is `roundf` of the value itself. nearest_int would
    // answer 0 for the two halves of 1 and 2 for the halves of 2.5.
    const values = [_]f32{ 127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5 };
    var x: [block_elements]f32 = @splat(0.0);
    for (values, 0..) |value, position| x[position] = value;
    var blocks: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &blocks);

    try std.testing.expectEqual(@as(u8, 0x3C), blocks[1]); // the scale is exactly 1.0 again
    const halves = [_]u8{ 0x7F, 0x01, 0xFF, 0x02, 0xFE, 0x03, 0xFD }; // 127, 1, -1, 2, -2, 3, -3
    for (halves, 0..) |want, position| {
        try std.testing.expectEqual(want, blocks[scale_bytes + position]);
    }
    for (values.len..block_elements) |position| {
        try std.testing.expectEqual(@as(u8, 0), blocks[scale_bytes + position]);
    }
}

test "Q8_0 refuses an input that is not a whole block, and a row of another width" {
    const x: [block_elements + 1]f32 = @splat(1.0);
    var blocks: [block_bytes + 2]u8 = @splat(0xFF);
    // One element short of a block and one past it: both refused, and 32 elements not.
    try std.testing.expectError(
        error.NotBlockAligned,
        quantize_q8_0(x[0 .. block_elements - 1], &blocks),
    );
    try std.testing.expectError(error.NotBlockAligned, quantize_q8_0(&x, &blocks));
    // A row one quant short of the block the input prices and one longer: both refused, and the
    // width the input prices not.
    try std.testing.expectError(
        error.SizeMismatch,
        quantize_q8_0(x[0..block_elements], blocks[0 .. block_bytes - 2]),
    );
    try std.testing.expectError(error.SizeMismatch, quantize_q8_0(x[0..block_elements], &blocks));
    // Every refusal wrote nothing: the buffer still holds a byte no quant of these fixtures is.
    for (blocks) |byte| {
        try std.testing.expectEqual(@as(u8, 0xFF), byte);
    }
    try quantize_q8_0(x[0..block_elements], blocks[0..block_bytes]);
    try std.testing.expectEqual(@as(u8, 0x7F), blocks[scale_bytes]); // 1.0 priced by itself
}

test "Q8_0 refuses a value that is not finite and a block too small for a scale" {
    var x: [block_elements]f32 = @splat(1.0);
    var blocks: [block_bytes]u8 = @splat(0xFF);
    const nan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    for ([_]f32{ nan, std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        @memset(&x, 1.0);
        x[block_elements - 1] = bad; // the last value, so the scan meets it wherever it stops
        try std.testing.expectError(error.NotFinite, quantize_q8_0(&x, &blocks));
    }
    // 1e-37 / 127 leaves the reciprocal of the scale past the widest f32: no scale prices this.
    @memset(&x, 1e-37);
    try std.testing.expectError(error.ScaleNotFinite, quantize_q8_0(&x, &blocks));
    // Nothing above wrote anything: every refusal answers before the block is touched.
    for (blocks) |byte| {
        try std.testing.expectEqual(@as(u8, 0xFF), byte);
    }
    // 1e-36 sits on the other side and its block is written whole. The scale that block stores is
    // zero: 1e-36 / 127 is below the smallest f16, so it underflows while quants reach 127.
    @memset(&x, 1e-36);
    try quantize_q8_0(&x, &blocks);
    const stored_scale: u16 = std.mem.readInt(u16, blocks[0..scale_bytes], .little);
    try std.testing.expectEqual(@as(u16, 0x0000), stored_scale);
    for (0..block_elements) |position| {
        try std.testing.expectEqual(@as(u8, 0x7F), blocks[scale_bytes + position]);
    }
}

test "the Q8_0 quantizer and the Q8_0 dequantizer agree on one block" {
    // 254.0 is the widest value, so the scale is 2.0, an exact f16, and each quant is the value
    // rounded to halves of 2.0. Reading the block back with this file's own row function puts
    // every element within half a scale of the value it came from.
    const values = [_]f32{ 254.0, -254.0, 1.0, -1.0, 3.0, 0.5 };
    var x: [block_elements]f32 = @splat(0.0);
    for (values, 0..) |value, position| x[position] = value;
    var blocks: [block_bytes]u8 = @splat(0xFF);
    try quantize_q8_0(&x, &blocks);

    try std.testing.expectEqual(@as(u8, 0x00), blocks[0]); // f16 2.0 = 0x4000, little-endian
    try std.testing.expectEqual(@as(u8, 0x40), blocks[1]);
    const quants_want = [_]u8{ 0x7F, 0x81, 0x01, 0xFF, 0x02, 0x00 }; // 127, -127, 1, -1, 2, 0
    for (quants_want, 0..) |want, position| {
        try std.testing.expectEqual(want, blocks[scale_bytes + position]);
    }

    var back: [block_elements]f32 = @splat(unwritten);
    dequantize_q8_0(&blocks, &back);
    const made = [_]f32{ 254.0, -254.0, 2.0, -2.0, 4.0, 0.0 };
    for (made, 0..) |want, position| {
        try std.testing.expectEqual(want, back[position]);
    }
    for (back, 0..) |value, position| {
        const error_of: f32 = @abs(value - x[position]);
        try std.testing.expect(error_of <= 1.0); // half the stored scale of 2.0
        if (position >= values.len) try std.testing.expectEqual(@as(f32, 0.0), value);
    }
}
