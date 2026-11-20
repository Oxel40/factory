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

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q8_0));
    assert(block_bytes == tensor_type_module.block_bytes(.q8_0));
    // The scale and one signed byte per element are the whole block, so the byte the quant
    // loop stops at is the byte the next block starts at.
    assert(block_bytes == scale_bytes + block_elements);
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
