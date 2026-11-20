//! One Q2_0 tensor row dequantized to f32: a port of `dequantize_row_q2_0`
//! (`ggml/src/ggml-quants.c:439`). Its `block_q2_0` (`ggml/src/ggml-common.h:188`) is one stored
//! f16 scale followed by `QK2_0` / 4 = 16 bytes holding two bits per element, so a block costs 18
//! bytes and holds 64 elements. The code in bits 1..0 of a quant byte is that byte's first
//! element and bits 7..6 its fourth, and the four codes stand for -1, 0, +1 and +2: the code is
//! read as an integer and the bias comes off it before any float appears. The scale is converted
//! once per block by the same f16 conversion `quant/float.zig` uses and every element is that
//! scale times the converted quant, the C function's float operations in its order, so each value
//! is bit-identical to the one ggml writes.
//!
//! `quant/dequantize.zig` prices the row before handing it here, so both arguments arrive with
//! their sizes already agreed on. The two asserts below check that agreement instead of answering
//! with an error, exactly as the row functions of `quant/float.zig` do.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");

/// Elements in one Q2_0 block. Units: elements. `QK2_0` of `ggml-common.h`.
const block_elements: u32 = 64;
/// Bytes in one Q2_0 block. Units: bytes. `sizeof(block_q2_0)` of `ggml-common.h`.
const block_bytes: u32 = 18;
/// Bytes of the stored f16 scale at the front of a block. Units: bytes.
const scale_bytes: u32 = 2;
/// Elements packed into one byte of quants. Units: elements per byte.
const elements_per_byte: u32 = 4;
/// Bits one element's code sits above the one before it in the same byte. Units: bits.
const bits_per_element: u32 = 2;
/// The code `00` stands for this value: the four codes mean -1, 0, +1 and +2, so a code is
/// read as an integer and this comes off it before any float appears. Units: none.
const code_bias: i8 = 1;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q2_0));
    assert(block_bytes == tensor_type_module.block_bytes(.q2_0));
    // Two bits per element, so a block's quants are a whole number of bytes, and with the
    // scale they are the whole block: the byte the extraction stops at is the next block's.
    assert(block_bytes == scale_bytes + @divExact(block_elements, elements_per_byte));
    // Four codes fill a byte with no bit left over, which is what keeps the shift of a byte's
    // last element inside the byte instead of past its top.
    assert(elements_per_byte * bits_per_element == 8);
}

/// Test helper: a NaN that no code of a block can produce, so a test can tell an element the
/// row function never wrote from one it wrote as -1. Units: none.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Every element of one contiguous row of Q2_0 blocks, each block's own scale times each of its
/// own two-bit codes. `out` has `out.len` elements and every one of them is written.
pub fn dequantize_q2_0(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes); // the caller's price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_scale: u16 = std.mem.readInt(u16, blocks[base..][0..scale_bytes], .little);
        const scale: f32 = float.f16_to_f32(stored_scale);
        for (0..@divExact(block_elements, elements_per_byte)) |byte_index| {
            const codes: u8 = blocks[base + scale_bytes + byte_index];
            for (0..elements_per_byte) |sub_index| {
                const bit_shift: u3 = @intCast(sub_index * bits_per_element);
                const code: u2 = @truncate(codes >> bit_shift);
                const signed_code: i8 = @intCast(code);
                const quant: i8 = signed_code - code_bias;
                const element_index = sub_index + byte_index * elements_per_byte;
                out[block_index * block_elements + element_index] =
                    @as(f32, @floatFromInt(quant)) * scale;
            }
        }
    }
}

test "the four 2-bit codes mean -1, 0, +1 and +2 in each of a byte's four positions" {
    // Scale 1.0, then two quant bytes that put every code in every position of a byte once:
    // reading a byte from its top bits down lands on a different one of these eight.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // 0x3C00 is f16 1.0
    blocks[2] = 0xE4; // 11100100: codes 00, 01, 10, 11 from the low bits up
    blocks[3] = 0x1B; // 00011011: codes 11, 10, 01, 00

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q2_0(&blocks, &values);

    const made = [_]u32{
        0xBF80_0000, 0x0000_0000, 0x3F80_0000, 0x4000_0000, 0x4000_0000, 0x3F80_0000,
        0x0000_0000, 0xBF80_0000,
    };
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // The block's other 14 quant bytes are zero bits, and code `00` is -1 rather than 0: an
    // unbiased port, or an element left unwritten, shows up here.
    for (values[made.len..]) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0xBF80_0000), bits);
    }
}

test "a Q2_0 scale is the f16 at the block's front, and every code multiplies by it" {
    // 0x2E66 read little-endian, f16 0.0999755859375, times the four codes of one byte.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[0] = 0x66;
    blocks[1] = 0x2E;
    blocks[2] = 0xE4; // codes 00, 01, 10, 11

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q2_0(&blocks, &values);

    const made = [_]u32{ 0xBDCC_C000, 0x0000_0000, 0x3DCC_C000, 0x3E4C_C000 };
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // +2 of a block is the same mantissa one exponent up, so the scale came in through its own
    // word and not through the code's bits.
    const plus_one: u32 = @bitCast(values[2]);
    const plus_two: u32 = @bitCast(values[3]);
    try std.testing.expectEqual(plus_one + 0x0080_0000, plus_two);
    // Code `01` is zero, and zero times a scale is a positive zero.
    try std.testing.expect(!std.math.signbit(values[1]));
}

test "every block of a Q2_0 row uses its own scale and its own 18 bytes" {
    // Block 0 at byte 0 with scale 1.0 and only zero-bit quants; block 1 at byte 18 with scale
    // 2.0, a `11` code in the low position of its first quant byte (byte 20) and another in the
    // high position of its last (byte 35, the row's last byte).
    var blocks: [2 * block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // 1.0
    blocks[18] = 0x00;
    blocks[19] = 0x40; // 2.0
    blocks[20] = 0x03; // code 11 in bits 1..0 of block 1's first quant byte
    blocks[35] = 0xC0; // code 11 in bits 7..6 of the row's last quant byte

    var values: [2 * block_elements]f32 = @splat(unwritten);
    dequantize_q2_0(&blocks, &values);

    const at = [_]u8{ 0, 63, 64, 65, 127 };
    const made = [_]u32{ 0xBF80_0000, 0xBF80_0000, 0x4080_0000, 0xC000_0000, 0x4080_0000 };
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // Element 63 is block 0's last and 127 is the row's last. Block 1's own bytes are 18 to 35,
    // so a stride other than 18 moves element 127 off the byte it comes from while leaving 63
    // alone, and one scale kept for both blocks moves 64, 65 and 127 together. All 128 elements
    // are written.
    for (values[1..64]) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0xBF80_0000), bits);
    }
    for (values[66..127]) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0xC000_0000), bits);
    }
}
