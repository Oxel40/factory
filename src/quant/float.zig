//! The three unquantized float formats of `src/gguf/tensor_type.zig`, dequantized to f32: F32,
//! F16 and BF16. One contiguous row of stored bytes goes in and `out.len` values come out, and a
//! row is exactly `out.len × element bytes` wide — the same relation `row_bytes` prices, because
//! one block of each of these three types is one element.
//!
//! The bit-level conversions are ggml's, operation for operation, so every stored pattern comes
//! out bit-identical, NaN payloads and subnormals included. `ggml_fp16_to_fp32`
//! (`ggml/src/ggml.c:449`) reaches `ggml_compute_fp16_to_fp32` (`ggml/src/ggml-impl.h:396`)
//! through `GGML_FP16_TO_FP32` (`ggml-impl.h:448`), and `ggml_bf16_to_fp32` (`ggml.c:459`)
//! reaches `ggml_compute_bf16_to_fp32` (`ggml-impl.h:606`) through `GGML_BF16_TO_FP32`
//! (`ggml-impl.h:639`). F32 has no conversion to reproduce: its `type_traits` entry
//! (`ggml.c:663`) sets no `to_float` field, so its bytes are copied unchanged.

const std = @import("std");
const assert = std.debug.assert;

/// Bytes per element of each unquantized format. Units: bytes per element. One element is one
/// block for these three types, so each value is also that type's `block_bytes`.
pub const f32_element_bytes: u32 = 4; // sizeof(float) (`ggml-common.h`)
pub const f16_element_bytes: u32 = 2; // sizeof(ggml_fp16_t)
pub const bf16_element_bytes: u32 = 2; // sizeof(ggml_bf16_t)

comptime {
    // Each width is the C type it is named for, and not a number copied out of a document:
    // `ggml-common.h` stores F16 and BF16 in a `uint16_t` each.
    assert(f32_element_bytes == @sizeOf(f32));
    assert(f16_element_bytes == @sizeOf(u16));
    assert(bf16_element_bytes == @sizeOf(u16));
}

/// One row of F32: `out.len` little-endian 4-byte floats, copied bit for bit. There is no
/// arithmetic to do, and a numeric conversion would be wrong all the same: the payload of a
/// signaling NaN and the sign of a negative zero both have to survive.
pub fn dequantize_f32(blocks: []const u8, out: []f32) void {
    assert(blocks.len == out.len * f32_element_bytes); // a whole row, priced by the caller
    for (out, 0..) |*element, index| {
        const base = index * f32_element_bytes;
        element.* = @bitCast(std.mem.readInt(u32, blocks[base..][0..4], .little));
    }
}

/// One row of F16: `out.len` little-endian 2-byte half floats, each converted on its own.
pub fn dequantize_f16(blocks: []const u8, out: []f32) void {
    assert(blocks.len == out.len * f16_element_bytes); // a whole row, priced by the caller
    for (out, 0..) |*element, index| {
        const base = index * f16_element_bytes;
        const stored: u16 = std.mem.readInt(u16, blocks[base..][0..2], .little);
        element.* = f16_to_f32(stored);
    }
}

/// One row of BF16: `out.len` little-endian 2-byte brain floats, each converted on its own.
pub fn dequantize_bf16(blocks: []const u8, out: []f32) void {
    assert(blocks.len == out.len * bf16_element_bytes); // a whole row, priced by the caller
    for (out, 0..) |*element, index| {
        const base = index * bf16_element_bytes;
        const stored: u16 = std.mem.readInt(u16, blocks[base..][0..2], .little);
        element.* = bf16_to_f32(stored);
    }
}

/// The f32 ggml makes of one stored F16 pattern, following `ggml_compute_fp16_to_fp32`
/// (`ggml/src/ggml-impl.h:396`) line for line. The two exponent paths are where a
/// shift-and-rebias conversion goes wrong: a stored normal is rebiased by a multiply by 2⁻¹¹²,
/// and a stored subnormal is scaled up out of the denormal range by the magic-number trick, so
/// the pair `0x03FF` and `0x0400` stays split at the `1 << 27` cutoff. A NaN keeps the payload
/// the scaling gives it rather than a quieted one.
pub fn f16_to_f32(stored: u16) f32 {
    const wide: u32 = @as(u32, stored) << 16;
    const sign: u32 = wide & 0x8000_0000;
    const twice: u32 = wide +% wide; // C's `w + w` on a uint32_t: the sign bit shifts out
    const exp_offset: u32 = 0xE0 << 23;
    const exp_scale: f32 = 0x1.0p-112;
    const normalized: f32 = @as(f32, @bitCast((twice >> 4) + exp_offset)) * exp_scale;
    const magic_mask: u32 = 126 << 23;
    const magic_bias: f32 = 0.5;
    const denormalized: f32 = @as(f32, @bitCast((twice >> 17) | magic_mask)) - magic_bias;
    const denormalized_cutoff: u32 = 1 << 27;
    const subnormal: bool = twice < denormalized_cutoff;
    const chosen: u32 = if (subnormal) @bitCast(denormalized) else @bitCast(normalized);
    const result: u32 = sign | chosen;

    const special: bool = (stored & 0x7C00) == 0x7C00; // a stored infinity or NaN
    // Paired on the exponent field: a finite F16 never overflows into infinity, and a stored
    // special never becomes finite. Between them the two refuse a conversion that shifts the
    // exponent of anything.
    assert(special or (result & 0x7F80_0000) != 0x7F80_0000);
    assert(!special or (result & 0x7F80_0000) == 0x7F80_0000);
    return @bitCast(result);
}

/// The f32 ggml makes of one stored BF16 pattern: `ggml_compute_bf16_to_fp32`
/// (`ggml/src/ggml-impl.h:606`) is the one shift at `ggml-impl.h:611` and nothing else, so the
/// stored bits land in the high half of the result and its low 16 bits are always zero.
pub fn bf16_to_f32(stored: u16) f32 {
    return @bitCast(@as(u32, stored) << 16);
}

test "an F16 row converts by bit pattern, not by value" {
    // The stored patterns, little-endian as the file holds them: 1.0, -1.0, 65504, 2⁻²⁴, -0.0,
    // and a quiet NaN.
    const blocks = [_]u8{
        0x00, 0x3C, 0x00, 0xC0, 0xFF, 0x7B, 0x01, 0x00, 0x00, 0x80, 0x00, 0x7E,
    };
    const made = [_]u32{
        0x3F80_0000, 0xC000_0000, 0x477F_E000, 0x3380_0000, 0x8000_0000, 0x7FC0_0000,
    };
    var values: [made.len]f32 = undefined;
    dequantize_f16(&blocks, &values);
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // A big-endian read fails on the first pair, and a conversion that quiets a NaN fails on the
    // last: only `isNan` can name it, and only `signbit` tells -0.0 from 0.0.
    try std.testing.expect(std.math.isNan(values[5]));
    try std.testing.expect(std.math.signbit(values[4]));
}

test "the F16 conversion keeps every stored sign and never invents or loses a special" {
    // Over all 65536 stored patterns: exactly the stored infinities and NaNs map to an
    // infinity-or-NaN exponent, and no conversion flips a sign bit on its way through.
    for (0..0x1_0000) |pattern| {
        const stored: u16 = @intCast(pattern);
        const made: u32 = @bitCast(f16_to_f32(stored));
        const stored_special: bool = (stored & 0x7C00) == 0x7C00;
        const made_special: bool = (made & 0x7F80_0000) == 0x7F80_0000;
        try std.testing.expectEqual(stored_special, made_special);
        const stored_sign: u1 = @truncate(stored >> 15);
        const made_sign: u1 = @truncate(made >> 31);
        try std.testing.expectEqual(stored_sign, made_sign);
    }
    // The property above is also true of a conversion that quiets a NaN, so the exact
    // patterns are pinned too: ggml keeps a signaling NaN's payload rather than quieting it.
    const Case = struct { stored: u16, made: u32 };
    const cases = [_]Case{
        .{ .stored = 0x7C00, .made = 0x7F80_0000 }, // +inf
        .{ .stored = 0xFC00, .made = 0xFF80_0000 }, // -inf
        .{ .stored = 0x7E00, .made = 0x7FC0_0000 }, // a quiet NaN
        .{ .stored = 0x7C01, .made = 0x7FC0_2000 }, // a signaling NaN, payload kept
    };
    for (cases) |case| {
        const made: u32 = @bitCast(f16_to_f32(case.stored));
        try std.testing.expectEqual(case.made, made);
    }
}

test "the largest F16 subnormal and the smallest normal stay apart" {
    // The two patterns either side of the `1 << 27` exponent cutoff: a conversion that treats
    // them the same collapses this pair down to one value.
    const largest_subnormal: u32 = @bitCast(f16_to_f32(0x03FF));
    const smallest_normal: u32 = @bitCast(f16_to_f32(0x0400));
    try std.testing.expectEqual(@as(u32, 0x387F_C000), largest_subnormal);
    try std.testing.expectEqual(@as(u32, 0x3880_0000), smallest_normal);
}

test "a BF16 row is its stored bits in the high half of each f32" {
    const blocks = [_]u8{
        0x00, 0x00, 0x00, 0x80, 0x80, 0x7F, 0x80, 0xFF, 0xC0, 0x7F, 0x01, 0x00, 0x7F, 0x7F,
    };
    const made = [_]u32{
        0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x0001_0000,
        0x7F7F_0000,
    };
    var values: [made.len]f32 = undefined;
    dequantize_bf16(&blocks, &values);
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // The shift leaves the low half empty at every index, and it is a whole one: bf16's sign,
    // exponent and mantissa become the f32's. So 0x0080, bf16's smallest normal (exponent
    // field 1), becomes 0x0080_0000, the smallest normal f32, 2⁻¹²⁶; the fixture's sixth
    // value 0x0001 is the subnormal one, exponent field 0, and its 0x0001_0000 is 2⁻¹³³.
    for (values) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0), bits & 0xFFFF);
    }
    const smallest_normal: u32 = @bitCast(bf16_to_f32(0x0080));
    try std.testing.expectEqual(@as(u32, 0x0080_0000), smallest_normal);
}

test "an F32 row is copied, so every bit pattern means what it says" {
    const blocks = [_]u8{
        0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0xC0, 0x7F, 0x01, 0x00,
        0x80, 0x7F, 0x01, 0x00, 0x00, 0x00,
    };
    const made = [_]u32{ 0x3F80_0000, 0xC000_0000, 0x7FC0_0000, 0x7F80_0001, 0x0000_0001 };
    var values: [made.len]f32 = undefined;
    dequantize_f32(&blocks, &values);
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
    // The fourth pattern is a signaling NaN: a numeric conversion would quiet it to 0x7FC0_0000,
    // and the fifth is 2⁻¹⁴⁹, the smallest subnormal, which a flush-to-zero would drop.
    try std.testing.expect(std.math.isNan(values[3]));
    const signaling_bits: u32 = @bitCast(values[3]);
    const signaling_payload: u32 = signaling_bits & 0x7F_FF_FF;
    try std.testing.expectEqual(@as(u32, 1), signaling_payload);
}
