//! The three unquantized float formats of `src/gguf/tensor_type.zig`, converted to and from f32:
//! F32, F16 and BF16. One contiguous row of stored bytes goes in and `out.len` values come out, and
//! a row is exactly `out.len × element bytes` wide — the same relation `row_bytes` prices, because
//! one block of each of these three types is one element. The three writers go the other way: they
//! are the `from_float` of each format, the step that turns a row of activations into the operand a
//! dot of that format reads.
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

/// One row of F32 written back out unchanged but for the byte order: F32's `from_float` is a copy,
/// and the copy keeps a signaling NaN's payload and the sign of a negative zero.
pub fn copy_f32(x: []const f32, blocks: []u8) void {
    assert(blocks.len == x.len * f32_element_bytes); // a whole row, priced by the caller
    for (x, 0..) |value, index| {
        std.mem.writeInt(u32, blocks[index * f32_element_bytes ..][0..4], @bitCast(value), .little);
    }
}

/// One row of activations as F16: `x.len` little-endian 2-byte half floats, each made by the
/// conversion below. This is the operand a Q8_0-style dot of F16 weights reads.
pub fn quantize_f16(x: []const f32, blocks: []u8) void {
    assert(blocks.len == x.len * f16_element_bytes); // a whole row, priced by the caller
    for (x, 0..) |value, index| {
        const at: u64 = index * f16_element_bytes; // this element's two bytes
        std.mem.writeInt(u16, blocks[at..][0..2], f32_to_f16(value), .little);
    }
}

/// One row of activations as BF16: `x.len` little-endian 2-byte brain floats, each made by the
/// conversion below.
pub fn quantize_bf16(x: []const f32, blocks: []u8) void {
    assert(blocks.len == x.len * bf16_element_bytes); // a whole row, priced by the caller
    for (x, 0..) |value, index| {
        const at: u64 = index * bf16_element_bytes; // this element's two bytes
        std.mem.writeInt(u16, blocks[at..][0..2], f32_to_bf16(value), .little);
    }
}

/// The f16 ggml makes of one f32, `ggml_compute_fp32_to_fp16` (`ggml/src/ggml-impl.h`) line for
/// line, reached by `ggml_cpu_fp32_to_fp16` in a build with no F16C. There is no shift here: the
/// scaling by 2¹¹² and 2⁻¹¹⁰ and the float add put the value on the f16 grid so that the rounding
/// the adder does is the rounding of the result, and `bias` is the exponent that adder is chosen
/// for. A NaN is the only value the `0xFF00_0000` comparison catches: an out-of-range finite value
/// goes through the arithmetic and comes out with the infinity pattern, 0x4780_0000 (65536.0) as
/// 0x7C00.
pub fn f32_to_f16(value: f32) u16 {
    const scale_to_inf: f32 = 0x1.0p+112;
    const scale_to_zero: f32 = 0x1.0p-110;
    var base: f32 = (@abs(value) * scale_to_inf) * scale_to_zero;
    const w: u32 = @bitCast(value);
    const twice: u32 = w +% w; // C's `w + w` on a uint32_t: the sign bit shifts out
    const sign: u32 = w & 0x8000_0000;
    var bias: u32 = twice & 0xFF00_0000;
    if (bias < 0x7100_0000) bias = 0x7100_0000; // the smallest addend the trick uses
    base = @as(f32, @bitCast((bias >> 1) +% 0x0780_0000)) + base;
    const bits: u32 = @bitCast(base);
    const exp_bits: u32 = (bits >> 13) & 0x0000_7C00;
    const mantissa_bits: u32 = bits & 0x0000_0FFF;
    const nonsign: u32 = exp_bits + mantissa_bits;
    return @truncate((sign >> 16) | if (twice > 0xFF00_0000) 0x7E00 else nonsign);
}

/// The bf16 ggml makes of one f32, `ggml_compute_fp32_to_bf16` (`ggml/src/ggml-impl.h`): the high
/// half of the word with the round-to-nearest-even carry added below it, so 0x3F80_8001 becomes
/// 0x3F81 and 0x3F80_7FFF becomes 0x3F80, and an exact tie goes to the even half: 0x3F80_8000 to
/// 0x3F80 and 0x3F81_8000 to 0x3F82. A NaN keeps its payload and is forced quiet, which is what
/// keeps the carry from turning one into an infinity.
pub fn f32_to_bf16(value: f32) u16 {
    const u: u32 = @bitCast(value);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) { // a NaN, either sign: the exponent is not all ones
        return @truncate((u >> 16) | 64); // bit 6 of the bf16 mantissa: the quiet bit
    }
    // A non-NaN is finite or infinite, so `u` is at most 0xFF80_0000 and the carry cannot overflow.
    return @truncate((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
}

test "the two f32-to-half conversions answer what the ggml conversions answer" {
    // The expected patterns are the two C functions' own answers, read out of a program that
    // includes `ggml-impl.h` and calls them.
    const Case = struct { value: u32, f16: u16, bf16: u16 };
    const cases = [_]Case{
        .{ .value = 0x3F80_0000, .f16 = 0x3C00, .bf16 = 0x3F80 }, // 1.0
        .{ .value = 0xBF80_0000, .f16 = 0xBC00, .bf16 = 0xBF80 }, // -1.0
        .{ .value = 0x477F_E000, .f16 = 0x7BFF, .bf16 = 0x4780 }, // 65504, the largest f16
        .{ .value = 0x4780_0000, .f16 = 0x7C00, .bf16 = 0x4780 }, // 65536, one past it: an infinity
        .{ .value = 0x3380_0000, .f16 = 0x0001, .bf16 = 0x3380 }, // 2⁻²⁴, subnormal in f16
        .{ .value = 0x0080_0000, .f16 = 0x0000, .bf16 = 0x0080 }, // 2⁻¹²⁶, bf16's smallest normal
        .{ .value = 0x8000_0000, .f16 = 0x8000, .bf16 = 0x8000 }, // -0.0 keeps its sign
        .{ .value = 0x7F80_0000, .f16 = 0x7C00, .bf16 = 0x7F80 }, // +inf
        .{ .value = 0xFF80_0000, .f16 = 0xFC00, .bf16 = 0xFF80 }, // -inf
        .{ .value = 0x7FC0_0000, .f16 = 0x7E00, .bf16 = 0x7FC0 }, // a quiet NaN
        .{ .value = 0x7F80_0001, .f16 = 0x7E00, .bf16 = 0x7FC0 }, // a signaling NaN, quieted
        .{ .value = 0x3F80_8000, .f16 = 0x3C04, .bf16 = 0x3F80 }, // an exact tie, high half even
        .{ .value = 0x3F80_8001, .f16 = 0x3C04, .bf16 = 0x3F81 }, // one bit past the tie
        .{ .value = 0x3F81_8000, .f16 = 0x3C0C, .bf16 = 0x3F82 }, // a tie with an odd high half
    };
    for (cases) |case| {
        const value: f32 = @bitCast(case.value);
        try std.testing.expectEqual(case.f16, f32_to_f16(value));
        try std.testing.expectEqual(case.bf16, f32_to_bf16(value));
    }
    // The two arms are what the fixture separates: without the carry a truncation answers 0x3F80
    // for 0x3F80_8001, and without the NaN arm the same carry answers 0x7F80 for 0x7F80_0001.
}

test "each writer stores one row of its own format, little-endian" {
    const x = [_]f32{ 1.0, @bitCast(@as(u32, 0x3F80_8001)), -0.0, 65536.0 };
    var made: [x.len * 4]u8 = undefined;

    copy_f32(&x, made[0 .. x.len * f32_element_bytes]);
    try std.testing.expectEqual(@as(u32, 0x3F80_0000), std.mem.readInt(u32, made[0..4], .little));
    try std.testing.expectEqual(@as(u32, 0x3F80_8001), std.mem.readInt(u32, made[4..8], .little));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), std.mem.readInt(u32, made[8..12], .little));
    // The fourth value round-trips too: an f32 row is copied, not converted, so a signaling NaN's
    // payload and a negative zero survive.
    try std.testing.expectEqual(@as(u32, 0x4780_0000), std.mem.readInt(u32, made[12..16], .little));

    quantize_f16(&x, made[0 .. x.len * f16_element_bytes]);
    try std.testing.expectEqual(@as(u16, 0x3C00), std.mem.readInt(u16, made[0..2], .little));
    try std.testing.expectEqual(@as(u16, 0x3C04), std.mem.readInt(u16, made[2..4], .little));
    try std.testing.expectEqual(@as(u16, 0x8000), std.mem.readInt(u16, made[4..6], .little));
    try std.testing.expectEqual(@as(u16, 0x7C00), std.mem.readInt(u16, made[6..8], .little));

    quantize_bf16(&x, made[0 .. x.len * bf16_element_bytes]);
    try std.testing.expectEqual(@as(u16, 0x3F80), std.mem.readInt(u16, made[0..2], .little));
    try std.testing.expectEqual(@as(u16, 0x3F81), std.mem.readInt(u16, made[2..4], .little));
    try std.testing.expectEqual(@as(u16, 0x8000), std.mem.readInt(u16, made[4..6], .little));
    try std.testing.expectEqual(@as(u16, 0x4780), std.mem.readInt(u16, made[6..8], .little));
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
