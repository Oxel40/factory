//! One row of F32, F16 or BF16 weights dotted with one row of the same format: ports of
//! `ggml_vec_dot_f32`, `ggml_vec_dot_f16` and `ggml_vec_dot_bf16` of `ggml/src/ggml-cpu/vec.cpp`,
//! the scalar branch of each, which is what `ggml-cpu/ggml-cpu.c` reaches on the SSE2-only path the
//! matvec goldens were built with.
//!
//! These three are the dots that carry no quantization of their own: F32, F16 and BF16 are their own
//! `vec_dot_type`, so the input row is a row of the format rather than a Q8 row. Each product is
//! taken in `f32` - an F16 or BF16 operand is converted first - and then widened, and the running
//! sum is a `double`, which is `ggml_float` of `ggml-cpu/vec.h`; the value is narrowed to `f32` only
//! when it is stored. A row of any length is allowed, so the sum of a 40-element row is not the sum
//! of two 20-element rows.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("../quant/float.zig");

/// Bytes of one stored element of each format: `sizeof(float)`, `sizeof(ggml_fp16_t)` and
/// `sizeof(ggml_bf16_t)`, which are also the block sizes `tensor_type.zig` gives them.
const f32_element_bytes = 4;
const half_element_bytes = 2;

comptime {
    assert(f32_element_bytes == tensor_type_module.block_bytes(.f32));
    assert(half_element_bytes == tensor_type_module.block_bytes(.f16));
    assert(half_element_bytes == tensor_type_module.block_bytes(.bf16));
}

/// One row of F32 against one row of F32, ggml's value: every product is an `f32` multiply, and the
/// running sum is a `double`.
pub fn dot_f32(row: []const u8, input: []const u8) f32 {
    assert(row.len % f32_element_bytes == 0); // a whole number of elements
    assert(row.len == input.len); // one input element per weight element

    var sum: f64 = 0.0;
    for (0..@divExact(row.len, f32_element_bytes)) |index| {
        const at = index * f32_element_bytes;
        const x: f32 = @bitCast(std.mem.readInt(u32, row[at..][0..4], .little));
        const y: f32 = @bitCast(std.mem.readInt(u32, input[at..][0..4], .little));
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// One row of F16 against one row of F16, ggml's value. Each half is converted to `f32` before it
/// multiplies, which is where a dot that kept the halves narrow would part with ggml.
pub fn dot_f16(row: []const u8, input: []const u8) f32 {
    assert(row.len % half_element_bytes == 0); // a whole number of halves
    assert(row.len == input.len); // one input element per weight element

    var sum: f64 = 0.0;
    for (0..@divExact(row.len, half_element_bytes)) |index| {
        const at = index * half_element_bytes;
        const x: f32 = float.f16_to_f32(std.mem.readInt(u16, row[at..][0..2], .little));
        const y: f32 = float.f16_to_f32(std.mem.readInt(u16, input[at..][0..2], .little));
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// One row of BF16 against one row of BF16, ggml's value. A BF16 half becomes an `f32` by the one
/// shift of `quant/float.zig`, and the 8-bit exponent means no product of two of them overflows.
pub fn dot_bf16(row: []const u8, input: []const u8) f32 {
    assert(row.len % half_element_bytes == 0); // a whole number of halves
    assert(row.len == input.len); // one input element per weight element

    var sum: f64 = 0.0;
    for (0..@divExact(row.len, half_element_bytes)) |index| {
        const at = index * half_element_bytes;
        const x: f32 = float.bf16_to_f32(std.mem.readInt(u16, row[at..][0..2], .little));
        const y: f32 = float.bf16_to_f32(std.mem.readInt(u16, input[at..][0..2], .little));
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// The stored bits of element `index` of an F32 fixture row: exponent 128, an alternating sign and a
/// mantissa from the rule, so every value in every fixture is finite.
fn f32_bits(index: usize) u32 {
    const mantissa: u32 = @as(u32, @truncate(index * 0x0035_0AB3)) & 0x007F_FFFF;
    const sign: u32 = if (index & 1 == 1) 0x8000_0000 else 0;
    return 0x4000_0000 + mantissa + sign;
}

/// Which half-width format a fixture row holds.
const Half = enum { f16, bf16 };

/// The stored bits of element `index` of an F16 or BF16 fixture row, finite for the same reason.
fn half_bits(format: Half, index: usize) u16 {
    const scaled: u16 = @truncate(index * 0x0A31);
    const base: u16 = if (format == .f16) 0x3000 + (scaled & 0x0FFF) else 0x3D00 + (scaled & 0x00FF);
    const sign: u16 = if (index & 1 == 1) 0x8000 else 0;
    return base + sign;
}

/// A fixture row of 20 F32 values, starting at element `first` of the rule.
fn f32_row(first: usize) [20 * f32_element_bytes]u8 {
    var row: [20 * f32_element_bytes]u8 = undefined;
    for (0..20) |index| {
        std.mem.writeInt(u32, row[index * f32_element_bytes ..][0..4], f32_bits(first + index), .little);
    }
    return row;
}

/// A fixture row of 20 F16 or BF16 halves, starting at element `first` of the rule.
fn half_row(format: Half, first: usize) [20 * half_element_bytes]u8 {
    var row: [20 * half_element_bytes]u8 = undefined;
    for (0..20) |index| {
        const at = index * half_element_bytes;
        std.mem.writeInt(u16, row[at..][0..2], half_bits(format, first + index), .little);
    }
    return row;
}

/// A copy of `row`, held in `out`, whose only non-zero element is the last one.
fn last_only(row: []const u8, element_bytes: usize, out: *[20 * f32_element_bytes]u8) []const u8 {
    assert(row.len == 20 * element_bytes); // one row of the fixture's 20 elements
    @memset(out, 0);
    const at = row.len - element_bytes;
    @memcpy(out[at..][0..element_bytes], row[at..]);
    return out[0..row.len];
}

/// A row of 20 zeros of the given element width, held in `out`.
fn zero_row(element_bytes: usize, out: *[20 * f32_element_bytes]u8) []const u8 {
    @memset(out, 0);
    return out[0 .. 20 * element_bytes];
}

test "the F32 dot of one block of 16, of a row of 19, of a row of 20, and of a row whose last element alone is non-zero" {
    const row = f32_row(0);
    const input = f32_row(7);
    const elements_16 = 16 * f32_element_bytes;
    assert(@as(u32, @bitCast(dot_f32(row[0..elements_16], input[0..elements_16]))) == 0xC311_4942);
    assert(@as(u32, @bitCast(dot_f32(row[0..19 * 4], input[0..19 * 4]))) == 0xC32B_554C);
    assert(@as(u32, @bitCast(dot_f32(&row, &input))) == 0xC338_A0AC);
    var row_scratch: [20 * f32_element_bytes]u8 = undefined;
    var input_scratch: [20 * f32_element_bytes]u8 = undefined;
    const last_row = last_only(&row, f32_element_bytes, &row_scratch);
    const last_input = last_only(&input, f32_element_bytes, &input_scratch);
    assert(@as(u32, @bitCast(dot_f32(last_row, last_input))) == 0xC154_B608);
    assert(dot_f32(last_row, zero_row(f32_element_bytes, &input_scratch)) == 0.0);
}

test "the F16 dot of one block of 16, of a row of 19, of a row of 20, and of a row whose last half alone is non-zero" {
    const row = half_row(.f16, 0);
    const input = half_row(.f16, 7);
    const elements_16 = 16 * half_element_bytes;
    assert(@as(u32, @bitCast(dot_f16(row[0..elements_16], input[0..elements_16]))) == 0xC08D_8712);
    assert(@as(u32, @bitCast(dot_f16(row[0..19 * 2], input[0..19 * 2]))) == 0xC0B8_818D);
    assert(@as(u32, @bitCast(dot_f16(&row, &input))) == 0xC0BC_0332);
    var row_scratch: [20 * f32_element_bytes]u8 = undefined;
    var input_scratch: [20 * f32_element_bytes]u8 = undefined;
    const last_row = last_only(&row, half_element_bytes, &row_scratch);
    const last_input = last_only(&input, half_element_bytes, &input_scratch);
    assert(@as(u32, @bitCast(dot_f16(last_row, last_input))) == 0xBDE0_6970);
    assert(dot_f16(last_row, zero_row(half_element_bytes, &input_scratch)) == 0.0);
}

test "the BF16 dot of one block of 16, of a row of 19, of a row of 20, and of a row whose last half alone is non-zero" {
    const row = half_row(.bf16, 0);
    const input = half_row(.bf16, 7);
    const elements_16 = 16 * half_element_bytes;
    assert(@as(u32, @bitCast(dot_bf16(row[0..elements_16], input[0..elements_16]))) == 0xBD8F_CEC0);
    assert(@as(u32, @bitCast(dot_bf16(row[0..19 * 2], input[0..19 * 2]))) == 0xBDA6_E7E0);
    assert(@as(u32, @bitCast(dot_bf16(&row, &input))) == 0xBDBA_CDA0);
    var row_scratch: [20 * f32_element_bytes]u8 = undefined;
    var input_scratch: [20 * f32_element_bytes]u8 = undefined;
    const last_row = last_only(&row, half_element_bytes, &row_scratch);
    const last_input = last_only(&input, half_element_bytes, &input_scratch);
    assert(@as(u32, @bitCast(dot_bf16(last_row, last_input))) == 0xBC1F_2E00);
    assert(dot_bf16(last_row, zero_row(half_element_bytes, &input_scratch)) == 0.0);
}
