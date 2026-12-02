//! One row of F32, F16 or BF16 weights dotted with one row of the same format: ports of
//! `ggml_vec_dot_f32`, `ggml_vec_dot_f16` and `ggml_vec_dot_bf16` of `ggml/src/ggml-cpu/vec.cpp`,
//! the scalar branch of each, which is what `ggml-cpu/ggml-cpu.c` reaches on the SSE2-only path the
//! matvec goldens were built with.
//!
//! These three are the dots that carry no quantization of their own: F32, F16 and BF16 are their
//! `vec_dot_type`, so the input row is a row of the format rather than a Q8 row. Each product is
//! taken in `f32` - an F16 or BF16 operand is converted first - and then widened, and the running
//! sum is a `double`, which is `ggml_float` of `ggml-cpu/vec.h`; the value is narrowed to `f32`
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
/// Elements in a fixture row, wide enough that its last element is a tail of its own.
const row_elements = 20;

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
        assert(std.math.isFinite(x) and std.math.isFinite(y)); // the fixture holds no inf or NaN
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
        assert(std.math.isFinite(x) and std.math.isFinite(y)); // the fixture holds no inf or NaN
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
        assert(std.math.isFinite(x) and std.math.isFinite(y)); // the fixture holds no inf or NaN
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// The stored bits of element `index` of an F32 fixture row: exponent 128, an alternating sign and
/// mantissa from the rule, so every value in every fixture is finite.
fn f32_bits(index: u32) u32 {
    const mantissa: u32 = @as(u32, @truncate(index * 0x0035_0AB3)) & 0x007F_FFFF;
    const sign: u32 = if (index & 1 == 1) 0x8000_0000 else 0;
    return 0x4000_0000 + mantissa + sign;
}

/// Which half-width format a fixture row holds.
const Half = enum { f16, bf16 };

/// The stored bits of element `index` of an F16 or BF16 fixture row, finite for the same reason.
fn half_bits(format: Half, index: u32) u16 {
    const scaled: u16 = @truncate(index * 0x0A31);
    const base: u16 = if (format == .f16) 0x3000 + (scaled & 0x0FFF) else 0x3D00 + (scaled & 0xFF);
    const sign: u16 = if (index & 1 == 1) 0x8000 else 0;
    return base + sign;
}

/// A fixture row of 20 F32 values, starting at element `first` of the rule.
fn f32_row(first: u32) [row_elements * f32_element_bytes]u8 {
    var row: [row_elements * f32_element_bytes]u8 = undefined;
    for (0..row_elements) |index| {
        const bits = f32_bits(first + @as(u32, @intCast(index)));
        std.mem.writeInt(u32, row[index * f32_element_bytes ..][0..4], bits, .little);
    }
    // The rule's sign alternates with the element index: the first element stored here carries the
    // sign of `first`, and its neighbour carries the other one.
    const odd = first & 1 == 1;
    assert(row[f32_element_bytes - 1] & 0x80 == (if (odd) @as(u8, 0x80) else 0));
    assert(row[2 * f32_element_bytes - 1] & 0x80 == (if (odd) @as(u8, 0) else 0x80));
    return row;
}

/// A fixture row of 20 F16 or BF16 halves, starting at element `first` of the rule.
fn half_row(format: Half, first: u32) [row_elements * half_element_bytes]u8 {
    var row: [row_elements * half_element_bytes]u8 = undefined;
    for (0..row_elements) |index| {
        const at = index * half_element_bytes;
        const bits = half_bits(format, first + @as(u32, @intCast(index)));
        std.mem.writeInt(u16, row[at..][0..2], bits, .little);
    }
    // The rule's sign alternates with the element index: the first element stored here carries the
    // sign of `first`, and its neighbour carries the other one.
    const odd = first & 1 == 1;
    assert(row[half_element_bytes - 1] & 0x80 == (if (odd) @as(u8, 0x80) else 0));
    assert(row[2 * half_element_bytes - 1] & 0x80 == (if (odd) @as(u8, 0) else 0x80));
    return row;
}

/// A copy of `row`, held in `out`, whose only non-zero element is the last one.
fn last_only(
    row: []const u8,
    comptime element_bytes: comptime_int,
    out: *[row_elements * f32_element_bytes]u8,
) []const u8 {
    assert(row.len == row_elements * element_bytes); // one row of the fixture's 20 elements
    @memset(out, 0);
    const at = row.len - element_bytes;
    @memcpy(out[at..][0..element_bytes], row[at..]);
    // Only the last element is left standing: everything before it in the row is zero, and the tail
    // is the row's own bytes.
    assert(checksum(out[0..at]) == 0);
    assert(std.mem.eql(u8, out[at..][0..element_bytes], row[at..]));
    return out[0..row.len];
}

/// A row of 20 zeros of the given element width, held in `out`.
fn zero_row(
    comptime element_bytes: comptime_int,
    out: *[row_elements * f32_element_bytes]u8,
) []const u8 {
    @memset(out, 0);
    // The row is all zeros, and the scratch is wide enough for the widest format that asks for it.
    assert(checksum(out[0 .. row_elements * element_bytes]) == 0);
    assert(row_elements * element_bytes <= out.len);
    return out[0 .. row_elements * element_bytes];
}

/// The sum of a fixture's bytes, which pins the fixture itself before any answer is read from it.
fn checksum(row: []const u8) u32 {
    var sum: u32 = 0;
    for (row) |byte| sum +%= byte;
    return sum;
}

test "the F32 dot of rows of 16 to 20 elements, and of a row whose last element alone is live" {
    const row = f32_row(0);
    const input = f32_row(7);
    assert(checksum(&row) == 0x2097);
    assert(checksum(&input) == 0x24D3);
    // Every value in the fixture is finite, and the row holds both signs: element 1 is negative.
    assert(@as(u32, @bitCast(dot_f32(row[0..4], input[0..4]))) == 0xC0F3_4AE5);

    var row_scratch: [row_elements * f32_element_bytes]u8 = undefined;
    var input_scratch: [row_elements * f32_element_bytes]u8 = undefined;
    const last_row = last_only(&row, f32_element_bytes, &row_scratch);
    const last_input = last_only(&input, f32_element_bytes, &input_scratch);
    assert(@as(u32, @bitCast(dot_f32(last_row, last_input))) == 0xC154_B608);
    // The last element of x with every element of y zero: nothing to multiply.
    assert(dot_f32(last_row, zero_row(f32_element_bytes, &input_scratch)) == 0.0);
    // Every length the reference was run at; each answers a different value, so a dot that stopped
    // short of the tail cannot pass.
    assert(@as(u32, @bitCast(dot_f32(row[0 .. 16 * 4], input[0 .. 16 * 4]))) == 0xC311_4942);
    assert(@as(u32, @bitCast(dot_f32(row[0 .. 17 * 4], input[0 .. 17 * 4]))) == 0xC31B_44F2);
    assert(@as(u32, @bitCast(dot_f32(row[0 .. 18 * 4], input[0 .. 18 * 4]))) == 0xC323_65D7);
    assert(@as(u32, @bitCast(dot_f32(row[0 .. 19 * 4], input[0 .. 19 * 4]))) == 0xC32B_554C);
    assert(@as(u32, @bitCast(dot_f32(&row, &input))) == 0xC338_A0AC);
    // The reference adds the f32 products in a `double`. On this row, taking every product in f32
    // and adding in f32 answers the same bits (0xC338_A0AC), so this row cannot pin the accumulator
    // width; the matvec goldens pin the dot against ggml on 128 more rows.
}

test "the F16 dot of rows of 16 to 20 halves, and of a row whose last half alone is live" {
    const row = half_row(.f16, 0);
    const input = half_row(.f16, 7);
    assert(checksum(&row) == 0x12A5);
    assert(checksum(&input) == 0x1373);
    assert(@as(u32, @bitCast(dot_f16(row[0..2], input[0..2]))) == 0xBD6A_E000);

    var row_scratch: [row_elements * f32_element_bytes]u8 = undefined;
    var input_scratch: [row_elements * f32_element_bytes]u8 = undefined;
    const last_row = last_only(&row, half_element_bytes, &row_scratch);
    const last_input = last_only(&input, half_element_bytes, &input_scratch);
    assert(@as(u32, @bitCast(dot_f16(last_row, last_input))) == 0xBDE0_6970);
    assert(dot_f16(last_row, zero_row(half_element_bytes, &input_scratch)) == 0.0);

    assert(@as(u32, @bitCast(dot_f16(row[0 .. 16 * 2], input[0 .. 16 * 2]))) == 0xC08D_8712);
    assert(@as(u32, @bitCast(dot_f16(row[0 .. 17 * 2], input[0 .. 17 * 2]))) == 0xC093_2E00);
    assert(@as(u32, @bitCast(dot_f16(row[0 .. 18 * 2], input[0 .. 18 * 2]))) == 0xC09F_3F4C);
    assert(@as(u32, @bitCast(dot_f16(row[0 .. 19 * 2], input[0 .. 19 * 2]))) == 0xC0B8_818D);
    assert(@as(u32, @bitCast(dot_f16(&row, &input))) == 0xC0BC_0332);
}

test "the BF16 dot of rows of 16 to 20 halves, and of a row whose last half alone is live" {
    const row = half_row(.bf16, 0);
    const input = half_row(.bf16, 7);
    assert(checksum(&row) == 0x1322);
    assert(checksum(&input) == 0x13EE);
    assert(@as(u32, @bitCast(dot_bf16(row[0..2], input[0..2]))) == 0xBA_D70000);

    var row_scratch: [row_elements * f32_element_bytes]u8 = undefined;
    var input_scratch: [row_elements * f32_element_bytes]u8 = undefined;
    const last_row = last_only(&row, half_element_bytes, &row_scratch);
    const last_input = last_only(&input, half_element_bytes, &input_scratch);
    assert(@as(u32, @bitCast(dot_bf16(last_row, last_input))) == 0xBC1F_2E00);
    assert(dot_bf16(last_row, zero_row(half_element_bytes, &input_scratch)) == 0.0);

    assert(@as(u32, @bitCast(dot_bf16(row[0 .. 16 * 2], input[0 .. 16 * 2]))) == 0xBD8F_CEC0);
    assert(@as(u32, @bitCast(dot_bf16(row[0 .. 17 * 2], input[0 .. 17 * 2]))) == 0xBD93_DE40);
    assert(@as(u32, @bitCast(dot_bf16(row[0 .. 18 * 2], input[0 .. 18 * 2]))) == 0xBD9B_07C0);
    assert(@as(u32, @bitCast(dot_bf16(row[0 .. 19 * 2], input[0 .. 19 * 2]))) == 0xBDA6_E7E0);
    assert(@as(u32, @bitCast(dot_bf16(&row, &input))) == 0xBDBA_CDA0);
}
