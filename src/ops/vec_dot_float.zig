//! The dot of one weight row with one input row for the three unquantized float formats: F32,
//! F16 and BF16. `vec_dot_type` of each of these three in the ggml-cpu traits is the type itself,
//! so the input vector is converted to F16 or BF16 and never to a quant block, and the row that
//! multiplies the weights is the same format and the same element count.
//!
//! Ported from `ggml_vec_dot_f32` (`ggml/src/ggml-cpu/vec.h`), `ggml_vec_dot_f16` and
//! `ggml_vec_dot_bf16` (`ggml/src/ggml-cpu/vec.cpp`), the `vec_dot` those traits name. The build
//! the goldens come from defines no `GGML_SIMD`, so their scalar tail is the whole kernel:
//! `ggml_float sumf`, a `double`, and one `(ggml_float)(x[i]*y[i])` step per element. The product
//! is therefore an f32 multiply and the running sum is not -- which is what separates these three
//! from an exact dot of the same pair, the `exact_dots` half of `tests/golden/ops/matvec.bin`,
//! whose product is taken in f64. The conversions are the ones
//! `quant/float.zig` already reproduces for these formats: `GGML_CPU_FP16_TO_FP32` and
//! `GGML_BF16_TO_FP32` of the C.
//!
//! Both arguments arrive priced by the caller, as for every row function of `src/quant/`: the two
//! asserts below check that the pair agrees instead of answering with an error.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("../quant/float.zig");

/// Bytes per element of each format, the same constants the dequantizers price a row with.
/// Units: bytes per element.
const f32_bytes: u32 = float.f32_element_bytes;
const f16_bytes: u32 = float.f16_element_bytes;
const bf16_bytes: u32 = float.bf16_element_bytes;

comptime {
    // One element is one block for these three types, so the element width is also the block
    // width the size table uses for a row of them.
    assert(f32_bytes == tensor_type_module.block_bytes(.f32));
    assert(f16_bytes == tensor_type_module.block_bytes(.f16));
    assert(bf16_bytes == tensor_type_module.block_bytes(.bf16));
    assert(tensor_type_module.block_elements(.f32) == 1);
    assert(tensor_type_module.block_elements(.f16) == 1);
    assert(tensor_type_module.block_elements(.bf16) == 1);
}

/// One row of F32 against one row of F32, each element read little-endian: the f32 product of the
/// pair, added into an f64 sum, rounded to f32 once at the end.
pub fn dot_f32(row: []const u8, input: []const u8) f32 {
    assert(row.len == input.len); // the same element count on both sides
    assert(row.len % f32_bytes == 0); // a cut element is not a row

    var sum: f64 = 0.0;
    for (0..@divExact(row.len, f32_bytes)) |index| {
        const at: u64 = index * f32_bytes;
        const x: f32 = @bitCast(std.mem.readInt(u32, row[at..][0..f32_bytes], .little));
        const y: f32 = @bitCast(std.mem.readInt(u32, input[at..][0..f32_bytes], .little));
        sum += @as(f64, x * y); // the multiply is the f32 one; the add is not
    }
    return @floatCast(sum); // one rounding, at the end
}

/// One row of F16 against one row of F16, each element converted and multiplied in f32 and added
/// into an f64 sum.
pub fn dot_f16(row: []const u8, input: []const u8) f32 {
    assert(row.len == input.len); // the same element count on both sides
    assert(row.len % f16_bytes == 0); // a cut half float is not a row

    var sum: f64 = 0.0;
    for (0..@divExact(row.len, f16_bytes)) |index| {
        const at: u64 = index * f16_bytes;
        const x: f32 = float.f16_to_f32(std.mem.readInt(u16, row[at..][0..f16_bytes], .little));
        const y: f32 = float.f16_to_f32(std.mem.readInt(u16, input[at..][0..f16_bytes], .little));
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

/// One row of BF16 against one row of BF16, each element converted and multiplied in f32 and
/// added into an f64 sum.
pub fn dot_bf16(row: []const u8, input: []const u8) f32 {
    assert(row.len == input.len); // the same element count on both sides
    assert(row.len % bf16_bytes == 0); // a cut brain float is not a row

    var sum: f64 = 0.0;
    for (0..@divExact(row.len, bf16_bytes)) |index| {
        const at: u64 = index * bf16_bytes;
        const x: f32 = float.bf16_to_f32(std.mem.readInt(u16, row[at..][0..bf16_bytes], .little));
        const y: f32 = float.bf16_to_f32(
            std.mem.readInt(u16, input[at..][0..bf16_bytes], .little),
        );
        sum += @as(f64, x * y);
    }
    return @floatCast(sum);
}

// The fixtures below are byte literals rather than casts of f32 values, so the element order they
// pin is the order the row stores: F32 1.0 is 0x3F80_0000, F16 1.0 is 0x3C00 and BF16 1.0 is
// 0x3F80, each written least-significant byte first.

test "one element of each float format dots to its own product" {
    // One element is one block of these three formats, so each row below is one block.
    const half: [f32_bytes]u8 = .{ 0x00, 0x00, 0x00, 0x3F }; // F32 0.5
    try std.testing.expectEqual(@as(f32, 0.25), dot_f32(&half, &half));
    try std.testing.expectEqual(@as(f32, 2.0), dot_f16(&.{ 0x00, 0x40 }, &.{ 0x00, 0x3C }));
    try std.testing.expectEqual(@as(f32, -2.0), dot_bf16(&.{ 0x00, 0xC0 }, &.{ 0x80, 0x3F }));

    // The two bytes of an F16 element are little-endian: swapped, the same four bytes hold the
    // subnormal words 0x0040 and 0x003C, and the dot answers 0x2D70_0000.
    try std.testing.expectEqual(
        @as(f32, @bitCast(@as(u32, 0x2D70_0000))),
        dot_f16(&.{ 0x40, 0x00 }, &.{ 0x3C, 0x00 }),
    );
}

const Dot = *const fn (row: []const u8, input: []const u8) f32;

/// Test helper: whether `dot(row, input)` dies on one of its size asserts instead of answering a
/// number. Zig 0.17's `std.testing` has no `expectPanics`, and a panic here would take the whole
/// test binary with it, so the call runs in a forked child: the child reports 0 only when the dot
/// returned, and a child that died is a pair the pricing refuses.
fn dot_refuses(dot: Dot, row: []const u8, input: []const u8) bool {
    const pid = std.os.linux.fork();
    if (pid == 0) { // the child: the call under test, then a report of what it did
        _ = dot(row, input);
        std.os.linux.exit_group(0); // it answered: this pair is priced after all
    }
    assert(pid > 0); // Precondition: the fork answered a child pid to this process
    var status: i32 = 0;
    const waited = std.os.linux.waitpid(@intCast(pid), &status, 0);
    assert(waited == pid); // Precondition: this process reaped its own child
    return status != 0; // a dead child, not the 0 the child reports for an answered call
}

test "a float dot refuses a row that is not whole elements and an input of another length" {
    // Both size asserts of each of the three dots, at the sizes they must refuse. An odd-length row
    // can fire only the whole-element assert, both sides equal; an even row of another length can
    // fire only the length-equality one.
    const cut_f32: [3]u8 = .{ 0x00, 0x00, 0x80 }; // one byte short of one F32 element
    try std.testing.expect(dot_refuses(dot_f32, &cut_f32, &cut_f32));
    const row_f32: [8]u8 = .{ 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x3F }; // two F32 ones
    const short_f32: [4]u8 = .{ 0x00, 0x00, 0x80, 0x3F }; // one element: one F32 too few
    const long_f32: [12]u8 = row_f32 ++ short_f32; // three elements: one too many
    try std.testing.expect(!dot_refuses(dot_f32, &row_f32, &row_f32)); // a priced pair answers
    try std.testing.expect(dot_refuses(dot_f32, &row_f32, &short_f32));
    try std.testing.expect(dot_refuses(dot_f32, &row_f32, &long_f32));
    // A half-element row: three bytes cut an F16 or a BF16, and six are a whole three of them.
    const cut_half: [3]u8 = .{ 0x00, 0x3C, 0x00 };
    const row_half: [6]u8 = .{ 0x00, 0x3C, 0x00, 0x3C, 0x00, 0x3C }; // three F16 ones
    const short_half: [4]u8 = .{ 0x00, 0x3C, 0x00, 0x3C }; // two elements: one too few
    const long_half: [8]u8 = row_half ++ .{ 0x00, 0x3C }; // four elements: one too many
    for ([_]Dot{ dot_f16, dot_bf16 }) |dot| {
        try std.testing.expect(dot_refuses(dot, &cut_half, &cut_half));
        try std.testing.expect(!dot_refuses(dot, &row_half, &row_half));
        try std.testing.expect(dot_refuses(dot, &row_half, &short_half));
        try std.testing.expect(dot_refuses(dot, &row_half, &long_half));
    }
}

test "the last element of a float row is read, and the elements before it are not" {
    // Three elements each: only the last pair is non-zero, so a loop that stops short of that
    // pair, or one that reads element 0 for every element, answers 0.0.
    const f32_row = std.mem.zeroes([8]u8) ++ [_]u8{ 0x00, 0x00, 0x60, 0xC0 }; // F32 -3.5 last
    const f32_input = std.mem.zeroes([8]u8) ++ [_]u8{ 0x00, 0x00, 0x80, 0x40 }; // F32 4.0 last
    try std.testing.expectEqual(@as(f32, -14.0), dot_f32(&f32_row, &f32_input));

    // BF16 -3.5 is 0xC060 and 4.0 is 0x4080, both in the third element.
    const bf16_row: [6]u8 = .{ 0x00, 0x00, 0x00, 0x00, 0x60, 0xC0 };
    const bf16_input: [6]u8 = .{ 0x00, 0x00, 0x00, 0x00, 0x80, 0x40 };
    try std.testing.expectEqual(@as(f32, -14.0), dot_bf16(&bf16_row, &bf16_input));

    // The mirrored row, whose only non-zero pair is the first, answers the same product: F16
    // -3.5 is 0xC300 and 4.0 is 0x4400. Together the two rows pin one element per loop step.
    const f16_row: [6]u8 = .{ 0x00, 0xC3, 0x00, 0x00, 0x00, 0x00 };
    const f16_input: [6]u8 = .{ 0x00, 0x44, 0x00, 0x00, 0x00, 0x00 };
    try std.testing.expectEqual(@as(f32, -14.0), dot_f16(&f16_row, &f16_input));
}

test "a float row of several elements sums in double, not in float" {
    // The row holds 1.0 and two elements of 2^-24 against a row of 1.0s, so the products are 1.0,
    // 2^-24 and 2^-24, each half exactly half the f32 ulp of 1.0: an f32 running sum rounds both
    // halves away and answers exactly 1.0 (0x3F80_0000), while ggml's double sum keeps both and
    // answers 1.00000011920928955078125, whose f32 is 0x3F80_0001.
    const one: [f32_bytes]u8 = .{ 0x00, 0x00, 0x80, 0x3F };
    const small: [f32_bytes]u8 = .{ 0x00, 0x00, 0x80, 0x33 }; // F32 2^-24
    const many_row = one ++ small ++ small;
    const ones = one ++ one ++ one;
    const widened: u32 = @bitCast(dot_f32(&many_row, &ones));
    try std.testing.expectEqual(@as(u32, 0x3F80_0001), widened);

    // BF16 of the same shape, where every product is exact in f32: BF16 2^-8 is 0x3B80, so the
    // three products sum to 1 + 2^-7 exactly.
    const bf16_one: [bf16_bytes]u8 = .{ 0x80, 0x3F };
    const bf16_small: [bf16_bytes]u8 = .{ 0x80, 0x3B };
    const bf16_row = bf16_one ++ bf16_small ++ bf16_small;
    const bf16_ones = bf16_one ++ bf16_one ++ bf16_one;
    try std.testing.expectEqual(@as(f32, 1.0078125), dot_bf16(&bf16_row, &bf16_ones));
}

test "an empty float row dots to zero for each of the three formats" {
    const none: [0]u8 = .{};
    try std.testing.expectEqual(@as(f32, 0.0), dot_f32(&none, &none));
    try std.testing.expectEqual(@as(f32, 0.0), dot_f16(&none, &none));
    try std.testing.expectEqual(@as(f32, 0.0), dot_bf16(&none, &none));
}
