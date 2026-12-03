//! The two formats whose `vec_dot_type` is Q8_0: Q8_0 weights dotted against a Q8_0 input row,
//! and Q2_0 weights against the two Q8_0 blocks that cover one Q2_0 block. Both keep ggml's
//! integer sum per block and scale it once, in the order the C writes it, so the answer differs
//! from an exact dot of the dequantized values in f64, the arithmetic the `exact_dots` half of
//! `tests/golden/ops/matvec.bin` holds.
//!
//! Ported from `ggml_vec_dot_q8_0_q8_0_generic` and `ggml_vec_dot_q2_0_q8_0_generic` of
//! `ggml/src/ggml-cpu/quants.c`, the kernels `ggml/src/ggml-cpu/arch-fallback.h` names for these
//! two types when the build defines `GGML_CPU_GENERIC` -- which is the build of
//! `tests/golden/gen/run.sh`, where every `vec_dot` of `ggml-cpu/traits.cpp` is the `_generic` one.
//! `GGML_CPU_FP16_TO_FP32` there is `quant/float.zig`'s `f16_to_f32` here.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("../quant/float.zig");

/// One Q8_0 block: one f16 scale then 32 signed-byte quants. Units: bytes and elements.
pub const q8_block_bytes: u32 = 34; // sizeof(block_q8_0)
const q8_quants_at: u32 = 2; // the byte the quants start at, after the half float
const q8_block_elements: u32 = 32; // QK8_0
/// One Q2_0 block: one f16 scale then 16 bytes of four 2-bit codes each. Units: bytes and elements.
const q2_block_bytes: u32 = 18; // sizeof(block_q2_0)
const q2_quants_at: u32 = 2;
const q2_block_elements: u32 = 64; // QK2_0
/// Q8_0 blocks that cover one Q2_0 block. Units: blocks.
const q2_input_blocks: u32 = 2;
/// Quant bytes one Q8_0 block's scale covers inside one Q2_0 block. Units: bytes.
const q2_half_bytes: u32 = 8;
/// Bytes of one stored scale, and the 2-bit codes in one quant byte. Units: bytes and codes.
const scale_bytes: u32 = 2;
const codes_per_byte: u32 = 4;
const code_bits: u3 = 2;
const code_mask: u8 = 0b11;
/// What a Q2_0 code is offset by: codes 0..3 stand for -1..2 values. Units: values.
const code_bias: i32 = 1;
/// The largest magnitude an integer block sum of either format reaches. Units: quants.
const q8_0_sumi_max: i32 = 516_128;
const q2_0_sumi_max: i32 = 8_128;

comptime {
    assert(q8_block_bytes == tensor_type_module.block_bytes(.q8_0));
    assert(q8_block_elements == tensor_type_module.block_elements(.q8_0));
    assert(q2_block_bytes == tensor_type_module.block_bytes(.q2_0));
    assert(q2_block_elements == tensor_type_module.block_elements(.q2_0));
    assert(q8_quants_at + q8_block_elements == q8_block_bytes); // the scale, then the 32 quants
    assert(q2_quants_at + q2_block_elements / codes_per_byte == q2_block_bytes);
    assert(q2_block_elements == q2_input_blocks * q8_block_elements); // two Q8_0 blocks per Q2_0
    assert(q2_half_bytes * codes_per_byte == q8_block_elements); // one Q8_0 block per Q2_0 half
    assert(q2_half_bytes * codes_per_byte * q2_input_blocks == q2_block_elements);
    assert(q8_0_sumi_max == @as(i32, @intCast(q8_block_elements)) * 127 * 127);
    assert(q2_0_sumi_max == q2_half_bytes * codes_per_byte * 2 * 127);
}

/// The f16 scale of the Q8_0 or Q2_0 block that starts at `at`. Test-visible units: f32.
pub fn block_scale(blocks: []const u8, at: u64) f32 {
    const half = std.mem.readInt(u16, blocks[at..][0..scale_bytes], .little);
    return float.f16_to_f32(half);
}

/// The signed quant `index` of the Q8_0 block that starts at `at`.
pub fn block_quant(blocks: []const u8, at: u64, index: u64) i32 {
    assert(index < q8_block_elements); // a quant is read inside one block
    return @as(i8, @bitCast(blocks[at + q8_quants_at + index]));
}

/// The dot of one row of Q8_0 weight blocks with one row of Q8_0 input blocks: the integer sum of
/// the 32 products of each block pair, scaled by the two block scales multiplied first, and added
/// into an f32 running sum.
pub fn dot_q8_0(row: []const u8, input: []const u8) f32 {
    assert(row.len == input.len); // the same block count on both sides
    assert(row.len % q8_block_bytes == 0); // a cut block is not a row

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, q8_block_bytes)) |index| {
        const at: u64 = index * q8_block_bytes;
        var sumi: i32 = 0;
        for (0..q8_block_elements) |element| {
            sumi += block_quant(row, at, element) * block_quant(input, at, element);
        }
        assert(sumi >= -q8_0_sumi_max and sumi <= q8_0_sumi_max); // the i32 sum of one block pair
        sumf += @as(f32, @floatFromInt(sumi)) * (block_scale(row, at) * block_scale(input, at));
    }
    return sumf;
}

/// The dot of one row of Q2_0 weight blocks with the Q8_0 input row that covers it: per Q2_0 block
/// the two integer sums of the 32 elements of each covering Q8_0 block, each scaled by that input
/// block's scale and added into an f32 sum, then scaled once by the Q2_0 block's own scale.
pub fn dot_q2_0(row: []const u8, input: []const u8) f32 {
    assert(row.len % q2_block_bytes == 0); // a cut block is not a row
    assert(input.len == row.len / q2_block_bytes * q2_input_blocks * q8_block_bytes);

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, q2_block_bytes)) |index| {
        const at: u64 = index * q2_block_bytes;
        var sumi: f32 = 0.0;
        for (0..q2_input_blocks) |half| {
            const y_at: u64 = (index * q2_input_blocks + half) * q8_block_bytes;
            var sumi_block: i32 = 0;
            for (0..q2_half_bytes) |byte| {
                const group = row[at + q2_quants_at + half * q2_half_bytes + byte];
                for (0..codes_per_byte) |code| {
                    const bits: u3 = @intCast(code * code_bits);
                    const value: i32 = @as(i32, (group >> bits) & code_mask) - code_bias;
                    sumi_block += value * block_quant(input, y_at, byte * codes_per_byte + code);
                }
            }
            assert(sumi_block >= -q2_0_sumi_max and sumi_block <= q2_0_sumi_max);
            sumi += block_scale(input, y_at) * @as(f32, @floatFromInt(sumi_block));
        }
        sumf += block_scale(row, at) * sumi;
    }
    return sumf;
}

// Fixtures below: f16 1.0 is 0x3C00 and 2.0 is 0x4000, written least-significant byte first. A Q2_0
// code byte of 0x55 is the four codes 1, 1, 1, 1, which stand for the four values 0.

/// Test helper: one Q8_0 block, scale `scale` and quants `quants`.
fn q8_block(scale: u16, quants: [q8_block_elements]i8) [q8_block_bytes]u8 {
    var block: [q8_block_bytes]u8 = undefined;
    std.mem.writeInt(u16, block[0..scale_bytes], scale, .little);
    for (quants, 0..) |quant, index| block[q8_quants_at + index] = @bitCast(quant);
    return block;
}

/// Test helper: one Q2_0 block, scale 1.0 and these 16 quant bytes.
fn q2_block(codes: [16]u8) [q2_block_bytes]u8 {
    var block: [q2_block_bytes]u8 = undefined;
    std.mem.writeInt(u16, block[0..scale_bytes], 0x3C00, .little);
    @memcpy(block[q2_quants_at..], &codes);
    return block;
}

const one: u16 = 0x3C00; // f16 1.0
const two: u16 = 0x4000; // f16 2.0

test "one Q8_0 block pair dots to its integer sum scaled by both scales" {
    const a = q8_block(two, .{ 1, 2, 3, 4 } ++ std.mem.zeroes([28]i8));
    const b = q8_block(one, .{ 5, 6, 7, 8 } ++ std.mem.zeroes([28]i8));
    // 1*5 + 2*6 + 3*7 + 4*8 = 70 quants, times the 2.0 scale of the a block and the 1.0 of b.
    try std.testing.expectEqual(@as(f32, 140.0), dot_q8_0(&a, &b));

    // The quants are signed bytes: the same pair read as negatives answers -140.0, and a single
    // negated quant 1 of 5 leaves 60 quants, 120.0.
    const neg = q8_block(two, .{ -1, -2, -3, -4 } ++ std.mem.zeroes([28]i8));
    try std.testing.expectEqual(@as(f32, -140.0), dot_q8_0(&neg, &b));

    // The scale bytes are little-endian: 0x003C is the f16 subnormal 60 * 2^-24, so the same 70
    // quants scale to 4200 * 2^-24. Read big-endian the same two bytes are 1.0 and answer 70.0.
    const reversed = q8_block(0x003C, .{ 1, 2, 3, 4 } ++ std.mem.zeroes([28]i8));
    try std.testing.expectEqual(@as(f32, 4200.0 * 0x1p-24), dot_q8_0(&reversed, &b));
}

test "the last Q8_0 block of a row is dotted, and no other block is skipped" {
    const zero = q8_block(one, std.mem.zeroes([q8_block_elements]i8));
    const head = q8_block(two, .{ 1, 1 } ++ std.mem.zeroes([30]i8));
    const tail = q8_block(two, .{ 3, 4 } ++ std.mem.zeroes([30]i8));

    // Three block pairs with only the last weight pair non-zero: a loop that stopped one block
    // short would answer 0.0. 3*1 + 4*1 = 7 quants, each block of that pair scaled by 2.0.
    const row_tail = zero ++ zero ++ tail;
    const input_tail = zero ++ zero ++ head;
    try std.testing.expectEqual(@as(f32, 28.0), dot_q8_0(&row_tail, &input_tail));

    // The mirrored row, whose only non-zero weight block is the first, answers the same value.
    const row_head = tail ++ zero ++ zero;
    const input_head = head ++ zero ++ zero;
    try std.testing.expectEqual(@as(f32, 28.0), dot_q8_0(&row_head, &input_head));

    // All three weight blocks non-zero, each against a 1.0-scaled pair of 1s: 2 quants at 2.0,
    // 1 quant at 1.0 and 7 quants at 2.0, so 4.0 + 1.0 + 14.0.
    const middle = q8_block(one, .{1} ++ std.mem.zeroes([31]i8));
    const all_row = head ++ middle ++ tail;
    const ones_row = q8_block(one, @splat(1)) ++
        q8_block(one, @splat(1)) ++
        q8_block(one, @splat(1));
    try std.testing.expectEqual(@as(f32, 19.0), dot_q8_0(&all_row, &ones_row));
}

test "one Q2_0 block pair maps its codes to -1, 0, 1 and 2" {
    // The first code byte 0xE4 is 0b11_10_01_00, the four codes 0, 1, 2, 3, which stand for the
    // four values -1, 0, 1, 2; the other 15 bytes are 0x55, four codes of 1 each, value 0 each.
    const row = q2_block(.{0xE4} ++ @as([15]u8, @splat(0x55)));
    // Two Q8_0 blocks of scale 1.0 and every quant 1: the values sum to 2 quants.
    const input = q8_block(one, @splat(1)) ++
        q8_block(one, @splat(1));
    try std.testing.expectEqual(@as(f32, 2.0), dot_q2_0(&row, &input));

    // The bias of 1, not a code kept as 0..3 and not a bias of 8: a row of 0x00 code bytes is 64
    // elements of -1, so it sums to -64 quants against the same input, where no bias answers 0.0
    // and the older bias of 8 would answer -512.0.
    const biased = q2_block(@splat(0x00));
    try std.testing.expectEqual(@as(f32, -64.0), dot_q2_0(&biased, &input));
}

test "the four codes of a Q2_0 byte are read low bits first" {
    // The first Q8_0 block holds the quants 1, 2, 4, 8 at its first four elements and zeros
    // after, so the four codes of the first byte are multiplied by those four quants in order.
    var first = q8_block(one, std.mem.zeroes([q8_block_elements]i8));
    first[q8_quants_at + 0] = 1;
    first[q8_quants_at + 1] = 2;
    first[q8_quants_at + 2] = 4;
    first[q8_quants_at + 3] = 8;
    const second = q8_block(one, std.mem.zeroes([q8_block_elements]i8));
    const row = q2_block(.{0b11_10_01_00} ++ @as([15]u8, @splat(0x55)));
    // (-1)*1 + 0*2 + 1*4 + 2*8 = 19 quants; read high bits first it would be 2*1 + 1*2 + 0*4 -
    // 1*8 = -4 quants, and a mask of 0b11 taken from the wrong shift answers something else.
    try std.testing.expectEqual(@as(f32, 19.0), dot_q2_0(&row, &(first ++ second)));
}

test "each half of a Q2_0 block is dotted with its own Q8_0 input block" {
    // One Q2_0 block whose first 8 code bytes sum to 2 values and whose second 8 sum to 3,
    // against an input row whose first Q8_0 block has scale 1.0 and whose second has scale 2.0.
    const row = q2_block(.{0b11_10_01_00} ++ @as([7]u8, @splat(0x55)) ++
        .{0b11_10_01_01} ++ @as([7]u8, @splat(0x55)));
    const input = q8_block(one, @splat(1)) ++
        q8_block(two, @splat(1));
    // 1.0 * 2 values for the first half plus 2.0 * 3 values for the second, all scaled by the
    // Q2_0 block's own 1.0: 8.0. With the halves swapped it is 1.0*3 + 2.0*2 = 7.0.
    try std.testing.expectEqual(@as(f32, 8.0), dot_q2_0(&row, &input));

    // A row of two Q2_0 blocks against four Q8_0 blocks: only the second block's first byte is
    // non-zero, and it is dotted with the third input block, whose scale is 2.0.
    const second = q2_block(.{0b11_10_01_00} ++ @as([15]u8, @splat(0x55)));
    const pair_row = q2_block(@splat(0x55)) ++ second;
    const pair_input = q8_block(one, @splat(1)) ++
        q8_block(one, @splat(1)) ++
        q8_block(two, @splat(1)) ++
        q8_block(one, @splat(1));
    try std.testing.expectEqual(@as(f32, 4.0), dot_q2_0(&pair_row, &pair_input));
}

test "an empty Q8_0 or Q2_0 row dots to zero" {
    const none: [0]u8 = .{};
    try std.testing.expectEqual(@as(f32, 0.0), dot_q8_0(&none, &none));
    try std.testing.expectEqual(@as(f32, 0.0), dot_q2_0(&none, &none));
    // A Q8_0 row of one block against an input row of one block is the shortest pair either dot
    // takes, and it answers 0.0 when the quant bytes are 0x55 (four codes of 1, value 0 each).
    const codes_only = q2_block(@splat(0x55));
    const one_block = q8_block(one, @splat(1));
    try std.testing.expectEqual(@as(f32, 0.0), dot_q2_0(&codes_only, &(one_block ++ one_block)));
    const zeroed = q8_block(one, std.mem.zeroes([q8_block_elements]i8));
    try std.testing.expectEqual(@as(f32, 0.0), dot_q8_0(&zeroed, &zeroed));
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

test "a Q8_0 and a Q2_0 dot refuse a cut row and an input of another block count" {
    // The contents never matter: a pair the pricing refuses is never read. A row one byte over a
    // whole block fires the whole-block assert with both sides equal; a row of whole blocks of an
    // odd input length fires only the block-count assert.
    const cut_q8: [q8_block_bytes + 1]u8 = std.mem.zeroes([q8_block_bytes + 1]u8); // 35 bytes
    try std.testing.expect(dot_refuses(dot_q8_0, &cut_q8, &cut_q8));
    const row_q8: [q8_block_bytes * 2]u8 = std.mem.zeroes([q8_block_bytes * 2]u8); // two blocks
    const few_q8: [q8_block_bytes]u8 = std.mem.zeroes([q8_block_bytes]u8); // one block too few
    const many_q8: [q8_block_bytes * 3]u8 = std.mem.zeroes([q8_block_bytes * 3]u8); // one too many
    try std.testing.expect(!dot_refuses(dot_q8_0, &row_q8, &row_q8)); // a priced pair answers
    try std.testing.expect(dot_refuses(dot_q8_0, &row_q8, &few_q8));
    try std.testing.expect(dot_refuses(dot_q8_0, &row_q8, &many_q8));

    const cut_q2: [q2_block_bytes + 1]u8 = std.mem.zeroes([q2_block_bytes + 1]u8); // 19 bytes
    try std.testing.expect(dot_refuses(dot_q2_0, &cut_q2, &cut_q2));
    const row_q2: [q2_block_bytes * 2]u8 = std.mem.zeroes([q2_block_bytes * 2]u8); // two blocks
    // Two Q2_0 blocks price four Q8_0 input blocks; three and five are one too few and one too
    // many, and 19 bytes is an input length no Q2_0 row of whole blocks ever asks for.
    const priced_q2: [q8_block_bytes * 4]u8 = std.mem.zeroes([q8_block_bytes * 4]u8);
    const few_q2: [q8_block_bytes * 3]u8 = std.mem.zeroes([q8_block_bytes * 3]u8);
    const many_q2: [q8_block_bytes * 5]u8 = std.mem.zeroes([q8_block_bytes * 5]u8);
    try std.testing.expect(!dot_refuses(dot_q2_0, &row_q2, &priced_q2));
    try std.testing.expect(dot_refuses(dot_q2_0, &row_q2, &few_q2));
    try std.testing.expect(dot_refuses(dot_q2_0, &row_q2, &many_q2));
}
