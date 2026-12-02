//! One row of `q8_0` or `q2_0` weight blocks dotted with one row of Q8_0 input blocks: ports of
//! `ggml_vec_dot_q8_0_q8_0_generic` and `ggml_vec_dot_q2_0_q8_0_generic` of
//! `ggml/src/ggml-cpu/quants.c`, the bodies the plain names of `ggml-cpu/arch-fallback.h` reach on
//! the SSE2-only path the matvec goldens were built with.
//!
//! Q8_0 against Q8_0 is the one dot that is a plain integer sum: 32 products per block, added as
//! `int`, then scaled once by both blocks' deltas. Q2_0 is not: a 64-element block carries a delta
//! of its own, two half-block sums each scaled by the delta of the Q8_0 input block they cover, and
//! the 2-bit codes stand for `-1`, `0`, `1`, `2` rather than for the unsigned bits that store them.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("../quant/float.zig");

/// Elements in one Q8_0 block. `QK8_0` of `ggml-common.h`.
const qk_8_0 = 32;
/// Elements in one Q2_0 block, which is two half-blocks of 16. `QK2_0` of `ggml-common.h`.
const qk_2_0 = 64;
/// Bytes in one Q8_0 block and one Q2_0 block. `sizeof(block_q8_0)` and `sizeof(block_q2_0)`.
const q8_0_block_bytes = 2 + qk_8_0;
const q2_0_block_bytes = 2 + qk_2_0 / 4;
/// Half-blocks of a Q2_0 block, each dotted with one Q8_0 input block.
const q2_0_parts = 2;
/// Byte offsets of a block's stored delta and of its quants, in both layouts.
const d_at = 0;
const qs_at = 2;

comptime {
    assert(q8_0_block_bytes == tensor_type_module.block_bytes(.q8_0));
    assert(q2_0_block_bytes == tensor_type_module.block_bytes(.q2_0));
    assert(qk_2_0 == qk_8_0 * q2_0_parts);
}

/// One row of `q8_0` blocks against one row of Q8_0 blocks, ggml's value. Both operands are Q8_0,
/// so the input row is as long as the weight row.
pub fn dot_q8_0(row: []const u8, input: []const u8) f32 {
    assert(row.len % q8_0_block_bytes == 0); // a whole number of blocks
    const blocks = @divExact(row.len, q8_0_block_bytes);
    assert(input.len == blocks * q8_0_block_bytes); // one input block per weight block

    var sumf: f32 = 0.0;
    for (0..blocks) |index| {
        const x = row[index * q8_0_block_bytes ..][0..q8_0_block_bytes];
        const y = input[index * q8_0_block_bytes ..][0..q8_0_block_bytes];
        // A block's 32 products are exact in `i32`: 32 * 127 * 127 is 516,098.
        var sumi: i32 = 0;
        for (0..qk_8_0) |element| {
            sumi += quant(x, qs_at + element) * quant(y, qs_at + element);
        }
        sumf += @as(f32, @floatFromInt(sumi)) *
            (float.f16_to_f32(delta(x)) * float.f16_to_f32(delta(y)));
    }
    return sumf;
}

/// One row of `q2_0` blocks against one row of Q8_0 blocks, ggml's value. The input row holds two
/// Q8_0 blocks for every Q2_0 block, which is why it is nearly four times the weight row's length.
pub fn dot_q2_0(row: []const u8, input: []const u8) f32 {
    assert(row.len % q2_0_block_bytes == 0); // a whole number of blocks
    const blocks = @divExact(row.len, q2_0_block_bytes);
    assert(input.len == blocks * q2_0_parts * q8_0_block_bytes); // one input block per half-block

    var sumf: f32 = 0.0;
    for (0..blocks) |index| {
        const x = row[index * q2_0_block_bytes ..][0..q2_0_block_bytes];
        var sumi: f32 = 0.0;
        for (0..q2_0_parts) |part| {
            const y = input[(index * q2_0_parts + part) * q8_0_block_bytes ..]
            [0..q8_0_block_bytes];
            // One half-block's 32 products, exact in `i32`: each code is -1..2 and each input
            // quant -128..127, so the sum cannot pass 16,256.
            var sumi_block: i32 = 0;
            for (0..qk_8_0 / 4) |byte| {
                const pair: u8 = x[qs_at + part * (qk_8_0 / 4) + byte];
                for (0..4) |shift_index| {
                    const code: i32 = @as(i32, (pair >> @intCast(2 * shift_index)) & 3) - 1;
                    sumi_block += code * quant(y, qs_at + byte * 4 + shift_index);
                }
            }
            sumi += float.f16_to_f32(delta(y)) * @as(f32, @floatFromInt(sumi_block));
        }
        sumf += float.f16_to_f32(delta(x)) * sumi;
    }
    return sumf;
}

/// One stored quant of a block, read as the signed byte the format holds it in.
fn quant(block: []const u8, at: usize) i32 {
    assert(at < block.len); // Precondition: the quant lies in the block
    return @as(i32, @as(i8, @bitCast(block[at])));
}

/// A block's stored delta, one f16 at the front of both layouts.
fn delta(block: []const u8) u16 {
    assert(qs_at + 2 <= block.len); // Precondition: the delta lies in the block
    return std.mem.readInt(u16, block[d_at..][0..2], .little);
}

/// Fixture byte, the rule the C probe that measured the expected values below generated with.
fn stored(index: usize, seed: usize) u8 {
    return @as(u8, @truncate(31 * index + seed));
}

/// A block's stored delta bits: the seed for that block plus 0x0100 per block index, the rule the
/// probe generated the expected values with.
fn delta_bits(seed: usize, index: usize) u16 {
    return @as(u16, @truncate(seed + 0x0100 * index)) & 0x7FFF;
}

/// One Q8_0 block of the fixture: a delta and 32 quants, or nothing at all when the block is dead.
fn q8_0_block(seed: usize, index: usize, live: bool) [q8_0_block_bytes]u8 {
    var block: [q8_0_block_bytes]u8 = @splat(0); // a block of zero bytes scales every term to zero
    if (!live) return block;
    std.mem.writeInt(u16, block[d_at..][0..2], delta_bits(seed, index), .little);
    for (0..qk_8_0) |element| block[qs_at + element] = stored(element, seed);
    return block;
}

/// One Q2_0 block of the fixture: a delta and 16 bytes holding 64 two-bit codes.
fn q2_0_block(index: usize, live: bool) [q2_0_block_bytes]u8 {
    var block: [q2_0_block_bytes]u8 = @splat(0);
    if (!live) return block;
    std.mem.writeInt(u16, block[d_at..][0..2], delta_bits(0x3A00, index), .little);
    for (0..qk_2_0 / 4) |element| block[qs_at + element] = stored(element, 11 + 37 * index);
    return block;
}

/// A row of Q8_0 blocks, each one live or all zero, seeded by `seeds`.
fn q8_0_row(comptime count: usize, live: [count]bool, seeds: [count]usize) [count * q8_0_block_bytes]u8 {
    var row: [count * q8_0_block_bytes]u8 = undefined;
    for (0..count) |index| {
        const block = q8_0_block(seeds[index], index, live[index]);
        @memcpy(row[index * q8_0_block_bytes ..][0..q8_0_block_bytes], &block);
    }
    return row;
}

/// A row of three Q2_0 blocks, each one live or all zero.
fn q2_0_row(live: [3]bool) [3 * q2_0_block_bytes]u8 {
    var row: [3 * q2_0_block_bytes]u8 = undefined;
    for (0..3) |index| {
        const block = q2_0_block(index, live[index]);
        @memcpy(row[index * q2_0_block_bytes ..][0..q2_0_block_bytes], &block);
    }
    return row;
}

/// The sum of a fixture's bytes, which pins the fixture itself before any answer is read from it.
fn checksum(row: []const u8) u32 {
    var sum: u32 = 0;
    for (row) |byte| sum +%= byte;
    return sum;
}

const all_live = [_]bool{ true, true, true };
const no_live = [_]bool{ false, false, false };
const last_live = [_]bool{ false, false, true };

// The seeds the probe seeded the fixture blocks with: three weight blocks and six input blocks, the
// last of which cover two Q2_0 blocks each.
const weight_seeds = [_]usize{ 0x3C00 + 11, 0x3C00 + 48, 0x3C00 + 85 };
const input_seeds = [_]usize{ 0x3800 + 5, 0x3800 + 18, 0x3800 + 31 };
const wide_input_seeds = [_]usize{ 0x3800 + 5, 0x3800 + 18, 0x3800 + 31, 0x3800 + 44, 0x3800 + 57, 0x3800 + 70 };

test "one Q8_0 block, a row of two, a row of three and a row whose last block alone is live each answer ggml's dot" {
    const weights = q8_0_row(3, all_live, weight_seeds);
    const input = q8_0_row(3, all_live, input_seeds);
    assert(checksum(&weights) == 0x3177);
    assert(checksum(&input) == 0x2FD1);

    const one_w = q8_0_row(3, .{ true, false, false }, weight_seeds);
    const one_i = q8_0_row(3, .{ true, false, false }, input_seeds);
    assert(@as(u32, @bitCast(dot_q8_0(one_w[0..q8_0_block_bytes], one_i[0..q8_0_block_bytes]))) ==
        0x47B1_E2EA);
    const two_w = q8_0_row(3, .{ true, true, false }, weight_seeds);
    const two_i = q8_0_row(3, .{ true, true, false }, input_seeds);
    assert(@as(u32, @bitCast(dot_q8_0(two_w[0 .. 2 * q8_0_block_bytes],
        two_i[0 .. 2 * q8_0_block_bytes]))) == 0x480D_4DBD);
    assert(@as(u32, @bitCast(dot_q8_0(&weights, &input))) == 0x480C_CAED);

    // The last block of the row alone: the two blocks before it hold nothing.
    const last_w = q8_0_row(3, last_live, weight_seeds);
    const last_i = q8_0_row(3, last_live, input_seeds);
    assert(@as(u32, @bitCast(dot_q8_0(&last_w, &last_i))) == 0xC402_CFBD);
    assert(dot_q8_0(&weights, &q8_0_row(3, no_live, input_seeds)) == 0.0);
    // A row of three blocks *is* the sum of its three one-block rows: a Q8_0 block scales its own
    // integer sum and adds it on, so no state travels from one block to the next. The K-quants of
    // `ops/vec_dot_q8_k.zig` carry eight integer lanes across blocks, and there the two differ.
    assert(dot_q8_0(&weights, &input) ==
        dot_q8_0(weights[0..q8_0_block_bytes], input[0..q8_0_block_bytes]) +
        dot_q8_0(weights[q8_0_block_bytes .. 2 * q8_0_block_bytes],
            input[q8_0_block_bytes .. 2 * q8_0_block_bytes]) +
        dot_q8_0(weights[2 * q8_0_block_bytes ..], input[2 * q8_0_block_bytes ..]));
}

test "one Q2_0 block, a row of two, a row of three and a row whose last block alone is live each answer ggml's dot" {
    const weights = q2_0_row(all_live);
    const input = q8_0_row(6, .{ true, true, true, true, true, true }, wide_input_seeds);
    assert(checksum(&weights) == 0x1749);
    assert(checksum(&input) == 0x61C0);

    const one_w = q2_0_row(.{ true, false, false });
    assert(@as(u32, @bitCast(dot_q2_0(one_w[0..q2_0_block_bytes],
        input[0 .. 2 * q8_0_block_bytes]))) == 0xC3F6_4440);
    const two_w = q2_0_row(.{ true, true, false });
    assert(@as(u32, @bitCast(dot_q2_0(two_w[0 .. 2 * q2_0_block_bytes],
        input[0 .. 4 * q8_0_block_bytes]))) == 0x42F4_CA28);
    assert(@as(u32, @bitCast(dot_q2_0(&weights, &input))) == 0xC404_3D1B);

    const last_w = q2_0_row(last_live);
    const last_i = q8_0_row(6, .{ false, false, false, false, true, true }, wide_input_seeds);
    assert(@as(u32, @bitCast(dot_q2_0(&last_w, &last_i))) == 0xC422_D660);
    assert(dot_q2_0(&weights, &q8_0_row(6, .{ false, false, false, false, false, false },
        wide_input_seeds)) == 0.0);
}
