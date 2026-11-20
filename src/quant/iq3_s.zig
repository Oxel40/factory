//! IQ3_S dequantized to f32: a port of `dequantize_row_iq3_s`
//! (`ggml/src/ggml-quants.c:2607`), the entry ggml reaches for this type through its `to_float`
//! slot (`ggml/src/ggml.c:837`). `block_iq3_s` (`ggml/src/ggml-common.h:415-421`) is one stored
//! f16 `d`, `qs[QK_K/4]` = 64 grid index bytes, `qh[QK_K/32]` = 8 bytes, `signs[QK_K/8]` = 32
//! bytes and `scales[IQ3S_N_SCALE]` = `QK_K/64` = 4 bytes: 110 bytes for `QK_K` = 256 elements,
//! `tensor_type.zig`'s 110 bytes for 256 elements.
//!
//! A 9-bit index selects one `iq3s_grid` entry (`ggml-common.h:1052`), a u32 that is four f32
//! grid values stored little-endian. `qs` holds the low 8 bits and `qh` the 9th, which ggml
//! builds as `qs[2*l] | ((qh[0] << (8 - 2*l)) & 256)` (`ggml-quants.c:2622`): the 9th bits of a
//! group's eight index bytes are bits 0..7 of that group's `qh` byte. One `scales` byte prices
//! two groups, its low nibble the first and its high nibble the second, as
//! `d * (1 + 2*field)` with no half offset. The signs come from `signs` themselves: an IQ3_S
//! signs byte is already the mask of its own eight elements, where `iq3_xxs.zig` looks a code up
//! in `ksigns_iq2xs`. A sign flips the value, it never scales it: the magnitude of a value comes
//! from the grid entry and the scale alone.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const tables = @import("iq_tables.zig");

const block_elements: u32 = 256;
const block_bytes: u32 = 110;
const half_bytes: u32 = 2;
const index_bytes: u32 = 64; // ggml's qs: the low 8 bits of the 64 grid indices
const high_bytes: u32 = 8; // ggml's qh: the 9th bit of the 64 grid indices
const sign_bytes: u32 = 32; // ggml's signs: one mask byte per 8 elements
const scale_bytes: u32 = 4; // ggml's scales: one byte per 2 groups of 32 elements

const group_count: u32 = 8; // groups of 32 elements in one block
const group_elements: u32 = 32;
const group_indices: u32 = 8; // grid index bytes in one group
const grid_bytes: u32 = 4; // one u32 grid entry holds four f32 values
const pair_count: u32 = 4; // index pairs in one group, 8 elements each

const nibble_mask: u8 = 0x0f; // ggml's `& 0xf`, the low nibble of a scales byte
const nibble_bits: u5 = 4; // the shift that reads the high nibble
const scale_base: u8 = 1; // ggml's `1 +` in `d * (1 + 2*(...))`
const scale_step: u8 = 2; // ggml's `2 *` in the same expression

const grid_high_mask: u16 = 256; // ggml's `& 256`, the 9th index bit in place
const grid_low_bits: u4 = 8; // ggml's `8` in `qh[0] << (8 - 2*l)`
const grid_pair_step: u4 = 2; // ggml's `2*l`: each pair takes two bits of qh
const grid_second_shift: u4 = 1; // ggml's `7 - 2*l` against its `8 - 2*l`
const grid_index_bits: u5 = 9; // 8 bits of qs plus 1 bit of qh reach the whole grid
const byte_bits: u5 = 8;

const sign_negative: f32 = -1.0;
const sign_positive: f32 = 1.0;

/// The sign of one element of an 8-element pair: IQ3_S stores the mask byte itself, so bit `bit`
/// of `signs` selects the sign. ggml writes the same choice as
/// `grid1[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f)` (`ggml-quants.c:2625-2626`).
fn sign_of(signs: u8, bit: u3) f32 {
    const mask: u8 = @as(u8, 1) << @intCast(bit);
    return if (signs & mask != 0) sign_negative else sign_positive;
}

/// The 32 values of one group: 4 index pairs, each one `iq3s_grid` entry for the low index byte
/// and one for the high, four values each. `high_bits` is the group's `qh` byte, `indices` its
/// 8 `qs` bytes, `signs` its 4 sign bytes (one per pair) and `scale` the group's
/// `d * (1 + 2*field)`.
fn decode_group(
    high_bits: u8,
    indices: *const [group_indices]u8,
    signs: *const [pair_count]u8,
    scale: f32,
    values: []f32,
) void {
    assert(values.len == group_elements); // the caller builds this slice out of the row
    assert(indices.len == group_indices); // and its 8 index bytes stay inside the block

    for (0..pair_count) |pair| {
        // ggml's `(qh[0] << (8 - 2*l)) & 256` and `(qh[0] << (7 - 2*l)) & 256`: pair `pair`
        // takes bits 2*pair and 2*pair+1 of the group's qh byte.
        const first_shift: u4 = grid_low_bits - grid_pair_step * @as(u4, @intCast(pair));
        const low_index: u16 = indices[2 * pair] |
            ((@as(u16, high_bits) << first_shift) & grid_high_mask);
        const high_index: u16 = indices[2 * pair + 1] |
            ((@as(u16, high_bits) << (first_shift - grid_second_shift)) & grid_high_mask);
        const low_grid: u32 = tables.iq3s_grid[low_index];
        const high_grid: u32 = tables.iq3s_grid[high_index];
        const pair_signs: u8 = signs[pair];

        for (0..grid_bytes) |byte| {
            const shift: u5 = byte_bits * @as(u5, @intCast(byte));
            const low: f32 = @floatFromInt(@as(u8, @truncate(low_grid >> shift)));
            const high: f32 = @floatFromInt(@as(u8, @truncate(high_grid >> shift)));
            // The pair owns 8 consecutive elements: this grid entry the first 4, its partner 4
            // further on. Sign bit `byte` masks the low entry's four values, `byte + 4` the
            // high entry's.
            const first = pair * group_indices + byte;
            values[first] = scale * low * sign_of(pair_signs, @intCast(byte));
            const second = first + grid_bytes;
            values[second] = scale * high * sign_of(pair_signs, @intCast(byte + grid_bytes));
        }
    }
}

/// `dequantize_row_iq3_s` over a whole row: `blocks.len == (out.len / 256) * 110`.
pub fn dequantize_iq3_s(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // the caller walks whole GGUF rows
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes);

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        // ggml's qs, qh, signs, scales, in that order, with no padding between them.
        const indices_at = base + half_bytes;
        const high_at = indices_at + index_bytes;
        const signs_at = high_at + high_bytes;
        const scales_at = signs_at + sign_bytes;
        const row = block_index * block_elements;

        // The two halves of ggml's `ib32 += 2` loop: one scales byte, two groups of 32 values.
        for (0..scale_bytes) |byte_index| {
            const scale_byte: u8 = blocks[scales_at + byte_index];
            const low_steps: u8 = scale_base + scale_step * (scale_byte & nibble_mask);
            const high_steps: u8 = scale_base + scale_step * (scale_byte >> nibble_bits);
            const low_factor: f32 = @floatFromInt(low_steps);
            const high_factor: f32 = @floatFromInt(high_steps);
            const first_scale: f32 = d * low_factor;
            const second_scale: f32 = d * high_factor;
            const first_group = 2 * byte_index; // the low nibble's group of 32 elements
            const second_group = first_group + 1; // and the high nibble's

            decode_group(
                blocks[high_at + first_group],
                blocks[indices_at + first_group * group_indices ..][0..group_indices],
                blocks[signs_at + first_group * pair_count ..][0..pair_count],
                first_scale,
                out[row + first_group * group_elements ..][0..group_elements],
            );
            decode_group(
                blocks[high_at + second_group],
                blocks[indices_at + second_group * group_indices ..][0..group_indices],
                blocks[signs_at + second_group * pair_count ..][0..pair_count],
                second_scale,
                out[row + second_group * group_elements ..][0..group_elements],
            );
        }
    }
}

comptime {
    // A GGUF IQ3_S row is read from the sizes tensor_type.zig gives, not from these copies.
    assert(block_bytes == tensor_type_module.block_bytes(.iq3_s));
    assert(block_elements == tensor_type_module.block_elements(.iq3_s));
    assert(block_bytes == half_bytes + index_bytes + high_bytes + sign_bytes + scale_bytes);
    assert(group_count * group_elements == block_elements);
    assert(group_indices * grid_bytes == group_elements);
    assert(group_count * group_indices == index_bytes);
    // One 9th bit of qh per index byte, and one sign bit per element of the block.
    assert(high_bytes * byte_bits == index_bytes);
    assert(sign_bytes * byte_bits == block_elements);
    assert(group_count * pair_count == sign_bytes); // one sign mask per 8 elements
    assert(scale_bytes * 2 == group_count); // one scales byte prices two groups
    // The 9-bit index reaches the grid exactly: no entry is unreachable, none out of range.
    assert(tables.iq3s_grid.len == 1 << grid_index_bits);
    assert(tables.kmask_iq2xs.len == 8); // one mask bit per element of a pair
}

test "an all-zero IQ3_S block gives 1.0 everywhere, because grid entry 0 is four bytes of 1" {
    // Every index is 0 and every scale nibble is 0, so every value is d * (1 + 0) * 1. A scale
    // folded into a half offset, a sign folded into the scale, or a grid entry read as one
    // number rather than four bytes moves some of them off 1.0.
    comptime {
        assert(tables.iq3s_grid[0] == 0x0101_0101);
        assert(255 == block_elements - 1);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0 at bytes 0-1
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    for (0..block_elements) |index| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[index])));
    }
}

test "one index byte selects four values, least-significant grid byte first, at 4*byte" {
    // `qs[0]` = 1 selects grid entry 1 = 0x0101_0103: element 0 takes the low byte 3 and elements
    // 1..3 the byte 1. `qs[63]`, the last index byte, lands at element 63*4 = 252.
    comptime {
        assert(tables.iq3s_grid[1] == 0x0101_0103);
        assert(63 == index_bytes - 1);
        assert(252 == (index_bytes - 1) * grid_bytes);
        assert(255 == block_elements - 1);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[2] = 1; // qs[0] at block byte 2
    blocks[2 + 63] = 1; // qs[63], the last index byte, at block byte 65
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[0]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[1]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[3])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[4]))); // entry 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[251])));
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[252]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[253])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "the 9th index bit comes from the qh byte: pair 0 bits 0 and 1, pair 3 bits 6 and 7" {
    // Index 256 = grid entry 0x0509_0507, bytes 7, 5, 9, 5. With qh = 0x01 only the low index of
    // pair 0 carries the 9th bit; with 0x02 only the high index of pair 0 does, so elements 8..11
    // (pair 1) stay on entry 0; with 0x80 only the high index of pair 3 does, elements 28..31.
    comptime {
        assert(tables.iq3s_grid[256] == 0x0509_0507);
        assert(28 == 3 * group_indices + grid_bytes);
    }
    const cases = [_]struct { qh: u8, at: u16, other: u16 }{
        .{ .qh = 0x01, .at = 0, .other = 4 }, // pair 0's low index takes bit 0 of qh
        .{ .qh = 0x02, .at = 4, .other = 0 }, // and its high index takes bit 1
        .{ .qh = 0x80, .at = 28, .other = 0 }, // bit 7 belongs to pair 3's high index
    };
    for (cases) |case| {
        var blocks: [block_bytes]u8 = @splat(0);
        blocks[1] = 0x3c; // d = f16 1.0
        blocks[66] = case.qh; // qh[0] at block byte 66
        var values: [block_elements]f32 = undefined;
        dequantize_iq3_s(&blocks, &values);
        const at: u16 = case.at; // the four elements the 9th bit moved
        const other: u16 = case.other; // and the four it did not
        const seven: u32 = 0x40e0_0000; // 7.0, the first byte of grid entry 256
        const five: u32 = 0x40a0_0000; // 5.0, and 9.0 next
        try std.testing.expectEqual(seven, @as(u32, @bitCast(values[at])));
        try std.testing.expectEqual(five, @as(u32, @bitCast(values[at + 1])));
        try std.testing.expectEqual(@as(u32, 0x4110_0000), @as(u32, @bitCast(values[at + 2])));
        try std.testing.expectEqual(five, @as(u32, @bitCast(values[at + 3])));
        // The other index of the pair, and the next pair, stay on grid entry 0.
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[other])));
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[other + 3])));
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8])));
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[11])));
    }
}

test "qh byte 1 belongs to group 1, 32 elements and one byte apart, qh byte 7 to group 7" {
    // A port that kept ggml's `qh += 2` per iteration but forgot which byte the pair uses reads
    // group 1's 9th bits from qh[0], which is 0 here: elements 32..35 would stay on entry 0.
    comptime {
        assert(66 == half_bytes + index_bytes); // qh starts at block byte 66
        assert(group_elements == 4 * group_indices); // a group holds 4 pairs of 8
        assert(224 == 7 * group_elements); // group 7 at element 224
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[66 + 1] = 0x01; // qh[1]
    blocks[66 + 7] = 0x01; // qh[7], the last qh byte
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // group 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x40e0_0000), @as(u32, @bitCast(values[32]))); // 7.0
    // The four values of grid entry 256 in order: 7, 5, 9, 5.
    try std.testing.expectEqual(@as(u32, 0x4110_0000), @as(u32, @bitCast(values[34]))); // 9.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[36])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[63])));
    try std.testing.expectEqual(@as(u32, 0x40e0_0000), @as(u32, @bitCast(values[224]))); // 7.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[228])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "one scales byte prices two groups: low nibble the first, high nibble the second" {
    // scales[0] = 0x12: group 0 gets d * (1 + 2*2) = 5.0 and group 1 d * (1 + 2*1) = 3.0. A port
    // that swapped the nibbles, or read one scales byte per group, puts 3.0 at element 0 and 1.0
    // at element 32.
    comptime {
        assert(106 == block_bytes - scale_bytes); // scales start at block byte 106
        assert(63 == 2 * group_elements - 1); // the last element of group 1
        assert(64 == 2 * group_elements); // and group 2 starts there
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[106] = 0x12; // scales[0]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[0]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[31]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[32]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[63]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[64]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "the last scales byte is the block's last byte and prices groups 6 and 7" {
    // scales[3] = 0xf0: group 6 gets 1 + 2*0 = 1.0 and group 7 1 + 2*15 = 31.0, the widest field
    // a nibble can hold. A byte read one place off, or a nibble taken from the wrong end, moves
    // element 224 off 31.0.
    comptime {
        assert(109 == block_bytes - 1); // scales[3] is the block's last byte
        assert(192 == 6 * group_elements);
        assert(224 == 7 * group_elements);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[109] = 0xf0; // scales[3]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[191])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[192])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[223])));
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[224]))); // 31.0
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[255]))); // 31.0
}

test "a signs byte is the mask of its own 8 elements, not a code into ksigns_iq2xs" {
    // signs[0] = 0x02 flips element 1 only. IQ3_XXS would look the code 2 up in ksigns_iq2xs and
    // get 130 = 0b1000_0010, flipping elements 1 and 7 as well.
    comptime {
        assert(tables.ksigns_iq2xs[2] == 130);
        assert(74 == half_bytes + index_bytes + high_bytes); // signs start at block byte 74
        assert(8 == 2 * grid_bytes); // a pair owns two grid entries of 4 values
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[74] = 0x02; // signs[0]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // +1.0
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[1]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[2])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[6])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "signs byte 3 is pair 3 of group 0 and signs byte 4 is pair 0 of group 1" {
    // Four sign bytes per group, one per pair of grid entries: signs[3] = 0x11 flips elements
    // 24 and 28 (bits 0 and 4 of that byte), and signs[4] = 0x01 flips element 32.
    comptime {
        assert(24 == 3 * group_indices);
        assert(28 == 3 * group_indices + grid_bytes);
        assert(105 == block_bytes - scale_bytes - 1); // signs[31] is the last signs byte
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[74 + 3] = 0x11; // signs[3]
    blocks[74 + 4] = 0x01; // signs[4]
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[23])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[24]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[27])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[28]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[31])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[32]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[33])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[40])));
}

test "two IQ3_S blocks in a row are 110 bytes apart and each reads its own d and scales" {
    // Block 1 starts at byte 110: its d = f16 2.0 and its scales[0] = 0x0f (byte 216) give
    // elements 256..287 the value 2 * (1 + 2*15) = 62.0 and its own group 1 2 * 1 = 2.0.
    comptime {
        assert(216 == 2 * block_bytes - scale_bytes); // block 1's first scales byte
        assert(287 == block_elements + group_elements - 1);
        assert(511 == 2 * block_elements - 1);
    }
    var blocks: [2 * block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // block 0: d = f16 1.0
    blocks[111] = 0x40; // block 1: d = f16 2.0 at bytes 110-111
    blocks[216] = 0x0f; // block 1's scales[0]
    var values: [2 * block_elements]f32 = undefined;
    dequantize_iq3_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[256]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[287]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[288]))); // 2.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[511]))); // 2.0
}
