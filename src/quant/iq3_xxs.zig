//! IQ3_XXS dequantized to f32: a port of `dequantize_row_iq3_xxs`
//! (`ggml/src/ggml-quants.c:2575`), the entry ggml reaches for this type through `to_float`.
//! `block_iq3_xxs` (`ggml-common.h:407`) is one stored f16 `d` and `qs[3*QK_K/8]` = 96 bytes, so
//! 98 bytes for `QK_K` = 256 elements. The 96 bytes split into `qs[QK_K/4]` = 64 grid index bytes
//! and, after them, 8 `uint32_t`s: one per group of 32 elements, holding that group's scale in its
//! top 4 bits and four 7-bit sign fields in the other 28.
//!
//! An index byte is not a value: it selects an entry of `iq3xxs_grid` (`quant/iq_tables.zig`),
//! whose four bytes are the four element values of that index. Two index bytes make a pair, so a
//! pair owns 8 elements - the four bytes of each entry - and is negated element by element
//! according to the sign byte `ksigns_iq2xs` gives for its own 7-bit field.
//!
//! Every float operation is ggml's, in ggml's order: the group scale is `d * (0.5 + (aux32 >> 28))
//! * 0.5`, computed once for the group before it multiplies anything, and each value is
//! `scale * byte * sign`, with no `@mulAdd`, no reassociation, and the two 0.5 factors left
//! unfolded. That is what the `-ffp-contract=off` build of ggml that wrote
//! `tests/golden/quant/iq3_xxs.bin` computes, and what makes the comparison there bit-exact.
//!
//! `quant/dequantize.zig` prices the row before handing it here, so both arguments arrive with
//! their sizes already agreed on. The two asserts of the row function check that agreement instead
//! of answering with an error, exactly as the row functions of `quant/iq4.zig` do.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const tables = @import("iq_tables.zig");

/// Elements in one IQ3_XXS block. Units: elements. `QK_K` of `ggml-common.h:89`.
const block_elements: u32 = 256;
/// Bytes in one IQ3_XXS block. Units: bytes. `sizeof(block_iq3_xxs)` of `ggml-common.h:407`.
const block_bytes: u32 = 98;
/// Bytes of the stored f16 `d`, the one scale an entire block shares. Units: bytes.
const half_bytes: u32 = 2;
/// Grid index bytes of one block, one per 4 elements. Units: bytes, `QK_K/4`.
const index_bytes: u32 = 64;
/// Bytes of one group's `aux32`: its scale field and its four sign fields. Units: bytes.
const aux_bytes: u32 = 4;
/// Groups of one block, each with its own `aux32`. Units: groups, `QK_K/32`.
const group_count: u32 = 8;
/// Elements of one group. Units: elements.
const group_elements: u32 = 32;
/// Grid index bytes of one group. Units: bytes, `group_elements/grid_bytes`.
const group_indices: u32 = 8;
/// Elements one grid entry holds, one byte each. Units: elements.
const grid_bytes: u32 = 4;
/// Index pairs of one group, ggml's `l`: each pair reads two index bytes and writes 8 elements.
/// Units: pairs.
const pair_count: u32 = 4;
/// Bits of `aux32` one sign field occupies. Units: bits.
const sign_field_bits: u5 = 7;
/// The bits of a sign field, the `& 127` of `ggml-quants.c:2591`.
const sign_mask: u8 = 0x7f;
/// Bit position of the 4-bit group scale field. Units: bits from the bottom of `aux32`.
const scale_shift: u5 = 28;
/// Width of the group scale field. Units: bits.
const scale_bits: u5 = 4;
/// Bits of one grid entry's element byte. Units: bits.
const byte_bits: u5 = 8;
/// ggml's first `0.5f` of the group scale, added to the scale field. Units: scale steps.
const scale_offset: f32 = 0.5;
/// ggml's second `0.5f` of the group scale, multiplied in after the first. Units: a factor.
const scale_step: f32 = 0.5;
/// The factor ggml applies to a negated element, `ggml-quants.c:2595`'s `-1.f`.
const sign_negative: f32 = -1.0;
/// The factor ggml applies to an element it leaves alone, `ggml-quants.c:2595`'s `1.f`.
const sign_positive: f32 = 1.0;

/// The sign ggml applies to one element of a pair: `-1.0` when the mask bit `kmask_iq2xs[bit]` of
/// `signs` is set, else `1.0`. This is the `(signs & kmask_iq2xs[j] ? -1.f : 1.f)` of
/// `ggml-quants.c:2595-2596`, whose `j` indexes the 4 bytes of one grid entry: `bit` is 0..3
/// for the first grid index and 4..7 for the second.
fn sign_of(signs: u8, bit: u3) f32 {
    return if (signs & tables.kmask_iq2xs[bit] != 0) sign_negative else sign_positive;
}

/// The 32 values of one group: 4 index pairs, each reading two grid entries and writing 8 elements,
/// every one the group's `scale` times the grid byte times its sign bit. These are the inner two
/// loops of `ggml-quants.c:2590-2599`, with `db` named `scale` and the four bytes of a grid entry
/// shifted out of it in place of ggml's `const uint8_t *` cast.
fn decode_group(aux32: u32, indices: *const [group_indices]u8, scale: f32, values: []f32) void {
    assert(values.len == group_elements); // the caller builds this slice out of the row
    for (0..pair_count) |pair| {
        const sign_shift: u5 = sign_field_bits * @as(u5, @intCast(pair)); // 0, 7, 14, 21
        const signs: u8 = tables.ksigns_iq2xs[(aux32 >> sign_shift) & sign_mask];
        const grid_low: u32 = tables.iq3xxs_grid[indices[2 * pair]];
        const grid_high: u32 = tables.iq3xxs_grid[indices[2 * pair + 1]];
        for (0..grid_bytes) |byte| {
            const byte_shift: u5 = byte_bits * @as(u5, @intCast(byte));
            const low: f32 = @floatFromInt(@as(u8, @truncate(grid_low >> byte_shift)));
            const high: f32 = @floatFromInt(@as(u8, @truncate(grid_high >> byte_shift)));
            const first = pair * group_indices + byte; // the pair owns 8 elements
            values[first] = scale * low * sign_of(signs, @intCast(byte));
            const second = first + grid_bytes;
            values[second] = scale * high * sign_of(signs, @intCast(second - first + byte));
        }
    }
}

/// Every element of one contiguous row of IQ3_XXS blocks: 8 groups of 32 elements, each with the
/// scale its own `aux32` gives on top of the block's `d`, and each element negated by the sign bit
/// its own pair selects. `out` has `out.len` elements and every one of them is written.
pub fn dequantize_iq3_xxs(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes); // the price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        const indices_at = base + half_bytes; // ggml's `qs`, then its `scales_and_signs`
        const aux_at = indices_at + index_bytes;
        for (0..group_count) |group| {
            const aux_bytes_at = aux_at + group * aux_bytes;
            const aux32: u32 = std.mem.readInt(u32, blocks[aux_bytes_at..][0..aux_bytes], .little);
            const field: f32 = @floatFromInt(aux32 >> scale_shift);
            const group_scale: f32 = d * (scale_offset + field) * scale_step; // ggml's order
            const first_value = block_index * block_elements + group * group_elements;
            const indices_at_group = indices_at + group * group_indices;
            const indices: *const [group_indices]u8 =
                blocks[indices_at_group..][0..group_indices];
            const values: []f32 = out[first_value..][0..group_elements];
            decode_group(aux32, indices, group_scale, values);
        }
    }
}

comptime {
    assert(block_elements == tensor_type_module.block_elements(.iq3_xxs));
    assert(block_bytes == tensor_type_module.block_bytes(.iq3_xxs));
    assert(block_bytes == half_bytes + index_bytes + group_count * aux_bytes); // 2 + 64 + 32 = 98
    assert(group_count * group_elements == block_elements); // 8 * 32 = 256
    assert(group_count * group_indices == index_bytes); // 8 * 8 = 64
    assert(group_indices * grid_bytes == group_elements); // 8 * 4 = 32
    assert(pair_count * 2 == group_indices); // two grid indices per pair
    assert(pair_count * grid_bytes * 2 == group_elements); // 4 * 4 * 2 = 32
    assert(sign_field_bits * pair_count == scale_shift); // fields fill bits 0..27
    assert(@as(u32, scale_shift) + scale_bits == 32); // and the scale's 4 bits fill the rest
    assert(tables.iq3xxs_grid.len == 256); // one entry per index byte; 64 read per block
    assert(tables.ksigns_iq2xs.len == @as(u32, 1) << sign_field_bits); // 128 = 2^7
    assert(tables.kmask_iq2xs.len == group_indices);
    assert(tables.kmask_iq2xs[0] == 1);
    assert(tables.kmask_iq2xs[group_indices - 1] == 128);
    assert(grid_bytes * byte_bits == 32);
}

test "an all-zero IQ3_XXS block gives every element the same value, one quarter of the grid entry" {
    // The grid index of every element is 0, whose entry `0x04040404` is four bytes of 4; `d` is the
    // f16 1.0 and `aux32` is zero, so the scale is `1.0 * (0.5 + 0) * 0.5` = 0.25 and
    // `ksigns_iq2xs[0]` = 0 flips nothing. 0.25 * 4 is 1.0 in all 256 elements: a scale folded into
    // one 0.25 factor, or a grid entry read as one number rather than four bytes, moves some of
    // them off 1.0.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);

    for (values) |value| {
        const made: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), made); // every element of the row
    }
}

test "a grid index selects four values, least-significant byte first, at 4 and 8 element steps" {
    // Index byte 0 stays at grid entry 0 and index byte 1 selects entry 255, whose bytes are
    // `04 1c 34 3e` = 4, 28, 52 and 62, so elements 4..7 of the row are 1.0, 7.0, 13.0 and 15.5
    // while elements 0..3 of the same pair stay at 1.0. Element 8 is the next pair, back at entry 0
    // and back at 1.0. Index byte 63, the last one, is the second index of the last pair, so the
    // same four values reappear at elements 252..255 and element 251, the first index's last byte,
    // is still 1.0.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0
    blocks[2] = 0x00; // index byte 0
    blocks[3] = 0xff; // index byte 1, grid entry 255
    blocks[2 + index_bytes - 1] = 0xff; // index byte 63, the last one
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);

    const at = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 251, 252, 253, 254, 255 };
    const made = [_]u32{
        0x3f80_0000, 0x3f80_0000, 0x3f80_0000, 0x3f80_0000, // pair 0 from grid entry 0
        0x3f80_0000, 0x40e0_0000, 0x4150_0000, 0x4178_0000, // and 255: 4, 28, 52, 62 at 0.25
        0x3f80_0000, // element 8: the next pair, entry 0 again
        0x3f80_0000, 0x3f80_0000, 0x40e0_0000, 0x4150_0000, 0x4178_0000, // the last pair again
    };
    comptime {
        assert(at.len == made.len);
        assert(at[13] == block_elements - 1); // the walk reaches the last element of the block
        assert(2 + index_bytes - 1 == block_bytes - 33); // index byte 63, 33 bytes before the end
    }
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "the group scale is the top 4 bits of aux32, and the low 28 bits cannot reach it" {
    // One group's `aux32` written three ways, with `d` the f16 2.0: no scale field, scale field 1
    // and scale field 15. The value of element 0 is that scale times grid byte 4, giving 2.0, 6.0
    // and 62.0; element 31, the group's last, agrees with element 0 because the whole group shares
    // one scale. A scale read one bit low turns field 1 into 2 and element 0 into 3.0, and a scale
    // that ignored `d` collapses all three fixtures to 0.5, 1.5 and 15.5.
    const aux_values = [_]u32{ 0x0000_0000, 0x1000_0000, 0xf000_0000 };
    const made = [_]u32{ 0x4000_0000, 0x40c0_0000, 0x4278_0000 }; // 2.0, 6.0, 62.0
    comptime {
        assert(aux_values.len == made.len); // one fixture per scale field, and one answer each
    }
    for (aux_values, made) |aux32, want| {
        var blocks: [block_bytes]u8 = @splat(0);
        blocks[1] = 0x40; // f16 2.0
        std.mem.writeInt(u32, blocks[2 + index_bytes ..][0..aux_bytes], aux32, .little);
        var values: [block_elements]f32 = undefined;
        dequantize_iq3_xxs(&blocks, &values);

        const first: u32 = @bitCast(values[0]);
        try std.testing.expectEqual(want, first);
        const last_of_group: u32 = @bitCast(values[group_elements - 1]);
        try std.testing.expectEqual(want, last_of_group);
        // Group 1 keeps its own all-zero `aux32`, so the scale above never reaches element 32.
        const next_group: u32 = @bitCast(values[group_elements]);
        try std.testing.expectEqual(@as(u32, 0x4000_0000), next_group);
    }
}

test "one group's aux32 scales only its own 32 elements, 4 bytes and 32 elements apart" {
    // `aux32` is written into the last group of the block, at bytes 94..97, and its top nibble is
    // 15: with `d` the f16 1.0 that group's scale is `1.0 * 15.5 * 0.5` = 7.75 and its elements are
    // 31.0. Every other group keeps the zero `aux32` of the fixture and stays at 1.0, so element
    // 223 is 1.0 and element 224, the first of the group that was written, is 31.0.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0
    blocks[97] = 0xf0; // the top byte of the last group's aux32, bytes 94..97
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);

    const at = [_]u16{ 0, 223, 224, 255 };
    const made = [_]u32{ 0x3f80_0000, 0x3f80_0000, 0x41f8_0000, 0x41f8_0000 }; // 1.0, 31.0
    comptime {
        assert(97 == block_bytes - 1); // the byte written is the block's last
        assert(224 == 7 * group_elements); // and it belongs to group 7, the block's last
    }
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "sign field 0 flips nothing and field 127 flips every element of its pair" {
    // All-zero `aux32`: every sign field is 0, `ksigns_iq2xs[0]` is 0, and element 0 is +1.0. With
    // `0x0fff_ffff` every one of the four 7-bit sign fields is 127 and `ksigns_iq2xs[127]` is 255,
    // all eight mask bits set, so all 32 elements of the group become -1.0 while the scale field,
    // the top 4 bits, is left at 0: element 0 keeps the magnitude 1.0 and only its sign moves. A
    // scale field read below bit 28 would change that magnitude, and a sign field that ran into bit
    // 28 would change the scale instead of the sign. Group 1 keeps its own zero `aux32`.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);
    const none_flipped: u32 = @bitCast(values[0]);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), none_flipped);

    std.mem.writeInt(u32, blocks[2 + index_bytes ..][0..aux_bytes], 0x0fff_ffff, .little);
    dequantize_iq3_xxs(&blocks, &values);
    for (values[0..group_elements]) |value| {
        const made: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0xbf80_0000), made); // all 32, none excepted
    }
    const next_group: u32 = @bitCast(values[group_elements]);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), next_group);
}

test "ksigns entry 1 sets bits 0 and 7, so elements 0 and 7 of the pair are the ones that flip" {
    // Sign field 0 of group 0 is 1, and the table maps that code to the mask byte `1000_0001`: the
    // element whose bit is `kmask_iq2xs[0]` = 1 is the first of the pair and the one whose bit is
    // `kmask_iq2xs[7]` = 128 is the last, not the second. So elements 0 and 7 are -1.0 while
    // elements 1 and 6, one step in from each end, stay at +1.0, and element 8, the first of the
    // next pair, is unaffected by this field.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0
    blocks[2 + index_bytes] = 0x01; // the low byte of group 0's aux32: sign field 0 is 1
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);

    const at = [_]u8{ 0, 1, 6, 7, 8 };
    const made = [_]u32{ 0xbf80_0000, 0x3f80_0000, 0x3f80_0000, 0xbf80_0000, 0x3f80_0000 };
    comptime {
        assert(tables.ksigns_iq2xs[1] == 129); // code 1 is the mask byte 1000_0001
        assert(tables.kmask_iq2xs[0] == 1); // which is tested against these bits, not against 1..8
        assert(tables.kmask_iq2xs[7] == 128);
    }
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "the third sign field of aux32 belongs to the third pair, 16 elements in" {
    // `aux32` with only bit 21 set: sign field 0, 1 and 2 are 0 and sign field 3 is 1, whose mask
    // byte is again `1000_0001`. Pair 3 owns elements 24..31 of the group, so element 24 and
    // element 31 come out -1.0 while element 23, the last element of pair 2, and element 8, the
    // first of pair 1, stay at +1.0, as does element 32, the first of the next group.
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0
    std.mem.writeInt(u32, blocks[2 + index_bytes ..][0..aux_bytes], @as(u32, 1) << 21, .little);
    var values: [block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);

    const at = [_]u8{ 8, 15, 23, 24, 31, 32 };
    const made = [_]u32{
        0x3f80_0000, 0x3f80_0000, 0x3f80_0000, // pairs 1 and 2 keep their signs
        0xbf80_0000, 0xbf80_0000, // the two elements pair 3 negates
        0x3f80_0000, // the next group, whose aux32 is zero
    };
    comptime {
        assert(at.len == made.len); // six positions of three pairs and the group after this one
        assert(24 == 3 * group_indices); // pair 3 starts 3 pairs into the group
    }
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "two IQ3_XXS blocks in a row are 98 bytes apart and each reads its own d and aux32" {
    // Block 0: `d` the f16 1.0 and every `aux32` zero, so all 256 of its elements are 1.0. Block 1
    // starts at byte 98, with `d` the f16 2.0 at bytes 98..99 and group 0's `aux32` scale field 15
    // at bytes 164..167: its scale is `2.0 * 15.5 * 0.5` = 15.5 and its elements 62.0, while its
    // group 1 keeps a zero `aux32` and lands at 2.0. A row stepped by 96 bytes (the size of `qs`
    // alone, without `d`) misaligns every field of block 1, and a `d` reused across the row moves
    // 62.0 to 31.0 and 2.0 to 1.0 - four of these six answers change.
    var blocks: [2 * block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // f16 1.0, block 0
    blocks[block_bytes + 1] = 0x40; // f16 2.0, block 1
    // Block 1's group 0 keeps its own scale field, 15, 66 bytes into that block: bytes 164..167.
    const aux_at_second = block_bytes + half_bytes + index_bytes;
    std.mem.writeInt(u32, blocks[aux_at_second..][0..aux_bytes], 0xf000_0000, .little);
    var values: [2 * block_elements]f32 = undefined;
    dequantize_iq3_xxs(&blocks, &values);

    const at = [_]u16{ 0, 255, 256, 287, 288, 511 };
    const made = [_]u32{
        0x3f80_0000, 0x3f80_0000, // block 0, first and last element
        0x4278_0000, 0x4278_0000, // block 1's group 0: 62.0
        0x4000_0000, 0x4000_0000, // block 1's own d at work: 2.0
    };
    comptime {
        assert(at.len == made.len);
        assert(at[2] == block_elements); // at[2] is block 1's first element, at its byte 0
        assert(288 == block_elements + group_elements); // its group 1, back at 2.0
    }
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}
