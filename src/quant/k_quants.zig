//! The three 256-element K-quant formats of `src/gguf/tensor_type.zig` dequantized to f32: ports
//! of `dequantize_row_q4_K` (`ggml/src/ggml-quants.c:1529`) and `dequantize_row_q5_K`
//! (`ggml-quants.c:1731`), sharing their scale unpacking `get_scale_min_k4`
//! (`ggml-quants.c:880`), and of `dequantize_row_q6_K` (`ggml-quants.c:1939`). A Q4_K or Q5_K
//! block is a super-block of `QK_K` = 256 elements cut into 8 sub-blocks of 32 elements, and each
//! sub-block has its own 6-bit scale and its own 6-bit min, while `d` and `dmin` are two stored
//! f16 values shared by the whole super-block. `block_q4_K` (`ggml/src/ggml-common.h:327`) is
//! `d`, `dmin`, `scales[K_SCALE_SIZE]` and `qs[QK_K/2]`, so 144 bytes; `block_q5_K`
//! (`ggml-common.h:344`) is the same plus `qh[QK_K/8]`, one 5th bit per element, so 176 bytes.
//! `block_q6_K` (`ggml-common.h:362`) is a different layout: 16 groups of 16 elements, one signed
//! 8-bit scale each, and no min anywhere.
//!
//! The 12 scale bytes of those first two formats hold 8 six-bit scales and 8 six-bit mins, and
//! the two halves of the range are scales differently: `scale_min` below unpacks one sub-block's
//! pair, which is where a port of them goes wrong.
//!
//! Every float operation is ggml's, in ggml's order: `d1 = d * sc`, `m1 = dmin * m`, then
//! `d1 * q - m1`, with the quant converted to f32 before it multiplies. No `@mulAdd`, nothing
//! reassociated, so each value is bit-identical to the one ggml writes. A Q4_K quant is 4 bits,
//! a Q5_K quant 5 bits, both unsigned, so no bias enters either format. Q6_K's value is
//! `d * sc * q`: its scale is a signed 8-bit byte and its 6-bit code is read as `code - 32`.
//!
//! `quant/dequantize.zig` prices the row before handing it here, so both arguments arrive with
//! their sizes already agreed on. The two asserts of each row function check that agreement
//! instead of answering with an error, exactly as the row functions of `quant/float.zig` do.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");

/// Elements in one K-quant super-block. Units: elements. `QK_K` of `ggml-common.h`.
const block_elements: u32 = 256;
/// Bytes in one Q4_K block. Units: bytes. `sizeof(block_q4_K)` of `ggml-common.h`.
const q4_k_block_bytes: u32 = 144;
/// Bytes in one Q5_K block. Units: bytes. `sizeof(block_q5_K)` of `ggml-common.h`.
const q5_k_block_bytes: u32 = 176;
/// Bytes of one stored f16, which is what `d` and `dmin` each are. Units: bytes.
const half_bytes: u32 = 2;
/// Bytes holding the 8 six-bit scales and the 8 six-bit mins. Units: bytes. `K_SCALE_SIZE`.
pub const scale_min_bytes: u32 = 12;
/// Bytes of Q5_K's extra 5th bit of every element. Units: bytes. `QK_K/8`.
pub const qh_bytes: u32 = 32;
/// Elements of one sub-block, each sub-block with its own scale and min. Units: elements.
const subblock_elements: u32 = 32;
/// Super-blocks' sub-block pairs that one round of the scale loop decodes. Units: groups per
/// super-block. Each group is 64 elements and covers two sub-blocks of one 32-byte quant section.
const groups_per_block: u32 = 4;
/// Sub-blocks whose scale and min each sit whole in the low 6 bits of one byte. The other four
/// take their low 4 bits from the scale section's last four bytes and their top 2 bits from its
/// first eight. Units: sub-blocks. The `j < 4` and the `q[j + 4]` of `get_scale_min_k4`.
const subblocks_in_a_byte: u32 = 4;

/// Bytes in one Q6_K block. Units: bytes. `sizeof(block_q6_K)` of `ggml-common.h:362`.
const q6_k_block_bytes: u32 = 210;
/// Bytes of a Q6_K block's `ql`: the low 4 bits of every element, two elements to a byte. It is
/// the struct's first field, so it starts at byte 0 of the block. Units: bytes. `QK_K/2`.
const q6_ql_bytes: u32 = 128;
/// Bytes of a Q6_K block's `qh`: the high 2 bits of every element, four elements to a byte, so it
/// starts at byte 128. Units: bytes. `QK_K/4`.
const q6_qh_bytes: u32 = 64;
/// Signed scales of one Q6_K block, one per 16 elements, stored right after `qh` at byte 192.
/// Units: scales. `QK_K/16`.
const q6_scale_count: u32 = 16;
/// Elements that share one Q6_K scale. Units: elements. `QK_K/16`.
const q6_group_elements: u32 = 16;
/// Element positions of one Q6_K half: the `l` of `dequantize_row_q6_K` runs 0..31, and `qh[l]`
/// holds the high bits of the four quants read at that position. Units: positions.
const q6_positions: u32 = 32;
/// Halves of one Q6_K block, the two rounds of that loop's `n`. Units: halves per block.
const q6_halves: u32 = 2;
/// Elements of one Q6_K half. Units: elements.
const q6_half_elements: u32 = 128;
/// Bytes of `ql` that one half covers: the `ql += 64` between the two rounds. Units: bytes.
const q6_ql_half_bytes: u32 = 64;
/// Bytes of `qh` that one half covers: the `qh += 32` between the two rounds. Units: bytes.
const q6_qh_half_bytes: u32 = 32;
/// Scales that one half covers: the `sc += 8` between the two rounds. Units: scales.
const q6_scale_half_count: u32 = 8;
/// Quants that one Q6_K position's `qh` byte holds, two bits each, their elements landing 32
/// places apart in the row. Units: quants per position.
const q6_quants_per_position: u32 = 4;
/// Bits of a Q6_K element's 6-bit quant that come from `ql`. Units: bits. The other 2 come from
/// `qh` and are shifted up by this much, which is the `& 0xF` and the `<< 4` of that loop.
const q6_low_bits: u3 = 4;
/// Bias of a Q6_K quant code. Units: quant steps. The `- 32` of that loop: code 0 is -32 and code
/// 63 is 31, so a Q6_K quant is signed, unlike Q4_K's and Q5_K's.
const q6_bias: i8 = 32;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q4_k));
    assert(block_elements == tensor_type_module.block_elements(.q5_k));
    assert(q4_k_block_bytes == tensor_type_module.block_bytes(.q4_k));
    assert(q5_k_block_bytes == tensor_type_module.block_bytes(.q5_k));
    // `ggml-common.h`'s own `static_assert(sizeof(block_q4_K) == 2*sizeof(ggml_half) +
    // K_SCALE_SIZE + QK_K/2)`: the four fields above are the whole block, so the byte the quant
    // loop stops at is the byte the next block starts at.
    assert(q4_k_block_bytes == 2 * half_bytes + scale_min_bytes + @divExact(block_elements, 2));
    // Q5_K is the same four fields plus one bit per element: those 32 bytes are all that differs.
    assert(q5_k_block_bytes == q4_k_block_bytes + qh_bytes);
    assert(qh_bytes == @divExact(block_elements, 8));
    // 16 six-bit values in 12 bytes, exactly: no bit left over, which is why the two halves of
    // the sub-block range have to share bytes and are scales differently.
    assert(scale_min_bytes * 8 == 2 * subblocks_in_a_byte * 6 * 2);
    assert(2 * subblocks_in_a_byte * subblock_elements == block_elements);
    assert(groups_per_block * 2 * subblock_elements == block_elements);

    // `ggml-common.h`'s own `static_assert(sizeof(block_q6_K) == sizeof(ggml_half) + QK_K/16 +
    // 3*QK_K/4)`: the four widths above are the whole block, so the byte the quant loop stops at
    // is the byte the next block starts at.
    assert(q6_k_block_bytes == q6_ql_bytes + q6_qh_bytes + q6_scale_count + half_bytes);
    assert(q6_k_block_bytes == tensor_type_module.block_bytes(.q6_k));
    // The two rounds of the `n` loop split every section of the block evenly, and their strides
    // are what the row function adds per half.
    assert(q6_ql_bytes == q6_halves * q6_ql_half_bytes);
    assert(q6_qh_bytes == q6_halves * q6_qh_half_bytes);
    assert(q6_scale_count == q6_halves * q6_scale_half_count);
    // One `qh` byte's four quants, at 32 positions, fill one half of the block, and the two
    // halves fill it: 4 x 32 x 2 = 256.
    assert(q6_quants_per_position * q6_positions * q6_halves == block_elements);
    assert(q6_group_elements * q6_scale_count == block_elements); // one scale per 16 elements
    // The largest scale index the loops can reach, `8 + 6 + 1`, is the section's last byte: the
    // index expression cannot run off the end of the 16 scales.
    assert(q6_scale_half_count * (q6_halves - 1) + 2 * (q6_quants_per_position - 1) + 1 ==
        q6_scale_count - 1);
}

/// Test helper: a NaN that no product of these formats can produce, so a test can tell an
/// element the row function never wrote from one it wrote as zero. Units: none.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// One sub-block's scale and min, unpacked from the 12 scale bytes of a block. Both are 6-bit
/// code values, 0 to 63 inclusive; the caller multiplies them by `d` and `dmin`.
pub const ScaleMin = struct {
    scale: u8,
    minimum: u8,
};

/// The scale and min of sub-block `sub_block` (0..7) of `scales`, `get_scale_min_k4`
/// (`ggml-quants.c:880`) unchanged. Sub-blocks 0..3 sit whole in the low 6 bits of bytes 0..3
/// (scales) and 4..7 (mins). Sub-block 4..7 of each half is built from the two nibbles of byte
/// `sub_block + 4` -- the low nibble is the scale, the high nibble the min -- and the top 2 bits
/// of byte `sub_block - 4` for the scale and of byte `sub_block` for the min, shifted up to bits
/// 5..4 of the six.
pub fn scale_min(sub_block: u3, scales: *const [scale_min_bytes]u8) ScaleMin {
    // The index is widened before the offsets below: `sub_block + 4` must not wrap the 3-bit
    // sub-block number, and the offsets are byte offsets into the 12 scale bytes.
    const index: u32 = sub_block;
    var scale: u8 = undefined;
    var minimum: u8 = undefined;
    if (index < subblocks_in_a_byte) {
        scale = scales[index] & 0x3F;
        minimum = scales[index + subblocks_in_a_byte] & 0x3F;
    } else {
        scale = (scales[index + subblocks_in_a_byte] & 0x0F) |
            ((scales[index - subblocks_in_a_byte] >> 6) << 4);
        minimum = (scales[index + subblocks_in_a_byte] >> 4) |
            ((scales[index] >> 6) << 4);
    }
    // Postcondition: both outputs are 6-bit values whichever half of the range they came from,
    // which is what the caller's multiply by `d` and `dmin` assumes; a mask dropped in either
    // branch leaves the top 2 bits of a byte in them.
    assert(scale <= 63);
    assert(minimum <= 63);
    return .{ .scale = scale, .minimum = minimum };
}

/// Every element of one contiguous row of Q4_K blocks: 8 sub-blocks of 32 elements each, the low
/// nibble of a quant byte first and its high nibble 32 elements later, each sub-block with its
/// own scale and min. `out` has `out.len` elements and every one of them is written.
pub fn dequantize_q4_k(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * q4_k_block_bytes); // the price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * q4_k_block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const stored_dmin: u16 = std.mem.readInt(
            u16,
            blocks[base + half_bytes ..][0..half_bytes],
            .little,
        );
        const d: f32 = float.f16_to_f32(stored_d);
        const dmin: f32 = float.f16_to_f32(stored_dmin);
        const scales: *const [scale_min_bytes]u8 =
            blocks[base + 2 * half_bytes ..][0..scale_min_bytes];
        const quant_base = base + 2 * half_bytes + scale_min_bytes;

        for (0..groups_per_block) |group| {
            const first = scale_min(@intCast(group * 2), scales);
            const d1: f32 = d * @as(f32, @floatFromInt(first.scale));
            const m1: f32 = dmin * @as(f32, @floatFromInt(first.minimum));
            const second = scale_min(@intCast(group * 2 + 1), scales);
            const d2: f32 = d * @as(f32, @floatFromInt(second.scale));
            const m2: f32 = dmin * @as(f32, @floatFromInt(second.minimum));

            const quant_group = quant_base + group * subblock_elements;
            const row_base = block_index * block_elements + group * 2 * subblock_elements;
            for (0..subblock_elements) |element| {
                const low: u4 = @truncate(blocks[quant_group + element]);
                out[row_base + element] = d1 * @as(f32, @floatFromInt(low)) - m1;
            }
            for (0..subblock_elements) |element| {
                const high: u4 = @truncate(blocks[quant_group + element] >> 4);
                out[row_base + subblock_elements + element] =
                    d2 * @as(f32, @floatFromInt(high)) - m2;
            }
        }
    }
}

/// Every element of one contiguous row of Q5_K blocks: the same 8 sub-blocks of 32 elements, with
/// the 4 low bits in `qs` and the 5th bit in `qh` -- one bit of `qh[l]` per sub-block, so the two
/// sub-blocks of a group take two adjacent bits of the same `qh` byte. `out` has `out.len`
/// elements and every one of them is written.
pub fn dequantize_q5_k(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * q5_k_block_bytes); // the price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * q5_k_block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const stored_dmin: u16 = std.mem.readInt(
            u16,
            blocks[base + half_bytes ..][0..half_bytes],
            .little,
        );
        const d: f32 = float.f16_to_f32(stored_d);
        const dmin: f32 = float.f16_to_f32(stored_dmin);
        const scales: *const [scale_min_bytes]u8 =
            blocks[base + 2 * half_bytes ..][0..scale_min_bytes];
        const qh_base = base + 2 * half_bytes + scale_min_bytes;
        const quant_base = qh_base + qh_bytes;

        for (0..groups_per_block) |group| {
            const first = scale_min(@intCast(group * 2), scales);
            const d1: f32 = d * @as(f32, @floatFromInt(first.scale));
            const m1: f32 = dmin * @as(f32, @floatFromInt(first.minimum));
            const second = scale_min(@intCast(group * 2 + 1), scales);
            const d2: f32 = d * @as(f32, @floatFromInt(second.scale));
            const m2: f32 = dmin * @as(f32, @floatFromInt(second.minimum));

            const quant_group = quant_base + group * subblock_elements;
            const row_base = block_index * block_elements + group * 2 * subblock_elements;
            // `qh` never advances: each group takes the next two bits of the same 32 bytes, which
            // is ggml's `u1 <<= 2; u2 <<= 2;`.
            const first_bit: u3 = @intCast(group * 2);
            const second_bit: u3 = @intCast(group * 2 + 1);
            for (0..subblock_elements) |element| {
                const extra: u8 = (blocks[qh_base + element] >> first_bit) & 1;
                const quant: u8 = (blocks[quant_group + element] & 0x0F) + (extra << 4);
                out[row_base + element] = d1 * @as(f32, @floatFromInt(quant)) - m1;
            }
            for (0..subblock_elements) |element| {
                const extra: u8 = (blocks[qh_base + element] >> second_bit) & 1;
                const quant: u8 = (blocks[quant_group + element] >> 4) + (extra << 4);
                out[row_base + subblock_elements + element] =
                    d2 * @as(f32, @floatFromInt(quant)) - m2;
            }
        }
    }
}

/// Every element of one contiguous row of Q6_K blocks: 16 scale groups of 16 elements, each with
/// its own signed 8-bit scale, and no min anywhere -- Q6_K stores `x = a * q`. The block is
/// `ggml-common.h:362`'s `block_q6_K` in its own field order: `ql` at bytes 0..127, the 4 low
/// bits of each element with two elements to a byte; `qh` at 128..191, the 2 high bits of each
/// element with four to a byte; the signed `scales` at 192..207; and the f16 `d` at 208..209. It
/// is read as the two 128-element halves of `dequantize_row_q6_K`'s `n` loop: the element at
/// `128 * half + 32 * quarter + position` takes its 4 low bits from
/// `ql[64 * half + 32 * (quarter % 2) + position]` and its 2 high bits from bits
/// `2 * quarter .. 2 * quarter + 1` of `qh[128 + 32 * half + position]`, so one `qh` byte splits
/// its four elements 32 places apart; its scale is `scales[8 * half + 2 * quarter +
/// position / 16]`, and the 16 elements that share a `quarter` and a `position / 16` are one
/// scale group: 16 consecutive elements of one half, and 4 quarters times 2 such groups times 2
/// halves is the block's 16 scales.
/// A code is read as `code - 32`, so both factors of the product are signed. `out` has
/// `out.len` elements and every one of them is written.
pub fn dequantize_q6_k(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * q6_k_block_bytes); // the price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * q6_k_block_bytes;
        const scales: *const [q6_scale_count]u8 =
            blocks[base + q6_ql_bytes + q6_qh_bytes ..][0..q6_scale_count];
        const d_offset = base + q6_ql_bytes + q6_qh_bytes + q6_scale_count;
        const stored_d: u16 = std.mem.readInt(u16, blocks[d_offset..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);

        for (0..q6_halves) |half| {
            const ql_base = base + half * q6_ql_half_bytes;
            const qh_base = base + q6_ql_bytes + half * q6_qh_half_bytes;
            const row_base = block_index * block_elements + half * q6_half_elements;

            for (0..q6_positions) |position| { // the `l` of the ggml loop, 0..31
                const first_byte = blocks[ql_base + position]; // ql[l]
                const second_byte = blocks[ql_base + q6_positions + position]; // ql[l + 32]
                const extra_bits = blocks[qh_base + position]; // qh[l], two bits per quant
                const group = position / q6_group_elements; // the `is` of the ggml loop
                for (0..q6_quants_per_position) |quarter| {
                    const scale_byte = scales[half * q6_scale_half_count + 2 * quarter + group];
                    const scale: i8 = @bitCast(scale_byte); // signed, unlike Q4_K's and Q5_K's
                    // ggml's own order: `d` times the scale first, then the quant. Every factor
                    // is exact in f32 and the f16 `d` carries at most 11 significant bits, so the
                    // product needs at most 11 + 7 + 6 = 24 of f32's 24 and never rounds.
                    const d_scaled: f32 = d * @as(f32, @floatFromInt(scale));
                    // `ql[l]` carries the quants of elements `l` and `l + 64`, `ql[l + 32]` those
                    // of `l + 32` and `l + 96`: the byte follows `quarter % 2`, not the nibble.
                    const quant_byte = if (quarter % 2 == 0) first_byte else second_byte;
                    const low: u4 = if (quarter < 2)
                        @truncate(quant_byte)
                    else
                        @truncate(quant_byte >> q6_low_bits);
                    const shift: u3 = @intCast(2 * quarter);
                    const pair: u6 = @truncate((extra_bits >> shift) & 0b11);
                    const code: u6 = (pair << q6_low_bits) | low; // 0..63
                    const quant: i8 = @as(i8, @intCast(code)) - q6_bias; // signed: -32..31
                    out[row_base + quarter * q6_positions + position] =
                        d_scaled * @as(f32, @floatFromInt(quant));
                }
            }
        }
    }
}

test "the 8 sub-block scale-and-min pairs come out of the 12 scale bytes as ggml packs them" {
    // Every one of the 12 bytes is different, and every one of the 16 answers is a different
    // combination of them: bytes 0..3 give sub-blocks 0..3 their scale and sub-blocks 4..7 the
    // top 2 bits of theirs, bytes 4..7 the same twice over for the mins, and bytes 8..11 the two
    // nibbles of sub-blocks 4..7 -- low nibble scale, high nibble min. These byte numbers count
    // from the start of the 12-byte scale section, 4 bytes into a Q4_K or Q5_K block.
    const packed_scales = [12]u8{
        0xC1, 0x82, 0x43, 0x04, 0xC5, 0x86, 0x47, 0x08, 0x21, 0x52, 0x83, 0xE4,
    };
    const want_scale = [8]u8{ 1, 2, 3, 4, 49, 34, 19, 4 };
    const want_minimum = [8]u8{ 5, 6, 7, 8, 50, 37, 24, 14 };
    comptime {
        assert(packed_scales.len == scale_min_bytes); // the whole scale section, no byte left out
        // No byte repeats: a wrong byte offset in `scale_min` reads a different value here.
        for (0..packed_scales.len) |first| {
            for (first + 1..packed_scales.len) |second| {
                assert(packed_scales[first] != packed_scales[second]);
            }
        }
    }
    for (want_scale, want_minimum, 0..) |scale, minimum, sub| {
        const got = scale_min(@intCast(sub), &packed_scales);
        try std.testing.expectEqual(scale, got.scale);
        try std.testing.expectEqual(minimum, got.minimum);
    }
}

test "a scale and a min of 0, and of 63, unpack to themselves in all 8 sub-blocks" {
    // The two ends of the 6-bit range, in every position: all zero bytes and all one bits. The
    // low half reads them through a mask, the high half through two nibbles and two shifted
    // bytes, so 63 says no mask is missing and 0 says no bit is added.
    const no_bits = @as([12]u8, @splat(0));
    const all_bits = @as([12]u8, @splat(0xFF));
    for (0..2 * groups_per_block) |sub| {
        const low = scale_min(@intCast(sub), &no_bits);
        try std.testing.expectEqual(@as(u8, 0), low.scale);
        try std.testing.expectEqual(@as(u8, 0), low.minimum);
        const high = scale_min(@intCast(sub), &all_bits);
        try std.testing.expectEqual(@as(u8, 0x3F), high.scale); // the widest 6-bit code
        try std.testing.expectEqual(@as(u8, 0x3F), high.minimum);
    }
}

test "each Q4_K sub-block's scale and min cover its own 32 elements" {
    // One block, d and dmin both f16 1.0. The eight sub-blocks are scaled 1 to 8 and min-free,
    // the first four in the low 6 bits of scale bytes 0..3 and the other four in the low
    // nibbles of scale bytes 8..11, and every quant nibble is 1 -- so each element is its
    // sub-block's scale. The scale section is a slice of the block below, so a byte number in
    // this comment and a byte number in the code are the same one.
    var blocks: [q4_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // d = 1.0
    blocks[2] = 0x00;
    blocks[3] = 0x3C; // dmin = 1.0
    const scales = blocks[2 * half_bytes ..][0..scale_min_bytes];
    scales[0] = 1;
    scales[1] = 2;
    scales[2] = 3;
    scales[3] = 4;
    scales[8] = 5;
    scales[9] = 6;
    scales[10] = 7;
    scales[11] = 8;
    for (2 * half_bytes + scale_min_bytes..blocks.len) |i| blocks[i] = 0x11;

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q4_k(&blocks, &values);

    // 1.0 through 8.0, one value per sub-block, and the same value across all 32 of its elements:
    // a scale read for the wrong sub-block, or a sub-block covering the wrong 32 elements, lands
    // on a neighbour's pattern. Every element is compared, so none of them may stay unwritten.
    const made = [_]u32{
        0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000,
        0x40A0_0000, 0x40C0_0000, 0x40E0_0000, 0x4100_0000,
    };
    for (made, 0..) |want, sub| {
        for (0..subblock_elements) |element| {
            const got: u32 = @bitCast(values[sub * subblock_elements + element]);
            try std.testing.expectEqual(want, got);
        }
    }
}

test "a Q4_K byte's low nibble is the element 32 places before its high nibble" {
    // Scale 1 and min 0 in all 8 sub-blocks -- 1 in the low 6 bits of scale bytes 0..3 and again
    // in the low nibble of scale bytes 8..11, the two encodings of the same value -- and d and
    // dmin 1.0, so each element is exactly the 4-bit quant it was made of.
    var blocks: [q4_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // d = 1.0
    blocks[2] = 0x00;
    blocks[3] = 0x3C; // dmin = 1.0
    const scales = blocks[2 * half_bytes ..][0..scale_min_bytes];
    for ([_]u32{ 0, 1, 2, 3, 8, 9, 10, 11 }) |i| scales[i] = 1;
    blocks[16] = 0x21; // group 0, quant byte 0: elements 0 and 32
    blocks[17] = 0x03; // group 0, quant byte 1: elements 1 and 33
    blocks[47] = 0xF0; // group 0's last quant byte: elements 31 and 63
    blocks[48] = 0x0F; // group 1's first: elements 64 and 96, 32 bytes further into qs
    blocks[112] = 0x12; // group 3's first: elements 192 and 224

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q4_k(&blocks, &values);

    const places = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x3F80_0000 }, // 1.0, the low nibble of byte 16
        .{ .at = 32, .bits = 0x4000_0000 }, // 2.0, its high nibble
        .{ .at = 1, .bits = 0x4040_0000 }, // 3.0
        .{ .at = 33, .bits = 0x0000_0000 }, // 0.0: a nibble of zero, not an unwritten element
        .{ .at = 31, .bits = 0x0000_0000 },
        .{ .at = 63, .bits = 0x4170_0000 }, // 15.0, the widest 4-bit quant
        .{ .at = 64, .bits = 0x4170_0000 }, // 15.0 again, one 32-byte group further in
        .{ .at = 96, .bits = 0x0000_0000 },
        .{ .at = 223, .bits = 0x0000_0000 }, // 0.0: group 3's own last quant byte is zero
        .{ .at = 192, .bits = 0x4000_0000 }, // 2.0, group 3
        .{ .at = 224, .bits = 0x3F80_0000 }, // 1.0
        .{ .at = 255, .bits = 0x0000_0000 }, // the row's last element
    };
    for (places) |place| {
        const got: u32 = @bitCast(values[place.at]);
        try std.testing.expectEqual(place.bits, got);
    }
}

test "a Q4_K element is d1 * q - m1, with d1 = d * sc and m1 = dmin * m" {
    // d is f16 0.5 and dmin f16 0.25; all 8 sub-blocks carry sc 5 (the low 6 bits of scale bytes
    // 0..3, and the low nibble of scale bytes 8..11 with the top 2 bits of scale bytes 0..3
    // zero) and m 3 (the low 6 bits of scale bytes 4..7, and their high nibbles). Every
    // quant nibble is 15, so every element is (0.5 * 5) * 15 - (0.25 * 3) = 37.5 - 0.75 =
    // 36.75. Reassociating gives other numbers: d1 * (q - m1) is 35.625, a min that never
    // met dmin is 34.5, and (d1 - m1) * q is 26.25.
    var blocks: [q4_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x38; // d = 0.5
    blocks[2] = 0x00;
    blocks[3] = 0x34; // dmin = 0.25
    const scales = blocks[2 * half_bytes ..][0..scale_min_bytes];
    for ([_]u32{ 0, 1, 2, 3 }) |i| scales[i] = 5;
    for ([_]u32{ 4, 5, 6, 7 }) |i| scales[i] = 3;
    for ([_]u32{ 8, 9, 10, 11 }) |i| scales[i] = 0x35; // 5 in the low nibble, 3 in the high
    for (2 * half_bytes + scale_min_bytes..blocks.len) |i| blocks[i] = 0xFF;

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q4_k(&blocks, &values);
    for (values) |value| {
        try std.testing.expectEqual(@as(u32, 0x4213_0000), @as(u32, @bitCast(value)));
    }
}

test "every Q4_K block of a row uses its own d, dmin and scales, 144 bytes apart" {
    // Block 0: scale 1, no min, d and dmin 1.0, one quant at its first quant byte (byte 16) and
    // one at its last (byte 143, whose high nibble is the row's element 255). Block 1 starts at
    // byte 144 with d 2.0, dmin 0.5, sc 2 and m 1 in all 8 sub-blocks, and with its own first
    // quant byte at 160: its element 256 is (2.0 * 2) * 15 - (0.5 * 1) = 59.5.
    var blocks: [2 * q4_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // d = 1.0
    blocks[2] = 0x00;
    blocks[3] = 0x3C; // dmin = 1.0
    for ([_]u32{ 4, 5, 6, 7, 12, 13, 14, 15 }) |i| blocks[i] = 1;
    blocks[16] = 0x01;
    blocks[143] = 0xF0;
    blocks[q4_k_block_bytes] = 0x00;
    blocks[q4_k_block_bytes + 1] = 0x40; // d = 2.0
    blocks[q4_k_block_bytes + 2] = 0x00;
    blocks[q4_k_block_bytes + 3] = 0x38; // dmin = 0.5
    for ([_]u32{ 148, 149, 150, 151 }) |i| blocks[i] = 2;
    for ([_]u32{ 152, 153, 154, 155 }) |i| blocks[i] = 1;
    for ([_]u32{ 156, 157, 158, 159 }) |i| blocks[i] = 0x12; // 2 in the low nibble, 1 in the high
    blocks[160] = 0x0F;

    var values: [2 * block_elements]f32 = @splat(unwritten);
    dequantize_q4_k(&blocks, &values);

    const places = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x3F80_0000 }, // 1.0, block 0
        .{ .at = 32, .bits = 0x0000_0000 },
        .{ .at = 223, .bits = 0x0000_0000 }, // block 0's last quant byte, low nibble
        .{ .at = 255, .bits = 0x4170_0000 }, // 15.0, its high nibble
        .{ .at = 256, .bits = 0x426E_0000 }, // 59.5, block 1's first element
        .{ .at = 288, .bits = 0xBF00_0000 }, // -0.5: block 1's min with a zero quant
        .{ .at = 511, .bits = 0xBF00_0000 }, // -0.5, the row's last element
    };
    for (places) |place| {
        const got: u32 = @bitCast(values[place.at]);
        try std.testing.expectEqual(place.bits, got);
    }
}

test "a Q5_K element's 5th bit is one bit of qh, and qh does not follow qs along the block" {
    // Scale 1 and min 0 in all 8 sub-blocks and d and dmin 1.0, so each element is its 5-bit
    // quant. Each of the four groups holds 0x01 in the low nibble of its first qs byte (48, 80,
    // 112 and 144) and in the low nibble of its second (49, 81, 113, 145): the bytes are the same
    // in every group, so only qh can make the answers differ. qh[0] (byte 16) is 0xFF, one bit
    // for each group's element 0, and qh[1] (byte 17) is 0x30, whose bits 4 and 5 are the two
    // bits group 2 takes from that byte -- so only group 2 lifts the pair it reads there.
    var blocks: [q5_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // d = 1.0
    blocks[2] = 0x00;
    blocks[3] = 0x3C; // dmin = 1.0
    for ([_]u32{ 4, 5, 6, 7, 12, 13, 14, 15 }) |i| blocks[i] = 1;
    blocks[16] = 0xFF;
    blocks[17] = 0x30;
    for ([_]u32{ 48, 49, 80, 81, 112, 113, 144, 145 }) |i| blocks[i] = 0x01;

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q5_k(&blocks, &values);

    // 17.0 is 1 plus the 16 the 5th bit is worth, and 16.0 is 0 plus it: which sub-block a bit of
    // qh[l] belongs to shows in which of the two elements 32 apart it lands.
    const places = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x4188_0000 }, // 17.0, qh[0] bit 0
        .{ .at = 32, .bits = 0x4180_0000 }, // 16.0, qh[0] bit 1
        .{ .at = 64, .bits = 0x4188_0000 }, // 17.0, qh[0] bit 2, 32 bytes into qs
        .{ .at = 96, .bits = 0x4180_0000 }, // 16.0, bit 3
        .{ .at = 128, .bits = 0x4188_0000 }, // 17.0, bit 4
        .{ .at = 160, .bits = 0x4180_0000 }, // 16.0, bit 5
        .{ .at = 192, .bits = 0x4188_0000 }, // 17.0, bit 6
        .{ .at = 224, .bits = 0x4180_0000 }, // 16.0, bit 7
        .{ .at = 1, .bits = 0x3F80_0000 }, // 1.0: qh[1] bit 0 is clear
        .{ .at = 33, .bits = 0x0000_0000 },
        .{ .at = 65, .bits = 0x3F80_0000 }, // 1.0: bit 2 is clear too
        .{ .at = 129, .bits = 0x4188_0000 }, // 17.0: bit 4 is set
        .{ .at = 161, .bits = 0x4180_0000 }, // 16.0: bit 5 is set
        .{ .at = 193, .bits = 0x3F80_0000 }, // 1.0: bit 6 is clear
        .{ .at = 2, .bits = 0x0000_0000 }, // qh[2] is zero, and so is every qs byte here
        .{ .at = 255, .bits = 0x0000_0000 },
    };
    for (places) |place| {
        const got: u32 = @bitCast(values[place.at]);
        try std.testing.expectEqual(place.bits, got);
    }
}

test "a Q5_K element is d1 * q - m1, and q's 5th bit is worth 16 of q" {
    // The same scales and d as the Q4_K case above, and a quant byte of 0xFF in every position of
    // qs, so the only difference between two neighbouring elements is its qh bit: with the bit,
    // the quant is 31 and the element is (0.5 * 5) * 31 - (0.25 * 3) = 76.75, without it 15 gives
    // 36.75. A 5th bit added after the multiply by d1, rather than to the quant before it,
    // would give 37.5 + 16 - 0.75 = 52.75 at element 0 instead of 76.75.
    var blocks: [q5_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x38; // d = 0.5
    blocks[2] = 0x00;
    blocks[3] = 0x34; // dmin = 0.25
    for ([_]u32{ 4, 5, 6, 7 }) |i| blocks[i] = 5;
    for ([_]u32{ 8, 9, 10, 11 }) |i| blocks[i] = 3;
    for ([_]u32{ 12, 13, 14, 15 }) |i| blocks[i] = 0x35;
    for (2 * half_bytes + scale_min_bytes + qh_bytes..blocks.len) |i| blocks[i] = 0xFF; // qs
    blocks[16] = 0xFF; // qh[0]: the 5th bit of element 0 and of element 32
    blocks[18] = 0x00; // qh[2]: element 2 and element 34 have none

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q5_k(&blocks, &values);

    const places = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x4299_8000 }, // 76.75
        .{ .at = 32, .bits = 0x4299_8000 }, // 76.75, the high nibble of the same qs byte
        .{ .at = 1, .bits = 0x4213_0000 }, // 36.75, qh[1] is zero
        .{ .at = 34, .bits = 0x4213_0000 }, // 36.75
        .{ .at = 255, .bits = 0x4213_0000 }, // qh[31] is zero
    };
    for (places) |place| {
        const got: u32 = @bitCast(values[place.at]);
        try std.testing.expectEqual(place.bits, got);
    }
}

test "every Q5_K block of a row uses its own d, dmin and scales, 176 bytes apart" {
    // Block 0: scale 1, no min, d and dmin 1.0, qh[0] = 0x01 (the 5th bit of element 0 only) and
    // a low nibble 1 in its first qs byte (48); its last qs byte, 175, has a low nibble 15, which
    // is element 223. Block 1 starts at byte 176 with d 2.0, dmin 0.5, sc 2 and m 1 everywhere,
    // qh[0] = 0xFF and a 0x01 in its first qs byte (224): its element 256 is 4.0 * 17 - 0.5 =
    // 67.5, and its element 320, one group further in, reads the same qh byte as 256 did.
    var blocks: [2 * q5_k_block_bytes]u8 = @splat(0);
    blocks[0] = 0x00;
    blocks[1] = 0x3C; // d = 1.0
    blocks[2] = 0x00;
    blocks[3] = 0x3C; // dmin = 1.0
    for ([_]u32{ 4, 5, 6, 7, 12, 13, 14, 15 }) |i| blocks[i] = 1;
    blocks[16] = 0x01;
    blocks[48] = 0x01;
    blocks[175] = 0x0F;
    blocks[q5_k_block_bytes] = 0x00;
    blocks[q5_k_block_bytes + 1] = 0x40; // d = 2.0
    blocks[q5_k_block_bytes + 2] = 0x00;
    blocks[q5_k_block_bytes + 3] = 0x38; // dmin = 0.5
    for ([_]u32{ 180, 181, 182, 183 }) |i| blocks[i] = 2;
    for ([_]u32{ 184, 185, 186, 187 }) |i| blocks[i] = 1;
    for ([_]u32{ 188, 189, 190, 191 }) |i| blocks[i] = 0x12;
    blocks[192] = 0xFF; // qh[0] of block 1
    blocks[224] = 0x01; // qs of block 1, group 0

    var values: [2 * block_elements]f32 = @splat(unwritten);
    dequantize_q5_k(&blocks, &values);

    const places = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x4188_0000 }, // 17.0
        .{ .at = 32, .bits = 0x0000_0000 }, // qh[0] bit 1 is clear
        .{ .at = 64, .bits = 0x0000_0000 }, // 0.0: qs byte 80 is zero, qh[0] bit 2 is clear
        .{ .at = 223, .bits = 0x4170_0000 }, // 15.0, block 0's last qs byte, low nibble
        .{ .at = 255, .bits = 0x0000_0000 }, // its high nibble
        .{ .at = 256, .bits = 0x4287_0000 }, // 67.5, block 1
        .{ .at = 288, .bits = 0x427E_0000 }, // 63.5, the 16 of qh with a nibble of zero
        .{ .at = 320, .bits = 0x427E_0000 }, // 63.5, group 1 reading qh[0] still
        .{ .at = 511, .bits = 0xBF00_0000 }, // -0.5, block 1's min on a zero quant
    };
    for (places) |place| {
        const got: u32 = @bitCast(values[place.at]);
        try std.testing.expectEqual(place.bits, got);
    }
}

test "a Q6_K element's value names its own index: 256 different products of scale and quant" {
    // One block with `d` at f16 1.0, 16 group scales that are distinct odd primes of at least 43,
    // and 16 quants that are +/- a power of two times 1 or 3. A product factors back into exactly
    // one scale (its odd prime part) and one quant (what is left of it), because 3 times the
    // smallest scale here, 129, is past any int8 scale: no two of the 256 products are equal,
    // which the `distinct` count below checks rather than argues. Element `16 * group + offset`
    // decodes to `scales[group] * quants[(offset + group) % 16]`, a number no other element of
    // this block has: a mixed-up index does not just change a value, it puts a value that belongs
    // somewhere else here.
    const scales = [16]i8{ 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109 };
    const quants = [16]i8{ 1, -2, 4, -8, 16, -3, 6, -12, -1, 2, -4, 8, -16, 3, -6, 12 };
    comptime {
        assert(scales.len == q6_scale_count);
        assert(quants.len == q6_group_elements);
        for (quants) |quant| assert(quant + q6_bias <= 63); // every code fits 6 bits
        for (scales, 0..) |scale, first| {
            assert(scale >= 43); // and odd, so a product's odd part names its scale
            assert(scale % 2 == 1);
            for (scales[first + 1 ..]) |other| assert(other != scale);
        }
    }

    // `seen` is indexed by the product itself, so `distinct` counts the different products.
    var seen: [4096]bool = @splat(false);
    var distinct: u32 = 0;
    for (0..block_elements) |element| {
        const group = element / q6_group_elements;
        const product: i32 = @as(i32, scales[group]) *
            @as(i32, quants[(element % q6_group_elements + group) % q6_group_elements]);
        assert(product > -2048 and product < 2048); // inside the window `seen` covers
        if (!seen[@intCast(product + 2048)]) {
            seen[@intCast(product + 2048)] = true;
            distinct += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, block_elements), distinct);

    var blocks: [q6_k_block_bytes]u8 = @splat(0);
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count] = 0x00;
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count + 1] = 0x3C; // d = f16 1.0
    for (scales, 0..) |scale, group| {
        blocks[q6_ql_bytes + q6_qh_bytes + group] = @bitCast(scale);
    }
    // The bytes are written from the element's own index, by the layout the row function reads:
    // the 4 low bits of its code go into `ql[64 * half + 32 * (quarter % 2) + position]`, in the
    // low nibble for quarters 0 and 1 and in the high nibble for quarters 2 and 3; the code's 2
    // high bits go into bits `2 * quarter` of `qh[128 + 32 * half + position]`.
    for (0..block_elements) |element| {
        const half = element / q6_half_elements;
        const group = element / q6_group_elements;
        const quarter = (element % q6_half_elements) / q6_positions;
        const position = element % q6_positions;
        const shift: u3 = @intCast(2 * quarter);
        const code: u8 = @intCast(quants[(element % q6_group_elements + group) % quants.len] +
            q6_bias);
        const quant_byte = q6_ql_half_bytes * half + (quarter % 2) * q6_positions + position;
        if (quarter < 2) {
            blocks[quant_byte] |= code & 0x0F; // the code's 4 low bits, low nibble
        } else {
            blocks[quant_byte] |= (code & 0x0F) << q6_low_bits; // the same 4 bits, high nibble
        }
        const extra_byte = q6_ql_bytes + q6_qh_half_bytes * half + position;
        blocks[extra_byte] |= (code >> q6_low_bits) << shift;
    }

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q6_k(&blocks, &values);
    for (0..block_elements) |element| {
        const group = element / q6_group_elements;
        const product: i32 = @as(i32, scales[group]) *
            @as(i32, quants[(element % q6_group_elements + group) % quants.len]);
        // `d` is 1.0, so the value is that integer exactly: `1.0 * scale` is the scale, and the
        // product of two int8 values needs at most 15 of f32's 24 bits.
        const want: u32 = @bitCast(@as(f32, @floatFromInt(product)));
        try std.testing.expectEqual(want, @as(u32, @bitCast(values[element])));
    }
}

test "a Q6_K block's two halves, four element groups and 16 scales stay in their own bytes" {
    // Every scale is 1 and every quant code is 0, so every element starts at 1.0 * 1 * (0 - 32) =
    // -32.0 and each marker below is one byte that moves exactly the elements that read it. The
    // markers sit where the strides of `dequantize_row_q6_K`'s two rounds put them: 64 bytes of
    // `ql` and 32 bytes of `qh` between the two halves, 8 scales between them, and 32 elements
    // between the four element groups that one `qh` byte and one `ql` byte serve.
    var blocks: [q6_k_block_bytes]u8 = @splat(0);
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count] = 0x00;
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count + 1] = 0x3C; // d = f16 1.0
    for (0..q6_scale_count) |group| blocks[q6_ql_bytes + q6_qh_bytes + group] = 1;
    // One `qh` byte's four pairs belong to one position and four element groups: bits 0-1 of
    // `qh[l]` are element `l`, bits 2-3 element `l + 32`, bits 4-5 element `l + 64`, bits 6-7
    // element `l + 96`. So 0x03 at `qh[0]` lifts element 0 to 16.0 and leaves 32, 64 and 96 at
    // -32.0; 0x0C at `qh[1]` lifts 33 and not 1, 65 or 97; 0x30 at `qh[2]` lifts 66; 0xC0 at
    // `qh[3]` lifts 99.
    const marks = [_]struct { at: u16, value: u8 }{
        .{ .at = 128, .value = 0x03 }, // qh[0] of the first half
        .{ .at = 129, .value = 0x0C },
        .{ .at = 130, .value = 0x30 },
        .{ .at = 131, .value = 0xC0 },
        .{ .at = 160, .value = 0x30 }, // qh[0] of the second half, 32 `qh` bytes later
        .{ .at = 161, .value = 0xC0 },
        .{ .at = 191, .value = 0x33 }, // qh[31] of the second half, the section's last byte
        .{ .at = 7, .value = 0x5A }, // ql[7] of the first half
        .{ .at = 71, .value = 0x55 }, // ql[7] of the second half, 64 `ql` bytes later
        .{ .at = 205, .value = 3 }, // scales[13], the scale of elements 208..223
    };
    comptime {
        assert(marks.len == 10);
        for (marks, 0..) |mark, first| {
            assert(mark.at < q6_ql_bytes + q6_qh_bytes + q6_scale_count); // never one of the `d`
            for (marks[first + 1 ..]) |other| assert(other.at != mark.at); // one claim per byte
        }
    }
    for (marks) |mark| blocks[mark.at] = mark.value;
    // The same shapes 32 bytes into `qh`, in the second half: 0x30 at its `qh[0]` lifts element
    // 192 while element 128, another quarter of that same byte, stays at -32.0 -- an
    // implementation that read the first half's `qh[0]` here would find 0x03 and lift it to 16.0
    // -- and 0x33 at its last byte, `qh[31]`, lifts element 159 (bits 0-1) and 223 (bits 4-5) but
    // not 191 (bits 2-3) or 255 (bits 6-7).
    // `ql[7]` carries element 7 in its low nibble (10, so -22.0) and element 71 in its high one
    // (5, so -27.0). The same `l` in the second half sits 64 bytes later and carries 5 in both
    // nibbles, so elements 135 and 199 are both -27.0: an implementation that left out the half's
    // 64-byte stride would read 0x5A there and make element 135 -22.0.
    // Scale group 13 covers elements 208..223, all of them in the second half, 13 bytes into the
    // scale section: only that half's own 8-byte stride reaches it. Element 207 belongs to group
    // 12 and element 224 to group 14, and both stay at -32.0.

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q6_k(&blocks, &values);

    const want = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x41800000 }, //   16.0, bits 0-1 of the first half's `qh[0]`
        .{ .at = 1, .bits = 0xC2000000 }, //  -32.0, another position, another `qh` byte
        .{ .at = 7, .bits = 0xC1B00000 }, //  -22.0, low nibble 10 of `ql[7]`
        .{ .at = 32, .bits = 0xC2000000 }, // -32.0, bits 2-3 of `qh[0]` are 0b00
        .{ .at = 33, .bits = 0x41800000 }, //   16.0, bits 2-3 of `qh[1]`
        .{ .at = 64, .bits = 0xC2000000 }, // -32.0, bits 4-5 of `qh[0]` are 0b00
        .{ .at = 66, .bits = 0x41800000 }, //   16.0, bits 4-5 of `qh[2]`
        .{ .at = 71, .bits = 0xC1D80000 }, //  -27.0, high nibble 5 of `ql[7]`
        .{ .at = 99, .bits = 0x41800000 }, //   16.0, bits 6-7 of `qh[3]`
        .{ .at = 101, .bits = 0xC2000000 }, // -32.0, bits 6-7 of `qh[5]` are 0b00
        .{ .at = 128, .bits = 0xC2000000 }, // -32.0, the second half reads `qh[32]`, not `qh[0]`
        .{ .at = 135, .bits = 0xC1D80000 }, // -27.0, low nibble 5 of `ql[71]`
        .{ .at = 159, .bits = 0x41800000 }, //   16.0, bits 0-1 of `qh[63]`
        .{ .at = 160, .bits = 0xC2000000 }, // -32.0, bits 0-1 of `qh[32]` are 0b00
        .{ .at = 192, .bits = 0x41800000 }, //   16.0, bits 4-5 of `qh[32]`
        .{ .at = 199, .bits = 0xC1D80000 }, // -27.0, high nibble 5 of `ql[71]`
        .{ .at = 207, .bits = 0xC2000000 }, // -32.0, scale group 12
        .{ .at = 208, .bits = 0xC2C00000 }, // -96.0, scale 3 of group 13 on a quant of -32
        .{ .at = 223, .bits = 0x42400000 }, //   48.0, that same scale 3 on a quant of 16
        .{ .at = 224, .bits = 0xC2000000 }, // -32.0, scale group 14
        .{ .at = 225, .bits = 0x41800000 }, //   16.0, bits 6-7 of `qh[33]`
        .{ .at = 255, .bits = 0xC2000000 }, // -32.0, bits 6-7 of `qh[63]` are 0b00
    };
    comptime {
        assert(want.len == 22);
        for (want, 0..) |one, first| {
            assert(one.at < block_elements);
            for (want[first + 1 ..]) |other| assert(other.at != one.at); // one element per row
        }
    }
    for (want) |one| {
        try std.testing.expectEqual(one.bits, @as(u32, @bitCast(values[one.at])));
    }
}

test "a Q6_K scale is signed and its quant code carries a bias of 32" {
    // `d` is f16 2.0, every scale is 0xFD = -3, and every quant code is 0b111111 = 63, so every
    // element is 2.0 * (-3) * 31 = -186.0. Reading the scale byte as unsigned would make that
    // 2.0 * 253 * 31 = 15686.0, and reading the code without its bias 2.0 * (-3) * 63 = -378.0.
    var blocks: [q6_k_block_bytes]u8 = undefined;
    @memset(blocks[0..(q6_ql_bytes + q6_qh_bytes)], 0xFF); // every 6-bit code is 63
    @memset(blocks[(q6_ql_bytes + q6_qh_bytes)..][0..q6_scale_count], 0xFD); // every scale is -3
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count] = 0x00;
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count + 1] = 0x40; // d = f16 2.0
    // One `qh` byte whose four pairs are 0b00, 0b01, 0b11 and 0b11, over the two `ql` bytes whose
    // nibbles are all 0b1111: the four codes of position 0 are then 15, 31, 63 and 63, and their
    // elements 0, 32, 64 and 96 are 102.0, 6.0, -186.0 and -186.0. Element 1 reads `ql[1]` and
    // `qh[1]`, neither of which that byte touches, and so stays at -186.0.
    blocks[q6_ql_bytes] = 0xF4;
    // A code of exactly 32 is a quant of 0: element 3 decodes to 2.0 * (-3) * 0, the negative
    // zero 0x80000000, which no unwritten slot of the output buffer is. The two nibbles of that
    // same byte `ql[3]` are element 3's -- the low one, now 0 -- and element 67's -- the high
    // one, still 0xF -- and element 35 reads the low nibble of `ql[35]`, untouched at 0xFF, so
    // elements 67 and 35 are both -186.
    blocks[3] = 0xF0;
    blocks[q6_ql_bytes + 3] = 0xFE;
    // Scale group 9, elements 144..159, is 0x80 = -128: those elements are 2.0 * (-128) * 31 =
    // -7936.0, while element 143 of group 8 and element 160 of group 10 stay at -186.0.
    blocks[q6_ql_bytes + q6_qh_bytes + 9] = 0x80;

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q6_k(&blocks, &values);

    const want = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x42CC0000 }, //   102.0, code 15 against a scale of -3
        .{ .at = 1, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 3, .bits = 0x80000000 }, //   -0.0, the zero of a quant of 0 and a scale of -3
        .{ .at = 32, .bits = 0x40C00000 }, //     6.0, code 31
        .{ .at = 35, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 64, .bits = 0xC33A0000 }, //  -186.0, code 63
        .{ .at = 67, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 96, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 143, .bits = 0xC33A0000 }, // -186.0, scale group 8
        .{ .at = 144, .bits = 0xC5F80000 }, // -7936.0, scale group 9 is -128
        .{ .at = 159, .bits = 0xC5F80000 }, // -7936.0, the last element of that group
        .{ .at = 160, .bits = 0xC33A0000 }, // -186.0, scale group 10
    };
    comptime {
        assert(want.len == 12);
        for (want, 0..) |one, first| {
            assert(one.at < block_elements);
            for (want[first + 1 ..]) |other| assert(other.at != one.at); // one element per row
        }
    }
    for (want) |one| {
        try std.testing.expectEqual(one.bits, @as(u32, @bitCast(values[one.at])));
    }
}
