//! One row of K-quant weight blocks dotted with one row of Q8_K input blocks: ports of
//! `ggml_vec_dot_q4_K_q8_K_generic`, `ggml_vec_dot_q5_K_q8_K_generic` and
//! `ggml_vec_dot_q6_K_q8_K_generic` of `ggml/src/ggml-cpu/quants.c`, the bodies the plain names of
//! `ggml-cpu/arch-fallback.h` reach on the SSE2-only path the matvec goldens were built with.
//!
//! The arithmetic is not a dequantize and a dot. Each super-block's 256 products are added as
//! integers in eight lanes, one lane per element modulo eight, and a lane's sum is scaled once per
//! super-block: `sums[lane] += d * aux32[lane]`, with `d` the block's f16 delta times the input
//! block's f32 delta. Q4_K and Q5_K also carry a per-sub-block minimum, folded with the input
//! block's stored group sums as `sumf -= dmin * sumi`. So the dot of a row of blocks is not the
//! float sum of the dots of its blocks, and every float step here is ggml's, in ggml's order, with
//! no `@mulAdd` and nothing reassociated.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("../quant/float.zig");

/// Elements in one K-quant super-block, and in one Q8_K input block. `QK_K` of `ggml-common.h`.
const qk_k = 256;
/// Integer lanes a super-block's products are added in. `QK_K/32`.
const lanes = 8;
/// Sub-blocks of 32 elements in one Q4_K or Q5_K super-block. `QK_K/32`.
const sub_blocks = 8;
/// Groups of 16 elements in one Q6_K super-block, one signed scale each. `QK_K/16`.
const groups = 16;
/// Bytes in one Q4_K block, one Q5_K block, one Q6_K block and one Q8_K block. `sizeof` of the
/// three `block_q*_K` of `ggml-common.h`; `block_q8_K` is its f32 delta, 256 int8 quants and the
/// 16 sums of those quants taken 16 at a time, which is the relation asserted below.
const q4_k_block_bytes = 144;
const q5_k_block_bytes = 176;
const q6_k_block_bytes = 210;
const q8_k_block_bytes = 4 + qk_k + 2 * qk_k / groups;
/// Bytes of one stored f16: the delta of a K-quant block.
const half_bytes = 2;
/// Bytes holding the eight 6-bit scales and the eight 6-bit mins of a Q4_K or Q5_K block.
/// `K_SCALE_SIZE` of `ggml-common.h`.
const scale_min_bytes = 12;

/// Byte offsets inside the four block layouts, in the order `ggml-common.h` declares the struct
/// fields: a Q4_K and a Q5_K block open with their two deltas, carry the scale bytes next and their
/// quants last; Q6_K opens with its quants and ends with its delta; a Q8_K block opens with its f32
/// delta, and the sums of its 16-quant groups close it.
const q4_k_d_at = 0;
const q4_k_dmin_at = 2;
const q4_k_scales_at = 4;
const q4_k_qs_at = 16;
const q5_k_d_at = 0;
const q5_k_dmin_at = 2;
const q5_k_scales_at = 4;
const q5_k_qh_at = 16;
const q5_k_qs_at = 48;
const q6_k_ql_at = 0;
const q6_k_qh_at = 128;
const q6_k_scales_at = 192;
const q6_k_d_at = 208;
const q8_k_d_at = 0;
const q8_k_qs_at = 4;
const q8_k_bsums_at = 260;

comptime {
    assert(q4_k_block_bytes == tensor_type_module.block_bytes(.q4_k));
    assert(q5_k_block_bytes == tensor_type_module.block_bytes(.q5_k));
    assert(q6_k_block_bytes == tensor_type_module.block_bytes(.q6_k));
    assert(q8_k_block_bytes == 4 + 256 + 32); // sizeof(block_q8_K)
    // The four fields of a Q4_K block, in order and end to end: the same `static_assert` of
    // `ggml-common.h` read as the bytes each section starts at.
    assert(q4_k_dmin_at == q4_k_d_at + half_bytes);
    assert(q4_k_scales_at == q4_k_dmin_at + half_bytes);
    assert(q4_k_qs_at == q4_k_scales_at + scale_min_bytes);
    assert(q4_k_qs_at + qk_k / 2 == q4_k_block_bytes);
    // Q5_K is Q4_K's fields with 32 bytes of 5th bits between the scales and the quants.
    assert(q5_k_qh_at == q5_k_scales_at + scale_min_bytes);
    assert(q5_k_qs_at == q5_k_qh_at + qk_k / 8);
    assert(q5_k_qs_at + qk_k / 2 == q5_k_block_bytes);
    assert(q5_k_block_bytes == q4_k_block_bytes + qk_k / 8);
    // Q6_K ends with its delta where a Q4_K block starts with its two.
    assert(q6_k_qh_at == qk_k / 2 and q6_k_scales_at == q6_k_qh_at + qk_k / 4);
    assert(q6_k_d_at == q6_k_scales_at + groups);
    assert(q6_k_d_at + half_bytes == q6_k_block_bytes);
    assert(q8_k_bsums_at == q8_k_qs_at + qk_k);
    assert(q8_k_bsums_at + 2 * groups == q8_k_block_bytes);
}

/// One row of `q4_k` blocks against one row of Q8_K blocks, ggml's value.
pub fn dot_q4_k(row: []const u8, input: []const u8) f32 {
    assert(row.len % q4_k_block_bytes == 0); // a whole number of super-blocks
    const blocks = @divExact(row.len, q4_k_block_bytes);
    assert(input.len == blocks * q8_k_block_bytes); // one input block per super-block

    var sums: [lanes]f32 = @splat(0.0);
    var sumf: f32 = 0.0;
    for (0..blocks) |index| {
        const x = row[index * q4_k_block_bytes ..][0..q4_k_block_bytes];
        const y = input[index * q8_k_block_bytes ..][0..q8_k_block_bytes];
        assert(x.len == q4_k_block_bytes and y.len == q8_k_block_bytes); // one block of each
        const pair = scale_min(x[q4_k_scales_at..][0..scale_min_bytes]);
        const aux = accumulate(nibbles(x[q4_k_qs_at..][0 .. qk_k / 2]), quants(y), pair[0]);
        const delta = f32_at(y, q8_k_d_at);
        const d = float.f16_to_f32(half_at(x, q4_k_d_at)) * delta;
        for (0..lanes) |lane| sums[lane] += d * @as(f32, @floatFromInt(aux[lane]));
        const dmin = float.f16_to_f32(half_at(x, q4_k_dmin_at)) * delta;
        sumf -= dmin * @as(f32, @floatFromInt(min_sum(y, pair[1])));
    }
    for (0..lanes) |lane| sumf += sums[lane];
    return sumf;
}

/// One row of `q5_k` blocks against one row of Q8_K blocks, ggml's value. Its 5th bit comes from
/// `qh`, one byte holding the 5th bit of eight elements, taken bit by bit.
pub fn dot_q5_k(row: []const u8, input: []const u8) f32 {
    assert(row.len % q5_k_block_bytes == 0); // a whole number of super-blocks
    const blocks = @divExact(row.len, q5_k_block_bytes);
    assert(input.len == blocks * q8_k_block_bytes); // one input block per super-block

    var sums: [lanes]f32 = @splat(0.0);
    var sumf: f32 = 0.0;
    for (0..blocks) |index| {
        const x = row[index * q5_k_block_bytes ..][0..q5_k_block_bytes];
        const y = input[index * q8_k_block_bytes ..][0..q8_k_block_bytes];
        assert(x.len == q5_k_block_bytes and y.len == q8_k_block_bytes); // one block of each
        const pair = scale_min(x[q5_k_scales_at..][0..scale_min_bytes]);
        const aux = accumulate(
            nibbles_with_fifth_bit(x[q5_k_qs_at..][0 .. qk_k / 2], x[q5_k_qh_at..][0 .. qk_k / 8]),
            quants(y),
            pair[0],
        );
        const delta = f32_at(y, q8_k_d_at);
        const d = float.f16_to_f32(half_at(x, q5_k_d_at)) * delta;
        for (0..lanes) |lane| sums[lane] += d * @as(f32, @floatFromInt(aux[lane]));
        const dmin = float.f16_to_f32(half_at(x, q5_k_dmin_at)) * delta;
        sumf -= dmin * @as(f32, @floatFromInt(min_sum(y, pair[1])));
    }
    for (0..lanes) |lane| sumf += sums[lane];
    return sumf;
}

/// One row of `q6_k` blocks against one row of Q8_K blocks, ggml's value. Q6_K has no minimum: its
/// 16 scales are signed bytes and its 6-bit codes stand for `code - 32`.
pub fn dot_q6_k(row: []const u8, input: []const u8) f32 {
    assert(row.len % q6_k_block_bytes == 0); // a whole number of super-blocks
    const blocks = @divExact(row.len, q6_k_block_bytes);
    assert(input.len == blocks * q8_k_block_bytes); // one input block per super-block

    var sums: [lanes]f32 = @splat(0.0);
    var sumf: f32 = 0.0;
    for (0..blocks) |index| {
        const x = row[index * q6_k_block_bytes ..][0..q6_k_block_bytes];
        const y = input[index * q8_k_block_bytes ..][0..q8_k_block_bytes];
        assert(x.len == q6_k_block_bytes and y.len == q8_k_block_bytes); // one block of each
        const aux = accumulate_signed(
            six_bit_codes(x[q6_k_ql_at..][0 .. qk_k / 2], x[q6_k_qh_at..][0 .. qk_k / 4]),
            quants(y),
            scales_signed(x[q6_k_scales_at..][0..groups]),
        );
        const d = float.f16_to_f32(half_at(x, q6_k_d_at)) * f32_at(y, q8_k_d_at);
        for (0..lanes) |lane| sums[lane] += d * @as(f32, @floatFromInt(aux[lane]));
    }
    for (0..lanes) |lane| sumf += sums[lane];
    return sumf;
}

/// The 4-bit codes of one Q4_K block as ggml lays them out: the low nibbles of a 32-byte group,
/// then its high nibbles, so the codes of element `i` are not the codes of byte `i`.
fn nibbles(qs: *const [qk_k / 2]u8) [qk_k]i8 {
    var codes: [qk_k]i8 = undefined;
    for (0..qk_k / 64) |part| {
        for (0..32) |index| {
            codes[part * 64 + index] = @bitCast(qs[part * 32 + index] & 0x0F);
            codes[part * 64 + 32 + index] = @bitCast(qs[part * 32 + index] >> 4);
            // Each unpacked code is one nibble of the block, so it lands in the format's range.
            assert(codes[part * 64 + index] >= 0 and codes[part * 64 + index] <= 15);
            assert(codes[part * 64 + 32 + index] >= 0 and codes[part * 64 + 32 + index] <= 15);
        }
    }
    return codes;
}

/// The 5-bit codes of one Q5_K block: the same nibble split, with the 5th bit of each element read
/// from `qh`. C walks a `uint8_t` mask that it shifts left eight times; the shift count below is
/// that mask, which in Zig would wrap out of `u8` on the last step.
fn nibbles_with_fifth_bit(qs: *const [qk_k / 2]u8, qh: *const [qk_k / 8]u8) [qk_k]i8 {
    var codes: [qk_k]i8 = undefined;
    for (0..qk_k / 64) |part| {
        for (0..32) |index| {
            const low_bit: u8 = if ((qh[index] & (@as(u8, 1) << @intCast(part * 2))) != 0)
                16
            else
                0;
            const high_bit: u8 = if ((qh[index] & (@as(u8, 1) << @intCast(part * 2 + 1))) != 0)
                16
            else
                0;
            assert(low_bit == 0 or low_bit == 16); // one 5th bit, at the bit the format puts it
            codes[part * 64 + index] = @bitCast((qs[part * 32 + index] & 0x0F) | low_bit);
            codes[part * 64 + 32 + index] = @bitCast((qs[part * 32 + index] >> 4) | high_bit);
            // A nibble plus one bit from `qh` is a 5-bit code: a fifth bit read from another
            // position, or a nibble read without its mask, leaves that range.
            assert(codes[part * 64 + index] >= 0 and codes[part * 64 + index] <= 31);
            assert(codes[part * 64 + 32 + index] >= 0 and codes[part * 64 + 32 + index] <= 31);
        }
    }
    return codes;
}

/// The 6-bit codes of one Q6_K block: four of them per `qh` byte, and the code as stored lands in
/// `0..63`, from which the reference subtracts 32.
fn six_bit_codes(ql: *const [qk_k / 2]u8, qh: *const [qk_k / 4]u8) [qk_k]i8 {
    var codes: [qk_k]i8 = undefined;
    for (0..qk_k / 128) |part| {
        for (0..32) |index| {
            const low = ql[part * 64 + index];
            const high = ql[part * 64 + 32 + index];
            const flags = qh[part * 32 + index];
            codes[part * 128 + index] = @as(i8, @bitCast(
                (low & 0x0F) | (@as(u8, flags & 3) << 4),
            )) -% 32;
            codes[part * 128 + index + 32] = @as(i8, @bitCast(
                (high & 0x0F) | (@as(u8, (flags >> 2) & 3) << 4),
            )) -% 32;
            codes[part * 128 + index + 64] = @as(i8, @bitCast(
                (low >> 4) | (@as(u8, (flags >> 4) & 3) << 4),
            )) -% 32;
            codes[part * 128 + index + 96] = @as(i8, @bitCast(
                (high >> 4) | (@as(u8, (flags >> 6) & 3) << 4),
            )) -% 32;
            // Two packed 6-bit codes minus 32, so every code of the block is in the range the
            // reference's `int8_t` array holds.
            assert(codes[part * 128 + index] >= -32 and codes[part * 128 + index] <= 31);
            assert(codes[part * 128 + index + 96] >= -32 and codes[part * 128 + index + 96] <= 31);
        }
    }
    return codes;
}

/// The eight sub-block scales and eight sub-block mins of a Q4_K or Q5_K block, unpacked from the
/// twelve bytes that hold sixteen 6-bit fields: `get_scale_min_k4` of `ggml-quants.c`, the same
/// split the dot of `quants.c` reaches by shifting whole `uint32_t` words around.
fn scale_min(stored: *const [scale_min_bytes]u8) struct { [sub_blocks]u8, [sub_blocks]u8 } {
    var scales: [sub_blocks]u8 = undefined;
    var mins: [sub_blocks]u8 = undefined;
    for (0..sub_blocks) |index| {
        if (index < 4) {
            scales[index] = stored[index] & 0x3F;
            mins[index] = stored[index + 4] & 0x3F;
        } else {
            scales[index] = (stored[index + 4] & 0x0F) | ((stored[index - 4] >> 6) << 4);
            mins[index] = (stored[index + 4] >> 4) | ((stored[index] >> 6) << 4);
        }
        // Both halves of the range give 6-bit values: a field read without its mask leaves the
        // top two bits of the byte in, and the dot multiplies them.
        assert(scales[index] <= 63);
        assert(mins[index] <= 63);
    }
    return .{ scales, mins };
}

/// The 16 scales of a Q6_K block, read as the signed bytes the format stores.
fn scales_signed(stored: *const [groups]u8) [groups]i8 {
    var scales: [groups]i8 = undefined;
    for (0..groups) |index| scales[index] = @bitCast(stored[index]);
    return scales;
}

/// The 256 quants of one Q8_K block, signed as the format stores them.
fn quants(block: *const [q8_k_block_bytes]u8) [qk_k]i8 {
    var out: [qk_k]i8 = undefined;
    for (0..qk_k) |index| out[index] = @bitCast(block[q8_k_qs_at + index]);
    return out;
}

/// One super-block's products added in eight integer lanes, one scale per 32-element sub-block. The
/// lanes are exact: a product is at most `127 * 63`, a lane takes 32 of them scaled by at most 63,
/// which is 16.2 million. They are `i64` rather than C's `int32_t` because a lane keeps its total
/// from one super-block to the next: 66 super-blocks at that worst case pass `2^31`.
fn accumulate(codes: [qk_k]i8, q8: [qk_k]i8, scales: [sub_blocks]u8) [lanes]i64 {
    var aux: [lanes]i64 = @splat(0);
    for (0..sub_blocks) |sub| {
        const scale: i64 = scales[sub];
        assert(scale <= 63); // a sub-block scale, unpacked by `scale_min` from a 6-bit field
        for (0..32) |index| {
            const at = sub * 32 + index;
            aux[index % lanes] += scale * (@as(i64, q8[at]) * @as(i64, codes[at]));
        }
    }
    for (aux) |lane| assert(lane <= 16_078_752 and lane >= -16_078_752); // one super-block's total
    return aux;
}

/// The same sum for a Q6_K super-block: one signed scale per 16-element group, and 6-bit codes on
/// one side, so a product reaches `127 * 63` and a lane takes 32 of them scaled by at most 127.
fn accumulate_signed(codes: [qk_k]i8, q8: [qk_k]i8, scales: [groups]i8) [lanes]i64 {
    var aux: [lanes]i64 = @splat(0);
    for (0..groups) |group| {
        const scale: i64 = scales[group];
        assert(scale >= -128 and scale <= 127); // a Q6_K scale, stored as a signed byte
        assert(codes[group * 16] >= -32 and codes[group * 16] <= 31); // a 6-bit code, minus 32
        for (0..16) |index| {
            const at = group * 16 + index;
            aux[index % lanes] += scale * (@as(i64, q8[at]) * @as(i64, codes[at]));
        }
    }
    for (aux) |lane| assert(lane <= 32_503_808 and lane >= -32_503_808); // one super-block's total
    return aux;
}

/// The minimum term of a Q4_K or Q5_K super-block: the input block's stored sum of each 16 quants,
/// folded with the sub-block min that covers those 16 elements. The reference sums these in `int`,
/// and so does this: 16 groups of a sum under 2032 times a min under 64 is 2 million.
fn min_sum(block: *const [q8_k_block_bytes]u8, mins: [sub_blocks]u8) i32 {
    var sumi: i32 = 0;
    for (0..groups) |group| {
        const stored: i16 = std.mem.readInt(
            i16,
            block[q8_k_bsums_at + group * 2 ..][0..2],
            .little,
        );
        assert(mins[group / 2] <= 63); // a 6-bit min of `scale_min`
        assert(stored >= -2032 and stored <= 2032); // a stored sum of 16 quants of +/-127
        sumi += @as(i32, stored) * @as(i32, mins[group / 2]);
    }
    assert(sumi >= -2_048_256 and sumi <= 2_048_256); // the bound the reference's `int` holds
    return sumi;
}

/// One stored f16 of a block.
fn half_at(block: []const u8, at: u64) u16 {
    assert(at + half_bytes <= block.len); // Precondition: the half lies in the block
    return std.mem.readInt(u16, block[at..][0..half_bytes], .little);
}

/// One stored f32 of a block.
fn f32_at(block: []const u8, at: u64) f32 {
    assert(at + 4 <= block.len); // Precondition: the float lies in the block
    return @bitCast(std.mem.readInt(u32, block[at..][0..4], .little));
}

/// The type of a builder of `bytes`-sized fixture blocks, live or zero.
fn Blocks(comptime bytes: comptime_int) type {
    return fn (index: u32, live: bool) [bytes]u8;
}

/// Fixture byte, the rule the C probe that measured the expected values below generated with.
fn fixture_byte(index: u32, seed: u32) u8 {
    return @as(u8, @truncate(31 * index + seed));
}

/// A block's stored delta bits: the seed for that block plus 0x0100 per block index, the rule the
/// probe generated the expected values with.
fn delta_bits(seed: u32, index: u32) u16 {
    return @as(u16, @truncate(seed + 0x0100 * index)) & 0x7FFF;
}

/// One Q8_K input block: an f32 delta, 256 quants, and the sum of each 16 of those quants.
fn q8_k_block(index: u32, live: bool) [q8_k_block_bytes]u8 {
    var block: [q8_k_block_bytes]u8 = @splat(0); // a block of zero bytes scales every term to zero
    if (!live) return block;
    const stored_delta: u32 = 0x3DCF_AF31 + @as(u32, @intCast(index * 0x0010_0000));
    std.mem.writeInt(u32, block[q8_k_d_at..][0..4], stored_delta, .little);
    for (0..qk_k) |element| {
        block[q8_k_qs_at + element] = fixture_byte(@intCast(element), 5 + 13 * index);
    }
    for (0..groups) |group| {
        var sum: i16 = 0;
        for (0..16) |element| {
            sum += @as(i16, @as(i8, @bitCast(block[q8_k_qs_at + group * 16 + element])));
        }
        std.mem.writeInt(i16, block[q8_k_bsums_at + group * 2 ..][0..2], sum, .little);
    }
    // The fields the dot reads: a positive f32 delta, and quants that step by 31 through the block.
    assert(f32_at(&block, q8_k_d_at) > 0.0);
    assert(block[q8_k_qs_at + 1] -% block[q8_k_qs_at] == 31);
    return block;
}

/// One Q4_K block: 4-bit codes, twelve scale bytes and a delta and a min.
fn q4_k_block(index: u32, live: bool) [q4_k_block_bytes]u8 {
    var block: [q4_k_block_bytes]u8 = @splat(0);
    if (!live) return block;
    const seed = 11 + 37 * index;
    for (0..qk_k / 2) |element| block[q4_k_qs_at + element] = fixture_byte(@intCast(element), seed);
    for (0..scale_min_bytes) |element| {
        block[q4_k_scales_at + element] = fixture_byte(@intCast(element), seed + 7);
    }
    std.mem.writeInt(u16, block[q4_k_d_at..][0..2], delta_bits(0x2C00, index), .little);
    std.mem.writeInt(u16, block[q4_k_dmin_at..][0..2], delta_bits(0x1A00, index), .little);
    // Both stored halves are normal, positive f16s, and the codes step by 31 through the block.
    assert(half_at(&block, q4_k_d_at) & 0x7C00 != 0);
    assert(block[q4_k_qs_at + 1] -% block[q4_k_qs_at] == 31);
    return block;
}

/// One Q5_K block: 4-bit codes, the 5th-bit bytes, twelve scale bytes, a delta and a min.
fn q5_k_block(index: u32, live: bool) [q5_k_block_bytes]u8 {
    var block: [q5_k_block_bytes]u8 = @splat(0);
    if (!live) return block;
    const seed = 11 + 37 * index;
    for (0..qk_k / 2) |element| block[q5_k_qs_at + element] = fixture_byte(@intCast(element), seed);
    for (0..qk_k / 8) |element| {
        block[q5_k_qh_at + element] = fixture_byte(@intCast(element), seed + 173);
    }
    for (0..scale_min_bytes) |element| {
        block[q5_k_scales_at + element] = fixture_byte(@intCast(element), seed + 7);
    }
    std.mem.writeInt(u16, block[q5_k_d_at..][0..2], delta_bits(0x3400, index), .little);
    std.mem.writeInt(u16, block[q5_k_dmin_at..][0..2], delta_bits(0x1600, index), .little);
    // Both stored halves are normal, positive f16s, and the codes step by 31 through the block.
    assert(half_at(&block, q5_k_d_at) & 0x7C00 != 0);
    assert(block[q5_k_qs_at + 1] -% block[q5_k_qs_at] == 31);
    return block;
}

/// One Q6_K block: 6-bit codes split over two arrays, sixteen signed scales and one delta.
fn q6_k_block(index: u32, live: bool) [q6_k_block_bytes]u8 {
    var block: [q6_k_block_bytes]u8 = @splat(0);
    if (!live) return block;
    const seed = 11 + 37 * index;
    for (0..qk_k / 2) |element| block[q6_k_ql_at + element] = fixture_byte(@intCast(element), seed);
    for (0..qk_k / 4) |element| {
        block[q6_k_qh_at + element] = fixture_byte(@intCast(element), seed + 91);
    }
    for (0..groups) |element| {
        block[q6_k_scales_at + element] = fixture_byte(@intCast(element), seed + 200);
    }
    std.mem.writeInt(u16, block[q6_k_d_at..][0..2], delta_bits(0x3900, index), .little);
    // The stored half is a normal, positive f16, and the low codes step by 31 through the block.
    assert(half_at(&block, q6_k_d_at) & 0x7C00 != 0);
    assert(block[q6_k_ql_at + 1] -% block[q6_k_ql_at] == 31);
    return block;
}

/// A Q5_K fixture block with its 5th-bit bytes zeroed: the same 4-bit codes, a different value.
fn q5_k_dead_fifth(index: u32, live: bool) [q5_k_block_bytes]u8 {
    var block = q5_k_block(index, live);
    @memset(block[q5_k_qh_at .. q5_k_qh_at + qk_k / 8], 0);
    return block;
}

/// A row of the fixture blocks made by `make`, all of them live.
fn row_of(
    comptime bytes: comptime_int,
    comptime blocks: comptime_int,
    make: Blocks(bytes),
) [blocks * bytes]u8 {
    return row_of_live(bytes, blocks, make, all_live);
}

/// A row of the fixture blocks made by `make`, only the live ones holding bytes.
fn row_of_live(
    comptime bytes: comptime_int,
    comptime blocks: comptime_int,
    make: Blocks(bytes),
    live: [blocks]bool,
) [blocks * bytes]u8 {
    var row: [blocks * bytes]u8 = undefined;
    for (0..blocks) |index| {
        const block = make(@intCast(index), live[index]);
        @memcpy(row[index * bytes ..][0..bytes], &block);
    }
    // The row is its blocks end to end, which is the layout the dots slice by slice.
    assert(std.mem.eql(u8, row[0..bytes], &make(0, live[0])));
    const last = (blocks - 1) * bytes;
    assert(std.mem.eql(u8, row[last..], &make(@intCast(blocks - 1), live[blocks - 1])));
    return row;
}

/// The sum of a fixture's bytes, which pins the fixture itself before any answer is read from it.
fn checksum(row: []const u8) u32 {
    var sum: u32 = 0;
    for (row) |byte| sum +%= byte;
    return sum;
}

/// A dot's value as the bits it is stored in, so an expected value is written as a hex literal.
fn bits(value: f32) u32 {
    return @bitCast(value);
}

const all_live = [_]bool{ true, true, true };
const one_live = [_]bool{ true, false, false };
const two_live = [_]bool{ true, true, false };
const last_live = [_]bool{ false, false, true };
const none_live = [_]bool{ false, false, false };

test "one Q4_K block, a row of two, a row of three, and a row whose last block alone is live" {
    const weights = row_of(q4_k_block_bytes, 3, q4_k_block);
    const input = row_of(q8_k_block_bytes, 3, q8_k_block);
    assert(checksum(&weights) == 0x0000_CF4E);
    assert(checksum(&input) == 0x0001_C4D3);
    // The fixture holds what the format says it holds: a Q8_K quant that reads negative, so the
    // dot's signed multiply is reached, and a sub-block min that is not zero, so the min term is.
    assert(@as(i8, @bitCast(input[q8_k_qs_at + 4])) == -127);
    assert(scale_min(weights[q4_k_scales_at..][0..scale_min_bytes])[1][0] == 14);
    // The stored delta of a K-quant block keeps every bit but the f16 sign bit: 0x4000 is a
    // magnitude bit, and a mask of 14 bits would answer 0x3C00 for a seed of 0x7C00.
    assert(delta_bits(0x7C00, 0) == 0x7C00);

    const one_w = row_of_live(q4_k_block_bytes, 3, q4_k_block, one_live);
    const one_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, one_live);
    assert(bits(dot_q4_k(one_w[0..q4_k_block_bytes], one_i[0..q8_k_block_bytes])) == 0x43AF_1F01);
    const two_w = row_of_live(q4_k_block_bytes, 3, q4_k_block, two_live);
    const two_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, two_live);
    assert(bits(dot_q4_k(two_w[0 .. 2 * q4_k_block_bytes], two_i[0 .. 2 * q8_k_block_bytes])) ==
        0x45CC_5933);
    assert(bits(dot_q4_k(&weights, &input)) == 0x4637_03AA);

    // The last block of the row alone: the two blocks before it hold nothing.
    const last_w = row_of_live(q4_k_block_bytes, 3, q4_k_block, last_live);
    const last_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, last_live);
    assert(bits(dot_q4_k(&last_w, &last_i)) == 0x45A1_AE24);
    assert(dot_q4_k(&weights, &row_of_live(q8_k_block_bytes, 3, q8_k_block, none_live)) == 0.0);

    // A row of three is not the sum of three one-block rows: the eight integer lanes carry from one
    // super-block to the next, and the scale of each super-block is applied to the lane's total.
    const middle_w = weights[q4_k_block_bytes .. 2 * q4_k_block_bytes]; // the middle block
    const middle_i = input[q8_k_block_bytes .. 2 * q8_k_block_bytes]; // its own input block
    const parts = dot_q4_k(weights[0..q4_k_block_bytes], input[0..q8_k_block_bytes]) +
        dot_q4_k(middle_w, middle_i) +
        dot_q4_k(weights[2 * q4_k_block_bytes ..], input[2 * q8_k_block_bytes ..]);
    assert(bits(dot_q4_k(&weights, &input)) != bits(parts));
}

test "one Q5_K block, a row of two, a row of three, and a row whose last block alone is live" {
    const weights = row_of(q5_k_block_bytes, 3, q5_k_block);
    const input = row_of(q8_k_block_bytes, 3, q8_k_block);
    assert(checksum(&weights) == 0x0000_FE6A);
    assert(checksum(&input) == 0x0001_C4D3);
    // The 5th bit is reached: the first `qh` byte holds the 5th bit of the eighth element of both
    // halves of the block, which is the bit a dot that read `qh` as a nibble would lose.
    assert(weights[q5_k_qh_at] & 0x80 != 0);

    const one_w = row_of_live(q5_k_block_bytes, 3, q5_k_block, one_live);
    const one_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, one_live);
    assert(bits(dot_q5_k(one_w[0..q5_k_block_bytes], one_i[0..q8_k_block_bytes])) == 0x45D3_E546);
    const two_w = row_of_live(q5_k_block_bytes, 3, q5_k_block, two_live);
    const two_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, two_live);
    assert(bits(dot_q5_k(two_w[0 .. 2 * q5_k_block_bytes], two_i[0 .. 2 * q8_k_block_bytes])) ==
        0x4689_E1F2);
    assert(bits(dot_q5_k(&weights, &input)) == 0x4786_12F4);

    const last_w = row_of_live(q5_k_block_bytes, 3, q5_k_block, last_live);
    const last_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, last_live);
    assert(bits(dot_q5_k(&last_w, &last_i)) == 0x4747_34EA);
    assert(dot_q5_k(&weights, &row_of_live(q8_k_block_bytes, 3, q8_k_block, none_live)) == 0.0);
    // The 5th bit is what separates Q5_K from Q4_K: the same 4-bit codes with the `qh` bytes zeroed
    // answer a different dot, so a dot that ignored `qh` cannot pass.
    const no_fifth = row_of_live(q5_k_block_bytes, 3, q5_k_dead_fifth, all_live);
    assert(checksum(&no_fifth) < checksum(&weights)); // the 5th-bit bytes alone were cleared
    assert(bits(dot_q5_k(&no_fifth, &input)) == 0x4736_E1F2);
}

test "one Q6_K block, a row of two, a row of three, and a row whose last block alone is live" {
    const weights = row_of(q6_k_block_bytes, 3, q6_k_block);
    const input = row_of(q8_k_block_bytes, 3, q8_k_block);
    assert(checksum(&weights) == 0x0001_3726);
    assert(checksum(&input) == 0x0001_C4D3);
    // Eight of this block's sixteen scales read negative, which is what makes Q6_K's scales signed.
    assert(@as(i8, @bitCast(weights[q6_k_scales_at])) == -45);

    const one_w = row_of_live(q6_k_block_bytes, 3, q6_k_block, one_live);
    const one_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, one_live);
    assert(bits(dot_q6_k(one_w[0..q6_k_block_bytes], one_i[0..q8_k_block_bytes])) == 0x4816_C05A);
    const two_w = row_of_live(q6_k_block_bytes, 3, q6_k_block, two_live);
    const two_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, two_live);
    assert(bits(dot_q6_k(two_w[0 .. 2 * q6_k_block_bytes], two_i[0 .. 2 * q8_k_block_bytes])) ==
        0x483C_5211);
    assert(bits(dot_q6_k(&weights, &input)) == 0x4888_91C7);

    const last_w = row_of_live(q6_k_block_bytes, 3, q6_k_block, last_live);
    const last_i = row_of_live(q8_k_block_bytes, 3, q8_k_block, last_live);
    assert(bits(dot_q6_k(&last_w, &last_i)) == 0x47A9_A2F6);
    assert(dot_q6_k(&weights, &row_of_live(q8_k_block_bytes, 3, q8_k_block, none_live)) == 0.0);
}
