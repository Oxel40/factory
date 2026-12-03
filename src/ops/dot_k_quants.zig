//! One row of K-quantized weights dotted with the same row stored as Q8_K: ports of
//! `ggml_vec_dot_q4_K_q8_K`, `ggml_vec_dot_q5_K_q8_K` and `ggml_vec_dot_q6_K_q8_K` of
//! `ggml/src/ggml-cpu/quants.c`, in the `_generic` form these goldens were made with (no `GGML_*`
//! SIMD macro, `tests/golden/ops/README.md`). The three share one loop body: each element's code
//! times the Q8_K quant of the same position, times the scale of the group the element sits in,
//! summed into 8 int32 lanes (`aux32`) that hold the whole block's partial products, and folded by
//! the block's f32 `d` only once the block is done. Q4_K and Q5_K subtract a second product, their
//! `dmin` times each 16-quant group sum of the Q8_K row against that sub-block's min. `sums`
//! carries the running total across the blocks of a row, and the last add of its eight lanes is
//! what answers.
//!
//! The lane bound is what makes the fold exact: no lane of `aux32` reaches 2^24, so an int32 lane
//! becomes an f32 without rounding and `d * aux32` is the only rounding the C has.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const TensorType = tensor_type_module.TensorType;
const float = @import("../quant/float.zig");
const k_quants = @import("../quant/k_quants.zig");

/// Elements in one K-quant super-block, and in one Q8_K block. Units: elements. `QK_K`.
const block_elements: u32 = 256;
/// Bytes one Q8_K block costs: an f32 scale, one signed byte quant per element, and one signed
/// 16-bit sum per group of 16 quants. Units: bytes. `sizeof(block_q8_K)`.
const q8_k_block_bytes: u32 = 292;
const q8_k_scale_bytes: u32 = 4;
const q8_k_sums_at: u32 = q8_k_scale_bytes + block_elements;
const q8_k_sum_bytes: u32 = 2;
/// Quants one Q8_K group sum covers, and the groups in one block. Units: elements, groups.
const q8_k_group_elements: u32 = 16;
const q8_k_groups: u32 = block_elements / q8_k_group_elements;
/// Lanes one block's products are summed into before its `d` folds them. Units: lanes. `aux32`.
const product_lanes: u32 = 8;
/// Scale groups of one Q4_K or Q5_K super-block, and of one Q6_K block. Units: groups, elements.
const k_groups: u32 = 8;
const k_group_elements: u32 = block_elements / k_groups;
const q6_groups: u32 = 16;
const q6_group_elements: u32 = block_elements / q6_groups;
/// Bytes of one stored f16. Units: bytes.
const half_bytes: u32 = 2;
/// Q4_K and Q5_K field offsets in a block: `d`, `dmin`, the 12 scale bytes, then Q5_K's `qh`, then
/// `qs`. Units: bytes.
const k_scale_at: u32 = 2 * half_bytes;
const k_quants_at: u32 = k_scale_at + k_quants.scale_min_bytes;
const q5_qs_at: u32 = k_quants_at + k_quants.qh_bytes;
/// Bytes of the `qs` section of Q4_K and Q5_K: 4 bits of every element, 32 at a time.
/// Units: bytes.
const q4_qs_bytes: u32 = 128;
/// Q6_K field offsets: `ql` (128 bytes), `qh` (64), the 16 signed scale bytes, then `d`.
/// Units: bytes.
const q6_qh_at: u32 = 128;
const q6_scale_at: u32 = 192;
const q6_d_at: u32 = 208;

/// Magnitude one Q8_K quant reaches, and one group of 16 of them sums to. Units: quants.
const q8_quant_max: u32 = 127;
const q8_group_sum_max: u32 = q8_k_groups * q8_quant_max;
/// Largest code one element of each format carries. Q6_K's 6-bit code stands for `code - 32`, so
/// its magnitude reaches 32. Units: codes.
const q4_code_max: u32 = 0x0F;
const q5_code_max: u32 = 0x1F;
const q6_code_max: u32 = 32;
/// Largest scale each format carries: 6 bits for Q4_K and Q5_K, a signed byte for Q6_K.
/// Units: codes.
const k_scale_max: u32 = 0x3F;
const q6_scale_max: u32 = 128;
/// Elements of one block that fall to one lane. Units: elements.
const lane_elements: u32 = block_elements / product_lanes;
/// Most one lane of `aux32` holds for one block: the elements that fall to one lane, each at most
/// code x quant x scale. Units: products.
const q4_k_lane_bound: u32 = lane_elements * q4_code_max * q8_quant_max * k_scale_max;
const q5_k_lane_bound: u32 = lane_elements * q5_code_max * q8_quant_max * k_scale_max;
const q6_k_lane_bound: u32 = lane_elements * q6_code_max * q8_quant_max * q6_scale_max;
/// Most the min product of one Q4_K or Q5_K block sums to: every group sum against its min.
/// Units: sums.
const min_term_bound: u32 = q8_k_groups * q8_group_sum_max * k_scale_max;
/// Integers an f32 holds exactly. Units: none.
const f32_integer_max: u32 = 1 << 24;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q4_k));
    assert(block_elements == tensor_type_module.block_elements(.q5_k));
    assert(block_elements == tensor_type_module.block_elements(.q6_k));
    assert(q8_k_block_bytes == q8_k_scale_bytes + block_elements + q8_k_groups * q8_k_sum_bytes);
    assert(q8_k_group_elements * q8_k_groups == block_elements);
    assert(k_groups * k_group_elements == block_elements);
    assert(q6_groups * q6_group_elements == block_elements);
    // Each `qs` section is 4 bits per element, so 128 bytes of the 144 and 176.
    assert(k_quants_at + q4_qs_bytes == tensor_type_module.block_bytes(.q4_k));
    assert(q5_qs_at + q4_qs_bytes == tensor_type_module.block_bytes(.q5_k));
    assert(q6_d_at + half_bytes == tensor_type_module.block_bytes(.q6_k));
    // Every lane is inside int32, and inside the range an f32 carries without rounding.
    assert(q4_k_lane_bound <= f32_integer_max);
    assert(q5_k_lane_bound <= f32_integer_max);
    assert(q6_k_lane_bound <= f32_integer_max);
    assert(min_term_bound <= std.math.maxInt(i32));
}

/// A row of K-quant weights and its Q8_K partner must hold whole blocks of their formats and
/// price the same element count. `kind` prices `weights`; a Q8_K block prices both formats' 256
/// elements, so one block of each is the step.
fn blocks_of(weights: []const u8, input: []const u8, comptime kind: TensorType) !u32 {
    const weight_bytes = tensor_type_module.block_bytes(kind);
    const weight_elements = tensor_type_module.block_elements(kind);
    if (weights.len == 0 or weights.len % weight_bytes != 0) return error.NotBlockAligned;
    if (input.len == 0 or input.len % q8_k_block_bytes != 0) return error.NotBlockAligned;
    const weight_blocks = @divExact(weights.len, weight_bytes);
    if (weight_blocks * weight_elements !=
        @divExact(input.len, q8_k_block_bytes) * block_elements) return error.SizeMismatch;
    return @intCast(weight_blocks);
}

/// The one loop body of all three dots, the two `aux16`/`aux32` rounds of the C: `groups` groups of
/// `group_elements` consecutive elements, each group at one scale, each element's product adding
/// to the lane its position within the group falls to.
fn add_products(
    aux32: *[product_lanes]i32,
    codes: *const [block_elements]i8,
    quants: *const [block_elements]i8,
    scales: []const i32,
    comptime groups: u32,
) void {
    const group_elements: u32 = @divExact(block_elements, groups); // 32 sub-blocks, or 16 Q6_K ones
    assert(scales.len == groups); // one scale per group, the group step of the C loop
    assert(group_elements % product_lanes == 0); // a group fills each lane the same number of times
    for (0..groups) |group| {
        const scale = scales[group];
        for (0..group_elements) |within| {
            const element = group * group_elements + within;
            const product: i32 = @as(i32, quants[element]) * @as(i32, codes[element]);
            aux32[within % product_lanes] += scale * product;
        }
    }
}

/// The Q8_K quant bytes of the block that starts at `at`, sign-extended as the C's `int8_t qs`.
fn q8_k_quants(row: []const u8, at: u64) *const [block_elements]i8 {
    return @ptrCast(row[at + q8_k_scale_bytes ..][0..block_elements]);
}

/// The f32 scale that starts the Q8_K block at `at`.
fn q8_k_scale(row: []const u8, at: u64) f32 {
    return @bitCast(std.mem.readInt(u32, row[at..][0..q8_k_scale_bytes], .little));
}

/// The stored scale bytes of the weight block that starts at `at`, the shape `scale_min` takes.
fn k_scale_ptr(row: []const u8, at: u64) *const [k_quants.scale_min_bytes]u8 {
    return @ptrCast(row[at..][0..k_quants.scale_min_bytes]);
}

/// The stored f16 `bytes` into the weight block that starts at `at`, widened to f32.
fn stored_half(row: []const u8, at: u64) f32 {
    return float.f16_to_f32(std.mem.readInt(u16, row[at..][0..half_bytes], .little));
}

/// The dot of one row of Q4_K weights with the same row as Q8_K, ggml's int32 lanes per block and
/// its eight f32 partial sums across the row. An empty row, or one cut inside a block of either
/// format, answers `error.NotBlockAligned`; a row whose two operands price different element
/// counts answers `error.SizeMismatch`.
pub fn dot_q4_k(weights: []const u8, input: []const u8) !f32 {
    const block_bytes = tensor_type_module.block_bytes(.q4_k);
    const blocks = try blocks_of(weights, input, .q4_k);
    // The loop steps the weights by one block of the format and the input by one Q8_K block, and
    // its reads are unchecked: these are the lengths those steps stay inside.
    assert(@as(u64, blocks) * block_bytes == weights.len); // whole blocks of weights
    assert(@as(u64, blocks) * q8_k_block_bytes == input.len); // one Q8_K block against each
    var sums: [product_lanes]f32 = @splat(0.0);
    var sumf: f32 = 0.0;
    for (0..blocks) |block| {
        const at: u64 = @intCast(block * block_bytes);
        const aux = block * q8_k_block_bytes;
        const scales = k_scale_ptr(weights, at + k_scale_at);
        // The low nibble of each of the 32 quant bytes of a sub-block pair comes first, its high
        // nibble 32 elements later, which is how `quant/k_quants.zig` reads the same bytes.
        var codes: [block_elements]i8 = undefined;
        for (0..k_groups / 2) |pair| {
            for (0..k_group_elements) |element| {
                const byte = weights[at + k_quants_at + pair * k_group_elements + element];
                const sub_block = pair * 2 * k_group_elements;
                codes[sub_block + element] = @intCast(byte & 0x0F);
                codes[sub_block + k_group_elements + element] = @intCast(byte >> 4);
            }
        }
        var scale_of: [k_groups]i32 = undefined;
        var min_of: [k_groups]i32 = undefined;
        for (0..k_groups) |group| {
            const pair = k_quants.scale_min(@intCast(group), scales);
            scale_of[group] = pair.scale;
            min_of[group] = pair.minimum;
        }
        var aux32: [product_lanes]i32 = @splat(0);
        add_products(&aux32, &codes, q8_k_quants(input, aux), &scale_of, k_groups);
        for (aux32) |lane| assert(@abs(lane) <= q4_k_lane_bound); // exact as f32, inside int32

        var sumi: i32 = 0;
        for (0..q8_k_groups) |group| {
            const group_sum: i32 = std.mem.readInt(
                i16,
                input[aux + q8_k_sums_at + group * q8_k_sum_bytes ..][0..q8_k_sum_bytes],
                .little,
            );
            sumi += group_sum * min_of[group / 2];
        }
        assert(@abs(sumi) <= min_term_bound); // int32 room for the min product

        const d: f32 = stored_half(weights, at) * q8_k_scale(input, aux);
        for (0..product_lanes) |lane| sums[lane] += d * @as(f32, @floatFromInt(aux32[lane]));
        const dmin: f32 = stored_half(weights, at + half_bytes) * q8_k_scale(input, aux);
        sumf -= dmin * @as(f32, @floatFromInt(sumi));
    }
    for (sums) |lane| sumf += lane;
    return sumf;
}

/// The dot of one row of Q5_K weights with the same row as Q8_K: Q4_K's loop with the 5th bit of
/// every element from `qh`, one bit per sub-block. Same refusals as `dot_q4_k`.
pub fn dot_q5_k(weights: []const u8, input: []const u8) !f32 {
    const block_bytes = tensor_type_module.block_bytes(.q5_k);
    const blocks = try blocks_of(weights, input, .q5_k);
    // The loop steps the weights by one block of the format and the input by one Q8_K block, and
    // its reads are unchecked: these are the lengths those steps stay inside.
    assert(@as(u64, blocks) * block_bytes == weights.len); // whole blocks of weights
    assert(@as(u64, blocks) * q8_k_block_bytes == input.len); // one Q8_K block against each
    var sums: [product_lanes]f32 = @splat(0.0);
    var sumf: f32 = 0.0;
    for (0..blocks) |block| {
        const at: u64 = @intCast(block * block_bytes);
        const aux = block * q8_k_block_bytes;
        const scales = k_scale_ptr(weights, at + k_scale_at);
        var codes: [block_elements]i8 = undefined;
        for (0..k_groups / 2) |pair| {
            for (0..k_group_elements) |element| {
                // Q5_K's `qh` starts where Q4_K's `qs` does, and its own `qs` 32 bytes later.
                const byte = weights[at + q5_qs_at + pair * k_group_elements + element];
                // Sub-block `2*pair` takes bit `2*pair` of each `qh` byte and sub-block
                // `2*pair+1` the bit above it, ggml's `m <<= 1` over the eight sub-blocks.
                const first_bit: u3 = @intCast(2 * pair);
                const second_bit: u3 = @intCast(2 * pair + 1);
                const fifth_bit = weights[at + k_quants_at + element];
                codes[pair * 2 * k_group_elements + element] =
                    @intCast((byte & 0x0F) + (((fifth_bit >> first_bit) & 1) << 4));
                codes[pair * 2 * k_group_elements + k_group_elements + element] =
                    @intCast((byte >> 4) + (((fifth_bit >> second_bit) & 1) << 4));
            }
        }
        var scale_of: [k_groups]i32 = undefined;
        var min_of: [k_groups]i32 = undefined;
        for (0..k_groups) |group| {
            const pair = k_quants.scale_min(@intCast(group), scales);
            scale_of[group] = pair.scale;
            min_of[group] = pair.minimum;
        }
        var aux32: [product_lanes]i32 = @splat(0);
        add_products(&aux32, &codes, q8_k_quants(input, aux), &scale_of, k_groups);
        for (aux32) |lane| assert(@abs(lane) <= q5_k_lane_bound);

        var sumi: i32 = 0;
        for (0..q8_k_groups) |group| {
            const group_sum: i32 = std.mem.readInt(
                i16,
                input[aux + q8_k_sums_at + group * q8_k_sum_bytes ..][0..q8_k_sum_bytes],
                .little,
            );
            sumi += group_sum * min_of[group / 2];
        }
        assert(@abs(sumi) <= min_term_bound);

        const d: f32 = stored_half(weights, at) * q8_k_scale(input, aux);
        for (0..product_lanes) |lane| sums[lane] += d * @as(f32, @floatFromInt(aux32[lane]));
        const dmin: f32 = stored_half(weights, at + half_bytes) * q8_k_scale(input, aux);
        sumf -= dmin * @as(f32, @floatFromInt(sumi));
    }
    for (sums) |lane| sumf += lane;
    return sumf;
}

/// The dot of one row of Q6_K weights with the same row as Q8_K: 16 groups of 16 elements, one
/// signed scale byte each, and no min anywhere. Same refusals as `dot_q4_k`.
pub fn dot_q6_k(weights: []const u8, input: []const u8) !f32 {
    const block_bytes = tensor_type_module.block_bytes(.q6_k);
    const blocks = try blocks_of(weights, input, .q6_k);
    // The loop steps the weights by one block of the format and the input by one Q8_K block, and
    // its reads are unchecked: these are the lengths those steps stay inside.
    assert(@as(u64, blocks) * block_bytes == weights.len); // whole blocks of weights
    assert(@as(u64, blocks) * q8_k_block_bytes == input.len); // one Q8_K block against each
    var sums: [product_lanes]f32 = @splat(0.0);
    var sumf: f32 = 0.0;
    for (0..blocks) |block| {
        const at: u64 = @intCast(block * block_bytes);
        const aux = block * q8_k_block_bytes;
        var codes: [block_elements]i8 = undefined;
        // `ql[l]` holds the low nibbles of elements `l` and `l+64` of its half, `ql[l+32]` those of
        // `l+32` and `l+96`, and `qh[l]`'s two-bit fields are the 5th and 6th bits of those four,
        // 32 places apart: the split `quant/k_quants.zig` reads the same way.
        for (0..2) |half| {
            for (0..32) |l| {
                const first = weights[at + half * 64 + l];
                const second = weights[at + half * 64 + 32 + l];
                const extra = weights[at + q6_qh_at + half * 32 + l];
                for (0..4) |quarter| {
                    const nibble_byte = if (quarter % 2 == 0) first else second;
                    const low: u8 = if (quarter < 2) nibble_byte & 0x0F else nibble_byte >> 4;
                    const high: u8 = (extra >> @intCast(2 * quarter)) & 0x03;
                    const element = half * 128 + quarter * 32 + l;
                    codes[element] = @as(i8, @intCast((high << 4) | low)) - 32;
                }
            }
        }
        var scale_of: [q6_groups]i32 = undefined;
        for (0..q6_groups) |group| {
            scale_of[group] = @as(i32, @as(i8, @bitCast(weights[at + q6_scale_at + group])));
        }
        var aux32: [product_lanes]i32 = @splat(0);
        add_products(&aux32, &codes, q8_k_quants(input, aux), &scale_of, q6_groups);
        for (aux32) |lane| assert(@abs(lane) <= q6_k_lane_bound);

        const d: f32 = stored_half(weights, at + q6_d_at) * q8_k_scale(input, aux);
        for (0..product_lanes) |lane| sums[lane] += d * @as(f32, @floatFromInt(aux32[lane]));
    }
    for (sums) |lane| sumf += lane;
    return sumf;
}
