//! The three K-quants dotted against a Q8_K input row: the `vec_dot_type` of Q4_K, Q5_K and Q6_K
//! in the ggml-cpu traits is Q8_K, so a caller would hand these a row of the input quantized by
//! `quant/q8_k.zig`, 256 signed-byte quants plus one f32 scale and 16 sums per group
//! of 16 quants. Each weight block contributes eight integer partial sums, one per lane of eight
//! elements, scaled once by the block's own scale and kept in an array across the blocks; the
//! eight lanes are added to the running total only after the last block. That lane split and the
//! order of the two float accumulators are what an exact dot of the dequantized values in f64, the
//! arithmetic the `exact_dots` half of `tests/golden/ops/matvec.bin` holds, does not have.
//!
//! Ported from `ggml_vec_dot_q4_K_q8_K_generic`, `ggml_vec_dot_q5_K_q8_K_generic` and
//! `ggml_vec_dot_q6_K_q8_K_generic` of `ggml/src/ggml-cpu/quants.c`, the kernels
//! `ggml/src/ggml-cpu/arch-fallback.h` names for these three types when the build defines
//! `GGML_CPU_GENERIC`. The 12 scale bytes of Q4_K and Q5_K are unpacked by
//! `quant/k_quants.zig`'s `scale_min`, whose outputs are the `scales` and `mins` arrays that the
//! C builds in `utmp`: bytes 0..3 hold the six low bits of the first four sub-block scales, bytes
//! 4..7 those of the first four mins, and bytes 8..11 the low nibbles of the rest with the top two
//! bits taken from bytes 0..3 and 4..7.

const std = @import("std");
const assert = std.debug.assert;

const k_quants = @import("../quant/k_quants.zig");
const float = @import("../quant/float.zig");
const tensor_type_module = @import("../gguf/tensor_type.zig");

/// Which K-quant the weight row is. The dot is the same arithmetic from here.
const Kind = enum { q4_k, q5_k, q6_k };

/// Elements in one K-quant block, and elements in one of its sub-blocks: 8 of 32 elements for
/// Q4_K and Q5_K, 16 of 16 for Q6_K, which stores one scale per 16. Units: elements.
const block_elements: u32 = 256; // QK_K
const k_subblock_elements: u32 = 32;
const q6_subblock_elements: u32 = 16;
/// Lanes of the integer accumulator: ggml's `aux32[8]`, one per eight elements. Units: elements.
const lanes: u6 = 8;
/// Bytes of one f16 scale. Units: bytes.
const half_bytes: u32 = 2;
/// One Q8_K input block: one f32 scale, 256 signed-byte quants, then 16 signed 16-bit sums.
/// Units: bytes and elements.
pub const q8k_block_bytes: u32 = 292; // sizeof(block_q8_K)
const q8k_scale_bytes: u32 = 4;
const q8k_quants_at: u32 = 4;
const q8k_sums_at: u32 = 260;
const q8k_sum_bytes: u32 = 2;
const q8k_sum_count: u32 = 16;
/// The byte ranges of the three weight blocks. Units: bytes.
const q4_block_bytes: u32 = 144; // sizeof(block_q4_K)
const q5_block_bytes: u32 = 176; // sizeof(block_q5_K)
const q6_block_bytes: u32 = 210; // sizeof(block_q6_K)
/// Q4_K and Q5_K: the 12 scale bytes follow the two f16 scales. Q6_K: 128 `ql` bytes and 64 `qh`
/// bytes follow its one f16 scale, and the 16 signed scales follow those. Units: bytes.
const k_d_at: u32 = 0;
const k_dmin_at: u32 = k_d_at + half_bytes;
const k_scales_at: u32 = k_dmin_at + half_bytes;
const q4_quants_at: u32 = k_scales_at + k_quants.scale_min_bytes;
const q5_qh_at: u32 = q4_quants_at;
const q5_quants_at: u32 = q5_qh_at + 32;
const q6_ql_at: u32 = 0;
const q6_qh_at: u32 = q6_ql_at + 128;
const q6_scales_at: u32 = q6_qh_at + 64;
const q6_d_at: u32 = q6_scales_at + 16;
/// The largest magnitude one weight code reaches in each format. Units: quants.
const q4_weight_max: u32 = 15;
const q5_weight_max: u32 = 31;
const q6_weight_max: i32 = 31;
const q6_weight_min: i32 = -32;
/// A Q6_K sub-block scale is a signed byte. Units: quants.
const q6_scale_min: i32 = -128;
const q6_scale_max: i32 = 127;
/// The largest magnitude one stored sum of a Q8_K block reaches. Units: quants.
const q8k_sum_max: i32 = 2032; // 16 quants of 127
/// The largest magnitude the min correction of one block reaches: 16 stored sums of 63 codes.
/// Units: quants.
const k_sumi_max: i32 = 2_048_256;
/// The largest magnitude one lane of `aux32` reaches inside one block: 32 products, each a scale,
/// a weight code and a Q8_K quant. Units: quants.
const k_aux32_max: i32 = 7_936_992; // 32 * 63 codes * 31 quants * 127 quants
const q6_aux32_max: i32 = 16_646_144; // 32 * 128 codes * 32 quants * 127 quants

comptime {
    assert(q4_block_bytes == tensor_type_module.block_bytes(.q4_k));
    assert(q5_block_bytes == tensor_type_module.block_bytes(.q5_k));
    assert(q6_block_bytes == tensor_type_module.block_bytes(.q6_k));
    assert(block_elements == tensor_type_module.block_elements(.q4_k));
    assert(block_elements == tensor_type_module.block_elements(.q5_k));
    assert(block_elements == tensor_type_module.block_elements(.q6_k));
    assert(q8k_sums_at == q8k_quants_at + block_elements); // the sums follow the quants
    assert(q8k_scale_bytes + block_elements + q8k_sum_count * q8k_sum_bytes == q8k_block_bytes);
    assert(q8k_sum_count * q6_subblock_elements == block_elements); // one Q8_K sum per Q6_K group
    assert(q4_quants_at + 128 == q4_block_bytes); // Q4_K ends at its qs
    assert(q5_quants_at + 128 == q5_block_bytes); // Q5_K: qh before qs
    assert(q6_d_at + half_bytes == q6_block_bytes); // Q6_K ends at its f16 scale
    assert(q8k_sum_max == 16 * 127 and k_sumi_max == q8k_sum_count * q8k_sum_max * 63);
    assert(k_aux32_max == 32 * 63 * q5_weight_max * 127);
    assert(q6_aux32_max == 32 * 128 * 32 * 127);
    assert(q6_weight_min == -q6_weight_max - 1);
}

/// The f32 scale of the Q8_K block that starts at `at` in `input`.
pub fn q8k_scale(input: []const u8, at: u64) f32 {
    const bits = std.mem.readInt(u32, input[at..][0..q8k_scale_bytes], .little);
    return @bitCast(bits);
}

/// The signed Q8_K quant `index` of the block that starts at `at` in `input`.
pub fn q8k_quant(input: []const u8, at: u64, index: u32) i32 {
    return @as(i8, @bitCast(input[at + q8k_quants_at + index]));
}

/// The signed sum a Q8_K block stores for its group `group` of 16 quants.
fn q8k_sum(input: []const u8, at: u64, group: u32) i32 {
    const offset = at + q8k_sums_at + group * q8k_sum_bytes;
    return @as(i16, @bitCast(std.mem.readInt(u16, input[offset..][0..q8k_sum_bytes], .little)));
}

/// The signed weight code of element `index` of a Q4_K or Q5_K block at `at`: the nibble of the
/// quant byte -- low for the first 32 elements of a 64-element pair, high for the second -- plus
/// the 16's bit a Q5_K block keeps in `qh`, one bit per sub-block.
fn k_code(row: []const u8, at: u64, index: u32, comptime kind: Kind) i32 {
    const quant_byte = row[
        at + quants_at(kind) + index % k_subblock_elements +
            k_subblock_elements * (index / (2 * k_subblock_elements))
    ];
    const low_nibble: u4 = if ((index / k_subblock_elements) % 2 == 0)
        @truncate(quant_byte)
    else
        @truncate(quant_byte >> 4);
    var code: u32 = low_nibble;
    if (kind == .q5_k) {
        const bit: u3 = @intCast(index / k_subblock_elements);
        const extra = row[at + q5_qh_at + index % k_subblock_elements];
        if ((extra >> bit) & 1 != 0) code += 16;
    }
    assert(code <= weight_max(kind)); // the nibble and the 16's bit stay inside the format
    assert(index < block_elements); // a code is read inside one block
    return @intCast(code);
}

/// The signed weight code of element `index` of a Q6_K block at `at`: four bits from `ql` and the
/// two high bits from `qh`, biased by 32 so the code is -32..31.
fn q6_code(row: []const u8, at: u64, index: u32) i32 {
    const half: u32 = index / 128; // two halves, each with its own ql and qh run
    assert(half < 2 and index < block_elements); // the two 128-element halves of one block
    const within: u32 = index % 128;
    const quarter: u32 = within / k_subblock_elements; // the four 32-element runs of the half
    const position: u32 = within % k_subblock_elements;
    const quant_byte = row[at + q6_ql_at + half * 64 + (quarter % 2) * 32 + position];
    const low: u4 = if (quarter < 2) @truncate(quant_byte) else @truncate(quant_byte >> 4);
    const high: u2 = @truncate(row[at + q6_qh_at + half * 32 + position] >> @intCast(2 * quarter));
    const code: i32 = @as(i32, (@as(u6, @intCast(high)) << 4) | low) - 32;
    assert(high <= 3 and low <= 15); // the two stored parts of the code keep their widths
    assert(code >= q6_weight_min and code <= q6_weight_max); // 6 bits biased by 32
    return code;
}

/// The largest weight code of `kind`. Units: quants.
fn weight_max(comptime kind: Kind) u32 {
    return switch (kind) {
        .q4_k => q4_weight_max,
        .q5_k => q5_weight_max,
        .q6_k => unreachable,
    };
}

/// Where a K-quant block keeps its weight bytes: Q4_K right after the 12 scale bytes, Q5_K after
/// those and its 32 `qh` bytes. Q6_K's `ql` starts the block. Units: bytes.
fn quants_at(comptime kind: Kind) u32 {
    return switch (kind) {
        .q4_k => q4_quants_at,
        .q5_k => q5_quants_at,
        .q6_k => q6_ql_at,
    };
}

/// Where a K-quant block keeps its f16 super-block scale: first for Q4_K and Q5_K, last for Q6_K.
/// Units: bytes.
fn scale_at(comptime kind: Kind) u32 {
    return switch (kind) {
        .q4_k, .q5_k => k_d_at,
        .q6_k => q6_d_at,
    };
}

/// The eight integer lanes one weight block at `at` contributes against the Q8_K block at `y_at`:
/// per element, that element's sub-block scale times the product of the weight code and the Q8_K
/// quant, summed into lane `index % 8` the way the C keeps eight 8-element partial sums.
fn block_lanes(
    row: []const u8,
    at: u64,
    input: []const u8,
    y_at: u64,
    comptime kind: Kind,
) [lanes]i32 {
    var aux32: [lanes]i32 = std.mem.zeroes([lanes]i32);
    if (kind == .q6_k) {
        for (0..block_elements) |index| {
            const byte = row[at + q6_scales_at + index / q6_subblock_elements];
            const scale: i32 = @as(i8, @bitCast(byte));
            assert(scale >= q6_scale_min and scale <= q6_scale_max); // a signed byte scale
            const code = q6_code(row, at, @intCast(index));
            aux32[index % lanes] += scale * (q8k_quant(input, y_at, @intCast(index)) * code);
        }
        for (0..lanes) |lane| {
            assert(aux32[lane] >= -q6_aux32_max and aux32[lane] <= q6_aux32_max);
        }
    } else {
        const scales: *const [k_quants.scale_min_bytes]u8 =
            row[at + k_scales_at ..][0..k_quants.scale_min_bytes];
        for (0..block_elements) |index| {
            const scale: i32 = k_quants.scale_min(
                @intCast(index / k_subblock_elements),
                scales,
            ).scale;
            assert(scale <= 63); // a K-quant sub-block scale is 6 bits
            const code = k_code(row, at, @intCast(index), kind);
            aux32[index % lanes] += scale * (q8k_quant(input, y_at, @intCast(index)) * code);
        }
        for (0..lanes) |lane| {
            assert(aux32[lane] >= -k_aux32_max and aux32[lane] <= k_aux32_max);
        }
    }
    return aux32;
}

/// The dot of one row of K-quant weight blocks with one row of Q8_K input blocks. Per weight block
/// the 256 products are summed into eight integer lanes, that block's scale times each lane is
/// added to a per-lane float, and the block's min term (there is none for Q6_K) is subtracted from
/// the running total; the eight lanes are added last.
fn dot_k_quant(row: []const u8, input: []const u8, comptime kind: Kind) f32 {
    const block_bytes = switch (kind) {
        .q4_k => q4_block_bytes,
        .q5_k => q5_block_bytes,
        .q6_k => q6_block_bytes,
    };
    assert(row.len % block_bytes == 0); // a cut block is not a row
    assert(input.len == @divExact(row.len, block_bytes) * q8k_block_bytes); // one Q8_K each

    var sums: [lanes]f32 = std.mem.zeroes([lanes]f32);
    var sumf: f32 = 0.0;

    for (0..@divExact(row.len, block_bytes)) |block| {
        const at: u64 = block * block_bytes;
        const y_at: u64 = block * q8k_block_bytes;
        // The min term of the C is summed from the input's stored sums before the products, and
        // applied to `sumf` after the block's scale, which is the order the float sum is in.
        var sumi: i32 = 0;
        if (kind != .q6_k) {
            const scales: *const [k_quants.scale_min_bytes]u8 =
                row[at + k_scales_at ..][0..k_quants.scale_min_bytes];
            for (0..q8k_sum_count) |group| {
                const minimum = k_quants.scale_min(@intCast(group / 2), scales).minimum;
                assert(minimum <= 63); // a stored K-quant min is 6 bits
                sumi += q8k_sum(input, y_at, @intCast(group)) * minimum;
            }
            assert(sumi >= -k_sumi_max and sumi <= k_sumi_max);
        }

        const aux32 = block_lanes(row, at, input, y_at, kind);

        const d_offset = at + scale_at(kind);
        const d: f32 = float.f16_to_f32(
            std.mem.readInt(u16, row[d_offset..][0..half_bytes], .little),
        ) * q8k_scale(input, y_at);
        for (0..lanes) |lane| {
            sums[lane] += d * @as(f32, @floatFromInt(aux32[lane]));
        }
        if (kind != .q6_k) {
            const dmin: f32 = float.f16_to_f32(
                std.mem.readInt(u16, row[at + k_dmin_at ..][0..half_bytes], .little),
            ) * q8k_scale(input, y_at);
            sumf -= dmin * @as(f32, @floatFromInt(sumi));
        }
    }

    for (0..lanes) |lane| sumf += sums[lane]; // after the blocks, as ggml's eight lanes are kept
    return sumf;
}

/// The dot of one row of Q4_K weight blocks with one row of Q8_K input blocks.
pub fn dot_q4_k(row: []const u8, input: []const u8) f32 {
    return dot_k_quant(row, input, .q4_k);
}

/// The dot of one row of Q5_K weight blocks with one row of Q8_K input blocks.
pub fn dot_q5_k(row: []const u8, input: []const u8) f32 {
    return dot_k_quant(row, input, .q5_k);
}

/// The dot of one row of Q6_K weight blocks with one row of Q8_K input blocks.
pub fn dot_q6_k(row: []const u8, input: []const u8) f32 {
    return dot_k_quant(row, input, .q6_k);
}

test "a Q4_K code is 4 bits and the Q5_K code adds the 16's bit" {
    try std.testing.expectEqual(@as(u32, 15), weight_max(.q4_k));
    try std.testing.expectEqual(@as(u32, 31), weight_max(.q5_k));
}

/// Bytes of the 12 scale bytes of a Q4_K or Q5_K block, and bytes of the 16 sums of a Q8_K block.
/// Units: bytes.
const k_scale_bytes: u32 = k_quants.scale_min_bytes;
const q8k_sums_bytes: u32 = q8k_sum_count * q8k_sum_bytes;
const q4_quant_bytes: u32 = 128; // sizeof a Q4_K or Q5_K block's qs
const q5_qh_bytes: u32 = 32; // and its qh run
const q6_ql_bytes: u32 = 128;
const q6_qh_bytes: u32 = 64;

const f16_one: u16 = 0x3C00; // f16 1.0
const f16_two: u16 = 0x4000; // f16 2.0
const f16_half: u16 = 0x3800; // f16 0.5
const f16_zero: u16 = 0x0000; // f16 0.0
const f32_one_bits: u32 = 0x3F80_0000; // the f32 1.0 a Q8_K scale stores

/// The 12 scale bytes that give every one of the eight sub-blocks a scale of 1 and a min of 0: the
/// low 6 bits of bytes 0..3 and of bytes 8..11's low nibbles hold the scales, and the min bytes are
/// all zero. Units: bytes.
const scales_one: [k_scale_bytes]u8 =
    .{ 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01 };
/// Scale bytes that answer 0 for every sub-block: a block built with them contributes nothing.
/// Units: bytes.
const scales_zero: [k_scale_bytes]u8 = std.mem.zeroes([k_scale_bytes]u8);
/// The 16 sums of a Q8_K block whose quants are all zero. Units: bytes.
const sums_zero: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);

/// Test helper: the two bytes of an f16 value, the four of an f32 one, each least-significant byte
/// first: what a block's scale fields store.
fn f16_bytes(half: u16) [half_bytes]u8 {
    return .{ @truncate(half), @truncate(half >> 8) };
}

/// Test helper: the four bytes of one f32 value, least-significant byte first.
fn f32_bytes(bits: u32) [q8k_scale_bytes]u8 {
    return .{ @truncate(bits), @truncate(bits >> 8), @truncate(bits >> 16), @truncate(bits >> 24) };
}

/// Test helper: one Q4_K block: the two f16 scales, the 12 scale bytes, then the 128 weight bytes.
fn q4k_block(d: u16, dmin: u16, scales: [12]u8, qs: [128]u8) [q4_block_bytes]u8 {
    return f16_bytes(d) ++ f16_bytes(dmin) ++ scales ++ qs;
}

/// Test helper: one Q5_K block: the same, with its 32 qh bytes between the scale bytes and qs.
fn q5k_block(d: u16, dmin: u16, scales: [12]u8, qh: [32]u8, qs: [128]u8) [q5_block_bytes]u8 {
    return f16_bytes(d) ++ f16_bytes(dmin) ++ scales ++ qh ++ qs;
}

/// Test helper: one Q6_K block: 128 `ql` bytes, 64 `qh` bytes, the 16 signed sub-block scales and
/// the f16 super-block scale last.
fn q6k_block(ql: [128]u8, qh: [64]u8, scales: [16]u8, d: u16) [q6_block_bytes]u8 {
    return ql ++ qh ++ scales ++ f16_bytes(d);
}

/// Test helper: one Q8_K block: the bits of its f32 scale, 256 signed-byte quants, and the 32 bytes
/// of the 16 sums it stores for its groups of 16 quants, each little-endian.
fn q8k_block(bits: u32, quants: [block_elements]i8, sums: [q8k_sums_bytes]u8) [q8k_block_bytes]u8 {
    return f32_bytes(bits) ++ @as([block_elements]u8, @bitCast(quants)) ++ sums;
}

test "one hand-built Q4_K block dots with its Q8_K block through the eight lanes" {
    var qs: [q4_quant_bytes]u8 = std.mem.zeroes([q4_quant_bytes]u8);
    qs[0] = 0x53; // element 0 is the low nibble, 3, and element 32 the high one, 5
    qs[1] = 0x12; // element 1 is 2 and element 33 is 1
    var quants: [block_elements]i8 = std.mem.zeroes([block_elements]i8);
    quants[0] = 4;
    quants[1] = 5;
    quants[32] = 3;
    quants[33] = 6;
    var sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    sums[0] = 9; // group 0 stores the sum of its 16 quants, 4 + 5
    sums[4] = 9; // group 2 stores 3 + 6
    const row = q4k_block(f16_one, f16_zero, scales_one, qs);
    const input = q8k_block(f32_one_bits, quants, sums);
    // Lane 0 takes elements 0 and 32 (3*4 + 5*3 = 27) and lane 1 elements 1 and 33 (2*5 + 1*6 =
    // 11), each element multiplied by its sub-block scale of 1, and the eight lanes are scaled by
    // d * the Q8_K scale, both 1.0. The min term is 0 because every stored min is 0.
    try std.testing.expectEqual(@as(f32, 43.0), dot_q4_k(&row, &input));
}

test "a K-quant block subtracts dmin times the sums the Q8_K row stores for its groups" {
    // Scale 1 and min 63 in all eight sub-blocks: bytes 0..3 give sub-blocks 0..3 their scales with
    // the top two bits clear, bytes 4..7 give those sub-blocks their mins (0x7F keeps 63 and, in
    // its top two bits, the 48 that sub-blocks 4..7 add), and bytes 8..11 give sub-blocks 4..7 a
    // scale of 1 and a min whose low four bits are 0xF.
    const scales_min: [k_scale_bytes]u8 =
        .{ 0x01, 0x01, 0x01, 0x01, 0x7F, 0x7F, 0x7F, 0x7F, 0xF1, 0xF1, 0xF1, 0xF1 };
    var qs: [q4_quant_bytes]u8 = std.mem.zeroes([q4_quant_bytes]u8);
    qs[0] = 0x53; // element 0 is the low nibble, 3, and element 32 the high one, 5
    qs[1] = 0x12; // element 1 is 2 and element 33 is 1
    var quants: [block_elements]i8 = std.mem.zeroes([block_elements]i8);
    quants[0] = 60;
    quants[1] = 40;
    quants[32] = 30;
    quants[33] = 20;
    var sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    sums[0] = 100; // the groups those quants fall in, 60 + 40 and 30 + 20
    sums[4] = 50;
    const input = q8k_block(f32_one_bits, quants, sums);
    // The eight lanes answer 60*3 + 30*5 + 40*2 + 20*1 = 430.0, and the min term is dmin times
    // (63*100 + 63*50) = 9450, which at dmin 2.0 is 18900.
    try std.testing.expectEqual(
        @as(f32, -18470.0),
        dot_q4_k(&q4k_block(f16_one, f16_two, scales_min, qs), &input),
    );
    // Q5_K reads the same 12 scale bytes and its qh is zero here, so its codes are the same
    // nibbles and its answer is the same number.
    try std.testing.expectEqual(
        @as(f32, -18470.0),
        dot_q5_k(&q5k_block(f16_one, f16_two, scales_min, @splat(0), qs), &input),
    );
    // The same bytes with dmin 0.0 answer the lanes alone: 9450 * 2^-24, the term one bit off that
    // zero would subtract, is not 0.
    try std.testing.expectEqual(
        @as(f32, 430.0),
        dot_q4_k(&q4k_block(f16_one, f16_zero, scales_min, qs), &input),
    );
}

test "the last K-quant block of a row is dotted and each block keeps its own scale" {
    var qs: [q4_quant_bytes]u8 = std.mem.zeroes([q4_quant_bytes]u8);
    qs[0] = 0x53;
    qs[1] = 0x12;
    var quants: [block_elements]i8 = std.mem.zeroes([block_elements]i8);
    quants[0] = 4;
    quants[1] = 5;
    quants[32] = 3;
    quants[33] = 6;
    var sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    sums[0] = 9;
    sums[4] = 9;
    const input = q8k_block(f32_one_bits, quants, sums);
    const blank_sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    const empty = q8k_block(f32_one_bits, std.mem.zeroes([block_elements]i8), blank_sums);
    const weight = q4k_block(f16_one, f16_zero, scales_one, qs);
    const blank = q4k_block(f16_one, f16_zero, scales_zero, std.mem.zeroes([q4_quant_bytes]u8));

    // Three block pairs with only the last weight pair non-zero: a row loop that stopped one block
    // short would answer 0.0, and the mirrored row answers the same 43.0.
    const weights_tail = blank ++ blank ++ weight;
    const weights_head = weight ++ blank ++ blank;
    const inputs_tail = empty ++ empty ++ input;
    const inputs_head = input ++ empty ++ empty;
    try std.testing.expectEqual(@as(f32, 43.0), dot_q4_k(&weights_tail, &inputs_tail));
    try std.testing.expectEqual(@as(f32, 43.0), dot_q4_k(&weights_head, &inputs_head));

    // All three blocks carry the same weights, with d of 1.0, 2.0 and 0.5: 43 + 86 + 21.5. A row
    // that read block 0's scale for every block would answer 43 * 3.
    try std.testing.expectEqual(
        @as(f32, 150.5),
        dot_q4_k(
            &(q4k_block(f16_one, f16_zero, scales_one, qs) ++
                q4k_block(f16_two, f16_zero, scales_one, qs) ++
                q4k_block(f16_half, f16_zero, scales_one, qs)),
            &(input ++ input ++ input),
        ),
    );
}

test "a block's eight lane sums are kept apart and begin again at every block" {
    // A saturated pair of blocks: every 4-bit weight code is 15 and every Q8_K quant is 127, and
    // the sub-block scales are 63, 62, 61, 60 (bytes 0..3 hold six bits for each of the first four
    // sub-blocks) and 15, 14, 13, 12 (bytes 8..11 hold four bits for each of the last four, whose
    // two high bits would come from bytes 0..3 and are clear here). Each of the eight lanes then
    // holds 32 elements and its int32 sum is the same 4 * 15 * 127 * (63 + 62 + 61 + 60 + 15 + 14
    // + 13 + 12) = 2286000 in both blocks. Only d differs: f16 1.1 (0x3C66) for the first block,
    // f16 0.9 (0x3B33) for the second. Each product of d and a lane sum rounds in f32, and the
    // eight lane sums are added into sumf only after the two blocks, which pins the order of the
    // sixteen adds: all sixteen into one accumulator instead of eight answers 36567064.0, and a
    // lane sum carried from the first block into the second answers 53024484.0.
    const scales_lanes: [k_scale_bytes]u8 = .{ 63, 62, 61, 60, 0, 0, 0, 0, 15, 14, 13, 12 };
    var group_sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    for (0..q8k_sum_count) |group| {
        group_sums[group * q8k_sum_bytes] = 0xF0; // 2032 = the sum of 16 quants of 127
        group_sums[group * q8k_sum_bytes + 1] = 0x07; // little-endian, as the block stores it
    }
    const row = q4k_block(0x3C66, f16_zero, scales_lanes, @splat(0xFF)) ++
        q4k_block(0x3B33, f16_zero, scales_lanes, @splat(0xFF));
    const input = q8k_block(f32_one_bits, @splat(0x7F), group_sums) ++
        q8k_block(f32_one_bits, @splat(0x7F), group_sums);
    try std.testing.expectEqual(@as(f32, 36567072.0), dot_q4_k(&row, &input));
}

test "a Q5_K block's qh byte adds the 16's bit to its code" {
    var qs: [q4_quant_bytes]u8 = std.mem.zeroes([q4_quant_bytes]u8);
    qs[0] = 0x03; // element 0 is the low nibble, 3; element 32, the high nibble, is 0
    qs[36] = 0x50; // element 100 is the high nibble of the byte for position 4 of the second run
    var qh: [q5_qh_bytes]u8 = std.mem.zeroes([q5_qh_bytes]u8);
    qh[0] = 0x01; // the 16's bit of element 0, sub-block 0 of the block
    qh[4] = 0x08; // and that of element 100, sub-block 3
    var quants: [block_elements]i8 = std.mem.zeroes([block_elements]i8);
    quants[0] = 2;
    quants[100] = 3;
    var sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    sums[0] = 2; // group 0's 16 quants sum to 2, group 6's to 3
    sums[12] = 3;
    const row = q5k_block(f16_one, f16_zero, scales_one, qh, qs);
    const input = q8k_block(f32_one_bits, quants, sums);
    // Codes 19 and 21 with the 16's bit, 3 and 5 without it: 19*2 + 21*3 = 101 quants, where the
    // same block read as Q4_K would answer 3*2 + 5*3 = 21.
    try std.testing.expectEqual(@as(f32, 101.0), dot_q5_k(&row, &input));
    // The same block as the second of a two-block row whose first block stores nothing: the row's
    // last block is the one that answers, and the row ends at the end of that block.
    try std.testing.expectEqual(
        @as(f32, 101.0),
        dot_q5_k(
            &q5k_block(f16_one, f16_zero, scales_zero, @splat(0), @splat(0)) ++ row,
            &q8k_block(f32_one_bits, @splat(0), sums_zero) ++ input,
        ),
    );
}

test "a Q6_K code is six signed bits read from ql and qh, biased by 32" {
    var ql: [q6_ql_bytes]u8 = std.mem.zeroes([q6_ql_bytes]u8);
    ql[0] = 0x02; // element 0: low nibble 2, the first two bits of qh[0]
    ql[32] = 0x03; // element 32: low nibble 3 of the second run's byte, qh[0]'s next two bits
    ql[72] = 0xF0; // element 200: high nibble 15 of the second half's byte for position 8
    var qh: [q6_qh_bytes]u8 = std.mem.zeroes([q6_qh_bytes]u8);
    qh[0] = 0x06; // bits 0..1 give element 0 the high part 2, bits 2..3 element 32 the part 1
    qh[40] = 0x20; // bits 4..5 give element 200 the high part 2
    const scales: [16]u8 = @splat(1); // every sub-block scale is the signed byte 1
    var quants: [block_elements]i8 = std.mem.zeroes([block_elements]i8);
    quants[0] = 5;
    quants[32] = 4;
    quants[200] = 3;
    var sums: [q8k_sums_bytes]u8 = std.mem.zeroes([q8k_sums_bytes]u8);
    sums[0] = 5; // the three groups that hold a non-zero quant, in little-endian i16
    sums[4] = 4;
    sums[24] = 3;
    const row = q6k_block(ql, qh, scales, f16_one);
    const input = q8k_block(f32_one_bits, quants, sums);
    // Codes 2, -13 and 15 -- (2<<4|2)-32, (1<<4|3)-32 and (2<<4|15)-32 -- against 5, 4 and 3:
    // 10 - 52 + 45 = 3 quants. Without the 32 bias the same bytes answer 10 - 204 + 141.
    try std.testing.expectEqual(@as(f32, 3.0), dot_q6_k(&row, &input));
    // The same block as the second of a two-block row whose first block stores nothing: Q6_K's
    // super-block is the widest of the three K-quants, and a row loop that stopped short of it
    // would answer 0.0.
    try std.testing.expectEqual(
        @as(f32, 3.0),
        dot_q6_k(
            &q6k_block(@splat(0), @splat(0), @splat(0), f16_zero) ++ row,
            &q8k_block(f32_one_bits, @splat(0), sums_zero) ++ input,
        ),
    );
}

/// One dot entry point: a weight row and the quantized input row that covers it, both as bytes. The
/// area's refusal checks take a `Dot` so they drive every entry point the same way.
pub const Dot = *const fn (row: []const u8, input: []const u8) f32;

/// Test helper: whether `dot(row, input)` dies on one of its size asserts instead of answering a
/// number. Zig 0.17's `std.testing` has no `expectPanics`, and a panic here would take the whole
/// test binary with it, so the call runs in a forked child: the child reports 0 only when the dot
/// returned, and a child that died is a pair the pricing refuses.
pub fn dot_refuses(dot: Dot, row: []const u8, input: []const u8) bool {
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

test "a K-quant dot refuses a cut row and an input of another block count" {
    // The contents never matter: a pair the pricing refuses is never read, and a row of zero blocks
    // prices a zero answer. A row one byte over a whole block fires the whole-block assert with
    // both sides equal; a row of two whole blocks with an input of one Q8_K block too few, or one
    // too many, fires only the block-count assert.
    const room: [q8k_block_bytes * 3]u8 = std.mem.zeroes([q8k_block_bytes * 3]u8);
    for ([_]struct { dot: Dot, block: u32 }{
        .{ .dot = dot_q4_k, .block = q4_block_bytes },
        .{ .dot = dot_q5_k, .block = q5_block_bytes },
        .{ .dot = dot_q6_k, .block = q6_block_bytes },
    }) |item| {
        const two_row = room[0 .. item.block * 2];
        const cut = room[0 .. item.block + 1]; // one byte past a whole number of weight blocks
        try std.testing.expect(dot_refuses(item.dot, cut, cut));
        try std.testing.expect(!dot_refuses(item.dot, two_row, room[0 .. q8k_block_bytes * 2]));
        try std.testing.expect(dot_refuses(item.dot, two_row, room[0..q8k_block_bytes]));
        try std.testing.expect(dot_refuses(item.dot, two_row, room[0 .. q8k_block_bytes * 3]));
    }
}
