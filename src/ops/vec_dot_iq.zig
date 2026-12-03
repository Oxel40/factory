//! The five IQ formats dotted against the input quant their ggml-cpu traits name: IQ4_NL against a
//! row of Q8_0 blocks, and IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S against a row of Q8_K blocks. Each of
//! the four K-sized formats keeps 256 elements in eight sub-blocks of 32, IQ4_NL one block of 32,
//! and every dot keeps ggml's split between integer and float: the products of one sub-block are
//! summed as `i32`, and the float multiplies land where the `_generic` kernel puts them, once per
//! sub-block for IQ4_XS and once per block for the other four, with IQ3_XXS and IQ2_S scaling the
//! finished row by 1/4 and 1/8. The IQ3 scale fields read as `2*field + 1`, the grid bytes are
//! unsigned magnitudes, and each element's sign is applied to its own product: three things
//! an exact dot of the dequantized values in f64, the arithmetic the `exact_dots` half of
//! `tests/golden/ops/matvec.bin` holds, does not have.
//!
//! Ported from `ggml_vec_dot_iq4_nl_q8_0_generic`, `ggml_vec_dot_iq4_xs_q8_K_generic`,
//! `ggml_vec_dot_iq3_xxs_q8_K_generic`, `ggml_vec_dot_iq3_s_q8_K_generic` and
//! `ggml_vec_dot_iq2_s_q8_K_generic` of `ggml/src/ggml-cpu/quants.c`, the kernels
//! `ggml/src/ggml-cpu/arch-fallback.h` names for these five types when the build defines
//! `GGML_CPU_GENERIC`. The grids and sign tables are the ones `quant/iq_tables.zig` holds for the
//! dequantizers, `kvalues_iq4nl` and the 6-bit IQ4_XS scale code are `quant/iq4.zig`'s, and the two
//! input block layouts are read with the accessors of `ops/vec_dot_q8_0.zig` and
//! `ops/vec_dot_k_quants.zig`.

const std = @import("std");
const assert = std.debug.assert;

const float = @import("../quant/float.zig");
const iq4 = @import("../quant/iq4.zig");
const tables = @import("../quant/iq_tables.zig");
const tensor_type_module = @import("../gguf/tensor_type.zig");
const q8_0 = @import("vec_dot_q8_0.zig");
const q8_k = @import("vec_dot_k_quants.zig");

// Test helper: the forked-child refusal check `ops/vec_dot_k_quants.zig`'s dots already use.
const dot_refuses = q8_k.dot_refuses;

/// Elements in one block of the four K-sized IQ formats, and in one IQ4_NL block. Units: elements.
const block_elements: u32 = 256; // QK_K
const iq4_nl_elements: u32 = 32; // QK4_NL
/// Sub-blocks of 32 elements in one K-sized IQ block, and the quant bytes one IQ4 sub-block holds:
/// every IQ4 and IQ3 format keeps two indices per quant byte, IQ2_S one per element.
/// Units: sub-blocks, elements, bytes, indices.
const subblock_count: u32 = 8;
const subblock_elements: u32 = 32;
const half_subblock_elements: u32 = 16;
const iq4_quant_bytes: u32 = 16;
const iq3_pair_count: u32 = 4; // index pairs per IQ3 sub-block
const iq2s_index_count: u32 = 4; // indices per IQ2_S sub-block
/// Bytes of one f16 scale, of `scales_h`, of `scales_l`, of one grid entry of the u32-packed IQ3
/// grids, of one u64-packed IQ2_S grid entry, and of one IQ3_XXS aux word. Units: bytes.
const half_bytes: u32 = 2;
const scales_h_bytes: u32 = 2;
const scales_l_bytes: u32 = 4;
const iq3_entry_bytes: u32 = 4;
const iq2s_entry_bytes: u32 = 8;
const aux_bytes: u32 = 4;
/// Bytes of the f32 scale one Q8_K block keeps ahead of its quants. Units: bytes.
const q8_k_scale_bytes: u32 = 4;
/// Bytes of one weight block of each format, and of the input block that covers it: `sizeof` the
/// ggml struct of that name. Units: bytes.
const iq4_nl_block_bytes: u32 = 18; // sizeof(block_iq4_nl)
const iq4_xs_block_bytes: u32 = 136; // sizeof(block_iq4_xs)
const iq3_xxs_block_bytes: u32 = 98; // sizeof(block_iq3_xxs)
const iq3_s_block_bytes: u32 = 110; // sizeof(block_iq3_s)
const iq2_s_block_bytes: u32 = 82; // sizeof(block_iq2_s)
const q8_0_block_bytes: u32 = q8_0.q8_block_bytes; // sizeof(block_q8_0)
const q8_k_block_bytes: u32 = q8_k.q8k_block_bytes; // sizeof(block_q8_K)
/// Where each format's block keeps each of its fields. ggml's IQ3_XXS stores its aux words inside
/// the one `qs` array, after the 64 code bytes, and IQ2_S its sign masks there too, which is why
/// the two formats read `qs + QK_K/4` and `qs + QK_K/8`. Units: bytes.
const d_at: u32 = 0;
const iq4_nl_quants_at: u32 = d_at + half_bytes;
const iq4_scales_h_at: u32 = d_at + half_bytes;
const iq4_scales_l_at: u32 = iq4_scales_h_at + scales_h_bytes;
const iq4_xs_quants_at: u32 = iq4_scales_l_at + scales_l_bytes;
const iq_codes_at: u32 = d_at + half_bytes;
const iq3_xxs_aux_at: u32 = iq_codes_at + 64;
const iq3_s_qh_at: u32 = iq_codes_at + 64;
const iq3_s_signs_at: u32 = iq3_s_qh_at + 8;
const iq3_s_scales_at: u32 = iq3_s_signs_at + 32;
const iq2_s_signs_at: u32 = iq_codes_at + 32;
const iq2_s_qh_at: u32 = iq_codes_at + 64;
const iq2_s_scales_at: u32 = iq2_s_qh_at + 8;
/// Bits of one grid byte, of the one extra index bit an IQ3_S grid entry is selected by, of the two
/// extra bits an IQ2_S entry is selected by, of one IQ3_XXS sign code and of the sub-block scale
/// field that shares the aux word with them. Units: bits.
const byte_bits: u32 = 8;
const byte_mask: u32 = 0xff;
const iq3s_extra_bit: u5 = 8;
const iq2s_extra_bits: u5 = 8;
const sign_code_bits: u5 = 7;
const sign_code_mask: u32 = 0x7f;
const scale_field_bits: u5 = 4;
const scale_field_mask: u32 = 0x0f; // in the 32-bit IQ3_XXS aux word
const scale_byte_mask: u8 = 0x0f; // the same field in one IQ3_S or IQ2_S scales byte
const scale_field_shift: u5 = 28;
/// The largest magnitude one grid byte of each grid reaches, one input quant reaches, and one 4-bit
/// sub-block scale field reaches. The IQ grids hold small magnitudes, each well below the 127 a Q8
/// quant reaches, and both factors multiply into one product. Units: quants.
const iq4_entry_max: i32 = 127; // abs of a kvalues_iq4nl entry
const iq3xxs_byte_max: i32 = 62; // widest byte of iq3xxs_grid
const iq3s_byte_max: i32 = 15; // widest byte of iq3s_grid
const iq2_byte_max: i32 = 43; // widest byte of iq2s_grid
const input_quant_max: i32 = 127; // abs of a Q8_0 or Q8_K quant, which is stored as i8
const scale_field_max: i32 = 31; // a scale is 2*field + 1, and the largest 4-bit field is 15
const iq4_scale_max: i32 = 32; // an IQ4 sub-block scale is field - 32, whose magnitude peaks at 32
/// The largest magnitude one group's integer sum reaches, and one block's field-weighted sum of
/// those groups. Every group's sum is a product of grid magnitudes and input quants, so both maxima
/// bound it. Units: quants.
const iq4_pair_sum_max: i32 = 2 * iq4_entry_max * input_quant_max; // 2 products of one code byte
const iq4_subblock_sum_max: i32 = subblock_elements * iq4_entry_max * input_quant_max; // 516128
const iq3_pair_sum_max: i32 = 2 * iq3_entry_bytes * iq3xxs_byte_max * input_quant_max;
const iq3_subblock_sum_max: i32 = iq3_pair_count * iq3_pair_sum_max; // one sub-block's 32 products
const iq2s_index_sum_max: i32 = iq2s_entry_bytes * iq2_byte_max * input_quant_max; // 8 products
const iq2s_half_sum_max: i32 = iq2s_index_count / 2 * iq2s_index_sum_max; // one nibble's indices
const iq4_block_sum_max: i32 = subblock_count * iq4_scale_max * iq4_subblock_sum_max;
const iq3_block_sum_max: i32 = subblock_count * scale_field_max * iq3_subblock_sum_max;
const iq2s_block_sum_max: i32 = subblock_count * 2 * scale_field_max * iq2s_half_sum_max;
/// Which input row a dot reads: Q8_0 for IQ4_NL, Q8_K for the four K-sized formats.
const Input = enum { q8_0, q8_k };

comptime {
    assert(iq4_nl_block_bytes == tensor_type_module.block_bytes(.iq4_nl));
    assert(iq4_xs_block_bytes == tensor_type_module.block_bytes(.iq4_xs));
    assert(iq3_xxs_block_bytes == tensor_type_module.block_bytes(.iq3_xxs));
    assert(iq3_s_block_bytes == tensor_type_module.block_bytes(.iq3_s));
    assert(iq2_s_block_bytes == tensor_type_module.block_bytes(.iq2_s));
    assert(q8_0_block_bytes == tensor_type_module.block_bytes(.q8_0));
    assert(scale_field_mask == scale_byte_mask); // one field, read from a word and from a byte
    assert(iq4_nl_elements == tensor_type_module.block_elements(.iq4_nl));
    assert(block_elements == tensor_type_module.block_elements(.iq3_xxs));
    assert(subblock_count * subblock_elements == block_elements);
    assert(2 * iq4_quant_bytes == subblock_elements); // one code byte stands for two elements
    assert(iq3_pair_count * 2 * iq3_entry_bytes == subblock_elements); // two grids per pair
    assert(iq2s_index_count * iq2s_entry_bytes == subblock_elements);
    // Each block is its fields, in the order the ggml structs lay them out, with no padding.
    assert(d_at + half_bytes + iq4_quant_bytes == iq4_nl_block_bytes); // sizeof(block_iq4_nl)
    assert(iq4_xs_quants_at + 128 == iq4_xs_block_bytes); // d, scales_h, scales_l, qs
    assert(iq_codes_at + 3 * block_elements / 8 == iq3_xxs_block_bytes); // d, then qs of 96 bytes
    assert(iq3_xxs_aux_at + subblock_count * aux_bytes == iq3_xxs_block_bytes); // aux ends the row
    assert(iq3_s_scales_at + 4 == iq3_s_block_bytes); // d, qs, qh, signs, scales
    assert(iq2_s_scales_at + subblock_count == iq2_s_block_bytes); // d, qs, qh, scales
    assert(iq2_s_signs_at + block_elements / 8 == iq2_s_qh_at); // ggml's `qs + QK_K/8` run
    assert(q8_0_block_bytes == half_bytes + iq4_nl_elements); // the f16 scale, then 32 quants
    assert(q8_k_scale_bytes + block_elements + 16 * half_bytes == q8_k_block_bytes);
    // The aux word of IQ3_XXS holds four sign codes and one scale field, and nothing else.
    assert(iq3_pair_count * sign_code_bits + scale_field_bits == 32);
    assert(tables.iq3xxs_grid.len == 1 << byte_bits); // one entry per code byte
    assert(tables.iq3s_grid.len == 2 << byte_bits); // the code byte plus its one qh bit
    assert(tables.iq2s_grid.len == 4 << byte_bits); // the code byte plus its two qh bits
    assert(iq3xxs_byte_max > iq3s_byte_max); // the IQ3 pair helper bounds itself by the wider grid
    // Every block sum the dots accumulate into one i32 fits it with room to spare.
    assert(iq4_block_sum_max <= std.math.maxInt(i32));
    assert(iq3_block_sum_max <= std.math.maxInt(i32));
    assert(iq2s_block_sum_max <= std.math.maxInt(i32));
    // One grid entry's elements are its bytes, least-significant byte first.
    assert(grid_byte(0x0404_0404, 0) == 4 and grid_byte(0x0404_0404, 3) == 4);
    assert(entry_byte(0x192b_0808_1908_2b08, 1) == 0x2b);
    // The three grid byte maxima above are the widest byte of the grid each one names. Their scans
    // walk every entry of all three grids, well past the default comptime branch quota.
    @setEvalBranchQuota(100_000);
    var widest_iq3: i32 = 0;
    for (tables.iq3xxs_grid) |entry| {
        for (0..iq3_entry_bytes) |byte| {
            widest_iq3 = @max(widest_iq3, grid_byte(entry, @intCast(byte)));
        }
    }
    assert(widest_iq3 == iq3xxs_byte_max);
    widest_iq3 = 0;
    for (tables.iq3s_grid) |entry| {
        for (0..iq3_entry_bytes) |byte| {
            widest_iq3 = @max(widest_iq3, grid_byte(entry, @intCast(byte)));
        }
    }
    assert(widest_iq3 == iq3s_byte_max);
    var widest_iq2: i32 = 0;
    for (tables.iq2s_grid) |entry| {
        for (0..iq2s_entry_bytes) |byte| {
            widest_iq2 = @max(widest_iq2, entry_byte(entry, @intCast(byte)));
        }
    }
    assert(widest_iq2 == iq2_byte_max);

    // The IQ4 and input bounds are the tables' own widest magnitudes, not guesses.
    var widest_iq4: i32 = 0;
    for (iq4.kvalues_iq4nl) |value| widest_iq4 = @max(widest_iq4, @abs(@as(i32, value)));
    assert(widest_iq4 == iq4_entry_max);
    assert(input_quant_max == @as(i32, std.math.maxInt(i8))); // an input quant is stored as i8
}

/// The magnitude byte `index` of a u32-packed IQ3 grid entry: ggml reads the grids as
/// `const uint8_t *`, so one entry's four elements are its bytes, least-significant byte first.
fn grid_byte(entry: u32, index: u3) i32 {
    const shift: u5 = @intCast(byte_bits * index);
    return @intCast((entry >> shift) & byte_mask);
}

/// The magnitude byte `index` of a u64-packed IQ2_S grid entry, read the same way.
fn entry_byte(entry: u64, index: u3) i32 {
    const shift: u6 = @intCast(byte_bits * index);
    return @intCast((entry >> shift) & byte_mask);
}

/// ggml's `signs & kmask_iq2xs[j] ? -1 : 1`: one bit of the group's sign byte flips the sign of one
/// element, it never scales it.
fn sign_factor(signs: u8, bit: u3) i32 {
    return if (signs & tables.kmask_iq2xs[bit] != 0) -1 else 1;
}

/// The integer sum of the eight products of one IQ3 index pair: the four magnitude bytes of each of
/// the two grid entries against the eight input quants the pair covers, each product flipped by the
/// sign bit of its own element. `element` is the first of the eight inside the input block that
/// starts at `input_at`.
fn iq3_pair_sum(
    first: u32,
    second: u32,
    input: []const u8,
    input_at: u64,
    element: u32,
    signs: u8,
) i32 {
    assert(element + 2 * iq3_entry_bytes <= block_elements); // the pair reads inside one block
    var sumi: i32 = 0;
    for (0..iq3_entry_bytes) |offset| {
        const byte: u3 = @intCast(offset);
        const at: u32 = @intCast(offset);
        assert(grid_byte(first, byte) <= iq3xxs_byte_max); // the bound every group sum rests on
        assert(grid_byte(second, byte) <= iq3xxs_byte_max);
        sumi += grid_byte(first, byte) * q8_k.q8k_quant(input, input_at, element + at) *
            sign_factor(signs, byte);
        sumi += grid_byte(second, byte) * q8_k.q8k_quant(input, input_at, element +
            iq3_entry_bytes + at) * sign_factor(signs, @intCast(offset + iq3_entry_bytes));
    }
    assert(sumi >= -iq3_pair_sum_max and sumi <= iq3_pair_sum_max);
    return sumi;
}

/// The integer sum of one IQ2_S index: its grid entry's eight magnitude bytes against the eight
/// input quants of its group, each flipped by that element's sign bit.
fn iq2s_index_sum(entry: u64, input: []const u8, input_at: u64, element: u32, signs: u8) i32 {
    assert(element + iq2s_entry_bytes <= block_elements); // the index reads inside one block
    var sumi: i32 = 0;
    for (0..iq2s_entry_bytes) |offset| {
        const byte: u3 = @intCast(offset);
        const at: u32 = @intCast(offset);
        assert(entry_byte(entry, byte) <= iq2_byte_max); // the bound every index sum rests on
        sumi += entry_byte(entry, byte) * q8_k.q8k_quant(input, input_at, element + at) *
            sign_factor(signs, byte);
    }
    assert(sumi >= -iq2s_index_sum_max and sumi <= iq2s_index_sum_max);
    return sumi;
}

/// The 9-bit IQ3_S index of one of the eight indices of a sub-block: the stored code byte plus the
/// grid's extra bit, which ggml takes as `(qh << (8-2*l)) & 256` for the first index of a pair and
/// `(qh << (7-2*l)) & 256` for the second -- bit `index` of the `qh` byte, one bit per index.
fn iq3s_index(code: u8, high_bits: u8, index: u3) u32 {
    const extra: u32 = (@as(u32, high_bits) >> index) & 1;
    const result: u32 = code | (extra << iq3s_extra_bit);
    assert(result < tables.iq3s_grid.len); // one entry per 9-bit index
    assert(extra << iq3s_extra_bit == result - code); // the bit joins above the stored code
    return result;
}

/// The 10-bit IQ2_S index of sub-block index `index`: the stored code byte plus the two grid bits
/// ggml takes as `(qh << (8-2*l)) & 0x300`, bits `2*index` and `2*index+1` of the `qh` byte.
fn iq2s_index(code: u8, high_bits: u8, index: u2) u32 {
    const shift: u5 = @intCast(2 * @as(u32, index));
    const extra: u32 = (@as(u32, high_bits) >> shift) & 3;
    const result: u32 = code | (extra << iq2s_extra_bits);
    assert(result < tables.iq2s_grid.len); // one entry per 10-bit index
    assert(extra << iq2s_extra_bits == result - code); // the two bits join above the stored code
    return result;
}

/// The integer dot of the two elements one IQ4 code byte stands for: the table entries of its low
/// and high nibble against the input quants of elements `element` and `element + 16` of the input
/// block that starts at `input_at` -- ggml's `sumi1` and `sumi2` terms.
fn iq4_pair(
    code: u8,
    input: []const u8,
    input_at: u64,
    element: u64,
    comptime kind: Input,
) i32 {
    const low: u4 = @truncate(code);
    const high: u4 = @truncate(code >> iq4.scale_low_bits);
    const low_value: i32 = iq4.kvalues_iq4nl[low];
    const high_value: i32 = iq4.kvalues_iq4nl[high];
    assert(@abs(low_value) <= iq4_entry_max and @abs(high_value) <= iq4_entry_max);
    if (kind == .q8_0) {
        assert(element + half_subblock_elements < iq4_nl_elements); // both elements in one block
        return low_value * q8_0.block_quant(input, input_at, element) +
            high_value * q8_0.block_quant(input, input_at, element + half_subblock_elements);
    }
    assert(element + half_subblock_elements < block_elements); // both in one Q8_K block
    return low_value * q8_k.q8k_quant(input, input_at, @intCast(element)) +
        high_value * q8_k.q8k_quant(input, input_at, @intCast(element + half_subblock_elements));
}

/// The element a sub-block starts at inside one K-sized block, and the element an index pair or an
/// index of that sub-block starts at. Units: elements.
fn subblock_at(sub: anytype) u32 {
    const index: u32 = @intCast(sub);
    return subblock_elements * index;
}

fn pair_at(value: anytype) u32 {
    return @intCast(value);
}

fn index_at(value: anytype) u32 {
    return @intCast(value);
}

/// The f16 `d` of the weight block that starts at `at`.
fn weight_scale(row: []const u8, at: u64) f32 {
    return float.f16_to_f32(std.mem.readInt(u16, row[at + d_at ..][0..half_bytes], .little));
}

/// The dot of one row of IQ4_NL weight blocks with the Q8_0 input row that covers it: 32
/// elements at a time, the two nibble halves of each code byte summed as integers, then
/// multiplied once by the product of the two block scales.
pub fn dot_iq4_nl_q8_0(row: []const u8, input: []const u8) f32 {
    assert(row.len % iq4_nl_block_bytes == 0); // a cut block is not a row
    assert(input.len == @divExact(row.len, iq4_nl_block_bytes) * q8_0_block_bytes); // one Q8_0 each

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, iq4_nl_block_bytes)) |block| {
        const at: u64 = block * iq4_nl_block_bytes;
        const y_at: u64 = block * q8_0_block_bytes;
        const d: f32 = q8_0.block_scale(input, y_at) * weight_scale(row, at);
        var sumi: i32 = 0;
        for (0..iq4_quant_bytes) |index| {
            sumi += iq4_pair(row[at + iq4_nl_quants_at + index], input, y_at, index, .q8_0);
        }
        assert(sumi >= -iq4_subblock_sum_max and sumi <= iq4_subblock_sum_max); // 32 code nibbles
        sumf += d * @as(f32, @floatFromInt(sumi));
    }
    return sumf;
}

/// The dot of one row of IQ4_XS weight blocks with the Q8_K input row that covers it: eight
/// sub-blocks of 32 elements, each priced by the 6-bit code its nibble of `scales_l` and the
/// pair of `scales_h` give, offset by 32 so the code can be negative, times the block's `d`
/// and the input's f32 scale.
pub fn dot_iq4_xs_q8_K(row: []const u8, input: []const u8) f32 {
    assert(row.len % iq4_xs_block_bytes == 0); // a cut block is not a row
    assert(input.len == @divExact(row.len, iq4_xs_block_bytes) * q8_k_block_bytes); // one Q8_K each

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, iq4_xs_block_bytes)) |block| {
        const at: u64 = block * iq4_xs_block_bytes;
        const y_at: u64 = block * q8_k_block_bytes;
        const d4d8: f32 = weight_scale(row, at) * q8_k.q8k_scale(input, y_at);
        const scales_l: *const [scales_l_bytes]u8 = row[at + iq4_scales_l_at ..][0..scales_l_bytes];
        const scales_h: u16 = std.mem.readInt(
            u16,
            row[at + iq4_scales_h_at ..][0..scales_h_bytes],
            .little,
        );
        for (0..subblock_count) |sub| {
            const code = iq4.scale_code(@intCast(sub), scales_l, scales_h);
            const scale: f32 = d4d8 * @as(f32, @floatFromInt(@as(i32, code) - iq4.scale_bias));
            var sumi: i32 = 0;
            for (0..iq4_quant_bytes) |index| {
                sumi += iq4_pair(
                    // ggml's `qs += 16`: the sub-block's own 16 code bytes follow the last's.
                    row[at + iq4_xs_quants_at + iq4_quant_bytes * sub + index],
                    input,
                    y_at,
                    subblock_elements * sub + index,
                    .q8_k,
                );
            }
            assert(sumi >= -iq4_subblock_sum_max and sumi <= iq4_subblock_sum_max);
            sumf += scale * @as(f32, @floatFromInt(sumi));
        }
    }
    return sumf;
}

/// The dot of one row of IQ3_XXS weight blocks with the Q8_K input row that covers it: two grid
/// entries per index pair, their magnitudes unsigned and their signs kept in the aux word's four
/// 7-bit codes, each sub-block priced by the aux word's top 4 bits as `2*field + 1`, and the whole
/// row scaled by 1/4 at the end.
pub fn dot_iq3_xxs_q8_K(row: []const u8, input: []const u8) f32 {
    assert(row.len % iq3_xxs_block_bytes == 0); // a cut block is not a row
    assert(input.len ==
        @divExact(row.len, iq3_xxs_block_bytes) * q8_k_block_bytes); // one Q8_K each

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, iq3_xxs_block_bytes)) |block| {
        const at: u64 = block * iq3_xxs_block_bytes;
        const y_at: u64 = block * q8_k_block_bytes;
        const d: f32 = weight_scale(row, at) * q8_k.q8k_scale(input, y_at);
        var bsum: i32 = 0;
        for (0..subblock_count) |sub| {
            const aux_at = at + iq3_xxs_aux_at + sub * aux_bytes;
            const aux: u32 = std.mem.readInt(u32, row[aux_at..][0..aux_bytes], .little);
            const field: i32 = @as(i32, @intCast((aux >> scale_field_shift) & scale_field_mask));
            var sumi: i32 = 0;
            for (0..iq3_pair_count) |pair| {
                const signs: u8 = tables.ksigns_iq2xs[
                    (aux >> @intCast(sign_code_bits * pair_at(pair))) & sign_code_mask
                ];
                const code_at = at + iq_codes_at + sub * (2 * iq3_pair_count) + 2 * pair;
                const first = subblock_at(sub) + 2 * iq3_entry_bytes * pair_at(pair);
                sumi += iq3_pair_sum(
                    tables.iq3xxs_grid[row[code_at]],
                    tables.iq3xxs_grid[row[code_at + 1]],
                    input,
                    y_at,
                    first,
                    signs,
                );
            }
            assert(sumi >= -iq3_subblock_sum_max and sumi <= iq3_subblock_sum_max);
            bsum += sumi * (2 * field + 1);
        }
        assert(bsum >= -iq3_block_sum_max and bsum <= iq3_block_sum_max);
        sumf += d * @as(f32, @floatFromInt(bsum));
    }
    return 0.25 * sumf; // once for the row, as the C's 0.25f is
}

/// The dot of one row of IQ3_S weight blocks with the Q8_K input row that covers it: two sub-blocks
/// share one scales byte, each index carries one bit of the `qh` byte as the grid's 9th bit,
/// and the signs are stored bytes rather than a table lookup. IQ3_S ends without the trailing
/// factor IQ3_XXS and IQ2_S end with, as its two `*_generic` kernels do.
pub fn dot_iq3_s_q8_K(row: []const u8, input: []const u8) f32 {
    assert(row.len % iq3_s_block_bytes == 0); // a cut block is not a row
    assert(input.len == @divExact(row.len, iq3_s_block_bytes) * q8_k_block_bytes); // one Q8_K each

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, iq3_s_block_bytes)) |block| {
        const at: u64 = block * iq3_s_block_bytes;
        const y_at: u64 = block * q8_k_block_bytes;
        const d: f32 = weight_scale(row, at) * q8_k.q8k_scale(input, y_at);
        var bsum: i32 = 0;
        for (0..subblock_count) |sub| {
            const field: u8 = row[at + iq3_s_scales_at + sub / 2];
            const nibble: u8 =
                if (sub % 2 == 0) field & scale_byte_mask else field >> scale_field_bits;
            const scale: i32 = 2 * @as(i32, nibble) + 1;
            const qh: u8 = row[at + iq3_s_qh_at + sub];
            var sumi: i32 = 0;
            for (0..iq3_pair_count) |pair| {
                const code_at: u32 = @intCast(sub * (2 * iq3_pair_count) + 2 * pair);
                const first = subblock_at(sub) + 2 * iq3_entry_bytes * pair_at(pair);
                sumi += iq3_pair_sum(
                    tables.iq3s_grid[
                        iq3s_index(
                            row[at + iq_codes_at + code_at],
                            qh,
                            @intCast(2 * pair),
                        )
                    ],
                    tables.iq3s_grid[
                        iq3s_index(
                            row[at + iq_codes_at + code_at + 1],
                            qh,
                            @intCast(2 * pair + 1),
                        )
                    ],
                    input,
                    y_at,
                    first,
                    row[at + iq3_s_signs_at + sub * iq3_pair_count + pair],
                );
            }
            assert(sumi >= -iq3_subblock_sum_max and sumi <= iq3_subblock_sum_max);
            bsum += sumi * scale;
        }
        assert(bsum >= -iq3_block_sum_max and bsum <= iq3_block_sum_max);
        sumf += d * @as(f32, @floatFromInt(bsum));
    }
    return sumf;
}

/// The dot of one row of IQ2_S weight blocks with the Q8_K input row that covers it: four grid
/// indices per sub-block, each selected by two bits of the `qh` byte, its eight magnitudes
/// unsigned and its signs the stored bytes that follow the codes, the two halves of a
/// sub-block priced by the two nibbles of its scales byte, and the whole row scaled by 1/8
/// at the end.
pub fn dot_iq2_s_q8_K(row: []const u8, input: []const u8) f32 {
    assert(row.len % iq2_s_block_bytes == 0); // a cut block is not a row
    assert(input.len == @divExact(row.len, iq2_s_block_bytes) * q8_k_block_bytes); // one Q8_K each

    var sumf: f32 = 0.0;
    for (0..@divExact(row.len, iq2_s_block_bytes)) |block| {
        const at: u64 = block * iq2_s_block_bytes;
        const y_at: u64 = block * q8_k_block_bytes;
        const d: f32 = weight_scale(row, at) * q8_k.q8k_scale(input, y_at);
        var bsum: i32 = 0;
        for (0..subblock_count) |sub| {
            const qh: u8 = row[at + iq2_s_qh_at + sub]; // ggml's qh[ib32]: one byte per sub-block
            const scales: u8 = row[at + iq2_s_scales_at + sub];
            var first_sum: i32 = 0;
            var second_sum: i32 = 0;
            for (0..iq2s_index_count) |index| {
                const code_at: u32 = @intCast(sub * iq2s_index_count + index);
                const entry: u64 = tables.iq2s_grid[
                    iq2s_index(
                        row[at + iq_codes_at + code_at],
                        qh,
                        @intCast(index),
                    )
                ];
                const first = subblock_at(sub) + iq2s_entry_bytes * index_at(index);
                const sumi = iq2s_index_sum(
                    entry,
                    input,
                    y_at,
                    first,
                    row[at + iq2_s_signs_at + code_at],
                );
                if (index < iq2s_index_count / 2) first_sum += sumi else second_sum += sumi;
            }
            // ggml's `ls1 = 1 + 2*(scales & 0xf)` and `ls2 = 1 + 2*(scales >> 4)`: one byte prices
            // the two halves of the sub-block.
            const first_scale: i32 = 1 + 2 * @as(i32, @intCast(scales & scale_byte_mask));
            const second_scale: i32 = 1 + 2 * @as(i32, @intCast(scales >> scale_field_bits));
            assert(first_sum >= -iq2s_half_sum_max and first_sum <= iq2s_half_sum_max);
            assert(second_sum >= -iq2s_half_sum_max and second_sum <= iq2s_half_sum_max);
            bsum += first_scale * first_sum + second_scale * second_sum;
        }
        assert(bsum >= -iq2s_block_sum_max and bsum <= iq2s_block_sum_max);
        sumf += d * @as(f32, @floatFromInt(bsum));
    }
    return 0.125 * sumf; // once for the row, as the C's 0.125f is
}

// Test helper: the stored bytes of one u16 and one u32, little-endian as every block keeps them.
fn u16_bytes(stored: u16) [half_bytes]u8 {
    return .{ @truncate(stored), @truncate(stored >> byte_bits) };
}

fn u32_bytes(bits: u32) [q8_k_scale_bytes]u8 {
    return .{ @truncate(bits), @truncate(bits >> 8), @truncate(bits >> 16), @truncate(bits >> 24) };
}

// Test helper: the all-zero field each fixture starts from, named by the field it fills.
const zero_nl_codes: [iq4_quant_bytes]u8 = @splat(0); // 16 IQ4_NL code bytes
const zero_xs_codes: [128]u8 = @splat(0); // 128 IQ4_XS code bytes
const zero_iq3_codes: [64]u8 = @splat(0); // 64 IQ3_XXS and IQ3_S code bytes
const zero_iq2_codes: [iq2s_index_count * subblock_count]u8 = @splat(0); // 32 IQ2_S code bytes
const zero_scales_l: [scales_l_bytes]u8 = @splat(0); // IQ4_XS scales_l
const zero_iq3_s_scales: [4]u8 = @splat(0); // one byte per two IQ3_S sub-blocks
const zero_iq2_s_scales: [subblock_count]u8 = @splat(0); // one byte per IQ2_S sub-block
const zero_qh: [subblock_count]u8 = @splat(0); // one byte per sub-block, of IQ3_S and of IQ2_S
const zero_iq3_signs: [subblock_count * iq3_pair_count]u8 = @splat(0); // one per IQ3_S index pair
const zero_aux: [subblock_count * aux_bytes]u8 = @splat(0); // 8 IQ3_XXS aux words
const zero_k_sums: [q8_k_block_bytes - q8_k_scale_bytes - block_elements]u8 = @splat(0); // `bsums`

// Test helper: the f16 and f32 scales the fixtures store. Units: quant steps.
const f16_one: u16 = 0x3C00; // 1.0
const f16_half: u16 = 0x3800; // 0.5
const f16_two: u16 = 0x4000; // 2.0
const f32_one_bits: u32 = 0x3F80_0000; // 1.0f

// Test helper: one weight block of each format, laid out in the field order the asserts above pin.
fn iq4_nl_block(d: u16, codes: [iq4_quant_bytes]u8) [iq4_nl_block_bytes]u8 {
    return u16_bytes(d) ++ codes;
}

fn iq4_xs_block(d: u16, sh: u16, sl: [scales_l_bytes]u8, cs: [128]u8) [iq4_xs_block_bytes]u8 {
    return u16_bytes(d) ++ u16_bytes(sh) ++ sl ++ cs;
}

fn iq3_xxs_block(d: u16, cs: [64]u8, aux: [subblock_count * aux_bytes]u8) [iq3_xxs_block_bytes]u8 {
    return u16_bytes(d) ++ cs ++ aux;
}

fn iq3_s_block(d: u16, cs: [64]u8, qh: [8]u8, sg: [32]u8, sc: [4]u8) [iq3_s_block_bytes]u8 {
    return u16_bytes(d) ++ cs ++ qh ++ sg ++ sc;
}

fn iq2_s_block(d: u16, cs: [32]u8, sg: [32]u8, qh: [8]u8, sc: [8]u8) [iq2_s_block_bytes]u8 {
    return u16_bytes(d) ++ cs ++ sg ++ qh ++ sc;
}

// Test helper: the input row of each kind: one Q8_0 block, one Q8_K block with its `bsums` zeroed
// (no dot of this file reads them). The two quant rows store scale 1.0 with quants 1 and 2, so they
// dequantize to an all-ones and an all-twos row, and two input blocks of one row can differ.
fn q8_0_row(scale: u16, quants: [iq4_nl_elements]i8) [q8_0_block_bytes]u8 {
    return u16_bytes(scale) ++ @as([iq4_nl_elements]u8, @bitCast(quants));
}

fn q8_k_row(scale_bits: u32, quants: [block_elements]i8) [q8_k_block_bytes]u8 {
    return u32_bytes(scale_bits) ++ @as([block_elements]u8, @bitCast(quants)) ++ zero_k_sums;
}

const ones_nl: [iq4_nl_elements]i8 = @splat(1);
const ones_k: [block_elements]i8 = @splat(1);
const twos_nl: [iq4_nl_elements]i8 = @splat(2);
const twos_k: [block_elements]i8 = @splat(2);

// The one-block dot of each format with the all-ones input: code 0 stands for one grid entry per
// sub-block, every sub-block is priced by scale field 0, and IQ3_XXS and IQ2_S take 1/4 and 1/8 out
// of the row. Each expected value is that format's table entry times its element count, times the
// scale code 0 gives and the row factor where the format has one.
test "one block of each IQ format dotted with the all-ones input row" {
    assert(iq4.kvalues_iq4nl[0] == -127); // the entry every IQ4 code-0 element reads
    assert(tables.iq3xxs_grid[0] == 0x0404_0404); // four bytes of 4 per IQ3_XXS index pair
    assert(tables.iq3s_grid[0] == 0x0101_0101); // four bytes of 1 per IQ3_S index pair
    assert(tables.iq2s_grid[0] == 0x0808_0808_0808_0808); // eight bytes of 8 per IQ2_S index
    assert(tables.ksigns_iq2xs[0] == 0); // sign code 0 flips nothing

    const nl_input = q8_0_row(f16_one, ones_nl);
    const k_input = q8_k_row(f32_one_bits, ones_k);

    // 32 elements of -127 in the one IQ4_NL block; 8 sub-blocks of that, each scaled by 0 - 32.
    const nl = iq4_nl_block(f16_one, zero_nl_codes);
    assert(dot_iq4_nl_q8_0(&nl, &nl_input) == -4064.0);
    const xs = iq4_xs_block(f16_one, 0, zero_scales_l, zero_xs_codes);
    assert(dot_iq4_xs_q8_K(&xs, &k_input) == 1_040_384.0);
    // 32 elements of 4 per IQ3_XXS sub-block, of 1 per IQ3_S sub-block, of 8 per IQ2_S sub-block.
    const xxs = iq3_xxs_block(f16_one, zero_iq3_codes, zero_aux);
    assert(dot_iq3_xxs_q8_K(&xxs, &k_input) == 256.0);
    const s3 = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    assert(dot_iq3_s_q8_K(&s3, &k_input) == 256.0);
    const s2 = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    assert(dot_iq2_s_q8_K(&s2, &k_input) == 256.0);
}

// The same fixture block put last and first in a row of two, the other block's `d` zero so it
// contributes nothing, and the second input block's quants doubled: a dot that priced every block
// from block 0, that stopped short of the last block, or that read block 0's input row twice,
// answers the other value.
test "the last block of a row of two is dotted with its own input, and so is the first" {
    const nl_a = q8_0_row(f16_one, ones_nl);
    const nl_b = q8_0_row(f16_one, twos_nl);
    const k_a = q8_k_row(f32_one_bits, ones_k);
    const k_b = q8_k_row(f32_one_bits, twos_k);

    const nl = iq4_nl_block(f16_one, zero_nl_codes);
    const nl_zero = iq4_nl_block(0, zero_nl_codes);
    assert(dot_iq4_nl_q8_0(&nl_zero ++ &nl, &nl_a ++ &nl_b) == -8128.0); // 2 * -4064
    assert(dot_iq4_nl_q8_0(&nl ++ &nl_zero, &nl_a ++ &nl_b) == -4064.0);

    const xs = iq4_xs_block(f16_one, 0, zero_scales_l, zero_xs_codes);
    const xs_zero = iq4_xs_block(0, 0, zero_scales_l, zero_xs_codes);
    assert(dot_iq4_xs_q8_K(&xs_zero ++ &xs, &k_a ++ &k_b) == 2_080_768.0); // 2 * 1040384
    assert(dot_iq4_xs_q8_K(&xs ++ &xs_zero, &k_a ++ &k_b) == 1_040_384.0);

    const xxs = iq3_xxs_block(f16_one, zero_iq3_codes, zero_aux);
    const xxs_zero = iq3_xxs_block(0, zero_iq3_codes, zero_aux);
    assert(dot_iq3_xxs_q8_K(&xxs_zero ++ &xxs, &k_a ++ &k_b) == 512.0); // 2 * 256
    assert(dot_iq3_xxs_q8_K(&xxs ++ &xxs_zero, &k_a ++ &k_b) == 256.0);

    const s3 = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    const s3_zero = iq3_s_block(0, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    assert(dot_iq3_s_q8_K(&s3_zero ++ &s3, &k_a ++ &k_b) == 512.0);
    assert(dot_iq3_s_q8_K(&s3 ++ &s3_zero, &k_a ++ &k_b) == 256.0);

    const s2 = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    const s2_zero = iq2_s_block(0, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    assert(dot_iq2_s_q8_K(&s2_zero ++ &s2, &k_a ++ &k_b) == 512.0);
    assert(dot_iq2_s_q8_K(&s2 ++ &s2_zero, &k_a ++ &k_b) == 256.0);
}

// A row of four blocks per format, their `d`s different and the last block's scale fields
// set: every block prices its own sub-blocks with its own `d` and its own scale bytes.
test "a row of four blocks scales each block by its own d and its own sub-block scales" {
    var nl_input: [4 * q8_0_block_bytes]u8 = undefined;
    var k_input: [4 * q8_k_block_bytes]u8 = undefined;
    for (0..4) |i| {
        const nl_row = q8_0_row(f16_one, ones_nl);
        const k_row = q8_k_row(f32_one_bits, ones_k);
        nl_input[i * q8_0_block_bytes ..][0..q8_0_block_bytes].* = nl_row;
        k_input[i * q8_k_block_bytes ..][0..q8_k_block_bytes].* = k_row;
    }

    const nl_a = iq4_nl_block(f16_one, zero_nl_codes);
    const nl_b = iq4_nl_block(f16_two, zero_nl_codes);
    const nl_c = iq4_nl_block(f16_half, zero_nl_codes);
    const nl_d = iq4_nl_block(f16_one, zero_nl_codes);
    const four_nl = &nl_a ++ &nl_b ++ &nl_c ++ &nl_d;
    assert(dot_iq4_nl_q8_0(four_nl, &nl_input) == -18_288.0); // -4064 * 4.5

    // The third block's first sub-block carries scale code 1 rather than 0, so it scales by -31.
    var xs_l: [scales_l_bytes]u8 = zero_scales_l;
    xs_l[0] = 1;
    const xs_a = iq4_xs_block(f16_one, 0, zero_scales_l, zero_xs_codes);
    const xs_b = iq4_xs_block(f16_two, 0, zero_scales_l, zero_xs_codes);
    const xs_c = iq4_xs_block(f16_one, 0, xs_l, zero_xs_codes);
    const xs_d = iq4_xs_block(f16_half, 0, zero_scales_l, zero_xs_codes);
    assert(dot_iq4_xs_q8_K(&xs_a ++ &xs_b ++ &xs_c ++ &xs_d, &k_input) == 4_677_664.0);
    // 1040384 + 2080768 + (125984 + 7*130048) + 520192

    // The last block's first aux word prices its first sub-block by 2*15+1. The aux word is
    // little-endian, so its scale field is the 4th byte and its first sign code the 1st.
    var xxs_aux: [subblock_count * aux_bytes]u8 = zero_aux;
    xxs_aux[3] = 0xF0;
    const xxs_a = iq3_xxs_block(f16_one, zero_iq3_codes, zero_aux);
    const xxs_b = iq3_xxs_block(f16_two, zero_iq3_codes, zero_aux);
    const xxs_c = iq3_xxs_block(f16_half, zero_iq3_codes, zero_aux);
    const xxs_d = iq3_xxs_block(f16_one, zero_iq3_codes, xxs_aux);
    assert(dot_iq3_xxs_q8_K(&xxs_a ++ &xxs_b ++ &xxs_c ++ &xxs_d, &k_input) == 2112.0);
    // 0.25 * (1024 + 2048 + 512 + (31*128 + 7*128))

    var s3_scales: [4]u8 = zero_iq3_s_scales;
    s3_scales[0] = 0xFF; // sub-blocks 0 and 1 of the last block price by 2*15+1
    const s3_a = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    const s3_b = iq3_s_block(f16_two, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    const s3_c = iq3_s_block(f16_half, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    const s3_d = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, zero_iq3_signs, s3_scales);
    assert(dot_iq3_s_q8_K(&s3_a ++ &s3_b ++ &s3_c ++ &s3_d, &k_input) == 3072.0);
    // 256 + 512 + 128 + (2*31*32 + 6*32)

    var s2_scales: [subblock_count]u8 = zero_iq2_s_scales;
    s2_scales[0] = 0xFF; // sub-block 0 of the last block prices both halves by 2*15+1
    const s2_a = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    const s2_b = iq2_s_block(f16_two, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    const s2_c = iq2_s_block(f16_half, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    const s2_d = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, zero_qh, s2_scales);
    assert(dot_iq2_s_q8_K(&s2_a ++ &s2_b ++ &s2_c ++ &s2_d, &k_input) == 2112.0);
    // 0.125 * (2048 + 4096 + 1024 + (2*31*128 + 7*256))
}

// The low nibble of an IQ4 code byte stands for the first element of the sub-block, and the high
// nibble for the element 16 places later: the two elements' input quants differ, so swapping the
// nibbles reads a different pair of products.
test "an IQ4 code byte's low nibble is the first element of its pair and its high nibble the 17th" {
    assert(iq4.kvalues_iq4nl[1] == -104 and iq4.kvalues_iq4nl[2] == -83);
    var nl_quants: [iq4_nl_elements]i8 = @splat(0);
    var k_quants: [block_elements]i8 = @splat(0);
    nl_quants[0] = 2; // the low nibble's element
    nl_quants[16] = 3; // the high nibble's element
    k_quants[0] = 2;
    k_quants[16] = 3;
    var nl_codes: [iq4_quant_bytes]u8 = zero_nl_codes;
    nl_codes[0] = 0x12; // low nibble 2, high nibble 1
    const nl = iq4_nl_block(f16_one, nl_codes);
    assert(dot_iq4_nl_q8_0(&nl, &q8_0_row(f16_one, nl_quants)) == -478.0); // -83*2 + -104*3

    var xs_codes: [128]u8 = zero_xs_codes;
    xs_codes[0] = 0x12;
    const xs = iq4_xs_block(f16_one, 0, zero_scales_l, xs_codes);
    // The first sub-block's sum of -478 times its scale of -32; the other seven read zero quants.
    assert(dot_iq4_xs_q8_K(&xs, &q8_k_row(f32_one_bits, k_quants)) == 15_296.0);
}

// The four 7-bit sign codes of an IQ3_XXS aux word each stand for one index pair, and its
// top 4 bits price only their own sub-block: sign code 1 flips the pair's elements 0 and 7,
// and scale field 1 prices sub-block 0 alone.
test "an IQ3_XXS sign code flips its own pair's elements and its scale field prices one sub-block" {
    assert(tables.ksigns_iq2xs[1] == 0x81); // the entry that flips bits 0 and 7
    const k_input = q8_k_row(f32_one_bits, ones_k);
    var aux: [subblock_count * aux_bytes]u8 = zero_aux;
    aux[0] = 0x01; // sign code of pair 0 of sub-block 0
    // Pair 0 of sub-block 0 drops to (-4+4+4+4) and (4+4+4-4) for 16 instead of 32; its 3
    // other pairs and the 7 other sub-blocks keep their 32 and their 128.
    const signs_row = iq3_xxs_block(f16_one, zero_iq3_codes, aux);
    assert(dot_iq3_xxs_q8_K(&signs_row, &k_input) == 252.0); // 0.25 * (112 + 7*128)
    aux[3] = 0x10; // the scale field of that same sub-block: 2*1+1
    const field_row = iq3_xxs_block(f16_one, zero_iq3_codes, aux);
    assert(dot_iq3_xxs_q8_K(&field_row, &k_input) == 308.0); // 0.25 * (3*112 + 7*128)
}

// The `qh` bytes select one grid entry per index: IQ3_S one bit per index, IQ2_S two bits
// per index, and one byte per sub-block, so a fixture that sets sub-block 0's byte alone
// changes that sub-block alone. Each entry's bytes differ from code 0's.
test "the qh byte adds one bit per IQ3_S index to the grid entry" {
    assert(tables.iq3s_grid[256] == 0x0509_0507); // code 0 with index 0's extra bit set
    const k_input = q8_k_row(f32_one_bits, ones_k);

    var s3_qh: [subblock_count]u8 = zero_qh;
    s3_qh[0] = 0x01; // sub-block 0: pair 0's low index takes qh bit 0, its high index bit 1
    const s3 = iq3_s_block(f16_one, zero_iq3_codes, s3_qh, zero_iq3_signs, zero_iq3_s_scales);
    assert(dot_iq3_s_q8_K(&s3, &k_input) == 278.0);
    // (7+5+9+5) plus (1+1+1+1) for pair 0's 26+4, the 3 other pairs of 8 each, 7 sub-blocks of 32.
}

test "the qh byte adds two bits per IQ2_S index to the grid entry" {
    assert(tables.iq2s_grid[768] == 0x192b_0808_1908_2b08); // code 0 with index 0's two extra bits
    var s2_qh: [subblock_count]u8 = zero_qh;
    s2_qh[0] = 0x03; // sub-block 0: index 0 takes qh bits 0 and 1
    const s2 = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, s2_qh, zero_iq2_s_scales);
    assert(dot_iq2_s_q8_K(&s2, &q8_k_row(f32_one_bits, ones_k)) == 269.0);
    // 8+43+8+25+8+8+43+25 of entry 768, 3 more indices of 64, and 7 more sub-blocks of 256.
}

// The sign bytes sit where each format stores them and flip only the elements of their own
// index, and one scales byte prices only its own half of the sub-block.
test "the stored sign bytes flip their own index's elements and one scales byte prices one half" {
    assert(tables.kmask_iq2xs[0] == 0x01); // sign bit 0 of a stored sign byte
    var s3_signs: [subblock_count * iq3_pair_count]u8 = zero_iq3_signs;
    s3_signs[0] = 0x01; // pair 0 of sub-block 0, element 0
    var s3_scales: [4]u8 = zero_iq3_s_scales;
    s3_scales[0] = 0x10; // sub-block 0 by 2*0+1, sub-block 1 by 2*1+1
    var s3_quants: [block_elements]i8 = @splat(0);
    s3_quants[0] = 1; // element 0 of sub-block 0, the flipped one
    s3_quants[32] = 1; // element 0 of sub-block 1, whose sign byte is signs[4] and is clear
    const s3 = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, s3_signs, s3_scales);
    assert(dot_iq3_s_q8_K(&s3, &q8_k_row(f32_one_bits, s3_quants)) == 2.0); // -1*1 and +1*3

    // IQ2_S stores its sign bytes after the 32 code bytes: setting the first one negates all eight
    // elements of index 0, and the low nibble of scales byte 0 prices indices 0 and 1 by 2*1+1.
    var s2_signs: [iq2s_index_count * subblock_count]u8 = zero_iq3_signs;
    s2_signs[0] = 0xFF;
    var s2_scales: [subblock_count]u8 = zero_iq2_s_scales;
    s2_scales[0] = 0x01;
    var s2_quants: [block_elements]i8 = @splat(0);
    s2_quants[0] = 1;
    const s2 = iq2_s_block(f16_one, zero_iq2_codes, s2_signs, zero_qh, s2_scales);
    assert(dot_iq2_s_q8_K(&s2, &q8_k_row(f32_one_bits, s2_quants)) == -3.0); // -8*3, then 1/8
}

// The bytes of sub-block 3 are read for sub-block 3: its code bytes, its scale fields, its
// `qh` byte and its sign bytes each move the row's price, which a dot that priced every
// sub-block from sub-block 0's bytes answers differently. Every other sub-block stays at
// code 0 and field 0.
test "sub-block 3 is priced by its own code bytes, scale fields, qh byte and sign bytes" {
    const k_input = q8_k_row(f32_one_bits, ones_k);

    // IQ4_XS keeps 16 code bytes per sub-block, so this byte moves elements 101 and 117 from
    // kvalues 0 to kvalues 2 and 1: 67 more. Its scale code 63 prices that sub-block by 31
    // and every other sub-block by -32, so the byte cannot be read at sub-block 0 for the
    // same answer. `scales_l` holds two 4-bit low halves per byte and `scales_h` two bits
    // per sub-block, so sub-block 3 is the high nibble of the 2nd byte and bits 6 and 7.
    var xs_codes: [128]u8 = zero_xs_codes;
    xs_codes[16 * 3 + 5] = 0x12;
    var xs_l: [scales_l_bytes]u8 = zero_scales_l;
    xs_l[1] = 0xF0;
    const xs_h: u16 = 0x00C0;
    const xs_at_3 = iq4_xs_block(f16_one, xs_h, xs_l, xs_codes);
    assert(dot_iq4_xs_q8_K(&xs_at_3, &k_input) == 786_429.0); // 31 * -3997 + 7 * -32 * -4064

    // IQ3_XXS keeps one aux word per sub-block: the scale field of the 4th word prices only
    // sub-block 3, and its first sign code flips two of that sub-block's elements.
    var xxs_aux: [subblock_count * aux_bytes]u8 = zero_aux;
    xxs_aux[3 * aux_bytes + 3] = 0x10;
    const xxs_field = iq3_xxs_block(f16_one, zero_iq3_codes, xxs_aux);
    assert(dot_iq3_xxs_q8_K(&xxs_field, &k_input) == 320.0); // 0.25 * (7*128 + 3*128)
    xxs_aux[3 * aux_bytes] = 0x01;
    const xxs_sign = iq3_xxs_block(f16_one, zero_iq3_codes, xxs_aux);
    assert(dot_iq3_xxs_q8_K(&xxs_sign, &k_input) == 308.0); // 0.25 * (7*128 + 3*112)

    // IQ3_S: one `qh` byte, one scales byte and one signs byte per sub-block.
    var s3_qh: [subblock_count]u8 = zero_qh;
    s3_qh[3] = 0x01; // index 0 of sub-block 3 reads grid entry 256
    const s3_grid = iq3_s_block(f16_one, zero_iq3_codes, s3_qh, zero_iq3_signs, zero_iq3_s_scales);
    assert(dot_iq3_s_q8_K(&s3_grid, &k_input) == 278.0); // 7*32 + 26 + 7*4
    var s3_scales: [4]u8 = zero_iq3_s_scales;
    s3_scales[1] = 0x10; // the high nibble of the 2nd scales byte prices sub-block 3
    const s3_scale = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, zero_iq3_signs, s3_scales);
    assert(dot_iq3_s_q8_K(&s3_scale, &k_input) == 320.0); // 7*32 + 3*32
    var s3_signs: [subblock_count * iq3_pair_count]u8 = zero_iq3_signs;
    s3_signs[3 * iq3_pair_count] = 0x01; // element 0 of sub-block 3
    const s3_sign = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, s3_signs, zero_iq3_s_scales);
    assert(dot_iq3_s_q8_K(&s3_sign, &k_input) == 254.0); // 8*32 - 2 for one flipped product

    // IQ2_S: one `qh` byte, one scales byte and four signs bytes per sub-block.
    var s2_qh: [subblock_count]u8 = zero_qh;
    s2_qh[3] = 0x03; // index 0 of sub-block 3 reads grid entry 768
    const s2_grid = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, s2_qh, zero_iq2_s_scales);
    assert(dot_iq2_s_q8_K(&s2_grid, &k_input) == 269.0); // 0.125 * (8*256 + 168 - 64)
    var s2_scales: [subblock_count]u8 = zero_iq2_s_scales;
    s2_scales[3] = 0x01; // the low nibble prices sub-block 3's first two indices
    const s2_scale = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, zero_qh, s2_scales);
    assert(dot_iq2_s_q8_K(&s2_scale, &k_input) == 288.0); // 0.125 * (7*256 + 3*128 + 1*128)
    var s2_signs: [iq2s_index_count * subblock_count]u8 = zero_iq3_signs;
    s2_signs[3 * iq2s_index_count] = 0x01; // the first element of index 0 of sub-block 3
    const s2_sign = iq2_s_block(f16_one, zero_iq2_codes, s2_signs, zero_qh, zero_iq2_s_scales);
    assert(dot_iq2_s_q8_K(&s2_sign, &k_input) == 254.0); // 0.125 * (8*256 - 2*8)
}

// A cut weight block is not a row, and an input row that does not hold exactly one block per weight
// block is refused -- one block too few and one block too many -- while the matched pair prices.
test "a cut IQ weight row or a mismatched input row is refused for every format" {
    const nl = iq4_nl_block(f16_one, zero_nl_codes);
    const xs = iq4_xs_block(f16_one, 0, zero_scales_l, zero_xs_codes);
    const xxs = iq3_xxs_block(f16_one, zero_iq3_codes, zero_aux);
    const s3 = iq3_s_block(f16_one, zero_iq3_codes, zero_qh, zero_iq3_signs, zero_iq3_s_scales);
    const s2 = iq2_s_block(f16_one, zero_iq2_codes, zero_iq3_signs, zero_qh, zero_iq2_s_scales);
    const nl_input = q8_0_row(f16_one, ones_nl);
    const k_input = q8_k_row(f32_one_bits, ones_k);

    // Four pairs per entry point: a row that is not a whole number of blocks, an input row one Q8
    // block too few, one one Q8 block too many, and the matched pair that prices. The last two are
    // what the too-few pair cannot see: a dot that dropped its block-count assert still dies on the
    // short read, but answers the long one. `dot_refuses` forks, so a dead child is a refusal.
    assert(dot_refuses(dot_iq4_nl_q8_0, nl[0 .. iq4_nl_block_bytes - 1], &nl_input));
    const two_nl = &nl ++ &nl;
    assert(dot_refuses(dot_iq4_nl_q8_0, two_nl, &nl_input)); // two weight blocks, one input block
    const two_nl_input = &nl_input ++ &nl_input;
    assert(dot_refuses(dot_iq4_nl_q8_0, &nl, two_nl_input)); // one weight block, two input blocks
    assert(!dot_refuses(dot_iq4_nl_q8_0, &nl, &nl_input)); // the matched pair prices
    assert(dot_refuses(dot_iq4_xs_q8_K, xs[0 .. iq4_xs_block_bytes - 1], &k_input));
    const two_xs = &xs ++ &xs;
    assert(dot_refuses(dot_iq4_xs_q8_K, two_xs, &k_input));
    const two_k_input = &k_input ++ &k_input;
    assert(dot_refuses(dot_iq4_xs_q8_K, &xs, two_k_input));
    assert(!dot_refuses(dot_iq4_xs_q8_K, &xs, &k_input));
    assert(dot_refuses(dot_iq3_xxs_q8_K, xxs[0 .. iq3_xxs_block_bytes - 1], &k_input));
    const two_xxs = &xxs ++ &xxs;
    assert(dot_refuses(dot_iq3_xxs_q8_K, two_xxs, &k_input));
    assert(dot_refuses(dot_iq3_xxs_q8_K, &xxs, two_k_input));
    assert(!dot_refuses(dot_iq3_xxs_q8_K, &xxs, &k_input));
    assert(dot_refuses(dot_iq3_s_q8_K, s3[0 .. iq3_s_block_bytes - 1], &k_input));
    const two_s3 = &s3 ++ &s3;
    assert(dot_refuses(dot_iq3_s_q8_K, two_s3, &k_input));
    assert(dot_refuses(dot_iq3_s_q8_K, &s3, two_k_input));
    assert(!dot_refuses(dot_iq3_s_q8_K, &s3, &k_input));
    assert(dot_refuses(dot_iq2_s_q8_K, s2[0 .. iq2_s_block_bytes - 1], &k_input));
    const two_s2 = &s2 ++ &s2;
    assert(dot_refuses(dot_iq2_s_q8_K, two_s2, &k_input));
    assert(dot_refuses(dot_iq2_s_q8_K, &s2, two_k_input));
    assert(!dot_refuses(dot_iq2_s_q8_K, &s2, &k_input));
}
