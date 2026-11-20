//! IQ2_S dequantized to f32: a port of `dequantize_row_iq2_s`
//! (`ggml/src/ggml-quants.c:2543`), the entry ggml reaches for this type through its `to_float`
//! slot (`ggml/src/ggml.c:845`). `block_iq2_s` (`ggml/src/ggml-common.h:396-401`) is one stored
//! f16 `d`, `qs[QK_K/4]` = 64 bytes, `qh[QK_K/32]` = 8 bytes and `scales[QK_K/32]` = 8 bytes:
//! 82 bytes for `QK_K` = 256 elements, which is `tensor_type.zig`'s 82 bytes for 256 elements and
//! ggml's own `static_assert` at `ggml-common.h:402`.
//!
//! A 10-bit index selects one `iq2s_grid` entry (`ggml-common.h:758`), a u64 that is eight f32
//! grid values stored little-endian. `qs` holds the low 8 bits and `qh` the top two: ggml builds
//! the index as `qs[l] | (qh[ib32] << (8 - 2*l) & 0x300)` (`ggml-quants.c:2561`), so index `l` of
//! a group takes bits `2*l` and `2*l + 1` of that group's `qh` byte, and the `& 0x300` drops the
//! six bits of that byte that belong to the group's other three indices. Only `QK_K/8` = 32 of
//! the 64 `qs` bytes are indices, because one index owns eight values: 32 indices of 8 values is
//! a whole block. And `block_iq2_s` has no `signs` field at all - ggml reads the signs as
//! `qs + QK_K/8` (`ggml-quants.c:2554`), so the second half of `qs`, its bytes 32..63, holds 32
//! sign mask bytes, one per index. A sign flips the value, it never scales it: the magnitude of a
//! value comes from the grid entry and the scale alone.
//!
//! One `scales` byte prices one group of 32 elements, and its two nibbles are that group's two
//! halves of 16 elements each, as `d * (0.5 + field) * 0.25` (`ggml-quants.c:2557-2558`). Every
//! float operation is ggml's, in ggml's order, with no `@mulAdd` and no reassociation, which is
//! what the `-ffp-contract=off` build of ggml that wrote `tests/golden/quant/iq2_s.bin` computes.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const tables = @import("iq_tables.zig");

/// Elements in one IQ2_S block. Units: elements. `QK_K` of `ggml-common.h:89`.
const block_elements: u32 = 256;
/// Bytes in one IQ2_S block. Units: bytes. `sizeof(block_iq2_s)` of `ggml-common.h:396-401`.
const block_bytes: u32 = 82;
/// Bytes of the stored f16 `d`, the one scale an entire block shares. Units: bytes.
const half_bytes: u32 = 2;
/// Grid index bytes of one block, one per 8 elements. Units: bytes, `QK_K/8`.
const index_bytes: u32 = 32;
/// Sign mask bytes of one block, the second half of ggml's `qs`. Units: bytes, `QK_K/8`.
const sign_bytes: u32 = 32;
/// Bytes of ggml's `qh`: two high index bits per grid index. Units: bytes, `QK_K/32`.
const high_bytes: u32 = 8;
/// Bytes of ggml's `scales`: one per group of 32 elements. Units: bytes, `QK_K/32`.
const scale_bytes: u32 = 8;

const group_count: u32 = 8; // groups of 32 elements in one block, ggml's `ib32`
const group_elements: u32 = 32;
const group_indices: u32 = 4; // grid index bytes in one group, ggml's `l`
const grid_bytes: u32 = 8; // one u64 grid entry holds eight f32 values
const half_elements: u32 = 16; // elements one scale nibble prices, ggml's `db[l/2]`

const nibble_mask: u8 = 0x0f; // ggml's `& 0xf`, the low nibble of a scales byte
const nibble_bits: u5 = 4; // the shift that reads the high nibble
/// ggml's `0.5f` of `ggml-quants.c:2557`, added to the scale field. Units: scale steps.
const scale_offset: f32 = 0.5;
/// ggml's `0.25f`, multiplied in after the sum. Units: a factor.
const scale_step: f32 = 0.25;

const grid_high_mask: u16 = 0x300; // ggml's `& 0x300`, the two index bits in place
const grid_low_bits: u4 = 8; // ggml's `8` in `qh[ib32] << (8 - 2*l)`
const grid_index_step: u4 = 2; // ggml's `2*l`: each index takes two bits of qh
const grid_index_bits: u6 = 10; // 8 bits of qs plus 2 bits of qh reach the whole grid
const byte_bits: u6 = 8; // bits in one u64 grid entry: 8 bytes of 8 bits

const sign_negative: f32 = -1.0;
const sign_positive: f32 = 1.0;

/// The sign of one element of an 8-element index: bit `kmask_iq2xs[bit]` of that index's sign
/// byte, exactly ggml's `signs[l] & kmask_iq2xs[j] ? -1.f : 1.f` (`ggml-quants.c:2563`).
fn sign_of(signs: u8, bit: u3) f32 {
    return if (signs & tables.kmask_iq2xs[bit] != 0) sign_negative else sign_positive;
}

/// The 32 values of one group: four indices of eight grid bytes each. `high_bits` is the group's
/// `qh` byte, `indices` its four `qs` bytes, `signs` its four sign bytes (one per index), and
/// `scales` the group's two half scales, ggml's `db`: index 0 and 1 take `scales[0]`, index 2 and
/// 3 take `scales[1]`.
fn decode_group(
    high_bits: u8,
    indices: *const [group_indices]u8,
    signs: *const [group_indices]u8,
    scales: [2]f32,
    values: []f32,
) void {
    assert(values.len == group_elements); // the caller builds this slice out of the row
    assert(signs.len == group_indices); // one sign byte per index, inside the block

    for (0..group_indices) |index| {
        // ggml's `(qh[ib32] << (8 - 2*l) & 0x300)`: index `index` takes bits `2*index` and
        // `2*index + 1` of the group's qh byte, and the mask drops the other six.
        const shift: u4 = grid_low_bits - grid_index_step * @as(u4, @intCast(index));
        const grid_index: u16 = @as(u16, indices[index]) |
            ((@as(u16, high_bits) << shift) & grid_high_mask);
        const grid: u64 = tables.iq2s_grid[grid_index];
        const scale: f32 = scales[index / 2]; // ggml's `db[l/2]`
        const index_signs: u8 = signs[index];

        for (0..grid_bytes) |byte| {
            const bit_shift: u6 = byte_bits * @as(u6, @intCast(byte));
            const value: f32 = @floatFromInt(@as(u8, @truncate(grid >> bit_shift)));
            // The index owns 8 consecutive elements, and its sign byte masks them one by one.
            const at = index * grid_bytes + byte;
            values[at] = scale * value * sign_of(index_signs, @intCast(byte));
        }
    }
}

/// `dequantize_row_iq2_s` over a whole row: `blocks.len == (out.len / 256) * 82`.
pub fn dequantize_iq2_s(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // the caller walks whole GGUF rows
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes);

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        // ggml's qs, then its qh, then its scales; the signs are inside qs, after the indices.
        const indices_at = base + half_bytes;
        const signs_at = indices_at + index_bytes;
        const high_at = signs_at + sign_bytes;
        const scales_at = high_at + high_bytes;
        const row = block_index * block_elements;

        for (0..group_count) |group| {
            const scale_byte: u8 = blocks[scales_at + group];
            const low_field: f32 = @floatFromInt(scale_byte & nibble_mask);
            const high_field: f32 = @floatFromInt(scale_byte >> nibble_bits);
            // ggml's two `db` entries, in its order: the sum first, then the two multiplications.
            const scales = [2]f32{
                d * (scale_offset + low_field) * scale_step,
                d * (scale_offset + high_field) * scale_step,
            };
            decode_group(
                blocks[high_at + group],
                blocks[indices_at + group * group_indices ..][0..group_indices],
                blocks[signs_at + group * group_indices ..][0..group_indices],
                scales,
                out[row + group * group_elements ..][0..group_elements],
            );
        }
    }
}

comptime {
    // A GGUF IQ2_S row is read from the sizes tensor_type.zig gives, not from these copies.
    assert(block_bytes == tensor_type_module.block_bytes(.iq2_s));
    assert(block_elements == tensor_type_module.block_elements(.iq2_s));
    assert(block_bytes == half_bytes + index_bytes + sign_bytes + high_bytes + scale_bytes);
    assert(group_count * group_elements == block_elements);
    assert(group_indices * grid_bytes == group_elements);
    assert(group_count * group_indices == index_bytes);
    // ggml's `signs = qs + QK_K/8`: the signs are as long as the indices, one mask byte per index,
    // and the two together are exactly the 64-byte qs field.
    assert(sign_bytes == index_bytes);
    assert(index_bytes + sign_bytes == block_elements / 4); // ggml's qs field, QK_K/4 bytes
    // Two high index bits per index byte, and one sign bit per element of the block.
    assert(high_bytes * byte_bits == 2 * index_bytes);
    assert(sign_bytes * byte_bits == block_elements);
    assert(scale_bytes == group_count); // one scales byte per group of 32 elements
    assert(group_elements == 2 * half_elements); // and its two nibbles price two halves
    // The 10-bit index reaches the grid exactly: no entry is unreachable, none out of range.
    assert(tables.iq2s_grid.len == 1 << grid_index_bits);
    assert(tables.kmask_iq2xs.len == grid_bytes); // one mask bit per element of an index
    assert(grid_high_mask == (1 << grid_index_bits) - (1 << 8)); // bits 8 and 9 of the index
}

test "an all-zero IQ2_S block gives 1.0 everywhere, because grid entry 0 is eight bytes of 8" {
    // Every index is 0 and every scale nibble is 0, so every value is
    // 1.0 * (0.5 + 0) * 0.25 * 8. A scale folded into one factor, a sign folded into the scale, or
    // a grid entry read as one number rather than eight bytes moves some of them off 1.0. The
    // unwritten value is a NaN no dequantizer can make, so an element left alone shows up here.
    const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
    comptime {
        assert(tables.iq2s_grid[0] == 0x0808_0808_0808_0808);
        assert(255 == block_elements - 1);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0 at bytes 0-1
    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_iq2_s(&blocks, &values);
    for (0..block_elements) |index| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[index])));
    }
}

test "one index byte selects eight values, least-significant grid byte first, at 8-element steps" {
    // `qs[0]` = 1 selects grid entry 1 = 0x0808_0808_0808_082b: element 0 takes the low byte 43
    // and elements 1..7 the byte 8. `qs[31]`, the last index byte at block byte 33, lands at
    // element 31*8 = 248. Element 8, the next index, stays on entry 0.
    comptime {
        assert(tables.iq2s_grid[1] == 0x0808_0808_0808_082b);
        assert(31 == index_bytes - 1);
        assert(248 == (index_bytes - 1) * grid_bytes);
        assert(33 == half_bytes + index_bytes - 1);
        assert(8 == (tables.iq2s_grid[1] >> byte_bits) & 0xff); // entry 1's byte 1 is an 8
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[2] = 1; // qs[0] at block byte 2
    blocks[2 + 31] = 1; // qs[31], the last index byte, at block byte 33
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x40ac_0000), @as(u32, @bitCast(values[0]))); // 5.375
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[1]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8]))); // entry 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[247])));
    try std.testing.expectEqual(@as(u32, 0x40ac_0000), @as(u32, @bitCast(values[248]))); // 5.375
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[249])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "two qh bits per index: bit 0 is index 0's low bit and bit 7 is index 3's high bit" {
    // All indices are 0, so `qh` alone moves them. qh 0x01 puts bit 0 of the byte on index 0 only:
    // its index becomes 256 (entry 0x0819_0819_1919_1919, eight bytes of 25 and 8), and the other
    // three indices of the group stay on entry 0, because `& 0x300` drops the shifted bits that
    // belong to them. qh 0x02 moves index 0 to entry 512 instead - the two agree at element 0 and
    // disagree at element 2 - and qh 0x40 moves index 3 to entry 256, 24 elements in.
    const cases = [_]struct { qh: u8, at: u8, want: [8]u32 }{
        .{
            .qh = 0x01,
            .at = 0,
            .want = .{
                0x4048_0000, 0x4048_0000, 0x4048_0000, 0x4048_0000, // entry 256: 25, 25, 25, 25
                0x4048_0000, 0x3f80_0000, 0x4048_0000, 0x3f80_0000, // 25, 8, 25, 8
            },
        },
        .{
            .qh = 0x02,
            .at = 0,
            .want = .{
                0x4048_0000, 0x4048_0000, 0x40ac_0000, 0x3f80_0000, // entry 512: 25, 25, 43, 8
                0x4048_0000, 0x3f80_0000, 0x3f80_0000, 0x4048_0000, // 25, 8, 8, 25
            },
        },
        .{
            .qh = 0x03,
            .at = 0,
            .want = .{
                0x3f80_0000, 0x40ac_0000, 0x3f80_0000, 0x4048_0000, // entry 768: 8, 43, 8, 25
                0x3f80_0000, 0x3f80_0000, 0x40ac_0000, 0x4048_0000, // 8, 8, 43, 25
            },
        },
        .{
            .qh = 0x40,
            .at = 24,
            .want = .{
                0x4048_0000, 0x4048_0000, 0x4048_0000, 0x4048_0000, // index 3 takes entry 256
                0x4048_0000, 0x3f80_0000, 0x4048_0000, 0x3f80_0000, // and indices 0..2 stay at 1.0
            },
        },
    };
    comptime {
        assert(tables.iq2s_grid[256] == 0x0819_0819_1919_1919);
        assert(tables.iq2s_grid[512] == 0x1908_0819_082b_1919);
        assert(tables.iq2s_grid[768] == 0x192b_0808_1908_2b08);
        assert(24 == 3 * grid_bytes); // index 3 of the group, 3 indices in
        assert(66 == half_bytes + index_bytes + sign_bytes); // qh starts at block byte 66
    }
    // `inline for` so `case.at` is a comptime-known count: the loop index below is a whole-group
    // index and the case says which 8 of the group's 32 elements its qh byte moves.
    inline for (cases) |case| {
        var blocks: [block_bytes]u8 = @splat(0);
        blocks[1] = 0x3c; // d = f16 1.0
        blocks[66] = case.qh; // qh[0]
        var values: [block_elements]f32 = undefined;
        dequantize_iq2_s(&blocks, &values);
        for (0..group_elements) |element| {
            // Every element this qh byte does not reach stays on grid entry 0, at 1.0.
            const moved = element >= case.at and element < case.at + grid_bytes;
            const want: u32 = if (moved) case.want[element - case.at] else 0x3f80_0000;
            try std.testing.expectEqual(want, @as(u32, @bitCast(values[element])));
        }
    }
}

test "qh byte 1 belongs to group 1, 32 elements and one byte apart, qh byte 7 to group 7" {
    // A port that kept ggml's `qh` and `qs` advancing together but read one qh byte for the whole
    // block leaves group 1's indices on entry 0, so element 32 would stay at 1.0.
    comptime {
        assert(group_elements == 4 * grid_bytes); // a group holds 4 indices of 8 elements
        assert(224 == 7 * group_elements); // group 7 at element 224
        assert(73 == half_bytes + index_bytes + sign_bytes + high_bytes - 1); // qh[7]
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[67] = 0x01; // qh[1]
    blocks[73] = 0x01; // qh[7], the last qh byte
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // group 0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[31])));
    try std.testing.expectEqual(@as(u32, 0x4048_0000), @as(u32, @bitCast(values[32]))); // 3.125
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[37]))); // entry 256
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[40]))); // index 1
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[63])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[223])));
    try std.testing.expectEqual(@as(u32, 0x4048_0000), @as(u32, @bitCast(values[224]))); // 3.125
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "one scales byte prices two halves: low nibble the first 16, high nibble the next 16" {
    // scales[0] = 0x12: the group's first 16 elements get d * (0.5 + 2) * 0.25 * 8 = 5.0 and its
    // second 16 get d * (0.5 + 1) * 0.25 * 8 = 3.0. A port that swapped the nibbles puts 3.0 at
    // element 0, and one that took one scale per index puts 5.0 at element 16.
    comptime {
        assert(74 == half_bytes + index_bytes + sign_bytes + high_bytes); // scales start at 74
        assert(15 == half_elements - 1); // the last element of the group's first half
        assert(31 == 2 * half_elements - 1); // the last element of the group
        assert(63 == 2 * group_elements - 1); // the last element of group 1
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[74] = 0x12; // scales[0]
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[0]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x40a0_0000), @as(u32, @bitCast(values[15]))); // 5.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[16]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(values[31]))); // 3.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[32]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255]))); // 1.0
}

test "the last scales byte is the block's last byte and its high nibble is the widest field" {
    // scales[7] = 0xf0: group 7's first half keeps 0.5 * 0.25 * 8 = 1.0 and its second half gets
    // (0.5 + 15) * 0.25 * 8 = 31.0, the widest value a nibble can price. A byte read one place
    // off, or a nibble taken from the wrong end, moves element 240 off 31.0.
    comptime {
        assert(81 == block_bytes - 1); // scales[7] is the block's last byte
        assert(224 == 7 * group_elements); // group 7 starts at element 224
        assert(240 == 7 * group_elements + half_elements); // and its second half starts at 240
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[81] = 0xf0; // scales[7]
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[223])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[224])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[239])));
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[240]))); // 31.0
    try std.testing.expectEqual(@as(u32, 0x41f8_0000), @as(u32, @bitCast(values[255]))); // 31.0
}

test "a sign byte masks its own 8 elements, and it lives in the second half of qs" {
    // There is no signs array in `block_iq2_s`: ggml points at `qs + QK_K/8`, so the sign byte of
    // index 0 of group 0 is `qs[32]`, block byte 34, and the one of index 0 of group 2 is
    // `qs[40]`, block byte 42 - inside the 64-byte `qs` field, before qh starts at 66. Bit 1 of
    // such a byte (`kmask_iq2xs[1]`) flips the second element of that index's 8, and bit 7
    // (`kmask_iq2xs[7]`) the last; a port that read bit `j` as element `j` of the group, or that
    // looked the byte up in `ksigns_iq2xs`, moves these.
    comptime {
        assert(34 == half_bytes + index_bytes); // the first sign byte, at qs[32]
        assert(42 == half_bytes + index_bytes + 2 * group_indices); // qs[40], group 2's first
        assert(41 == half_bytes + index_bytes + group_indices + 3); // signs[7]
        assert(42 < half_bytes + index_bytes + sign_bytes); // and still inside qs
        assert(63 == 2 * group_elements - 1); // group 1's last element
        assert(65 == 2 * group_elements + 1); // group 2's second element
        assert(tables.kmask_iq2xs[1] == 2);
        assert(tables.kmask_iq2xs[7] == 128);
    }
    var blocks: [block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // d = f16 1.0
    blocks[34] = 0x02; // the sign byte of index 0 of group 0
    blocks[41] = 0x80; // signs[7]: index 3 of group 1, bit 7
    blocks[42] = 0x02; // the sign byte of index 0 of group 2
    var values: [block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // +1.0
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[1]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[2])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[7])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[8])));
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[39]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[56]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[62]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[63]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[64])));
    try std.testing.expectEqual(@as(u32, 0xbf80_0000), @as(u32, @bitCast(values[65]))); // -1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255])));
}

test "two IQ2_S blocks in a row are 82 bytes apart and each reads its own d and scales" {
    // Block 1 starts at byte 82: its d = f16 2.0 and its scales[0] = 0x0f (byte 156) give
    // elements 256..271 the value 2 * (0.5 + 15) * 0.25 * 8 = 62.0 and its second half of that
    // group 2 * (0.5 + 0) * 0.25 * 8 = 2.0, which its other groups keep to the end of the row.
    comptime {
        assert(156 == 2 * block_bytes - scale_bytes); // block 1's first scales byte
        assert(271 == block_elements + half_elements - 1);
        assert(511 == 2 * block_elements - 1);
    }
    var blocks: [2 * block_bytes]u8 = @splat(0);
    blocks[1] = 0x3c; // block 0: d = f16 1.0
    blocks[83] = 0x40; // block 1: d = f16 2.0 at bytes 82-83
    blocks[156] = 0x0f; // block 1's scales[0]
    var values: [2 * block_elements]f32 = undefined;
    dequantize_iq2_s(&blocks, &values);
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[0]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(values[255]))); // 1.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[256]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4278_0000), @as(u32, @bitCast(values[271]))); // 62.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[272]))); // 2.0
    try std.testing.expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(values[511]))); // 2.0
}
