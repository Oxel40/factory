//! The two non-linear 4-bit formats of `src/gguf/tensor_type.zig` dequantized to f32: ports of
//! `dequantize_row_iq4_nl` (`ggml/src/ggml-quants.c:2725`) and `dequantize_row_iq4_xs`
//! (`ggml-quants.c:2743`). Neither format stores a value: a 4-bit code is an index into the
//! 16-entry table `kvalues_iq4nl` (`ggml/src/ggml-common.h:1120`), whose entries are spaced
//! unevenly, so the same code means a different step in each of the two formats. `block_iq4_nl`
//! (`ggml-common.h:448`) is one stored f16 `d` and `qs[QK4_NL/2]` = 16 quant bytes: 32 elements
//! for 18 bytes, every one of them scaled by that one `d`. `block_iq4_xs`
//! (`ggml-common.h:454`) is a super-block of `QK_K` = 256 elements (`ggml-common.h:89`): `d`,
//! `scales_h` as a `uint16_t`, `scales_l[QK_K/64]` = 4 bytes and `qs[QK_K/2]` = 128 bytes, so 136
//! bytes. Its 8 sub-blocks of 32 elements each carry their own 6-bit scale, the low 4 bits in
//! `scales_l` and the top 2 in `scales_h`, offset by 32 so the scale can be negative.
//!
//! Both formats end in the same step - 16 quant bytes to 32 values - so `decode_subblock` holds
//! that step and the two row functions differ only in where the scale comes from. Every float
//! operation is ggml's, in ggml's order: IQ4_XS computes `dl = d * (ls - 32)` with the offset
//! taken in integers first, and each value is the scale times a converted table entry. No
//! `@mulAdd`, nothing reassociated, so each value is bit-identical to the one ggml writes.
//!
//! `quant/dequantize.zig` prices the row before handing it here, so both arguments arrive with
//! their sizes already agreed on. The two asserts of each row function check that agreement
//! instead of answering with an error, exactly as the row functions of `quant/float.zig` do.

const std = @import("std");
const assert = std.debug.assert;

const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");

/// The 16 values an IQ4 code stands for, `kvalues_iq4nl` of `ggml/src/ggml-common.h:1120` copied
/// entry for entry. An IQ4_NL code is the index into this table and an IQ4_XS code is too, with
/// its own sub-block scale on top. Units: quant steps, on the same scale as a block's `d`.
pub const kvalues_iq4nl = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

/// Elements in one IQ4_NL block. Units: elements. `QK4_NL` of `ggml-common.h:447`.
const block_elements_nl: u32 = 32;
/// Elements in one IQ4_XS super-block. Units: elements. `QK_K` of `ggml-common.h:89`.
const block_elements: u32 = 256;
/// Bytes in one IQ4_NL block. Units: bytes. `sizeof(block_iq4_nl)` of `ggml-common.h:448`.
const iq4_nl_block_bytes: u32 = 18;
/// Bytes in one IQ4_XS block. Units: bytes. `sizeof(block_iq4_xs)` of `ggml-common.h:454`.
const iq4_xs_block_bytes: u32 = 136;
/// Bytes of one stored f16, which is what `d` is in both formats. Units: bytes.
const half_bytes: u32 = 2;
/// Bytes of IQ4_XS `scales_h`: the top 2 bits of all 8 sub-block scales. Units: bytes.
const scales_h_bytes: u32 = 2;
/// Bytes of IQ4_XS `scales_l`: the low 4 bits of all 8 sub-block scales. Units: bytes, `QK_K/64`.
const scales_l_bytes: u32 = 4;
/// Sub-blocks of one IQ4_XS super-block, each with its own 6-bit scale. Units: sub-blocks,
/// `QK_K/32`.
const subblock_count: u32 = 8;
/// Elements of one sub-block of either format. Units: elements.
const subblock_elements: u32 = 32;
/// Quant bytes of one sub-block, two 4-bit codes to a byte. Units: bytes.
const quant_bytes: u32 = 16;
/// Bits of an IQ4_XS sub-block scale that come from `scales_l`; the other 2 come from `scales_h`.
/// Units: bits.
pub const scale_low_bits: u3 = 4;
/// Offset of an IQ4_XS sub-block scale. Units: quant steps. The `- 32` of
/// `dequantize_row_iq4_xs`: code 0 is -32 and code 63 is +31, so the scale is signed.
pub const scale_bias: i32 = 32;

comptime {
    assert(kvalues_iq4nl.len == @as(u32, 1) << scale_low_bits); // one entry per 4-bit code
    var previous: i8 = -128; // one below the table's own minimum
    for (kvalues_iq4nl) |value| {
        assert(value > previous); // strictly increasing: a transposed pair fails here
        previous = value;
    }
    // The table straddles zero between its 8th and 9th entry: an IQ4 code carries its sign in the
    // index rather than in a sign bit of its own, so a table whose crossing sits elsewhere fails.
    assert(kvalues_iq4nl[7] < 0 and kvalues_iq4nl[8] > 0);
}

comptime {
    assert(block_elements_nl == tensor_type_module.block_elements(.iq4_nl));
    assert(block_elements == tensor_type_module.block_elements(.iq4_xs));
    assert(iq4_nl_block_bytes == tensor_type_module.block_bytes(.iq4_nl));
    assert(iq4_xs_block_bytes == tensor_type_module.block_bytes(.iq4_xs));
    // `ggml-common.h:452`'s own `static_assert(sizeof(block_iq4_nl) == sizeof(ggml_half) +
    // QK4_NL/2)`: `d` and one byte of two codes per element are the whole block, so the byte the
    // quant loop stops at is the byte the next block starts at.
    assert(iq4_nl_block_bytes == half_bytes + @divExact(block_elements_nl, 2));
    // The same for `block_iq4_xs` at the `static_assert` of `ggml-common.h:460`: `d`, `scales_h`,
    // `scales_l` and `qs`, laid out as `ggml-common.h:454` has them, are the whole block.
    assert(iq4_xs_block_bytes == half_bytes + scales_h_bytes + scales_l_bytes +
        @divExact(block_elements, 2));
    // The two scale sections hold exactly 6 bits per sub-block, none spare: that is why the two
    // halves of a scale live in different places.
    assert(scales_l_bytes * 8 == subblock_count * scale_low_bits); // 32 bits in 4 bytes
    assert(scales_h_bytes * 8 == 2 * subblock_count); // 16 bits in 2 bytes
    // The sub-blocks tile the super-block, in elements and in bytes.
    assert(subblock_count * subblock_elements == block_elements);
    assert(subblock_count * quant_bytes == @divExact(block_elements, 2));
    assert(quant_bytes * 2 == subblock_elements);
    // One IQ4_NL block is one sub-block: the same 32 elements and the same 16 quant bytes, which
    // is what lets both formats share `decode_subblock`.
    assert(subblock_elements == block_elements_nl);
    assert(half_bytes + quant_bytes == iq4_nl_block_bytes);
}

/// The 32 values of one sub-block from its 16 quant bytes and one scale: the low nibble of byte
/// `index` is element `index` of the sub-block and its high nibble element `index + 16`, each one
/// the table entry times `scale`. This is the `y[j] = d * kvalues_iq4nl[qs[j] & 0xf]` and
/// `y[j + QK4_NL/2] = d * kvalues_iq4nl[qs[j] >> 4]` pair of `ggml-quants.c:2735-2736`, repeated
/// for IQ4_XS at `ggml-quants.c:2757-2758` with `dl` in place of `d`.
fn decode_subblock(scale: f32, quants: *const [quant_bytes]u8, values: []f32) void {
    assert(values.len == 2 * quant_bytes); // the caller builds this slice out of the row
    for (0..quant_bytes) |index| {
        const byte = quants[index];
        const low: u4 = @truncate(byte);
        const high: u4 = @truncate(byte >> scale_low_bits);
        values[index] = scale * @as(f32, @floatFromInt(kvalues_iq4nl[low]));
        values[index + quant_bytes] = scale * @as(f32, @floatFromInt(kvalues_iq4nl[high]));
    }
}

/// The 6-bit scale code of sub-block `sub_block` (0..7) of an IQ4_XS block, before the offset:
/// the `ls` of `dequantize_row_iq4_xs` at `ggml-quants.c:2754`. Its low 4 bits are a nibble of
/// `scales_l` and its top 2 bits a pair of `scales_h`; the caller owns the `- 32` of `:2755`.
pub fn scale_code(sub_block: u3, scales_l: *const [scales_l_bytes]u8, scales_h: u16) u8 {
    // The sub-block number is widened before the offsets: `2 * sub_block` would overflow a `u3`
    // at 7, and `2 * index` reaches 14 while `index / 2` reaches 3.
    const index: u32 = sub_block;
    const low_shift: u3 = @intCast(scale_low_bits * (index % 2)); // 0 for even, 4 for odd
    const high_shift: u4 = @intCast(2 * index); // the 8 pairs of `scales_h`, 0..14
    const low: u8 = (scales_l[index / 2] >> low_shift) & 0x0F;
    const high: u8 = @as(u8, @truncate(scales_h >> high_shift)) & 0x03;
    const code: u8 = low | (high << scale_low_bits);
    // Postcondition: each half keeps its own bit range, which the caller's signed widening and
    // its offset both rest on; a mask dropped from either half leaves the other's bits in here.
    assert(code & 0x0F == low);
    assert(code >> scale_low_bits == high);
    assert(code <= 63); // 6 bits, the whole range the offset turns into -32..31
    return code;
}

/// Every element of one contiguous row of IQ4_NL blocks: each block's own stored f16 `d` times
/// the table entry of each of its own 32 codes. `out` has `out.len` elements and every one of
/// them is written.
pub fn dequantize_iq4_nl(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements_nl == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements_nl) * iq4_nl_block_bytes); // the price

    const block_count = @divExact(out.len, block_elements_nl);
    for (0..block_count) |block_index| {
        const base = block_index * iq4_nl_block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        const quants: *const [quant_bytes]u8 = blocks[base + half_bytes ..][0..quant_bytes];
        const values: []f32 = out[block_index * block_elements_nl ..][0..block_elements_nl];
        decode_subblock(d, quants, values);
    }
}

/// Every element of one contiguous row of IQ4_XS blocks: 8 sub-blocks of 32 elements, each with
/// the scale its own nibble of `scales_l` and its own pair of bits of `scales_h` give, offset by
/// 32 and multiplied by the block's `d`. `out` has `out.len` elements and every one of them is
/// written.
pub fn dequantize_iq4_xs(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * iq4_xs_block_bytes); // the price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * iq4_xs_block_bytes;
        const stored_d: u16 = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);
        const scales_at = base + half_bytes; // `scales_h`, little-endian, then `scales_l`
        const stored_scales_h: *const [scales_h_bytes]u8 = blocks[scales_at..][0..scales_h_bytes];
        const scales_h: u16 = std.mem.readInt(u16, stored_scales_h, .little);
        const low_scales_at = scales_at + scales_h_bytes;
        const scales_l: *const [scales_l_bytes]u8 = blocks[low_scales_at..][0..scales_l_bytes];
        const quant_base = low_scales_at + scales_l_bytes; // byte 8 of the block, ggml's `qs`

        for (0..subblock_count) |sub_block| {
            const code = scale_code(@intCast(sub_block), scales_l, scales_h);
            const scale: i32 = @as(i32, code) - scale_bias; // ggml's `ls - 32`, in -32..31
            const quants_at = quant_base + sub_block * quant_bytes; // 0, 16, ... 112
            const first_value = block_index * block_elements + sub_block * subblock_elements;
            const dl: f32 = d * @as(f32, @floatFromInt(scale)); // `d * (ls - 32)`, ggml's order
            const quants: *const [quant_bytes]u8 = blocks[quants_at..][0..quant_bytes];
            const values: []f32 = out[first_value..][0..subblock_elements];
            decode_subblock(dl, quants, values);
        }
    }
}

test "the 16 IQ4 codes are the table's values, and one byte's nibbles are 16 elements apart" {
    // One block: the stored f16 1.0 at bytes 0..1, then the 16 quant bytes. Byte k holds code k
    // in its low nibble and code 15 - k in its high one, so the 32 elements are the table read
    // forwards and then back. Swapping a byte's two nibbles, or placing its two values in
    // neighbouring elements instead of 16 apart, changes every value below.
    const codes = [_]u8{
        0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87,
        0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F,
    };
    var blocks: [iq4_nl_block_bytes]u8 = @splat(0);
    blocks[1] = 0x3C; // f16 1.0
    @memcpy(blocks[half_bytes..], &codes);
    var values: [block_elements_nl]f32 = undefined;
    dequantize_iq4_nl(&blocks, &values);

    const made = [_]u32{
        0xC2FE_0000, 0xC2D0_0000, 0xC2A6_0000, 0xC282_0000, // -127, -104,  -83, -65
        0xC244_0000, 0xC20C_0000, 0xC1B0_0000, 0xC120_0000, // -49,  -35,   -22, -10
        0x3F80_0000, 0x4150_0000, 0x41C8_0000, 0x4218_0000, // 1,    13,     25,  38
        0x4254_0000, 0x428A_0000, 0x42B2_0000, 0x42E2_0000, // 53,   69,     89,  113
        0x42E2_0000, 0x42B2_0000, 0x428A_0000, 0x4254_0000, // the same table, back to front
        0x4218_0000, 0x41C8_0000, 0x4150_0000, 0x3F80_0000,
        0xC120_0000, 0xC1B0_0000, 0xC20C_0000, 0xC244_0000,
        0xC282_0000, 0xC2A6_0000, 0xC2D0_0000, 0xC2FE_0000,
    };
    comptime {
        assert(codes.len == quant_bytes); // the fixture fills the whole quant section
        assert(made.len == block_elements_nl); // and every element of the row is named
    }
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "an IQ4_NL row of two blocks reads each block's own d, 18 bytes apart" {
    // Two blocks of all-zero codes, so every element is table[0] = -127 times its block's `d`:
    // the f16 1.0 at bytes 0..1 and the f16 1.5 at bytes 18..19. A row function that kept one `d`
    // for the whole row, or stepped by a wrong byte count, leaves element 32 at -127.0 instead of
    // the -190.5 that block 1's scale gives it.
    var blocks: [2 * iq4_nl_block_bytes]u8 = @splat(0);
    blocks[1] = 0x3C; // 1.0
    blocks[iq4_nl_block_bytes + 1] = 0x3E; // 1.5, two bytes into the second block
    var values: [2 * block_elements_nl]f32 = undefined;
    dequantize_iq4_nl(&blocks, &values);

    const at = [_]u8{ 0, 31, 32, 63 }; // the first and the last element of each of the two blocks
    const made = [_]u32{ 0xC2FE_0000, 0xC2FE_0000, 0xC33E_8000, 0xC33E_8000 };
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "IQ4_XS sub-block 0 and sub-block 7 take their 6-bit scale from both ends of both sections" {
    const no_low: [scales_l_bytes]u8 = .{ 0x00, 0x00, 0x00, 0x00 };
    const all_low: [scales_l_bytes]u8 = .{ 0xFF, 0xFF, 0xFF, 0xFF };
    // Both ends of the 6-bit range at once: with both sections zero the first and the last
    // sub-block both hold code 0, the scale -32, and with both all ones they both hold code 63,
    // the scale +31.
    try std.testing.expectEqual(@as(u8, 0), scale_code(0, &no_low, 0x0000));
    try std.testing.expectEqual(@as(u8, 0), scale_code(7, &no_low, 0x0000));
    try std.testing.expectEqual(@as(u8, 63), scale_code(0, &all_low, 0xFFFF));
    try std.testing.expectEqual(@as(u8, 63), scale_code(7, &all_low, 0xFFFF));

    // Each half on its own: the low nibble of `scales_l[0]` belongs to sub-block 0 and never to
    // sub-block 1, and its high nibble the other way round.
    const nibble_first: [scales_l_bytes]u8 = .{ 0x0F, 0x00, 0x00, 0x00 };
    const nibble_second: [scales_l_bytes]u8 = .{ 0xF0, 0x00, 0x00, 0x00 };
    try std.testing.expectEqual(@as(u8, 15), scale_code(0, &nibble_first, 0x0000));
    try std.testing.expectEqual(@as(u8, 0), scale_code(1, &nibble_first, 0x0000));
    try std.testing.expectEqual(@as(u8, 15), scale_code(1, &nibble_second, 0x0000));
    try std.testing.expectEqual(@as(u8, 0), scale_code(0, &nibble_second, 0x0000));

    // And the same for `scales_h`: bits 15..14 are sub-block 7's pair and bits 1..0 sub-block
    // 0's, while bits 5..4 belong to sub-block 2. Either half alone gives the code because the
    // other half of that fixture is zero.
    try std.testing.expectEqual(@as(u8, 48), scale_code(7, &no_low, 0xC000));
    try std.testing.expectEqual(@as(u8, 0), scale_code(0, &no_low, 0xC000));
    try std.testing.expectEqual(@as(u8, 48), scale_code(2, &no_low, 0x0030));
    try std.testing.expectEqual(@as(u8, 0), scale_code(7, &no_low, 0x0030));
}

test "the 8 IQ4_XS codes come from their own nibble and their own 2 bits of scales_h" {
    // One byte of `scales_l` carries two sub-blocks and one pair of `scales_h` bits carries one
    // sub-block, so the eight codes of this fixture are eight different numbers. Comparing every
    // one of them to a different literal says no two sub-blocks read the same nibble pair.
    const scales_l = [scales_l_bytes]u8{ 0x12, 0x34, 0x56, 0x78 };
    const scales_h: u16 = 0x4D39;
    const codes = [_]u8{ 18, 33, 52, 3, 22, 53, 8, 23 };
    comptime {
        assert(codes.len == subblock_count); // one code for every sub-block of the super-block
    }
    for (0..subblock_count) |sub_block| {
        const got = scale_code(@intCast(sub_block), &scales_l, scales_h);
        try std.testing.expectEqual(codes[sub_block], got);
    }
}

test "an IQ4_XS scale is biased by 32, so code 0 is -32 and code 63 is +31 and the sign follows" {
    // One block, `d` the f16 1.0. `scales_h` 0xC000 sets bits 15..14, the pair sub-block 7 takes,
    // and `scales_l` byte 3 0xF0 sets the high nibble, also sub-block 7's: sub-block 0 holds code
    // 0 and sub-block 7 code 63. Quant bytes 0 and 112 are 0xF0, code 0 in the low nibble and
    // code 15 in the high one. Drop the offset of 32 and the code-0 elements (0, 16, 32) become
    // zero -- 0x8000_0000 where the table entry is negative, 0x0000_0000 where it is positive --
    // while sub-block 7's two (224, 240) become 63 times their table entry instead of 31 times:
    // 0xC5FA_0800 (-8001) and 0x45DE_7800 (7119).
    var blocks: [iq4_xs_block_bytes]u8 = @splat(0);
    blocks[1] = 0x3C; // 1.0
    blocks[3] = 0xC0; // scales_h 0xC000, little-endian
    blocks[7] = 0xF0; // scales_l[3], the low half of sub-block 7's code
    blocks[8] = 0xF0; // qs[0], the first byte of sub-block 0
    blocks[8 + 112] = 0xF0; // qs[112], the first byte of sub-block 7
    var values: [block_elements]f32 = undefined;
    dequantize_iq4_xs(&blocks, &values);

    const at = [_]u16{ 0, 16, 32, 224, 240 };
    const made = [_]u32{
        0x457E_0000, // -32 * -127, sub-block 0, code 0
        0xC562_0000, // -32 * 113, the same scale and the high nibble's code
        0x457E_0000, // sub-block 1, whose scale is -32 like sub-block 0's
        0xC576_1000, // 31 * -127, sub-block 7
        0x455A_F000, // 31 * 113, and the sign of the scale flips with it
    };
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}

test "the 8 sub-blocks of an IQ4_XS block own 16 quant bytes and 32 elements apiece" {
    // Every scale bit is 0, so all 8 sub-blocks hold code 0 and the scale -32, and `d` is the f16
    // 1.0. Each sub-block's first quant byte holds that sub-block's number, so its first element
    // is -32 times table[ib] while its 17th is -32 times table[0], the value sub-block 0 starts
    // with. A quant section stepped by 32 bytes instead of 16 moves these values to other element
    // numbers rather than changing any of them.
    var blocks: [iq4_xs_block_bytes]u8 = @splat(0);
    blocks[1] = 0x3C; // 1.0
    for (0..subblock_count) |sub_block| {
        blocks[half_bytes + scales_h_bytes + scales_l_bytes + sub_block * quant_bytes] =
            @intCast(sub_block); // qs[16 * ib]
    }
    var values: [block_elements]f32 = undefined;
    dequantize_iq4_xs(&blocks, &values);

    const first_of_subblock = [_]u32{
        0x457E_0000, 0x4550_0000, 0x4526_0000, 0x4502_0000, // table 0..3, times -32
        0x44C4_0000, 0x448C_0000, 0x4430_0000, 0x43A0_0000, // table 4..7
    };
    comptime {
        assert(first_of_subblock.len == subblock_count); // one per sub-block, none skipped
    }
    for (0..subblock_count) |sub_block| {
        const first = sub_block * subblock_elements;
        const low: u32 = @bitCast(values[first]);
        try std.testing.expectEqual(first_of_subblock[sub_block], low);
        const high: u32 = @bitCast(values[first + quant_bytes]);
        try std.testing.expectEqual(@as(u32, 0x457E_0000), high); // every high nibble is code 0
    }
}

test "two IQ4_XS blocks in a row are 136 bytes apart and each reads its own d and scales" {
    // Block 0: `d` the f16 1.0 and every scale bit 0, so code 0 and the scale -32. Block 1 begins
    // at byte 136, with `d` the f16 2.0 and every scale bit set, code 63, so its scale is
    // 2.0 * 31 = 62. The last quant byte of each block - byte 135 and byte 271, `qs[127]` - is
    // 0xF0, and its high nibble is the code of that block's last element, 255 and 511. A row
    // function that started block 1 at byte 128, or kept block 0's scale, gives none of these.
    var blocks: [2 * iq4_xs_block_bytes]u8 = @splat(0);
    blocks[1] = 0x3C; // 1.0
    blocks[iq4_xs_block_bytes + 1] = 0x40; // 2.0
    blocks[iq4_xs_block_bytes + 2] = 0xFF; // scales_h 0xFFFF, all 8 pairs set
    blocks[iq4_xs_block_bytes + 3] = 0xFF;
    blocks[iq4_xs_block_bytes + 4] = 0xFF; // scales_l, all 8 low nibbles set
    blocks[iq4_xs_block_bytes + 5] = 0xFF;
    blocks[iq4_xs_block_bytes + 6] = 0xFF;
    blocks[iq4_xs_block_bytes + 7] = 0xFF;
    blocks[iq4_xs_block_bytes - 1] = 0xF0; // qs[127] of block 0
    blocks[2 * iq4_xs_block_bytes - 1] = 0xF0; // qs[127] of block 1
    var values: [2 * block_elements]f32 = undefined;
    dequantize_iq4_xs(&blocks, &values);

    const at = [_]u16{ 0, 255, 256, 511 };
    const made = [_]u32{
        0x457E_0000, // -32 * -127, block 0
        0xC562_0000, // -32 * 113, block 0's last element
        0xC5F6_1000, // 62 * -127 = -7874, block 1
        0x45DA_F000, // 62 * 113 = 7006, block 1's last element
    };
    for (at, made) |index, want| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }
}
