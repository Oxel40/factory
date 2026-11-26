//! The one entry point a tensor row's bytes go through on their way to f32. `dequantize` prices
//! a row with `gguf/tensor_type.zig`, refuses a byte count that is not that price, and hands it
//! to the dequantizer of its own format. Every format reaches f32 through here, so the size
//! relation of `row_bytes` is checked once rather than once per format, and a byte count that is
//! not that price is refused before any format's bytes are read. All thirteen tensor types
//! reach f32 through this function: ten by dequantization (`q8_0`, `q2_0`, `q4_k`, `q5_k`, `q6_k`,
//! `iq4_nl`, `iq4_xs`, `iq3_xxs`, `iq3_s`, `iq2_s`) and three that need no table (`f32`, `f16`,
//! `bf16`). Every arm of the switch is written out, so a format added to `tensor_type.zig` fails
//! to compile here rather than answering `UnsupportedTensorType`.
//!
//! The row functions of `quant/float.zig` are what the ops area will call directly once it has
//! priced a row itself; this is the entry point that has not priced anything yet.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // a tensor: its info plus its own bytes
const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const iq2_s = @import("iq2_s.zig");
const iq4 = @import("iq4.zig");
const iq3_xxs = @import("iq3_xxs.zig");
const iq3_s = @import("iq3_s.zig");
const k_quants = @import("k_quants.zig");
const q2_0 = @import("q2_0.zig");
const q8_0 = @import("q8_0.zig");

const Tensor = gguf_model.Tensor; // the `model_files` pair of one tensor: info plus its bytes
const TensorType = tensor_type_module.TensorType;

/// The f32 values of one contiguous tensor row, written to `out`.
///
/// `blocks` must be exactly `row_bytes(tensor_type, out.len)` bytes, else `error.SizeMismatch`. A
/// row length that is not a whole number of blocks is `error.NotBlockAligned`, and one past
/// `row_elements_max` is `error.TooManyElements`: both are answers of `row_bytes`, and both are
/// given before `blocks` is read at all. A refusal leaves `out` untouched. Nothing is allocated
/// and no view of `blocks` outlives the call, so `blocks` may be a window into a mapped shard
/// instead of a copy of one.
pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void {
    // No assertion here: every claim this function could make about its arguments is already a
    // documented error answer below, and asserting one would turn a refusal into a panic. The
    // claims that do not depend on caller-supplied values are the comptime block at the end.
    const expected_bytes: u64 = try tensor_type_module.row_bytes(tensor_type, out.len);
    if (blocks.len != expected_bytes) return error.SizeMismatch;
    switch (tensor_type) {
        .f32 => float.dequantize_f32(blocks, out),
        .f16 => float.dequantize_f16(blocks, out),
        .bf16 => float.dequantize_bf16(blocks, out),
        .q8_0 => q8_0.dequantize_q8_0(blocks, out),
        .q2_0 => q2_0.dequantize_q2_0(blocks, out),
        .q4_k => k_quants.dequantize_q4_k(blocks, out),
        .q5_k => k_quants.dequantize_q5_k(blocks, out),
        .q6_k => k_quants.dequantize_q6_k(blocks, out),
        // The two non-linear 4-bit formats: `quant/iq4.zig`, `dequantize_row_iq4_nl` at
        // `ggml-quants.c:2725` and `dequantize_row_iq4_xs` at `ggml-quants.c:2743`, the entries
        // ggml reaches for these two types through `to_float` (`ggml/src/ggml.c:869`, `:877`). An
        // IQ4_NL block is 18 bytes, an IQ4_XS block 136, and `row_bytes` prices a whole row.
        .iq4_nl => iq4.dequantize_iq4_nl(blocks, out),
        .iq4_xs => iq4.dequantize_iq4_xs(blocks, out),
        // The 3.0625 bpw format: `quant/iq3_xxs.zig`, `dequantize_row_iq3_xxs` at
        // `ggml-quants.c:2575`, the entry ggml reaches for this type through `to_float`
        // (`ggml/src/ggml.c:829`). An IQ3_XXS block is 98 bytes - one f16 `d` and 96 bytes of grid
        // indices, group scales and signs - and its values come from `quant/iq_tables.zig`.
        .iq3_xxs => iq3_xxs.dequantize_iq3_xxs(blocks, out),
        // The 3.4375 bpw format: `quant/iq3_s.zig`, `dequantize_row_iq3_s` at
        // `ggml-quants.c:2607`, the entry ggml reaches for this type through `to_float`
        // (`ggml/src/ggml.c:837`). An IQ3_S block is 110 bytes - one f16 `d`, 64 grid index bytes,
        // 8 bytes carrying the 9th bit of each index, 32 sign mask bytes and 4 bytes of group
        // scales - and its values come from `iq3s_grid` in `quant/iq_tables.zig`.
        .iq3_s => iq3_s.dequantize_iq3_s(blocks, out),
        // The 2.5625 bpw format: `quant/iq2_s.zig`, `dequantize_row_iq2_s` at
        // `ggml-quants.c:2543`, the entry ggml reaches for this type through `to_float`
        // (`ggml/src/ggml.c:845`). An IQ2_S block is 82 bytes - one f16 `d`, 32 grid index bytes,
        // the 32 sign mask bytes that share ggml's `qs` field with those indices, 8 bytes carrying
        // the two top index bits of each index, and 8 bytes of half-group scales - and its values
        // come from `iq2s_grid` in `quant/iq_tables.zig`.
        .iq2_s => iq2_s.dequantize_iq2_s(blocks, out),
    }
}

comptime {
    // `float.zig` and `tensor_type.zig` hold the same widths in two tables; each float format's
    // block is one element, so its element width is its block width. Every format has a price in
    // that table, so `dequantize` compares byte counts before it chooses a format.
    assert(float.f32_element_bytes == tensor_type_module.block_bytes(.f32));
    assert(float.f16_element_bytes == tensor_type_module.block_bytes(.f16));
    assert(float.bf16_element_bytes == tensor_type_module.block_bytes(.bf16));
    assert(tensor_type_module.block_elements(.f32) == 1);
    assert(tensor_type_module.block_elements(.f16) == 1);
    assert(tensor_type_module.block_elements(.bf16) == 1);
}

/// The `out.len` f32 values of the whole rows of `tensor` from row `first_row` (0-based) upwards,
/// a row being `tensor.info.dimensions[0]` elements. GGUF pads between tensors and never inside
/// one, so a tensor's rows are contiguous and one call covers a run of them. `tensor.data` bounds
/// those rows, not `info.offset` and not `info.dimensions`: a caller may hand a window of a
/// tensor, and then its rows are the rows of the bytes it came with. The elements are never
/// validated, only their count is. `out.len` must be a whole number of rows, else
/// `error.NotWholeRows` — which also owns a `dimensions[0]` of zero, whose rows cost no bytes and
/// would divide by zero below. A run that does not fit inside `tensor.data` is
/// `error.RowOutOfRange`, never a partial write. A row length `row_bytes` refuses answers as that
/// row itself (`NotBlockAligned`, `TooManyElements`), before `out` or `first_row` is looked at.
/// Nothing is allocated, and no view of `tensor.data` outlives the call.
pub fn dequantize_rows(tensor: Tensor, first_row: u64, out: []f32) !void {
    const tensor_type: TensorType = tensor.info.tensor_type;
    const row_elements: u64 = tensor.info.dimensions[0];
    const row_stride_bytes: u64 = try tensor_type_module.row_bytes(tensor_type, row_elements);

    const out_elements: u64 = @intCast(out.len);
    if (row_elements == 0 or out_elements % row_elements != 0) return error.NotWholeRows;
    const rows: u64 = @divExact(out_elements, row_elements);

    assert(row_stride_bytes >= 1); // Precondition: the two divisions and the slice run on this
    const data_bytes: u64 = @intCast(tensor.data.len);
    const rows_in_data: u64 = data_bytes / row_stride_bytes; // the tensor's row count
    if (first_row > rows_in_data) return error.RowOutOfRange; // equal only for a run of no rows
    const first_byte: u64 = first_row * row_stride_bytes; // cannot overflow: guarded just above
    const left_bytes: u64 = data_bytes - first_byte; // cannot go negative: guarded just above
    if (rows > left_bytes / row_stride_bytes) return error.RowOutOfRange;
    const run_bytes: u64 = rows * row_stride_bytes; // cannot overflow: guarded just above

    const run_end_byte: u64 = first_byte + run_bytes;
    const blocks: []const u8 = tensor.data[@intCast(first_byte)..@intCast(run_end_byte)];
    try dequantize(tensor_type, blocks, out); // one call for the run, so `out` comes back whole

    const run_end: u64 = @intFromPtr(blocks.ptr) + @as(u64, blocks.len);
    const data_end: u64 = @intFromPtr(tensor.data.ptr) + data_bytes;
    assert(run_end <= data_end); // Postcondition: the run read stays inside the caller's bytes
}

/// Bytes of the widest row buffer a test here needs: one block of the widest block in the table
/// plus one byte, so the refusals can hand that format's row one byte over its price as well as
/// one byte under it. Units: bytes.
const fixture_block_bytes: u32 = tensor_type_module.block_bytes_max + 1;

comptime {
    assert(fixture_block_bytes == 211); // Q6_K's 210 bytes, the widest block of the 13, plus one
    assert(tensor_type_module.block_bytes(.q6_k) == 210);
}

test "blocks one byte short, or one byte long, are refused for every supported format" {
    var blocks: [fixture_block_bytes]u8 = undefined;
    var values: [256]f32 = undefined; // K-quant blocks: 256 elements, the most of any arm

    // Four F16 elements cost eight bytes: that row is taken, and both of its neighbours are not.
    try dequantize(.f16, blocks[0..8], values[0..4]);
    const f16_short = dequantize(.f16, blocks[0..7], values[0..4]);
    const f16_long = dequantize(.f16, blocks[0..9], values[0..4]);
    try std.testing.expectError(error.SizeMismatch, f16_short);
    try std.testing.expectError(error.SizeMismatch, f16_long);

    // F32: one element prices four bytes, and two elements price eight. A block section of three
    // bytes and one of four are both the wrong count for the row asked for.
    const f32_short = dequantize(.f32, blocks[0..3], values[0..1]);
    const f32_long = dequantize(.f32, blocks[0..4], values[0..2]);
    try std.testing.expectError(error.SizeMismatch, f32_short);
    try std.testing.expectError(error.SizeMismatch, f32_long);

    // BF16: two elements price four bytes, so one byte and five are both refused.
    const bf16_short = dequantize(.bf16, blocks[0..1], values[0..2]);
    const bf16_long = dequantize(.bf16, blocks[0..5], values[0..2]);
    try std.testing.expectError(error.SizeMismatch, bf16_short);
    try std.testing.expectError(error.SizeMismatch, bf16_long);

    // Q8_0: 32 elements price 34 bytes, so 33 of them and 35 of them are both the wrong count.
    const q8_0_short = dequantize(.q8_0, blocks[0..33], values[0..32]);
    const q8_0_long = dequantize(.q8_0, blocks[0..35], values[0..32]);
    try std.testing.expectError(error.SizeMismatch, q8_0_short);
    try std.testing.expectError(error.SizeMismatch, q8_0_long);

    // Q2_0: 64 elements price 18 bytes. Both formats now have a switch arm below the size check,
    // so these two refusals are also what says the byte count is priced before the dispatch: a
    // row function handed the wrong count asserts instead of answering.
    const q2_0_short = dequantize(.q2_0, blocks[0..17], values[0..64]);
    const q2_0_long = dequantize(.q2_0, blocks[0..19], values[0..64]);
    try std.testing.expectError(error.SizeMismatch, q2_0_short);
    try std.testing.expectError(error.SizeMismatch, q2_0_long);

    // Q4_K: 256 elements price 144 bytes, so 143 of them and 145 of them are both the wrong count
    // for that row, and the row function of a format with an arm asserts instead of answering.
    const q4_k_short = dequantize(.q4_k, blocks[0..143], values[0..256]);
    const q4_k_long = dequantize(.q4_k, blocks[0..145], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, q4_k_short);
    try std.testing.expectError(error.SizeMismatch, q4_k_long);

    // Q5_K: the same 256 elements price 176 bytes, 32 more than Q4_K's, and its own arm.
    const q5_k_short = dequantize(.q5_k, blocks[0..175], values[0..256]);
    const q5_k_long = dequantize(.q5_k, blocks[0..177], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, q5_k_short);
    try std.testing.expectError(error.SizeMismatch, q5_k_long);

    // Q6_K: those 256 elements price 210 bytes, the widest block of the 13 and 34 more than
    // Q5_K's, so 209 of them and 211 of them are both refused for that row.
    const q6_k_short = dequantize(.q6_k, blocks[0..209], values[0..256]);
    const q6_k_long = dequantize(.q6_k, blocks[0..211], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, q6_k_short);
    try std.testing.expectError(error.SizeMismatch, q6_k_long);

    // IQ4_NL: its block is 32 elements and 18 bytes - the same byte count as Q2_0's row of 64
    // elements, at half the elements - so 17 bytes and 19 bytes are both the wrong count here.
    const iq4_nl_short = dequantize(.iq4_nl, blocks[0..17], values[0..32]);
    const iq4_nl_long = dequantize(.iq4_nl, blocks[0..19], values[0..32]);
    try std.testing.expectError(error.SizeMismatch, iq4_nl_short);
    try std.testing.expectError(error.SizeMismatch, iq4_nl_long);

    // IQ4_XS: those same 256 elements price 136 bytes, 8 fewer than Q4_K's and 74 fewer than
    // Q6_K's, so 135 of them and 137 of them are both refused for that row.
    const iq4_xs_short = dequantize(.iq4_xs, blocks[0..135], values[0..256]);
    const iq4_xs_long = dequantize(.iq4_xs, blocks[0..137], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, iq4_xs_short);
    try std.testing.expectError(error.SizeMismatch, iq4_xs_long);

    // IQ3_XXS: those 256 elements price 98 bytes, 38 fewer than IQ4_XS's, so 97 of them and 99 of
    // them are both refused for that row - and with the arm below the size check, a row function
    // handed 97 bytes would assert there instead of answering here.
    const iq3_xxs_short = dequantize(.iq3_xxs, blocks[0..97], values[0..256]);
    const iq3_xxs_long = dequantize(.iq3_xxs, blocks[0..99], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, iq3_xxs_short);
    try std.testing.expectError(error.SizeMismatch, iq3_xxs_long);

    // IQ3_S: those 256 elements price 110 bytes, 12 more than IQ3_XXS's and 26 fewer than
    // IQ4_XS's, so 109 of them and 111 of them are both refused for that row - and with the arm
    // below the size check, a row function handed 109 bytes would assert there instead of
    // answering here.
    const iq3_s_short = dequantize(.iq3_s, blocks[0..109], values[0..256]);
    const iq3_s_long = dequantize(.iq3_s, blocks[0..111], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, iq3_s_short);
    try std.testing.expectError(error.SizeMismatch, iq3_s_long);

    // IQ2_S: those 256 elements price 82 bytes, 16 fewer than IQ3_XXS's and 128 fewer than
    // Q6_K's, so 81 of them and 83 of them are both refused for that row - and with the arm below
    // the size check, a row function handed 81 bytes would assert there instead of answering here.
    const iq2_s_short = dequantize(.iq2_s, blocks[0..81], values[0..256]);
    const iq2_s_long = dequantize(.iq2_s, blocks[0..83], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, iq2_s_short);
    try std.testing.expectError(error.SizeMismatch, iq2_s_long);
}

test "the size answer comes first, and the row answer before it" {
    var blocks: [fixture_block_bytes]u8 = undefined;
    var values: [256]f32 = undefined;

    // 256 Q4_K elements price 144 bytes, and 143 of them is the wrong count for that row. A
    // dispatch above the size check would reach Q4_K's own row function with 143 bytes and assert
    // there, so this refusal says the byte count is priced before the format is chosen.
    const wrong_count = dequantize(.q4_k, blocks[0..143], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, wrong_count);

    // 255 elements is not a whole number of Q4_K blocks, so the row is refused even with the 144
    // bytes of exactly one block handed to it: the row answer precedes the byte comparison.
    const unaligned = dequantize(.q4_k, blocks[0..144], values[0..255]);
    try std.testing.expectError(error.NotBlockAligned, unaligned);

    // F32's block is one element, so no element count is ever unaligned: two elements and seven
    // bytes can only be a size answer.
    const f32_cut = dequantize(.f32, blocks[0..7], values[0..2]);
    try std.testing.expectError(error.SizeMismatch, f32_cut);
}

test "an empty row dequantizes to nothing, for every format of the enum" {
    const no_blocks: [0]u8 = .{};
    var no_values: [0]f32 = .{};
    // The enum's own names, not a written-out list, so a format added to `tensor_type.zig` is in
    // this loop before it has an arm. Zero elements is a legal row of zero bytes of every format,
    // and no arm reads `blocks` or `out` when both are empty.
    inline for (@typeInfo(TensorType).@"enum".field_names) |name| {
        try dequantize(@field(TensorType, name), &no_blocks, &no_values);
    }
}

test "the dispatch writes every element of out, in the file's byte order" {
    const blocks = [_]u8{ 0x00, 0x3C, 0x00, 0xC0, 0xFF, 0x7B, 0x01, 0x00 };
    const made = [_]u32{ 0x3F80_0000, 0xC000_0000, 0x477F_E000, 0x3380_0000 };
    var values: [made.len]f32 = undefined;
    try dequantize(.f16, &blocks, &values);
    for (made, 0..) |want, index| {
        const got: u32 = @bitCast(values[index]);
        try std.testing.expectEqual(want, got);
    }

    // -0.0 in the wider formats: the sign bit sits in the last byte of each stored word, so an
    // element written out of order or a big-endian read loses it.
    const f32_blocks = [_]u8{ 0x00, 0x00, 0x00, 0x80 };
    const bf16_blocks = [_]u8{ 0x00, 0x80 };
    var single: [1]f32 = undefined;
    try dequantize(.f32, &f32_blocks, &single);
    const copied: u32 = @bitCast(single[0]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), copied);
    try dequantize(.bf16, &bf16_blocks, &single);
    const shifted: u32 = @bitCast(single[0]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), shifted);
}

test "the dispatch runs the block formats' own dequantizers" {
    // One whole Q8_0 block: the f16 scale 1.0 and the two signed quants -128 and 127. A Q2_0
    // block handed to the Q8_0 row function asserts on its byte count, 18 against 34, so these
    // two values say which of the two arms ran.
    var q8_0_blocks: [34]u8 = @splat(0);
    q8_0_blocks[0] = 0x00;
    q8_0_blocks[1] = 0x3C; // 1.0
    q8_0_blocks[2] = 0x80; // -128
    q8_0_blocks[3] = 0x7F; // 127
    var q8_0_values: [32]f32 = undefined;
    try dequantize(.q8_0, &q8_0_blocks, &q8_0_values);
    const q8_0_made = [_]u32{ 0xC300_0000, 0x42FE_0000 };
    for (q8_0_made, 0..) |want, index| {
        const got: u32 = @bitCast(q8_0_values[index]);
        try std.testing.expectEqual(want, got);
    }

    // One whole Q2_0 block: the same scale, and one byte holding the codes 00, 01, 10 and 11.
    // Element 4 is the next byte's first code, and that byte is zero bits, so it is -1 and not
    // the +2 of the byte before it.
    var q2_0_blocks: [18]u8 = @splat(0);
    q2_0_blocks[0] = 0x00;
    q2_0_blocks[1] = 0x3C; // 1.0
    q2_0_blocks[2] = 0xE4; // 11100100: codes 00, 01, 10, 11 from the low bits up
    var q2_0_values: [64]f32 = undefined;
    try dequantize(.q2_0, &q2_0_blocks, &q2_0_values);
    const code_00: u32 = @bitCast(q2_0_values[0]);
    const code_11: u32 = @bitCast(q2_0_values[3]);
    const next_byte: u32 = @bitCast(q2_0_values[4]);
    try std.testing.expectEqual(@as(u32, 0xBF80_0000), code_00); // code 00 is -1
    try std.testing.expectEqual(@as(u32, 0x4000_0000), code_11); // code 11 is +2
    try std.testing.expectEqual(@as(u32, 0xBF80_0000), next_byte);

    // One whole IQ4_NL block: the f16 1.0, codes 1 and 12 in the first quant byte, codes 0 and 15
    // in the last. A byte's two codes are 16 elements apart, so element 0 is table[1] = -104 and
    // element 16 is table[12] = 53; reading the nibbles the other way round, or scaling the code
    // by Q4_K's linear step instead of the table, gives neither of these four values.
    var iq4_nl_blocks: [18]u8 = @splat(0);
    iq4_nl_blocks[1] = 0x3C; // 1.0
    iq4_nl_blocks[2] = 0xC1; // codes 1 and 12
    iq4_nl_blocks[17] = 0xF0; // codes 0 and 15, in the block's last quant byte
    var iq4_nl_values: [32]f32 = undefined;
    try dequantize(.iq4_nl, &iq4_nl_blocks, &iq4_nl_values);
    const iq4_nl_at = [_]u8{ 0, 16, 15, 31 };
    const iq4_nl_made = [_]u32{ 0xC2D0_0000, 0x4254_0000, 0xC2FE_0000, 0x42E2_0000 };
    for (iq4_nl_at, iq4_nl_made) |index, want| {
        const got: u32 = @bitCast(iq4_nl_values[index]);
        try std.testing.expectEqual(want, got);
    }

    // One whole IQ4_XS block: the f16 1.0, `scales_h` 0x00C0 and `scales_l` 00 0F 00 00. That
    // gives sub-block 2 the code 15 and sub-block 3 the code 48, from `scales_l` and `scales_h`
    // each on its own, while sub-block 0 has neither half and sub-block 7 only the zero byte of
    // `scales_h`, so both hold the code 0 and the scale -32. Element 0 is that code 0 at -32,
    // elements 64 and 96 are code 1 at sub-block 2's scale of -17 and sub-block 3's scale of +16,
    // and element 224 is sub-block 7 back at -32. An 18-byte IQ4_NL row handed to this arm is
    // refused as a size, so these values say the IQ4_XS arm ran and not the IQ4_NL one.
    var iq4_xs_blocks: [136]u8 = @splat(0);
    iq4_xs_blocks[1] = 0x3C; // 1.0
    iq4_xs_blocks[2] = 0xC0; // scales_h 0x00C0: the pair of bits sub-block 3 reads
    iq4_xs_blocks[5] = 0x0F; // scales_l[1]: the nibble sub-block 2 reads
    iq4_xs_blocks[8] = 0x10; // qs[0]: codes 0 and 1
    iq4_xs_blocks[40] = 0x01; // qs[32], the first quant byte of sub-block 2
    iq4_xs_blocks[56] = 0x01; // qs[48], the first quant byte of sub-block 3
    var iq4_xs_values: [256]f32 = undefined;
    try dequantize(.iq4_xs, &iq4_xs_blocks, &iq4_xs_values);
    const iq4_xs_at = [_]u16{ 0, 16, 64, 96, 224 };
    const iq4_xs_made = [_]u32{
        0x457E_0000, // -32 * -127, sub-block 0
        0x4550_0000, // -32 * -104, the high nibble of the same quant byte
        0x44DD_0000, // -17 * -104, sub-block 2's own scale
        0xC4D0_0000, // +16 * -104, sub-block 3's own scale
        0x457E_0000, // -32 * -127 again, at the first element of sub-block 7
    };
    for (iq4_xs_at, iq4_xs_made) |index, want| {
        const got: u32 = @bitCast(iq4_xs_values[index]);
        try std.testing.expectEqual(want, got);
    }

    // One whole IQ3_XXS block: the f16 1.0, and group 0's `aux32` low byte 0x01, the sign code the
    // table maps to the mask byte `1000_0001`. Element 0 and element 7 of that pair come out -1.0
    // and elements 1, 6 and 8 stay at +1.0, so the grid entry, the sign table and the mask table
    // have all been read from `quant/iq_tables.zig`. A 97-byte row of this format is refused as a
    // size in the test above, so these five values say the IQ3_XXS arm ran at its own price.
    var iq3_xxs_blocks: [98]u8 = @splat(0);
    iq3_xxs_blocks[1] = 0x3C; // 1.0
    iq3_xxs_blocks[66] = 0x01; // group 0's sign field 0 is code 1
    var iq3_xxs_values: [256]f32 = undefined;
    try dequantize(.iq3_xxs, &iq3_xxs_blocks, &iq3_xxs_values);
    const iq3_xxs_at = [_]u8{ 0, 1, 6, 7, 8 };
    const iq3_xxs_made = [_]u32{ 0xBF80_0000, 0x3F80_0000, 0x3F80_0000, 0xBF80_0000, 0x3F80_0000 };
    for (iq3_xxs_at, iq3_xxs_made) |index, want| {
        const got: u32 = @bitCast(iq3_xxs_values[index]);
        try std.testing.expectEqual(want, got);
    }
}
