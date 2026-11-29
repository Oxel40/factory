//! The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
//! `sample.zig`: the two cases `mrope.c` wrote for one attention layer of the model, what each
//! header declares, what its three sections cost, and the byte ranges the generated file gives
//! them. The same two cases, cut into one-token operands and handed to `src/ops/rope.zig`, are
//! compared value by value with the output section ggml wrote: those tests are in this file too,
//! one file per op of the golden set.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the second framing and the walk over a file
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/
const compare = @import("compare.zig");
const ops = @import("ops");
// `sample.zig` imports the quant area root, so `build.zig` gives this module the name `quant` even
// though no declaration here uses it.

const mrope_bin: []const u8 = ops_table.bytes_of("mrope.bin");

/// Dimensions of one head of the rotated operand. Units: f32 values. The GGUF key
/// `qwen4exp.attention.key_length`, and `rope_head_elements` in `mrope.c`.
const head_elements: u32 = 256;
const query_heads: u32 = 24;
const key_heads: u32 = 2;
/// Tokens of the ubatch both cases were generated with. Units: tokens. `rope_token_count` in
/// `mrope.c`; ggml's rope node insists the position operand holds four values per token for this
/// rope type (`ggml.c`, `ggml_rope_impl`).
const token_count: u32 = 4;
/// Dimensions the rotation touches: the pairs `(d, d + rot_dimensions / 2)` for `d` below half of
/// them. Units: f32 values. `qwen4exp.rope.dimension_count`, `rope_rot_dimensions` in `mrope.c`.
const rot_dimensions: u32 = 64;
/// Position values the second operand holds per token. Units: values. `GGML_MROPE_SECTIONS`, the
/// length of the section array `ggml_rope_multi` takes, and `rope_scale_count` in `mrope.c`.
const scale_count: u32 = 4;

/// One case of `mrope.bin`: the four header fields, the three derived section lengths, the
/// half-open byte range the generated file gives the case, and the FNV-1a of each of its three
/// sections.
const Case = struct {
    op_id: u32,
    element_count: u32,
    aux_count: u32,
    output_count: u32,
    input_bytes: u64,
    aux_bytes: u64,
    output_bytes: u64,
    range: compare.CaseRange,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

/// The two cases in file order: the query, then the key.
const cases = [_]Case{
    .{
        .op_id = 0,
        .element_count = 24_576,
        .aux_count = 16,
        .output_count = 24_576,
        .input_bytes = 98_304,
        .aux_bytes = 64,
        .output_bytes = 98_304,
        .range = .{ .first_byte = 0, .last_byte = 196_688 },
        .input_checksum = 2_995_375_256_648_771_191,
        .aux_checksum = 18_247_613_259_166_133_391,
        .output_checksum = 15_884_707_872_895_860_203,
    },
    .{
        .op_id = 0,
        .element_count = 2_048,
        .aux_count = 16,
        .output_count = 2_048,
        .input_bytes = 8_192,
        .aux_bytes = 64,
        .output_bytes = 8_192,
        .range = .{ .first_byte = 196_688, .last_byte = 213_152 },
        .input_checksum = 927_373_564_612_484_734,
        .aux_checksum = 18_247_613_259_166_133_391,
        .output_checksum = 6_860_540_002_307_379_228,
    },
};

const file_checksum: u64 = 7_266_179_506_480_686_375;

const positions = [_]i32{
    0, 1, 4_096, 131_071, // section 0, tokens 0..3
    0, 1, 4_096, 131_071, // section 1
    0, 1, 4_096, 131_071, // section 2
    0, 0, 0, 0, // section 3, whose width the metadata gives as zero
};

comptime {
    assert(mrope_bin.len == 213_152);
    assert(cases.len == sample.op_case_count);
    assert(cases[0].range.last_byte - cases[0].range.first_byte ==
        sample.op_header_bytes + cases[0].input_bytes + cases[0].aux_bytes + cases[0].output_bytes);
    assert(compare.cover_of(&cases, mrope_bin.len) == .ok);
    // The widest of the two rope cases holds 24 576 elements and as many outputs, under both
    // limits.
    assert(cases[0].element_count == @as(u32, 24_576));
    assert(cases[0].output_count == @as(u32, 24_576));
    assert(cases[0].aux_count == token_count * scale_count);
    assert(token_count * scale_count == positions.len);
}

/// Test helper: the `i32` of a section that starts `at` bytes into it.
fn i32_at(bytes: []const u8, at: u64) i32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return std.mem.readInt(i32, bytes[@intCast(at)..][0..4], .little);
}

/// Test helper: one case header of the second op framing as the generator writes it, four
/// little-endian `u32` and nothing else.
fn op_header(op_id: u32, element_count: u32, aux_count: u32, output_count: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], op_id, .little);
    std.mem.writeInt(u32, bytes[4..8], element_count, .little);
    std.mem.writeInt(u32, bytes[8..12], aux_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_count, .little);
    return bytes;
}

/// Test helper: the first case of `bytes`, thrown away.
fn first_op_case(bytes: []const u8, expected: u32) !void {
    var walk = try sample.OpCases.init(bytes, expected);
    _ = try walk.next();
}

/// Test helper: the whole walk of `bytes`, thrown away, so a limit test can ask what it answers.
fn drain(bytes: []const u8, expected: u32) !void {
    var walk = try sample.OpCases.init(bytes, expected);
    while (try walk.next()) |_| {}
}

/// Test helper: the bits of the f32 that starts `at` bytes into `bytes`.
fn bits_at(bytes: []const u8, at: u64) u32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little);
}

test "the two mRoPE cases are framed as their header says and sit where the byte map says" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    var seen: u32 = 0;
    var position: u64 = 0;
    while (try walk.next()) |got| {
        const want = cases[seen];
        seen += 1;
        try std.testing.expectEqual(want.op_id, got.op_id);
        try std.testing.expectEqual(want.element_count, got.element_count);
        try std.testing.expectEqual(want.aux_count, got.aux_count);
        try std.testing.expectEqual(want.output_count, got.output_count);
        try std.testing.expectEqual(want.input_bytes, got.input_bytes);
        try std.testing.expectEqual(want.aux_bytes, got.aux_bytes);
        try std.testing.expectEqual(want.output_bytes, got.output_bytes);
        try std.testing.expectEqual(@as(u64, got.input.len), got.input_bytes);
        try std.testing.expectEqual(@as(u64, got.aux.len), got.aux_bytes);
        try std.testing.expectEqual(@as(u64, got.output.len), got.output_bytes);
        try std.testing.expectEqual(want.range.first_byte, position);
        const consumed: u64 =
            sample.op_header_bytes + got.input_bytes + got.aux_bytes + got.output_bytes;
        try std.testing.expectEqual(want.range.last_byte, position + consumed);
        position += consumed;
        const header_end: u64 = want.range.first_byte + sample.op_header_bytes;
        const input_section = mrope_bin[@intCast(header_end)..][0..got.input_bytes];
        try std.testing.expect(std.mem.eql(u8, got.input, input_section));
        const aux_start: u64 = header_end + got.input_bytes;
        try std.testing.expect(std.mem.eql(
            u8,
            got.aux,
            mrope_bin[@intCast(aux_start)..][0..got.aux_bytes],
        ));
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), seen);
    try std.testing.expectEqual(@as(u32, sample.op_case_count), walk.walked);
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the walk ends at the file's end
    assert(position == cases[1].range.last_byte);
}

test "the mRoPE file holds one case for the query and one for the key" {
    const query_case_heads: u32 = cases[0].element_count / (head_elements * token_count);
    const key_case_heads: u32 = cases[1].element_count / (head_elements * token_count);
    try std.testing.expectEqual(query_heads, query_case_heads);
    try std.testing.expectEqual(key_heads, key_case_heads);
    try std.testing.expectEqual(query_heads * head_elements * token_count, cases[0].element_count);
    try std.testing.expectEqual(key_heads * head_elements * token_count, cases[1].element_count);
    for (cases) |row| {
        try std.testing.expectEqual(token_count * scale_count, row.aux_count);
        try std.testing.expectEqual(row.element_count, row.output_count);
        try std.testing.expectEqual(row.input_bytes, row.output_bytes);
    }
    try std.testing.expectEqual(cases[0].aux_count, cases[1].aux_count);
    const element_ratio: u32 = cases[0].element_count / cases[1].element_count;
    try std.testing.expectEqual(query_heads / key_heads, element_ratio);
}

test "RoPE copies every dimension past its rotation and leaves the token at position 0 alone" {
    var copied: u64 = 0; // values the op hands through untouched
    var moved = [2][token_count]u64{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    while (try walk.next()) |row| {
        const case_row: u1 = if (row.element_count == cases[0].element_count) 0 else 1;
        const heads: u64 = row.element_count / (head_elements * token_count);
        const values_per_head: u64 = @as(u64, head_elements) * heads;
        for (0..token_count) |token| {
            for (0..heads) |head| {
                for (0..head_elements) |dimension| {
                    const token_start: u64 = @as(u64, @intCast(token)) * values_per_head;
                    const head_start: u64 = @as(u64, @intCast(head)) * head_elements;
                    const dim: u64 = @intCast(dimension);
                    const at: u64 = (token_start + head_start + dim) * 4;
                    const same = bits_at(row.input, at) == bits_at(row.output, at);
                    // Two reasons a value comes back as it went in. ggml rotates the pairs `(d, d +
                    // n_rot / 2)` for `d` below its `n_rot` and copies the channels past `n_rot`
                    // straight from its input - `ggml_compute_forward_rope_flt` of
                    // `ggml-cpu/ops.cpp` - so with the model's `n_rot` of 64 that is dimensions
                    // 64..255 of every head of every token. And every position of the first token
                    // is 0, so its `cos 0` is 1 and its `sin 0` is 0 and all 256 dimensions of that
                    // token come back unchanged, rotated span included.
                    if (token == 0 or dimension >= rot_dimensions) {
                        try std.testing.expect(same);
                        copied += 1;
                    } else if (!same) {
                        moved[case_row][token] += 1;
                    }
                }
            }
        }
    }
    // The count of copied values, from the shape of the two cases and not from the loop: the 192
    // dimensions past the rotation of each of 24 + 2 heads of each of 4 tokens, plus the 64
    // dimensions of the rotation of the one token whose positions are all zero -
    // 192 x 26 x 4 + 64 x 26 = 19 968 + 1 664 = 21 632.
    try std.testing.expectEqual(@as(u64, 21_632), copied);
    try std.testing.expectEqual(@as(u64, 1_536), moved[0][2]);
    try std.testing.expectEqual(@as(u64, 1_536), moved[0][3]);
    try std.testing.expectEqual(@as(u64, 128), moved[1][2]);
    try std.testing.expectEqual(@as(u64, 128), moved[1][3]);
    try std.testing.expectEqual(@as(u64, 1_523), moved[0][1]);
    try std.testing.expectEqual(@as(u64, 127), moved[1][1]);
    try std.testing.expectEqual(@as(u64, 4_595), moved[0][1] + moved[0][2] + moved[0][3]);
    try std.testing.expectEqual(@as(u64, 383), moved[1][1] + moved[1][2] + moved[1][3]);
}

test "the four tokens of a case rotate by different amounts" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    while (try walk.next()) |row| {
        const heads: u32 = row.element_count / (head_elements * token_count);
        const token_bytes: u64 = @as(u64, head_elements) * @as(u64, heads) * 4;
        var written: [token_count]u64 = undefined; // one output section per token
        var read: [token_count]u64 = undefined; // and one input section per token
        for (0..token_count) |token| {
            const at: u64 = @as(u64, token) * token_bytes;
            const wrote = row.output[@intCast(at)..][0..@intCast(token_bytes)];
            const read_section = row.input[@intCast(at)..][0..@intCast(token_bytes)];
            written[token] = sample.checksum(wrote);
            read[token] = sample.checksum(read_section);
        }
        var first: u32 = 1;
        while (first < token_count) : (first += 1) {
            var second: u32 = 0;
            while (second < first) : (second += 1) {
                assert(written[first] != written[second]);
                assert(read[first] != read[second]);
            }
        }
        // Token 1 is not copied through: its output section differs from its own input section,
        // which is what a generator that wrote its input into its output would fail.
        assert(written[1] != read[1]);
    }
}

test "the positions of the cases are four sections, not four interleaved values" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    const first = try walk.next();
    assert(first != null);
    const second = try walk.next();
    assert(second != null);
    for ([_]sample.OpCase{ first.?, second.? }) |row| {
        for (positions, 0..) |want, at| {
            try std.testing.expectEqual(want, i32_at(row.aux, @as(u64, at) * 4));
        }
        try std.testing.expectEqual(@as(i32, 131_071), i32_at(row.aux, 3 * 4));
        try std.testing.expectEqual(@as(i32, 0), i32_at(row.aux, 12 * 4));
    }
    // Both cases carry the same 64 bytes of positions: the query and the key of one ubatch.
    try std.testing.expect(std.mem.eql(u8, first.?.aux, second.?.aux));
}

test "a case header shorter than its 16 bytes is refused" {
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..15], sample.op_id_mrope),
    );
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..1], sample.op_id_mrope),
    );
    // An empty file holds no case at all, and `init` answers that itself: a walk begun on it would
    // report a file it had already covered, because its first `next` sees no bytes left.
    try std.testing.expectError(error.TruncatedOpCase, sample.OpCases.init("", sample.op_id_mrope));
}

test "a case that names an op the framing does not define is refused" {
    var head: [16]u8 = undefined;
    @memcpy(&head, mrope_bin[0..16]); // op_id 0, 24 576 elements, 16 positions, 24 576 outputs
    std.mem.writeInt(u32, head[0..4], 1, .little);
    try std.testing.expectError(error.UnknownOp, first_op_case(&head, sample.op_id_mrope));
    std.mem.writeInt(u32, head[0..4], 0xFFFF_FFFF, .little);
    try std.testing.expectError(error.UnknownOp, first_op_case(&head, sample.op_id_mrope));
    @memcpy(&head, mrope_bin[0..16]);
    try std.testing.expectError(error.UnknownOp, first_op_case(&head, 1));
}

test "a case declaring a nonzero op id is read as the little-endian number it is" {
    // A whole minimal case of the second framing: 16 bytes of header, one f32 of the rotated
    // operand, one position and one f32 written, 28 bytes in all, declaring op id 1. A caller that
    // asks for id 1 walks it, because those four id bytes are the little-endian number 1. Read big
    // endian they name 16 777 216 and the id guard refuses the case its caller named.
    var whole: [28]u8 = undefined;
    @memcpy(whole[0..16], &op_header(1, 1, 1, 1));
    @memset(whole[16..], 0x5c); // the three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&whole, 1);
    const got = try walk.next();
    assert(got != null);
    try std.testing.expectEqual(@as(u32, 1), got.?.op_id);
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    try std.testing.expectError(error.UnknownOp, first_op_case(&whole, sample.op_id_mrope));
}

test "a case with an empty section is refused" {
    // One input per field of the empty guard, the other two left at the file's real values. A guard
    // missing one of its three terms would answer `TruncatedOpCase` for that buffer, or read the
    // case: the first header field is the op id, which the id guard already accepted.
    const count_offsets = [_]u64{ 4, 8, 12 }; // element_count, aux_count, output_count
    for (count_offsets) |at| {
        var head: [16]u8 = undefined;
        @memcpy(&head, mrope_bin[0..16]);
        assert(std.mem.readInt(u32, head[@intCast(at)..][0..4], .little) > 0);
        std.mem.writeInt(u32, head[@intCast(at)..][0..4], 0, .little);
        try std.testing.expectError(error.EmptyOpCase, first_op_case(&head, sample.op_id_mrope));
    }
}

test "a count over its named maximum is refused before it sizes anything" {
    var head: [16]u8 = undefined;
    @memcpy(&head, mrope_bin[0..16]);
    std.mem.writeInt(u32, head[4..8], sample.op_element_count_max + 1, .little);
    try std.testing.expectError(error.TooManyOpElements, first_op_case(&head, sample.op_id_mrope));
    // Far past it: a guard that measured the sections first would answer `TruncatedOpCase` for this
    // 16-byte buffer, so this input is the one that pins the limit guard above the length guard.
    std.mem.writeInt(u32, head[4..8], std.math.maxInt(u32), .little);
    try std.testing.expectError(error.TooManyOpElements, first_op_case(&head, sample.op_id_mrope));
    @memcpy(&head, mrope_bin[0..16]);
    std.mem.writeInt(u32, head[8..12], sample.op_aux_count_max + 1, .little);
    try std.testing.expectError(error.TooManyOpAuxValues, first_op_case(&head, sample.op_id_mrope));
    @memcpy(&head, mrope_bin[0..16]);
    std.mem.writeInt(u32, head[12..16], sample.op_output_count_max + 1, .little);
    try std.testing.expectError(
        error.TooManyOpOutputValues,
        first_op_case(&head, sample.op_id_mrope),
    );
    // On the other side of each bound: the file's first case declares 24 576 elements and 24 576
    // outputs, both under their limit, and 16 positions against a limit of 512, and it reads. A
    // guard written `>=` would refuse the golden file.
    try first_op_case(mrope_bin, sample.op_id_mrope);
}

test "the position limit prices 512 values and refuses the 513th" {
    // The buffer is a whole case at the limit: 16 bytes of header, one f32 of the rotated operand,
    // 512 positions at 4 bytes each and one f32 written, which is 2 072 bytes. That case reads, so
    // the limit is not lower than 512 and the guard is not written `>=`.
    var at_limit: [2_072]u8 = undefined;
    @memcpy(at_limit[0..16], &op_header(sample.op_id_mrope, 1, 512, 1));
    @memset(at_limit[16..], 0x5c); // the three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&at_limit, sample.op_id_mrope);
    const got = try walk.next();
    assert(got != null);
    try std.testing.expectEqual(@as(u32, 512), got.?.aux_count);
    try std.testing.expectEqual(@as(u64, 4), got.?.input.len);
    try std.testing.expectEqual(@as(u64, 2_048), got.?.aux.len); // 512 values priced before a slice
    try std.testing.expectEqual(@as(u64, 4), got.?.output.len);
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    // The 513th position, in a 16-byte header whose two f32 sections cost 4 bytes each: those 513
    // values price 2 052 bytes this buffer does not hold, so a limit guard sitting below the total
    // length guard would answer `TruncatedOpCase` for it, and a limit of 513 would read the case.
    const one_past = op_header(sample.op_id_mrope, 1, 513, 1);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        first_op_case(&one_past, sample.op_id_mrope),
    );
}

test "a header that trips two guards answers the guard that comes first" {
    // One header with no positions *and* 99 585 elements, one past the 99 584 bound: it is an empty
    // case, not an over-large one, because the empty guard sits above the element limit.
    const empty_and_past_elements = op_header(sample.op_id_mrope, 99_585, 0, 1);
    try std.testing.expectError(
        error.EmptyOpCase,
        first_op_case(&empty_and_past_elements, sample.op_id_mrope),
    );
    // 99 585 elements *and* 513 positions, each past its own bound: of the three limits the element
    // one is read first, so it answers and the position limit never runs.
    const past_elements_and_aux = op_header(sample.op_id_mrope, 99_585, 513, 1);
    try std.testing.expectError(
        error.TooManyOpElements,
        first_op_case(&past_elements_and_aux, sample.op_id_mrope),
    );
    // 513 positions *and* 99 073 written values, one past the 99 072 bound: the position limit
    // comes first, so it answers and the output limit never runs.
    const past_aux_and_output = op_header(sample.op_id_mrope, 1, 513, 99_073);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        first_op_case(&past_aux_and_output, sample.op_id_mrope),
    );
}

test "a file cut inside a section is refused" {
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0 .. 16 + 4], sample.op_id_mrope),
    );
    // After case 0's input and four bytes of its positions.
    const aux_cut: u64 = 16 + cases[0].input_bytes + 4;
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..@intCast(aux_cut)], sample.op_id_mrope),
    );
    const out_cut: u64 = aux_cut + cases[0].aux_bytes + 4;
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..@intCast(out_cut)], sample.op_id_mrope),
    );
    var walk = try sample.OpCases.init(mrope_bin[0 .. mrope_bin.len - 1], sample.op_id_mrope);
    const one = try walk.next();
    assert(one != null);
    const first_case_bytes: u64 = sample.op_header_bytes + one.?.input_bytes + one.?.aux_bytes +
        one.?.output_bytes;
    try std.testing.expectEqual(@as(u64, cases[0].range.last_byte), first_case_bytes);
    try std.testing.expectError(error.TruncatedOpCase, walk.next());
}

test "a case after the last one is refused, not walked" {
    // Four cases where the file limit is three. The limit fires before the next header is read, so
    // the answer is the limit and not a short read.
    var doubled: [mrope_bin.len * 2]u8 = undefined;
    @memcpy(doubled[0..mrope_bin.len], mrope_bin);
    @memcpy(doubled[mrope_bin.len..], mrope_bin);
    assert(doubled.len == 426_304);
    try std.testing.expectError(error.OpCaseCountTooLarge, drain(&doubled, sample.op_id_mrope));
    try drain(mrope_bin, sample.op_id_mrope);
    try drain(mrope_bin, sample.op_id_mrope);
    // The file plus a copy of its first case, 213 152 + 196 688 bytes.
    // A guard of `walked == op_case_count_max - 1` refuses this input on its third case, which is
    // what the two lines below say, and one of `walked == op_case_count_max + 1` walks the four
    // cases above instead.
    var three: [mrope_bin.len + cases[0].range.last_byte]u8 = undefined;
    @memcpy(three[0..mrope_bin.len], mrope_bin);
    @memcpy(three[mrope_bin.len..], mrope_bin[0..cases[0].range.last_byte]);
    assert(three.len == 409_840); // 213 152 + 196 688: both cases of the file, then the first again
    var at_limit = try sample.OpCases.init(&three, sample.op_id_mrope);
    var handed: u32 = 0;
    while (try at_limit.next()) |_| handed += 1;
    try std.testing.expectEqual(@as(u32, sample.op_case_count_max), handed);
    try std.testing.expectEqual(@as(u32, sample.op_case_count_max), at_limit.walked);
    try std.testing.expectEqual(@as(u64, 0), at_limit.rest.len); // covered: no tail left to refuse
}

test "the mRoPE case sections are pinned by their checksums" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    var index: u32 = 0;
    while (try walk.next()) |row| : (index += 1) {
        try std.testing.expectEqual(cases[index].input_checksum, sample.checksum(row.input));
        try std.testing.expectEqual(cases[index].aux_checksum, sample.checksum(row.aux));
        try std.testing.expectEqual(cases[index].output_checksum, sample.checksum(row.output));
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), index);
    try std.testing.expectEqual(file_checksum, sample.checksum(mrope_bin));
}

/// The widest one-token operand of the two walks: 256 x 24 values. Units: f32 elements.
const token_elements_max: u32 = head_elements * query_heads; // 6 144

// The nine parameters of the model's rope call, the values the README's mRoPE section records for
// `qwen4exp`. They are written out here rather than read from GGUF metadata, which is what the
// `model` area will hand them to the op from.
const model = ops.MropeParameters{
    .n_rot = 64,
    .sections = .{ 11, 11, 10, 0 },
    .freq_base = 10_000_000.0,
    .freq_scale = 1.0,
    .ext_factor = 0.0,
    .attn_factor = 1.0,
    .beta_fast = 32.0,
    .beta_slow = 1.0,
    .n_ctx_orig = 262_144,
};

/// The largest difference this op is allowed against its golden walk, in f32 ulps per element. It
/// is the measured worst of the two walks, not a round number: the query case reaches 128 ulps at
/// element 20 504 - head 8, channel 24, one element of the 24th pair of the chain that starts at
/// position 131 071 - and the key case 2 ulps at element 1 330. Every one of the 70 differences is
/// one element of one of the three pairs whose `@sin` answers 1 ulp away from the generator's
/// `sinf`, carried through the two products of `rotate_pairs` of `ggml-cpu/ops.cpp`.
const mrope_ulp_max: u32 = 128;

/// The three pairs of a head whose sine moves, as a bit mask over pair numbers: 3, 18 and 24. Every
/// differing element of either case is an element of one of them, and no element of any other pair
/// differs, which is what makes the 70 differences a property of three `@sin` calls rather than of
/// the rotation itself.
const moved_pairs: u32 = (@as(u32, 1) << 3) | (@as(u32, 1) << 18) | (@as(u32, 1) << 24);

const unwritten = compare.unwritten;
const ulp_difference = compare.ulp_difference; // the ulp harness of the whole golden area
const worst_ulp_difference = compare.worst_ulp_difference;

/// What one case of this file reports: the shared report over its whole output section, plus this
/// file's own mask of the rotated pairs whose element differs.
const CaseReport = struct { report: compare.Report, moved: u32 };

/// Test helper: the bit mask of the pair numbers whose element differs between the `made.len`
/// values of a case's output section and the f32 values `output` holds beside them. A differing
/// element outside the rotated span of its head is a bug in this op, not a difference of sines:
/// everything from element `n_rot` of a head to the end of that head is a copy of the input.
fn moved_pair_mask(made: []const f32, output: []const u8) u32 {
    assert(made.len * sample.f32_bytes_per_element == output.len); // one f32 per four bytes
    const half: u32 = model.n_rot / 2;
    var mask: u32 = 0;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const bits = std.mem.readInt(u32, output[at..][0..4], .little);
        if (ulp_difference(value, @bitCast(bits)) == 0) continue;
        const channel: u32 = @intCast(index % head_elements);
        assert(channel < model.n_rot); // a copy, never a difference
        const pair: u32 = if (channel < half) channel else channel - half;
        mask |= @as(u32, 1) << @as(u5, @intCast(pair));
    }
    return mask;
}

/// Test helper: the position ids of one token, read out of the case's second operand. That operand
/// is `GGML_MROPE_SECTIONS` (4) ids per token in the order the generator wrote them - the first
/// dimension's four tokens, then the second's, then the third's, then the fourth's - so the id of a
/// dimension of a token sits at `dimension * token_count + token` (`tests/golden/gen/mrope.c`).
fn token_positions(aux: []const u8, token: u32) [4]i32 {
    assert(aux.len == token_count * 4 * @as(u32, @sizeOf(i32))); // four ids of four tokens
    var ids: [4]i32 = undefined;
    for (0..4) |dimension| {
        const at = (dimension * token_count + token) * @as(u32, @sizeOf(i32));
        ids[dimension] = std.mem.readInt(i32, aux[at..][0..4], .little);
    }
    return ids;
}

fn compare_case(case: sample.OpCase, heads: u32) !CaseReport {
    const elements = head_elements * heads * token_count;
    try std.testing.expectEqual(elements, case.element_count); // the README's widths
    try std.testing.expectEqual(@as(u32, token_count) * 4, case.aux_count); // four ids, four tokens
    try std.testing.expectEqual(case.element_count, case.output_count); // it writes its shape
    const per_token: u32 = case.element_count / token_count;
    try std.testing.expect(per_token <= token_elements_max);
    const token_bytes: u32 = per_token * @as(u32, @sizeOf(f32));
    try std.testing.expect(token_bytes * token_count == case.input.len);
    var x: [token_elements_max]f32 = undefined;
    var made: [token_elements_max]f32 = @splat(unwritten);
    var whole: [token_elements_max * token_count]f32 = @splat(unwritten);
    var token: u32 = 0;
    while (token < token_count) : (token += 1) {
        const from = token * token_bytes;
        compare.f32_values(case.input[from..][0..token_bytes], x[0..per_token]);
        const ids = token_positions(case.aux, token);
        ops.mrope(made[0..per_token], x[0..per_token], head_elements, ids, model);
        for (made[0..per_token], 0..) |value, index| {
            whole[token * per_token + index] = value;
        }
    }
    // The four tokens' sections concatenate to the case's output section: `token_bytes *
    // token_count == case.input.len` above and `element_count == output_count` price it, so one
    // scan over the gathered operand sees exactly the pairs the four per-token scans saw.
    const values = whole[0..@intCast(case.element_count)];
    return .{
        .report = worst_ulp_difference(values, case.output),
        .moved = moved_pair_mask(values, case.output),
    };
}

test "both walks of mrope.bin rotate to within three sines of ulp of what ggml wrote" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    const heads = [_]u32{ query_heads, key_heads };
    const differing = [_]u32{ 64, 6 };
    const worst_ulp = [_]u32{ 128, 2 };
    const worst_index = [_]u32{ 20_504, 1_330 };
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try walk.next()) |case| : (walked += 1) {
        const found = try compare_case(case, heads[walked]);
        try std.testing.expectEqual(differing[walked], found.report.differing_elements);
        try std.testing.expectEqual(worst_ulp[walked], found.report.worst_ulp);
        try std.testing.expectEqual(worst_index[walked], found.report.worst_index);
        if (found.report.worst_ulp > worst_of_both) worst_of_both = found.report.worst_ulp;
        try std.testing.expectEqual(moved_pairs, found.moved);
    }
    try std.testing.expectEqual(@as(u32, 2), walked); // two walks, the query and the key
    try std.testing.expectEqual(mrope_ulp_max, worst_of_both);
}

test "the positions of both walks are the four blocks of four ids the generator wrote" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    const ids = [_]i32{ 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 0, 0, 0 };
    while (try walk.next()) |case| {
        try std.testing.expectEqual(@as(u32, 16), case.aux_count);
        for (0..4) |token| {
            const got = token_positions(case.aux, @intCast(token));
            for (0..4) |dimension| {
                try std.testing.expectEqual(ids[dimension * 4 + token], got[dimension]);
            }
        }
    }
}

test "the ulp distance counts f32 steps, and the bound sits between 128 and 129 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_128: f32 = @bitCast(@as(u32, 0x3F80_0080));
    const up_129: f32 = @bitCast(@as(u32, 0x3F80_0081));
    try std.testing.expectEqual(@as(u32, 128), ulp_difference(one, up_128));
    try std.testing.expectEqual(@as(u32, 129), ulp_difference(one, up_129));
    // The bound on both sides of itself, measured against the distance the op is judged by: 128
    // steps fit it and 129 do not, so moving `mrope_ulp_max` by one fails here.
    try std.testing.expect(ulp_difference(one, up_128) <= mrope_ulp_max);
    try std.testing.expect(!(ulp_difference(one, up_129) <= mrope_ulp_max));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = unwritten; // what an unwritten output slot holds
    try std.testing.expect(!(ulp_difference(nan, one) <= mrope_ulp_max));
}
