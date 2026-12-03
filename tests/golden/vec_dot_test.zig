//! The `vec_dot` goldens. Each of the eight formats of `tests/golden/ops/matvec.bin` that ggml
//! multiplies with a `vec_dot` gets one case in that file: its rows of model-block bytes go to that
//! format's dot as operand `a`, and the case's `vec_dot` section - the same operand `b` its f32
//! section holds, stored as the format's `vec_dot_type` - goes as operand `b`. One row and that
//! section answer one f32, and the f32 is compared with the case's ggml half bit for bit: the
//! generator pins the ggml build (`-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3
//! -ffp-contract=off`, `tests/golden/ops/README.md`), so the scalar path of each `ggml_vec_dot_*`
//! is the arithmetic pinned here. The file's five intelligence-quantization cases have no dot: this
//! test counts them and does not dot them.

const std = @import("std");
const assert = std.debug.assert;

const quant = @import("quant"); // `build.zig` points this name at `src/ops.zig`, the area root
const sample = @import("sample.zig"); // the case reader and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers
const ops = @import("ops"); // the eight dots of `src/ops/`

const files = compare.files;
const count_differences = compare.count_differences;
const f32_at = compare.f32_at;
const unwritten = compare.unwritten;

const TensorType = quant.TensorType;

/// What every dot refuses: a row cut inside a block, two rows of different element counts, and a
/// block whose products pass the bound its fold is exact over. The rows of these goldens are all
/// inside that bound, so no `error.RangeExceeded` answers them.
const DotError = error{ NotBlockAligned, SizeMismatch, RangeExceeded };

/// One format's dot: one row of weights, and that same row stored as the format's `vec_dot_type`.
const Dot = *const fn (weights: []const u8, input: []const u8) DotError!f32;

/// The dot of `kind`, and `null` for a format of the size table that has none. The switch names one
/// arm per tag of the table, so a new format reaches this file and says whether it is dotted.
fn dot_of(kind: TensorType) ?Dot {
    return switch (kind) {
        .f32 => ops.dot_f32,
        .f16 => ops.dot_f16,
        .bf16 => ops.dot_bf16,
        .q8_0 => ops.dot_q8_0,
        .q2_0 => ops.dot_q2_0,
        .q4_k => ops.dot_q4_k,
        .q5_k => ops.dot_q5_k,
        .q6_k => ops.dot_q6_k,
        .iq3_xxs, .iq3_s, .iq2_s, .iq4_nl, .iq4_xs => null,
    };
}

/// The formats of the size table that have no dot. Units: formats.
const undotted = [_]TensorType{ .iq3_xxs, .iq3_s, .iq2_s, .iq4_nl, .iq4_xs };
/// The formats of the size table that do. Units: formats.
const dotted_count: u32 = 8;

comptime {
    assert(@typeInfo(TensorType).@"enum".field_names.len == 13); // the switch covers every tag
    assert(undotted.len == 5);
    for (undotted) |kind| assert(dot_of(kind) == null);
    var dotted: u32 = 0;
    for (@typeInfo(TensorType).@"enum".field_names) |name| {
        if (dot_of(@field(TensorType, name)) != null) dotted += 1;
    }
    assert(dotted == dotted_count);
}

// Every case of the matvec file, its sections and one row's byte count, read once for the tests
// below. The sections are windows into the embedded file, so this copies only the windows.
const Walked = struct {
    cases: [sample.case_count_max]sample.Case,
    sections: [sample.case_count_max]compare.MatvecSections,
    row_bytes: [sample.case_count_max]u64, // one row of operand `a`, in bytes
    count: u32, // cases read
    end: u64, // bytes the walk covered
};

/// Test helper: the whole matvec file, walked once. Each row's byte count comes from the size table
/// and divides operand `a` into exactly `row_count` rows.
fn walk_matvec() !Walked {
    const file = files[1]; // matvec.bin, the multi-format file
    var walked: Walked = undefined;
    var position: u64 = 0;
    var read: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        assert(read < sample.case_count_max); // and one assert per case read
        walked.cases[read] = one;
        walked.sections[read] = compare.matvec_sections(file.bytes, position, one);
        walked.row_bytes[read] = try quant.row_bytes(one.tensor_type, one.vector_elements);
        assert(walked.row_bytes[read] * one.row_count == walked.sections[read].a.len);
        assert(one.vector_bytes == @as(u64, one.vector_elements) *
            sample.f32_bytes_per_element); // operand `b` is stored as f32
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        read += 1;
    }
    walked.count = read;
    walked.end = position;
    assert(walked.count == compare.matvec_cases.len); // every table entry has its case
    assert(walked.end == file.file_bytes); // and the cases are the whole file
    return walked;
}

/// Test helper: the `block`th whole block of `bytes`, which holds whole blocks of `block_bytes`.
fn block_of(bytes: []const u8, block: u64, block_bytes: u64) []const u8 {
    assert(block_bytes > 0 and bytes.len % block_bytes == 0); // whole blocks, as the dots ask
    const at: u64 = block * block_bytes;
    assert(at + block_bytes <= bytes.len); // and the block is inside the row
    return bytes[at..][0..block_bytes];
}

/// Test helper: blocks of the weights format in one row, and blocks of the format's `vec_dot_type`
/// in that case's input section. Both rows price `vector_elements`, so both counts are the same.
fn blocks_in_row(row_bytes: u64, input_bytes: u64, weight_block: u64) struct { u64, u64 } {
    const blocks = @divExact(row_bytes, weight_block);
    const input_block = @divExact(input_bytes, blocks);
    assert(blocks * weight_block == row_bytes and blocks * input_block == input_bytes);
    assert(blocks > 0 and input_block > 0); // a row of no blocks prices no dot
    return .{ blocks, input_block };
}

test "the eight dotted formats of matvec.bin each hold one case" {
    const file = files[1]; // matvec.bin
    var seen: [undotted.len]bool = @splat(false);
    var dotted: u32 = 0;
    var undotted_seen: u32 = 0;
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        if (dot_of(one.tensor_type) != null) {
            dotted += 1;
        } else {
            undotted_seen += 1;
            for (undotted, 0..) |kind, slot| {
                if (one.tensor_type == kind) seen[slot] = true;
            }
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, compare.matvec_cases.len), walked);
    try std.testing.expectEqual(dotted_count, dotted);
    try std.testing.expectEqual(@as(u32, undotted.len), undotted_seen);
    for (seen) |hit| try std.testing.expect(hit); // the five undotted are the five IQ formats
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

test "every dot reproduces ggml's rows of its matvec case bit for bit" {
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    const walked = try walk_matvec();
    var dotted_cases: u32 = 0;
    for (walked.cases, walked.sections, walked.row_bytes, 0..) |one, at, row_bytes, index| {
        if (index >= walked.count) break; // past the cases the walk read, the arrays hold nothing
        const dot = dot_of(one.tensor_type) orelse continue; // an IQ case has no dot
        dotted_cases += 1;
        for (0..one.row_count) |row| {
            made[row] = try dot(block_of(at.a, @intCast(row), row_bytes), at.vec_dot);
        }
        const rows = made[0..one.row_count];
        try std.testing.expectEqual(@as(u32, 0), count_differences(rows, at.ggml));
        for (rows) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF); // no unwritten slot
        }
    }
    try std.testing.expectEqual(dotted_count, dotted_cases);
}

// What one case's row 0 answers when it is dotted with another case's `vec_dot` section: the
// refusal that section draws, or `null` for the pair whose two sections hold the same bytes. The
// byte counts the refusals rest on, for the 2560 elements every matvec case prices: a Q8_K row is
// 2920 bytes in blocks of 292, a Q8_0 row 2720 in blocks of 34, an F32 row 10240, an F16 row 5120.
const CrossCase = struct {
    case: u32, // the case whose row 0 is dotted
    other: u32, // the case whose `vec_dot` section is the input
    refusal: ?DotError,
};

const cross_cases = [_]CrossCase{
    .{ .case = 0, .other = 12, .refusal = error.NotBlockAligned }, // 10240 F32 bytes: 35 Q8_K + 20
    .{ .case = 1, .other = 0, .refusal = null }, // both store the one operand `b` as Q8_K
    .{ .case = 4, .other = 3, .refusal = error.SizeMismatch }, // 2920 Q8_K bytes: 1460 bf16s
    .{ .case = 8, .other = 7, .refusal = error.NotBlockAligned }, // 2920 Q8_K bytes: 85 Q8_0 + 30
    .{ .case = 9, .other = 8, .refusal = error.NotBlockAligned }, // 2720 Q8_0 bytes: 9 Q8_K + 92
    .{ .case = 10, .other = 9, .refusal = error.NotBlockAligned }, // 2920 Q8_K bytes: 85 Q8_0 + 30
    .{ .case = 11, .other = 10, .refusal = error.SizeMismatch }, // 2720 Q8_0 bytes: 1360 f16s
    .{ .case = 12, .other = 11, .refusal = error.SizeMismatch }, // 5120 F16 bytes: 1280 f32s
};

test "a dot reads the bytes it is given, in order" {
    const walked = try walk_matvec();
    var shifted: u32 = 0;
    for (walked.cases, walked.sections, walked.row_bytes, 0..) |one, at, row_bytes, index| {
        if (index >= walked.count) break; // past the cases the walk read, the arrays hold nothing
        const dot = dot_of(one.tensor_type) orelse continue; // an IQ case has no dot
        const weight_block: u64 = quant.block_bytes(one.tensor_type);
        const counts = blocks_in_row(row_bytes, at.vec_dot.len, weight_block);
        const row0 = at.a[0..row_bytes];
        // The input row starting one block later, against the weights row without its last block:
        // the same element count, and every weight paired one block on.
        const later = try dot(row0[0 .. row_bytes - weight_block], at.vec_dot[counts[1]..]);
        const bits_later: u32 = @bitCast(later);
        try std.testing.expect(bits_later != @as(u32, @bitCast(f32_at(at.ggml, 0))));
        // The mirror of it: the weights row from its second block, the input row one block shorter.
        const earlier = try dot(row0[weight_block..], at.vec_dot[0 .. at.vec_dot.len - counts[1]]);
        const bits_earlier: u32 = @bitCast(earlier);
        try std.testing.expect(bits_earlier != @as(u32, @bitCast(f32_at(at.ggml, 0))));
        shifted += 1;
    }
    try std.testing.expectEqual(dotted_count, shifted);

    // And the same row 0 with the input row of another case of the file. Only a pair of cases
    // that store operand `b` identically answers the same value again, and it answers ggml's row 0.
    for (cross_cases) |pair| {
        const at = walked.sections[pair.case];
        const other = walked.sections[pair.other];
        const dot = dot_of(walked.cases[pair.case].tensor_type) orelse unreachable;
        const row0 = at.a[0..walked.row_bytes[pair.case]];
        if (pair.refusal) |want| {
            try std.testing.expectError(want, dot(row0, other.vec_dot));
        } else {
            try std.testing.expect(std.mem.eql(u8, at.vec_dot, other.vec_dot)); // the fact below
            const again = try dot(row0, other.vec_dot);
            const bits_again: u32 = @bitCast(again);
            try std.testing.expectEqual(@as(u32, @bitCast(f32_at(at.ggml, 0))), bits_again);
        }
    }
}

test "each dot refuses a row that is not whole blocks of its format" {
    const walked = try walk_matvec();
    var refused: u32 = 0;
    for (walked.cases, walked.sections, walked.row_bytes, 0..) |one, at, row_bytes, index| {
        if (index >= walked.count) break; // past the cases the walk read, the arrays hold nothing
        const dot = dot_of(one.tensor_type) orelse continue; // an IQ case has no dot
        refused += 1;
        const weight_block: u64 = quant.block_bytes(one.tensor_type);
        const counts = blocks_in_row(row_bytes, at.vec_dot.len, weight_block);
        const row0 = at.a[0..row_bytes];
        const whole = try dot(row0, at.vec_dot); // the fixture at its exact whole length
        try std.testing.expectEqual(@as(u32, 0), count_differences(&.{whole}, at.ggml[0..4]));
        // A row of no blocks prices no dot, on either operand.
        try std.testing.expectError(error.NotBlockAligned, dot(&.{}, at.vec_dot));
        try std.testing.expectError(error.NotBlockAligned, dot(row0, at.vec_dot[0..0]));
        // One byte past a whole number of blocks, on either operand.
        const long_row = at.a[0 .. row_bytes + 1];
        try std.testing.expectError(error.NotBlockAligned, dot(long_row, at.vec_dot));
        try std.testing.expectError(
            error.NotBlockAligned,
            dot(row0, at.vec_dot[0 .. at.vec_dot.len - 1]),
        );
        // And a row priced for a different element count: one block dropped from one operand.
        try std.testing.expectError(
            error.SizeMismatch,
            dot(row0, at.vec_dot[0 .. at.vec_dot.len - counts[1]]),
        );
        try std.testing.expectError(
            error.SizeMismatch,
            dot(row0[0 .. row_bytes - weight_block], at.vec_dot),
        );
    }
    try std.testing.expectEqual(dotted_count, refused);
}
