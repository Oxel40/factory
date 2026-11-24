//! The matvec goldens: the five cases of `tests/golden/ops/matvec.bin`, one per quantized format,
//! each one's operand pair handed to `src/ops/matvec.zig` and its rows compared with the two
//! halves of that case's output section - bit for bit against the exact half, and within the
//! bound the README records per format against ggml's own half, because ggml quantizes the input
//! vector to the format's `vec_dot_type` before it multiplies. The framing of those cases is
//! pinned in `ops_test.zig`, and the case table and the helpers this file shares with another op
//! test file are in `compare.zig`, which also embeds the bytes, so nothing here opens a file or
//! reads the model.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers

const files = compare.files; // this golden is the second file of the table, with five cases
const matvec_cases = compare.matvec_cases;
const f32_at = compare.f32_at; // the helpers another test file also calls
const f32_values = compare.f32_values;
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

const Tensor = @import("ops").Tensor; // the tensor pair `matvec` is handed, from `src/ops.zig`
const matvec = @import("ops").matvec; // the third op of the area: `src/ops/matvec.zig`
// The five matvec cases of `matvec.bin` hold ggml's `row_count` values first and C's `exact_dots`
// after them, and `src/ops/matvec.zig` runs that second arithmetic, so its output is pinned
// bit against the second half. Against ggml's own half it is pinned to the bound the format's
// entry in the README's "Matvec accuracy" table records: what that format's `vec_dot_type`
// quantization of the input vector costs, measured over that case's 16 rows. The bound is
// written to the six significant digits the README prints; the test below measures the same
// quantity the generator measures, `largest_relative_difference` of
// `tests/golden/gen/ops_common.h`, and prints what it finds beside these constants when
// the two disagree.
const MatvecBound = struct {
    kind: TensorType,
    relative_max: f64, // the README's figure, printed `%.6g` by `tests/golden/gen/matvec.c`
    rounding: f64, // half the width of the place that `%.6g` rounds to, in relative units
};
const matvec_bounds = [_]MatvecBound{
    .{ .kind = .q4_k, .relative_max = 0.0426469, .rounding = 5.0e-8 },
    .{ .kind = .q6_k, .relative_max = 0.0938878, .rounding = 5.0e-8 },
    .{ .kind = .iq3_s, .relative_max = 0.0325599, .rounding = 5.0e-8 },
    .{ .kind = .iq4_xs, .relative_max = 0.027051, .rounding = 5.0e-8 },
    .{ .kind = .bf16, .relative_max = 0.00478936, .rounding = 5.0e-9 },
};

comptime {
    // One bound per matvec case, in the order `matvec_cases` holds them.
    assert(matvec_bounds.len == matvec_cases.len);
    assert(matvec_bounds.len == sample.case_count_max);
    for (matvec_bounds, matvec_cases) |bound, case| {
        assert(bound.kind == case.kind); // the bound belongs to the format, not to a row
        assert(bound.relative_max > 0.0); // a bound of zero would pin an op that equals ggml
        assert(bound.rounding > 0.0 and bound.rounding < bound.relative_max / 100.0);
    }
}

/// Test helper: the operand `a` of a matvec case as the `model_files` pair `matvec` is handed:
/// the case's block bytes, and the shape its header declares, two dimensions of
/// `vector_elements` by `row_count`, which is what `matvec.c` wrote the tensor with.
fn matvec_operand_a(
    case: sample.Case,
    bytes: []const u8,
) Tensor {
    assert(bytes.len == case.tensor_bytes); // Precondition: the case's whole operand `a`
    return .{
        .info = .{
            .name = "matvec operand a",
            .dimensions = .{ case.vector_elements, case.row_count, 1, 1 },
            .dimension_count = 2,
            .tensor_type = case.tensor_type,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// Test helper: the four byte sections of the case that starts at `position` in the file. The
/// offsets come from the header the reader has already checked, which is what keeps these slices
/// inside the embedded bytes; `exact` is the second half of the output section.
const MatvecSections = struct {
    a: []const u8,
    b: []const u8,
    ggml: []const u8, // ggml's `row_count` values
    exact: []const u8, // `exact_dots`' `row_count` values
};
fn matvec_sections(file: []const u8, position: u64, case: sample.Case) MatvecSections {
    assert(case.output_values == 2 * case.row_count); // Precondition: two halves of `row_count`
    const a_start: u64 = position + sample.case_header_bytes;
    const b_start: u64 = a_start + case.tensor_bytes;
    const output_start: u64 = b_start + case.vector_bytes;
    const half: u64 = case.row_count * sample.f32_bytes_per_element;
    return .{
        .a = file[a_start..][0..case.tensor_bytes],
        .b = file[b_start..][0..case.vector_bytes],
        .ggml = file[output_start..][0..half],
        .exact = file[output_start + half ..][0..half],
    };
}

/// Test helper: the largest relative difference between `got` and `exact` over the values whose
/// exact value is not zero - the quantity `largest_relative_difference` of
/// `ops_common.h` measures, and the one the README reports per format. The second
/// field counts the values the zero skip left, and the caller checks it is every row.
fn largest_relative_difference(got: []const f32, exact: []const f32) struct { f64, u32 } {
    assert(got.len == exact.len and got.len > 0); // Precondition: one value per row
    var largest: f64 = 0.0;
    var compared: u32 = 0;
    for (got, exact) |ggml_value, exact_value| {
        const want: f64 = @floatCast(exact_value);
        if (want == 0.0) continue; // a zero exact value has no relative difference to state
        const difference: f64 = @abs((@as(f64, ggml_value) - want) / want);
        if (difference > largest) largest = difference;
        compared += 1;
    }
    return .{ largest, compared };
}

test "the matvec op reproduces the exact half of every matvec case bit for bit" {
    // `matvec.bin`, the second of the three files: it names no format, so its walk accepts the
    // five cases it holds, and every one of them is 16 rows of 2 560 elements, the widths the
    // three buffers below are sized for.
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // One call for the case's 16 rows from row 0, over one row of scratch: the exact half of
        // the output section is C's `exact_dots`, reproduced value for value.
        try matvec(rows, operand, 0, vector, &scratch);
        try std.testing.expectEqual(@as(u32, 0), count_differences(rows, at.exact));
        // Every row of the case was written, and the scratch window the op reuses holds the last
        // row it read: no slot of either keeps the quiet NaN no row of this file can produce.
        for (rows) |value| try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        for (scratch[0..one.vector_elements]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        }
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

test "the matvec op matches ggml's own rows within the bound its README records" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_row_count_max]f32 = undefined;
    var ggml: [sample.case_row_count_max]f32 = undefined;
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        try matvec(rows, operand, 0, vector, &scratch);
        // ggml's own 16 values are the first half of the output section and the exact ones the
        // second, so the distance from this op to ggml is the distance the README measured:
        f32_values(at.ggml, ggml[0..one.row_count]);
        const measured = largest_relative_difference(ggml[0..one.row_count], rows);
        const difference: f64 = measured[0];
        const bound = matvec_bounds[walked];
        assert(bound.kind == one.tensor_type); // the walk is in the table's order
        if (difference > bound.relative_max + bound.rounding) {
            std.debug.print("matvec {s}: ggml differs by {d}, the bound is {d}\n", .{
                @tagName(one.tensor_type), difference, bound.relative_max,
            });
            return error.GgmlBoundExceeded;
        }
        // The README prints `%.6g`, six significant digits, so its figure is the measured distance
        // rounded and may sit that half-digit either side of it. This is what keeps the recorded
        // bound from being slack this op sits far inside: the measured distance agrees with it.
        try std.testing.expectApproxEqAbs(bound.relative_max, difference, bound.rounding);
        // Every row of the case reached the comparison: no exact value these five cases hold is
        // zero, so the helper's zero skip left all 5 × 16 = 80 of them for the bound above.
        try std.testing.expectEqual(one.row_count, measured[1]);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
}

test "matvec refuses a short vector, a short scratch and a row past a golden case" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        const operand = matvec_operand_a(one, at.a);
        // The case's own input vector: the refusals below answer whatever it holds, and the one
        // call that is asked to succeed reproduces the exact value the case records for its row.
        f32_values(at.b, x[0..one.vector_elements]);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // The run's slots are reset for every case: a previous case's last-row call wrote slot 0,
        // and a refusal is only checkable against a buffer that starts empty of results.
        @memset(&made, unwritten);
        // One element short of a row, and a whole row of scratch: the vector's length answers.
        try std.testing.expectError(
            error.VectorLengthMismatch,
            matvec(rows, operand, 0, x[0 .. one.vector_elements - 1], &scratch),
        );
        // A whole vector, a scratch one element short of a row, and a `first_row` past the case:
        // the scratch answers, which is what tells the two refusals apart.
        try std.testing.expectError(
            error.ScratchTooSmall,
            matvec(
                rows,
                operand,
                99,
                vector,
                scratch[0 .. one.vector_elements - 1],
            ),
        );
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(rows, operand, 99, vector, &scratch),
        );
        // Neither refusal wrote a slot of the run: every one keeps the pattern no row of this
        // file produces, so a partial write before the guard would show up here.
        for (made[0..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        // Row 15 of 16 is the last the case holds, and its value is the last of the exact half;
        // row 16 is past the case, and the refusal writes no slot of the run it was given.
        @memset(&made, unwritten);
        const last: []f32 = made[0..1];
        try matvec(last, operand, one.row_count - 1, vector, &scratch);
        const at_last: u64 = (one.row_count - 1) * sample.f32_bytes_per_element;
        try std.testing.expectEqual(f32_at(at.exact, at_last), last[0]);
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(last, operand, one.row_count, vector, &scratch),
        );
        // The one-row run wrote exactly one slot: the 15 slots it was not asked for keep the
        // pattern no row of this file produces.
        for (made[1..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
    }
}

// The two halves of a case's output section, told apart here because the generator wrote both: the
// first is ggml's `row_count` rows of `ggml_mul_mat`, the second is C's `exact_dots` over the same
// operands. They are equal nowhere in this file, which is why the op test above pins ggml's half to
// a per-format bound and the exact half bit for bit.
test "the two output halves of every matvec case differ byte for byte" {
    const file = files[1]; // `matvec.bin`, the second of the three case-framing files
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        var differs: u32 = 0;
        var row: u32 = 0;
        while (row < one.row_count) : (row += 1) {
            const offset: u64 = row * sample.f32_bytes_per_element;
            if (f32_at(at.ggml, offset) != f32_at(at.exact, offset)) differs += 1;
        }
        // On every row of every case here, ggml's mul_mat is not the exact dot: it first quantizes
        // the input vector to the format's `vec_dot_type`, which is why the tolerance an op test
        // needs is a per-format bound and never `==`.
        try std.testing.expectEqual(one.row_count, differs);
        try std.testing.expect(sample.checksum(at.ggml) != sample.checksum(at.exact));
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
