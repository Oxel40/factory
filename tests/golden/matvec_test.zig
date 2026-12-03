//! The matvec goldens: the 13 cases of `tests/golden/ops/matvec.bin`, one per format the model
//! stores. Each case's operand pair goes to `src/ops/matvec.zig`, and its rows are compared bit for
//! bit with the half ggml wrote, because the op quantizes the input vector to the format's
//! `vec_dot_type` and dots with it as ggml does. The other half, C's exact dot over the same
//! operands, is the reference that half is measured against: the README's per-format bound is the
//! distance between the two, and the op is not it.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers

const files = compare.files; // this golden is the second file of the table, with 13 cases
const matvec_cases = compare.matvec_cases;
const f32_at = compare.f32_at; // the helpers another test file also calls
const f32_values = compare.f32_values;
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

const Tensor = @import("ops").Tensor; // the tensor pair `matvec` is handed, from `src/ops.zig`
const matvec = @import("ops").matvec; // the third op of the area: `src/ops/matvec.zig`
const matvec_input_row_bytes = @import("ops").matvec_input_row_bytes; // the price of its input row
// The `vec_dot_type` dots of `src/ops/vec_dot_float.zig`, `vec_dot_q8_0.zig`,
// `vec_dot_k_quants.zig` and `vec_dot_iq.zig`, the arithmetic ggml itself runs over the
// `vec_dot` sections below.
const dot_f32 = @import("ops").dot_f32;
const dot_f16 = @import("ops").dot_f16;
const dot_bf16 = @import("ops").dot_bf16;
const dot_q8_0 = @import("ops").dot_q8_0;
const dot_q2_0 = @import("ops").dot_q2_0;
const dot_q4_k = @import("ops").dot_q4_k;
const dot_q5_k = @import("ops").dot_q5_k;
const dot_q6_k = @import("ops").dot_q6_k;
const dot_iq4_nl_q8_0 = @import("ops").dot_iq4_nl_q8_0;
const dot_iq4_xs_q8_K = @import("ops").dot_iq4_xs_q8_K;
const dot_iq3_xxs_q8_K = @import("ops").dot_iq3_xxs_q8_K;
const dot_iq3_s_q8_K = @import("ops").dot_iq3_s_q8_K;
const dot_iq2_s_q8_K = @import("ops").dot_iq2_s_q8_K;
// The 13 matvec cases of `matvec.bin` hold ggml's `row_count` values first and C's
// `exact_dots` after them, and `src/ops/matvec.zig` runs that second arithmetic, so its output is
// pinned bit against the second half.
const MatvecBound = struct {
    kind: TensorType,
    relative_max: f64, // the README's figure, printed `%.6g` by `tests/golden/gen/matvec.c`
    rounding: f64, // half the width of the place that `%.6g` rounds to, in relative units
};
const matvec_bounds = [_]MatvecBound{
    .{ .kind = .q4_k, .relative_max = 0.0426469, .rounding = 5.0e-8 },
    .{ .kind = .q6_k, .relative_max = 0.118054, .rounding = 5.0e-7 },
    .{ .kind = .iq3_s, .relative_max = 0.0740405, .rounding = 5.0e-8 },
    .{ .kind = .iq4_xs, .relative_max = 0.121816, .rounding = 5.0e-7 },
    .{ .kind = .bf16, .relative_max = 0.00682631, .rounding = 5.0e-9 },
    .{ .kind = .iq4_nl, .relative_max = 0.0387928, .rounding = 5.0e-8 },
    .{ .kind = .iq3_xxs, .relative_max = 0.0201616, .rounding = 5.0e-8 },
    .{ .kind = .iq2_s, .relative_max = 2.8083, .rounding = 5.0e-5 },
    .{ .kind = .q2_0, .relative_max = 0.153269, .rounding = 5.0e-7 },
    .{ .kind = .q5_k, .relative_max = 0.0271635, .rounding = 5.0e-8 },
    .{ .kind = .q8_0, .relative_max = 0.161054, .rounding = 5.0e-7 },
    .{ .kind = .f16, .relative_max = 0.0154996, .rounding = 5.0e-8 },
    .{ .kind = .f32, .relative_max = 3.85626e-06, .rounding = 5.0e-12 },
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
/// the case's block bytes, and the shape its header declares.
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
/// inside the embedded bytes.
const MatvecSections = struct {
    a: []const u8,
    b: []const u8,
    vec_dot: []const u8, // operand `b` as the case's `vec_dot_type` stores it
    ggml: []const u8, // ggml's `row_count` values
    exact: []const u8, // `exact_dots`' `row_count` values
};
fn matvec_sections(file: []const u8, position: u64, case: sample.Case) MatvecSections {
    assert(case.output_values == 2 * case.row_count); // Precondition: two halves of `row_count`
    const a_start: u64 = position + sample.case_header_bytes;
    const b_start: u64 = a_start + case.tensor_bytes;
    const vec_dot_start: u64 = b_start + case.vector_bytes;
    const output_start: u64 = vec_dot_start + case.vec_dot_bytes;
    const half: u64 = case.row_count * sample.f32_bytes_per_element;
    return .{
        .a = file[a_start..][0..case.tensor_bytes],
        .b = file[b_start..][0..case.vector_bytes],
        .vec_dot = file[vec_dot_start..][0..case.vec_dot_bytes],
        .ggml = file[output_start..][0..half],
        .exact = file[output_start + half ..][0..half],
    };
}

/// Test helper: the largest relative difference between `got` and `exact` over the values whose
/// exact value is not zero - the quantity `largest_relative_difference` of `ops_common.h` measures.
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

/// The widest input row a case needs: the widest operand `b` of the file in F32, the only
/// `vec_dot_type` as wide as the vector it comes from. Units: bytes.
const input_row_bytes_max: u64 =
    @as(u64, sample.case_vector_elements_max) * sample.f32_bytes_per_element;
/// The byte that says no input row was written to that slot of the scratch.
const unwritten_byte: u8 = 0xFF;

test "the matvec op writes ggml's rows of every matvec case bit for bit" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [input_row_bytes_max]u8 = @splat(unwritten_byte);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var rows_compared: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // The op's input row is the case's `vec_dot` section, priced by the op's own bound rather
        // than by the header field that states its size.
        const price: u64 = try matvec_input_row_bytes(one.tensor_type, one.vector_elements);
        try std.testing.expectEqual(one.vec_dot_bytes, price);
        try matvec(rows, operand, 0, vector, scratch[0..price]);
        try std.testing.expectEqual(@as(u32, 0), count_differences(rows, at.ggml));
        for (rows) |value| try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        // The bytes left in the scratch are the quantized vector: the case's own `vec_dot` section,
        // byte for byte, in all thirteen formats. F32's `from_float` copies, so its section is
        // operand `b` and its input row is the input vector itself.
        try std.testing.expectEqualSlices(u8, at.vec_dot, scratch[0..price]);
        // The exact half is the other arithmetic, and this op answers it on no row of any case.
        try std.testing.expect(@as(u32, 0) < count_differences(rows, at.exact));
        rows_compared += one.row_count;
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
    // Every case holds `case_row_count_max` rows, and every one of them was compared.
    try std.testing.expectEqual(
        @as(u32, matvec_cases.len * sample.case_row_count_max),
        rows_compared,
    );
}

test "ggml's half of every matvec case sits within the bound its README records" {
    const file = files[1];
    var ggml: [sample.case_row_count_max]f32 = undefined;
    var exact: [sample.case_row_count_max]f32 = undefined;
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.ggml, ggml[0..one.row_count]);
        f32_values(at.exact, exact[0..one.row_count]);
        const measured = largest_relative_difference(
            ggml[0..one.row_count],
            exact[0..one.row_count],
        );
        const difference: f64 = measured[0];
        const bound = matvec_bounds[walked];
        assert(bound.kind == one.tensor_type); // the walk is in the table's order
        if (difference > bound.relative_max + bound.rounding) {
            std.debug.print("matvec {s}: ggml differs by {d}, the bound is {d}\n", .{
                @tagName(one.tensor_type), difference, bound.relative_max,
            });
            return error.GgmlBoundExceeded;
        }
        // This is what keeps the recorded bound from being slack this case sits far inside: the
        // measured distance agrees with it.
        try std.testing.expectApproxEqAbs(bound.relative_max, difference, bound.rounding);
        try std.testing.expectEqual(one.row_count, measured[1]);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
}

test "matvec refuses a short vector, a short input row and a row past a golden case" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [input_row_bytes_max]u8 = @splat(unwritten_byte);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        const operand = matvec_operand_a(one, at.a);
        f32_values(at.b, x[0..one.vector_elements]);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        const price: u64 = try matvec_input_row_bytes(one.tensor_type, one.vector_elements);
        assert(price <= input_row_bytes_max); // Precondition: the scratch holds this case's row
        @memset(&made, unwritten);
        @memset(&scratch, unwritten_byte);
        // One element short of a row, whole input-row scratch: the vector's length answers.
        try std.testing.expectError(
            error.VectorLengthMismatch,
            matvec(rows, operand, 0, x[0 .. one.vector_elements - 1], scratch[0..price]),
        );
        // A whole vector, one byte short of the input row the op prices, and a `first_row` past the
        // case: the scratch answers, which is what tells the two refusals apart.
        try std.testing.expectError(
            error.ScratchTooSmall,
            matvec(rows, operand, 99, vector, scratch[0 .. price - 1]),
        );
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(rows, operand, 99, vector, scratch[0..price]),
        );
        for (made[0..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        // None of the three refusals quantized anything into the row it was given.
        for (scratch[0..price]) |byte| try std.testing.expect(byte == unwritten_byte);
        @memset(&made, unwritten);
        const last: []f32 = made[0..1];
        try matvec(last, operand, one.row_count - 1, vector, scratch[0..price]);
        const at_last: u64 = (one.row_count - 1) * sample.f32_bytes_per_element;
        try std.testing.expectEqual(f32_at(at.ggml, at_last), last[0]);
        try std.testing.expectEqual(unwritten_byte, scratch[price]); // it stopped at the row
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(last, operand, one.row_count, vector, scratch[0..price]),
        );
        for (made[1..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
    }
}

// The two halves of a case's output section, told apart here because the generator wrote both: the
// first is ggml's `row_count` rows of `ggml_mul_mat`, the second is C's `exact_dots` over the same
// operands. The two halves differ in every case, which is why the op test above pins ggml's half to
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
        // Every format but F32 dots with an operand its `vec_dot_type` has rewritten, and all 16 of
        // its rows move; the F32 case dots with operand b itself, and 5 of its 16 rows move.
        const rows_that_move: u32 = if (one.tensor_type == .f32) 5 else one.row_count;
        try std.testing.expectEqual(rows_that_move, differs);
        try std.testing.expect(sample.checksum(at.ggml) != sample.checksum(at.exact));
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

/// Test helper: the scratch row buffer's capacity: one byte past the widest block row the two
/// quantizers write here, ten Q8_K blocks of 292 bytes, where the Q8_0 row of the same vector is
/// eighty blocks of 34. The byte past the row is the one a test reads to see that the writer
/// stopped at the row. Units: bytes.
const quant_row_bytes_max: u32 = 2921;

test "the two quantizers write each matvec case's vec_dot section byte for byte" {
    // The operand b of each case, the vector whose bytes the `vec_dot` sections above hold, through
    // `src/quant/q8_0.zig` and `src/quant/q8_k.zig`. A scale made the other way round, a tie
    // rounded the other way, or one block sum written at the wrong stride leaves a byte that
    // differs from the case's own section, and a row the writer cut short leaves the 0xFF this
    // buffer starts as.
    const file = files[1];
    const q8_0_id: u32 = 8; // GGML_TYPE_Q8_0, the vec_dot_type of the iq4_nl, q2_0 and q8_0 cases
    var values: [sample.case_vector_elements_max]f32 = undefined;
    var made: [quant_row_bytes_max]u8 = undefined;
    var q8_k_cases: u32 = 0;
    var q8_0_cases: u32 = 0;
    var other_cases: u32 = 0;
    var widest_row: u64 = 0; // the longest `vec_dot` section this test writes a row for

    var position: u64 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        try std.testing.expectEqual(@as(u64, one.vector_bytes), at.b.len); // b holds the vector
        f32_values(at.b, values[0..one.vector_elements]);
        const vector: []const f32 = values[0..one.vector_elements];
        if (one.vec_dot_type_id == sample.q8_k_type_id or one.vec_dot_type_id == q8_0_id) {
            if (one.vec_dot_bytes > widest_row) widest_row = one.vec_dot_bytes;
            const written: []u8 = made[0..one.vec_dot_bytes];
            @memset(&made, 0xFF); // a byte a writer leaves unwritten says so
            if (one.vec_dot_type_id == sample.q8_k_type_id) {
                try quant.quantize_q8_k(vector, written);
                q8_k_cases += 1;
            } else {
                try quant.quantize_q8_0(vector, written);
                q8_0_cases += 1;
            }
            try std.testing.expectEqualSlices(u8, at.vec_dot, written);
            try std.testing.expectEqual(@as(u8, 0xFF), made[written.len]); // it stopped at the row
        } else { // operand b reaches the dot in a format neither writer here knows
            other_cases += 1;
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
    }
    try std.testing.expectEqual(@as(u32, 7), q8_k_cases); // the cases that dot with a Q8_K row
    try std.testing.expectEqual(@as(u32, 3), q8_0_cases); // the cases that dot with a Q8_0 row
    try std.testing.expectEqual(@as(u32, 3), other_cases); // and the three that dot with neither
    try std.testing.expectEqual(@as(u64, quant_row_bytes_max), widest_row + 1); // one byte to spare
}

/// Test helper: the `index`th little-endian `u16` of a case's `vec_dot` section.
fn u16_at(bytes: []const u8, index: u64) u16 {
    assert(index * 2 + 2 <= bytes.len); // Precondition: the half lies inside the section
    return std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little);
}

/// Test helper: the two `vec_dot_type` block layouts the matvec cases hold, `block_q8_K` and
/// `block_q8_0` of `ggml-common.h`: bytes and elements per block, whether the block's delta is an
/// `f32` or an `f16`, the byte its 127-capped int8 quants start at, and the byte the sums of the
/// 16-quants groups start at. `block_q8_0` holds no such sums, and so has no byte for them.
const Q8Blocks = struct {
    block_bytes: u64,
    block_elements: u64,
    delta_is_f32: bool,
    quants_at: u64,
    bsums_at: ?u64,
};
const q8_k_blocks = Q8Blocks{
    .block_bytes = 292,
    .block_elements = 256,
    .delta_is_f32 = true,
    .quants_at = 4,
    .bsums_at = 260,
};
const q8_0_blocks = Q8Blocks{
    .block_bytes = 34,
    .block_elements = 32,
    .delta_is_f32 = false,
    .quants_at = 2,
    .bsums_at = null,
};

/// Test helper: what one Q8 `vec_dot` section claims about operand `b`, block by block: its delta
/// is its block's largest operand magnitude over 127, its quants reach 127 and never pass it,
/// each quant stands for its operand value within half a delta plus the delta's own rounding, and
/// where the block has them its sums hold each 16 quants added up. The two answers are the widest
/// relative miss of a delta and the widest miss of a quant, in deltas.
fn check_q8_section(section: []const u8, x: []const f32, blocks: Q8Blocks) struct { f64, f64 } {
    assert(section.len % blocks.block_bytes == 0); // Precondition: whole blocks
    assert(section.len * blocks.block_elements == x.len * blocks.block_bytes); // one per element
    var worst_scale: f64 = 0.0;
    var worst_quant: f64 = 0.0;
    var block: u64 = 0;
    while (block * blocks.block_bytes < section.len) : (block += 1) {
        const base: u64 = block * blocks.block_bytes;
        const delta: f64 = if (blocks.delta_is_f32)
            @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, section[base..][0..4], .little))))
        else
            @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, section[base..][0..2], .little))));
        const step: f64 = @abs(delta); // the width of one quant step
        assert(step > 0.0); // no block of these operands is all zero
        var largest_quant: i64 = 0;
        var absmax: f64 = 0.0;
        var index: u64 = 0;
        while (index < blocks.block_elements) : (index += 1) {
            const quantized: i8 = @bitCast(section[base + blocks.quants_at + index]);
            const value: f64 = @floatCast(x[block * blocks.block_elements + index]);
            const signed: i64 = quantized; // the int8 quant, widened for the compare
            const abs_quant: i64 = if (signed < 0) -signed else signed;
            const magnitude: f64 = @floatFromInt(signed); // signed, as the dot multiplies it
            assert(abs_quant <= 127); // a Q8 quant is capped at 127
            if (abs_quant > largest_quant) largest_quant = abs_quant;
            if (@abs(value) > absmax) absmax = @abs(value);
            const miss: f64 = @abs(magnitude * delta - value) / step;
            assert(miss <= 0.53); // half a step, plus the rounding of the step itself
            if (miss > worst_quant) worst_quant = miss;
        }
        assert(largest_quant == 127); // the block's largest element became a 127
        const scale: f64 = absmax / 127.0;
        const scale_miss: f64 = @abs(scale - step) / scale;
        assert(scale_miss <= 0.001); // an `f16` delta is the looser of the two layouts
        if (scale_miss > worst_scale) worst_scale = scale_miss;
        if (blocks.bsums_at) |bsums_at| {
            var group: u64 = 0;
            while (group < blocks.block_elements / 16) : (group += 1) {
                var sum: i64 = 0;
                var part: u64 = 0;
                while (part < 16) : (part += 1) {
                    sum += @as(i8, @bitCast(section[base + blocks.quants_at + group * 16 + part]));
                }
                const stored: i16 = @bitCast(std.mem.readInt(
                    u16,
                    section[base + bsums_at + group * 2 ..][0..2],
                    .little,
                ));
                assert(stored == sum); // the sums the Q8_K dot folds each 16 quants with
            }
        }
    }
    return .{ worst_scale, worst_quant };
}

test "the vec_dot section of every matvec case is operand b in the type its header names" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var position: u64 = 0;
    var widened: u32 = 0; // seven cases dot with Q8_K, three with Q8_0
    var narrowed: u32 = 0; // f32, f16 and bf16 dot with their own format
    var worst_scale: f64 = 0.0;
    var worst_quant: f64 = 0.0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        switch (one.vec_dot_type_id) {
            sample.q8_k_type_id, 8 => {
                widened += 1;
                const measured = check_q8_section(
                    at.vec_dot,
                    x[0..one.vector_elements],
                    if (one.vec_dot_type_id == sample.q8_k_type_id) q8_k_blocks else q8_0_blocks,
                );
                if (measured[0] > worst_scale) worst_scale = measured[0];
                if (measured[1] > worst_quant) worst_quant = measured[1];
            },
            0 => { // F32 is its own `vec_dot_type`, so this section repeats operand b
                narrowed += 1;
                try std.testing.expectEqualSlices(u8, at.b, at.vec_dot);
            },
            1, 30 => { // F16 and BF16 hold the same operand narrowed to a half
                narrowed += 1;
                assert(at.vec_dot.len == one.vector_elements * 2); // one half per element
                for (x[0..one.vector_elements], 0..) |value, index| {
                    const bits: u32 = @bitCast(value);
                    const stored: u16 = if (one.vec_dot_type_id == 1)
                        @bitCast(@as(f16, @floatCast(value)))
                    else
                        @truncate((@as(u64, bits) + 0x7FFF + ((bits >> 16) & 1)) >> 16);
                    try std.testing.expectEqual(stored, u16_at(at.vec_dot, index));
                }
            },
            else => return error.TestUnexpectedResult, // the file holds no other `vec_dot_type`
        }
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        position += consumed;
    }
    try std.testing.expectEqual(@as(u32, 10), widened);
    try std.testing.expectEqual(@as(u32, 3), narrowed);
    // The two tolerances `check_q8_section` guards with are this data's measured worst, pinned to
    // the measurement and not left slack.
    try std.testing.expectApproxEqRel(@as(f64, 3.77459e-4), worst_scale, 1.0e-5);
    try std.testing.expectApproxEqRel(@as(f64, 0.524447), worst_quant, 1.0e-5);
}

/// Test helper: the operand `b` section of one case of a first-framing file, priced by the pinned
/// case table of `compare.zig` rather than by the walk that reads the file.
fn vector_section(file: compare.File, case: compare.Case) []const u8 {
    assert(case.range.last_byte <= file.bytes.len); // Precondition: the case lies in these bytes
    const start: u64 = case.range.first_byte + sample.case_header_bytes + case.tensor_bytes;
    const width: u64 = @as(u64, case.vector_elements) * sample.f32_bytes_per_element;
    return file.bytes[start..][0..width];
}

test "the quantized input vector is not the vector itself, except where ggml keeps it" {
    const file = files[1];
    var position: u64 = 0;
    var kept: u32 = 0; // the case whose `vec_dot_type` is its own type
    var rewritten: u32 = 0; // the cases whose operand `from_float` rewrites
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        if (std.mem.eql(u8, at.b, at.vec_dot)) {
            kept += 1;
            try std.testing.expectEqual(@as(u32, 0), one.vec_dot_type_id); // F32 dots with F32
        } else rewritten += 1;
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
    }
    try std.testing.expectEqual(@as(u32, 1), kept);
    try std.testing.expectEqual(@as(u32, 12), rewritten);
    // One input vector for all 13 formats: every operand `b` section of the file holds the same
    // bytes as the first case's. The RMSNorm case's vector is the same width and other values, and
    // the SwiGLU case's is drawn at another width at all.
    const shared = vector_section(files[1], matvec_cases[0]);
    const rms_norm_vector = vector_section(files[0], compare.rms_norm_cases[0]);
    const swiglu_vector = vector_section(files[2], compare.swiglu_cases[0]);
    var cases_of_one_vector: u32 = 0;
    for (matvec_cases) |one| {
        if (std.mem.eql(u8, shared, vector_section(files[1], one))) cases_of_one_vector += 1;
    }
    try std.testing.expectEqual(@as(u32, 13), cases_of_one_vector);
    try std.testing.expectEqual(shared.len, rms_norm_vector.len); // the same width, other values
    try std.testing.expect(!std.mem.eql(u8, shared, rms_norm_vector));
    try std.testing.expect(!std.mem.eql(u8, shared, swiglu_vector));
}

/// A weight format whose `vec_dot_type` dot `src/ops/` ports, the dot itself, and the bytes one
/// matvec case's operand `b` holds in that `vec_dot_type` -- 2560 elements of Q8_K (292 bytes per
/// 256), of Q8_0 (34 per 32), or of the float type itself. Of the five IQ formats of
/// `src/ops/vec_dot_iq.zig`, four take Q8_K and IQ4_NL takes Q8_0. Units: bytes.
const VecDotPort = struct {
    kind: TensorType,
    dot: *const fn (row: []const u8, input: []const u8) f32,
    input_bytes: u64,
};

const vec_dot_ports = [_]VecDotPort{
    .{ .kind = .q4_k, .dot = dot_q4_k, .input_bytes = 2920 },
    .{ .kind = .q5_k, .dot = dot_q5_k, .input_bytes = 2920 },
    .{ .kind = .q6_k, .dot = dot_q6_k, .input_bytes = 2920 },
    .{ .kind = .iq4_xs, .dot = dot_iq4_xs_q8_K, .input_bytes = 2920 },
    .{ .kind = .iq3_xxs, .dot = dot_iq3_xxs_q8_K, .input_bytes = 2920 },
    .{ .kind = .iq3_s, .dot = dot_iq3_s_q8_K, .input_bytes = 2920 },
    .{ .kind = .iq2_s, .dot = dot_iq2_s_q8_K, .input_bytes = 2920 },
    .{ .kind = .q8_0, .dot = dot_q8_0, .input_bytes = 2720 },
    .{ .kind = .q2_0, .dot = dot_q2_0, .input_bytes = 2720 },
    .{ .kind = .iq4_nl, .dot = dot_iq4_nl_q8_0, .input_bytes = 2720 },
    .{ .kind = .f32, .dot = dot_f32, .input_bytes = 10240 },
    .{ .kind = .f16, .dot = dot_f16, .input_bytes = 5120 },
    .{ .kind = .bf16, .dot = dot_bf16, .input_bytes = 5120 },
};

comptime {
    assert(vec_dot_ports.len == 13); // 7 read Q8_K, 3 read Q8_0, 3 read their own type
    for (vec_dot_ports) |port| {
        var ported_case = false; // every ported format has a matvec case that pins it
        for (matvec_cases) |one| ported_case = ported_case or (one.kind == port.kind);
        assert(ported_case);
    }
}

test "the thirteen vec_dot ports write ggml's half of their matvec cases bit for bit" {
    const file = files[1];
    var position: u64 = 0;
    var walked: u32 = 0;
    var pinned_rows: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        for (vec_dot_ports) |port| {
            if (port.kind != one.tensor_type) continue;
            const row: u64 = quant.row_bytes(one.tensor_type, one.vector_elements) catch 0;
            try std.testing.expectEqual(@as(u64, one.tensor_bytes), row * one.row_count);
            try std.testing.expectEqual(port.input_bytes, at.vec_dot.len);
            try std.testing.expectEqual(one.vector_bytes, at.b.len);
            for (0..one.row_count) |index| {
                const start: u64 = index * row;
                const got = port.dot(at.a[start..][0..row], at.vec_dot);
                const at_byte: u64 = index * sample.f32_bytes_per_element;
                const want: u32 = @bitCast(f32_at(at.ggml, at_byte));
                // ggml's own half, bit for bit: a port that fell back to this op's exact
                // arithmetic lands on `at.exact` and fails here.
                try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
                pinned_rows += 1;
            }
        }
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
    // One row per case per ported format: a port whose format the walk never reaches, or a row the
    // loop skipped, leaves this short.
    const want_rows: u32 = vec_dot_ports.len * sample.case_row_count_max;
    try std.testing.expectEqual(want_rows, pinned_rows);
}

test "no matvec vec_dot row answers the exact dot of the same row" {
    // The ports reproduce ggml's half of the output, not the generator's exact reference: the rows
    // counted below are the ones whose bits differ from `exact_dots`, which is what keeps the
    // bit-for-bit comparison above from being a comparison of the op with itself.
    const file = files[1];
    var position: u64 = 0;
    var differs: [vec_dot_ports.len]u32 = @splat(0);
    var walked_rows: [vec_dot_ports.len]u32 = @splat(0);
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        for (vec_dot_ports, 0..) |port, port_index| {
            if (port.kind != one.tensor_type) continue;
            const row: u64 = quant.row_bytes(one.tensor_type, one.vector_elements) catch 0;
            for (0..one.row_count) |index| {
                const start: u64 = index * row;
                const got = port.dot(at.a[start..][0..row], at.vec_dot);
                const at_byte: u64 = index * sample.f32_bytes_per_element;
                walked_rows[port_index] += 1;
                if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(f32_at(at.exact, at_byte)))) {
                    differs[port_index] += 1;
                }
            }
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
    }
    // Rows of each port whose bits differ from the reference half, in the order `vec_dot_ports`
    // holds them. The F32 port dots the case's own input, so 11 of its 16 rows land on the same
    // bits as the reference, which sums the dequantized row's products in double; the other twelve
    // ports answer different bits on every row of their case.
    const want_differs = [_]u32{ 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 5, 16, 16 };
    for (differs, walked_rows, want_differs) |count, total, want| {
        try std.testing.expectEqual(@as(u32, 16), total); // one row per port per case row
        try std.testing.expectEqual(want, count);
    }
}
