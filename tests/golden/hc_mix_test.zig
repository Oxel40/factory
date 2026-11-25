//! The hyper-connection mix and combine of `tests/golden/ops/hc_mix.bin`, the sixth case kind of
//! the second op framing. Two cases of one token: case 0 is `build_hc_mix` of `blk.0.hc_attn_*`
//! with its `inject` projection and `build_hc_combine` on top, and case 1 is the model's final
//! mixer, `output_hc_*`, which has no inject. Each case records the four streams, the gamma row the
//! grouped norm scales by, and the results of the two projections, and what the elementwise steps
//! between them wrote: the normed streams, the `silu` of the scaled down-projection, the mixed
//! stream and, for case 0, the combined streams. The bytes come from `tests/golden/gen/hc_mix.c`,
//! which builds the non-fused ggml graph of `llama_model_qwen4exp::graph` and computes it on one
//! thread.
//!
//! Three things are checked here and nowhere else: the elementwise steps between the projections,
//! re-derived in f32 and compared per element against a named ulp bound; the order the recorded
//! bytes hold, which is what pins the summation of the four streams and the combine's add; and the
//! shape of a case that has no inject at all, which is the difference between the two cases.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const sample = @import("sample.zig");
const ops = @import("ops");

const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin");
const ops_readme: []const u8 = @embedFile("ops/README.md");

/// The case kind this file is named for, the sixth of the second framing. Units: none.
const hc_op_id: u32 = sample.op_id_hc_mix;
/// Hyper-connection streams of each case, `qwen4exp.hyper_connection.count`. Units: streams.
const streams: usize = 4;
/// Width of one stream, `embedding_length`. Units: elements.
const width: usize = 2560;
/// Elements of all four streams, `hc_dim` of `build_hc_mix`. Units: elements.
const dim: usize = streams * width; // 10 240
/// Rank of the two projections, `qwen4exp.hyper_connection.low_rank`. Units: elements.
const rank: usize = 320;
/// Values of one case's aux section. Units: values.
const aux_elements: usize = 5;
/// Cases of the file, `sample.op_case_count`. Units: cases.
const case_count: usize = 2;

/// Input element offsets: the streams, then the gamma row, then case 0's block output and the
/// residual streams the combine adds to. Units: elements.
const gamma_at: usize = dim; // 10 240
const block_at: usize = 2 * dim; // 20 480
const residual_at: usize = 2 * dim + width; // 23 040
/// Elements of each case's input section; case 1 stops after the gamma row. Units: elements.
const mix_input_elements: usize = residual_at + dim; // 33 280
const head_input_elements: usize = 2 * dim; // 20 480

/// Output element offsets: the normed streams, the down-projection's result `lo`, the
/// up-projection's result (the gate), the `silu` of `lo/4`, the mixed stream, and case 0's inject
/// row and combined streams. Units: elements.
const lo_at: usize = dim; // 10 240
const gate_at: usize = dim + rank; // 10 560
const silu_at: usize = gate_at + dim; // 20 800
const mixed_at: usize = silu_at + rank; // 21 120
const inject_at: usize = mixed_at + width; // 23 680
const combine_at: usize = inject_at + streams; // 23 684
/// Elements of each case's output section. Units: elements.
const head_output_elements: usize = mixed_at + width; // 23 680
const mix_output_elements: usize = combine_at + dim; // 33 924

/// Bytes of each case: its header and its three sections. Units: bytes.
const mix_case_bytes: usize = 16 + (mix_input_elements + aux_elements + mix_output_elements) * 4;
const head_case_bytes: usize = 16 + (head_input_elements + aux_elements + head_output_elements) * 4;
/// Bytes of the whole file. Units: bytes.
const file_bytes: usize = mix_case_bytes + head_case_bytes;

/// Widest f32 difference the re-derived steps may have from the recorded ones. Units: ulps. It is
/// the worst the two cases measure, and it is reached in the mixed stream: there four gated values
/// of order 1 add to a value of order 5e-4 (case 0, element 2 426) and of order 9e-4 (case 1,
/// element 1 744), so the reference's error in the low bits of the four products is large next to
/// what survives the cancellation. The `measured_ulp` pins of each step test hold every case's own
/// worst, and the assert after each loop pins this constant to the largest of them as this run
/// measures it.
const hc_ulp_max: u32 = 20_480;

/// Each case's worst ulp difference per re-derived step, as this run measures it: the normed
/// streams, the `silu`, the mixed stream and the combined streams (case 1 has none of the last).
const measured_ulp = [_][3]u32{
    .{ 16, 2, 17_408 }, // case 0: the attn mix and its combine
    .{ 23, 2, 20_480 }, // case 1: the final mixer
};
/// The combine's own worst, over case 0's whole combined section. Units: ulps. Case 1 has no
/// combined streams at all, so it has no part in this number.
const measured_combine_ulp: u32 = 8_192;
/// How many elements of each case's recorded `silu` section differ in bits from `silu(lo)` -- the
/// step without the division by the stream count. Units: elements; every element of the row.
const silu_step_differing: u32 = 320;
/// How many elements of each case's recorded mixed stream differ in bits from a mean that divides
/// each stream before adding it instead of the sum once. Units: elements.
const divided_first_differing = [_]u32{ 2_429, 2_488 };
/// How many of case 0's combined streams differ in bits from `sigmoid(2*inject/hc)` instead of
/// `2*sigmoid(inject/hc)`. Units: elements; the whole row.
const combine_weight_differing: u32 = 10_240;

/// One case of the file, measured from the generated bytes.
const Case = struct {
    first_byte: usize,
    last_byte: usize,
    input_elements: usize,
    output_elements: usize,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

/// The two cases in file order: the attn mix with its combine, then the final mixer.
const cases = [_]Case{
    .{
        .first_byte = 0,
        .last_byte = mix_case_bytes,
        .input_elements = mix_input_elements,
        .output_elements = mix_output_elements,
        .input_checksum = 11_266_661_621_738_895_672,
        .aux_checksum = 7_844_864_262_382_133_787,
        .output_checksum = 14_793_593_696_044_912_927,
    },
    .{
        .first_byte = mix_case_bytes,
        .last_byte = file_bytes,
        .input_elements = head_input_elements,
        .output_elements = head_output_elements,
        .input_checksum = 15_005_831_111_181_495_619,
        .aux_checksum = 7_967_249_802_182_451_186,
        .output_checksum = 607_593_814_869_851_528,
    },
};

/// What no recorded value of either case can be: a quiet NaN. The operands are drawn values and
/// small integers, so a slot of a re-derived section still holding this pattern was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

comptime {
    // The fixture, not the reader: a file that is not the one this table describes would make
    // every range and checksum below agree with the wrong bytes.
    assert(hc_mix_bin.len == file_bytes);
    assert(cases.len == sample.op_case_count);
    assert(cases[0].first_byte == 0);
    assert(cases[1].first_byte == cases[0].last_byte);
    assert(cases[1].last_byte == hc_mix_bin.len); // the two cases cover the file exactly
    assert(mix_case_bytes == 268_852);
    // The four section counts as the generated headers declare them: a section moved or resized
    // in either case moves one of these four numbers.
    assert(mix_input_elements == 33_280);
    assert(mix_output_elements == 33_924);
    assert(head_input_elements == 20_480);
    assert(head_output_elements == 23_680);
    assert(head_case_bytes == 176_676);
    assert(file_bytes == 445_528);
    // Neither case sits at the framing's count limits, so a header one value wider is an input
    // the walk reads rather than refuses: the limits are `gdn_step.bin`'s test to pin.
    assert(mix_input_elements < sample.op_element_count_max);
    assert(mix_output_elements < sample.op_output_count_max);
    assert(aux_elements < sample.op_aux_count_max);
    // The byte map: each operand's range ends before the next one begins, so an offset read
    // against one of them cannot land in its neighbour.
    assert(width < dim); // one stream ends well inside the four
    assert(gamma_at == dim and gamma_at + dim == block_at);
    assert(block_at + width == residual_at);
    assert(head_input_elements == block_at); // case 1 has no block row and no residual row
    assert(lo_at == dim and lo_at + rank == gate_at);
    assert(gate_at + dim == silu_at and silu_at + rank == mixed_at);
    assert(mixed_at + width == inject_at and inject_at + streams == combine_at);
    assert(head_output_elements == inject_at); // case 1 has no inject row and no combined streams
    // Neither case's bytes stand in for the other's: the two cases read different weights, and
    // case 0's two extra input rows and two extra output rows move every section.
    assert(cases[0].input_checksum != cases[1].input_checksum);
    assert(cases[0].output_checksum != cases[1].output_checksum);
    assert(cases[0].aux_checksum != cases[1].aux_checksum);
    assert(dim > rank); // the projection's result is the short row of the two
    // The two cases are not the same bytes, and neither case's shape is the other's.
    assert(mix_input_elements != head_input_elements);
    assert(mix_output_elements != head_output_elements);
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
fn at(section: []const u8, index: usize) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
}

/// Test helper: the `values.len` f32 of `bytes`, little-endian, copied into `values`. Every section
/// of this framing is a run of little-endian f32, and the ops of `src/ops` take `[]f32` operands,
/// so a comparison against a product op hands it a whole section instead of indexing it element by
/// element. Asserted, not errored: the length comes from this file's own counts, and the pinned
/// copy below is the input that would notice a section read at the wrong width.
fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * 4); // one f32 per four bytes, and no tail between sections
    for (values, 0..) |*value, index| value.* = at(bytes, index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's input section.
fn input_at(case_index: usize, index: usize) f32 {
    assert(index < cases[case_index].input_elements); // that case's input, not its aux section
    return at(section_of(case_index, .input), index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's aux section.
fn aux_at(case_index: usize, index: usize) f32 {
    assert(index < aux_elements); // five values, whatever the case's two sections hold
    return at(section_of(case_index, .aux), index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's output section.
fn output_at(case_index: usize, index: usize) f32 {
    assert(index < cases[case_index].output_elements);
    return at(section_of(case_index, .output), index);
}

/// Which of the three sections of one case.
const Section = enum { input, aux, output };

/// Test helper: the `which` section of the `case_index`th case, as the bytes the file holds.
fn section_of(case_index: usize, which: Section) []const u8 {
    assert(case_index < case_count);
    const input = cases[case_index].input_elements * 4;
    const first = cases[case_index].first_byte + 16 + switch (which) {
        .input => @as(usize, 0),
        .aux => input,
        .output => input + aux_elements * 4,
    };
    const len = switch (which) {
        .input => input,
        .aux => aux_elements * 4,
        .output => cases[case_index].output_elements * 4,
    };
    assert(first + len <= hc_mix_bin.len); // the section lies inside the file
    return hc_mix_bin[first .. first + len];
}

/// Test helper: the f32 order of the bits, so a difference in ulps is a difference in order.
fn ulp_order(bits: u32) i32 {
    const signed: i32 = @bitCast(bits);
    if (signed >= 0) return signed;
    return std.math.minInt(i32) - signed;
}

/// Test helper: how far apart two f32 values are, in ulps.
fn ulp_difference(made: f32, golden: f32) u32 {
    assert(std.math.isFinite(made) and std.math.isFinite(golden)); // a NaN has no ulp distance
    const made_order = ulp_order(@bitCast(made));
    const golden_order = ulp_order(@bitCast(golden));
    const apart: i64 = @as(i64, made_order) - @as(i64, golden_order);
    assert(apart <= 2 * @as(i64, std.math.maxInt(i32))); // two orders cannot overflow i64
    if (apart < 0) return @intCast(-apart);
    return @intCast(apart);
}

/// How far one re-derived section is from the bytes the file holds for it.
const Report = struct {
    differing_elements: u32,
    worst_ulp: u32,
    worst_index: u32,
};

/// Test helper: does `difference` fit the bound this file names? It is the one predicate every
/// re-derived element of this module is judged by, so the tests name it rather than the constant.
fn within_ulp_bound(difference: u32) bool {
    assert(hc_ulp_max > 0); // a bound of none would judge nothing
    return difference <= hc_ulp_max;
}

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// section `golden` holds, and how many of the elements differ at all.
fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
    assert(made.len * 4 == golden.len);
    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0 };
    for (made, 0..) |value, index| {
        const apart = ulp_difference(value, at(golden, index));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
        assert(report.worst_index < made.len); // the report names an element of the section
    }
    return report;
}

/// Test helper: how many of the `made.len` values differ, in bits, from the `golden.len` bytes
/// beside them. This is the count that separates two orders of summation, where a ulp bound
/// inside the recorded noise would not.
fn bits_differing(made: []const f32, golden: []const u8) u32 {
    assert(made.len * 4 == golden.len);
    assert(made.len > 0);
    var count: u32 = 0;
    for (made, 0..) |value, index| {
        const bits = std.mem.readInt(u32, golden[index * 4 ..][0..4], .little);
        if (@as(u32, @bitCast(value)) != bits) {
            count += 1;
        }
    }
    return count;
}

/// One case's shape, as its aux section records it.
const Shape = struct {
    streams: usize, // the aux section's first value
    width: usize, // its second
    rank: usize, // its third
    epsilon: f32, // its fourth, the RMSNorm epsilon
    inject: bool, // its fifth: does this case have an inject and a combine at all
};

/// Test helper: the `case_index`th case's aux section, read as the five values of its shape.
fn shape_of(case_index: usize) Shape {
    const shape = Shape{
        .streams = @intFromFloat(aux_at(case_index, 0)),
        .width = @intFromFloat(aux_at(case_index, 1)),
        .rank = @intFromFloat(aux_at(case_index, 2)),
        .epsilon = aux_at(case_index, 3),
        .inject = aux_at(case_index, 4) != 0,
    };
    assert(shape.streams == streams and shape.width == width); // the shape the offsets assume
    assert(shape.rank == rank);
    assert(shape.epsilon > 0 and shape.epsilon < 1); // an epsilon of the RMSNorm's usual size
    return shape;
}

/// Test helper: the reciprocal rms scale of one stream of `case_index`, a sum over that stream's
/// own `width` squares and nothing else -- the grouping under test.
fn rms_scale(case_index: usize, stream: usize) f32 {
    assert(stream < streams);
    var sum: f32 = 0;
    for (0..width) |element| {
        const value = input_at(case_index, stream * width + element);
        sum += value * value;
    }
    const mean = sum / @as(f32, @floatFromInt(width));
    assert(mean > 0); // the drawn stream is not all zeros, so the scale is finite
    return 1.0 / @sqrt(mean + shape_of(case_index).epsilon);
}

/// Test helper: the grouped norm of one element of one stream, scaled by the recorded gamma row.
fn derive_xn(case_index: usize, stream: usize, element: usize, scale: f32) f32 {
    assert(stream < streams and element < width);
    const gamma = input_at(case_index, gamma_at + stream * width + element);
    assert(std.math.isFinite(gamma)); // the row is the model's own weights, not a drawn NaN
    return (input_at(case_index, stream * width + element) * scale) * gamma;
}

/// Test helper: the case's `silu` step, `x / (1 + exp(-x))` of the down-projection's result divided
/// by the stream count -- `ggml_scale(lo, 1/hc)` then `ggml_silu` in the graph.
fn derive_silu(case_index: usize, index: usize) f32 {
    assert(index < rank); // one entry per rank element, not per stream element
    const scaled = output_at(case_index, lo_at + index) / @as(f32, @floatFromInt(streams));
    return scaled / (1.0 + @exp(-scaled));
}

/// Test helper: the mixed stream of one element, in the order `build_hc_mix` adds the four streams:
/// stream 0 first, then 1, 2 and 3, with the division by the stream count once at the end.
fn derive_mixed(case_index: usize, element: usize, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |stream| {
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated; // stream by stream, the order the graph's four `ggml_add` nodes give
    }
    assert(std.math.isFinite(total));
    return total / @as(f32, @floatFromInt(streams));
}

/// Test helper: the combine of one element of one stream: the residual, plus the block output
/// scaled by that stream's `2 * sigmoid(inject / streams)`.
fn derive_combine(case_index: usize, stream: usize, element: usize) f32 {
    assert(stream < streams and element < width);
    assert(cases[case_index].output_elements == mix_output_elements); // only the mix case combines
    const weight = 2.0 * sigmoid(
        output_at(case_index, inject_at + stream) / @as(f32, @floatFromInt(streams)),
    );
    const block = input_at(case_index, block_at + element);
    return input_at(case_index, residual_at + stream * width + element) + block * weight;
}

/// Test helper: `1 / (1 + exp(-x))`, the gate of the non-fused path.
fn sigmoid(x: f32) f32 {
    assert(std.math.isFinite(x)); // a gate the record holds is never an infinity
    return 1.0 / (1.0 + @exp(-x));
}

/// Test helper: the four rms scales of one case, one per stream.
fn scales_of(case_index: usize) [streams]f32 {
    var scales: [streams]f32 = undefined;
    for (0..streams) |stream| {
        scales[stream] = rms_scale(case_index, stream);
        assert(std.math.isFinite(scales[stream]) and scales[stream] > 0);
    }
    return scales;
}

test "the second framing's sixth kind walks two cases that cover the file exactly" {
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(hc_op_id, found.op_id);
        try expectEqual(@as(u32, @intCast(expect_case.input_elements)), found.element_count);
        try expectEqual(@as(u32, @intCast(aux_elements)), found.aux_count);
        try expectEqual(@as(u32, @intCast(expect_case.output_elements)), found.output_count);
        assert(found.input.len == expect_case.input_elements * 4);
        assert(found.aux.len == aux_elements * 4);
        assert(found.output.len == expect_case.output_elements * 4);
        const first = expect_case.first_byte + 16;
        assert(first == found.input.ptr - hc_mix_bin.ptr);
        const aux_first = first + found.input.len;
        assert(aux_first == found.aux.ptr - hc_mix_bin.ptr);
        const out_first = aux_first + found.aux.len;
        assert(out_first == found.output.ptr - hc_mix_bin.ptr);
        assert(first < aux_first and aux_first < out_first); // the three sections do not overlap
    }
    assert(try walk.next() == null); // the two cases cover the file, so the walk is done
    // A file cut inside a case is refused rather than read short: one byte off the end of the
    // second case reads only the first, and one byte off its input section refuses without
    // reading a case at all.
    try expectError(error.TruncatedOpCase, walk_all(hc_mix_bin[0 .. file_bytes - 1], 1));
    const cut_input = hc_mix_bin[mix_case_bytes..][0 .. 16 + head_input_elements * 4 - 1];
    try expectError(error.TruncatedOpCase, walk_all(cut_input, 0));
    // The empty file holds no case: the refusal comes from `init`, not from a short read.
    try expectError(error.TruncatedOpCase, sample.OpCases.init(&.{}, hc_op_id));
}

/// Test helper: `sample.OpCases` over `bytes`, refusing without reading a case, after reading
/// `read` whole ones. A walk that read a case and then refused is a different refusal, so the
/// count is part of what the caller pins.
fn walk_all(bytes: []const u8, read: u32) !void {
    assert(bytes.len >= 16); // long enough to hold a header at all
    var counter: u32 = 0;
    var walker = try sample.OpCases.init(bytes, hc_op_id);
    while (try walker.next() != null) : (counter += 1) {}
    try expectEqual(read, counter);
}

test "a doubled file and a header of another kind are refused at both entry points" {
    const doubled: [file_bytes * 2]u8 = hc_mix_bin.* ++ hc_mix_bin.*;
    assert(doubled.len == file_bytes * 2);
    // Four cases of this kind is one above the walk's own limit, so the walk refuses rather than
    // reads the third: `read` is how many whole cases it handed out before refusing.
    try expectError(error.OpCaseCountTooLarge, walk_all(&doubled, sample.op_case_count_max));
    // A header cut in half: `init` takes the twelve bytes it can see and hands the refusal to
    // `next`, which is the read.
    var short = try sample.OpCases.init(hc_mix_bin[0..15], hc_op_id);
    try expectError(error.TruncatedOpCase, short.next()); // the refusal is the read, not `init`
    // The id of another case kind is refused by the same compare at both entry points -- the single
    // read and the walk, which stores its `expected` and hands it to that read -- before any count
    // of the sections is measured (sample.zig:355).
    try expectError(error.UnknownOp, sample.read_op_case(hc_mix_bin, sample.op_id_mrope));
    var other = try sample.OpCases.init(hc_mix_bin, sample.op_id_mrope);
    try expectError(error.UnknownOp, other.next());
}

test "the two cases' bytes carry the checksums the run measured" {
    try expectEqual(file_checksum, sample.checksum(hc_mix_bin));
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(expect_case.input_checksum, sample.checksum(found.input));
        try expectEqual(expect_case.aux_checksum, sample.checksum(found.aux));
        try expectEqual(expect_case.output_checksum, sample.checksum(found.output));
    }
    assert(try walk.next() == null);
}

test "the aux sections name both shapes and only case 0 has an inject" {
    const mix = shape_of(0);
    const head = shape_of(1);
    try expectEqual(streams, mix.streams);
    try expectEqual(width, mix.width);
    try expectEqual(rank, mix.rank);
    try expect(mix.inject); // the attn mix projects an inject and the combine uses it
    try expect(!head.inject); // the final mixer has no inject and nothing to add to
    // The two epsilons are the model's one epsilon, and the fifth value is the only one of the
    // five that differs: the same shape twice would make the cases indistinguishable by aux.
    try expectEqual(mix.epsilon, head.epsilon);
    assert(aux_at(0, 4) != aux_at(1, 4)); // 1.0 and 0.0, the flag the two cases differ by
}

test "the normed streams are the grouped rms norm times the recorded gamma row" {
    for (0..case_count) |case_index| {
        var made: [dim]f32 = @splat(unwritten);
        const scales = scales_of(case_index);
        for (0..streams) |stream| {
            for (0..width) |element| {
                const slot = stream * width + element;
                made[slot] = derive_xn(case_index, stream, element, scales[stream]);
            }
        }
        const report = worst_ulp_difference(&made, section_of(case_index, .output)[0 .. dim * 4]);
        try expect(within_ulp_bound(report.worst_ulp));
        try expectEqual(measured_ulp[case_index][0], report.worst_ulp);
        assert(made[0] != made[width]); // stream 0 and stream 1 are not the same row
        assert(made[dim - 1] != made[width - 1]); // nor is the last element of either
    }
    // The bound is the worst of the measurements above, not a slack above them: a bound moved by
    // one ulp would let a step one rounding worse pass unnoticed.
    assert(measured_ulp[1][2] == hc_ulp_max);
    assert(measured_combine_ulp < hc_ulp_max); // the mixed stream sets the bound, not the combine
}

test "the gamma row is the model's norm row and is not a row of ones" {
    for (0..case_count) |case_index| {
        var not_one: u32 = 0;
        for (0..dim) |index| {
            if (input_at(case_index, gamma_at + index) != 1.0) not_one += 1;
        }
        // The converter folds each gamma to `1 + w`, so a row of ones would make the scale step a
        // no-op and the recorded norm a plain rms norm. `gamma_not_one` is the count this
        // run reads off the generated row, and the same count is in the README.
        try expectEqual(gamma_not_one, not_one);
        try expect(not_one > 0);
    }
    assert(input_at(0, gamma_at) != input_at(1, gamma_at)); // the two cases read different rows
}

test "the recorded silu is the silu of the down-projection's result divided by the streams" {
    for (0..case_count) |case_index| {
        var made: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| made[index] = derive_silu(case_index, index);
        const golden = section_of(case_index, .output)[silu_at * 4 ..][0 .. rank * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(within_ulp_bound(report.worst_ulp));
        try expectEqual(measured_ulp[case_index][1], report.worst_ulp);
        // The scaled input is not the raw one: silu of `lo` itself is a different row, so the
        // division by the stream count is a step the bytes pin, not a rounding.
        var raw: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| {
            const x = output_at(case_index, lo_at + index);
            raw[index] = x / (1.0 + @exp(-x));
        }
        try expectEqual(silu_step_differing, bits_differing(&raw, golden));
    }
}

test "the mixed stream is the gated mean of the four streams in the graph's own order" {
    for (0..case_count) |case_index| {
        const scales = scales_of(case_index);
        var made: [width]f32 = @splat(unwritten);
        for (0..width) |element| made[element] = derive_mixed(case_index, element, scales);
        const golden = section_of(case_index, .output)[mixed_at * 4 ..][0 .. width * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(within_ulp_bound(report.worst_ulp));
        try expectEqual(measured_ulp[case_index][2], report.worst_ulp);
        // The graph sums streams 0..3 and divides once at the end; dividing each stream first is a
        // different sum, and the count of elements it moves pins that order in the bytes.
        var divided: [width]f32 = @splat(unwritten);
        for (0..width) |element| {
            divided[element] = derive_mixed_divided_first(case_index, element, scales);
        }
        try expectEqual(divided_first_differing[case_index], bits_differing(&divided, golden));
    }
}

/// Test helper: the same mean as `derive_mixed` with the division by the stream count applied to
/// each stream instead of once to the sum. The graph does not do this; the test above pins that.
fn derive_mixed_divided_first(case_index: usize, element: usize, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |stream| {
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated / @as(f32, @floatFromInt(streams));
    }
    assert(std.math.isFinite(total));
    return total;
}

test "the final mixer's case has no inject row and no combined streams" {
    const head = try sample.read_op_case(hc_mix_bin[mix_case_bytes..], hc_op_id);
    try expectEqual(@as(u32, @intCast(head_output_elements)), head.case.output_count);
    assert(head.case.output.len == head_output_elements * 4);
    // The mixed stream is the last thing in the section: nothing after it, so a case that recorded
    // a combine row would have a longer section than this.
    assert(mixed_at + width == head.case.output.len / 4);
    assert(inject_at == head_output_elements); // the mixed stream ends the section: no room
    // for the four inject values, let alone the combined streams that follow them in case 0.
    assert(head.case.input.len == head_input_elements * 4); // and no block or residual row either
    assert(residual_at > head_input_elements); // the residual the mix case adds is absent here
}

test "the combined streams add the scaled block output to each residual stream" {
    var made: [dim]f32 = @splat(unwritten);
    for (0..streams) |stream| {
        for (0..width) |element| {
            made[stream * width + element] = derive_combine(0, stream, element);
        }
    }
    const golden = section_of(0, .output)[combine_at * 4 ..][0 .. dim * 4];
    const report = worst_ulp_difference(&made, golden);
    try expect(within_ulp_bound(report.worst_ulp));
    try expectEqual(measured_combine_ulp, report.worst_ulp);
    // The weight is `2 * sigmoid(inject/4)` per stream, not `sigmoid(2*inject/4)` and not the same
    // weight for all four streams: each of those reads a different row of the output section.
    var halved: [dim]f32 = @splat(unwritten);
    for (0..streams) |stream| {
        const weight = sigmoid(
            2.0 * output_at(0, inject_at + stream) / @as(f32, @floatFromInt(streams)),
        );
        for (0..width) |element| {
            halved[stream * width + element] = input_at(0, residual_at + stream * width + element) +
                input_at(0, block_at + element) * weight;
        }
    }
    try expectEqual(combine_weight_differing, bits_differing(&halved, golden));
    // one weight per stream: the inject row is not one value four times over
    assert(output_at(0, inject_at) != output_at(0, inject_at + streams - 1));
}

test "every recorded value of both cases is finite and inside the ranges the README records" {
    var finite: u32 = 0;
    for (cases, 0..) |item, case_index| {
        for ([_]Section{ .input, .aux, .output }) |which| {
            const section = section_of(case_index, which);
            for (0..section.len / 4) |index| {
                const value = at(section, index);
                assert(std.math.isFinite(value)); // no NaN and no infinity anywhere in the file
                finite += 1;
                assert(finite <= item.last_byte - item.first_byte); // one value per four bytes
            }
        }
    }
    try expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite);
    // Over the 20 480 gates both cases record, the smallest is -13.440826 and the largest
    // 23.037706; the smallest gate whose f32 `1/(1+@exp(-g))` is exactly 1.0 is 16.650892, and 21
    // of the gates are at or above it, while the largest gate whose sigmoid is still below 1.0 is
    // 16.624552. No gate makes it 0.0. So 20 459 of them scale their stream by a factor strictly
    // between 0 and 1 and the rest keep it whole.
    var strict: u32 = 0;
    for (0..case_count) |case_index| {
        for (0..dim) |index| {
            const gate = sigmoid(output_at(case_index, gate_at + index));
            if (gate > 0 and gate < 1) strict += 1;
        }
    }
    try expectEqual(@as(u32, 20_459), strict);
}

test "the README's hyper-connection section states the counts, the order and the cost" {
    const needles = [_][]const u8{
        "## Hyper-connections (the second framing's sixth case kind)",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "blk.0.hc_attn_down.weight",
        "output_hc_down.weight",
        "the nine .bin files this run writes cost 2 837 244 bytes in all",
        "((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e]",
        "residual + block*w",
        "hc_mix_test.zig",
    };
    for (needles) |needle| {
        if (std.mem.indexOf(u8, ops_readme, needle) == null) {
            std.debug.print("missing README needle: {s}\n", .{needle});
            return error.TestUnexpectedResult;
        }
    }
    // The hyper-connection section comes after the dense-attention section, the program before it
    // in `run.sh`'s second-framing loop.
    const attn = std.mem.indexOf(
        u8,
        ops_readme,
        "## Dense attention (the second framing's fifth case kind)",
    ) orelse return error.TestUnexpectedResult;
    const hc = std.mem.indexOf(
        u8,
        ops_readme,
        "## Hyper-connections (the second framing's sixth case kind)",
    ) orelse return error.TestUnexpectedResult;
    assert(attn < hc);
    assert(std.mem.indexOf(u8, ops_readme, "unknown") == null); // every tensor name resolved
}

/// FNV-1a of the whole file, read off the generated bytes.
const file_checksum: u64 = 10_085_436_427_191_572_662;
/// Gammas of the recorded norm rows that are not exactly 1.0, read off the generated row and
/// stated in the README's section for both cases. Units: elements.
const gamma_not_one: u32 = 10_240;

// ---------------------------------------------------------------------------
// The product ops of `src/ops/hyper.zig` against these bytes
// ---------------------------------------------------------------------------

/// Each case's worst ulp difference per op of `src/ops/hyper.zig`, as this run measures it: the
/// grouped norm, the low-rank activation, the gated mean and, for case 0, the combine. Units: ulps.
/// The norm's 0 is bit for bit: 0 elements of its section differ, in either case, below, because
/// the op repeats ggml's RMSNorm operation by operation -- f32 products summed in `ggml_float`, one
/// narrowing of the mean to f32, `1.0/sqrtf(mean + eps)`, then `(x*scale)*gamma`. Every difference
/// below comes from one operation, the `exp` of `sigmoid` and of `silu`: ggml's `ggml_v_expf`
/// polynomial against Zig's `@exp`, worth 2 ulps in the activation alone. Carried through the
/// products and the sum of four gated streams the count grows, to 128 at element 861 of case 0's
/// mixed section and to 8 192 at element 8 160 of its combined one. Both sit inside the
/// `hc_ulp_max` of 20 480 this file sets, the largest distance a plain-f32 reference of the same
/// four steps shows from these bytes (`tests/golden/ops/README.md`).
const hyper_measured_ulp = [_][4]u32{
    .{ 0, 2, 128, 8_192 }, // case 0: the attn mix and its combine
    .{ 0, 2, 4, 0 }, // case 1: the final mixer, which has no combine
};
/// The element index of each of those worst differences, in the same order; 0 where the stage has
/// no difference at all.
const hyper_worst_index = [_][4]u32{
    .{ 0, 8, 861, 8_160 },
    .{ 0, 27, 1356, 0 },
};
/// The elements of each stage that differ in bits from the product op's answer, same order. Units:
/// elements, of `dim`, `rank`, `width` and `dim`.
const hyper_differing = [_][4]u32{
    .{ 0, 90, 207, 1_900 },
    .{ 0, 87, 14, 0 },
};

/// Test helper: one recorded stage against the answer the product op of the same name wrote, with
/// the three numbers of the tables above pinned against what the stage measures now. `stage` is the
/// column of those tables: 0 the grouped norm, 1 the activation, 2 the gated mean, 3 the combine.
fn check_stage(stage: u32, case_index: u32, made: []const f32, golden: []const u8) !void {
    assert(made.len > 0 and made.len * 4 == golden.len); // the stage's section, no more and no less
    const report = worst_ulp_difference(made, golden);
    try expect(within_ulp_bound(report.worst_ulp)); // the bound the README states for this file
    try expectEqual(hyper_measured_ulp[case_index][stage], report.worst_ulp);
    try expectEqual(hyper_differing[case_index][stage], bits_differing(made, golden));
    try expectEqual(hyper_worst_index[case_index][stage], report.worst_index);
}

test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both cases" {
    for (0..case_count) |case_index| {
        const in = section_of(case_index, .input);
        const out = section_of(case_index, .output);
        const shape = shape_of(case_index);
        const hc: u32 = @intCast(shape.streams); // the op takes the count the case records
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var lo: [rank]f32 = @splat(unwritten); // the down-projection's recorded result
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(in[0 .. dim * 4], streams_in[0..]);
        f32_values(in[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[lo_at * 4 ..][0 .. rank * 4], lo[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        // The two projections between these stages read weight rows this file does not hold -- it
        // records the projections' results, never their bytes -- so each op is handed the recorded
        // result of the projection before it: the stage boundaries the file records are the
        // boundaries of the ops.
        var xn: [dim]f32 = @splat(unwritten); // the product's normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape.epsilon, hc);
        try check_stage(0, @intCast(case_index), xn[0..], out[0 .. dim * 4]);
        var act: [rank]f32 = @splat(unwritten); // the product's activated low-rank row
        try ops.low_rank_activation(act[0..], lo[0..], hc);
        try check_stage(1, @intCast(case_index), act[0..], out[silu_at * 4 ..][0 .. rank * 4]);
        var mixed: [width]f32 = @splat(unwritten); // the product's mixed stream
        try ops.gate_and_mean(mixed[0..], xn[0..], gate[0..], hc);
        try check_stage(2, @intCast(case_index), mixed[0..], out[mixed_at * 4 ..][0 .. width * 4]);
        if (case_index == 1) {
            // The final mixer records no inject row and no combined streams, so there is no stage 3
            // to compare: `shape_of` is what says so, and the section ends at the mixed stream.
            try expect(!shape.inject); // the aux section's fifth value, read as a flag
            assert(out.len / 4 == mixed_at + width);
            continue;
        }
        var block: [width]f32 = @splat(unwritten); // the block output, one row for every stream
        var residual: [dim]f32 = @splat(unwritten); // the streams the combine adds to
        var inject: [streams]f32 = @splat(unwritten); // the inject projection's result
        f32_values(in[block_at * 4 ..][0 .. width * 4], block[0..]);
        f32_values(in[residual_at * 4 ..][0 .. dim * 4], residual[0..]);
        f32_values(out[inject_at * 4 ..][0 .. streams * 4], inject[0..]);
        var combined: [dim]f32 = @splat(unwritten); // the product's combined streams
        try ops.combine(combined[0..], residual[0..], block[0..], inject[0..], hc);
        const combine_golden = out[combine_at * 4 ..][0 .. dim * 4]; // the recorded combine
        try check_stage(3, @intCast(case_index), combined[0..], combine_golden);
    }
}

/// Case 0's combined streams, as the product's `combine` writes them for an all-zero inject row,
/// against the plain add `residual + block` with that same block row repeated over the streams: 0
/// elements differ and no element is a single ulp off. `2 * sigmoid(0 / 4)` is exactly 1.0, the
/// model's own reason for the factor of 2 (src/models/qwen4exp.cpp:331). Units: elements, ulps.
const hyper_plain_add_differing: u32 = 0;
const hyper_plain_add_ulp_max: u32 = 0;
/// Each case's mixed stream from four *equal* streams gated by four copies of the recorded gate's
/// first row, against that one stream gated once: 0 elements differ. The sum of four identical f32
/// values and the one scale by `1/4` come back to the gated value whole. Units: elements.
const hyper_gated_differing = [_]u32{ 0, 0 };
/// The same mixed stream against the recorded one, whose four streams are gated by four different
/// rows of the gate: every element of the section differs. That is what makes reading the gate one
/// row per stream a claim about the bytes, not a no-op. Units: elements.
const hyper_shared_gate_differing = [_]u32{ 2_560, 2_560 };

test "an all-zero inject makes the product combine a plain residual add" {
    const in = section_of(0, .input);
    var residual: [dim]f32 = @splat(unwritten); // the streams the combine adds to
    var block: [width]f32 = @splat(unwritten); // the block output, one row for every stream
    f32_values(in[residual_at * 4 ..][0 .. dim * 4], residual[0..]);
    f32_values(in[block_at * 4 ..][0 .. width * 4], block[0..]);
    var zero: [streams]f32 = @splat(0); // the inject row of a case that injects nothing
    var combined: [dim]f32 = @splat(unwritten);
    try ops.combine(combined[0..], residual[0..], block[0..], zero[0..], streams);
    var added: [dim]f32 = undefined; // the plain add, the block row repeated over the four streams
    for (0..dim) |element| added[element] = residual[element] + block[element % width];
    const added_bytes = std.mem.asBytes(&added); // the plain add, as bytes
    try expectEqual(hyper_plain_add_differing, bits_differing(&combined, added_bytes));
    const plain = worst_ulp_difference(&combined, added_bytes);
    try expectEqual(hyper_plain_add_ulp_max, plain.worst_ulp);
    // The recorded inject row is not already all zeros: the identity is the zeroing that makes it
    // true, and the same operands with the recorded row move 1 900 of these elements (the table).
    assert(output_at(0, inject_at) != 0);
    assert(output_at(0, inject_at + streams - 1) != 0);
}

test "four equal recorded streams mix to that stream gated" {
    for (0..case_count) |case_index| {
        const out = section_of(case_index, .output);
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(section_of(case_index, .input)[0 .. dim * 4], streams_in[0..]);
        f32_values(section_of(case_index, .input)[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        var xn: [dim]f32 = @splat(unwritten); // the product's own normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape_of(case_index).epsilon, 4);
        // One stream, four times over, and one row of the gate four times over: the four gated
        // values the mean sums are then the same value, so the mean can only be that value gated.
        var same: [dim]f32 = undefined;
        var same_gate: [dim]f32 = undefined;
        for (0..streams) |stream| {
            for (0..width) |element| {
                same[stream * width + element] = xn[element];
                same_gate[stream * width + element] = gate[element];
            }
        }
        var mixed: [width]f32 = @splat(unwritten);
        try ops.gate_and_mean(mixed[0..], same[0..], same_gate[0..], streams);
        var gated: [width]f32 = undefined; // that one stream, gated by that one row once
        for (0..width) |element| gated[element] = xn[element] * sigmoid(gate[element]);
        const gated_bytes = std.mem.asBytes(&gated); // the same value, as the bytes to compare with
        try expectEqual(hyper_gated_differing[case_index], bits_differing(&mixed, gated_bytes));
        // The gate really is one row per stream: with the recorded four rows instead of four copies
        // of the first, the mean answers a different value in every element of the section.
        var recorded: [width]f32 = @splat(unwritten);
        try ops.gate_and_mean(recorded[0..], same[0..], gate[0..], streams);
        const mixed_golden = out[mixed_at * 4 ..][0 .. width * 4]; // the recorded mixed stream
        try expectEqual(
            hyper_shared_gate_differing[case_index],
            bits_differing(&recorded, mixed_golden),
        );
    }
}

test "the section copy reads its four bytes little-endian, like every section of this framing" {
    var one: [1]f32 = @splat(unwritten);
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40 }, &one); // 3.0, least-significant byte first
    try expectEqual(@as(f32, 3), one[0]);
    var two: [2]f32 = @splat(unwritten);
    // 3.0, then negative zero: the order of the eight bytes is what the second value pins.
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x80 }, &two);
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(two[0])));
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(two[1])));
}
