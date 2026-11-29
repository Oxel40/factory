//! The hyper-connection mix and combine of `tests/golden/ops/hc_mix.bin`, the sixth case kind of
//! the second op framing. Two cases of one token: case 0 is `build_hc_mix` of `blk.0.hc_attn_*`
//! with its `inject` projection and `build_hc_combine` on top, and case 1 is the model's final
//! mixer, `output_hc_*`, which has no inject. Each case records the four streams, the gamma row the
//! grouped norm scales by, and the results of the two projections, and what the elementwise steps
//! between them wrote: the normed streams, the `silu` of the scaled down-projection, the mixed
//! stream and, for case 0, the combined streams. The bytes come from `tests/golden/gen/hc_mix.c`,
//! which builds the non-fused ggml graph of `llama_model_qwen4exp::graph` and computes it on one
//! thread.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the ulp harness the golden op test files share
const ops = @import("ops");
const ulp_difference = compare.ulp_difference; // the three the shared harness holds
const worst_ulp_difference = compare.worst_ulp_difference;
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin"); // `++` below needs the array type
const ops_readme: []const u8 = @embedFile("ops/README.md");

const hc_op_id: u32 = sample.op_id_hc_mix;
/// Hyper-connection streams of each case, `qwen4exp.hyper_connection.count`. Units: streams.
const streams: u32 = 4;
/// Width of one stream, `embedding_length`. Units: elements.
const width: u32 = 2560;
/// Elements of all four streams, `hc_dim` of `build_hc_mix`. Units: elements.
const dim: u32 = streams * width; // 10 240
/// Rank of the two projections, `qwen4exp.hyper_connection.low_rank`. Units: elements.
const rank: u32 = 320;
const aux_elements: u32 = 5;
const case_count: u32 = 2;

/// Input element offsets: the streams, then the gamma row, then case 0's block output and the
/// residual streams the combine adds to. Units: elements.
const gamma_at: u32 = dim; // 10 240
const block_at: u32 = 2 * dim; // 20 480
const residual_at: u32 = 2 * dim + width; // 23 040
/// Elements of each case's input section; case 1 stops after the gamma row. Units: elements.
const mix_input_elements: u32 = residual_at + dim; // 33 280
const head_input_elements: u32 = 2 * dim; // 20 480

const lo_at: u32 = dim; // 10 240
const gate_at: u32 = dim + rank; // 10 560
const silu_at: u32 = gate_at + dim; // 20 800
const mixed_at: u32 = silu_at + rank; // 21 120
const inject_at: u32 = mixed_at + width; // 23 680
const combine_at: u32 = inject_at + streams; // 23 684
const head_output_elements: u32 = mixed_at + width; // 23 680
const mix_output_elements: u32 = combine_at + dim; // 33 924

const mix_case_bytes: u64 = 16 + (mix_input_elements + aux_elements + mix_output_elements) * 4;
const head_case_bytes: u64 = 16 + (head_input_elements + aux_elements + head_output_elements) * 4;
const file_bytes: u64 = mix_case_bytes + head_case_bytes;

/// Widest f32 difference the re-derived steps may have from the recorded ones. Units: ulps.
const hc_ulp_max: u32 = 20_480;

const measured_ulp = [_][3]u32{
    .{ 16, 2, 17_408 }, // case 0: the attn mix and its combine
    .{ 23, 2, 20_480 }, // case 1: the final mixer
};
const measured_combine_ulp: u32 = 8_192;
const silu_step_differing: u32 = 320;
const divided_first_differing = [_]u32{ 2_429, 2_488 };
const combine_weight_differing: u32 = 10_240;

const Case = struct {
    range: compare.CaseRange,
    input_elements: u32,
    output_elements: u32,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

const cases = [_]Case{
    .{
        .range = .{ .first_byte = 0, .last_byte = mix_case_bytes },
        .input_elements = mix_input_elements,
        .output_elements = mix_output_elements,
        .input_checksum = 11_266_661_621_738_895_672,
        .aux_checksum = 7_844_864_262_382_133_787,
        .output_checksum = 14_793_593_696_044_912_927,
    },
    .{
        .range = .{ .first_byte = mix_case_bytes, .last_byte = file_bytes },
        .input_elements = head_input_elements,
        .output_elements = head_output_elements,
        .input_checksum = 15_005_831_111_181_495_619,
        .aux_checksum = 7_967_249_802_182_451_186,
        .output_checksum = 607_593_814_869_851_528,
    },
};

const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

comptime {
    assert(hc_mix_bin.len == file_bytes);
    assert(cases.len == sample.op_case_count);
    assert(compare.cover_of(&cases, hc_mix_bin.len) == .ok);
    assert(mix_case_bytes == 268_852);
    assert(mix_input_elements == 33_280);
    assert(mix_output_elements == 33_924);
    assert(head_input_elements == 20_480);
    assert(head_output_elements == 23_680);
    assert(head_case_bytes == 176_676);
    assert(file_bytes == 445_528);
    assert(mix_input_elements < sample.op_element_count_max);
    assert(mix_output_elements < sample.op_output_count_max);
    assert(aux_elements < sample.op_aux_count_max);
    assert(width < dim); // one stream ends well inside the four
    assert(gamma_at == dim and gamma_at + dim == block_at);
    assert(block_at + width == residual_at);
    assert(head_input_elements == block_at); // case 1 has no block row and no residual row
    assert(lo_at == dim and lo_at + rank == gate_at);
    assert(gate_at + dim == silu_at and silu_at + rank == mixed_at);
    assert(mixed_at + width == inject_at and inject_at + streams == combine_at);
    assert(head_output_elements == inject_at); // case 1 has no inject row and no combined streams
    assert(cases[0].input_checksum != cases[1].input_checksum);
    assert(cases[0].output_checksum != cases[1].output_checksum);
    assert(cases[0].aux_checksum != cases[1].aux_checksum);
    assert(dim > rank); // the projection's result is the short row of the two
    assert(mix_input_elements != head_input_elements);
    assert(mix_output_elements != head_output_elements);
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
/// The four bytes come through a `volatile` pointer: every section this file reads is embedded, so
/// an optimized build otherwise folds the derive it feeds, and its `@exp` of a recorded gate
/// answers bits the `Debug` run of the same source does not -- the pinned distances of the
/// `measured_ulp` tables move with it.
fn at(section: []const u8, index: u32) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    const bytes: *const volatile [4]u8 = section[index * 4 ..][0..4];
    const raw: [4]u8 = bytes.*; // the load a constant fold cannot see through
    return @bitCast(std.mem.readInt(u32, &raw, .little));
}

/// Test helper: the `values.len` f32 of `bytes`, little-endian, copied into `values`.
fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * 4); // one f32 per four bytes, and no tail between sections
    for (values, 0..) |*value, index| value.* = at(bytes, @intCast(index));
}

fn input_at(case_index: u32, index: u32) f32 {
    assert(index < cases[case_index].input_elements); // that case's input, not its aux section
    return at(section_of(case_index, .input), index);
}

fn aux_at(case_index: u32, index: u32) f32 {
    assert(index < aux_elements); // five values, whatever the case's two sections hold
    return at(section_of(case_index, .aux), index);
}

fn output_at(case_index: u32, index: u32) f32 {
    assert(index < cases[case_index].output_elements);
    return at(section_of(case_index, .output), index);
}

const Section = enum { input, aux, output };

fn section_of(case_index: u32, which: Section) []const u8 {
    assert(case_index < case_count);
    const input = cases[case_index].input_elements * 4;
    const first = cases[case_index].range.first_byte + 16 + switch (which) {
        .input => @as(u32, 0),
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

const Shape = struct {
    streams: u32, // the aux section's first value
    width: u32, // its second
    rank: u32, // its third
    epsilon: f32, // its fourth, the RMSNorm epsilon
    inject: bool, // its fifth: does this case have an inject and a combine at all
};

fn shape_of(case_index: u32) Shape {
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
fn rms_scale(case_index: u32, stream: u32) f32 {
    assert(stream < streams);
    var sum: f32 = 0;
    for (0..width) |column| {
        const element: u32 = @intCast(column); // the helpers below take a u32 element index
        const value = input_at(case_index, stream * width + element);
        sum += value * value;
    }
    const mean = sum / @as(f32, @floatFromInt(width));
    assert(mean > 0); // the drawn stream is not all zeros, so the scale is finite
    return 1.0 / @sqrt(mean + shape_of(case_index).epsilon);
}

fn derive_xn(case_index: u32, stream: u32, element: u32, scale: f32) f32 {
    assert(stream < streams and element < width);
    const gamma = input_at(case_index, gamma_at + stream * width + element);
    assert(std.math.isFinite(gamma)); // the row is the model's own weights, not a drawn NaN
    return (input_at(case_index, stream * width + element) * scale) * gamma;
}

/// Test helper: the case's `silu` step, `x / (1 + exp(-x))` of the down-projection's result divided
/// by the stream count -- `ggml_scale(lo, 1/hc)` then `ggml_silu` in the graph.
fn derive_silu(case_index: u32, index: u32) f32 {
    assert(index < rank); // one entry per rank element, not per stream element
    const scaled = output_at(case_index, lo_at + index) / @as(f32, @floatFromInt(streams));
    return scaled / (1.0 + @exp(-scaled));
}

/// Test helper: the mixed stream of one element, in the order `build_hc_mix` adds the four streams:
/// stream 0 first, then 1, 2 and 3, with the division by the stream count once at the end.
fn derive_mixed(case_index: u32, element: u32, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |s| {
        const stream: u32 = @intCast(s); // the helpers below take a u32 stream index
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated; // stream by stream, the order the graph's four `ggml_add` nodes give
    }
    assert(std.math.isFinite(total));
    return total / @as(f32, @floatFromInt(streams));
}

/// Test helper: the combine of one element of one stream: the residual, plus the block output
/// scaled by that stream's `2 * sigmoid(inject / streams)`.
fn derive_combine(case_index: u32, stream: u32, element: u32) f32 {
    assert(stream < streams and element < width);
    assert(cases[case_index].output_elements == mix_output_elements); // only the mix case combines
    const weight = 2.0 * sigmoid(
        output_at(case_index, inject_at + stream) / @as(f32, @floatFromInt(streams)),
    );
    const block = input_at(case_index, block_at + element);
    return input_at(case_index, residual_at + stream * width + element) + block * weight;
}

fn sigmoid(x: f32) f32 {
    assert(std.math.isFinite(x)); // a gate the record holds is never an infinity
    return 1.0 / (1.0 + @exp(-x));
}

fn scales_of(case_index: u32) [streams]f32 {
    var scales: [streams]f32 = undefined;
    for (0..streams) |stream| {
        scales[stream] = rms_scale(case_index, @intCast(stream));
        assert(std.math.isFinite(scales[stream]) and scales[stream] > 0);
    }
    return scales;
}

test "the second framing's sixth kind walks two cases that cover the file exactly" {
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(hc_op_id, found.op_id);
        try expectEqual(expect_case.input_elements, found.element_count);
        try expectEqual(aux_elements, found.aux_count);
        try expectEqual(expect_case.output_elements, found.output_count);
        assert(found.input.len == expect_case.input_elements * 4);
        assert(found.aux.len == aux_elements * 4);
        assert(found.output.len == expect_case.output_elements * 4);
        const first = expect_case.range.first_byte + 16;
        assert(first == found.input.ptr - hc_mix_bin.ptr);
        const aux_first = first + found.input.len;
        assert(aux_first == found.aux.ptr - hc_mix_bin.ptr);
        const out_first = aux_first + found.aux.len;
        assert(out_first == found.output.ptr - hc_mix_bin.ptr);
        assert(first < aux_first and aux_first < out_first); // the three sections do not overlap
    }
    assert(try walk.next() == null); // the two cases cover the file, so the walk is done
    try expectError(error.TruncatedOpCase, walk_all(hc_mix_bin[0 .. file_bytes - 1], 1));
    const cut_input = hc_mix_bin[mix_case_bytes..][0 .. 16 + head_input_elements * 4 - 1];
    try expectError(error.TruncatedOpCase, walk_all(cut_input, 0));
    try expectError(error.TruncatedOpCase, sample.OpCases.init(&.{}, hc_op_id));
}

/// Test helper: `sample.OpCases` over `bytes`, refusing without reading a case, after reading
/// `read` whole ones.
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
    try expectError(error.OpCaseCountTooLarge, walk_all(&doubled, sample.op_case_count_max));
    var short = try sample.OpCases.init(hc_mix_bin[0..15], hc_op_id);
    try expectError(error.TruncatedOpCase, short.next()); // the refusal is the read, not `init`
    // The id of another case kind is refused by the same compare at both entry points -- the single
    // read and the walk, which stores its `expected` and hands it to that read -- before any count
    // of the sections is measured.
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
    try expectEqual(mix.epsilon, head.epsilon);
    assert(aux_at(0, 4) != aux_at(1, 4)); // 1.0 and 0.0, the flag the two cases differ by
}

test "the normed streams are the grouped rms norm times the recorded gamma row" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        var made: [dim]f32 = @splat(unwritten);
        const scales = scales_of(case_index);
        for (0..streams) |s| {
            const stream: u32 = @intCast(s);
            for (0..width) |column| {
                const element: u32 = @intCast(column);
                const slot = stream * width + element;
                made[slot] = derive_xn(case_index, stream, element, scales[stream]);
            }
        }
        const report = worst_ulp_difference(&made, section_of(case_index, .output)[0 .. dim * 4]);
        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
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
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        var not_one: u32 = 0;
        for (0..dim) |column| {
            const index: u32 = @intCast(column);
            if (input_at(case_index, gamma_at + index) != 1.0) not_one += 1;
        }
        try expectEqual(gamma_not_one, not_one);
        try expect(not_one > 0);
    }
    assert(input_at(0, gamma_at) != input_at(1, gamma_at)); // the two cases read different rows
}

test "the recorded silu is the silu of the down-projection's result divided by the streams" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        var made: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| made[index] = derive_silu(case_index, @intCast(index));
        const golden = section_of(case_index, .output)[silu_at * 4 ..][0 .. rank * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
        try expectEqual(measured_ulp[case_index][1], report.worst_ulp);
        // The scaled input is not the raw one: silu of `lo` itself is a different row, so the
        // division by the stream count is a step the bytes pin, not a rounding.
        var raw: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| {
            const x = output_at(case_index, @intCast(lo_at + index));
            raw[index] = x / (1.0 + @exp(-x));
        }
        try expectEqual(silu_step_differing, bits_differing(&raw, golden));
    }
}

test "the mixed stream is the gated mean of the four streams in the graph's own order" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        const scales = scales_of(case_index);
        var made: [width]f32 = @splat(unwritten);
        for (0..width) |element| {
            made[element] = derive_mixed(case_index, @intCast(element), scales);
        }
        const golden = section_of(case_index, .output)[mixed_at * 4 ..][0 .. width * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
        try expectEqual(measured_ulp[case_index][2], report.worst_ulp);
        // The graph sums streams 0..3 and divides once at the end; dividing each stream first is a
        // different sum, and the count of elements it moves pins that order in the bytes.
        var divided: [width]f32 = @splat(unwritten);
        for (0..width) |element| {
            divided[element] = derive_mixed_divided_first(case_index, @intCast(element), scales);
        }
        try expectEqual(divided_first_differing[case_index], bits_differing(&divided, golden));
    }
}

/// Test helper: the same mean as `derive_mixed` with the division by the stream count applied to
/// each stream instead of once to the sum. The graph does not do this; the test above pins that.
fn derive_mixed_divided_first(case_index: u32, element: u32, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |s| {
        const stream: u32 = @intCast(s); // the helpers below take a u32 stream index
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated / @as(f32, @floatFromInt(streams));
    }
    assert(std.math.isFinite(total));
    return total;
}

test "the final mixer's case has no inject row and no combined streams" {
    const head = try sample.read_op_case(hc_mix_bin[mix_case_bytes..], hc_op_id);
    try expectEqual(head_output_elements, head.case.output_count);
    assert(head.case.output.len == head_output_elements * 4);
    assert(mixed_at + width == head.case.output.len / 4);
    assert(inject_at == head_output_elements); // the mixed stream ends the section: no room
    // for the four inject values, let alone the combined streams that follow them in case 0.
    assert(head.case.input.len == head_input_elements * 4); // and no block or residual row either
    assert(residual_at > head_input_elements); // the residual the mix case adds is absent here
}

test "the combined streams add the scaled block output to each residual stream" {
    var made: [dim]f32 = @splat(unwritten);
    for (0..streams) |s| {
        const stream: u32 = @intCast(s); // the helpers of this file take a u32 stream index
        for (0..width) |column| {
            const element: u32 = @intCast(column);
            made[stream * width + element] = derive_combine(0, stream, element);
        }
    }
    const golden = section_of(0, .output)[combine_at * 4 ..][0 .. dim * 4];
    const report = worst_ulp_difference(&made, golden);
    try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
    try expectEqual(measured_combine_ulp, report.worst_ulp);
    // The weight is `2 * sigmoid(inject/4)` per stream, not `sigmoid(2*inject/4)` and not the same
    // weight for all four streams: each of those reads a different row of the output section.
    var halved: [dim]f32 = @splat(unwritten);
    for (0..streams) |s| {
        const stream: u32 = @intCast(s);
        const weight = sigmoid(
            2.0 * output_at(0, inject_at + stream) / @as(f32, @floatFromInt(streams)),
        );
        for (0..width) |column| {
            const element: u32 = @intCast(column);
            halved[stream * width + element] = input_at(0, residual_at + stream * width + element) +
                input_at(0, block_at + element) * weight;
        }
    }
    try expectEqual(combine_weight_differing, bits_differing(&halved, golden));
    assert(output_at(0, inject_at) != output_at(0, inject_at + streams - 1));
}

test "every recorded value of both cases is finite and inside the ranges the README records" {
    var finite: u32 = 0;
    for (cases, 0..) |item, case_index| {
        for ([_]Section{ .input, .aux, .output }) |which| {
            const section = section_of(@intCast(case_index), which);
            for (0..section.len / 4) |index| {
                const value = at(section, @intCast(index));
                assert(std.math.isFinite(value)); // no NaN and no infinity anywhere in the file
                finite += 1;
                assert(finite <= item.range.last_byte - item.range.first_byte);
            }
        }
    }
    try expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite);
    var strict: u32 = 0;
    for (0..case_count) |case_index| {
        for (0..dim) |index| {
            const gate = sigmoid(output_at(@intCast(case_index), @intCast(gate_at + index)));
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
        ops_table.total_sentence, // the byte total of the set, as the run states it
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

const file_checksum: u64 = 10_085_436_427_191_572_662;
const gamma_not_one: u32 = 10_240;

/// Each case's worst ulp difference per op of `src/ops/hyper.zig`, as this run measures it: the
/// grouped norm, the low-rank activation, the gated mean and, for case 0, the combine. Units: ulps.
const hyper_measured_ulp = [_][4]u32{
    .{ 0, 2, 128, 8_192 }, // case 0: the attn mix and its combine
    .{ 0, 2, 4, 0 }, // case 1: the final mixer, which has no combine
};
const hyper_worst_index = [_][4]u32{
    .{ 0, 8, 861, 8_160 },
    .{ 0, 27, 1356, 0 },
};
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
    try expect(report.worst_ulp <= hc_ulp_max); // the bound the README states for this file
    try expectEqual(hyper_measured_ulp[case_index][stage], report.worst_ulp);
    try expectEqual(hyper_differing[case_index][stage], bits_differing(made, golden));
    try expectEqual(hyper_worst_index[case_index][stage], report.worst_index);
}

test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both cases" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        const in = section_of(case_index, .input);
        const out = section_of(case_index, .output);
        const shape = shape_of(case_index);
        const hc: u32 = shape.streams; // the op takes the count the case records
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var lo: [rank]f32 = @splat(unwritten); // the down-projection's recorded result
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(in[0 .. dim * 4], streams_in[0..]);
        f32_values(in[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[lo_at * 4 ..][0 .. rank * 4], lo[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        var xn: [dim]f32 = @splat(unwritten); // the product's normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape.epsilon, hc);
        try check_stage(0, case_index, xn[0..], out[0 .. dim * 4]);
        var act: [rank]f32 = @splat(unwritten); // the product's activated low-rank row
        try ops.low_rank_activation(act[0..], lo[0..], hc);
        try check_stage(1, case_index, act[0..], out[silu_at * 4 ..][0 .. rank * 4]);
        var mixed: [width]f32 = @splat(unwritten); // the product's mixed stream
        try ops.gate_and_mean(mixed[0..], xn[0..], gate[0..], hc);
        try check_stage(2, case_index, mixed[0..], out[mixed_at * 4 ..][0 .. width * 4]);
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
        try check_stage(3, case_index, combined[0..], combine_golden);
    }
}

/// Case 0's combined streams, as the product's `combine` writes them for an all-zero inject row,
/// against the plain add `residual + block` with that same block row repeated over the streams: 0
/// elements differ and no element is a single ulp off. `2 * sigmoid(0 / 4)` is exactly 1.0, the
/// model's own reason for the factor of 2, in `build_hc_combine` of src/models/qwen4exp.cpp.
/// Units: elements, ulps.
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
    assert(output_at(0, inject_at) != 0);
    assert(output_at(0, inject_at + streams - 1) != 0);
}

test "four equal recorded streams mix to that stream gated" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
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
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x80 }, &two);
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(two[0])));
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(two[1])));
}
