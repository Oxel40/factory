//! The four elementwise stages of a hyper-connection block, the steps build_hc_mix and
//! build_hc_combine of src/models/qwen4exp.cpp put between their projections: a grouped
//! RMSNorm, a `silu`, the gated mean over the streams, and the combine that adds a block's
//! output back to them. The stage boundaries of all four are tests/golden/ops/hc_mix.bin,
//! whose generated document tests/golden/ops/README.md states the widths -- 4 streams of
//! 2 560 elements, low rank of 320.
//!
//! The arithmetic is the recorded graph's, and its `exp` is the reference's own two exponentials:
//! `sigmoid` takes the `expf` of `src/ops/exp.zig`, the one op_sigmoid of ggml-cpu/unary-ops.cpp
//! calls, while `silu` takes `vec_expf`, the `ggml_v_expf` polynomial that ggml_vec_silu_f32 of
//! ggml-cpu/vec.cpp answers with on the path that recorded `tests/golden/ops/hc_mix.bin`.

const std = @import("std");
const expf = @import("exp.zig").expf;
const vec_expf = @import("exp.zig").vec_expf;
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of the four ops: every one is a count or a length the caller handed.
pub const HyperError = error{
    /// `stream_count` is 0: the stream width and the graph's `1/stream_count` divide by it.
    StreamCountInvalid,
    /// A section holds no elements at all, or its length is not a whole number of
    /// `stream_count` streams; an empty stream has no mean, its scale is NaN.
    StreamShapeInvalid,
};

/// `sigmoid(x)`, the gate of the non-fused path: `1.f/(1.f + expf(-x))` of op_sigmoid of
/// ggml-cpu/unary-ops.cpp, spelled the same by ggml_vec_sigmoid_f32 of ggml-cpu/vec.h; `+0` at
/// one end and exactly `1.0` at the other need no guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + expf(-x));
}

/// `silu(x)`: `ggml_v_silu` of ggml-cpu/vec.h, `x / (1 + exp(0 - x))` with the `ggml_v_expf`
/// polynomial as its `exp`, which is what ggml_vec_silu_f32 of ggml-cpu/vec.cpp answers with on
/// the recorded path. The negation is spelled as the reference spells it, `0.0 - x`.
pub fn silu(x: f32) f32 {
    return x / (1.0 + vec_expf(0.0 - x));
}

/// One RMSNorm per stream, each scaled by its own gamma: the normed streams the mix starts
/// with, written to `out`. `x`, `gamma` and `out` each hold `stream_count` streams of equal
/// length, stream `s` at `s * width` with `width = x.len / stream_count`. The grouping is the
/// width of the reduction: `ggml_rms_norm` reduces over `ne[0]` only, so each stream is
/// normalized on its own. Its scale is ggml's -- squares summed in `f64`, each product in
/// f32, the mean narrowed once, one element `(x[i] * scale) * gamma[i]`, the order
/// `src/ops/rms_norm.zig` keeps. `epsilon` is the model's `attention.layer_norm_rms_epsilon`.
pub fn grouped_norm(
    out: []f32,
    x: []const f32,
    gamma: []const f32,
    epsilon: f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the width below divides by it
    if (x.len == 0 or x.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(out.len == x.len); // one output value per input element
    assert(gamma.len == x.len); // and one gamma per input element
    assert(epsilon > 0.0); // a zero epsilon leaves an all-zero stream's scale at 1/0 = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales a whole stream to zero

    const streams: u64 = stream_count;
    const width: u64 = @divExact(@as(u64, x.len), streams); // one stream's elements
    for (0..streams) |stream| {
        const base: u64 = stream * width; // this stream's elements, and no other stream's
        var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
        for (0..width) |element| {
            const value = x[base + element];
            sum_squares += @as(f64, value * value); // the product is f32, the sum is not
        }
        const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(width)));
        const scale: f32 = 1.0 / @sqrt(mean + epsilon);
        assert(scale > 0.0); // ggml's own postcondition: a zero scale means an infinity came in
        for (0..width) |element| {
            out[base + element] = (x[base + element] * scale) * gamma[base + element];
        }
    }
}

/// The mix's low-rank activation: `silu` of the down projection's result scaled by `1.0f/hc`,
/// written to `out` over `lo.len` elements; it is the operand of the up projection. The
/// scale comes first -- `ggml_vec_scale_f32`, then `silu` -- so an un-scaled `lo` differs.
pub fn low_rank_activation(out: []f32, lo: []const f32, stream_count: u32) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the scale below divides by it
    assert(out.len == lo.len); // one output value per element of the projection's result

    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // the graph's 1.0f/hc
    assert(inverse > 0.0 and inverse <= 1.0); // the reciprocal of a count of 1 or more
    for (0..lo.len) |index| {
        out[index] = silu(lo[index] * inverse); // scaled first, then `silu`, never the reverse
    }
}

/// The gated mean of the mix: every stream scaled by `sigmoid` of the up projection's gate and
/// averaged over the streams, written as one vector of `out.len` elements; `xn` and `gate` each
/// hold `stream_count` streams of `out.len` elements, stream `s` at `s * out.len`.
/// build_hc_mix adds streams 1, 2 and 3 to stream 0's view, then scales the sum once.
pub fn gate_and_mean(
    out: []f32,
    xn: []const f32,
    gate: []const f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // no stream to start the sum at
    if (out.len == 0 or xn.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(xn.len == gate.len); // one gate value per normed element
    assert(xn.len == out.len * stream_count); // whole streams of exactly `out.len` elements

    const width: u64 = @intCast(out.len); // one stream's elements, the output's length
    const streams: u64 = stream_count;
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // one scale for the mean
    for (0..width) |element| {
        var total: f32 = 0.0; // stream 0's gated value, then 1, 2, 3 in that order
        for (0..streams) |stream| {
            const at: u64 = stream * width + element;
            total += xn[at] * sigmoid(gate[at]); // the whole tensor is gated before it is summed
        }
        out[element] = total * inverse; // one scale for the whole mean
    }
}

/// The combine: a block's output added back to every stream, each stream scaled by its own
/// `2 * sigmoid(inject / hc)`. `out` and `residual` each hold `stream_count` streams of
/// `block.len` elements, stream `s` at `s * block.len`; `inject` holds one value per stream.
/// The weight is the `ggml_scale(ggml_sigmoid(ggml_scale(inject, 1.0f/hc)), 2.0f)` of
/// build_hc_combine, so an all-zero `inject` leaves every weight at 1.
pub fn combine(
    out: []f32,
    residual: []const f32,
    block: []const f32,
    inject: []const f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // no stream to scale, no row to write
    if (out.len == 0 or out.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(residual.len == out.len); // one residual per output element
    assert(inject.len == stream_count); // one inject value per stream
    assert(block.len * stream_count == out.len); // the block row, repeated over every stream

    const width: u64 = @intCast(block.len); // one stream's elements, the block row's length
    const streams: u64 = stream_count;
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // inject first, then sigmoid
    for (0..streams) |stream| {
        const weight: f32 = 2.0 * sigmoid(inject[stream] * inverse);
        const base: u64 = stream * width; // this stream's elements
        for (0..width) |element| {
            out[base + element] = residual[base + element] + block[element] * weight;
        }
    }
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no op here can write: every fixture value below is a small integer or a product of one
/// with a sigmoid, so a slot still holding this pattern was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The bits of `unwritten`, for the calls that must leave a buffer untouched.
const unwritten_bits: u32 = 0xFFFF_FFFF;
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, the epsilon of both
/// recorded cases. Units: none.
const epsilon_model: f32 = 1.0e-6;
/// Hyper-connection streams of the model, `qwen4exp.hyper_connection.count`. Units: streams.
const streams_model: u32 = 4;

test "two streams of different size are each normalized on their own" {
    // Two streams of two elements, the second a thousand times the first.
    const x: [4]f32 = .{ 3, 4, 3000, 4000 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    const expected = [_]u32{ 0x3F59_3923, 0x3F90_D0C2, 0x3F59_3924, 0x3F90_D0C3 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One mean over all four elements (6 250 006) would answer 0.0011999995 here.
    try expect(out[0] > 0.8 and out[0] < 0.9);
    try expect(out[2] > 0.8 and out[2] < 0.9);
    try expect(x[2] == 1000 * x[0] and x[3] == 1000 * x[1]);
}

test "each stream is scaled by its own row of gamma" {
    // Both streams share one rms scale here, so only the gamma row can move the answers.
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = .{ 2, 3, 5, 7 };
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    const expected = [_]u32{ 0x3FD9_3923, 0x4059_3923, 0x4087_C3B6, 0x40FD_6D54 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One gamma row shared by both streams would answer 1.6970562 and 3.3941123 twice.
    try expect(gamma[0] != gamma[2] and gamma[1] != gamma[3]);
    try expect(out[2] > out[0] and out[3] > out[1]);
}

test "a zero stream count, an empty stream and a part stream are refused" {
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    const empty_x = x[0..0]; // an empty section
    const empty_gamma = gamma[0..0]; // and its gamma row, the same length
    // The count is 0 as well as the section empty: the count's guard runs first.
    try expectError(
        error.StreamCountInvalid,
        grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 0),
    );
    // The count is fine and the section is empty: an empty stream has no mean.
    try expectError(
        error.StreamShapeInvalid,
        grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 2),
    );
    // Five elements over two streams is not a whole number of streams.
    const odd: [5]f32 = .{ 3, 4, 5, 6, 7 };
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &odd, &odd, epsilon_model, 2));
    // And the count wider than the fixture's: 4 elements over 3 streams leaves remainder 1.
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &x, &gamma, epsilon_model, 3));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the mean of four equal streams is that stream gated" {
    // Four streams of the same two elements, gated by `0` in 0 and 2, `20` in 1 and 3.
    const xn: [8]f32 = .{ 4, -8, 4, -8, 4, -8, 4, -8 }; // stream s at s * 2
    const gate: [8]f32 = .{ 0, 0, 20, 20, 0, 0, 20, 20 };
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 3), out[0]); // 0.75 * 4
    try expectEqual(@as(f32, -6), out[1]); // 0.75 * -8
    try expect(xn[0] == xn[2] and xn[1] == xn[3]);
    try expect(gate[0] != gate[2]);
}

test "the mean adds stream 0 first, then 1, 2 and 3" {
    // Gated values 1e8, 1, -1e8 and 1: stream 0's 1e8 swallows the 1 added after it, so the
    // mean is 0.25; adding the cancelling streams first keeps both ones and answers 0.5.
    const xn: [8]f32 = .{ 1.0e8, -1.0e8, 1, -1, -1.0e8, 1.0e8, 1, -1 };
    const gate: [8]f32 = @splat(20);
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 0.25), out[0]);
    try expectEqual(@as(f32, -0.25), out[1]);
    try expectEqual(@as(f32, 0), xn[0] + xn[4]);
}

test "a zero stream count, an empty vector and a part stream are refused by the mean" {
    const xn: [4]f32 = @splat(1);
    const gate: [4]f32 = @splat(0);
    var out: [2]f32 = @splat(unwritten);
    // Count 0 first: the shape guard below would take its lengths modulo 0.
    const odd: [5]f32 = @splat(1);
    try expectError(error.StreamCountInvalid, gate_and_mean(out[0..1], odd[0..4], odd[0..4], 0));
    // An output vector of no elements: nothing to write, and no width to index a stream by.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..0], &xn, &gate, 2));
    // Four elements over two streams is a whole number, and five over two is not.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..1], odd[0..5], odd[0..5], 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the activation divides by the stream count before its silu" {
    // `lo` of 4, -4 and 0 over four streams: each is scaled to 1, -1 and 0 before `silu`.
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try low_rank_activation(&out, &lo, streams_model);
    const expected = [_]u32{ 0x3F3B_26A8, 0xBE89_B2B0, 0x0000_0000 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    try expectEqual(@as(f32, 0), out[2]);
    try expect(out[1] > -1 and out[1] < 0);
}

test "the silu answers the recorded conv_output_silu nodes bit for bit, at both signs of zero" {
    // The first element of each recorded `conv_output_silu` node over the element of the
    // `conv_output_raw` node before it: the bits the capture itself reads, so the pair is the
    // reference's and not a regression line this file carries.
    const recorded = [_]struct { input: u32, output: u32 }{
        .{ .input = 0x3C60_1D19, .output = 0x3BE1_A57D },
        .{ .input = 0xBCF4_EA9E, .output = 0xBC71_4171 },
    };
    for (recorded) |case| {
        try expectEqual(case.output, @as(u32, @bitCast(silu(@bitCast(case.input)))));
    }
    // The quotient keeps the sign of its input at zero: -0.0 in, -0.0 out.
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(silu(-0.0))));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(silu(0.0))));
    // And the two halves of the denominator: exp(-1) is 0.36787944, so silu(-1) is -1/1.3678794.
    try expectEqual(@as(u32, 0xBE89_B2B0), @as(u32, @bitCast(silu(-1.0))));
}

test "a zero stream count is refused by the activation, and it writes nothing" {
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try expectError(error.StreamCountInvalid, low_rank_activation(&out, &lo, 0));
    // One stream is legal: its reciprocal is 1.0, so the row is activated unscaled.
    var single: [3]f32 = @splat(unwritten);
    try low_rank_activation(&single, &lo, 1);
    try expectEqual(@as(u32, 0x407B_6541), @as(u32, @bitCast(single[0])));
    // The count is the op's only divisor, and an empty row is legal: it writes nothing.
    try low_rank_activation(out[0..0], lo[0..0], streams_model);
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "an all-zero inject makes the combine a plain residual add" {
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 13), out[0]);
    try expectEqual(@as(f32, 24), out[1]);
    try expectEqual(@as(f32, 13), out[2]);
    try expectEqual(@as(f32, 24), out[3]);
    try expectEqual(@as(f32, 0), out[0] - out[2]);
}

test "each stream's weight is its own inject's" {
    // The same operands with injects of 1000 and -1000: `sigmoid(500)` is exactly 1.0.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 1000, -1000 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 16), out[0]); // 10 + 3 * 2.0
    try expectEqual(@as(f32, 28), out[1]); // 20 + 4 * 2.0
    try expectEqual(@as(f32, 10), out[2]); // 10 + 3 * 0.0
    try expectEqual(@as(f32, 20), out[3]); // 20 + 4 * 0.0
    // Both ends of `sigmoid` are exact, so the two weights are 2.0 and 0.0 and not a rounding.
    try expect(out[0] > out[2]);
}

test "the weight is 2*sigmoid(inject/hc), not sigmoid(2*inject/hc)" {
    // Scale, then sigmoid, then scale again -- on an inject of 4 over two streams.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 4, 4 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    const expected = [_]u32{ 0x4174_8E78, 0x41D8_5EFA, 0x4174_8E78, 0x41D8_5EFA };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    try expect(out[0] > 15 and out[0] < 16);
    try expect(out[1] > 27 and out[1] < 28);
}

test "a zero stream count, empty streams and a part vector are refused by the combine" {
    const residual: [4]f32 = @splat(1);
    const block: [2]f32 = @splat(1);
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    // Count 0 with a part vector as well: the count's guard runs before the length check.
    var part: [3]f32 = @splat(unwritten); // an output vector that is not a whole number of streams
    try expectError(error.StreamCountInvalid, combine(&part, &residual, &block, &inject, 0));
    try expectError(error.StreamShapeInvalid, combine(out[0..0], &residual, &block, &inject, 2));
    // Three elements over two streams is not a whole number of streams, whatever `block` is.
    try expectError(error.StreamShapeInvalid, combine(&part, &residual, &block, &inject, 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
    for (part) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}
