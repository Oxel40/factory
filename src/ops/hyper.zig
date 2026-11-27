//! The four elementwise stages of a hyper-connection block, the steps `build_hc_mix` and
//! `build_hc_combine` put between their projections: the grouped RMSNorm the streams go through
//! before the down projection, the `silu` of that projection's result divided by the stream count
//! before the up projection, the gating of the streams by that projection's result and their mean
//! over the streams, and the combine that adds a block's output back to each stream. The recorded
//! stage boundaries of all four are `tests/golden/ops/hc_mix.bin`, whose generated document
//! `tests/golden/ops/README.md` states the widths -- 4 streams of 2 560, `hc_dim` of 10 240, and a
//! low rank of 320 -- and this file follows them. The projections themselves are `ggml_mul_mat`
//! nodes over the model's bf16 weight rows -- `blk.0.hc_attn_down.weight` is `10 240 x 320`, the
//! up row `320 x 10 240` -- and they are the matvec op's, not this file's: each function here is a
//! stretch of elementwise work between two of them, so the model layer calls them around the
//! matvecs, exactly as the graph orders them.
//!
//! `xn`, the normed streams, is what the graph hands to the down and the inject projections
//! (`third_party/llama.cpp/src/models/qwen4exp.cpp:285` and :316) and what the mean reads back
//! (:298), so it is an operand of the mean step and not something this file recomputes.
//!
//! The arithmetic is the recorded graph's, and the `exp` of its `sigmoid` and `silu` is the one
//! thing that cannot match bit for bit. `ggml_scale`, `ggml_mul`, `ggml_add` and the RMSNorm's own
//! sum are reproduced operation for operation, so the normed streams are bit for bit what the file
//! records. The `sigmoid` of the recorded bytes is the scalar `1.f/(1.f + expf(-x))`
//! (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, `op_sigmoid` of the unary template at :265-267) and
//! their `silu` is `x/(1.0f + expf(-x))` (`ggml/src/ggml-cpu/vec.h:1046-1048`), reached through the
//! `__SSE2__` `ggml_vec_silu_f32` of `ggml/src/ggml-cpu/vec.cpp:390-393`, four values at a time
//! through the `ggml_v_expf` polynomial. Both `exp`s here are Zig's `@exp`, so the gate of a mean
//! and the weight of a combine need not round alike with them; `tests/golden/hc_mix_test.zig`
//! counts the difference per element against the bound the golden's own report justifies.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of the four ops: every one is a count or a length the caller handed, never a value
/// inside a tensor.
pub const HyperError = error{
    /// `stream_count` is 0. The stream width, the mean over the streams and the `1/stream_count`
    /// the graph scales by all divide by it.
    StreamCountInvalid,
    /// A section holds no elements at all, or its length is not a whole number of `stream_count`
    /// streams. An empty stream has no mean: its sum of squares over a count of `0.0` is NaN.
    StreamShapeInvalid,
};

/// `sigmoid(x)`, the gate of the non-fused path: `1.f/(1.f + expf(-x))` of `op_sigmoid`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, applied to the whole tensor by the unary template at
/// :265-267). A large negative `x` takes `@exp(-x)` to `inf` and the gate to `+0`, so the stream it
/// scales goes to zero rather than to a NaN; a large positive one takes `@exp(-x)` to `0` and the
/// gate to exactly `1.0`, so the stream is kept whole. Neither end needs a guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// `silu(x)`: `x/(1.0f + expf(-x))` of `ggml_silu_f32` (`ggml/src/ggml-cpu/vec.h:1046-1048`), the
/// scalar form of the `__SSE2__` `ggml_vec_silu_f32` the recorded bytes went through
/// (`ggml/src/ggml-cpu/vec.cpp:390-393`).
fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// One RMSNorm per stream, each scaled by its own gamma: the `ggml_mul(ggml_rms_norm(x, eps), w)`
/// the mix starts with, written to `out`.
///
/// `x`, `gamma` and `out` each hold `stream_count` streams of equal length, stream `s` at
/// `s * width` with `width = x.len / stream_count`: the `[n_embd, hc]` tensor the model carries,
/// and the `[hc_dim, 1]` norm row reshaped to it. The grouping is the whole point of the step --
/// `ggml_rms_norm` reduces over `ne[0]` only, so each stream is normalized on its own, which is
/// why the recorded row of `blk.0.hc_attn_norm.weight` is read as `hc` rows of `n_embd`
/// (`tests/golden/gen/hc_mix.c:249`).
///
/// Each stream's scale is ggml's: its squares are summed in `f64` -- `ggml_float`, `sum +=
/// (ggml_float)(x[i00] * x[i00])` at `ggml-cpu/ops.cpp:3960`, each product f32 on its own -- the
/// mean narrows that sum to f32 once (`:3963`), the scale is `1.0f/sqrtf(mean + eps)` (`:3964`),
/// and one element of the result is `(x[i] * scale) * gamma[i]`, the same order as
/// `src/ops/rms_norm.zig` keeps and the order that is bit for bit the recorded normed streams.
///
/// `epsilon` is the model's `attention.layer_norm_rms_epsilon`; this area sits below `model`, so
/// the metadata field that holds it is the caller's to read. The two counts the op divides by are
/// refused as errors: `stream_count`, and a section whose length is not a whole number of streams
/// or holds no elements at all. The three lengths are asserted, as `conv1d` asserts its own: they
/// are tensor shapes the caller read out of the file.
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

/// The mix's low-rank activation: `silu` of the down projection's result divided by the stream
/// count, `ggml_silu(ggml_scale(lo, 1.0f/hc))`, written to `out` over `lo.len` elements.
///
/// It is the operand of the up projection, so it sits between the two matvecs and cannot be folded
/// into the mean step. The scale comes first: `ggml_vec_scale_f32` multiplies by the f32
/// `1.0f/hc`, and only then is `silu` taken, so an input of `lo` un-scaled is a different row.
pub fn low_rank_activation(out: []f32, lo: []const f32, stream_count: u32) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the scale below divides by it
    assert(out.len == lo.len); // one output value per element of the projection's result

    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // the graph's 1.0f/hc
    assert(inverse > 0.0 and inverse <= 1.0); // the reciprocal of a count of 1 or more
    for (0..lo.len) |index| {
        out[index] = silu(lo[index] * inverse); // scaled first, then `silu`, never the reverse
    }
}

/// The gated mean of the mix: every stream scaled by `sigmoid` of the up projection's result, then
/// averaged over the streams, written as one vector of `out.len` elements.
///
/// `xn` and `gate` each hold `stream_count` streams of `out.len` elements, stream `s` at
/// `s * out.len`, and `out` receives one value per element of a stream. The order is the graph's:
/// `build_hc_mix` starts at stream 0's view and adds streams 1, 2 and 3 in that order, then scales
/// the sum by `1.0f/hc` once -- `((gated[0] + gated[1]) + gated[2]) + gated[3]` times the
/// reciprocal, not each stream divided on its own. That is the order
/// `tests/golden/ops/README.md` records for the mixed vector of `hc_mix.bin`.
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
/// `2 * sigmoid(inject / hc)`.
///
/// `out` and `residual` each hold `stream_count` streams of `block.len` elements, stream `s` at
/// `s * block.len`; `inject` holds one value per stream, the result of the `inject` projection. The
/// block output is repeated over the streams before the multiply and the add comes last, so one
/// element is `residual[s][e] + block[e] * weight[s]` -- the `ggml_add(residual, ggml_mul(b, w))`
/// the graph builds, with `w` the `2*sigmoid(inject/hc)` of `ggml_scale(ggml_sigmoid(
/// ggml_scale(inject, 1.0f/hc)), 2.0f)`.
///
/// An all-zero `inject` makes every weight `2 * sigmoid(0) = 2 * 0.5 = 1.0` exactly, and the
/// combine is then a plain residual add: that is the identity the model's own comment states about
/// this step, and `tests/golden/hc_mix_test.zig` pins it on the recorded case too.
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
        const weight: f32 = 2.0 * sigmoid(inject[stream] * inverse); // :332-333 of the graph
        const base: u64 = stream * width; // this stream's elements
        for (0..width) |element| {
            out[base + element] = residual[base + element] + block[element] * weight;
        }
    }
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no op here can write: every fixture value below is a small integer or a finite f32, so a
/// slot still holding this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The bits of `unwritten`, for the calls that must leave a buffer untouched.
const unwritten_bits: u32 = 0xFFFF_FFFF;
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, the epsilon of both recorded
/// cases (`tests/golden/ops/README.md`, "The widths are the model's"). Units: none.
const epsilon_model: f32 = 1.0e-6;
/// Hyper-connection streams of the model, `qwen4exp.hyper_connection.count`. Units: streams.
const streams_model: u32 = 4;

test "two streams of different size are each normalized on their own" {
    // Two streams of two elements, the second a thousand times the first, and a gamma of 1
    // everywhere: with each stream reduced on its own the two rows come out near-identical, and
    // with one mean over all four elements the first row is a thousand times the second.
    const x: [4]f32 = .{ 3, 4, 3000, 4000 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    // Measured: each stream's own sum of squares -- 25 for the first, 2.5e7 for the second.
    const expected = [_]u32{ 0x3F59_3923, 0x3F90_D0C2, 0x3F59_3924, 0x3F90_D0C3 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One mean over all four elements (6 250 006, scale 3.9999982e-4) would answer 0.0011999995
    // and 0.0015999993 for the first stream, where each stream on its own answers 0.8485281 and
    // 1.1313708: the grouping, not a rounding, separates the two.
    try expect(out[0] > 0.8 and out[0] < 0.9);
    try expect(out[2] > 0.8 and out[2] < 0.9);
    // The two streams' values differ by a factor of a thousand, so a row normalized on the other
    // row's mean cannot land on either of these two values.
    try expect(x[2] == 1000 * x[0] and x[3] == 1000 * x[1]);
}

test "each stream is scaled by its own row of gamma" {
    // The same two elements in both streams, so both share one rms scale, and two gamma rows that
    // differ in both values: only the row each stream reads can explain the pair of answers.
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = .{ 2, 3, 5, 7 };
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    // Measured: 0.8485281 and 1.1313708 scaled by 2 and 3, then by 5 and 7.
    const expected = [_]u32{ 0x3FD9_3923, 0x4059_3923, 0x4087_C3B6, 0x40FD_6D54 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // The two gamma rows differ in both positions, which is what makes the pair of answers tell
    // the row each stream read: one row shared by both would answer 1.6970562 and 3.3941123 twice.
    try expect(gamma[0] != gamma[2] and gamma[1] != gamma[3]);
    try expect(out[2] > out[0] and out[3] > out[1]);
}

test "a zero stream count, an empty stream and a part stream are refused" {
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    const empty_x = x[0..0]; // an empty section
    const empty_gamma = gamma[0..0]; // and its gamma row, the same length
    // The count is 0 as well as the section empty: the count's own guard runs first, before any
    // length is taken modulo it.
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
    // And the count one wider than the fixture's: 4 elements over 3 streams, so the guard sees the
    // remainder 1 and not a length that happens to divide.
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &x, &gamma, epsilon_model, 3));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the mean of four equal streams is that stream gated" {
    // Four streams holding the same two elements, gated by `0` in streams 0 and 2 and by `20` in
    // streams 1 and 3: `sigmoid(0)` is exactly 0.5 and `sigmoid(20)` is exactly 1.0 -- e-20 is far
    // below an f32 ulp of 1 -- so the gated values are 0.5v and v, their sum is exactly 3v, and
    // the one scale by 1/4 leaves 0.75v. Both steps of the mean are visible: a mean that skipped
    // the scale answers 3v, and one that read stream 0's gate value for all four streams answers
    // 0.5v, where the two rows of `0` and of `20` answer 0.75v.
    const xn: [8]f32 = .{ 4, -8, 4, -8, 4, -8, 4, -8 }; // stream s at s * 2
    const gate: [8]f32 = .{ 0, 0, 20, 20, 0, 0, 20, 20 };
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 3), out[0]); // 0.75 * 4
    try expectEqual(@as(f32, -6), out[1]); // 0.75 * -8
    // The gate is one value per stream element, not one per element of the mixed vector: the two
    // streams of `0` and the two of `20` each contribute their own share.
    try expect(xn[0] == xn[2] and xn[1] == xn[3]);
    try expect(gate[0] != gate[2]);
}

test "the mean adds stream 0 first, then 1, 2 and 3" {
    // Four streams whose gated values are 1e8, 1, -1e8 and 1: added in the graph's order the pair
    // 1e8 and 1 rounds to 1e8 first, so the 1 is lost and the answer is 0.25. Adding the two
    // cancelling streams first keeps both ones and answers 0.5. The gate is `20` throughout, so
    // every sigmoid is exactly 1.0 and the products cannot move the sum.
    const xn: [8]f32 = .{ 1.0e8, -1.0e8, 1, -1, -1.0e8, 1.0e8, 1, -1 };
    const gate: [8]f32 = @splat(20);
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 0.25), out[0]);
    try expectEqual(@as(f32, -0.25), out[1]);
    // The fixture really does cancel: streams 0 and 2 are each other's negation, which is what
    // makes a different summation order answer twice the value.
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
    // Four elements over two streams is a whole number, and five is not: the guard prices the
    // streams, not the output.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..1], odd[0..5], odd[0..5], 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the activation divides by the stream count before its silu" {
    // `lo` of 4, -4 and 0 with four streams: the row the activation reads is scaled to 1, -1 and 0
    // before `silu` is taken, so the answers are silu(1) = 0.7310586, silu(-1) and silu(0). Taking
    // `silu` before the scale would answer 0.98201376 for the first element, and no scale at all
    // 3.928055.
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try low_rank_activation(&out, &lo, streams_model);
    const expected = [_]u32{ 0x3F3B_26A8, 0xBE89_B2B1, 0x0000_0000 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // `silu(0)` is exactly 0 and `silu` of a large negative `x` tends to 0 from below, so neither
    // end of the row needs a guard: nothing here is a NaN.
    try expectEqual(@as(f32, 0), out[2]);
    try expect(out[1] > -1 and out[1] < 0);
}

test "a zero stream count is refused by the activation, and it writes nothing" {
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try expectError(error.StreamCountInvalid, low_rank_activation(&out, &lo, 0));
    // One stream is legal: its reciprocal is 1.0, not below it, and the row is then the activation
    // of the row itself -- silu(4) is 3.928055, where four streams answer silu(1) = 0.7310586.
    var single: [3]f32 = @splat(unwritten);
    try low_rank_activation(&single, &lo, 1);
    try expectEqual(@as(u32, 0x407B_6541), @as(u32, @bitCast(single[0])));
    // The count is the op's only divisor, and an empty row is legal: it writes nothing because
    // there is nothing to write.
    try low_rank_activation(out[0..0], lo[0..0], streams_model);
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "an all-zero inject makes the combine a plain residual add" {
    // Two streams of two elements, one block row, and an `inject` of 0 for both streams:
    // `2 * sigmoid(0/2)` is exactly 1.0, so every stream gets the block output added whole and
    // none of the drawn weights of the recorded case are needed to state the answer.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 13), out[0]);
    try expectEqual(@as(f32, 24), out[1]);
    try expectEqual(@as(f32, 13), out[2]);
    try expectEqual(@as(f32, 24), out[3]);
    // The same block row reaches both streams -- the repeat the graph builds -- so the two streams
    // differ only in their residual.
    try expectEqual(@as(f32, 0), out[0] - out[2]);
}

test "each stream's weight is its own inject's" {
    // The same operands, with injects of 1000 and -1000: `sigmoid(500)` is exactly 1.0 and
    // `sigmoid(-500)` is exactly 0.0, so stream 0 adds twice the block row and stream 1 adds
    // nothing at all. A weight taken from the wrong stream, or one weight for both, is visible in
    // both halves of the answer.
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
    // The `ggml_scale(ggml_sigmoid(ggml_scale(inject, 1/hc)), 2)` order, on an inject of 4 with two
    // streams: the weight is 2 * sigmoid(2) = 1.761594, where the same two factors applied in the
    // other order give sigmoid(4) = 0.98201376. Both answers are pinned below, in bits.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 4, 4 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    const expected = [_]u32{ 0x4174_8E78, 0x41D8_5EFA, 0x4174_8E78, 0x41D8_5EFA };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // 15.284782 and 27.046375 are 10 + 3 * 1.761594 and 20 + 4 * 1.761594; the same factors in the
    // other order answer 12.946041 and 23.928055, so the bits 4174_8E78 pin the order.
    try expect(out[0] > 15 and out[0] < 16);
    try expect(out[1] > 27 and out[1] < 28);
}

test "a zero stream count, empty streams and a part vector are refused by the combine" {
    const residual: [4]f32 = @splat(1);
    const block: [2]f32 = @splat(1);
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    // Count 0 with a vector that is also a part vector: the count's guard first, before `out.len`
    // is taken modulo anything.
    var part: [3]f32 = @splat(unwritten); // an output vector that is not a whole number of streams
    try expectError(error.StreamCountInvalid, combine(&part, &residual, &block, &inject, 0));
    // An output of no elements: no stream to write.
    try expectError(error.StreamShapeInvalid, combine(out[0..0], &residual, &block, &inject, 2));
    // Three elements over two streams is not a whole number of streams, whatever `block` is.
    try expectError(error.StreamShapeInvalid, combine(&part, &residual, &block, &inject, 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
    for (part) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}
