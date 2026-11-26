//! RMSNorm: one input vector rescaled to unit root-mean-square and then multiplied element by
//! element by a weight vector, the first reference op of the forward pass. The arithmetic is
//! ggml's value for value, so the op agrees with `tests/golden/ops/rms_norm.bin` bit for bit
//! rather than within a tolerance: the sum of squares runs through the same wider accumulator
//! ggml uses, the scale is formed the same way, and each output element multiplies in the same
//! order. The epsilon arrives as an argument: this area sits below `model`, so the metadata field
//! that holds the model's epsilon is its caller's to read.

const std = @import("std");
const assert = std.debug.assert;

/// `x` normalized to unit root-mean-square and scaled element by element by `weight`, written to
/// `out`: one row of the op a transformer block applies to its activations. Ported from
/// `ggml_compute_forward_rms_norm_f32` of `ggml-cpu/ops.cpp:3924`, the ggml these goldens were
/// built from (`tests/golden/gen/run.sh:24` names the checkout): the sum of squares accumulates
/// in `ggml_float`, which `ggml-cpu/vec.h:15` defines as `double`, each square being f32 alone
/// before it is added (`sum += (ggml_float)(x[i00] * x[i00]);` at ops.cpp:3960); the mean is that
/// sum divided by the element count, rounded to f32 once (ops.cpp:3963); the scale is
/// `1.0f/sqrtf(mean + eps)` (ops.cpp:3964), and ggml asserts `scale > 0.0f` there too. The weight
/// multiply follows: ggml's fused form of the two steps writes
/// `y[i00] = x[i00] * scale * w[i00];` at ops.cpp:3978, and its unfused form scales the row and
/// then reaches `ggml_vec_mul_f32` of
/// `vec.h:127`, `z[i] = x[i]*y[i]`. Either way element `i` of the result is
/// `(x[i] * scale) * weight[i]`, the input times the scale first and that product times the
/// weight; swapping the two multiplies moves 919 of the 2 560 values of the golden case.
pub fn rms_norm(out: []f32, x: []const f32, weight: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // and every input element has a weight of its own
    assert(x.len > 0); // an empty row has no mean: its 0.0 sum over a count of 0.0 is NaN
    assert(epsilon > 0.0); // with a zero epsilon the scale of an all-zero row is 1/0 = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales a whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value);
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len)));
    const scale: f32 = 1.0 / @sqrt(mean + epsilon);
    assert(scale > 0.0); // ggml's own postcondition: a zero scale means an infinity came in

    for (x, weight, 0..) |value, weight_value, index| {
        out[index] = (value * scale) * weight_value;
    }
}

/// What no call of `rms_norm` writes for the fixtures below: every one of their inputs is finite
/// and the op only multiplies, adds and divides, so a float whose bits are all ones, a quiet NaN,
/// marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

test "a row of zeros normalizes to zeros and never to NaN" {
    const zeros = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const weights = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out: [4]f32 = @splat(unwritten);
    rms_norm(&out, &zeros, &weights, 1.0e-6);
    // The row's mean is 0, so the scale is 1/sqrt(0 + 1e-6) = 999.99994 and every output is
    // (0 * scale) * w, a positive zero. Take the epsilon out of that scale and the scale is
    // 1/sqrt(0) = inf, (0 * inf) is NaN, and all four assertions below fail.
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    }
}

test "one element: its own magnitude is the divisor" {
    var out: [1]f32 = @splat(unwritten);
    rms_norm(&out, &[_]f32{2.0}, &[_]f32{3.0}, 1.0e-6);
    // The sum of squares is 4, the mean is 4, the scale is 1/sqrt(4 + 1e-6) = 0.49999994 in f32,
    // and the output is (2 * scale) * 3 = 2.9999995, two f32 steps below 3.0 because the epsilon
    // keeps the row from being divided by its own magnitude exactly.
    try std.testing.expectEqual(@as(u32, 0x403f_fffe), @as(u32, @bitCast(out[0])));
}

test "a sum of squares past what f32 holds exactly keeps its mean" {
    const elements = 2_560; // the golden row's width, `hidden_size` of gen/ops.c:59
    const x: [elements]f32 = @splat(1000.0);
    const weight: [elements]f32 = @splat(1.0);
    var out: [elements]f32 = @splat(unwritten);
    rms_norm(&out, &x, &weight, 1.0e-6);
    // The row's true sum of squares is 2560 * 1 000 000 = 2 560 000 000, so its mean is exactly
    // 1 000 000, its scale 1/1000, and every element comes out exactly 1.0. An f32 accumulator
    // cannot hold every partial sum of this row: it ends at 2 559 905 000, a mean of 999 962.9,
    // and all 2560 elements at 1.0000186, bits 0x3f80_009c.
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(value)));
    }
}
