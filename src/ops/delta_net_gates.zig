//! The two gates of the DeltaNet recurrent step: `beta`, the write strength, and the decay gate
//! `g` the step multiplies its state by. Both are built in build_layer_attn_linear of
//! src/models/qwen4exp.cpp, as separate nodes, and the arithmetic here is the graph's operation
//! for operation: op_add of ggml-cpu/binary-ops.cpp, op_softplus of ggml-cpu/unary-ops.cpp, and
//! op_mul with `ssm_a` as its second operand. The `expf` of the logarithm branch is the one
//! `op_softplus` calls, the gate's is the one `ggml_vec_sigmoid_f32` of ggml-cpu/vec.h calls,
//! and both come from `src/ops/exp.zig`; `@log` stands in for `logf`, which disagrees with it on
//! a fraction of f32 inputs, and no golden of this layer records a gate.

const std = @import("std");
const expf = @import("exp.zig").expf;
const assert = std.debug.assert;

/// The softplus switch of the reference: at and above this value of `x`, `log(1 + exp(x))` cannot
/// be told apart from `x` in `f32`, and above about `88.7` its `exp` overflows to `inf`. Units:
/// none. Naming it keeps the guard and the test that crosses it on the same number.
const softplus_linear_min: f32 = 20.0;

/// The decay gate `g` of the recurrent step, written to `out`: one value per value head, in the
/// order the step reads them (`src/ops/delta_net.zig`). Ported from the three nodes that build it
/// in build_layer_attn_linear of src/models/qwen4exp.cpp: `ggml_add(alpha, ssm_dt)`,
/// `ggml_softplus(alpha_biased)` and `ggml_mul(alpha_softplus, ssm_a)`. The reference's comment
/// on that last node, `// -A_log.exp() * softplus`, is what says `a` holds `-A_log.exp()` and so
/// is negative for every head -- with the softplus never below `0`, the gate is never above `0`.
///
/// One call covers the whole gate tensor: `alpha`, `dt_bias` and `a` each hold the same
/// `alpha.len` elements, and repeating the per-head values over a head is the caller's.
pub fn decay_gate(out: []f32, alpha: []const f32, dt_bias: []const f32, a: []const f32) void {
    assert(out.len == alpha.len); // one gate value per projection value
    assert(dt_bias.len == alpha.len); // one bias per projection value (the broadcast, laid out)
    assert(a.len == alpha.len); // one decay factor per projection value, for the same reason
    assert(alpha.len > 0); // an empty tensor leaves the step with no decay factor to read
    for (alpha, dt_bias, a, 0..) |alpha_value, bias_value, factor, index| {
        out[index] = softplus(alpha_value + bias_value) * factor; // add, softplus, multiply
    }
}

/// The write strength `beta` of the recurrent step, written to `out`: one value per head, in
/// the order the step reads them. Ported from `ggml_sigmoid(beta)` of build_layer_attn_linear of
/// src/models/qwen4exp.cpp. The result lies in `[0, 1]`: a large negative input takes `expf(-x)`
/// to `inf` and the gate to `+0`, a large positive one to exactly `1.0`.
pub fn beta_gate(out: []f32, beta: []const f32) void {
    assert(out.len == beta.len); // one gate value per projection value, no more and no fewer
    assert(beta.len > 0); // an empty tensor has no value for the step's beta operand
    for (beta, 0..) |value, index| out[index] = sigmoid(value); // one gate per value
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of op_sigmoid of ggml-cpu/unary-ops.cpp, spelled the same
/// in ggml_vec_sigmoid_f32 of ggml-cpu/vec.h. Sigmoid, not `silu`: the `beta` of the graph goes
/// through `ggml_sigmoid` and nothing else.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + expf(-x));
}

/// `softplus(x)`: `(x > 20.0f) ? x : logf(1.0f + expf(x))` of op_softplus of
/// ggml-cpu/unary-ops.cpp. The guard is not a clamp: below `softplus_linear_min` the logarithm is
/// the value the graph records, and above it the `exp` overflows `f32` at about `88.7`.
fn softplus(x: f32) f32 {
    if (x > softplus_linear_min) return x; // the guarded branch
    return @log(1.0 + expf(x)); // the logarithm branch
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gate of the fixtures below writes: their inputs are finite and the ops only add,
/// exponentiate, take a logarithm and multiply, so a quiet NaN marks an unwritten output slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const expectEqual = std.testing.expectEqual;

test "the bias is added to alpha before the softplus" {
    // The bias is inside the softplus: added after it, the first answer is 0xC12B_1722.
    const alpha: [2]f32 = .{ 0, -10 };
    const dt_bias: [2]f32 = .{ 10, 0 };
    const a: [2]f32 = .{ -1, 1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0xC120_0030), @as(u32, @bitCast(out[0]))); // -softplus(10)
    try expectEqual(@as(u32, 0x383E_7EE4), @as(u32, @bitCast(out[1]))); // softplus(-10)
}

test "a small biased alpha takes the logarithm branch" {
    // Under the guard the answer is the logarithm; on the guarded branch it would be the input.
    const alpha: [2]f32 = .{ 0, 0 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ 1, -1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x3F31_7218), @as(u32, @bitCast(out[0]))); // log 2
    try expectEqual(@as(u32, 0xBF31_7218), @as(u32, @bitCast(out[1]))); // -log 2
}

test "a large biased alpha keeps its size and never overflows" {
    // Without the guard the expression is log(1 + exp(100)), and `expf(100)` is already +inf.
    const alpha: [2]f32 = .{ 100, 100 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ -0.5, 1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0xC248_0000), @as(u32, @bitCast(out[0]))); // -50.0, no inf
    try expectEqual(@as(u32, 0x42C8_0000), @as(u32, @bitCast(out[1]))); // 100.0
}

test "a very negative biased alpha gates to an exact zero" {
    // `expf(-100)` is a denormal, so 1.0 plus it is exactly 1.0 and log(1.0) is a positive 0.
    const alpha: [2]f32 = .{ -100, -100 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ 2, -3 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0]))); // +0
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[1]))); // -0
}

test "the threshold at 20 and one below it both answer the value itself" {
    // The guard is strict, so 20 takes the logarithm branch; at 89 only the guard answers 89.
    const alpha: [4]f32 = .{ 19, 20, 88, 89 };
    const dt_bias: [4]f32 = .{ 0, 0, 0, 0 };
    const a: [4]f32 = .{ 1, 1, 1, 1 };
    var out: [4]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x4198_0000), @as(u32, @bitCast(out[0]))); // 19, logarithm branch
    try expectEqual(@as(u32, 0x41A0_0000), @as(u32, @bitCast(out[1]))); // 20, the threshold
    try expectEqual(@as(u32, 0x42B0_0000), @as(u32, @bitCast(out[2]))); // 88, both branches
    try expectEqual(@as(u32, 0x42B2_0000), @as(u32, @bitCast(out[3]))); // 89, guard only
}

test "beta is the sigmoid of the projection and nothing else" {
    // The saturating inputs answer exactly 1.0 and +0, so no gate leaves [0, 1].
    const beta: [4]f32 = .{ 0, -2, 1000, -1000 };
    var out: [4]f32 = @splat(unwritten);
    beta_gate(&out, &beta);
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[0]))); // one half
    try expectEqual(@as(u32, 0x3DF4_20A9), @as(u32, @bitCast(out[1]))); // sigmoid(-2)
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[2]))); // open, exactly 1.0
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[3]))); // closed, +0
}

test "the beta gate's exponential is the reference's expf, not the compiler's" {
    // The expected pattern is what the reference expression gives this input with this host's
    // `libm` `expf` at run time. Zig's `@exp` on `f32` is compiler-rt's port of musl's older
    // `expf`, a different algorithm: put back here it answers 0x3F00_0055.
    const x: f32 = @bitCast(@as(u32, 0x37A8_C017));
    try expectEqual(@as(u32, 0x3F00_0054), @as(u32, @bitCast(sigmoid(x))));
}

test "the softplus logarithm branch takes the reference's expf" {
    // `logf(1.0f + expf(x))` of op_softplus of ggml-cpu/unary-ops.cpp, this host's `libm` at
    // run time, answers this pattern; the exponential under the logarithm is what is pinned:
    // Zig's `@exp` on `f32` put there answers 0x3F31_724E.
    const x: f32 = @bitCast(@as(u32, 0x36D9_FFE0));
    try expectEqual(@as(u32, 0x3F31_7250), @as(u32, @bitCast(softplus(x))));
}
