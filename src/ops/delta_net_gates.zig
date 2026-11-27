//! The two gates of the DeltaNet recurrent step: `beta`, the write strength, and the decay gate
//! `g` the step multiplies its state by. Both are built in `build_layer_attn_linear`
//! (`src/models/qwen4exp.cpp:861`), and both are separate operations here because the graph builds
//! them as separate nodes: `beta` is a projection read straight into the sigmoid at :884 and :888,
//! and the gate `g` is a projection with a bias, a softplus and one multiply (`:891-899`).
//!
//! The arithmetic is the graph's, operation for operation. `ggml_add` of two f32 tensors returns
//! `a + b` (`op_add` of `ggml/src/ggml-cpu/binary-ops.cpp:9-11`, entered for all-f32 tensors by
//! `ggml_compute_forward_add_non_quantized` at :140-142), the softplus is
//! `(x > 20.0f) ? x : logf(1.0f + expf(x))` (`op_softplus` of
//! `ggml/src/ggml-cpu/unary-ops.cpp:80-82`, applied to a whole tensor by
//! `ggml_compute_forward_softplus` at :305-306), and the gate's last `ggml_mul` returns `a * b`
//! (`op_mul` of binary-ops.cpp:17-19) with `ssm_a` as its second operand -- the 1-D tensor the
//! loader creates at `src/models/qwen4exp.cpp:234` with one value per value head, which ggml
//! broadcasts over that head's tokens. `@exp` and `@log` stand in for
//! `expf` and `logf` here as they do in `src/ops/hyper.zig` and `src/ops/rope.zig`; the two
//! disagree on a fraction of f32 inputs, and nothing here is bit-exact with a recorded golden,
//! because the goldens of `tests/golden/ops/` record no gate of this layer.

const std = @import("std");
const assert = std.debug.assert;

/// The softplus switch of the reference: at and above this value of `x`, `log(1 + exp(x))` cannot
/// be told apart from `x` in `f32`, and above about `88.7` its `exp` overflows to `inf`. Naming it
/// keeps the guard and the test that crosses it reading the same number. Units: none.
const softplus_linear_min: f32 = 20.0;

/// The decay gate `g` of the recurrent step, written to `out`: one value per value head, in the
/// order the step reads them (`src/ops/delta_net.zig`). Ported from the three nodes that build it:
/// `ggml_add(alpha, ssm_dt)` at `src/models/qwen4exp.cpp:895`, `ggml_softplus(alpha_biased)` at
/// :896, and `ggml_mul(alpha_softplus, ssm_a)` at :899 -- the comment of that line reads
/// `// -A_log.exp() * softplus`. `ssm_dt` and `ssm_a` are the two tensors the loader creates with
/// one value per value head at :233-234, and that comment is what says `ssm_a` holds
/// `-A_log.exp()`, so `a` is negative for every head.
///
/// One call covers the whole gate tensor, not one row: `alpha`, `dt_bias` and `a` each hold the
/// same `alpha.len` elements, and the bias and the factor are those per-head values repeated over
/// the elements of their head. The repetition is the caller's to lay out, which is why `a` arrives
/// as a slice of one value per element rather than as one value: the graph multiplies by a 1-D
/// tensor whose head's elements it does not delimit either.
///
/// `a`'s sign is the decay the step wants: with `a` negative and the softplus never below `0`, the
/// gate is never above `0`, so `exp(g)` of the step stays at or below `1`. That is arithmetic the
/// caller's fixture can break and this function does not guard: it ports the three nodes.
pub fn decay_gate(out: []f32, alpha: []const f32, dt_bias: []const f32, a: []const f32) void {
    assert(out.len == alpha.len); // one gate value per projection value
    assert(dt_bias.len == alpha.len); // one bias per projection value (the broadcast, laid out)
    assert(a.len == alpha.len); // one decay factor per projection value, for the same reason
    assert(alpha.len > 0); // an empty tensor leaves the step with no decay factor to read
    for (alpha, dt_bias, a, 0..) |alpha_value, bias_value, factor, index| {
        out[index] = softplus(alpha_value + bias_value) * factor; // :895, :896, :899 in that order
    }
}

/// The write strength `beta` of the recurrent step, written to `out`: one value per value head, in
/// the order the step reads them. Ported from `ggml_sigmoid(beta)` at
/// `src/models/qwen4exp.cpp:888`, the node right after the projection and reshape of :884-885, so
/// the projection reaches the step through no other operation. The result lies in `[0, 1]`: a large
/// negative input
/// takes `@exp(-x)` to `inf` and the gate to `+0`, a large positive one takes `@exp(-x)` to `0` and
/// the gate to exactly `1.0`.
pub fn beta_gate(out: []f32, beta: []const f32) void {
    assert(out.len == beta.len); // one gate value per projection value, no more and no fewer
    assert(beta.len > 0); // an empty tensor has no value for the step's beta operand
    for (beta, 0..) |value, index| out[index] = sigmoid(value); // unary-ops.cpp:266 over :31-33
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of `op_sigmoid` (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`,
/// applied to a whole tensor by the unary template at :266 and spelled the same in
/// `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`), the same expression the gated norm of
/// this layer applies (`src/ops/norm_gated.zig`). Sigmoid, not `silu`: the `beta` of the graph
/// goes through `ggml_sigmoid` and nothing else (`:888`), and `src/ops/hyper.zig` records the two
/// as reached by different code.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// `softplus(x)`: `(x > 20.0f) ? x : logf(1.0f + expf(x))` of `op_softplus`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:80-82`, reached for a whole tensor by
/// `ggml_compute_forward_softplus` at :305-306). The guard is not a clamp for speed: below
/// `softplus_linear_min` the logarithm is the value the graph records, and above it the `exp` of
/// the same expression overflows `f32` at about `88.7` and would turn a large gate into `inf`.
fn softplus(x: f32) f32 {
    if (x > softplus_linear_min) return x; // unary-ops.cpp:81
    return @log(1.0 + @exp(x)); // logf of the same line
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gate of the fixtures below writes: every one of their inputs is finite and the two ops
/// only add, exponentiate, take a logarithm and multiply, so a float whose bits are all ones, a
/// quiet NaN, marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const expectEqual = std.testing.expectEqual;

test "the bias is added to alpha before the softplus" {
    // alpha 0 with a bias of 10 reaches the softplus as 10, which lies on the logarithm branch:
    // log(1 + exp(10)) = 10.000046, and the factor -1 of `ssm_a` negates it. The second element
    // holds its whole value in the input -10, so its gate is softplus(-10) = 4.54177e-05. The
    // softplus applied to `alpha` alone, with the bias added after it, answers 0xC12B_1722 for the
    // first element: log(1 + exp(0)) = 0.6931472, plus 10, negated to -10.693148.
    const alpha: [2]f32 = .{ 0, -10 };
    const dt_bias: [2]f32 = .{ 10, 0 };
    const a: [2]f32 = .{ -1, 1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0xC120_0030), @as(u32, @bitCast(out[0]))); // -softplus(10)
    try expectEqual(@as(u32, 0x383E_7EE4), @as(u32, @bitCast(out[1]))); // softplus(-10)
}

test "a small biased alpha takes the logarithm branch" {
    // The sum 0 + 0 lies under `softplus_linear_min`, so the gate is log(1 + exp(0)) = log 2 =
    // 0.6931472; the second element multiplies that same value by -1 and negates it without
    // touching it otherwise. A softplus that answered its input on this branch instead would give
    // 0 * 1 and 0 * -1, the bit patterns the very negative fixture of a later test holds.
    const alpha: [2]f32 = .{ 0, 0 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ 1, -1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x3F31_7218), @as(u32, @bitCast(out[0]))); // log 2
    try expectEqual(@as(u32, 0xBF31_7218), @as(u32, @bitCast(out[1]))); // -log 2
}

test "a large biased alpha keeps its size and never overflows" {
    // 100 + 0 is past `softplus_linear_min`, so the guard returns the sum itself and the two
    // factors give -50.0 and 100.0 exactly. Without that guard the expression is log(1 +
    // exp(100)), and `@exp(100.0)` is already +inf (0x7F80_0000), so the logarithm branch answers
    // +inf and the product with -0.5 answers -inf (0xFF80_0000) for the first element.
    const alpha: [2]f32 = .{ 100, 100 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ -0.5, 1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0xC248_0000), @as(u32, @bitCast(out[0]))); // -50.0, no inf
    try expectEqual(@as(u32, 0x42C8_0000), @as(u32, @bitCast(out[1]))); // 100.0
}

test "a very negative biased alpha gates to an exact zero" {
    // `@exp(-100.0)` is 0x0000_001B, a denormal, so 1.0 plus it is exactly 1.0 and log(1.0) is a
    // positive zero: the decay gate closes completely. Times 2 that zero stays +0 and times -3 it
    // is -0, and the two sign bits say a zero came out of the logarithm rather than a NaN.
    const alpha: [2]f32 = .{ -100, -100 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ 2, -3 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0]))); // +0
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[1]))); // -0
}

test "the threshold at 20 and one below it both answer the value itself" {
    // 19 takes the logarithm branch and 20 the guarded one, and both answer their input exactly:
    // log(1 + exp(x)) rounds to x in f32 at 88 too (0x42B0_0000, the largest of these four inputs
    // the two branches share). At 89 only the guarded branch answers 89 -- `@exp(89.0)` overflows
    // f32, so the logarithm branch of the same expression answers +inf (0x7F80_0000).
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
    // sigmoid(0) is exactly one half and sigmoid(-2) is 0.11920292; the two saturating inputs
    // answer exactly 1.0 and +0, so no gate of the step is ever outside [0, 1]. A softplus in
    // place of the sigmoid would answer 0.6931472 (0x3F31_7218) for the first element and 1000.0
    // (0x447A_0000) for the third.
    const beta: [4]f32 = .{ 0, -2, 1000, -1000 };
    var out: [4]f32 = @splat(unwritten);
    beta_gate(&out, &beta);
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[0]))); // one half
    try expectEqual(@as(u32, 0x3DF4_20A9), @as(u32, @bitCast(out[1]))); // sigmoid(-2)
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[2]))); // open, exactly 1.0
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[3]))); // closed, +0
}
