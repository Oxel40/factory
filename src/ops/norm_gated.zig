//! The gated RMSNorm the DeltaNet layer applies to its attention output: `build_norm_gated`
//! (`src/models/qwen4exp.cpp:476-485`), the norm the model writes as
//! `self.norm(core_attn_out, z)` -- an RMSNorm with a weight row, multiplied element by element by
//! the `sigmoid` of a gate tensor of the same shape. The one numerical difference the graph's own
//! comment names between this layer and the next model's version of the same step is that the gate
//! here is a `sigmoid` and not a `silu` (`:481`).
//!
//! The arithmetic is the graph's, operation for operation. The norm is the unfused
//! `ggml_rms_norm` of `build_norm` (`src/llama-graph.cpp:1591`): f32 squares summed in
//! `ggml_float` -- `double`, `ggml/src/ggml-cpu/vec.h:15` -- at
//! `sum += (ggml_float)(x[i00] * x[i00]);` (`ggml/src/ggml-cpu/ops.cpp:3960`), the mean narrowed
//! once (`:3963`), the scale `1.0f/sqrtf(mean + eps)` (`:3964`) with the model's unscaled
//! `f_norm_rms_eps` -- `build_norm` passes it straight through, so this norm's epsilon is not
//! divided by the row length, unlike `src/ops/l2_norm.zig`. The weight multiply follows the norm
//! (`src/llama-graph.cpp:1605`) in the order `x[i] * scale * w[i00]` that the fused form of the
//! same two steps writes at `ggml/src/ggml-cpu/ops.cpp:3978`, and the gate multiply comes last, as
//! the `ggml_mul(normalized, gated)` of `src/models/qwen4exp.cpp:485`. The gate itself is
//! `1.f/(1.f + expf(-x))` -- `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`, the same
//! expression as `op_sigmoid` (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`) of the unary template that
//! `ggml_sigmoid` reaches (:266): this op has no vectorized sigmoid branch, so the scalar form is
//! the recorded one. `@exp` stands in for `expf` here as it does in `src/ops/hyper.zig`; the two
//! disagree on a fraction of f32 inputs, and nothing here is bit-exact with a recorded golden,
//! because the goldens of `tests/golden/ops/` record no gated norm.

const std = @import("std");
const assert = std.debug.assert;

/// `x` normalized by its own root-mean-square, scaled element by element by `weight`, and gated by
/// the `sigmoid` of `gate`, all written to `out`: the last step of one DeltaNet attention output
/// row. Ported from `build_norm_gated` (`src/models/qwen4exp.cpp:476-485`), whose three nodes are
/// `build_norm(input, weights, nullptr, LLM_NORM_RMS, layer)` at :482, `ggml_sigmoid(gate)` at :483
/// and `ggml_mul(normalized, gated)` at :485; the call that reaches it is `output` with the
/// `ssm_norm` row and `z_2d` at `src/models/qwen4exp.cpp:975`.
///
/// One call is one row: the RMSNorm reduces over ne[0] alone, so `x`, `weight` and `gate` each hold
/// the same `x.len` elements of one row and the caller applies this to each head's `ssm_d_state`
/// elements in turn. `weight` is one row of the `[head_v_dim * num_v_heads, 1]` `ssm_norm` tensor,
/// broadcast the way ggml broadcasts it over the row; `gate` is the matching slice of `z`, the
/// projection the graph kept for exactly this purpose.
///
/// `epsilon` is the model's `qwen4exp.attention.layer_norm_rms_epsilon`, unscaled by the row
/// length here: `build_norm` passes `hparams.f_norm_rms_eps` to `ggml_rms_norm` as the model has
/// it. The lengths are asserted, as `rms_norm` asserts its own: they are the tensor shapes the
/// caller read out of the file, and `x.len` forms the mean's divisor, so an empty row is a
/// programmer's error.
pub fn norm_gated(
    out: []f32,
    x: []const f32,
    weight: []const f32,
    gate: []const f32,
    epsilon: f32,
) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // one weight per input element, from the same row of the norm row
    assert(gate.len == x.len); // and one gate value per input element, from the same index of `z`
    assert(x.len > 0); // the mean has no divisor, and its sum over an empty row is 0
    assert(epsilon > 0.0); // ggml's `eps >= 0.0f` (ops.cpp:3949) tightened: an epsilon of 0 leaves
    // an all-zero row's scale at 1/sqrt(0) = inf, and its values at 0 * inf, a NaN
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the product is f32 (ops.cpp:3960)
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len))); // :3963
    const scale: f32 = 1.0 / @sqrt(mean + epsilon); // :3964, over the epsilon as the model has it
    assert(scale > 0.0); // ggml's postcondition, ops.cpp:3967: a zero scale means an inf upstream

    for (x, weight, gate, 0..) |value, weight_value, gate_value, index| {
        const normalized: f32 = (value * scale) * weight_value; // ops.cpp:3978, norm then weight
        out[index] = normalized * sigmoid(gate_value); // :483 and :485: sigmoid, then the multiply
    }
}

/// `sigmoid(x)`, the gate of `build_norm_gated`: `1.f/(1.f + expf(-x))` of `op_sigmoid`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, applied to a whole tensor by the unary template at
/// :266 and spelled the same in `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`). A large
/// negative `x` takes `@exp(-x)` to `inf` and the gate to `+0`, so the element it scales closes to
/// zero rather than to a NaN; a large positive one takes `@exp(-x)` to `0` and the gate to exactly
/// `1.0`, so the element is kept whole. Neither end needs a guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gated norm of the fixtures below writes: every one of their inputs is finite and the op
/// only adds, multiplies, exponentiates and divides, so a float whose bits are all ones, a quiet
/// NaN, marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, which `build_norm`
/// (`src/llama-graph.cpp:1591`) hands to `ggml_rms_norm` unchanged. Units: none.
const epsilon_model: f32 = 1.0e-6;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a gate of zero halves the normalized row" {
    // The row 3, 4 has mean (9 + 16)/2 = 12.5, so the scale is 1/sqrt(12.5 + 1e-6) = 0.28284270 and
    // a weight row of ones leaves the normed row 0.84852809, 1.13137078; the sigmoid of a gate of 0
    // is exactly 0.5, so each answer is half of its normed value. With an epsilon of 0 the same
    // chain of multiplies answers 0x3ED9_3924 and 0x3F10_D0C3, one ulp higher: the epsilon inside
    // the mean is visible in the pinned bits.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ 1, 1 };
    const gate: [2]f32 = .{ 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    const expected = [_]u32{ 0x3ED9_3923, 0x3F10_D0C2 }; // 0.42426404 and 0.56568540
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // A gate taken as an addend rather than a factor answers 1.34852810 (0x3FAC_9C92) for the first
    // element, and a `silu` gate -- the activation `src/ops/hyper.zig` applies -- answers 0.0 for
    // both, because silu(0) is 0 * 0.5. The half that is pinned here is what the graph's
    // `ggml_mul(normalized, gated)` of :485 writes.
}

test "the gate closes one end to zero and keeps the other whole" {
    // A gate of -1000 has a sigmoid of exactly +0 in f32 -- its `exp(1000)` overflows to an
    // infinity, and 1/(1 + inf) is +0 -- and a gate of 1000 has a sigmoid of exactly 1.0, so the
    // two elements answer a zero and the untouched normed value 4/sqrt(12.5 + 1e-6) = 1.13137078.
    // The weight of -1 on the first element decides the sign of that zero: the graph's order
    // multiplies the normed value -0.84852809 by the gate's +0, which is negative zero, so the
    // sign bit is the pin on the order of the two multiplies.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ -1, 1 };
    const gate: [2]f32 = .{ -1000, 1000 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[0]))); // -0.0, a closed gate
    try expectEqual(@as(u32, 0x3F90_D0C2), @as(u32, @bitCast(out[1]))); // 1.13137078, an open one
}

test "a row of zeros stays zero and never becomes a NaN" {
    // The mean of a zero row is 0 and the model's epsilon of 1e-6 leaves the scale at
    // 1/sqrt(1e-6) = 999.99994, finite, so every output is 0 * 999.99994 * w * sigmoid(g) for what-
    // ever the weight and the gate hold: a positive zero at both ends. An epsilon of 0 would put an
    // infinity in that scale and turn every output into a NaN, the case ggml refuses with its own
    // `assert(scale > 0.0f)` (`ggml/src/ggml-cpu/ops.cpp:3967`) and this function refuses earlier
    // with `epsilon > 0.0`.
    const x: [2]f32 = .{ 0, 0 };
    const weight: [2]f32 = .{ 2, 3 };
    const gate: [2]f32 = .{ 0, 20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
}

test "the weight pairs with the gate at the same index" {
    // The row 2, 2 has mean 4, so the scale is 1/sqrt(4 + 1e-6) = 0.49999994 and the normed row is
    // 0.99999988, 0.99999988. sigmoid(20) is exactly 1.0 in f32, so the first element answers
    // 2.99999952 -- two ulps below the exact 3, the cost of the epsilon inside the mean -- and
    // sigmoid(-20) is 2.0611537e-09, so the second answers 5 * 2.0611537e-09 = 1.0305768e-08.
    // Reading `weight` as the gate and `gate` as the weight answers 19.0514812 (0x4198_696F) and
    // -19.86614227 (0xC19E_EDDC) instead.
    const x: [2]f32 = .{ 2, 2 };
    const weight: [2]f32 = .{ 3, 5 };
    const gate: [2]f32 = .{ 20, -20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x403F_FFFE), @as(u32, @bitCast(out[0]))); // 2.99999952
    try expectEqual(@as(u32, 0x3231_0D3F), @as(u32, @bitCast(out[1]))); // 1.0305768e-08
    // The gate multiplies last: the same three factors with the gate taken before the weight answer
    // 0x3231_0D3E for the second element, one ulp away from the pinned pattern.
}

test "this norm's epsilon is not divided by the row length" {
    // The row of four ones has mean 1, so with an epsilon of 1 the scale is 1/sqrt(1 + 1) =
    // 0.70710678: `build_norm` (`src/llama-graph.cpp:1591`) passes `f_norm_rms_eps` to ggml as the
    // model has it. `build_gdn_l2_norm` divides its epsilon by the row length first
    // (`src/models/models.h:17`), and that placement puts a scale of 1/sqrt(1 + 0.25) = 0.89442719
    // (0x3F64_F92E) on this row and this epsilon; `src/ops/l2_norm.zig` pins that scale halved by
    // its row scale, 0x3EE4_F92E. A gate
    // of 20 is a sigmoid of exactly 1.0, so the gate cannot hide where the epsilon sits.
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    const weight: [4]f32 = .{ 1, 1, 1, 1 };
    const gate: [4]f32 = .{ 20, 20, 20, 20 };
    var out: [4]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, 1.0);
    for (out) |value| try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(value)));
    try expect(@as(u32, @bitCast(out[3])) != 0x3F64_F92E); // the other file's epsilon placement
}
