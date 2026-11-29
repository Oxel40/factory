//! The gated RMSNorm the DeltaNet layer applies to its attention output: build_norm_gated of
//! src/models/qwen4exp.cpp, the norm the model writes as `self.norm(core_attn_out, z)` -- an
//! RMSNorm with a weight row, multiplied element by element by the `sigmoid` of a gate tensor of
//! the same shape. The gate is a `sigmoid` and not a `silu`: that is the one numerical difference
//! the reference's own comment names between this layer and the next model's version of the step.
//! Its gate's `exp` is the `expf` of `src/ops/exp.zig`, the one ggml_vec_sigmoid_f32 of
//! ggml-cpu/vec.h calls; the goldens of `tests/golden/ops/` record no gated norm.

const std = @import("std");
const expf = @import("exp.zig").expf;
const assert = std.debug.assert;

/// `x` normalized by its own root-mean-square, scaled element by element by `weight`, and gated
/// by the `sigmoid` of `gate`, all written to `out`: the last step of one DeltaNet attention
/// output row. Ported from build_norm_gated of src/models/qwen4exp.cpp -- build_norm with
/// `LLM_NORM_RMS`, then `ggml_sigmoid(gate)`, then `ggml_mul(normalized, gated)` -- over the
/// arithmetic of ggml_compute_forward_rms_norm_f32 of ggml-cpu/ops.cpp.
///
/// One call is one row: the norm reduces over ne[0] alone, so `x`, `weight` and `gate` each hold
/// the same `x.len` elements of one row. `weight` is one row of the `ssm_norm` tensor, broadcast
/// the way ggml broadcasts it; `gate` is the matching slice of `z`. `epsilon` is the model's
/// `layer_norm_rms_epsilon`, unscaled by the row length, unlike `src/ops/l2_norm.zig`.
pub fn norm_gated(
    out: []f32,
    x: []const f32,
    weight: []const f32,
    gate: []const f32,
    epsilon: f32,
) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // one weight per input element, from the norm's own row
    assert(gate.len == x.len); // and one gate value per input element, from the same index of `z`
    assert(x.len > 0); // the mean has no divisor, and its sum over an empty row is 0
    assert(epsilon > 0.0); // an epsilon of 0 leaves an all-zero row's scale at 1/sqrt(0) = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the f32 product, then widened
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len))); // one narrowing
    const scale: f32 = 1.0 / @sqrt(mean + epsilon); // over the epsilon as the model has it
    assert(scale > 0.0); // a zero scale means an infinity upstream

    for (x, weight, gate, 0..) |value, weight_value, gate_value, index| {
        const normalized: f32 = (value * scale) * weight_value; // norm first, then weight
        out[index] = normalized * sigmoid(gate_value); // the gate multiplies last
    }
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of op_sigmoid of ggml-cpu/unary-ops.cpp, spelled the same
/// in ggml_vec_sigmoid_f32 of ggml-cpu/vec.h. A large negative `x` takes `expf(-x)` to `inf` and
/// the gate to `+0`, so the element it scales closes to zero rather than to a NaN; a large
/// positive one takes `expf(-x)` to `0` and the gate to exactly `1.0`. Neither end needs a guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + expf(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gated norm of the fixtures below writes: their inputs are all finite and the op only
/// adds, multiplies, exponentiates and divides, so a quiet NaN marks an unwritten output slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, which build_norm hands to
/// `ggml_rms_norm` unchanged. Units: none.
const epsilon_model: f32 = 1.0e-6;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a gate of zero halves the normalized row" {
    // The row 3, 4 has mean 12.5, so the scale is 1/sqrt(12.5 + 1e-6) and a weight row of ones
    // leaves the normed row 0.84852809, 1.13137078; sigmoid(0) is 0.5, so each answer is half
    // of its normed value, and with an epsilon of 0 it is one ulp higher.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ 1, 1 };
    const gate: [2]f32 = .{ 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    const expected = [_]u32{ 0x3ED9_3923, 0x3F10_D0C2 }; // 0.42426404 and 0.56568540
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // A gate taken as an addend answers 1.34852810, and a `silu` gate answers 0 for both.
}

test "the gate closes one end to zero and keeps the other whole" {
    // sigmoid(-1000) is exactly +0 -- its `exp(1000)` overflows to an infinity -- and
    // sigmoid(1000) is exactly 1.0, so the two elements answer a zero and 4/sqrt(12.5 + 1e-6).
    // The weight of -1 sets the sign of that zero: the graph's order multiplies the normed
    // -0.84852809 by +0, so the sign bit pins the order of the two multiplies.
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
    // 1/sqrt(1e-6) = 999.99994, finite, so every output is a positive zero whatever the weight
    // and the gate hold. An epsilon of 0 would put an infinity in that scale and a NaN here.
    const x: [2]f32 = .{ 0, 0 };
    const weight: [2]f32 = .{ 2, 3 };
    const gate: [2]f32 = .{ 0, 20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
}

test "the weight pairs with the gate at the same index" {
    // The row 2, 2 has mean 4, so the scale is 1/sqrt(4 + 1e-6) and the normed row is
    // 0.99999988, 0.99999988. sigmoid(20) is exactly 1.0, and sigmoid(-20) is 2.0611537e-09.
    // Reading `weight` as the gate and `gate` as the weight answers 19.0514812 (0x4198_696F).
    const x: [2]f32 = .{ 2, 2 };
    const weight: [2]f32 = .{ 3, 5 };
    const gate: [2]f32 = .{ 20, -20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x403F_FFFE), @as(u32, @bitCast(out[0]))); // 2.99999952
    try expectEqual(@as(u32, 0x3231_0D3F), @as(u32, @bitCast(out[1]))); // 1.0305768e-08
    // The gate multiplies last: taking it before the weight answers 0x3231_0D3E, one ulp away.
}

test "this norm's epsilon is not divided by the row length" {
    // The row of four ones has mean 1, so with an epsilon of 1 the scale is 1/sqrt(1 + 1):
    // build_norm hands `f_norm_rms_eps` to ggml as the model has it. build_gdn_l2_norm of
    // src/models/models.h divides its epsilon by the row length first, and that placement puts
    // 0x3F64_F92E on this row. A gate of 20 is a sigmoid of exactly 1.0, so the gate cannot
    // hide where the epsilon sits.
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    const weight: [4]f32 = .{ 1, 1, 1, 1 };
    const gate: [4]f32 = .{ 20, 20, 20, 20 };
    var out: [4]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, 1.0);
    for (out) |value| try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(value)));
    try expect(@as(u32, @bitCast(out[3])) != 0x3F64_F92E); // the other file's epsilon placement
}

test "the gate's exponential is the reference's expf, not the compiler's" {
    // The expected pattern is what the reference expression gives this input with this host's
    // `libm` `expf` at run time. Zig's `@exp` on `f32` is compiler-rt's port of musl's older
    // `expf`, a different algorithm: put back here it answers 0x3F00_0055.
    const x: f32 = @bitCast(@as(u32, 0x37A8_C017));
    try expectEqual(@as(u32, 0x3F00_0054), @as(u32, @bitCast(sigmoid(x))));
}
