//! The L2 norm of the q and k vectors of the DeltaNet recurrent path: `build_gdn_l2_norm`, the one
//! expression `src/models/models.h:14-18` puts around `ggml_rms_norm`, and the reason the pair is
//! divided by its Euclidean length rather than by its root-mean-square. The norm rescales a row to
//! unit root-mean-square; the row scale `1/sqrt(n)` takes that to unit L2 length, and the epsilon
//! crosses into the norm divided by that same `n`, which is where the graph puts it.
//!
//! The arithmetic is the graph's, operation for operation. The squares are f32 products summed in
//! `ggml_float` -- `double`, `ggml/src/ggml-cpu/vec.h:15` -- exactly as
//! `ggml_compute_forward_rms_norm_f32` keeps them: `sum += (ggml_float)(x[i00] * x[i00]);` at
//! `ggml/src/ggml-cpu/ops.cpp:3960`, in the function :3924 that the `ggml_rms_norm` of models.h:17
//! reaches. The mean narrows that sum to f32 once (`:3963`); the scale is `1.0f/sqrtf(mean + eps)`
//! (`:3964`), with `eps` here the `eps/n` of models.h:17; and the row's value is the norm's
//! `(x[i] * scale)` multiplied by `1.0f/sqrtf(n)` (models.h:17), because `ggml_scale` writes
//! `y[i] = x[i]*v` (`ggml_vec_scale_f32` of `ggml/src/ggml-cpu/vec.h:703`). The two scales
//! therefore multiply in that order and are never fused into one product: the `ggml_scale` of
//! models.h:17 takes the norm's tensor, with its scale already applied to every element, as its
//! operand.

const std = @import("std");
const assert = std.debug.assert;

/// `x` rescaled to unit Euclidean length, written to `out`: one head's q or k vector as the
/// recurrent step reads it. Ported from `build_gdn_l2_norm` (`src/models/models.h:14-18`), whose
/// body is `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))` at :17, with
/// `const float n = x->ne[0]` at :15 -- the row's element count. The calls that reach it for this
/// model are `q_conv` and `k_conv` at `src/models/qwen4exp.cpp:956-957`, whose ne[0] is one key
/// head's `ssm_d_state` elements.
///
/// One call is one row: `ggml_rms_norm` reduces over ne[0] alone, so a head's vector is normalized
/// on its own length and `n` is that vector's length, `x.len` here. A caller holding a whole q or k
/// tensor applies this to each head's vector in turn, which is what the graph does to a tensor
/// whose ne[0] is the head width.
///
/// `epsilon` is the model's `qwen4exp.attention.layer_norm_rms_epsilon` (`1e-06`), the `eps_norm`
/// of `src/models/qwen4exp.cpp:954`; this area sits below `model`, so the metadata field that holds
/// it is the caller's to read. It is divided by the row length here, at models.h:17, before it
/// reaches the norm -- over a 128-element head the model's epsilon is `7.8125e-09` inside the mean.
/// The lengths are asserted, as `rms_norm` asserts its own: they are the tensor shapes the caller
/// read out of the file, and `x.len` is the divisor of both the epsilon and the mean, so an empty
/// row is a programmer's error and not an input.
pub fn l2_norm(out: []f32, x: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(x.len > 0); // n divides the epsilon and forms the mean: an empty row has neither
    assert(epsilon > 0.0); // ggml's `eps >= 0.0f` (ops.cpp:3949) tightened: an epsilon of 0 leaves
    // an all-zero row's scale at 1/sqrt(0) = inf, and its values at 0 * inf, a NaN
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    const n: f32 = @floatFromInt(x.len); // `const float n = x->ne[0];`, models.h:15
    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the product is f32 (ops.cpp:3960)
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len))); // :3963
    const scale: f32 = 1.0 / @sqrt(mean + epsilon / n); // :3964 over the `eps/n` of models.h:17
    assert(scale > 0.0); // ggml's postcondition, ops.cpp:3967: a zero scale means an inf upstream
    const row_scale: f32 = 1.0 / @sqrt(n); // `1.0f/sqrtf(n)`, models.h:17
    assert(row_scale <= 1.0); // n is 1 or more, so the row scale never grows a value

    for (x, 0..) |value, index| {
        out[index] = (value * scale) * row_scale; // the norm's scale first, then ggml_scale's
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no call of `l2_norm` writes for the fixtures below: every one of their inputs is finite and
/// the op only adds, multiplies and divides, so a float whose bits are all ones, a quiet NaN, marks
/// an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`: the `eps_norm` of
/// `src/models/qwen4exp.cpp:954`, the value the two recorded calls of :956-957 pass. Units: none.
const epsilon_model: f32 = 1.0e-6;
/// An epsilon large enough that dividing it by the row length moves an answer: the model's `1e-06`
/// lies far below the f32 ulp of any mean below, so on its own it cannot show where the epsilon
/// sits. Units: none.
const epsilon_large: f32 = 1.0;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a row of 3 and 4 becomes 3/5 and 4/5" {
    // The row's Euclidean length is sqrt(9 + 16) = 5, so a row scaled to unit L2 length answers
    // 3/5 = 0.6 and 4/5 = 0.8, each one ulp below its hand value from the epsilon of 1e-6/2 inside
    // the norm's mean of 12.5.
    const x: [2]f32 = .{ 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3F19_9999, 0x3F4C_CCCC }; // 0.59999996 and 0.79999995
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // The RMS norm of `src/ops/rms_norm.zig` answers 0x3F59_3923 and 0x3F90_D0C2 for the same row,
    // 0.8485281 and 1.1313708: the second above 1.0. The row scale `1/sqrt(2)` is what separates
    // this op from that one, and no output here reaches it.
    try expect(out[1] < 1.0);
}

test "a row of four is normalized on the length of four" {
    // sum of squares 1 + 4 + 9 + 16 = 30, so the row's L2 length is sqrt(30) = 5.477226 and each
    // answer is x/5.477226: 0.18257418, 0.36514836, 0.54772256, 0.73029672. The mean here is
    // 30/4 = 7.5, so this row also separates the mean's divisor from the row length: dividing the
    // sum by 4 and scaling by 1/sqrt(4) is the same arithmetic as dividing by 30 once.
    const x: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E3A_F4BA, 0x3EBA_F4BA, 0x3F0C_378C, 0x3F3A_F4BA };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // Dividing that sum by a count of 5 while the epsilon and the row scale keep 4 leaves a mean
    // of 6.0 (0x40C0_0000), a scale of 0.40824828 (0x3ED1_05EB) and a last element of 0.81649655
    // (0x3F51_05EB), not the pinned 0.73029673 (0x3F3A_F4BA).
    try expect(out[3] > 0.73 and out[3] < 0.731);
}

test "each element takes the norm's scale before the row scale" {
    // The two multiplies in the order the header gives them, never one fused scale. The row's
    // squares sum to 4 + 9 + 36 = 49, so the mean is 49/3 = 16.333334 (0x4182_AAAB), the norm's
    // scale 1/sqrt(mean + eps/3) answers 0.24743582 (0x3E7D_5FD1), and the row scale 1/sqrt(3)
    // answers 0.57735026 (0x3F13_CD3A). The pins below are what `(value * scale) * row_scale`
    // writes; `(value * row_scale) * scale` and one fused scale `value * (scale * row_scale)`
    // agree with each other and write one ulp below on the second and third elements, answering
    // 0x3E92_4924, 0x3EDB_6DB6 and 0x3F5B_6DB6.
    const x: [3]f32 = .{ 2, 3, 6 };
    var out: [3]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E92_4924, 0x3EDB_6DB7, 0x3F5B_6DB7 };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
}

test "the epsilon is divided by the row length before it reaches the norm" {
    // The mean of four ones is 1, so the model's step of `eps/n` with n = 4 puts 0.25 inside the
    // square root: scale 1/sqrt(1.25) = 0.8944272, row scale 1/sqrt(4) = 0.5, answer 0.4472136 --
    // 1/sqrt(5). An epsilon taken as the model has it, undivided, would answer 1/sqrt(2) * 0.5 =
    // 0.3535534 (0x3EB5_04F3), and one multiplied by n instead would answer 1/sqrt(1 + 4) * 0.5 =
    // 0.2236068 (0x3E64_F92E); neither is the pinned 0x3EE4_F92E.
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(out[0])));
    for (out[1..]) |value| try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(value)));
    // A row of four equal elements has to answer four equal values: the fixture is symmetric, and
    // an output that is not is a bug the pins above would otherwise hide with the first element.
    try expect(out[0] == out[3]);
}

test "a row whose L2 norm is 0 answers zeros" {
    // The mean of four zeros is 0 and the epsilon of 1 divided by n = 4 leaves 0.25 inside the
    // square root, so the scale is 1/sqrt(0.25) = 2.0, finite: every output is 0 * 2 * 0.5, a
    // positive zero, not a NaN. With an epsilon of 0 the same row reaches ggml's own
    // `assert(scale > 0.0f)` of ops.cpp:3967 on a scale of 1/sqrt(0) = inf, which is why this file
    // refuses an epsilon of 0 outright.
    const x: [4]f32 = .{ 0, 0, 0, 0 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    try expect(out[0] == 0.0); // +0 and not -0: the sign of the zero is what the pins above read
}

test "a negative row keeps its sign and the same length" {
    // -3 and 4 have the same Euclidean length of 5 as the first fixture, so the two answers are
    // -0.6 and 0.8: the row's sign is the element's, never the row's.
    const x: [2]f32 = .{ -3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0xBF19_9999), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x3F4C_CCCC), @as(u32, @bitCast(out[1])));
    try expect(out[0] < 0.0 and out[1] > 0.0); // the sign of each element survives its own scale
}

test "a one-element row is normalized on its own magnitude" {
    // n = 1 is the shortest row the op allows and the only one whose row scale is exactly 1.0: the
    // mean is 49, `eps/1` is 1e-6, and 7/sqrt(49.000001) rounds to exactly 1.0 -- the row's L2
    // length is its own magnitude, so normalizing it cannot move it. The negative element answers
    // exactly -1.0 for the same reason.
    const x: [1]f32 = .{7};
    var out: [1]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    const y: [1]f32 = .{-7};
    var out_y: [1]f32 = @splat(unwritten);
    l2_norm(&out_y, &y, epsilon_model);
    try expectEqual(@as(u32, 0xBF80_0000), @as(u32, @bitCast(out_y[0])));
    try expect(out[0] == -out_y[0]); // the two rows differ only in sign, so their answers do too
}
