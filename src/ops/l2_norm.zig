//! The L2 norm of the q and k vectors of the DeltaNet recurrent path: the pair is divided by its
//! Euclidean length rather than by its root-mean-square, as build_gdn_l2_norm of
//! src/models/models.h does it -- ggml_rms_norm, whose scale is applied element by element, then
//! a row scale of `1/sqrtf(n)` on the result, never one fused product.

const std = @import("std");
const assert = std.debug.assert;

/// `x` rescaled to unit Euclidean length, written to `out`: one head's q or k vector as the
/// recurrent step reads it. Ported from src/models/models.h, build_gdn_l2_norm, whose body is
/// `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))` with `n` the row's element
/// count. One call is one row: the norm reduces over the first dimension alone, so a caller
/// holding a whole q or k tensor applies this to each head's vector in turn.
///
/// `epsilon` is the model's `qwen4exp.attention.layer_norm_rms_epsilon`, divided by the row length
/// here before it reaches the norm; reading that field is the caller's, this area sits below it.
pub fn l2_norm(out: []f32, x: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(x.len > 0); // n divides the epsilon and forms the mean: an empty row has neither
    assert(epsilon > 0.0); // a zero epsilon scales an all-zero row by inf, giving NaN
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    const n: f32 = @floatFromInt(x.len);
    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the product is f32
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len)));
    const scale: f32 = 1.0 / @sqrt(mean + epsilon / n); // the epsilon enters divided by n
    assert(scale > 0.0); // a zero scale means an infinity came in
    const row_scale: f32 = 1.0 / @sqrt(n); // takes the row from unit RMS to unit L2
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
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`: the value the graph passes
/// to both recorded calls of the norm. Units: none.
const epsilon_model: f32 = 1.0e-6;
/// An epsilon large enough that dividing it by the row length moves an answer below; the model's
/// `1e-06` is far smaller. Units: none.
const epsilon_large: f32 = 1.0;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a row of 3 and 4 becomes 3/5 and 4/5" {
    const x: [2]f32 = .{ 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3F19_9999, 0x3F4C_CCCC }; // 0.59999996 and 0.79999995
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // The row scale is what separates this op from rms_norm: no output here reaches 1.0.
    try expect(out[1] < 1.0);
}

test "a row of four is normalized on the length of four" {
    // The mean is 30/4, and dividing that sum by 4 while the epsilon and the row scale keep 4 is
    // the same arithmetic as dividing the sum by the 30 of the row's own length once.
    const x: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E3A_F4BA, 0x3EBA_F4BA, 0x3F0C_378C, 0x3F3A_F4BA };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // A mean divided by 5 while the epsilon and the row scale keep 4 answers a last element of
    // 0.81649655 (0x3F51_05EB), not the pinned 0.73029673 (0x3F3A_F4BA).
    try expect(out[3] > 0.73 and out[3] < 0.731);
}

test "each element takes the norm's scale before the row scale" {
    // The two multiplies in the order the header gives them, never one fused scale.
    const x: [3]f32 = .{ 2, 3, 6 };
    var out: [3]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E92_4924, 0x3EDB_6DB7, 0x3F5B_6DB7 };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
}

test "the epsilon is divided by the row length before it reaches the norm" {
    // The epsilon divided by n = 4 puts 0.25 inside the square root, and the two scales answer
    // 1/sqrt(5). An epsilon used undivided answers 0.3535534 (0x3EB5_04F3), and one multiplied
    // by n answers 0.2236068 (0x3E64_F92E).
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(out[0])));
    for (out[1..]) |value| try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(value)));
    // A row of four equal elements has to answer four equal values.
    try expect(out[0] == out[3]);
}

test "a row whose L2 norm is 0 answers zeros" {
    // The epsilon of 1 over n = 4 leaves 0.25 inside the root, so the scale is 2.0 and every
    // output is 0 * 2 * 0.5, a positive zero. An epsilon of 0 is refused above.
    const x: [4]f32 = .{ 0, 0, 0, 0 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    try expect(out[0] == 0.0); // +0 and not -0: the sign of the zero is what the pins above read
}

test "a negative row keeps its sign and the same length" {
    // -3 and 4 have the same Euclidean length of 5 as the first fixture: the row's sign is the
    // element's, never the row's.
    const x: [2]f32 = .{ -3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0xBF19_9999), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x3F4C_CCCC), @as(u32, @bitCast(out[1])));
    try expect(out[0] < 0.0 and out[1] > 0.0); // the sign of each element survives its own scale
}

test "a one-element row is normalized on its own magnitude" {
    // n = 1 is the shortest row the op allows and the only one whose row scale is exactly 1.0, so
    // normalizing a one-element row cannot move it.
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
