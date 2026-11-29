//! The gate of the PLE product: the tensor build_ple of src/models/qwen4exp.cpp multiplies into
//! its value after the key-query score -- the score's sign times the square root of its
//! magnitude, through a sigmoid, so a position whose product is strongly positive keeps its
//! memory and one strongly negative loses it, and neither end can overflow. Its `exp` is the
//! `expf` of `src/ops/exp.zig`, the one ggml_vec_sigmoid_f32 of ggml-cpu/vec.h calls, and no
//! golden records a PLE gate.

const std = @import("std");
const expf = @import("exp.zig").expf;
const assert = std.debug.assert;

/// The floor of the magnitude clamp, the `1e-6f` of the `ggml_clamp(ggml_abs(s), 1e-6f,
/// INFINITY)` the graph builds, so the root never falls below 1e-3. Units: none.
pub const ple_magnitude_min: f32 = 1.0e-6;

/// The ceiling of the same clamp, the `INFINITY` of that call: it holds an infinite score's
/// magnitude infinite, so its gate saturates instead of turning into a NaN. Units: none.
const ple_magnitude_max: f32 = std.math.inf(f32);

/// The PLE gate, written to `out`, one value per element of `s`. Ported from
/// src/models/qwen4exp.cpp, build_ple: `s` is its `ggml_sum_rows` of the key-query product, and
/// the two nodes on top of it are `s_mag = ggml_sqrt(ggml_clamp(ggml_abs(s), 1e-6f, INFINITY))`
/// and `gate = ggml_sigmoid(ggml_mul(ggml_sgn(s), s_mag))`. The scaling by `1/sqrt(n_embd)`
/// belongs to the node before this one, as it does in the graph.
pub fn ple_gate(out: []f32, s: []const f32) void {
    assert(out.len == s.len); // one gate value per score, no more and no fewer
    assert(s.len > 0); // an empty score tensor gates nothing into the graph's value
    for (s, 0..) |score, index| {
        const clamped: f32 = @max(@min(@abs(score), ple_magnitude_max), ple_magnitude_min);
        const magnitude: f32 = @sqrt(clamped); // the floor keeps this at 1e-3 or larger
        out[index] = sigmoid(sign(score) * magnitude); // the score's sign, not the magnitude's
    }
}

/// `sign(x)`: the three-way `(x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f)` that `ggml_sgn` runs,
/// as `op_sgn` of ggml-cpu/unary-ops.cpp and `ggml_vec_sgn_f32` of ggml-cpu/vec.h spell it.
fn sign(x: f32) f32 {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0; // a NaN takes this branch, as it does in the reference's three comparisons
}

/// `sigmoid(x)`: the `1.f/(1.f + expf(-x))` that `op_sigmoid` of ggml-cpu/unary-ops.cpp
/// computes for `ggml_sigmoid`, spelled the same by `ggml_vec_sigmoid_f32` of ggml-cpu/vec.h.
/// A score of either sign too large saturates to `+0` or `1.0` and never to a NaN.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + expf(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gate of the fixtures below writes: their inputs are finite and the op takes an
/// absolute value, a clamp, a root, a sign and a sigmoid, so a quiet NaN marks an unwritten slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const expectEqual = std.testing.expectEqual;

test "a score of 4 gates at the sigmoid of 2" {
    // With no square root the two scores would answer sigmoid(4) = 0x3F7B_6541 and sigmoid(9)
    // = 0x3F7F_F7EA, both past the 1.0 a saturating gate stops at.
    const s: [2]f32 = .{ 4, 9 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F61_7BEA), @as(u32, @bitCast(out[0]))); // sigmoid(2)
    try expectEqual(@as(u32, 0x3F73_DBE6), @as(u32, @bitCast(out[1]))); // sigmoid(3)
}

test "a score of -4 gates at the sigmoid of -2" {
    // The sign comes from the score, never from the clamped magnitude, which is never
    // negative: a gate with no sign would give these two elements the same bits.
    const s: [2]f32 = .{ -4, 4 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3DF4_20A9), @as(u32, @bitCast(out[0]))); // sigmoid(-2)
    try expectEqual(@as(u32, 0x3F61_7BEA), @as(u32, @bitCast(out[1]))); // sigmoid(2)
}

test "a score of zero and of negative zero gate at one half" {
    // A first comparison of `x >= 0.0` in place of `x > 0.0` would gate zero at sigmoid(1e-3)
    // = 0x3F00_1062, and `x <= 0.0` in place of `x < 0.0` at 0x3EFF_DF3C.
    const s: [2]f32 = .{ 0.0, -0.0 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[0]))); // +0.0 as a score
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[1]))); // -0.0 as a score
}

test "a magnitude below the clamp floor is raised to it" {
    // Unclamped, the 1e-8 pair would gate at sigmoid(sqrt(1e-8)) = 0x3F00_01A4, a different
    // pattern from their 1e-6 partners at the floor's 0x3F00_1062.
    const s: [4]f32 = .{ 1.0e-8, -1.0e-8, 1.0e-6, -1.0e-6 };
    var out: [4]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F00_1062), @as(u32, @bitCast(out[0]))); // 1e-8 raised to 1e-6
    try expectEqual(@as(u32, 0x3EFF_DF3C), @as(u32, @bitCast(out[1]))); // its negative
    try expectEqual(@as(u32, 0x3F00_1062), @as(u32, @bitCast(out[2]))); // 1e-6, the floor itself
    try expectEqual(@as(u32, 0x3EFF_DF3C), @as(u32, @bitCast(out[3]))); // its negative
}

test "a huge score saturates the gate at both ends" {
    // A clamp taking its MIN against the floor for that ceiling would leave every element at
    // the floor's gate, 0x3F00_1062 or 0x3EFF_DF3C, instead of 1.0 and +0.
    const s: [4]f32 = .{ 1.0e30, -1.0e30, std.math.inf(f32), -std.math.inf(f32) };
    var out: [4]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0]))); // 1e30, open
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // -1e30, closed
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[2]))); // +inf, open
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[3]))); // -inf, closed
}

test "the gate's exponential is the reference's expf, not the compiler's" {
    // The expected pattern is what the reference expression gives this input with this host's
    // `libm` `expf` at run time. Zig's `@exp` on `f32` is compiler-rt's port of musl's older
    // `expf`, a different algorithm: put back here it answers 0x3F00_0055.
    const x: f32 = @bitCast(@as(u32, 0x37A8_C017));
    try expectEqual(@as(u32, 0x3F00_0054), @as(u32, @bitCast(sigmoid(x))));
}
