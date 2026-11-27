//! The gate of the PLE product: the tensor `build_ple` puts on its value after the key-query score,
//! built from that score at `src/models/qwen4exp.cpp:1227-1231` and multiplied into the value at
//! :1238. The graph's comment above those nodes reads `// per-stream dot product, then a signed
//! square root before the sigmoid` (:1226): the score's sign and the square root of its size,
//! pushed through a sigmoid, so a position whose product is strongly positive keeps its memory and
//! one strongly negative loses it, and neither end can overflow.
//!
//! The arithmetic is the graph's, operation for operation: `ggml_abs` is `fabsf`
//! (`op_abs` of `ggml/src/ggml-cpu/unary-ops.cpp:3-5`), `ggml_clamp(x, 1e-6f, INFINITY)` is
//! `dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);` (`ggml_compute_forward_clamp_f32` of
//! `ggml/src/ggml-cpu/ops.cpp:5821`, the f32 case its dispatch takes at :5903), `ggml_sqrt` is
//! `sqrtf` (`op_sqrt`, unary-ops.cpp:51-53), `ggml_sgn` is the three-way
//! `(x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f)` (`op_sgn` of unary-ops.cpp:7-9, spelled the same in
//! `ggml_vec_sgn_f32` of `ggml/src/ggml-cpu/vec.h:896`), `ggml_mul` returns `a * b`
//! (`op_mul` of `ggml/src/ggml-cpu/binary-ops.cpp:17-19`), and the outer `ggml_sigmoid` is
//! `1.f/(1.f + expf(-x))` (`op_sigmoid` of unary-ops.cpp:31-33, applied to a whole tensor by the
//! unary template at :266 -- there is no vectorized sigmoid branch, as `src/ops/hyper.zig`
//! established for the recorded bytes). `@exp` stands in for `expf` here as it does in
//! `src/ops/hyper.zig`; nothing here is bit-exact with a recorded golden, because the goldens of
//! `tests/golden/ops/` record no PLE gate.

const std = @import("std");
const assert = std.debug.assert;

/// The floor of the magnitude clamp, the `min` of the `ggml_clamp(ggml_abs(s), 1e-6f, INFINITY)` at
/// `src/models/qwen4exp.cpp:1230`: a score of smaller magnitude is raised to it, so the square root
/// never falls below `sqrt(1e-6) = 1e-3`. A score of exactly zero still gates at one half, because
/// its sign is `0`. Units: none.
pub const ple_magnitude_min: f32 = 1.0e-6;

/// The ceiling of the same clamp, the `INFINITY` of that call: it keeps `ggml_clamp`'s `MIN` from
/// changing any finite magnitude, and holds an infinite score's magnitude infinite, so its gate
/// saturates instead of turning into a NaN. Units: none.
const ple_magnitude_max: f32 = std.math.inf(f32);

/// The PLE gate, written to `out`, one value per element of `s`: the score tensor `s` the graph
/// builds at `src/models/qwen4exp.cpp:1227-1228` -- the key-query product summed over the head,
/// scaled by `1/sqrt(n_embd)` -- with the two nodes of :1230-1231 on top of it,
/// `s_mag = ggml_sqrt(ggml_clamp(ggml_abs(s), 1e-6f, INFINITY))` and
/// `gate = ggml_sigmoid(ggml_mul(ggml_sgn(s), s_mag))`. The input and the output hold one element
/// per score of that tensor: the `ggml_sum_rows` of :1227 reduces the `n_embd` of the key and the
/// query as they are reshaped to `n_embd`, `hc` and `n_tokens` at :1219, so one score is left per
/// hyper-connection stream and token, in the order that tensor holds them. The scaling by
/// `1/sqrt(n_embd)` belongs to the node before this one, as it does in the graph.
///
/// The gate of a score of zero is exactly `0.5`: `ggml_sgn` of zero is `0`, and the clamp's floor
/// leaves the product `0 * 1e-3`, so the sigmoid takes `0`. That is the reference's arithmetic, not
/// a neutral value this file chooses, and it is what a fixture of zero scores answers.
pub fn ple_gate(out: []f32, s: []const f32) void {
    assert(out.len == s.len); // one gate value per score, no more and no fewer
    assert(s.len > 0); // an empty score tensor has no gate for the multiply at qwen4exp.cpp:1238
    for (s, 0..) |score, index| {
        // :1230, in the graph's order: abs, then the clamp's MIN against +inf, then its MAX
        // against the floor, then the square root of what the clamp left.
        const clamped: f32 = @max(@min(@abs(score), ple_magnitude_max), ple_magnitude_min);
        const magnitude: f32 = @sqrt(clamped); // :1230
        // :1231, and again in the graph's order: the sign of the score itself -- not of the clamped
        // magnitude, which is never negative -- multiplied by that magnitude, then the sigmoid.
        out[index] = sigmoid(sign(score) * magnitude);
    }
}

/// `sign(x)`: the three-way `(x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f)` of `op_sgn`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:7-9`), spelled the same element by element by
/// `ggml_vec_sgn_f32` of `ggml/src/ggml-cpu/vec.h:896`, and reached by the `ggml_sgn` of
/// `src/models/qwen4exp.cpp:1231`. Three values, and zero is one of them: a score of exactly zero
/// contributes a gate of exactly `0.5`, because the multiply below takes the clamped magnitude to
/// `0`.
fn sign(x: f32) f32 {
    if (x > 0.0) return 1.0; // the `(x > 0.0f)` term
    if (x < 0.0) return -1.0; // the `(x < 0.0f)` term, subtracted
    return 0.0; // neither term: zero, and a NaN takes this branch as the reference does
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of `op_sigmoid`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, applied to a whole tensor by the unary template at
/// :266 and spelled the same in `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`). A score
/// of either sign too large for the sigmoid saturates to `+0` or `1.0` and never to a NaN: this is
/// the "large inputs" case the graph's `INFINITY` clamp exists for.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gate of the fixtures below writes: every one of their inputs is finite and the op only
/// takes an absolute value, a square root, a sign and a sigmoid, so a float whose bits are all
/// ones, a quiet NaN, marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const expectEqual = std.testing.expectEqual;

test "a score of 4 gates at the sigmoid of 2" {
    // 4 lies above the clamp's floor, so its magnitude is sqrt(4) = 2 and its sign is 1: the gate
    // is sigmoid(2) = 0.880797. The fixture's second element, 9, answers sigmoid(3) = 0.95257413,
    // which sits between the first pin and the 1.0 a saturating gate reaches. With no square root
    // the two scores would answer sigmoid(4) = 0x3F7B_6541 and sigmoid(9) = 0x3F7F_F7EA.
    const s: [2]f32 = .{ 4, 9 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F61_7BEA), @as(u32, @bitCast(out[0]))); // sigmoid(2)
    try expectEqual(@as(u32, 0x3F73_DBE6), @as(u32, @bitCast(out[1]))); // sigmoid(3)
}

test "a score of -4 gates at the sigmoid of -2" {
    // The sign is read from the score, never from the clamped magnitude -- which is never
    // negative -- so -4 answers sigmoid(-2) = 0.11920292 while the +4 of the fixture above answers
    // its mirror image 0.880797. A gate with no sign would give the two elements the same bits.
    const s: [2]f32 = .{ -4, 4 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3DF4_20A9), @as(u32, @bitCast(out[0]))); // sigmoid(-2)
    try expectEqual(@as(u32, 0x3F61_7BEA), @as(u32, @bitCast(out[1]))); // sigmoid(2)
}

test "a score of zero and of negative zero gate at one half" {
    // `sign` answers 0 for both bit patterns, so the product is 0 * 1e-3 = 0 and the sigmoid of 0
    // is exactly one half. A first comparison of `x >= 0.0` in place of `x > 0.0` would answer 1.0
    // for a score of zero and gate it at sigmoid(1e-3) = 0x3F00_1062; a second comparison of
    // `x <= 0.0` in place of `x < 0.0` would answer -1.0 and gate at 0x3EFF_DF3C.
    const s: [2]f32 = .{ 0.0, -0.0 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[0]))); // +0.0 as a score
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[1]))); // -0.0 as a score
}

test "a magnitude below the clamp floor is raised to it" {
    // 1e-8 and 1e-6 both reach the square root through the floor 1e-6, whose root is 1e-3, so the
    // two positive scores answer the same 0x3F00_1062 and the two negative ones the same
    // 0x3EFF_DF3C. Unclamped, the 1e-8 scores would gate at sigmoid(sqrt(1e-8)) = sigmoid(1e-4) =
    // 0x3F00_01A4, a different pattern from their 1e-6 partners.
    const s: [4]f32 = .{ 1.0e-8, -1.0e-8, 1.0e-6, -1.0e-6 };
    var out: [4]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F00_1062), @as(u32, @bitCast(out[0]))); // 1e-8 raised to 1e-6
    try expectEqual(@as(u32, 0x3EFF_DF3C), @as(u32, @bitCast(out[1]))); // its negative
    try expectEqual(@as(u32, 0x3F00_1062), @as(u32, @bitCast(out[2]))); // 1e-6, the floor itself
    try expectEqual(@as(u32, 0x3EFF_DF3C), @as(u32, @bitCast(out[3]))); // its negative
}

test "a huge score saturates the gate at both ends" {
    // sqrt(1e30) is 1e15, far past what a sigmoid resolves, so the gate is exactly 1.0 and +0. An
    // infinite score answers the same pair, because the clamp's ceiling is +inf and sqrt(inf) is
    // inf. A clamp that took its MIN against the floor for that ceiling would leave every element
    // at the floor's gate, 0x3F00_1062 or 0x3EFF_DF3C, instead.
    const s: [4]f32 = .{ 1.0e30, -1.0e30, std.math.inf(f32), -std.math.inf(f32) };
    var out: [4]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0]))); // 1e30, open
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // -1e30, closed
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[2]))); // +inf, open
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[3]))); // -inf, closed
}
