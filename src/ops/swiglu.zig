//! SwiGLU: `silu(gate) * up` one element at a time, the gated linear unit a feed-forward block
//! applies to its activations, and the second reference op of the forward pass. The two operands
//! are the two halves a `GGML_OP_GLU` node whose glu op is `GGML_GLU_OP_SWIGLU` splits its input
//! into, and they are the same length as the output row: it is `src/model/` that decides which
//! activations the gate half and the up half are, exactly as `src/model/` decides the epsilon
//! `src/ops/rms_norm.zig` is handed.
//!
//! Ported from `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp:417` through `ggml_silu_f32` of
//! `ggml-cpu/vec.h:1046`, the two functions `ggml_compute_forward_swiglu_f32` of
//! `ggml-cpu/ops.cpp:3178` runs on the case of `tests/golden/ops/swiglu.bin`: `ggml_swiglu_split`
//! is declared at `ggml.h:1360` and defined at `ggml.c:3061`, and the graph computes that node in
//! `ggml_compute_forward_glu` of `ggml-cpu/ops.cpp:10241`, whose `GGML_GLU_OP_SWIGLU` case
//! (ops.cpp:10256) reaches `ggml_compute_forward_swiglu` (ops.cpp:3297). Its scalar tail writes
//! `y[i] = ggml_silu_f32(x[i]) * g[i]` (`vec.cpp:451`) and `ggml_silu_f32(x)` is
//! `x/(1.0f + expf(-x))` (`vec.h:1047`), so one element is `gate[i] / (1.0 + exp(-gate[i])) *
//! up[i]`: the silu first, the up value multiplied in after. That is the order this file keeps.
//!
//! The `exp` here is Zig's `@exp`, not the polynomial `ggml_v_expf` that computed the golden, and
//! the two need not round alike, so `tests/golden/ops/swiglu.bin` is compared within a bound on
//! the ulp difference per element rather than bit for bit. `zig c++` on this machine defines
//! `__SSE2__` and no wider SIMD macro, so the branch `ggml_vec_swiglu_f32` compiles with is its
//! `__SSE2__` one (`vec.cpp:427`), four elements at a time: the same four operations in the same
//! order, `ggml_v_silu` of `ggml-cpu/vec.h:1309` over the vector and its polynomial `ggml_v_expf`
//! (`vec.h:1278`) where the scalar tail has `expf`.

const std = @import("std");
const assert = std.debug.assert;

/// `silu(gate) * up` element by element into `out`: one row of the gated linear unit. Every
/// element of `out` is written, and `gate` and `up` are read over exactly that many elements.
///
/// An element whose gate is a large negative number takes `exp(-gate)` to `inf`, and
/// `gate / inf` is a signed zero rather than a NaN: `silu` tends to `-0` from below, and the
/// result keeps the sign of `up`. A large positive gate takes `exp(-gate)` to `0` and `silu` to
/// the gate itself, so the result is `gate * up` with no rounding error beyond that product.
/// Neither end of the range needs a guard, and no input of any case produces a NaN or an infinity
/// while the operands are finite.
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    assert(out.len == gate.len); // one output value per gate, no more and no fewer
    assert(up.len == gate.len); // and every gate has an up value to be gated by

    for (gate, up, 0..) |gate_value, up_value, index| {
        out[index] = (gate_value / (1.0 + @exp(-gate_value))) * up_value;
    }
}

// `unwritten` is a bit pattern no product of `silu(gate) * up` can produce: the quiet-NaN pattern
// 0xffff_ffff, which no f32 multiplication yields and no finite operand pair reaches. Every
// buffer below is filled with it first, so a result element the op leaves alone is visible in the
// expected-value comparisons rather than agreeing with an expected zero by luck.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

test "a large positive gate makes silu the identity, so the up value is scaled by the gate" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 1000.0, 88.0, 20.0 }, &[_]f32{ 2.0, 1.0, 0.5 });
    try std.testing.expectEqual(@as(u32, 0x44fa_0000), @as(u32, @bitCast(out[0]))); // 2000.0
    try std.testing.expectEqual(@as(u32, 0x42b0_0000), @as(u32, @bitCast(out[1]))); // 88.0
    try std.testing.expectEqual(@as(u32, 0x4120_0000), @as(u32, @bitCast(out[2]))); // 10.0
}

test "a large negative gate gives a signed zero, and a moderate one a tiny negative" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ -1000.0, -1000.0, -88.0 }, &[_]f32{ 5.0, -5.0, 1.0 });
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[0]))); // -0.0
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // +0.0
    try std.testing.expectEqual(@as(u32, 0x8335_4ddc), @as(u32, @bitCast(out[2]))); // -5.33e-37
}

test "gate 0 takes the denominator to 2 and the result to a signed zero" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 0.0, -0.0, 0.0 }, &[_]f32{ 3.0, 3.0, -3.0 });
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0]))); // 0/2 * 3
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[1]))); // -0/2 * 3
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[2]))); // 0/2 * -3
}

test "a gate of 1 and a gate of -1 are the two halves of silu, to the last bit" {
    var out: [2]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 1.0, -1.0 }, &[_]f32{ 1.0, 1.0 });
    try std.testing.expectEqual(@as(u32, 0x3f3b_26a8), @as(u32, @bitCast(out[0]))); // 0.7310586
    try std.testing.expectEqual(@as(u32, 0xbe89_b2b1), @as(u32, @bitCast(out[1]))); // -0.26894143
}

test "an empty row is legal, and the op writes nothing around it" {
    var out: [1]f32 = @splat(unwritten);
    swiglu(out[0..0], &.{}, &.{});
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(out[0])));
}
