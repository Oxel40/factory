//! SwiGLU: `silu(gate) * up` one element at a time, the gated linear unit a feed-forward
//! block applies to its activations. Which activations are the gate half and which the up
//! half is `src/model/`'s decision, as much as the epsilon `src/ops/rms_norm.zig` is handed.
//!
//! Ported from ggml-cpu/vec.cpp, ggml_vec_swiglu_f32 through ggml_v_silu of ggml-cpu/vec.h, the
//! two functions ggml_compute_forward_swiglu_f32 of ggml-cpu/ops.cpp runs on the case of
//! `tests/golden/ops/swiglu.bin`: its SIMD branch writes the silu of the gate multiplied by the up
//! value after, with the silu's `exp` the `ggml_v_expf` polynomial, and its scalar tail writes
//! `y[i] = ggml_silu_f32(x[i]) * g[i]`, the same expression with the library's `expf`. One element
//! is therefore the silu of the gate multiplied by the up value after, and that is the order this
//! file keeps; the silu it uses is `src/ops/hyper.zig`'s, the one port of `ggml_v_silu`.

const std = @import("std");
const silu = @import("hyper.zig").silu;
const assert = std.debug.assert;

/// `silu(gate) * up` element by element into `out`: one row of the gated linear unit. Every
/// element of `out` is written, and `gate` and `up` are read over exactly that many elements.
///
/// A large negative gate takes `exp(-gate)` to `inf`, so `gate / inf` is a signed zero and
/// `silu` tends to `-0` from below; a large positive gate takes `exp(-gate)` to `0` and
/// `silu` to the gate itself. Neither end needs a guard, and finite operands give no NaN and
/// no infinity.
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    assert(out.len == gate.len); // one output value per gate, no more and no fewer
    assert(up.len == gate.len); // and every gate has an up value to be gated by

    for (gate, up, 0..) |gate_value, up_value, index| {
        out[index] = silu(gate_value) * up_value;
    }
}

// `unwritten` is the quiet-NaN pattern 0xffff_ffff, which no f32 multiplication yields and no
// finite operand pair reaches, so a result element the op leaves alone shows up in the
// comparisons below instead of agreeing with an expected zero by luck.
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
    try std.testing.expectEqual(@as(u32, 0xbe89_b2b0), @as(u32, @bitCast(out[1]))); // -0.2689414
}

test "the op answers the first element of a recorded ffn_swiglu node, both blocks" {
    // The first element of `ffn_gate` and `ffn_up` over the first element of the `ffn_swiglu` node
    // they feed, the f32 bits of the capture itself: the reference's answer, not a regression line.
    const recorded = [_]struct { gate: u32, up: u32, output: u32 }{
        .{ .gate = 0xbe44_862e, .up = 0x3d62_0009, .output = 0xbb9c_e58b },
        .{ .gate = 0xbe8d_1a73, .up = 0x3ea8_6a5b, .output = 0xbd20_3bed },
    };
    for (recorded) |case| {
        var out: [1]f32 = @splat(unwritten);
        const gate = [_]f32{@bitCast(case.gate)};
        const up = [_]f32{@bitCast(case.up)};
        swiglu(&out, &gate, &up);
        try std.testing.expectEqual(case.output, @as(u32, @bitCast(out[0])));
    }
}

test "an empty row is legal, and the op writes nothing around it" {
    var out: [1]f32 = @splat(unwritten);
    swiglu(out[0..0], &.{}, &.{});
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(out[0])));
}
