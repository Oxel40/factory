//! The MoE router of one token: the gating build_moe_ffn of src/llama-graph.cpp, the branch
//! qwen4exp.cpp's build_layer_ffn selects. The 512 expert logits of one token come in as they
//! come out of `ggml_mul_mat` of `blk.0.ffn_gate_inp.weight`; the `k` experts of the largest
//! softmax probability go out as ids, with their weights divided by their own sum. The order is
//! that function's and every rounding step of it is kept, because `tests/golden/ops/router.bin`
//! was written by ggml doing exactly this: softmax over all the logits, the probabilities sorted
//! descending by `ggml_argsort_top_k`, the kept ones read out, their sum clamped to
//! `sum_minimum`, each weight divided by it. For this model there is no scale step and no group
//! path (`tests/golden/ops/README.md`). The exponentials are the two of the recorded build: the
//! group of four `ggml_vec_soft_max_f32` of ggml-cpu/vec.cpp takes through `ggml_v_expf`, and the
//! remainder it takes one at a time through `expf`.

const std = @import("std");
const expf = @import("exp.zig").expf;
const vec_expf = @import("exp.zig").vec_expf;
const assert = std.debug.assert;

/// The smallest the sum of the kept weights may be before the division: the `min` of the
/// `ggml_clamp` that build_moe_ffn puts on the row sum, and the `router_sum_minimum` of
/// `tests/golden/gen/router.c`, exactly 2^-14. Units: probability.
pub const sum_minimum: f32 = 0.00006103515625;

/// The MoE gating of one token, with no allocation: `logits` is one logit per expert in expert
/// order, and `ids` and `weights` receive the `ids.len` experts the descending argsort puts
/// first and their normalized weights, in that same order. `scratch`, one probability per
/// logit, comes back spent: a kept expert's probability is `-inf` once it has been picked.
pub fn route(ids: []u32, weights: []f32, logits: []const f32, scratch: []f32) void {
    assert(ids.len == weights.len); // one weight per id
    assert(scratch.len == logits.len); // one probability per expert
    assert(ids.len <= logits.len); // an expert is kept at most once
    assert(logits.len > 0); // there is an expert to keep
    soft_max(logits, scratch);
    top_k(ids, weights, scratch);
    normalize(weights);
}

/// The probabilities of `logits` into `scratch`, in the order of
/// `ggml_compute_forward_soft_max_f32` of ggml-cpu/ops.cpp with no mask, no sink and a scale of
/// 1: the largest logit, then `exp(logit - top)`, then every probability scaled by the
/// reciprocal of their total. That total is a `ggml_float` each group of four exponentials
/// reaches as an `f32` sum, as `ggml_vec_soft_max_f32`'s SSE2 branch adds them, and the
/// exponentials are that branch's: the polynomial `ggml_v_expf` for a whole group of four, the
/// library's `expf` for the elements left over.
fn soft_max(logits: []const f32, scratch: []f32) void {
    assert(scratch.len == logits.len);
    var top: f32 = -std.math.inf(f32);
    for (logits) |value| top = @max(top, value);
    var total: f64 = 0.0;
    const count: u64 = @intCast(logits.len); // the length both slices are asserted to share
    var index: u64 = 0;
    while (index + 3 < count) : (index += 4) {
        const first = vec_expf(logits[index] - top);
        const second = vec_expf(logits[index + 1] - top);
        const third = vec_expf(logits[index + 2] - top);
        const fourth = vec_expf(logits[index + 3] - top);
        scratch[index] = first;
        scratch[index + 1] = second;
        scratch[index + 2] = third;
        scratch[index + 3] = fourth;
        total += @floatCast((first + second) + (third + fourth));
    }
    while (index < count) : (index += 1) {
        const value = expf(logits[index] - top);
        scratch[index] = value;
        total += @as(f64, value);
    }
    assert(total >= 1.0); // the expert that holds `top` contributes exp(0) = 1
    const scale: f32 = @floatCast(1.0 / total); // the f64 reciprocal, narrowed once to f32
    for (scratch) |*probability| {
        const scaled = probability.* * scale;
        probability.* = scaled;
        assert(scaled >= 0.0 and scaled <= 1.0); // Postcondition: a probability, not a raw exp.
    }
}

/// The `ids.len` experts of the largest probability, in the order `ggml_argsort_top_k` puts
/// them: descending, and -- because `cmp_argsort`'s `data[a] > data[b]` says nothing about two
/// equal values, and the golden's crafted case keeps the lower index of its tied pair -- the
/// lower index first. A pick spends the slot it took by writing `-inf` into it.
fn top_k(ids: []u32, weights: []f32, probabilities: []f32) void {
    assert(ids.len == weights.len);
    for (ids, 0..) |*expert, slot| {
        var best: u64 = 0;
        var value: f32 = -std.math.inf(f32); // a spent slot is not above this, so it is skipped
        for (probabilities, 0..) |probability, index| {
            if (probability > value) { // strict, so the earliest of equal values wins
                value = probability;
                best = index;
            }
        }
        assert(value >= 0.0); // the probabilities of a live expert are never below this
        expert.* = @intCast(best);
        weights[slot] = value;
        probabilities[best] = -std.math.inf(f32);
        for (ids[0..slot], 0..) |kept, before| { // the ids the gating wrote name distinct experts
            assert(kept != expert.*);
            assert(weights[before] >= weights[slot]); // the descending order of the argsort
        }
    }
}

/// `norm_w` of build_moe_ffn of src/llama-graph.cpp: the sum of the kept weights, clamped to
/// `sum_minimum`, and each weight divided by the result. The sum accumulates in `f64` and
/// narrows once, as `ggml_vec_sum_f32` of ggml-cpu/vec.h does.
fn normalize(weights: []f32) void {
    var total: f64 = 0.0;
    for (weights) |weight| total += @as(f64, weight);
    const divisor: f32 = @max(@as(f32, @floatCast(total)), sum_minimum);
    assert(divisor > 0.0); // so the division below has no zero divisor
    for (weights) |*weight| {
        const normalized = weight.* / divisor;
        weight.* = normalized;
        assert(normalized <= 1.0); // Postcondition: the weights divide out their own sum.
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // a value no probability can hold
const experts: u32 = 512;

test "softmax of one logit is 1 and of equal logits is one over their count" {
    var one: [1]f32 = undefined;
    var one_id: [1]u32 = undefined;
    var one_weight: [1]f32 = undefined;
    const one_logit: [1]f32 = .{-3.5};
    route(one_id[0..1], one_weight[0..1], one_logit[0..1], one[0..1]);
    try std.testing.expectEqual(@as(u32, 0), one_id[0]);
    try std.testing.expectEqual(@as(f32, 1.0), one_weight[0]);
    try std.testing.expect(std.math.isNegativeInf(one[0])); // the kept expert's slot is spent

    var equal: [8]f32 = @splat(2.0);
    var equal_scratch: [8]f32 = undefined;
    var ids: [4]u32 = undefined;
    var weights: [4]f32 = undefined;
    route(ids[0..4], weights[0..4], equal[0..8], equal_scratch[0..8]);
    for (ids, 0..) |id, index| try std.testing.expectEqual(@as(u32, @intCast(index)), id);
    try std.testing.expectEqual(@as(f32, 0.25), weights[0]);
    try std.testing.expectEqual(@as(f32, 0.25), weights[3]);

    // Seven equal logits: the group loop takes four of them and the remainder loop three.
    const seven: [7]f32 = @splat(1.0);
    var seven_scratch: [7]f32 = undefined;
    soft_max(seven[0..], seven_scratch[0..]);
    for (seven_scratch) |probability| {
        try std.testing.expectEqual(@as(f32, 0.14285715), probability); // one seventh of the total
    }
}

test "a group of four exponentials reaches the denominator as an f32 sum" {
    // Four logits, one pass of the group loop: its f32 partial sum is what reaches f64.
    const four: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 };
    var probabilities: [4]f32 = undefined;
    soft_max(four[0..], probabilities[0..]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[0]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[1]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[2]);
    try std.testing.expectEqual(@as(f32, 0.47536692), probabilities[3]);
}

test "the logit left over the groups of four runs the tail's scalar expf, not the builtin" {
    // Five logits: one group of four through `vec_expf`, then one element through the tail's
    // `expf`. Its argument is -1.5 * 2^-24 -- `0xb3c0_0000`, the smallest-magnitude negative
    // input on which that `expf` and Zig's `@exp` answer one ulp apart, `0x3f7fffff` and
    // `0x3f7ffffe` -- so the five bits below say which of the two the tail ran.
    const logits = [_]f32{ 0.0, -1.0, -1.0, -1.0, @bitCast(@as(u32, 0xB3C0_0000)) };
    var probabilities: [5]f32 = @splat(unwritten);
    soft_max(logits[0..], probabilities[0..]);
    try std.testing.expectEqual(@as(u32, 0x3EA4_F7BA), @as(u32, @bitCast(probabilities[0])));
    for (probabilities[1..4]) |probability| {
        try std.testing.expectEqual(@as(u32, 0x3DF2_C0BD), @as(u32, @bitCast(probability)));
    }
    try std.testing.expectEqual(@as(u32, 0x3EA4_F7B9), @as(u32, @bitCast(probabilities[4])));
}

test "one dominant logit keeps its expert alone" {
    var logits: [experts]f32 = @splat(-1000.0);
    logits[7] = 1000.0;
    var scratch: [experts]f32 = undefined;
    var ids: [3]u32 = undefined;
    var weights: [3]f32 = undefined;
    route(ids[0..3], weights[0..3], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 7), ids[0]);
    try std.testing.expectEqual(@as(f32, 1.0), weights[0]);
    // The two experts behind it are a tie at -1000, kept in index order, at weight 0.
    try std.testing.expectEqual(@as(u32, 0), ids[1]);
    try std.testing.expectEqual(@as(u32, 1), ids[2]);
    try std.testing.expectEqual(@as(f32, 0.0), weights[1]);
}

test "the workspace of a kept expert is spent, and of a dropped one is not" {
    var logits: [experts]f32 = undefined;
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        logits[index] = 10.0 - 0.01 * (511.0 - expert);
    }
    var scratch: [experts]f32 = undefined;
    var ids: [10]u32 = undefined;
    var weights: [10]f32 = undefined;
    route(ids[0..10], weights[0..10], logits[0..], scratch[0..]);
    for (ids) |id| try std.testing.expect(std.math.isNegativeInf(scratch[id]));
    // The experts the gating dropped keep their probability, and none of them is spent.
    for (scratch, 0..) |probability, index| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(index));
        try std.testing.expectEqual(kept, std.math.isNegativeInf(probability));
        try std.testing.expectEqual(!kept, probability > 0.0);
    }
}

test "k equal to the expert count keeps every expert, in probability order" {
    var logits: [experts]f32 = undefined;
    // A ladder of 0.01 per expert: no probability underflows, so every expert keeps its own rank.
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        logits[index] = 10.0 - 0.01 * (511.0 - expert);
    }
    var scratch: [experts]f32 = undefined;
    var ids: [experts]u32 = undefined;
    var weights: [experts]f32 = undefined;
    route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    for (0..experts) |slot| {
        const want: u32 = @intCast(experts - 1 - slot); // the largest logit first
        try std.testing.expectEqual(want, ids[slot]);
    }
    try std.testing.expectEqual(@as(u32, 511), ids[0]); // the ladder tops out at expert 511
    // Every expert is kept, so the weights sum to 1 however the probabilities fall out.
    var total: f64 = 0.0;
    for (weights) |weight| total += @as(f64, weight);
    const back: f32 = @floatCast(total);
    try std.testing.expect(@abs(back - 1.0) < 0.0001);
}

test "a tie at the top-k boundary keeps the lower index" {
    // The crafted ladder of the golden: experts 9 and 10 share the rung at 7.75, bit-equal.
    var logits: [experts]f32 = undefined;
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        const ladder: f32 = 10.0 - 0.25 * expert; // experts 0 to 8 step down by a quarter
        const tied: f32 = 7.75; // experts 9 and 10 hold one logit
        const tail: f32 = 7.5 - 0.01 * (expert - 10.0); // the experts below step by a hundredth
        logits[index] = if (index < 9) ladder else if (index < 11) tied else tail;
    }
    var scratch: [experts]f32 = undefined;
    var ids: [10]u32 = undefined;
    var weights: [10]f32 = undefined;
    route(ids[0..10], weights[0..10], logits[0..], scratch[0..]);
    for (0..9) |slot| try std.testing.expectEqual(@as(u32, @intCast(slot)), ids[slot]);
    try std.testing.expectEqual(@as(u32, 9), ids[9]); // the kept half of the pair
    // The dropped half of the tie is expert 10: no kept id names it.
    for (ids) |id| try std.testing.expect(id != 10);
}

test "the sum below the clamp minimum is raised to it" {
    // 17 000 equal logits put every probability under `sum_minimum`.
    var logits: [17_000]f32 = @splat(0.0);
    var scratch: [17_000]f32 = undefined;
    var ids: [1]u32 = undefined;
    var weights: [1]f32 = undefined;
    route(ids[0..1], weights[0..1], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expect(weights[0] < 1.0);
    try std.testing.expect(weights[0] > 0.9);
    // The same shape one expert short of the clamp: 1/16 000 is above the minimum.
    var under: [16_000]f32 = @splat(0.0);
    var under_scratch: [16_000]f32 = undefined;
    route(ids[0..1], weights[0..1], under[0..], under_scratch[0..]);
    try std.testing.expectEqual(@as(f32, 1.0), weights[0]);
}

test "an empty k writes nothing" {
    var logits: [4]f32 = .{ 1.0, 4.0, 2.0, 3.0 };
    var scratch: [4]f32 = undefined;
    var ids: [0]u32 = .{};
    var weights: [1]f32 = .{unwritten};
    route(ids[0..], weights[0..0], logits[0..], scratch[0..]);
    const left: u32 = @bitCast(weights[0]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), left); // the slot it was not given stays
    try std.testing.expect(scratch[1] > scratch[3]); // 4.0 outranks 3.0
    try std.testing.expect(scratch[3] > scratch[2]); // and 3.0 outranks 2.0
}
