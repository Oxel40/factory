//! The MoE router of one token: the gating `build_moe_ffn` builds
//! (`src/llama-graph.cpp:2043-2144`), the branch the model selects at
//! `src/models/qwen4exp.cpp:1001`. The 512 expert logits of one token come in as they come out of
//! `ggml_mul_mat` of `blk.0.ffn_gate_inp.weight`; the `k` experts of the largest softmax
//! probability go out as ids, with their weights divided by their own sum.
//!
//! The order is the order of that function, and every rounding step of it is kept, because the
//! golden of `tests/golden/ops/router.bin` was written by ggml doing exactly this: the softmax
//! (`ggml_soft_max`, `ggml-cpu/ops.cpp:5584`) over all 512 logits, its probabilities then sorted
//! descending by `ggml_argsort_top_k` (`ggml.c:5441`, the CPU kernel at
//! `ggml-cpu/ops.cpp:8489-8521`), the kept probabilities read out of them (`ggml_get_rows`, which
//! only copies), their sum (`ggml_sum_rows` -> `ggml_vec_sum_f32`, `ggml-cpu/vec.h:1495`), that
//! sum clamped to `sum_minimum` (`ggml_clamp`), and each weight divided by it (`ggml_div`).
//! There is no scale step and no group path: the model's `ffn_gate_inp.weight` has no
//! `scale` tensor (tests/golden/ops/README.md), and its `expert_groups` is 1
//! (`tests/golden/gen/ops.c:820`).
//!
//! Two of those steps round in wider precision than the values they return, and both are kept
//! here because the kernel performs them: `ggml_float` is `double` (`ggml-cpu/vec.h:15`), so the
//! softmax's denominator adds each group of four exponentials in `f32` and accumulates those
//! groups in `f64` (the SSE2 branch of `ggml_vec_soft_max_f32`, `ggml-cpu/vec.cpp:552-566`), and
//! `1/total` is a `f64` reciprocal narrowed once before it scales the probabilities; and the sum
//! of the kept weights is an `f64` accumulation narrowed once. The golden cannot see that first
//! step: an `f64` sum of the four exponentials of each group leaves every probability recomputed
//! from its logits and all 20 of its recorded weights bit-identical, so the four-logit softmax
//! test below is what pins it. What a port cannot keep is the exponential itself: the SIMD
//! branches take `ggml_v_expf` (`ggml-cpu/vec.h:1278` for the `__m128` overload), a polynomial,
//! and this file takes `@exp`. The golden test measures how far the two answers sit apart and
//! pins that number.

const std = @import("std");
const assert = std.debug.assert;

/// The smallest the sum of the kept weights may be before the division: the `min` of the
/// `ggml_clamp` that `build_moe_ffn` puts on the row sum (`src/llama-graph.cpp:2141`), the value
/// `router_sum_minimum` of `tests/golden/gen/ops.c:751` writes into the golden's generator. It is
/// exactly 2^-14, so the clamp only binds when the kept weights are smaller than one part in
/// 16 384 each, which needs more experts than the model has. Units: probability.
pub const sum_minimum: f32 = 0.00006103515625;

/// The MoE gating of one token, with no allocation.
///
/// `logits` is one expert logit per expert, in expert order; `scratch` is the op's workspace and
/// holds the softmax probability of every expert while the gating runs, so it costs
/// `logits.len` values and leaves `scratch` spent: the probability of a kept expert is replaced by
/// `-inf` once that expert has been picked, so the same expert cannot be picked twice. `ids`
/// receives the experts the descending argsort puts first, `ids.len` of them, and `weights` the
/// normalized weight of each, both in that same order.
///
/// A tie is broken towards the lower expert index: `ggml_argsort_top_k` sorts by the comparator
/// `data[a] > data[b]` (`cmp_argsort` in `ggml-cpu/ops.cpp:8478-8487`), which leaves two equal
/// probabilities unordered with respect to each other, and the golden's crafted case keeps the
/// lower of its tied pair (`tests/golden/ops/README.md`: of experts 9 and 10 it keeps 9).
///
/// The shapes are asserted: one id and one weight per kept expert, one probability of `scratch`
/// per logit, and no more kept experts than there are logits. `logits` holds at least one value -
/// a token of a model with no experts has no gating to do.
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
/// `ggml_compute_forward_soft_max_f32` (`ggml-cpu/ops.cpp:5584-5693`) with no mask, no sink and a
/// scale of 1: the largest logit, then `exp(logit - top)` for each expert, then every probability
/// scaled by the reciprocal of their total. The total is an `f64` (`ggml_float`,
/// `ggml-cpu/vec.h:15`) that each group of four exponentials reaches as an `f32` sum, because the
/// SSE2 branch of `ggml_vec_soft_max_f32` (`ggml-cpu/vec.cpp:552-566`) adds a vector of four with
/// two pairwise adds before its lanes are folded into the accumulator; the tail of fewer than four
/// reaches it one value at a time, as the scalar loop at `ggml-cpu/vec.cpp:594-598` does.
fn soft_max(logits: []const f32, scratch: []f32) void {
    assert(scratch.len == logits.len);
    var top: f32 = -std.math.inf(f32); // the start of `ggml_vec_max_f32` (vec.h:1541)
    for (logits) |value| top = @max(top, value);
    var total: f64 = 0.0;
    const count: u64 = @intCast(logits.len); // the length both slices are asserted to share
    var index: u64 = 0;
    while (index + 3 < count) : (index += 4) {
        const first = @exp(logits[index] - top);
        const second = @exp(logits[index + 1] - top);
        const third = @exp(logits[index + 2] - top);
        const fourth = @exp(logits[index + 3] - top);
        scratch[index] = first;
        scratch[index + 1] = second;
        scratch[index + 2] = third;
        scratch[index + 3] = fourth;
        total += @floatCast((first + second) + (third + fourth));
    }
    while (index < count) : (index += 1) {
        const value = @exp(logits[index] - top);
        scratch[index] = value;
        total += @as(f64, value);
    }
    assert(total >= 1.0); // the expert that holds `top` contributes exp(0) = 1
    const scale: f32 = @floatCast(1.0 / total); // `sum = 1.0/sum` (ops.cpp:5682), then a f32 scale
    for (scratch) |*probability| {
        // `ggml_vec_scale_f32`'s scalar loop (vec.h:763) multiplies every probability by the scale
        const scaled = probability.* * scale;
        probability.* = scaled;
        assert(scaled >= 0.0 and scaled <= 1.0); // Postcondition: a probability, not a raw exp.
    }
}

/// The `ids.len` experts of the largest probability, in the order `ggml_argsort_top_k` puts them:
/// descending, and - because `cmp_argsort`'s `data[a] > data[b]` says nothing about two equal
/// values, and the golden's crafted case keeps the lower index of its tied pair - the lower index
/// first. `probabilities` is `scratch` after `soft_max`; the slot a pick takes is spent by writing
/// `-inf` into it, a value no probability holds, so a later pick cannot take it again.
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

/// `norm_w` of `build_moe_ffn` (`src/llama-graph.cpp:2137-2144`): the sum of the kept weights,
/// clamped to `sum_minimum`, and each weight divided by the result. The sum accumulates in `f64`
/// and narrows once, as `ggml_vec_sum_f32` does (`ggml-cpu/vec.h:1495-1502`); the clamp's maximum
/// is `INFINITY`, so only its minimum can move the value.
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
    // The one expert is kept, so its probability is the only one the gating spent.
    try std.testing.expect(std.math.isNegativeInf(one[0]));

    var equal: [8]f32 = @splat(2.0);
    var equal_scratch: [8]f32 = undefined;
    var ids: [4]u32 = undefined;
    var weights: [4]f32 = undefined;
    route(ids[0..4], weights[0..4], equal[0..8], equal_scratch[0..8]);
    for (ids, 0..) |id, index| try std.testing.expectEqual(@as(u32, @intCast(index)), id);
    try std.testing.expectEqual(@as(f32, 0.25), weights[0]);
    try std.testing.expectEqual(@as(f32, 0.25), weights[3]);

    // Seven equal logits: the four-at-a-time loop takes slots 0 to 3 and the remainder loop the
    // three behind them, so the shortest input that reaches both leaves seven of them.
    const seven: [7]f32 = @splat(1.0);
    var seven_scratch: [7]f32 = undefined;
    soft_max(seven[0..], seven_scratch[0..]);
    for (seven_scratch) |probability| {
        try std.testing.expectEqual(@as(f32, 0.14285715), probability); // one seventh of the total
    }
}

test "a group of four exponentials reaches the denominator as an f32 sum" {
    // The shortest input whose probabilities the two shapes of the denominator disagree about. The
    // vector shape - two pairwise `f32` adds, the group then widened into the `f64` accumulator -
    // gives the four values below; widening each of the four exponentials to `f64` before adding
    // it leaves the sum exact and moves all four probabilities by one ulp, to 0x3e331324 for the
    // experts at logit 0 and 0x3ef3634a for the one at logit 1.
    const four: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 };
    var probabilities: [4]f32 = undefined;
    soft_max(four[0..], probabilities[0..]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[0]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[1]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[2]);
    try std.testing.expectEqual(@as(f32, 0.47536692), probabilities[3]);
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
        // A kept slot is spent and a dropped slot keeps its probability: exactly one of them.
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
    // The crafted ladder of the golden: nine steps down from 10, one rung shared by experts 9 and
    // 10 at 7.75, then a tail below it. The pair's probabilities are bit-equal.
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
    // 17 000 equal logits put every probability at 1/17 000, under `sum_minimum`, so keeping one
    // expert divides by the minimum and not by that probability: the weight comes out below 1.
    var logits: [17_000]f32 = @splat(0.0);
    var scratch: [17_000]f32 = undefined;
    var ids: [1]u32 = undefined;
    var weights: [1]f32 = undefined;
    route(ids[0..1], weights[0..1], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expect(weights[0] < 1.0);
    try std.testing.expect(weights[0] > 0.9);
    // The same shape one expert short of the clamp: 16 000 equal logits, so 1/16 000 is above the
    // minimum and the weight is 1.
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
    // The probabilities are still the softmax of the four logits.
    try std.testing.expect(scratch[1] > scratch[3]); // 4.0 outranks 3.0
    try std.testing.expect(scratch[3] > scratch[2]); // and 3.0 outranks 2.0
}
