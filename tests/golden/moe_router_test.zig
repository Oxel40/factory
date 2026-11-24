//! The MoE router golden: the two cases of `tests/golden/ops/router.bin`, each of them one token's
//! gating of 512 expert logits, handed to `src/ops/router.zig` whole and compared with the expert
//! ids and the weights ggml wrote. The framing of those cases, their byte ranges, the ladder of the
//! crafted case and the checksums of the generated file are pinned in `router_test.zig`; the reader
//! is the second op framing of `sample.zig`, and `compare.zig` gives the value no op can produce.
//! Nothing here reads the model.
//!
//! ggml wrote its bytes under `zig cc -O2 -mno-fma -ffp-contract=off` (its generator's run
//! script),
//! and with no wider SIMD macro defined its softmax exponential is the SSE2 polynomial
//! `ggml_v_expf` (`ggml-cpu/vec.cpp:549`, the `__SSE2__` branch of `ggml_vec_soft_max_f32`).
//! The port takes
//! `@exp` at the same points and keeps every other step of that kernel - the `f64` denominator, the
//! pairwise `f32` sum of each group of four, the single `f64` reciprocal that scales the
//! probabilities, and the `f64` sum of the kept weights - and that polynomial is the whole
//! difference between this op and its golden: the ids of both cases match bit for bit, and of the
//! 20 weights the two cases record, 11 come out one or two f32 steps from ggml's.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader of the second op framing, and its limits
const compare = @import("compare.zig"); // `unwritten`, the f32 no op here can produce
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`

const router_bin = @embedFile("ops/router.bin");

/// Expert logits one case holds, and the experts its gating keeps. Units: experts. The two counts
/// each case's header declares, and what `tests/golden/ops/README.md` records for `qwen4exp`.
const expert_count: u32 = 512;
const experts_used: u32 = 10;

/// The largest difference this op is allowed against its golden cases, in f32 ulps per
/// weight. It is
/// the measured worst of the two cases, not a round number: the model case reaches 1 ulp at slot 1
/// (expert 35, whose probability ggml's polynomial put 1 ulp above `@exp`'s) and the crafted case 2
/// ulps at slot 1 (expert 1). Eleven of the 20 recorded weights differ at all, and the mask below
/// names the slots they sit in; the other nine match bit for bit.
const router_ulp_max: u32 = 2;

/// The slots of a case whose weight the two exponentials disagree about, as a bit mask over slot
/// numbers: the model case disagrees at slots 1, 3, 4, 7 and 9, the crafted case at slots 0, 1, 3,
/// 4, 7 and 9. Every one of them is a weight `@exp` and `ggml_v_expf` put a step apart before the
/// division; no slot of either case is further than `router_ulp_max`.
const model_moved_slots: u16 = (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 9);
const crafted_moved_slots: u16 = model_moved_slots | (1 << 0);

const unwritten = compare.unwritten;

/// What one comparison of an op's weights against a golden output section reports.
const Report = struct {
    differing_weights: u32,
    worst_ulp: u32,
    worst_slot: u32,
    moved_slots: u16,
    total_made: f64,
};

fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps two values sit apart on the bit line. A NaN - an output slot the
/// op left unwritten - sits four billion steps from any finite value, so it is never inside a bound
/// of two.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one weight's ulp difference sits inside the bound above.
fn within_ulp_bound(difference: u32) bool {
    return difference <= router_ulp_max;
}

/// Test helper: what one weight adds to a report: its share of the sum, the count and mask of the
/// weights that differ, and the worst distance so far. Every comparison of this file routes through
/// `ulp_difference` and this function, so a bound no weight reaches is caught by the mask and the
/// count, not only by the worst value.
fn add_weight(report: *Report, slot: u32, apart: u32, made: f32) void {
    assert(within_ulp_bound(apart)); // a weight outside the bound is reported, not absorbed
    report.total_made += @as(f64, made);
    if (apart == 0) return;
    report.differing_weights += 1;
    report.moved_slots |= @as(u16, 1) << @as(u4, @intCast(slot));
    if (apart > report.worst_ulp) {
        report.worst_ulp = apart;
        report.worst_slot = slot;
    }
}

/// Test helper: the worst ulp difference between the `made.len` weights `made` holds and the f32
/// values `output` holds, slot by slot.
fn compare_weights(made: []const f32, output: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == output.len); // the section the header priced
    var report: Report = .{
        .differing_weights = 0,
        .worst_ulp = 0,
        .worst_slot = 0,
        .moved_slots = 0,
        .total_made = 0.0,
    };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        add_weight(&report, @intCast(index), ulp_difference(value, @bitCast(golden_bits)), value);
    }
    if (report.worst_ulp > router_ulp_max) {
        std.debug.print("router weight[{d}] is {x:0>8}, {d} ulps from the golden\n", .{
            report.worst_slot,
            @as(u32, @bitCast(made[@intCast(report.worst_slot)])),
            report.worst_ulp,
        });
    }
    return report;
}

/// Test helper: the `experts_used` expert ids of a case's second section, as the `u32` the op
/// writes them in. Each is read as the `i32` the file holds, and the assert below is what makes the
/// narrowing total: a negative id would come back as a huge `u32` and agree with nothing.
fn golden_ids(aux: []const u8) [experts_used]u32 {
    assert(aux.len == experts_used * 4); // one i32 per kept expert, as the header prices it
    var ids: [experts_used]u32 = undefined;
    for (0..experts_used) |slot| {
        const signed = std.mem.readInt(i32, aux[@intCast(slot * 4)..][0..4], .little);
        assert(signed >= 0); // an expert number, never a negative index
        ids[slot] = @intCast(signed);
    }
    return ids;
}

/// Test helper: the `slot`th logit of a case's operand section.
fn logit_at(input: []const u8, slot: u32) f32 {
    assert(slot < expert_count); // an expert of this case
    const at = slot * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, input[at..][0..4], .little));
}

/// Test helper: the gating of one case, its logits read out of the file and its two outputs
/// compared with the two sections ggml wrote.
fn gate_case(case: sample.OpCase) !Report {
    try std.testing.expectEqual(expert_count, case.element_count); // the README's expert count
    try std.testing.expectEqual(experts_used, case.aux_count); // and the experts it keeps
    try std.testing.expectEqual(experts_used, case.output_count); // one weight per kept expert
    // A top-k op writes a different count from the one it reads: 10 weights out of 512 logits. That
    // inequality is what the second framing of `sample.zig` leaves to this file to pin.
    try std.testing.expect(case.output_count < case.element_count);
    try std.testing.expectEqual(@as(u64, expert_count) * 4, case.input.len);
    try std.testing.expectEqual(@as(u64, experts_used) * 4, case.aux.len);
    try std.testing.expectEqual(@as(u64, experts_used) * 4, case.output.len);

    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = @splat(unwritten);
    var ids: [experts_used]u32 = @splat(0xFFFF_FFFF); // an id no expert of this case can hold
    var weights: [experts_used]f32 = @splat(unwritten); // a weight the op forgot to write stays
    compare.f32_values(case.input, logits[0..]);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);

    const want = golden_ids(case.aux);
    for (ids, 0..) |id, slot| try std.testing.expectEqual(want[slot], id); // the ids, exactly
    // The ids are distinct experts of this case, which is what makes the two comparisons above
    // about ten different experts and not ten readings of one.
    for (0..experts_used) |first| {
        for (first + 1..experts_used) |second| try std.testing.expect(ids[first] != ids[second]);
        try std.testing.expect(ids[first] < expert_count);
    }
    // The op kept the experts of the largest logits and dropped the rest: every kept expert
    // outranks every dropped one, read off the operand section and not off the ids.
    const tenth = logit_at(case.input, ids[experts_used - 1]);
    for (0..expert_count) |expert| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(expert));
        if (!kept) try std.testing.expect(logit_at(case.input, @intCast(expert)) <= tenth);
    }
    // Every weight was written: an unwritten slot keeps `unwritten`, a NaN, whose bit pattern no
    // weight of either case holds.
    for (weights) |weight| try std.testing.expect(std.math.isFinite(weight));
    return compare_weights(weights[0..], case.output);
}

test "both cases of router.bin gate to the ids ggml chose and within 2 ulps of its weights" {
    const moved = [_]u16{ model_moved_slots, crafted_moved_slots };
    const differing = [_]u32{ 5, 6 };
    const worst_ulp = [_]u32{ 1, 2 };
    const worst_slot = [_]u32{ 1, 1 };
    // The sum of the weights the op wrote, in the order the gating puts them: 1, because the gating
    // divides the kept weights by their own sum, and the two printed values are the measured sums.
    const sums = [_]f64{ 1.000000015, 0.999999961 };
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try walk.next()) |case| : (walked += 1) {
        const report = try gate_case(case);
        try std.testing.expectEqual(moved[walked], report.moved_slots);
        try std.testing.expectEqual(differing[walked], report.differing_weights);
        try std.testing.expectEqual(worst_ulp[walked], report.worst_ulp);
        try std.testing.expectEqual(worst_slot[walked], report.worst_slot);
        try std.testing.expectApproxEqAbs(sums[walked], report.total_made, 1e-9);
        // The bound is the worst of the two cases exactly, so it is neither looser than the
        // measurement nor tighter than the worst weight.
        if (report.worst_ulp > worst_of_both) worst_of_both = report.worst_ulp;
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), walked); // both cases of the file
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // and the walk ended at its end
    try std.testing.expectEqual(router_ulp_max, worst_of_both);
}

test "the crafted case's tie is decided by the op the way the file records it" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    _ = try walk.next(); // the model case, whose 512 probabilities all differ from each other
    const crafted = try walk.next() orelse return error.TestUnexpectedResult;
    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = undefined;
    var ids: [experts_used]u32 = undefined;
    var weights: [experts_used]f32 = undefined;
    compare.f32_values(crafted.input, logits[0..]);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    // Experts 9 and 10 hold the same logit (`router_test.zig` pins those bytes), so the op's own
    // probabilities for them are equal, and the tenth slot went to the lower index of the pair.
    const ninth = logits[9];
    try std.testing.expectEqual(ninth, logits[10]);
    try std.testing.expectEqual(@as(u32, 9), ids[experts_used - 1]);
    var kept_tied: u32 = 0;
    for (ids) |id| kept_tied += @intFromBool(id == 9 or id == 10);
    try std.testing.expectEqual(@as(u32, 1), kept_tied); // one of the pair kept, the other dropped
    try std.testing.expectEqual(@as(u32, 9), golden_ids(crafted.aux)[experts_used - 1]);
}

test "the op's ids are the same ten experts whichever order its slots are asked in" {
    // The two cases agree on nothing but their counts, so a case's ten ids are a fact about that
    // case's logits: asking for more slots than ten keeps going down the same list, and asking for
    // fewer takes its front.
    var logits: [expert_count]f32 = undefined;
    compare.f32_values(router_bin[16..2064], logits[0..]); // the model case's operand section
    var scratch: [expert_count]f32 = undefined;
    var ten_ids: [experts_used]u32 = undefined;
    var ten_weights: [experts_used]f32 = undefined;
    ops.route(ten_ids[0..], ten_weights[0..], logits[0..], scratch[0..]);
    var scratch_more: [expert_count]f32 = undefined;
    var more_ids: [14]u32 = undefined;
    var more_weights: [14]f32 = undefined;
    ops.route(more_ids[0..14], more_weights[0..14], logits[0..], scratch_more[0..]);
    for (0..experts_used) |slot| try std.testing.expectEqual(ten_ids[slot], more_ids[slot]);
    // The eleventh to fourteenth experts are new ones, and each is below the tenth.
    for (experts_used..14) |slot| {
        try std.testing.expect(more_ids[slot] < expert_count);
        try std.testing.expect(more_weights[slot] <= more_weights[slot - 1]);
    }
    var scratch_one: [expert_count]f32 = undefined;
    var one_id: [1]u32 = undefined;
    var one_weight: [1]f32 = undefined;
    ops.route(one_id[0..1], one_weight[0..1], logits[0..], scratch_one[0..]);
    try std.testing.expectEqual(ten_ids[0], one_id[0]);
    try std.testing.expectEqual(@as(f32, 1.0), one_weight[0]); // one expert divided by itself
}

test "the ulp distance counts f32 steps, and the bound sits between 2 and 3 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_2: f32 = @bitCast(@as(u32, 0x3F80_0002));
    const up_3: f32 = @bitCast(@as(u32, 0x3F80_0003));
    try std.testing.expectEqual(@as(u32, 2), ulp_difference(one, up_2));
    try std.testing.expectEqual(@as(u32, 3), ulp_difference(one, up_3));
    try std.testing.expect(within_ulp_bound(2));
    try std.testing.expect(!within_ulp_bound(3));
    // A weight at the scale of the golden's - 0.16, the largest of the model case - is 2 ulps from
    // the golden when its bits move by two steps of its own binade, which is what makes the bound a
    // statement about every slot and not about the largest one alone.
    const weight: f32 = 0.164161116; // the model case's first weight, bits 0x3E28_5107
    const weight_2: f32 = @bitCast(@as(u32, @bitCast(weight)) + 2);
    try std.testing.expectEqual(@as(u32, 2), ulp_difference(weight_2, weight));
    try std.testing.expect(within_ulp_bound(ulp_difference(weight_2, weight)));
    // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) is billions of
    // steps away, so a weight the op never wrote is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expect(!within_ulp_bound(ulp_difference(nan, one)));
}
