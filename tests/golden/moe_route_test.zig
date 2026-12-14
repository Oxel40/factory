//! The layer-0 MoE routing of the M3 reference run's first token, `hc_init.bin`. The file
//! `moe_route_hc_init_0.bin` holds what this product's own `app forward --check` route answers in
//! block 0: the router logits that `hc_init.bin`'s first hyper-connection stream produces through
//! `blk.0.ffn_gate_inp.weight`, the expert ids the gating keeps, and the weights it gives them. It
//! is this build's own pinned regression line, not the reference's answer; the two cases of
//! `tests/golden/ops/router.bin` draw their logits from the router weight tensor and from a crafted
//! ladder tied at the top-10 boundary.
const std = @import("std");
const assert = std.debug.assert;
const ops = @import("ops");
const sample = @import("sample.zig");

const routing = @embedFile("moe_route_hc_init_0.bin");

/// Experts the router scores, and how many of them the gating keeps. Both are the real model's
/// numbers: `inspect` answers `expert_count = 512` and `expert_used_count = 10`. Units: experts.
const expert_count: u64 = 512;
const experts_used: u64 = 10;

/// The three sections of the file, in the order the dump wrote them. Units: bytes.
const logits_from: u64 = 0;
const ids_from: u64 = expert_count * sample.f32_bytes_per_element;
const weights_from: u64 = ids_from + experts_used * 4; // one `i32` per kept expert
const file_bytes: u64 = weights_from + experts_used * sample.f32_bytes_per_element;

/// The ten experts block 0 keeps, in the descending order the gating puts them, and the ten weights
/// it gives them. These are the numbers the `ffn 0 route` line of `app forward --check` prints.
const recorded_ids = [_]u32{ 481, 37, 140, 417, 325, 265, 343, 310, 51, 26 };
const recorded_weights = [_]f32{
    0.10165681689977646, 0.10108190774917603, 0.10019292682409286, 0.1001489982008934,
    0.09974377602338791, 0.09960736334323883, 0.09958447515964508, 0.0994439572095871,
    0.09930365532636642, 0.09923609346151352,
};

/// The expert the gating dropped with the highest logit: it sits just below the tenth kept one, so
/// the top-k boundary this record sits on is pinned from both sides.
const highest_dropped: u64 = 47;

/// A weight no softmax of these logits produces, so a slot the op left alone cannot match by luck.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

fn logit_at(at: u64) f32 {
    assert(at < expert_count); // an expert of this record
    const from = logits_from + at * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, routing[from..][0..4], .little));
}

fn id_at(at: u64) u32 {
    assert(at < experts_used); // one of the kept slots
    const from = ids_from + at * 4;
    const signed = std.mem.readInt(i32, routing[from..][0..4], .little);
    assert(signed >= 0); // an expert number, never a negative index
    return @intCast(signed);
}

/// The softmax over the kept logits, divided by its own sum, recomputed in f64 from the file's
/// logits. These ten lie between 0.017 and 0.042, so every term sits near 1 and no shift is
/// needed. It matches the recorded weight to far less than one f32 step, so the record's weights
/// follow from its own logits rather than being a number this file carries along.
fn kept_weight(slot: u64) f32 {
    assert(slot < experts_used);
    var total: f64 = 0;
    for (0..experts_used) |at| total += @exp(@as(f64, logit_at(id_at(at))));
    assert(total > 10); // ten terms, each above exp(0) = 1
    return @floatCast(@exp(@as(f64, logit_at(id_at(slot)))) / total);
}

comptime {
    assert(routing.len == file_bytes); // three sections, no header and no padding
    assert(experts_used < expert_count); // the gating keeps a part of the experts
    assert(routing.len == (expert_count + 2 * experts_used) * sample.f32_bytes_per_element);
}

test "the record is logits, ids and weights, and its bytes are the ones it was measured from" {
    assert(routing.len == 2_128);
    assert(ids_from == 2_048); // the logits section is one f32 per expert
    assert(weights_from == 2_088); // and the ids section one i32 per kept expert
    assert(recorded_ids[0] != recorded_ids[experts_used - 1]); // the record is not ten copies
    assert(sample.checksum(routing) == 0xE050_CBCD_0A85_5CE5); // the whole dump, byte for byte
    assert(sample.checksum(routing[logits_from..ids_from]) == 0x5167_9C00_F09D_4A72);
    assert(sample.checksum(routing[ids_from..weights_from]) == 0x6AA7_744A_D3AC_BD28);
    assert(sample.checksum(routing[weights_from..file_bytes]) == 0x7EF6_08E9_5B6D_E54F);
    for (0..expert_count) |at| {
        assert(@abs(logit_at(at)) < 1e30); // finite, and far from a f32 overflow
    }
    for (0..experts_used) |slot| {
        assert(id_at(slot) == recorded_ids[slot]); // the order the file itself lists them in
        assert(id_at(slot) < expert_count); // and every kept id names an expert of this model
    }
}

test "the op gates these logits to the ten experts the record names" {
    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = @splat(unwritten);
    var ids: [experts_used]u32 = @splat(0xFFFF_FFFF); // an id no expert of this model can hold
    var weights: [experts_used]f32 = @splat(unwritten); // a weight the op forgot to write stays
    for (0..expert_count) |at| logits[at] = logit_at(at);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    for (ids, 0..) |id, slot| {
        assert(id == recorded_ids[slot]); // the `ffn 0 route` line's order, expert by expert
        assert(id < expert_count);
    }
    for (0..experts_used - 1) |first| {
        for (first + 1..experts_used) |second| assert(ids[first] != ids[second]); // kept once
        assert(weights[first] > weights[first + 1]); // ten different probabilities, so strictly
    }
    for (weights, 0..) |weight, slot| {
        assert(weight == recorded_weights[slot]); // this product's own answer, bit for bit
        assert(weight > 0 and weight < 1);
    }
}

test "the ten kept experts are the ten highest logits of the record" {
    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = undefined;
    var ids: [experts_used]u32 = undefined;
    var weights: [experts_used]f32 = undefined;
    for (0..expert_count) |at| logits[at] = logit_at(at);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    const tenth = logits[@intCast(ids[experts_used - 1])];
    var above_the_tenth: u32 = 0;
    var dropped_highest: f32 = -std.math.inf(f32); // no dropped logit seen by the scan yet
    for (0..expert_count) |expert| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(expert));
        if (!kept) above_the_tenth += @intFromBool(logits[expert] > tenth);
        if (!kept) dropped_highest = @max(dropped_highest, logits[expert]);
    }
    assert(above_the_tenth == 0); // nothing outside the ten outranks the tenth
    assert(logits[highest_dropped] == dropped_highest); // the const names that dropped logit
    assert(logits[highest_dropped] < tenth); // and the best dropped expert is strictly below it
    for (0..experts_used - 1) |at| {
        assert(logits[@intCast(recorded_ids[at])] > logits[@intCast(recorded_ids[at + 1])]);
    }
}

test "the recorded weights are the softmax of the kept logits over their own sum" {
    var total: f64 = 0;
    for (0..experts_used) |slot| {
        const made = kept_weight(slot);
        try std.testing.expectApproxEqAbs(@as(f64, recorded_weights[slot]), @as(f64, made), 1e-7);
        assert(made > 0); // a probability over a positive sum
        assert(made < 1); // and one of ten, none of which holds the whole sum
        total += @as(f64, recorded_weights[slot]);
    }
    try std.testing.expectApproxEqAbs(total, 1.0, 1e-6); // their own sum divides them out
}
