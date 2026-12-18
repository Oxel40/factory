//! One query token's gated dense attention over the keys it has cached: the dense attention
//! layer of Qwen3.8-Flash-Next, the graph build_layer_attn of src/models/qwen4exp.cpp builds --
//! its `kq_scale`, its `ggml_sigmoid` gate and the `ggml_mul` after it. The recorded bytes of one
//! token of it are tests/golden/ops/dense_attn.bin, whose generated document
//! tests/golden/ops/README.md states the shapes of a case -- 24 query heads onto 2 KV heads of
//! 256 elements, in groups of 12 -- and this op follows them.
//!
//! The arithmetic runs in the order tests/golden/dense_attn_test.zig re-derives the recorded
//! cases, because tests/golden/ops/README.md records that a plain-f32 version of it sits up to
//! 3984 ulps from ggml's bytes: scores accumulate `total += q[e] * k[e]` in element order over
//! f32, then `total * scale + mask[r]`, as ggml_compute_forward_soft_max_f32 of ggml-cpu/ops.cpp
//! does; the softmax subtracts a row maximum started at `-INFINITY` and sums the exponentials in
//! `ggml_float` (ggml_vec_soft_max_f32 of ggml-cpu/vec.cpp); the values accumulate
//! `total += weight[r] * v[r][e]` in key order, ggml_vec_mad_f32 of ggml-cpu/vec.h; and the gate
//! is `total * (1 / (1 + exp(-gate[e])))`, ggml_vec_sigmoid_f32 of the same header.

const std = @import("std");
const expf = @import("exp.zig").expf;
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of `attention`: every one is a shape the caller handed, not a value in the tensors.
pub const AttentionError = error{
    /// `head_elements` is 0, and every count below divides by it.
    HeadElementsInvalid,
    /// `mask` holds no key, so there is nothing to attend to and the sum below is 0.
    NoCachedKeys,
    /// `scores` holds fewer slots than `mask` holds keys, so a score would not fit.
    ScratchTooSmall,
    /// Every mask value is hidden, so the softmax would price `exp(-inf - -inf)`, which is NaN.
    AllKeysMasked,
};

/// Whether `mask` hides every key it names: its largest value is not finite, the case `attention`
/// answers `AllKeysMasked` for. A `mask` of no value names no key to attend, which is hidden too.
pub fn every_key_hidden(mask: []const f32) bool {
    var top: f32 = -std.math.inf(f32); // the largest mask value; a hidden row is -inf
    for (mask) |value| top = @max(top, value);
    return !std.math.isFinite(top); // every key hidden, or one value +inf
}

/// One query token's gated dense attention over `mask.len` cached keys, bit for bit the
/// reference's. `q` is `query_heads` head vectors of `head_elements` elements, `gate` the same
/// shape as `q`, and `out` is written with one value per element of `q`. `k` and `v` are
/// `kv_heads` KV heads, each holding `mask.len` rows of `head_elements` elements. Query head `h`
/// reads KV head `h / (query_heads / kv_heads)`, the mapping tests/golden/ops/README.md records
/// for this model as query heads 0..11 onto KV head 0 and 12..23 onto KV head 1. `scores` is the
/// caller's scratch and needs `mask.len` slots; it holds the last query head's softmax weights
/// when the call returns. `scale` is the `kq_scale` of build_layer_attn, `1.0f /
/// sqrtf(float(key_length))`, exactly 0.0625 for the 256 elements this model records.
///
/// Preconditions: the shapes above, checked by assertion where they come from tensor lengths and
/// by `AttentionError` where a count or a width divides; nothing is written to `out` on an error.
/// Postcondition: every element of `out` is written, and `scores[0 .. mask.len]` holds the
/// weights that priced it, each in 0 .. 1 and summing to 1 up to rounding.
pub fn attention(
    out: []f32,
    q: []const f32,
    gate: []const f32,
    k: []const f32,
    v: []const f32,
    mask: []const f32,
    scores: []f32,
    scale: f32,
    head_elements: u32,
) AttentionError!void {
    if (head_elements == 0) return error.HeadElementsInvalid; // every count below divides by it
    const elements: u64 = @intCast(head_elements); // one head of `q`, `k`, `v` or `gate`
    const keys: u64 = @intCast(mask.len); // the cached key rows this token reads
    if (keys == 0) return error.NoCachedKeys; // with no key the sum below is 0 and its assert fires
    if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key
    if (every_key_hidden(mask)) return error.AllKeysMasked; // every key hidden, or one +inf

    assert(@as(u64, q.len) % elements == 0); // `q` is whole head vectors
    const query_heads: u64 = @divTrunc(@as(u64, q.len), elements); // 24 for the recorded case
    const row_elements: u64 = keys * elements; // one KV head's rows, stacked
    assert(@as(u64, k.len) == @as(u64, v.len)); // `k` and `v` are the same shape
    assert(@as(u64, k.len) % row_elements == 0); // `k` and `v` are whole KV heads
    const kv_heads: u64 = @divTrunc(@as(u64, k.len), row_elements); // 2 for the recorded case
    assert(kv_heads > 0); // with no KV head there is no row for any query head
    assert(query_heads % kv_heads == 0); // exact groups, the README's 24 query over 2 KV heads
    assert(@as(u64, out.len) == @as(u64, q.len)); // one output value per element of `q`
    assert(@as(u64, gate.len) == @as(u64, q.len)); // one gate value per output value

    const heads_per_kv: u64 = @divExact(query_heads, kv_heads); // 12 for the recorded case
    const weights = scores[0..keys]; // this head's weights, and nothing past them

    for (0..query_heads) |head| {
        const head_base: u64 = head * elements; // the head's `q`, `gate` and `out` elements
        const kv_base: u64 = (head / heads_per_kv) * row_elements; // its KV head's first row
        var top: f32 = -std.math.inf(f32); // the row maximum starts at -inf
        for (0..keys) |row| {
            const row_base: u64 = kv_base + row * elements; // this key's row in `k`
            var total: f32 = 0; // the dot in f32, over the elements in order
            for (0..elements) |element| {
                total += q[head_base + element] * k[row_base + element];
            }
            weights[row] = total * scale + mask[row]; // the scale before the mask is added
            top = @max(top, weights[row]);
        }
        var sum: f64 = 0; // `ggml_float`: the sum is never f32
        for (0..keys) |row| {
            weights[row] = @exp(weights[row] - top); // the maximum comes off first
            sum += @as(f64, weights[row]); // the exponentials summed in f64, in key order
        }
        assert(sum >= 1.0); // the row holding `top` gives exp(0) = 1, so the divide is real
        const reciprocal: f32 = @floatCast(1.0 / sum); // one narrowing to f32
        for (0..keys) |row| weights[row] *= reciprocal; // the reciprocal reaches every weight
        for (0..elements) |element| {
            var core: f32 = 0; // the weighted sum, ggml_vec_mad_f32 of ggml-cpu/vec.h
            for (0..keys) |row| {
                core += weights[row] * v[kv_base + row * elements + element];
            }
            const index: u64 = head_base + element; // this element of `gate` and `out`
            out[index] = core * (1.0 / (1.0 + expf(-gate[index]))); // sigmoid, then multiply
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no result of the fixtures below can produce: their values are small integers or
/// products of one with a sigmoid, so a slot still carrying this pattern was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the fill for a masked key, `attn_mask_hidden` of tests/golden/gen/dense_attn.c.
const hidden: f32 = -std.math.inf(f32);

/// Test helper: the fixture every one-head case shares, at `scale` 0.25 the score of `q_pair`.
const width_two: u32 = 2; // the fixture's `head_elements`, in elements
const q_pair: [2]f32 = .{ 3, 1 }; // one query head
const k_row: [2]f32 = .{ 1, 2 }; // one key row of one KV head
const v_row: [2]f32 = .{ 4, -2 }; // the value row that key reads
const mask_read: [1]f32 = .{0}; // one key, and no mask on it
const gate_zero_pair: [2]f32 = @splat(0); // sigmoid(0) is 0.5 exactly

test "one key answers that key's value times the sigmoid of its gate" {
    const gate_pair: [2]f32 = .{ 0, -2 }; // the second element's gate is not 0
    var scores: [4]f32 = @splat(unwritten); // twice the scratch the call needs
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_pair[0..2],
        k_row[0..2],
        v_row[0..2],
        mask_read[0..1],
        scores[0..4],
        0.25,
        width_two,
    );
    // One visible key: weight exp(1.25 - 1.25) = 1, not the score 1.25 = 0x3FA0_0000.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(scores[0])));
    // out is `v` times the gate's sigmoid, element by element: 4 * 0.5 and -2 times sigmoid(-2).
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0xBE_74_20A9), @as(u32, @bitCast(out[1])));
    try expect(!std.math.isNan(out[1]) and out[1] != v_row[1]); // the gate moved it off `v`
    for (1..4) |slot| try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(scores[slot])));
    for (out) |value| try expect(!std.math.isNan(value)); // every output slot was written
}

test "equal scores average the values of the key rows that head reads" {
    // Four identical key rows of one KV head: the answer is the mean of the values, at 0.5.
    const k_rows: [8]f32 = .{ 1, 2, 1, 2, 1, 2, 1, 2 }; // four identical rows
    const v_rows: [8]f32 = .{ 1, 0, 3, 0, 5, 0, 7, 0 }; // their values, first column 1 3 5 7
    const mask_four: [4]f32 = @splat(0); // four keys, none hidden
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..8],
        v_rows[0..8],
        mask_four[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    for (scores) |weight| { // every weight is 0.25
        try expectEqual(@as(u32, 0x3E80_0000), @as(u32, @bitCast(weight)));
    }
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // the second column is 0
}

test "the row maximum comes off every score before the exponential" {
    // The same rows at scores of 1e8 instead of 5: the subtraction leaves exp(0) = 1 each.
    const q_big: [2]f32 = .{ 10000, 0 }; // 10000 * 10000 is 1e8, exact in f32
    const k_rows: [8]f32 = .{ 10000, 1, 10000, 1, 10000, 1, 10000, 1 };
    const v_rows: [8]f32 = .{ 1, 0, 3, 0, 5, 0, 7, 0 };
    const mask_four: [4]f32 = @splat(0);
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_big[0..2],
        gate_zero_pair[0..2],
        k_rows[0..8],
        v_rows[0..8],
        mask_four[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    for (scores) |weight| { // the weights are 0.25 again
        try expectEqual(@as(u32, 0x3E80_0000), @as(u32, @bitCast(weight)));
    }
    // The same mean as the flat case, at the same gate.
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // What the subtraction is for: `exp` of the score itself overflows f32.
    const raw: f32 = 1.0e8;
    try expect(std.math.isInf(@exp(raw)));
}

test "a key masked with minus infinity changes nothing" {
    // Two of four keys hidden, their value rows 100 and 200: unmasked the answer is 94.4.
    const k_four: [8]f32 = .{ 1, 2, 1, 2, 2, 0, 3, 0 }; // rows 2 and 3 have larger dots
    const v_four: [8]f32 = .{ 1, 0, 3, 0, 100, 0, 200, 0 }; // and values that would move the mean
    const mask_half: [4]f32 = .{ 0, 0, hidden, hidden }; // the model's own fill for a hidden key
    const k_two: [4]f32 = .{ 1, 2, 1, 2 };
    const v_two: [4]f32 = .{ 1, 0, 3, 0 };
    const mask_two: [2]f32 = @splat(0);
    var scores: [4]f32 = @splat(unwritten);
    var wide: [2]f32 = @splat(unwritten);
    var short: [2]f32 = @splat(unwritten);
    try attention(
        wide[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_four[0..8],
        v_four[0..8],
        mask_half[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    try attention(
        short[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_two[0..4],
        v_two[0..4],
        mask_two[0..2],
        scores[0..2],
        1.0,
        width_two,
    );
    for (wide, short) |one, other| { // the two answers are the same bits
        try expectEqual(@as(u32, @bitCast(one)), @as(u32, @bitCast(other)));
    }
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(wide[0]))); // (1+3)/2 = 2, at gate 0.5
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(wide[1])));
    // The hidden rows end up with weight 0 and the visible ones with 0.5.
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(scores[0]))); // 0.5
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(scores[1])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[2])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[3])));
    try expect(k_four[4] != k_four[0] and v_four[4] != v_four[0]);
}

test "query head h reads KV head h divided by the heads per KV head" {
    // A fold that took the remainder instead of the quotient pairs head 0 with head 2.
    const q_heads: [8]f32 = @splat(1); // every query head the same vector
    const k_heads: [4]f32 = .{ 1, 0, 0, 2 }; // KV head 0's row, then KV head 1's row
    const v_heads: [4]f32 = .{ 2, 0, 0, 4 }; // the value row each group reads
    const gate_heads: [8]f32 = @splat(0);
    var scores: [1]f32 = @splat(unwritten);
    var out: [8]f32 = @splat(unwritten);
    try attention(
        out[0..8],
        q_heads[0..8],
        gate_heads[0..8],
        k_heads[0..4],
        v_heads[0..4],
        mask_read[0..1],
        scores[0..1],
        1.0,
        width_two,
    );
    // Heads 0 and 1 read KV head 0 and answer 2 * 0.5, 0; heads 2 and 3 read KV head 1 and
    // answer 0, 4 * 0.5: what reaches `out` is the value row of the KV head the mapping picked.
    const expected = [_]u32{
        0x3F80_0000, 0x0000_0000, 0x3F80_0000, 0x0000_0000, // heads 0 and 1
        0x0000_0000, 0x4000_0000, 0x0000_0000, 0x4000_0000, // heads 2 and 3
    };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(scores[0])));
}

test "a zero head width, no keys, a short scratch and a hidden row are refused, and 1 answers" {
    // The two rows differ in both operands: the wrong row answers a different value.
    const k_rows: [4]f32 = .{ 1, 0, 0, 1 };
    const v_rows: [4]f32 = .{ 2, 0, 0, 4 };
    const mask_two: [2]f32 = @splat(0); // two keys, neither hidden
    const mask_hidden: [2]f32 = .{ hidden, hidden }; // two keys, both hidden
    const mask_part: [2]f32 = .{ 0, hidden }; // two keys, one of them hidden
    const no_keys: [0]f32 = .{}; // no key at all, for `mask`
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);

    // The head width is the first guard: this call has an empty `mask` as well.
    try expectError(error.HeadElementsInvalid, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        0,
    ));
    // The key count comes next: a mask scan that ran first would answer `AllKeysMasked`.
    try expectError(error.NoCachedKeys, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        width_two,
    ));
    // One slot short of the two keys this call declares, and `k_rows` is short too.
    try expectError(error.ScratchTooSmall, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_two[0..2],
        scores[0..1],
        1.0,
        width_two,
    ));
    // The same short scratch with every key hidden: the scratch guard runs before the mask scan.
    try expectError(error.ScratchTooSmall, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_hidden[0..2],
        scores[0..1],
        1.0,
        width_two,
    ));
    // A refusal writes nothing: `out` still holds the unwritten pattern.
    for (out) |value| try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_part[0..2],
        scores[0..2],
        1.0,
        width_two,
    );
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    try expectError(error.AllKeysMasked, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_hidden[0..2],
        scores[0..4],
        1.0,
        width_two,
    ));
    // The smallest legal shape: the dot is 2 * 3 = 6, the score at `scale` 0.5 is 3.
    const one_element: [1]f32 = .{2};
    const one_key: [1]f32 = .{3};
    const one_value: [1]f32 = .{7};
    const gate_zero_one: [1]f32 = .{0}; // sigmoid(0) is 0.5
    var one_scores: [1]f32 = @splat(unwritten);
    var one_out: [1]f32 = @splat(unwritten);
    try attention(
        one_out[0..1],
        one_element[0..1],
        gate_zero_one[0..1],
        one_key[0..1],
        one_value[0..1],
        mask_read[0..1],
        one_scores[0..1],
        0.5,
        1,
    );
    try expectEqual(@as(u32, 0x4060_0000), @as(u32, @bitCast(one_out[0]))); // 3.5
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(one_scores[0]))); // weight 1
    // The last legal call above wrote both slots of `out`.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // An exhaustive switch: the four names above are the whole of the op's error set.
    attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        width_two,
    ) catch |err| switch (err) {
        error.HeadElementsInvalid => {},
        error.NoCachedKeys => {},
        error.ScratchTooSmall => {},
        error.AllKeysMasked => {},
    };
}
