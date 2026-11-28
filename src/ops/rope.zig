//! mRoPE: the rotation one attention layer gives the query and the key of one token, the port
//! of `ggml_rope_multi` in `GGML_ROPE_TYPE_IMROPE` mode. Only the first `n_rot` dimensions of a
//! head turn, and which of a token's four position ids a dimension turns by is decided by the
//! interleaved sections of `ggml_mrope_cache_init`; the dimensions past `n_rot` come back as
//! they went in. A pair's `theta` is its running product and the pair is combined in ggml's
//! order, so the two cases of `tests/golden/ops/mrope.bin` are reproduced and not approximated.

const std = @import("std");
const assert = std.debug.assert;

/// The nine parameters of one rope call: those `ggml_rope_multi` is given and
/// `tests/golden/ops/README.md` records under "mRoPE". `sections` are the model's
/// `qwen4exp.rope.dimension_sections`, `11, 11, 10, 0`, counted in *pairs*.
pub const Parameters = struct {
    n_rot: u32, // dimensions of a head that turn: `qwen4exp.rope.dimension_count`
    sections: [4]u32, // pairs each of the four position ids claims
    freq_base: f32, // `qwen4exp.rope.freq_base`
    freq_scale: f32, // ggml's `freq_scale`, 1 for this model
    ext_factor: f32, // the YaRN extrapolation strength; only its 0 is implemented
    attn_factor: f32, // YaRN's scale on cos and sin, the `mscale` of `rope_yarn`
    beta_fast: f32, // YaRN's ramp bounds: read only by an extrapolated call
    beta_slow: f32,
    n_ctx_orig: u32, // the trained context: read only by an extrapolated call
};

/// The interleaved rotation of one token. Ported from ggml-cpu/ops.cpp, `ggml_rope_multi`.
/// `x` holds `x.len / head_elements` heads of `head_elements` dimensions each -- the query
/// heads of one attention layer, or its key, one token at a time, because ggml rebuilds its
/// `theta` cache per token -- and the result goes to `out`, one value per element of `x`,
/// every one written. `positions` are that token's four mRoPE position ids, one per section.
/// Pair `d` of a head is the dimension pair `(d, d + n_rot / 2)`; the position id it turns by
/// is the one the IMROPE interleave of `ggml_mrope_cache_init` gives the place it holds in a
/// cycle `sections` summed pairs long. A dimension at or past `n_rot` is copied, and the
/// `n_offs` ggml would add is 0 here.
pub fn mrope(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    positions: [4]i32,
    params: Parameters,
) void {
    assert(out.len == x.len); // one output value per input dimension, no more and no fewer
    assert(x.len > 0); // an operand with no dimension has no head to rotate
    assert(head_elements > 0); // the width that divides the operand and prices a head
    assert(@as(u64, x.len) % @as(u64, head_elements) == 0); // whole heads, no partial row
    assert(params.n_rot >= 2); // a rotation turns a pair, never one dimension alone
    assert(params.n_rot % 2 == 0); // ggml's own `n_dims % 2 == 0`
    assert(params.n_rot <= head_elements); // and it stays inside a head: the rest is copied
    const pairs: u64 = @as(u64, params.sections[0]) + @as(u64, params.sections[1]) +
        @as(u64, params.sections[2]) + @as(u64, params.sections[3]);
    assert(pairs <= @as(u64, params.n_rot) / 2); // the cycle length `sect_dims`
    assert(params.sections[0] != 0 or params.sections[1] != 0 or params.sections[2] != 0);
    // ggml refuses four sections that claim no pair of the rotation.
    assert(params.ext_factor == 0.0); // `rope_yarn`'s YaRN branch

    @memcpy(out, x); // ggml's fill loop: a dimension comes through unless the rotation writes it

    // ggml's `theta_scale`, and `mscale`, which `rope_yarn` passes through unchanged.
    const exponent: f32 = -2.0 / @as(f32, @floatFromInt(params.n_rot));
    const theta_scale: f32 = std.math.pow(f32, params.freq_base, exponent);
    const mscale: f32 = params.attn_factor;
    const half: u64 = @as(u64, params.n_rot) / 2; // the partner offset within a head
    const claims = [4]u64{
        @intCast(params.sections[0]),
        @intCast(params.sections[1]),
        @intCast(params.sections[2]),
        @intCast(params.sections[3]),
    };
    // The four `theta` of `ggml_mrope_cache_init`, each stepped by `theta_scale` once per pair:
    // pair `pair` turns by the product as it reaches it, not by a power computed at that pair.
    var theta = [4]f32{
        @floatFromInt(positions[0]),
        @floatFromInt(positions[1]),
        @floatFromInt(positions[2]),
        @floatFromInt(positions[3]),
    };
    var sector: u64 = 0; // the place in the cycle
    var pair: u64 = 0;
    while (pair < half) : (pair += 1) {
        const chosen: f32 = if (sector % 3 == 1 and sector < 3 * claims[1])
            theta[1]
        else if (sector % 3 == 2 and sector < 3 * claims[2])
            theta[2]
        else if (sector % 3 == 0 and sector < 3 * claims[0])
            theta[0]
        else
            theta[3]; // the pair no `sections` entry claims: the extra vision id
        const angle: f32 = params.freq_scale * chosen; // ggml's `theta_interp`
        const cos_theta: f32 = @cos(angle) * mscale;
        const sin_theta: f32 = @sin(angle) * mscale;
        rotate_pair(out, x, head_elements, pair, half, cos_theta, sin_theta);
        sector += 1;
        if (sector == pairs) sector = 0; // the cycle is `sections` summed pairs long
        for (0..4) |index| theta[index] *= theta_scale;
    }
}

/// ggml's `rotate_pairs` for one pair of one token: that pair's cosine and sine applied to the
/// same two dimensions of every head, unfused as the generator compiled them.
fn rotate_pair(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    pair: u64,
    half: u64,
    cos_theta: f32,
    sin_theta: f32,
) void {
    var head: u64 = 0;
    while (head < @as(u64, out.len)) : (head += @as(u64, head_elements)) {
        const low: u64 = head + pair; // `src[0]`
        const high: u64 = low + half; // `src[n_offset]`, the partner at `n_dims / 2`
        const x0: f32 = x[low];
        const x1: f32 = x[high];
        out[low] = x0 * cos_theta - x1 * sin_theta;
        out[high] = x0 * sin_theta + x1 * cos_theta;
    }
}

/// What no call of `mrope` writes for the fixtures below: their inputs are finite and the op
/// only multiplies, adds, and takes a sine and cosine, so a quiet NaN marks an unwritten slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: this model's nine parameters, as `tests/golden/ops/README.md` records them.
const model = Parameters{
    .n_rot = 64,
    .sections = .{ 11, 11, 10, 0 },
    .freq_base = 10_000_000.0,
    .freq_scale = 1.0,
    .ext_factor = 0.0,
    .attn_factor = 1.0,
    .beta_fast = 32.0,
    .beta_slow = 1.0,
    .n_ctx_orig = 262_144,
};

test "a token whose four position ids are all zero comes back exactly as it went in" {
    const x: [512]f32 = blk: {
        var row: [512]f32 = undefined;
        for (0..512) |index| row[index] = @as(f32, @floatFromInt(index)) * 0.125 - 32.0;
        break :blk row;
    };
    var out: [512]f32 = @splat(unwritten);
    mrope(&out, &x, 256, .{ 0, 0, 0, 0 }, model);
    // Every angle is `1.0 * 0.0`, so both products are exact and all 512 values keep their
    // bits.
    for (out, x) |made, given| try std.testing.expectEqual(made, given);
}

test "the sections hand their pairs to the four positions in ggml's interleave" {
    // `sections` of one pair each claim three of the four pairs, so the cycle is three long,
    // and `head_elements` of 16 is not `n_rot`: the pair partner's offset of 4 is `n_rot /
    // 2`.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 1, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const positions = [4]i32{ 0, 3, 7, 11 }; // section 3 claims no pair, so 11 is never used
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, positions, params);
    // Pair 3 sits at place 0 once the cycle wrapped; a cycle of `n_rot / 2` would turn it by
    // 11.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]); // cos 0 is 1 and sin 0 is 0 exactly
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // The two pairs that turn, from the position their section names and the running product.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const one: f32 = 3.0 * scale; // pair 1, section 1's position of 3, stepped once
    const two: f32 = (7.0 * scale) * scale; // pair 2, section 2's position of 7, stepped twice
    for ([_]f32{ one, two }, [_]u32{ 1, 2 }, [_]u32{ 5, 6 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "a pair none of the sections claims turns by the fourth position id" {
    // The cycle is two places, so place 1 falls to 11: the arm no `mrope.bin` case reaches.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 0, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Place 2 wrapped to 0 and is the identity; unwrapped it would take 7 and turn.
    for ([_]u32{ 0, 2 }, [_]u32{ 4, 6 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Without the cap on a section claiming no pair, pair 1 would take position 3.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const once: f32 = 11.0 * scale;
    const thrice: f32 = ((11.0 * scale) * scale) * scale;
    for ([_]f32{ once, thrice }, [_]u32{ 1, 3 }, [_]u32{ 5, 7 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "the cycle of the interleave counts the fourth section's pairs too" {
    // Leave section 3 out of the cycle and pair 2 becomes place 0, takes 0, comes back
    // unmoved.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 0, 1, 1 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Places 0 and 3 open the cycle with section 0's 0, an angle that turns nothing.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Place 1 falls past the empty section 1 to 11; place 2 takes 7 stepped twice.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const extra: f32 = 11.0 * scale;
    const third: f32 = (7.0 * scale) * scale;
    for ([_]f32{ extra, third }, [_]u32{ 1, 2 }, [_]u32{ 5, 6 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "a section's run of places ends at three per claimed pair, not one place later" {
    // Place 3 sits exactly at the `3 * sections[0]` one claimed pair buys, so it falls to 11;
    // a cap of `sector <= 3 * sections[0]` would hold it on the angle-0 position 0.
    const params = Parameters{
        .n_rot = 12,
        .sections = .{ 1, 1, 1, 1 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Pairs 0 and 4 open the cycle with 0; their partners sit `n_rot / 2` = 6 along the head.
    for ([_]u32{ 0, 4 }, [_]u32{ 6, 10 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 12.0);
    const angles = [_]f32{
        3.0 * scale, // place 1, section 1's 3, stepped once
        (7.0 * scale) * scale, // place 2, section 2's 7, stepped twice
        ((11.0 * scale) * scale) * scale, // place 3, which no section claims
    };
    for (angles, [_]u32{ 1, 2, 3 }, [_]u32{ 7, 8, 9 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (12..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "an attention factor other than 1 scales the cosine and the sine of every pair" {
    // `attn_factor` is ggml's `mscale`, on the cosine and sine of this branch too. Every
    // other fixture here and both `mrope.bin` cases carry 1, where the factor cannot be seen.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 1, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 2.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const angles = [_]f32{ 0.0, 3.0 * scale, (7.0 * scale) * scale, 0.0 }; // places 0..3
    for (angles, [_]u32{ 0, 1, 2, 3 }, [_]u32{ 4, 5, 6, 7 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle) * 2.0; // the factor, spelled out on both terms
        const sin_theta: f32 = @sin(angle) * 2.0;
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    // A factor divided instead of multiplied answers 0.5, 2.5, 2 and 4 here.
    try std.testing.expectEqual(@as(f32, 2.0), out[0]);
    try std.testing.expectEqual(@as(f32, 10.0), out[4]);
    try std.testing.expectEqual(@as(f32, 8.0), out[3]);
    try std.testing.expectEqual(@as(f32, 16.0), out[7]);
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "the 192 dimensions past the rotation of a head pass through, the 64 inside it do not" {
    const x: [512]f32 = blk: {
        var row: [512]f32 = undefined;
        for (0..512) |index| row[index] = @as(f32, @floatFromInt(index)) * 0.0625 - 16.0;
        break :blk row;
    };
    var out: [512]f32 = @splat(unwritten);
    mrope(&out, &x, 256, .{ 4_096, 1, 4_096, 131_071 }, model);
    var kept: u32 = 0; // dimensions whose bits came back unchanged
    for (out, 0..) |made, index| {
        const dimension: u32 = @intCast(index % 256); // the stride is `head_elements` alone
        if (made == x[index]) {
            kept += 1;
        } else {
            // Only the first `n_rot` dimensions of a head turn, and all 64 of each head move
            // here.
            try std.testing.expect(dimension < model.n_rot);
        }
    }
    // 192 dimensions per head past the rotation, of two heads: the pass-through count.
    try std.testing.expectEqual(@as(u32, 384), kept);
}
