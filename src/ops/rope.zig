//! mRoPE: the rotation one attention layer gives the query and the key of one token, the
//! fourth reference op of the forward pass and the port of `ggml_rope_multi` in
//! `GGML_ROPE_TYPE_IMROPE` mode. Only the first `n_rot` dimensions of a head turn, and which of a
//! token's four position ids a dimension turns by is decided by the interleaved sections of
//! `ggml_mrope_cache_init`; the dimensions past `n_rot` come back exactly as they went in.
//! The arithmetic is ggml's value for value - a pair's `theta` is its running product, and the
//! pair is combined in ggml's order - so the two cases of `tests/golden/ops/mrope.bin` are
//! reproduced and not approximated. The nine parameters arrive as an argument: this area sits
//! below `model`, so
//! the metadata keys that hold them are the caller's to read, exactly as the epsilon of
//! `rms_norm.zig` is.

const std = @import("std");
const assert = std.debug.assert;

/// The nine parameters of one rope call: the nine `ggml_rope_multi` is given
/// (`ggml/src/ggml.c:4336`) and `tests/golden/ops/README.md` records for this model under
/// "mRoPE". `sections` are the mRoPE dimension sections, the `qwen4exp.rope.dimension_sections`
/// array of the model's own call (`src/models/qwen4exp.cpp:31`); the model's are `11, 11, 10, 0`,
/// and they count *pairs*, which is why they add up to `n_rot / 2` and not to `n_rot`.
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

/// The interleaved rotation of one token. `x` holds `x.len / head_elements` heads of
/// `head_elements` dimensions each - the query heads of one attention layer, or its key
/// one token at a time, because ggml rebuilds its `theta` cache per token (`ops.cpp:6183-6197`) -
/// and the result goes to `out`, one value per element of `x`, every one of them written.
/// `positions` are that token's four mRoPE position ids, one per section.
///
/// Pair `d` of a head is the dimension pair `(d, d + n_rot / 2)`, and it turns by the `theta` of
/// the position its section claims: in the IMROPE interleave of `ggml_mrope_cache_init`
/// (`ggml-cpu/ops.cpp:6027-6036`) the pair at place `sector` of the cycle takes `positions[1]`
/// when `sector % 3 == 1` and its section still has pairs to claim, `positions[2]` when
/// `sector % 3 == 2`, `positions[0]` when `sector % 3 == 0`, and `positions[3]` - the extra
/// vision id - when no section claims it. The cycle is `sections` summed pairs long, which for
/// this model is exactly `n_rot / 2`, so every pair of the rotation is claimed and `positions[3]`
/// is used by none of them. A dimension at or past `n_rot` is copied: ggml's fill loop after
/// `rotate_pairs` (`ops.cpp:6221-6233`).
///
/// `out` and `x` are different buffers: `out` is filled from `x` and then rotated, which is what
/// lets the rotation read a dimension of a pair after the other one was written. The rotation
/// `ggml_rope_multi` here performs has `n_offs` of 0 (`ggml.c:4313`, and only
/// `ggml_rope_set_offset` moves it), so the rotated span starts at dimension 0 of a head.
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
    assert(params.n_rot % 2 == 0); // ggml's own `n_dims % 2 == 0` (`ops.cpp:6127`)
    assert(params.n_rot <= head_elements); // and it stays inside a head: the rest is copied
    const pairs: u64 = @as(u64, params.sections[0]) + @as(u64, params.sections[1]) +
        @as(u64, params.sections[2]) + @as(u64, params.sections[3]);
    assert(pairs <= @as(u64, params.n_rot) / 2); // `sect_dims`, `ops.cpp:6000`
    assert(params.sections[0] != 0 or params.sections[1] != 0 or params.sections[2] != 0);
    // ggml's own refusal of four sections that claim no pair of the rotation (`ops.cpp:6153`).
    assert(params.ext_factor == 0.0); // `rope_yarn`'s YaRN branch, `ops.cpp:5964-5970`

    @memcpy(out, x); // ggml's fill loop: a dimension comes through unless the rotation writes it

    // `theta_scale` of the kernel (`ops.cpp:6143`), and `mscale`, which is the `attn_factor`
    // passed straight through `rope_yarn` because the branch that scales it is the one refused.
    const exponent: f32 = -2.0 / @as(f32, @floatFromInt(params.n_rot));
    const theta_scale: f32 = std.math.pow(f32, params.freq_base, exponent);
    const mscale: f32 = params.attn_factor;
    const half: u64 = @as(u64, params.n_rot) / 2; // the partner offset, `ops.cpp:6212`
    const claims = [4]u64{
        @intCast(params.sections[0]),
        @intCast(params.sections[1]),
        @intCast(params.sections[2]),
        @intCast(params.sections[3]),
    };
    // The four `theta` of `ggml_mrope_cache_init` (`ops.cpp:5996-5999, 6054-6057`): each
    // starts at its section's position id and is multiplied by `theta_scale` once per pair, so
    // pair `pair` turns by `position * theta_scale ** pair` as the product reaches it, not as a
    // power computed at that pair: the two differ in their rounding.
    var theta = [4]f32{
        @floatFromInt(positions[0]),
        @floatFromInt(positions[1]),
        @floatFromInt(positions[2]),
        @floatFromInt(positions[3]),
    };
    var sector: u64 = 0; // the place in the cycle, `(i0 / 2) % sect_dims` at `ops.cpp:6008`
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
        const angle: f32 = params.freq_scale * chosen; // `theta_interp`, `ops.cpp:5962`
        const cos_theta: f32 = @cos(angle) * mscale; // `ops.cpp:5971`
        const sin_theta: f32 = @sin(angle) * mscale; // `ops.cpp:5972`
        rotate_pair(out, x, head_elements, pair, half, cos_theta, sin_theta);
        sector += 1;
        if (sector == pairs) sector = 0; // the cycle is `sections` summed pairs long
        for (0..4) |index| theta[index] *= theta_scale; // `ops.cpp:6054-6057`
    }
}

/// ggml's `rotate_pairs` (`third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp:6063-6079`) for one
/// pair of one token: the one cosine and the one sine of that pair applied to the same two
/// dimensions of every head of the operand, which is the kernel reading its per-token `cache`
/// once per head (`ops.cpp:6183-6212`). The two products are ggml's, in ggml's order and
/// unfused, as the generator compiled them.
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
        const low: u64 = head + pair; // `src[0]`, `ops.cpp:6073`
        const high: u64 = low + half; // `src[n_offset]`, the partner at `n_dims / 2`
        const x0: f32 = x[low];
        const x1: f32 = x[high];
        out[low] = x0 * cos_theta - x1 * sin_theta; // `ops.cpp:6076`
        out[high] = x0 * sin_theta + x1 * cos_theta; // `ops.cpp:6077`
    }
}

/// What no call of `mrope` writes for the fixtures below: every one of their inputs is finite and
/// the op only multiplies, adds, and takes a sine and a cosine of a finite angle, so a float
/// whose bits are all ones, a quiet NaN, marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the nine parameters of this model, the nine `tests/golden/ops/README.md` records
/// under "mRoPE" for `qwen4exp`.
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
    // Every angle is `1.0 * 0.0`, so `cos` is 1 and `sin` is 0, and each pair is combined as
    // `x0 * 1 - x1 * 0` and `x0 * 0 + x1 * 1`, both exact in f32. All 512 values of the two heads
    // come back with the bits they had, the 64 rotated dimensions of each head included. The
    // first token of both cases of `mrope.bin` is this token, and `mrope_test.zig` says of that
    // case that its first block "is the identity on the operand's values".
    for (out, x) |made, given| try std.testing.expectEqual(made, given);
}

test "the sections hand their pairs to the four positions in ggml's interleave" {
    // Eight dimensions of one head rotate, in four pairs, and `sections` of one pair each claims
    // three of them. The cycle is `1 + 1 + 1 + 0 == 3` pairs long, so the fourth pair starts it
    // again at the first section. `head_elements` of 16 is deliberately not `n_rot`, so the pair
    // partner's offset of 4 is `n_rot / 2` and not `head_elements / 2`.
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
    // Place `sector` of the cycle of three: pair 0 takes `positions[0]` of 0, pair 1
    // `positions[1]` of 3, pair 2 `positions[2]` of 7, and pair 3 - after the cycle wrapped at
    // three pairs - `positions[0]` of 0 again. Had the cycle been `n_rot / 2` pairs instead, pair
    // 3 would sit at place 3, past what `sections[0]` of one pair claims, and would turn by
    // `positions[3]` of 11; had the caps been missing, place 3 would still read `positions[0]`.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]); // cos 0 is 1 and sin 0 is 0 exactly
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // The two pairs that turn, expected from the position the section named and the running
    // product that position is stepped by: `theta_scale` of `ops.cpp:6143`, multiplied once per
    // earlier pair, as `ops.cpp:6054-6057` steps all four thetas.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const one: f32 = 3.0 * scale; // pair 1, section 1's position of 3, stepped once
    const two: f32 = (7.0 * scale) * scale; // pair 2, section 2's position of 7, stepped twice
    for ([_]f32{ one, two }, [_]u32{ 1, 2 }, [_]u32{ 5, 6 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    // Nothing outside the rotated span of the head was touched: dimensions 8..15.
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "a pair none of the sections claims turns by the fourth position id" {
    // Sections of 1, 0, 1 and 0 pairs claim a cycle of two: place 0 turns by `positions[0]` of 0,
    // and place 1 - `sector % 3 == 1`, but section 1 claims no pair - falls to `positions[3]` of
    // 11, the extra id a vision batch carries and a text batch leaves at 0. The model's own
    // sections `11, 11, 10, 0` claim all 32 pairs of its rotation, so no case of `mrope.bin`
    // reaches this arm, nor does the fixture above, whose cycle of three is all claimed.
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
    // Places 0 and 2 of the cycle - pairs 0 and 2, after the cycle wrapped - take position 0 and
    // are the identity. Had the cycle not wrapped at two pairs, pair 2 would sit at place 2, take
    // `positions[2]` of 7, and turn.
    for ([_]u32{ 0, 2 }, [_]u32{ 4, 6 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Pairs 1 and 3 take position 11, stepped once and three times: dropping the cap that section
    // 1 claims no pair would send pair 1 to position 3 instead, and this arithmetic would not
    // match it.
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
    // One pair claimed by each of sections 0, 2 and 3 and none by section 1: the cycle is
    // `1 + 0 + 1 + 1` places long, so the third pair of the head sits at place 2 of the cycle and
    // turns by section 2's `positions[2]` of 7. Left the fourth section out of that sum and the
    // cycle is two places long, place 2 becomes place 0 of the next turn, and pair 2 takes
    // `positions[0]` of 0 and comes back unmoved.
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
    // Places 0 and 3 of the cycle - pair 0, and pair 3 once the cycle has wrapped - take section
    // 0's `positions[0]` of 0, and an angle of 0 turns nothing: both pairs come back bit for bit.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Place 1 falls past the empty section 1 to the extra id of 11, stepped once, and place 2
    // takes section 2's 7, stepped twice.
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
    // One pair claimed by each of the four sections, so the cycle is four places long, and place 3
    // is `sector % 3 == 0` with `sector` of 3 exactly the `3 * sections[0]` that section 0's one
    // claimed pair buys. At that place the cap has run out and the pair falls to `positions[3]` of
    // 11; a cap reading `sector <= 3 * sections[0]` would hold it on section 0's `positions[0]` of
    // 0, an angle that turns nothing. `n_rot` of 12 gives six pairs, two more than the cycle, so
    // pair 4 sits at place 0 again, and `head_elements` of 16 leaves dimensions 12..15 copies.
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
    // The two places the cycle opens with take `positions[0]` of 0: pairs 0 and 4, whose partners
    // sit `n_rot / 2` = 6 dimensions along the head.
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
    // `attn_factor` is ggml's `mscale`, and `rope_yarn` multiplies the cosine and the sine by it
    // (`ops.cpp:5971-5972`) on the branch this port implements as well as on the YaRN one. Every
    // other fixture here and both cases of `mrope.bin` carry 1, where multiplying, dividing and
    // skipping the multiply agree, so this call carries 2 and every pair of it is expected with
    // that factor on both the cosine and the sine.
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
    // The two pairs at angle 0 are the factor alone: cosine 1 times 2, sine 0 times 2, so the
    // input's 1, 5, 4 and 8 come back as twice themselves. A factor divided rather than multiplied
    // answers 0.5, 2.5, 2 and 4 here, and one never applied answers 1, 5, 4 and 8.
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
            // Only the first `n_rot` dimensions of a head turn: 64 of each of the two heads, the
            // rotated span of the model's rope call. Every one of them moves here, because its
            // angle is a theta of the position ids 4 096 and 1, none an exact multiple of a half
            // turn.
            try std.testing.expect(dimension < model.n_rot);
        }
    }
    // 192 dimensions per head past the rotation, of two heads, all kept: 384. The loop above
    // refuses a changed dimension outside the rotated span, so this count is the pass-through
    // claim and not a restatement of it.
    try std.testing.expectEqual(@as(u32, 384), kept);
}
