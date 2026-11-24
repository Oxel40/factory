//! The mRoPE golden: the two cases of `tests/golden/ops/mrope.bin`, each of them one attention
//! layer's query or key operand of four tokens, cut into one-token operands and handed to
//! `src/ops/rope.zig` token by token, then compared value by value with the output section ggml
//! wrote. The framing of those cases, their byte ranges and the checksums of the generated file are
//! pinned in `mrope_test.zig`; the reader is the second op framing of `sample.zig`,
//! and `compare.zig` gives the value no op can produce. Nothing here reads the model.
//!
//! ggml wrote its bytes under `zig cc -O2 -mno-fma -ffp-contract=off` (`tests/golden/gen/run.sh`),
//! so its rotation is the plain C pair of products `rotate_pairs` names (`ggml-cpu/ops.cpp:6076-7`)
//! and its `powf`, `cosf` and `sinf` came from the C library that build linked. The port here takes
//! the same three calls from Zig: `std.math.pow` answers the same bits as `powf` at the one
//! exponent of this golden (`freq_base` raised to `-2.0 / n_rot`), `@cos` the same bits as
//! `cosf` at every one of the 96 thetas the two cases reach, and `@sin` the same bits at 93 of
//! them. At the other three - the 3rd pair of the chain that starts at position 1, the 18th of
//! the chain at 4096 and the 24th at 131071, each a token's first mRoPE dimension - `@sin` is 1
//! ulp off, and that is the whole difference between this op and its golden: 70 of the 26 624
//! output values, every one an element of one of those three pairs. The bound below is the
//! smallest that covers the worst.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader of the second op framing, and its limits
const compare = @import("compare.zig"); // `unwritten`, the f32 no op here can produce
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`

const rope_bytes = @embedFile("ops/mrope.bin");

// The widths of the two cases that `tests/golden/ops/README.md` records: 256 elements per head, the
// 24 query heads and 2 key heads of `qwen4exp`, and 4 tokens.
const head_elements: u32 = 256;
const query_heads: u32 = 24;
const key_heads: u32 = 2;
const token_count: u32 = 4;

/// The widest one-token operand of the two cases: 256 x 24 values. Units: f32 elements. Both cases
/// split into operands of this many values or fewer, and the two buffers below are sized by it.
const token_elements_max: u32 = head_elements * query_heads; // 6 144

// The nine parameters of the model's rope call, the values the README's mRoPE section records for
// `qwen4exp`: `n_rot` 64 of the 256 elements of a head, sections 11, 11, 10 and 0 pairs, the theta
// base 10 000 000, no scaling of theta, no YaRN extrapolation, an attention factor of 1, the two
// YaRN ramps at 32 and 1, and the trained context 262 144. They are written out here rather than
// read from GGUF metadata, which is what the `model` area will hand them to the op from.
const model = ops.MropeParameters{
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

/// The largest difference this op is allowed against its golden cases, in f32 ulps per element.
/// It is the measured worst of the two cases, not a round number: the query case reaches 128 ulps
/// at element 20 504 - head 8, channel 24, one element of the 24th pair of the chain that starts
/// at position 131 071 - and the key case 2 ulps at element 1 330. Every one of the 70 differences
/// is one element of one of the three pairs whose `@sin` answers 1 ulp away from the generator's
/// `sinf`, carried through the two products of `rotate_pairs` (`ggml-cpu/ops.cpp:6076-6077`); the
/// header of this file names those three thetas. The test below compares the worst it measures
/// with this constant, so the bound moves only when a measured difference does.
const mrope_ulp_max: u32 = 128;

/// The three pairs of a head whose sine moves, as a bit mask over pair numbers: 3, 18 and 24. Every
/// differing element of either case is an element of one of them, and no element of any other pair
/// differs, which is what makes the 70 differences a property of three `@sin` calls rather than of
/// the rotation itself.
const moved_pairs: u32 = (@as(u32, 1) << 3) | (@as(u32, 1) << 18) | (@as(u32, 1) << 24);

const unwritten = compare.unwritten;

/// Test helper: the position ids of one token, read out of the case's second operand. That operand
/// is `GGML_MROPE_SECTIONS` (4) ids per token in the order the generator wrote them - the first
/// dimension's four tokens, then the second's, then the third's, then the fourth's - so the id of a
/// dimension of a token sits at `dimension * token_count + token` (`ops.c:138-143`).
fn token_positions(aux: []const u8, token: u32) [4]i32 {
    assert(aux.len == token_count * 4 * @as(u32, @sizeOf(i32))); // four ids of four tokens
    var ids: [4]i32 = undefined;
    for (0..4) |dimension| {
        const at = (dimension * token_count + token) * @as(u32, @sizeOf(i32));
        ids[dimension] = std.mem.readInt(i32, aux[at..][0..4], .little);
    }
    return ids;
}

fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps two values sit apart on the bit line. A NaN - an output slot the
/// op left unwritten - sits four billion steps from any finite value, so it is never inside a bound
/// of a few hundred.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one element's ulp difference sits inside the bound above.
fn within_ulp_bound(difference: u32) bool {
    return difference <= mrope_ulp_max;
}

/// What one comparison of an op's output against a golden output section reports.
const Report = struct {
    differing_elements: u32,
    worst_ulp: u32,
    worst_index: u32,
    moved: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `output` holds, element by element, with the count of the elements that differ and
/// the bit mask of the pair numbers they belong to. A differing element outside the rotated span
/// of its head is a bug in this op, not a difference of sines: everything from element `n_rot`
/// of a head to the end of that head is a copy of the input.
fn worst_ulp_difference(made: []const f32, output: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0, .moved = 0 };
    const half: u32 = model.n_rot / 2;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        try_report(&report, @intCast(index), apart, half);
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.worst_ulp > mrope_ulp_max) {
        std.debug.print("mrope output[{d}] is {x:0>8}, {d} ulps from the golden\n", .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
        });
    }
    return report;
}

/// Test helper: what one differing element adds to a report. Every comparison of this file routes
/// through `ulp_difference` and this function, so a bound that no element reaches is caught by the
/// mask and the count, not only by the worst value.
fn try_report(report: *Report, index: u32, apart: u32, half: u32) void {
    assert(within_ulp_bound(apart));
    if (apart == 0) return;
    report.differing_elements += 1;
    const channel: u32 = index % head_elements;
    assert(channel < model.n_rot); // an element past the rotated span is a copy, never a difference
    const pair: u32 = if (channel < half) channel else channel - half;
    report.moved |= @as(u32, 1) << @as(u5, @intCast(pair));
}

/// Test helper: one case of the file, every token of it rotated on its own, and the whole operand
/// gathered into one comparison against the case's output section.
fn compare_case(case: sample.OpCase, heads: u32) !Report {
    const elements = head_elements * heads * token_count;
    try std.testing.expectEqual(elements, case.element_count); // the README's widths
    try std.testing.expectEqual(@as(u32, token_count) * 4, case.aux_count); // four ids, four tokens
    try std.testing.expectEqual(case.element_count, case.output_count); // it writes its shape
    const per_token: u32 = case.element_count / token_count;
    try std.testing.expect(per_token <= token_elements_max);
    const token_bytes: u32 = per_token * @as(u32, @sizeOf(f32));
    // The operand section splits into whole tokens at exactly this size.
    try std.testing.expect(token_bytes * token_count == case.input.len);
    var x: [token_elements_max]f32 = undefined;
    var made: [token_elements_max]f32 = @splat(unwritten);
    var whole: [token_elements_max * token_count]f32 = @splat(unwritten);
    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0, .moved = 0 };
    var token: u32 = 0;
    while (token < token_count) : (token += 1) {
        const from = token * token_bytes;
        compare.f32_values(case.input[from..][0..token_bytes], x[0..per_token]);
        const ids = token_positions(case.aux, token);
        ops.mrope(made[0..per_token], x[0..per_token], head_elements, ids, model);
        for (made[0..per_token], 0..) |value, index| {
            whole[token * per_token + index] = value;
        }
        const one = worst_ulp_difference(made[0..per_token], case.output[from..][0..token_bytes]);
        report.differing_elements += one.differing_elements;
        report.moved |= one.moved;
        if (one.worst_ulp > report.worst_ulp) {
            report.worst_ulp = one.worst_ulp;
            // The index in the case as a whole, which is where the two pinned values below point.
            report.worst_index = token * @as(u32, @intCast(per_token)) + one.worst_index;
        }
    }
    // The gathered operand is the same values the per-token comparisons saw, so an element the op
    // left unwritten shows up in the whole-case count too.
    assert(report.differing_elements == worst_ulp_difference(
        whole[0..@intCast(case.element_count)],
        case.output,
    ).differing_elements);
    return report;
}

test "both cases of mrope.bin rotate to within three sines of ulp of what ggml wrote" {
    var cases = try sample.OpCases.init(rope_bytes, sample.op_id_mrope);
    const heads = [_]u32{ query_heads, key_heads };
    const differing = [_]u32{ 64, 6 };
    const worst_ulp = [_]u32{ 128, 2 };
    const worst_index = [_]u32{ 20_504, 1_330 };
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try cases.next()) |case| : (walked += 1) {
        const report = try compare_case(case, heads[walked]);
        try std.testing.expectEqual(differing[walked], report.differing_elements);
        try std.testing.expectEqual(worst_ulp[walked], report.worst_ulp);
        try std.testing.expectEqual(worst_index[walked], report.worst_index);
        // The bound is the worst of the two cases exactly, so it is neither looser than the
        // measurement nor tighter than the worst element.
        if (report.worst_ulp > worst_of_both) worst_of_both = report.worst_ulp;
        try std.testing.expectEqual(moved_pairs, report.moved);
    }
    try std.testing.expectEqual(@as(u32, 2), walked); // two cases, the query and the key
    try std.testing.expectEqual(mrope_ulp_max, worst_of_both);
}

test "the positions of both cases are the four blocks of four ids the generator wrote" {
    var cases = try sample.OpCases.init(rope_bytes, sample.op_id_mrope);
    const ids = [_]i32{ 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 0, 0, 0 };
    while (try cases.next()) |case| {
        try std.testing.expectEqual(@as(u32, 16), case.aux_count);
        for (0..4) |token| {
            const got = token_positions(case.aux, @intCast(token));
            for (0..4) |dimension| {
                try std.testing.expectEqual(ids[dimension * 4 + token], got[dimension]);
            }
        }
    }
}

test "the ulp distance counts f32 steps, and the bound sits between 128 and 129 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_128: f32 = @bitCast(@as(u32, 0x3F80_0080));
    const up_129: f32 = @bitCast(@as(u32, 0x3F80_0081));
    try std.testing.expectEqual(@as(u32, 128), ulp_difference(one, up_128));
    try std.testing.expectEqual(@as(u32, 129), ulp_difference(one, up_129));
    try std.testing.expect(within_ulp_bound(128));
    try std.testing.expect(!within_ulp_bound(129));
    // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) or a wrong
    // exponent is billions of steps away, so an unwritten output element is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expect(!within_ulp_bound(ulp_difference(nan, one)));
}
