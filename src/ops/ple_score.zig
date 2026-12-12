//! The score one PLE stage takes from its key and its query: `ggml_mul` of the two normalized
//! rows, `ggml_sum_rows` over one hyper-connection stream at a time, and `ggml_scale` of that sum.
//! Ported from src/models/qwen4exp.cpp, llama_model_qwen4exp::graph::build_ple; the row sum is the
//! `ggml_float` accumulator of ggml-cpu/vec.cpp, ggml_vec_sum_f32, and the scale is that file's
//! ggml_vec_scale_f32 over the narrowed result. `src/ops/ple_gate.zig` turns the score this leaves
//! into the gate.

const std = @import("std");
const assert = std.debug.assert;

const expect = std.testing.expect;
const expectError = std.testing.expectError;

/// Why the score's caller cannot be answered.
pub const Error = error{
    /// `stream_count` is zero, so no section of the key row has a width.
    StreamCountInvalid,

    /// The key row is empty, or it holds no whole number of streams.
    ScoreShapeInvalid,
};

/// One score per stream, no allocation. `key` and `query` hold the same number of elements, laid
/// out as `stream_count` contiguous sections of the model's `embedding_length` values each, so
/// stream `s` reads elements `s * width` to `s * width + width - 1` of both, and `scores` gets one
/// value for each of them. Nothing outside a stream's own section is read: the sum runs over one
/// row of `ne0` values at a time, the way the graph's row sum does.
///
/// Each term multiplies in f32 and the product goes into an f64 accumulator -- the accumulator
/// width of the reference row sum -- and only the narrowed f32 sum takes the scale
/// `1/sqrt(width)`, which the graph hands `ggml_scale` as an f32 operation parameter. A length that
/// disagrees with `stream_count` is an error, because both lengths and the count reach here from
/// metadata.
pub fn score(scores: []f32, key: []const f32, query: []const f32, stream_count: u32) Error!void {
    if (stream_count == 0) return Error.StreamCountInvalid;
    if (key.len == 0 or key.len % stream_count != 0) return Error.ScoreShapeInvalid;
    assert(scores.len == stream_count); // one value per stream
    assert(query.len == key.len); // one key element and one query element per stream position

    const streams: u64 = stream_count;
    const width: u64 = key.len / streams; // units: elements of one stream, the model's n_embd
    assert(width > 0); // a stream of no elements has no sum to take
    // The f32 operation parameter the graph hands `ggml_scale`.
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));

    for (0..streams) |stream| {
        const first: u64 = stream * width; // this stream's own section of both rows
        var sum: f64 = 0; // the width of ggml_float, the reference row sum's accumulator
        for (0..width) |element| {
            sum += @as(f64, key[first + element] * query[first + element]); // f32 product, f64 sum
        }
        scores[stream] = @as(f32, @floatCast(sum)) * scale; // narrowed, then scaled in f32
    }
}

// ---------------------------------------------------------------------------
// Fixtures: the bit patterns that separate the accumulator's width, the product's
// width and the scale's position, and a two-stream row whose sections differ.
// ---------------------------------------------------------------------------

/// Test helper: the scale `score` takes for a stream of `width` elements.
fn score_scale(width: u64) f32 {
    return 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
}

/// The row's largest term, the f32 at 0x4c31565e, which is 46 487 928.
const big: f32 = @bitCast(@as(u32, 0x4c31565e));

/// Test helper: the searched row whose f32 products, summed in f32, land one ulp off the f64 sum.
const wide_row = [_]f32{ 6.205618, 4.8975906, 0.3100624, -19.897072 };
const wide_query = [_]f32{ 15.505386, 15.547379, 6.0846786, 2.819088 };

test "the score sums the f32 products in f64 and scales the narrowed sum" {
    const key = [_]f32{ big, 1.8132367, 0.8632316, 1.0, 2.0, 3.0 };
    const query = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var scores: [2]f32 = undefined;
    try score(&scores, &key, &query, 2);

    // An f32 accumulator answers the pattern one ulp down, 0x4bccc585.
    try expect(@as(u32, @bitCast(scores[0])) == 0x4bccc586);
    try expect(@as(u32, @bitCast(scores[1])) == 0x405db3d7); // (1+2+3) * 1/sqrt(3)
    try expect(scores[0] > 26_800_000.0 and scores[0] < 26_900_000.0); // the size of that pattern
}

test "the scale multiplies the narrowed sum, not each term" {
    const key = [_]f32{ -46.584694, 11.87043, 30.870804 };
    const query = [_]f32{ 1.0, 1.0, 1.0 };
    var scores: [1]f32 = undefined;
    try score(&scores, &key, &query, 1);

    try expect(@as(u32, @bitCast(scores[0])) == 0xc00e0478); // 0xc00e0476 scales each term first
    try expect(scores[0] < 0.0); // the row's sum is negative, and the scale leaves the sign
    try expect(@as(f64, @abs(scores[0])) > 2.21 and @as(f64, @abs(scores[0])) < 2.22);
}

test "the terms multiply in f32 before the f64 accumulator" {
    var scores: [2]f32 = undefined;
    const key = wide_row ++ wide_row;
    const query = wide_query ++ wide_query;
    try score(&scores, &key, &query, 2);

    // Products widened before they multiply answer 0x426c520a, and so does an f32 accumulator.
    try expect(@as(u32, @bitCast(scores[0])) == 0x426c520b);
    try expect(@as(u32, @bitCast(scores[1])) == 0x426c520b); // both sections hold the same row
    try expect(score_scale(4) == 0.5); // the parameter this width gives the scale
}

test "the scale is one over the root of one stream's width" {
    var scores: [2]f32 = undefined;
    const key = wide_row ++ wide_row;
    const query = wide_query ++ wide_query;
    try score(&scores, &key, &query, 2);

    // The scale of one stream's width: 1/sqrt(8), the whole row's, gives 0x42271a93.
    try expect(@as(u32, @bitCast(scores[0])) == 0x426c520b);
    try expect(score_scale(4) == 0.5); // the width of one stream, not of the row both fill
    try expect(score_scale(8) != 0.5); // the whole row's root is a different float
}

test "one stream's score reads its own section only" {
    const key = [_]f32{ big, 1.8132367, 0.8632316, 1.0, 2.0, 3.0 };
    const query = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var scores: [2]f32 = undefined;
    try score(&scores, &key, &query, 2);

    // Stream 1's own section sums to 6. A row read past it would add stream 0's 64 000-ish terms.
    try expect(@as(u32, @bitCast(scores[1])) == 0x405db3d7);
    try expect(@as(f64, scores[1]) > 3.46 and @as(f64, scores[1]) < 3.47); // 3.4641, not 26 800 000
    // The term a whole-row read would carry into stream 1.
    try expect(@as(f64, key[0]) > 46_000_000.0);
}

test "a stream count that is not a whole number of sections is refused" {
    const key = wide_row ++ wide_row;
    const query = wide_query ++ wide_query;
    var scores: [4]f32 = undefined;
    try expectError(error.StreamCountInvalid, score(&scores, &key, &query, 0));
    try expectError(error.ScoreShapeInvalid, score(&scores, &key, &query, 3)); // 8 % 3 is not 0
    try expectError(error.ScoreShapeInvalid, score(scores[0..4], key[0..0], query[0..0], 4));
    // Seven elements over three streams is no whole number of sections.
    try expectError(error.ScoreShapeInvalid, score(&scores, key[0..7], query[0..7], 3));
}
