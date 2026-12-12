//! The PLE n-gram row lookup: the `ple_n_heads` rows of one shared embedding table that a single
//! token gathers. Ported from src/models/qwen4exp.cpp, `llm_graph_input_ple::set_input`, which
//! works the row indices out on the host "because ggml has no int64 and no xor": for each n-gram
//! order the token's window is folded into one `uint64_t` by a multiply per position and an xor
//! between the products, and every head of that order reduces that value by its own modulus and
//! adds its own offset. The window's older slots come from the caller: the reference reads them
//! from its attention cache, which is not this area's to reach. In this product that caller is
//! `model/ple.zig`, `row_indices`: it hands `token_rows` the walk's current token and an empty
//! `predecessors`, because the forward check walks one token at a time, and reads back one row for
//! each of the `head_count` heads the config declares.

const std = @import("std");
const assert = std.debug.assert;

/// The largest n-gram size this op takes: `LLAMA_MAX_PLE_NGRAM`, the width
/// `ple_layer_multipliers` is declared with. Units: token ids in one window.
pub const ngram_size_max: u32 = 8;

/// The largest head count this op takes: `LLAMA_MAX_PLE_HEADS`, the width `ple_head_offsets` and
/// `ple_head_vocab_sizes` are declared with. Units: rows one token gathers.
pub const head_count_max: u32 = 64;

/// The largest row index the reference can store: its index array is `int32_t`.
/// Units: rows of the shared embedding table.
const row_index_max: u64 = 2_147_483_647;

/// The PLE parameters of a model, the numbers its metadata carries. The three arrays are borrowed
/// for the call only: the caller owns their bytes. `multipliers` holds `ngram_size` factors and
/// each head array holds the `(ngram_size - 1) * heads_per_ngram` entries `ple_n_heads` counts.
pub const Parameters = struct {
    ngram_size: u32, // `qwen4exp.ple.ngram_size`, in 2 .. ngram_size_max
    heads_per_ngram: u32, // `qwen4exp.ple.heads_per_ngram`: heads sharing one mixed value
    eos_token_id: u64, // `qwen4exp.ple.eos_token_id`: what a cut or missing window slot reads as
    multipliers: []const u64, // `qwen4exp.ple.layer_multipliers`, one factor per window slot
    head_offsets: []const u64, // `qwen4exp.ple.head_offsets`, added after the modulo
    head_vocab_sizes: []const u64, // `qwen4exp.ple.head_vocab_sizes`, the modulus of each head
};

/// Every way a `Parameters` can be unfit to hash with. The two counts and the two head arrays are
/// numbers a file carries, so they are answered as operating errors and never asserted.
pub const Error = error{
    NgramSizeInvalid, // ngram_size outside 2 .. ngram_size_max
    HeadCountInvalid, // heads_per_ngram is 0, or the head count passes head_count_max
    HeadRangeInvalid, // a head with no rows, or a range that does not fit the int32 row index
};

/// The PLE rows of one token: `out` receives one row index per head, in the order the reference
/// fills its index array, head `(n - 2) * heads_per_ngram + g` carrying the `g`-th head of
/// n-gram order `n`. `token` is the token itself and `predecessors` the tokens before it in its
/// sequence, oldest first; a longer `predecessors` is read at its end only. A window slot reads
/// as the EOS id when the sequence does not reach that far back, and when an EOS predecessor
/// cuts it or stands in front of it -- the token's own id is never such a cut. A count outside
/// the named maxima, or a head whose range cannot hold an `int32_t` row, is answered as an error
/// before any row is computed, which keeps the modulo below from dividing by a zero modulus.
pub fn token_rows(
    out: []u32,
    token: u32,
    predecessors: []const u32,
    params: Parameters,
) Error!void {
    // The two metadata counts come before anything derived from them: `ngram_size - 1` would wrap
    // at 0, and the head count is widened so a large product cannot overflow.
    if (params.ngram_size < 2 or params.ngram_size > ngram_size_max) {
        return error.NgramSizeInvalid;
    }
    const head_count: u64 = @as(u64, params.ngram_size - 1) * @as(u64, params.heads_per_ngram);
    if (params.heads_per_ngram == 0 or head_count > head_count_max) return error.HeadCountInvalid;
    try check_head_ranges(out, params, head_count);
    assert(@as(u64, params.multipliers.len) == @as(u64, params.ngram_size)); // a factor per slot

    var window: [ngram_size_max]u64 = undefined;
    fill_window(window[0..params.ngram_size], token, predecessors, params);

    // One mixed value per n-gram order `n` from 2 to `ngram_size`, shared by that order's block of
    // `heads_per_ngram` heads. The xor sits between two products that each wrap modulo 2**64.
    var order: u32 = 2;
    while (order <= params.ngram_size) : (order += 1) {
        var mixed: u64 = window[0] *% params.multipliers[0];
        var position: u32 = 1;
        while (position < order) : (position += 1) {
            mixed ^= window[position] *% params.multipliers[position];
        }
        var group: u32 = 0;
        while (group < params.heads_per_ngram) : (group += 1) {
            const head: u64 = @as(u64, order - 2) * @as(u64, params.heads_per_ngram) +
                @as(u64, group);
            // modulus plus offset fits the int32 bound, and the remainder is under the modulus.
            const row: u64 = mixed % params.head_vocab_sizes[head] + params.head_offsets[head];
            out[head] = @intCast(row);
        }
    }
}

/// The four arrays whose lengths the two counts of `params` size, asserted as programming
/// invariants, and the two per-head arrays checked as data: the loader's own check of the head
/// ranges, made here before a row is computed. A modulus of 0 has no rows to reduce into, and a
/// range that cannot hold the reference's `int32_t` row index is no table this op can address.
/// Each range comparison stands alone, since a huge `head_offsets` alone would wrap their sum.
fn check_head_ranges(out: []u32, params: Parameters, head_count: u64) Error!void {
    assert(@as(u64, out.len) == head_count); // one row per head, none missing and none spare
    assert(@as(u64, params.head_offsets.len) == head_count); // one range per head
    assert(@as(u64, params.head_vocab_sizes.len) == head_count); // and its modulus
    for (0..head_count) |head| {
        const offset: u64 = params.head_offsets[head];
        const vocab: u64 = params.head_vocab_sizes[head];
        if (vocab == 0) return error.HeadRangeInvalid; // a head with no rows of its own
        if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in
        if (vocab > row_index_max) return error.HeadRangeInvalid; // and its width
        if (offset + vocab > row_index_max) return error.HeadRangeInvalid; // and their sum
    }
}

/// The `ngram_size` window ids of this token into `window`, slot 0 the token and the highest the
/// oldest; a slot the sequence does not reach, or one at or behind an EOS, reads as the EOS id.
fn fill_window(window: []u64, token: u32, predecessors: []const u32, params: Parameters) void {
    assert(window.len == @as(u64, params.ngram_size)); // one slot per position of the window
    window[0] = token;
    var cut = false;
    var slot: u32 = 1;
    while (slot < params.ngram_size) : (slot += 1) {
        // The newest predecessor is the last of `predecessors`.
        const reached: bool = @as(u64, slot) <= @as(u64, predecessors.len);
        const prev: u64 = if (reached)
            @as(u64, predecessors[@as(u64, predecessors.len) - @as(u64, slot)])
        else
            params.eos_token_id;
        cut = cut or !reached or prev == params.eos_token_id;
        window[slot] = if (cut) params.eos_token_id else prev;
    }
    // Every slot behind an EOS reads as the EOS id; slot 0, the token's own id, never does.
    for (2..params.ngram_size) |older| {
        assert(window[older - 1] != params.eos_token_id or window[older] == params.eos_token_id);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no row of these fixtures can be: every row is bounded by `row_index_max`.
const unwritten: u32 = 0xFFFF_FFFF;

/// The window shape and the metadata ids of the model, as `tests/golden/ops/README.md` records
/// them: `qwen4exp.ple.ngram_size`, `qwen4exp.ple.heads_per_ngram`, `qwen4exp.ple.eos_token_id`.
const grams_model: u32 = 3;
const heads_per_gram_model: u32 = 8;
const id_eos: u32 = 248_044;
/// The highest id of the model's vocabulary, one under the 248 320 of `tokenizer.ggml.tokens`.
const id_top: u32 = 248_319;
/// The three `qwen4exp.ple.layer_multipliers` of the model, at the width the shard stores them.
const factors_model = [3]u64{ 23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071 };

/// The model's two per-head arrays, as the first shard stores them: head `h` owns the table rows
/// `head_offsets[h]` through `head_offsets[h] + head_vocab_sizes[h] - 1`, and 16 heads is what
/// `(ngram_size - 1) * heads_per_ngram` counts for `ngram_size 3`, `heads_per_ngram 8`.
const offsets_model = [16]u64{
    0,           20_000_003,  40_000_026,  60_000_059,  80_000_106,  100_000_165, 120_000_228,
    140_000_297, 160_000_374, 180_000_455, 200_000_548, 220_000_655, 240_000_802, 260_000_955,
    280_001_114, 300_001_275,
};
const vocab_model = [16]u64{
    20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
    20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
    20_000_161, 20_000_171,
};

/// The token of the reference capture's `tokens.txt`, the id `app forward --check` walks.
const id_walk: u32 = 760;

/// The model's own hash: its window shape, EOS id, three multipliers and 16 head ranges.
const model_params: Parameters = .{
    .ngram_size = grams_model,
    .heads_per_ngram = heads_per_gram_model,
    .eos_token_id = id_eos,
    .multipliers = &factors_model,
    .head_offsets = &offsets_model,
    .head_vocab_sizes = &vocab_model,
};

/// Test helper: the four-head fixture the tests below hash with: the model's n-gram size and its
/// three multipliers, two heads per n-gram, and four small ranges that differ from one another.
fn fixture() Parameters {
    return .{
        .ngram_size = grams_model,
        .heads_per_ngram = 2,
        .eos_token_id = id_eos,
        .multipliers = &factors_model,
        .head_offsets = &[_]u64{ 0, 500, 1_000, 1_500 },
        .head_vocab_sizes = &[_]u64{ 7, 11, 13, 17 },
    };
}

/// Test helper: the four rows of one token, its predecessors oldest first.
fn rows_of(token: u32, predecessors: []const u32) ![4]u32 {
    var out: [4]u32 = @splat(unwritten);
    try token_rows(out[0..], token, predecessors, fixture());
    return out;
}

test "a token with no predecessor reads the EOS id in every slot behind it" {
    // The first token of a sequence: both slots behind it are the EOS id, which is the same
    // window as spelling those two slots out as EOS ids.
    const alone = try rows_of(1_000, &.{});
    const written = try rows_of(1_000, &.{ id_eos, id_eos });
    const expected = [4]u32{ 2, 506, 1_001, 1_504 };
    for (0..4) |head| {
        assert(alone[head] == expected[head]); // the window 1000, eos, eos hashes to these rows
        assert(written[head] == alone[head]); // the two spellings of a padding are one window
    }
    const with_one = try rows_of(1_000, &.{7});
    assert(with_one[0] == 3); // a real 1-back predecessor: a different 2-gram
    assert(with_one[2] == 1_003); // and a different 3-gram
    for (0..4) |head| {
        assert(alone[head] != unwritten); // every head of the token was written
    }
}

test "a window reads only the newest ngram_size - 1 predecessors" {
    // Oldest first, so the newest two ids are 7 and 11 in both of the first two calls.
    const two = try rows_of(13, &.{ 7, 11 });
    const three = try rows_of(13, &.{ 5, 7, 11 });
    const expected = [4]u32{ 5, 501, 1_001, 1_510 };
    for (0..4) |head| {
        assert(two[head] == expected[head]); // the window 13, 11, 7 hashes to these rows
        assert(three[head] == two[head]); // the id three back is outside the window
    }
    const nearer = try rows_of(13, &.{ 7, 9 }); // the 1-back predecessor moved
    assert(nearer[0] == 1);
    assert(nearer[2] == 1_005);
    const further = try rows_of(13, &.{ 6, 11 }); // the 2-back predecessor moved
    assert(further[0] == 5); // the 2-gram does not see it
    assert(further[2] == 1_010); // the 3-gram does
}

test "an EOS predecessor cuts every slot behind it, and a cut is what padding already is" {
    // An EOS two back changes only that slot; an EOS one back takes the 2-back slot with it.
    const cut_at_two = try rows_of(13, &.{ 7, id_eos, 11 });
    const padded_at_two = try rows_of(13, &.{11});
    const at_two = [4]u32{ 5, 501, 1_007, 1_514 };
    for (0..4) |head| {
        assert(cut_at_two[head] == at_two[head]); // the cut and the gap are one window
        assert(padded_at_two[head] == at_two[head]);
    }
    const clean = try rows_of(13, &.{ 7, 11 });
    const past_cut = try rows_of(13, &.{ id_eos, 7, 11 }); // an EOS three back is never reached
    for (0..4) |head| {
        assert(past_cut[head] == clean[head]); // the window stays 13, 11, 7
    }
    const cut_at_one = try rows_of(13, &.{ 7, id_eos });
    const nothing = try rows_of(13, &.{});
    for (0..4) |head| {
        assert(cut_at_one[head] == nothing[head]); // everything behind the cut is padding
    }
}

test "an EOS token hashes its own window" {
    // The id that cuts a predecessor does not cut the token's own slot: this is the shape of the
    // second case of `tests/golden/ops/ple_rows.bin`.
    const with_history = try rows_of(id_eos, &.{ 7, 11 });
    const alone = try rows_of(id_eos, &.{});
    assert(with_history[0] == 4); // its 2-gram is the EOS after 11, not the EOS twice
    assert(with_history[2] == 1_008);
    assert(alone[0] == 6);
    assert(alone[2] == 1_003);
    const top = try rows_of(id_top, &.{ id_top, id_top });
    assert(top[0] == 3); // the token's own id reaches the product, whatever it is
    assert(top[2] == 1_003);
}

test "every row of every head stays inside that head's own range" {
    // The offset is added after the modulo, so it is a floor, and the range excludes its top.
    const ids = [_]u32{ 0, 1, 4_096, id_eos - 1, id_eos, id_eos + 1, id_top, 4_294_967_295 };
    const params = fixture();
    var widest: [4]u64 = .{ 0, 0, 0, 0 };
    for (ids, 0..) |id, index| {
        const predecessors: [2]u32 = .{ ids[(index + 1) % ids.len], ids[(index + 2) % ids.len] };
        const rows = try rows_of(id, &predecessors);
        for (0..4) |head| {
            const offset: u64 = params.head_offsets[head];
            const value: u64 = rows[head];
            assert(offset <= value); // the offset is added, never taken away
            assert(value < offset + params.head_vocab_sizes[head]); // inside the head's own range
            widest[head] = @max(widest[head], value - offset);
        }
    }
    // Some row of every head lands in the upper half of its range, so the bound above is a
    // reduction and not a range the rows fall into for want of reach.
    for (0..4) |head| {
        assert(widest[head] > params.head_vocab_sizes[head] / 2);
    }
}

test "the multiply wraps at 64 bits and the rows are the wrapped ones" {
    // The pinned rows are what wrapping `uint64_t` products give: a multiply that widens or
    // traps, or an xor taken across the products, answers otherwise.
    const top = try rows_of(id_top, &.{ id_top, id_top });
    assert(top[0] == 3);
    assert(top[1] == 501);
    assert(top[2] == 1_003);
    assert(top[3] == 1_508);
    const wide = try rows_of(4_294_967_295, &.{ 4_294_967_295, 4_294_967_295 });
    assert(wide[0] == 5);
    assert(wide[1] == 501);
    assert(wide[2] == 1_008);
    assert(wide[3] == 1_514);
}

test "each n-gram order keys its own block of heads" {
    // Head 1 of the 2-gram and head 2 of the 3-gram are given the same offset and modulus, so
    // equal rows from the two would say that one mixed value served both orders.
    var params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 500, 1_500 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 11, 17 };
    var out: [4]u32 = @splat(unwritten);
    try token_rows(out[0..], 13, &.{ 7, 11 }, params);
    assert(out[0] == 5);
    assert(out[1] == 501); // head 1: the 2-gram's value, modulus 11, offset 500
    assert(out[2] == 505); // head 2: one range, another mixed value
    assert(out[3] == 1_510);
    assert(out[1] != out[2]); // one range, two values
}

test "the model's own parameters hash one row into each of its 16 heads" {
    // 16 heads: the 2-gram owns 0 to 7 and the 3-gram 8 to 15, and the ranges here count the head
    // index up, so an order whose block started elsewhere moves a row into another head's slot.
    var offsets: [16]u64 = undefined;
    var vocab: [16]u64 = undefined;
    for (0..16) |head| {
        offsets[head] = 100 * @as(u64, head);
        vocab[head] = 7 + @as(u64, head);
    }
    const params = Parameters{
        .ngram_size = grams_model,
        .heads_per_ngram = heads_per_gram_model,
        .eos_token_id = id_eos,
        .multipliers = &factors_model,
        .head_offsets = offsets[0..],
        .head_vocab_sizes = vocab[0..],
    };
    var out: [16]u32 = @splat(unwritten);
    try token_rows(out[0..], 13, &.{ 7, 11 }, params);
    // The rows of the token 13 with 11 and 7 behind it, in head order, the 2-gram first.
    const expected = [16]u32{
        5,   102, 204,   300,   401,   510,   604,   712,
        802, 903, 1_010, 1_111, 1_201, 1_307, 1_414, 1_505,
    };
    for (0..16) |head| {
        assert(out[head] == expected[head]);
        assert(offsets[head] <= out[head]); // each row inside its own head's range
        assert(out[head] < offsets[head] + vocab[head]);
    }
    assert(out[7] == 712); // the last head of the 2-gram's block, modulus 14
    assert(out[8] == 802); // the first head of the 3-gram's block, modulus 15
}

test "an n-gram size outside 2 to 8 is refused, at both bounds" {
    // Inside the bound at both ends: 2 has one slot behind the token, and 8 is the maximum.
    var two: [2]u32 = @splat(unwritten);
    var params = fixture();
    params.ngram_size = 2;
    params.multipliers = factors_model[0..2];
    params.head_offsets = &[_]u64{ 0, 500 };
    params.head_vocab_sizes = &[_]u64{ 7, 11 };
    try token_rows(two[0..], 13, &.{7}, params);
    assert(two[0] == 3); // a two-slot window still hashes, its 1-back slot for real
    assert(two[1] == 507);
    const factors_wide = [8]u64{ 3, 5, 7, 11, 13, 17, 19, 23 };
    var offsets_wide = [7]u64{ 0, 0, 0, 0, 0, 0, 0 };
    var vocab_wide = [7]u64{ 9, 9, 9, 9, 9, 9, 9 };
    for (1..7) |head| offsets_wide[head] = 10 * @as(u64, head);
    params = fixture();
    params.ngram_size = 8;
    params.heads_per_ngram = 1;
    params.multipliers = factors_wide[0..];
    params.head_offsets = offsets_wide[0..];
    params.head_vocab_sizes = vocab_wide[0..];
    var wide: [7]u32 = @splat(unwritten);
    try token_rows(wide[0..], 13, &.{7}, params);
    assert(wide[0] == 4); // the largest window the named maximum allows still hashes
    assert(wide[6] == 66); // and hashes into all 7 of its heads
    var out: [4]u32 = @splat(unwritten);
    for ([_]u32{ 0, 1, 9 }) |grams| {
        var bad = fixture();
        bad.ngram_size = grams;
        try std.testing.expectError(error.NgramSizeInvalid, token_rows(out[0..], 13, &.{7}, bad));
    }
    // Both counts unfit at once: the n-gram size answers first.
    var both = fixture();
    both.ngram_size = 0;
    both.heads_per_ngram = 0;
    try std.testing.expectError(error.NgramSizeInvalid, token_rows(out[0..], 13, &.{7}, both));
    for (0..4) |head| {
        assert(out[head] == unwritten); // a refusal writes no row
    }
}

test "a head count of 0 or past 64 is refused, and 64 exactly is not" {
    var wide: [64]u32 = @splat(unwritten);
    var offsets: [64]u64 = @splat(0);
    var vocab: [64]u64 = undefined;
    for (0..64) |head| vocab[head] = 3 + @as(u64, head); // distinct moduli, none 0, ranges inside
    // 64 heads is the named maximum exactly and hashes into every head; 65 is refused, and 0 is
    // an empty model rather than an over-large one.
    var params = fixture();
    params.ngram_size = 2;
    params.heads_per_ngram = 64;
    params.multipliers = factors_model[0..2];
    params.head_offsets = offsets[0..];
    params.head_vocab_sizes = vocab[0..];
    try token_rows(wide[0..], 13, &.{7}, params);
    assert(wide[0] == 2); // the first head of the widest block: its modulus is 3
    assert(wide[1] == 2); // the next modulus, 4, leaves the same row here
    assert(wide[63] == 62); // and the last head of it, whose modulus is 66
    var out: [4]u32 = @splat(unwritten);
    params.heads_per_ngram = 65; // (2 - 1) * 65 heads: one past the named maximum
    try std.testing.expectError(error.HeadCountInvalid, token_rows(out[0..], 13, &.{7}, params));
    var empty = fixture();
    empty.heads_per_ngram = 0; // an empty model, not an over-large one
    try std.testing.expectError(error.HeadCountInvalid, token_rows(out[0..], 13, &.{7}, empty));
    var both = fixture(); // two unfit counts at once: the n-gram size answers first
    both.ngram_size = 9;
    both.heads_per_ngram = 65;
    try std.testing.expectError(error.NgramSizeInvalid, token_rows(out[0..], 13, &.{7}, both));
    for (0..4) |head| {
        assert(out[head] == unwritten); // none of these refusals wrote a row
    }
}

test "a head with no rows, or a range past the int32 row index, is refused" {
    // The refusal comes before a row is computed. Each of the four comparisons has an input that
    // trips it and no other: an empty modulus, an offset that wraps the sum on its own, a modulus
    // past the row index on its own, and a pair that each fits while their sum does not.
    var refusals: [4]u32 = @splat(unwritten);
    var params = fixture();
    params.head_vocab_sizes = &[_]u64{ 7, 0, 13, 17 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 18_446_744_073_709_551_615 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    params = fixture();
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 18_446_744_073_709_551_615 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 2_147_483_640 }; // and its modulus is 17
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    // At the bound: an offset of 2_147_483_547 and a modulus of 100 sum to the largest row index
    // the reference stores, and one to the front of it is refused.
    var out: [4]u32 = @splat(unwritten);
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 2_147_483_547 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 100 };
    try token_rows(out[0..], 13, &.{7}, params);
    assert(out[3] == 2_147_483_617); // the row sits at the very top of the int32 range
    assert(out[0] == 3); // and the other heads hashed as usual
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 2_147_483_548 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 100 };
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    // A modulus of exactly 2_147_483_647 at an offset of 0 sums to the bound and is accepted, and
    // this window's mixed value reduces to 846_224_184. One row larger is refused.
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 0 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 2_147_483_647 };
    try token_rows(out[0..], 13, &.{7}, params);
    assert(out[3] == 846_224_184); // the widest modulus this op allows still reduces
    assert(out[2] == 1_001); // the other head of that order keeps its own range
    params = fixture();
    params.head_offsets = &[_]u64{ 0, 500, 1_000, 0 };
    params.head_vocab_sizes = &[_]u64{ 7, 11, 13, 2_147_483_648 }; // one row past the bound
    try std.testing.expectError(
        error.HeadRangeInvalid,
        token_rows(refusals[0..], 13, &.{7}, params),
    );
    for (0..4) |head| {
        assert(refusals[head] == unwritten); // six refusals, and not one row written
    }
}

test "one token with no predecessors hashes its own id into the unigram heads" {
    // The token the forward check walks, with nothing before it. The 2-gram value is
    // `(760 *% 23703573157769) ^ (248044 *% 20109073645365)` = 5005949768151888484, so head 0 takes
    // `5005949768151888484 % 20000003 + 0` = 19535898 and head 7 `... % 20000077 + 140000297`.
    var rows: [16]u32 = @splat(unwritten);
    try token_rows(rows[0..], id_walk, &.{}, model_params);
    const expected = [16]u32{
        19_535_898,  36_275_492,  48_399_749,  77_578_720,  83_636_702,  119_790_413,
        124_771_716, 159_481_876, 169_296_599, 182_115_424, 219_950_608, 230_633_741,
        259_947_418, 270_489_910, 294_277_337, 315_261_947,
    };
    for (0..16) |head| {
        assert(rows[head] == expected[head]);
        assert(offsets_model[head] <= rows[head]); // each row in its own head's window
        assert(rows[head] < offsets_model[head] + vocab_model[head]);
    }
    assert(rows[15] == 300_001_275 + 15_260_672); // the 3-gram head at the top of the table
}

test "the longer n-gram heads of a first token read the padded zero row" {
    // Heads 8 to 15 hash the 3-gram window: with no predecessor its two older slots are the EOS id,
    // the same window as spelling those slots out. The 3-gram value there is
    // `5005949768151888484 ^ (248044 *% 8052911324071)` = 6827671369066350480.
    var padded: [16]u32 = @splat(unwritten);
    var spelled: [16]u32 = @splat(unwritten);
    try token_rows(padded[0..], id_walk, &.{}, model_params);
    try token_rows(spelled[0..], id_walk, &.{ id_eos, id_eos }, model_params);
    for (8..16) |head| assert(padded[head] == spelled[head]);
    // Two real predecessors, 1 one back and 2 two back: a different window at both orders, and the
    // first token's rows are not reachable from it at any head.
    var real: [16]u32 = @splat(unwritten);
    try token_rows(real[0..], id_walk, &.{ 2, 1 }, model_params);
    var moved: u32 = 0;
    for (8..16) |head| {
        if (real[head] != padded[head]) moved += 1;
    }
    assert(moved == 8); // every 3-gram head moved
    for (0..8) |head| assert(real[head] != padded[head]); // and so did every 2-gram head
}
