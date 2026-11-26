//! The PLE n-gram row lookup: the `ple_n_heads` rows of one shared embedding table that a single
//! token gathers. Strata gathers them with `ggml_get_rows` (`src/models/qwen4exp.cpp:1199`) but
//! works out their *indices* on the host, in `llm_graph_input_ple::set_input` (:1066-1127),
//! "because ggml has no int64 and no xor" (:1040): for each n-gram order the token's window is
//! folded into one `uint64_t` by a multiply per position and an xor between the products, and
//! every head of that order reduces that one value by its own modulus and adds its own offset (the
//! assignment at :1113-1121). The reference reads the window's older slots from the attention KV
//! cells (`mctx->get_prev_tokens`, :1096), which is not this area's to reach, so the token's
//! predecessors arrive here as an argument.
//!
//! The arithmetic is `uint64_t` arithmetic and nothing else: the multiply wraps (`*%`), the xor
//! sits between the products and not across them, and the reduction is the modulo first and the
//! offset add second. No floating point is in it, and a row of a head never leaves that head's
//! half-open range.

const std = @import("std");
const assert = std.debug.assert;

/// The largest n-gram size this op takes: `LLAMA_MAX_PLE_NGRAM` of `src/llama-hparams.h:13`,
/// the width `ple_layer_multipliers` is declared with. The model's `qwen4exp.ple.ngram_size` is
/// 3, which `tests/golden/ops/README.md` records. Units: token ids in one window.
pub const ngram_size_max: u32 = 8;

/// The largest head count this op takes: `LLAMA_MAX_PLE_HEADS` of `src/llama-hparams.h:14`, the
/// width `ple_head_offsets` and `ple_head_vocab_sizes` are declared with and `ple_n_heads` is
/// capped at. Units: rows one token gathers.
pub const head_count_max: u32 = 64;

/// The largest row index the reference can store: its index array is `int32_t`
/// (`std::vector<int32_t> idx`, `src/models/qwen4exp.cpp:1086`), and the model loader refuses a
/// head whose range passes `INT32_MAX` before it narrows the two head arrays to `uint32_t`
/// (:115-122, `src/llama-hparams.h:322-323`). Units: rows of the shared embedding table.
const row_index_max: u64 = 2_147_483_647;

/// The PLE parameters of a model, the numbers its metadata carries. The three arrays are
/// borrowed for the call only: the caller owns their bytes and this op writes nothing into
/// them. Their lengths are the counts named here: `multipliers` holds `ngram_size` factors and
/// each head array holds the `(ngram_size - 1) * heads_per_ngram` entries `ple_n_heads` counts
/// (`src/models/qwen4exp.cpp:94`, and the loader checks the three array lengths against them at
/// :104-106).
pub const Parameters = struct {
    ngram_size: u32, // `qwen4exp.ple.ngram_size`, in 2 .. ngram_size_max
    heads_per_ngram: u32, // `qwen4exp.ple.heads_per_ngram`: heads sharing one mixed value
    eos_token_id: u64, // `qwen4exp.ple.eos_token_id`: what a cut or missing window slot reads as
    multipliers: []const u64, // `qwen4exp.ple.layer_multipliers`, one factor per window slot
    head_offsets: []const u64, // `qwen4exp.ple.head_offsets`, added after the modulo
    head_vocab_sizes: []const u64, // `qwen4exp.ple.head_vocab_sizes`, the modulus of each head
};

/// Every way a `Parameters` can be unfit to hash with. The two counts and the two head arrays
/// are numbers a file carries, so they are answered as operating errors and never asserted: an
/// out-of-range metadata value is data the loader has to refuse, not a bug in the caller.
pub const Error = error{
    NgramSizeInvalid, // ngram_size outside 2 .. ngram_size_max
    HeadCountInvalid, // heads_per_ngram is 0, or the head count passes head_count_max
    HeadRangeInvalid, // a head with no rows, or a range that does not fit the int32 row index
};

/// The PLE rows of one token: `out` receives one row index per head, in the order the reference
/// fills its index array, head `(n - 2) * heads_per_ngram + g` carrying the `g`-th head of
/// n-gram order `n` (`src/models/qwen4exp.cpp:1117-1121`). The model's shape is 16 heads, two
/// blocks of 8.
///
/// `token` is the token itself and `predecessors` the tokens before it in its sequence, oldest
/// first, so `predecessors[predecessors.len - 1]` is the one immediately before it. A window
/// slot reads as the EOS id when the sequence does not reach that far back, and when an EOS
/// predecessor cuts it or stands in front of it; the token's own id is never such a cut, so an
/// EOS token hashes its own window (`:1099-1110`). A `predecessors` longer than `ngram_size -
/// 1` is read at its end only.
///
/// `out.len` is the head count the two counts derive, and each array is as long as its own
/// count: `check_head_ranges` asserts those four lengths. A count outside the named maxima, or
/// a head whose range cannot hold an `int32_t` row, is answered as an error before any row is
/// computed, which is what keeps the modulo below from dividing by a `head_vocab_sizes` of 0
/// and every written row inside the `int32_t` range the reference's index array stores.
pub fn token_rows(
    out: []u32,
    token: u32,
    predecessors: []const u32,
    params: Parameters,
) Error!void {
    // The two metadata counts come before anything derived from them: `ngram_size - 1` is the
    // depth of the window behind the token, so a 0 there would wrap the difference, and the head
    // count is a product of two numbers a file carries, widened so a large one cannot overflow.
    if (params.ngram_size < 2 or params.ngram_size > ngram_size_max) {
        return error.NgramSizeInvalid;
    }
    const head_count: u64 = @as(u64, params.ngram_size - 1) * @as(u64, params.heads_per_ngram);
    if (params.heads_per_ngram == 0 or head_count > head_count_max) return error.HeadCountInvalid;
    try check_head_ranges(out, params, head_count);
    assert(@as(u64, params.multipliers.len) == @as(u64, params.ngram_size)); // a factor per slot

    var window: [ngram_size_max]u64 = undefined;
    fill_window(window[0..params.ngram_size], token, predecessors, params);

    // One mixed value per n-gram order `n` from 2 to `ngram_size`, shared by the `heads_per_ngram`
    // heads whose block starts at head `(n - 2) * heads_per_ngram` (:1112-1121). The product of a
    // window id and its factor wraps because `uint64_t` wraps: the top id of the model's
    // vocabulary times the largest factor is 5.89e18 and fits 2**64, while the widest `u32` id
    // times that same factor is 1.02e23, 5 519 times 2**64.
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
            // `check_head_ranges` bounded a head's modulus plus its offset by the int32 row index,
            // and the modulo leaves the mixed value under that modulus: together they make the
            // modulus plus the remainder fit the row the reference stores in `int32_t`.
            const row: u64 = mixed % params.head_vocab_sizes[head] + params.head_offsets[head];
            out[head] = @intCast(row);
        }
    }
}

/// The four arrays whose lengths the two counts of `params` size, asserted as programming
/// invariants, and the two per-head arrays checked as data. `head_count` is the `(ngram_size -
/// 1) * heads_per_ngram` that `token_rows` derives from those two counts and sizes `out` with.
///
/// A short array is a caller bug, so its length is asserted: no parameter of a valid call
/// carries one, and `token_rows` indexes all three arrays up to `head_count` and `ngram_size`.
/// The ranges are data a file carries, so they are refused: the loader's own check of the two
/// head arrays (`src/models/qwen4exp.cpp:115-121`), made here before a row is computed. A
/// modulus of 0 is a head with no rows to reduce into, and a range that does not fit the int32
/// row index is not a table this op can address. Each of the three range comparisons stands on
/// its own, because an enormous `head_offsets` or `head_vocab_sizes` on its own would otherwise
/// wrap their sum back inside the range.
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

/// The `ngram_size` window ids this token hashes, slot 0 the token and the highest slot the
/// oldest, written into `window`: the token, then its predecessors newest-first, the `ctx` of
/// `qwen4exp.cpp:1102-1110`. A slot the sequence does not reach reads as the EOS id, and so
/// does every slot at or behind a predecessor that is the EOS id; the token's own id is never
/// cut. `window.len` is `params.ngram_size`, and that count is in range because `token_rows`
/// checked it before calling.
fn fill_window(window: []u64, token: u32, predecessors: []const u32, params: Parameters) void {
    assert(window.len == @as(u64, params.ngram_size)); // one slot per position of the window
    window[0] = token;
    var cut = false;
    var slot: u32 = 1;
    while (slot < params.ngram_size) : (slot += 1) {
        // A slot is reached only when the sequence goes that far back, and then it holds the id
        // that many positions before the token: the newest predecessor is the last of
        // `predecessors`.
        const reached: bool = @as(u64, slot) <= @as(u64, predecessors.len);
        const prev: u64 = if (reached)
            @as(u64, predecessors[@as(u64, predecessors.len) - @as(u64, slot)])
        else
            params.eos_token_id;
        cut = cut or !reached or prev == params.eos_token_id;
        window[slot] = if (cut) params.eos_token_id else prev;
    }
    // Once a predecessor slot reads as the EOS id, every slot behind it reads as it too: the cut
    // carries backwards, and it never reaches slot 0, which holds the token's own id, whatever
    // that id is.
    for (2..params.ngram_size) |older| {
        assert(window[older - 1] != params.eos_token_id or window[older] == params.eos_token_id);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no row of these fixtures can be: every row is bounded by `row_index_max`, so a slot
/// still holding this pattern was never written.
const unwritten: u32 = 0xFFFF_FFFF;

/// The window shape and the metadata ids of the model, as `tests/golden/ops/README.md` records
/// them: `qwen4exp.ple.ngram_size`, `qwen4exp.ple.heads_per_ngram` and
/// `qwen4exp.ple.eos_token_id`. Units: window slots, heads per n-gram, token id.
const grams_model: u32 = 3;
const heads_per_gram_model: u32 = 8;
const id_eos: u32 = 248_044;
/// The highest id of the model's vocabulary: `tokenizer.ggml.tokens` counts 248 320, so the top
/// id is one under the count. Units: token id.
const id_top: u32 = 248_319;
/// The three `qwen4exp.ple.layer_multipliers` of the model, at the width the shard stores them.
const factors_model = [3]u64{ 23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071 };

/// Test helper: the four-head fixture the tests below hash with: the model's n-gram size and
/// its three multipliers, two heads per n-gram so the 2-gram owns heads 0 and 1 and the 3-gram
/// heads 2 and 3, and four ranges that differ from one another and are small enough that the
/// modulus always bites.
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
    // The first token of a sequence: `predecessors` is empty, so both slots behind it are the EOS
    // id,
    // which is the same window as spelling those two slots out as EOS ids. A real predecessor of
    // any
    // id is a different window, and its 2-back slot stays padded.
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
    // Oldest first, so the newest two ids are 7 and 11 in both of the first two calls: whatever
    // stands
    // further back is never read. Two further calls move one predecessor each.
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
    // Token 13 with the EOS two back: that slot becomes the EOS id, which is what the window of
    // `predecessors = {11}` holds already. An EOS three back is never reached. One back, the cut
    // takes
    // the 2-back slot with it, which is the window of a token with no predecessors at all.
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
    // The id that cuts a predecessor does not cut the token's own slot, so the EOS token after
    // two real
    // predecessors is not the window of an EOS token with none. This is the shape of the second
    // case of
    // `tests/golden/ops/ple_rows.bin`.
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
    // The range is a head's offset inclusive and its offset plus its vocab size exclusive: the
    // offset
    // is added after the modulo, so it is a floor and not only a shift. The ids run from 0 to the
    // widest `u32` an id can be, two predecessors at a time.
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
    // The bound above is a reduction and not a range the rows fall into for want of reach: some
    // row of
    // every head lands in the upper half of its range. The widest of each head is 6, 9, 11 and
    // 14.
    for (0..4) |head| {
        assert(widest[head] > params.head_vocab_sizes[head] / 2);
    }
}

test "the multiply wraps at 64 bits and the rows are the wrapped ones" {
    // The pinned rows are what `uint64_t` products give: the top id of the model's vocabulary
    // times the
    // largest factor is 5.89e18 and fits 2**64, while the widest `u32` id times that same factor
    // is
    // 1.02e23, 5 519 times 2**64. A multiply that did not wrap is not the reference's arithmetic,
    // and
    // in a checking build it stops the program on the spot.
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
    // The heads of one order share one mixed value and differ only in their range, and an order's
    // block
    // starts at head `(n - 2) * heads_per_ngram`. Here head 1 of the 2-gram and head 2 of the
    // 3-gram
    // are given the same offset and the same modulus, so equal rows from the two would say that
    // one
    // mixed value served both orders.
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
    // `qwen4exp.ple.ngram_size` 3 and `qwen4exp.ple.heads_per_ngram` 8 are 16 heads: the 2-gram
    // owns
    // heads 0 to 7 and the 3-gram heads 8 to 15. The ranges here are the head index counting up,
    // so an
    // order whose block started elsewhere would put a row of one head where another head's row
    // is.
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
    // Inside the bound at both ends: 2 has one slot behind the token, and 8 is the maximum, which
    // with
    // one head per order is 7 heads. Outside it at both ends: 0, 1 and 9.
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
    // Both counts unfit at once: the n-gram size is answered first, because the head count is
    // derived
    // from it and a 0 there would wrap the difference the product takes.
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
    // n-gram size 2 with 64 heads per n-gram is head count 64: the named maximum exactly, and it
    // hashes into every head. 65 heads per n-gram is refused, so the bound is that number and not
    // a
    // larger one. 0 heads is refused too, which is an empty model rather than an over-large one.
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
    // The refusal comes before a row is computed, so an operand set that cannot hash never
    // reaches the
    // modulo, where a modulus of 0 would divide. Each of the four comparisons has an input that
    // trips
    // it and no other: an empty modulus, an offset that wraps the sum on its own, a modulus past
    // the
    // row index on its own, and a pair that each fits while their sum does not.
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
    // At the bound: an offset of 2_147_483_547 and a modulus of 100 sum to 2_147_483_647, the
    // largest
    // row index the reference stores, and one to the front of it is refused.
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
    // The width of a head's range on its own, at both sides of the same bound: a modulus of
    // exactly 2_147_483_647 at an offset of 0 sums to the bound and is accepted, and the mixed
    // 3-gram value of this window, 1_997_890_018_600_582_770, reduced by that modulus is
    // 846_224_184. A modulus one larger sums past the bound and is refused.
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
