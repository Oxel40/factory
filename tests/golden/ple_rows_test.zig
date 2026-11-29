//! The PLE n-gram row lookup of `tests/golden/ops/ple_rows.bin`, the only golden of that
//! directory whose values no ggml graph made. Strata gathers the PLE rows with `ggml_get_rows`
//! in `src/models/qwen4exp.cpp`, `build_inp_ple`, and computes their indices on the host, in
//! `llm_graph_input_ple::set_input` of the same file, "because ggml has no int64 and no xor".
//! `tests/golden/gen/ple_rows.c` ports that loop and records its inputs; this file re-derives
//! them in Zig from the metadata the file itself carries, hands them to the op of
//! `src/ops/ple_rows.zig`, and compares every row that op writes.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectStringEqual = std.testing.expectEqualStrings;
const sample = @import("sample.zig"); // the FNV-1a the other golden tests read their checksums with
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`

const ops_readme: []const u8 = @embedFile("ops/README.md");

const ple_bytes: []const u8 = ops_table.bytes_of("ple_rows.bin");

/// The case kind this file is named for, the seventh the set declares and the only one of a framing
/// of its own. Units: none.
const ple_op_id: u32 = ops_table.op_id_of("ple_rows.bin");
const ple_header_bytes: u64 = 16;
const case_count: u32 = 4;
/// Heads of one token, `(ple_ngram_size - 1) * ple_heads_per_ngram` of `qwen4exp.cpp`,
/// `load_arch_hparams`. Units: heads.
const head_count: u32 = 16;
/// N-gram size, `qwen4exp.ple.ngram_size`. Units: tokens in one window.
const ngram_size: u32 = 3;
/// Heads that share one mixed value, `qwen4exp.ple.heads_per_ngram`. Units: heads per n-gram.
const heads_per_ngram: u32 = 8;
/// The EOS token id, `qwen4exp.ple.eos_token_id`. Units: token id.
const eos_token_id: u64 = 248_044;
const file_bytes: u64 = 2_440;

const ple_token_count_max: u32 = 4_096;
/// Most heads one case may declare, `LLAMA_MAX_PLE_HEADS` of `llama-hparams.h`. Units: heads.
const ple_head_count_max: u32 = 64;
/// Largest n-gram size one case may declare, `LLAMA_MAX_PLE_NGRAM` of `llama-hparams.h`. Units:
/// tokens in one window.
const ple_ngram_size_max: u32 = 8;

const multipliers = [3]u64{ 23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071 };
const head_offsets = [16]u64{
    0,           20_000_003,  40_000_026,  60_000_059,
    80_000_106,  100_000_165, 120_000_228, 140_000_297,
    160_000_374, 180_000_455, 200_000_548, 220_000_655,
    240_000_802, 260_000_955, 280_001_114, 300_001_275,
};
const head_vocab_sizes = [16]u64{
    20_000_003, 20_000_023, 20_000_033, 20_000_047,
    20_000_059, 20_000_063, 20_000_069, 20_000_077,
    20_000_081, 20_000_093, 20_000_107, 20_000_147,
    20_000_153, 20_000_159, 20_000_161, 20_000_171,
};

/// The token ids of the four cases, concatenated in case order: 1, 2, 12 and 3 of them. Units:
/// token ids. The top id is one below `tokenizer.ggml.tokens`, which counts 248 320.
const case_tokens = [18]i32{
    248_319,
    248_044,
    248_319,
    248_319,
    248_318,
    248_044,
    248_319,
    248_318,
    7,
    248_319,
    248_318,
    0,
    2,
    248_319,
    248_319,
    248_319,
    248_319,
    248_319,
};
/// Tokens of each case, in case order. Units: tokens.
const token_counts = [4]u32{ 1, 2, 12, 3 };
const case_token_max: u32 = 12;
/// FNV-1a of each case's metadata, token and row sections, read off the generated file. The
/// metadata section is the same 288 bytes in all four cases, which is what its one checksum says.
/// Units: bytes hashed.
const meta_checksum: u64 = 2_001_777_482_864_008_788;
const token_checksums = [4]u64{
    6_278_265_707_305_565_622,  5_398_271_517_117_368_569,
    17_120_595_318_182_926_746, 11_238_932_471_982_378_270,
};
const row_checksums = [4]u64{
    8_649_550_402_664_410_508, 12_349_367_902_091_203_800,
    8_106_285_273_187_888_282, 13_581_130_022_190_469_455,
};
/// Rows pinned by value: head 0 of every token of every case, in file order, and head 8 of the
/// three tokens of the repeated-id case. Units: row indices into the shared PLE table.
const head_zero_rows = [18]i32{
    11_864_469,
    9_663_979,
    11_864_469,
    11_864_469,
    5_885_801,
    18_915_814,
    11_864_469,
    5_885_801,
    19_617_904,
    15_366_482,
    5_885_801,
    13_116_004,
    19_204_470,
    5_970_900,
    3_035_822,
    11_864_469,
    3_035_822,
    3_035_822,
};

/// One case as its header prices it: the four counts, and the three sections as byte ranges.
const PleCase = struct {
    op_id: u32, // the case kind this file declares
    token_count: u32, // tokens of this case's sequence
    head_count: u32, // rows gathered per token
    ngram_size: u32, // window length, and the length of the multiplier array
    meta: []const u8, // eos id, multipliers, offsets, vocab sizes, as u64 little-endian
    tokens: []const u8, // token_count i32 values
    rows: []const u8, // token_count x head_count i32 values
};

const PleProgress = struct { case: PleCase, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. The four counts are read first, the
/// two zero guards and the three limits before any length is derived from a count, and the derived
/// length before any slice.
fn read_ple_case(bytes: []const u8) !PleProgress {
    if (bytes.len < ple_header_bytes) return error.TruncatedPleHeader; // bounds the header read
    const case: PleCase = .{
        .op_id = std.mem.readInt(u32, bytes[0..4], .little),
        .token_count = std.mem.readInt(u32, bytes[4..8], .little),
        .head_count = std.mem.readInt(u32, bytes[8..12], .little),
        .ngram_size = std.mem.readInt(u32, bytes[12..16], .little),
        .meta = &.{},
        .tokens = &.{},
        .rows = &.{},
    };
    if (case.op_id != ple_op_id) return error.UnknownPleOp;
    if (case.token_count == 0 or case.head_count == 0 or case.ngram_size == 0) {
        return error.EmptyPleCase;
    }
    if (case.token_count > ple_token_count_max) return error.TooManyPleTokens;
    if (case.head_count > ple_head_count_max) return error.TooManyPleHeads;
    if (case.ngram_size > ple_ngram_size_max) return error.TooManyPleNgrams;
    // Each count is at most its limit, so no product wraps: at the three bounds the case costs
    // 16 + 1_096 + 1_064_960 bytes.
    const meta_bytes: u64 = 8 * (1 + @as(u64, case.ngram_size) + 2 * @as(u64, case.head_count));
    const token_bytes: u64 = 4 * @as(u64, case.token_count);
    const row_bytes: u64 = token_bytes * @as(u64, case.head_count);
    const consumed: u64 = ple_header_bytes + meta_bytes + token_bytes + row_bytes;
    if (consumed > bytes.len) return error.TruncatedPleCase;
    const out: PleCase = .{
        .op_id = case.op_id,
        .token_count = case.token_count,
        .head_count = case.head_count,
        .ngram_size = case.ngram_size,
        .meta = bytes[ple_header_bytes..][0..meta_bytes],
        .tokens = bytes[ple_header_bytes + meta_bytes ..][0..token_bytes],
        .rows = bytes[ple_header_bytes + meta_bytes + token_bytes ..][0..row_bytes],
    };
    assert(consumed == ple_header_bytes + out.meta.len + out.tokens.len + out.rows.len);
    return .{ .case = out, .rest = bytes[@intCast(consumed)..] };
}

/// The `index`th u64 of `bytes`, little-endian. Units: whatever the section holds.
fn u64_at(bytes: []const u8, index: u32) u64 {
    return std.mem.readInt(u64, bytes[index * 8 ..][0..8], .little);
}

/// The `index`th i32 of `bytes`, little-endian. Units: whatever the section holds.
fn i32_at(bytes: []const u8, index: u32) i32 {
    return std.mem.readInt(i32, bytes[index * 4 ..][0..4], .little);
}

/// The rows of `tokens` as the op of `src/ops/ple_rows.zig` makes them, in the order the
/// reference writes its index array, `idx[i * n_heads + h_i]` of `qwen4exp.cpp`,
/// `llm_graph_input_ple::set_input`. The window rule (the token, then its predecessors
/// newest-first, a missing one or an EOS and everything before it reading as the EOS id), the
/// one mixed value per n-gram order shared by `heads_per_ngram` heads, the multiply before the
/// xor and the modulo before the offset add are the op's, and what this file supplies is the
/// case: the token at `index` is handed the `index` ids that stand before it, oldest first.
fn ple_rows(item: PleCase, tokens: []const i32, rows: []i32) !void {
    assert(rows.len == tokens.len * item.head_count); // one row per head of every token
    var factors: [ple_ngram_size_max]u64 = undefined;
    var offsets: [ple_head_count_max]u64 = undefined;
    var vocab: [ple_head_count_max]u64 = undefined;
    for (0..item.ngram_size) |n| factors[n] = u64_at(item.meta, @intCast(1 + n));
    for (0..item.head_count) |head| {
        const at: u32 = @intCast(1 + item.ngram_size + head);
        offsets[head] = u64_at(item.meta, at); // the offsets, then the vocab sizes of the heads
        vocab[head] = u64_at(item.meta, at + item.head_count);
    }
    const params = ops.PleParameters{
        .ngram_size = item.ngram_size,
        .heads_per_ngram = item.head_count / (item.ngram_size - 1), // the block the file prices
        .eos_token_id = u64_at(item.meta, 0),
        .multipliers = factors[0..item.ngram_size],
        .head_offsets = offsets[0..item.head_count],
        .head_vocab_sizes = vocab[0..item.head_count],
    };
    var made: [ple_head_count_max]u32 = undefined;
    var ids: [case_token_max]u32 = undefined;
    assert(tokens.len <= ids.len); // the file's longest case is what this array is sized for
    for (tokens, 0..) |id, index| ids[index] = @bitCast(id); // the id pattern the generator wrote
    for (0..tokens.len) |index| {
        const before: u32 = @intCast(index); // the ids of the sequence that stand behind this one
        try ops.ple_token_rows(
            made[0..item.head_count],
            ids[index],
            ids[0..before],
            params,
        );
        for (0..item.head_count) |head| {
            rows[before * item.head_count + head] = @intCast(made[head]); // the row, as i32
        }
    }
}

test "the file is four cases that tile it, each declaring this model's PLE shape" {
    var rest: []const u8 = ple_bytes;
    var walked: u32 = 0;
    var at: u64 = 0;
    var longest: u32 = 0;
    while (rest.len != 0) : (walked += 1) {
        assert(walked < case_count + 1); // the walk is bounded by the count the file holds
        const progress = try read_ple_case(rest);
        const item = progress.case;
        assert(item.op_id == ple_op_id); // every case names this framing's kind
        assert(item.token_count == token_counts[walked]); // and its own token count
        assert(item.head_count == head_count and item.ngram_size == ngram_size);
        assert(item.meta.len == 8 * (1 + ngram_size + 2 * head_count)); // 288 metadata bytes
        assert(item.rows.len == @as(u64, item.token_count) * head_count * 4);
        longest = @max(longest, item.token_count); // the widest sequence the walk found
        at += ple_header_bytes + item.meta.len + item.tokens.len + item.rows.len;
        rest = progress.rest;
    }
    try expectEqual(case_count, walked);
    try expectEqual(@as(u32, case_token_max), longest);
    try expectEqual(@as(u64, file_bytes), ple_bytes.len);
    try expectEqual(@as(u64, file_bytes), at); // the cases cover the file, no tail
    try expectEqual(@as(u32, 6), ple_op_id);
    try expectEqual(@as(u64, file_bytes), ops_table.entry_of("ple_rows.bin").file_bytes);
}

test "every metadata value the rows are made of is in the file, and the model is not read" {
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |index| {
        const progress = try read_ple_case(rest);
        const item = progress.case;
        rest = progress.rest;
        assert(u64_at(item.meta, 0) == eos_token_id); // the EOS id heads the metadata
        for (0..ngram_size) |n| {
            assert(u64_at(item.meta, @intCast(1 + n)) == multipliers[n]);
        }
        for (0..head_count) |head| {
            const at: u32 = @intCast(1 + ngram_size + head);
            assert(u64_at(item.meta, at) == head_offsets[head]); // the two per-head arrays follow
            assert(u64_at(item.meta, at + head_count) == head_vocab_sizes[head]);
        }
        assert(sample.checksum(item.meta) == meta_checksum);
        assert(sample.checksum(item.tokens) == token_checksums[index]);
        assert(sample.checksum(item.rows) == row_checksums[index]);
        for (0..item.token_count) |token| {
            assert(i32_at(item.tokens, @intCast(token)) ==
                case_tokens[token_at(@intCast(index)) + token]);
        }
    }
    try expect(std.mem.indexOf(u8, ops_readme, "test that re-derives the rows reads no model") !=
        null);
}

/// The index of the first token of case `index` in `case_tokens`. Units: tokens.
fn token_at(index: u32) u32 {
    var offset: u32 = 0;
    for (0..index) |earlier| offset += token_counts[earlier];
    return offset;
}

test "every row equals the row the Zig port of Strata's loop computes" {
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |index| {
        const progress = try read_ple_case(rest);
        const item = progress.case;
        rest = progress.rest;
        var tokens: [case_token_max]i32 = undefined;
        const count: u32 = token_counts[index];
        for (0..count) |token| tokens[token] = i32_at(item.tokens, @intCast(token));
        var rows: [case_token_max * head_count]i32 = undefined;
        try ple_rows(item, tokens[0..count], rows[0 .. count * head_count]);
        for (0..count * head_count) |row| {
            // The whole point of the golden: an M2 port measured bit-exact against these numbers.
            assert(rows[row] == i32_at(item.rows, @intCast(row)));
        }
        for (0..count) |token| {
            assert(i32_at(item.rows, @intCast(token * head_count)) ==
                head_zero_rows[token_at(@intCast(index)) + token]);
        }
    }
}

test "a token with no predecessor and the token right after an EOS hash the same window" {
    const first = try read_ple_case(ple_bytes);
    const long = (try read_ple_case((try read_ple_case(ple_bytes[372..])).rest)).case;
    // Case 0 is one token: both predecessors are missing, so its window is the token and two EOS
    // ids.
    for (0..head_count) |head| {
        assert(i32_at(first.case.rows, @intCast(head)) == i32_at(long.rows, @intCast(head)));
        assert(i32_at(first.case.rows, @intCast(head)) ==
            i32_at(long.rows, @intCast(3 * head_count + head))); // token 3, the one after the EOS
    }
    try expectNotEqualI32(i32_at(long.rows, @intCast(head_count)), i32_at(first.case.rows, 0));
    // An EOS two positions back is what a missing predecessor already is: tokens 1 and 4 of case 2
    // carry the same window, and the EOS at token 2 cuts nothing else at ngram_size 3.
    for (0..head_count) |head| {
        assert(i32_at(long.rows, @intCast(head_count + head)) ==
            i32_at(long.rows, @intCast(4 * head_count + head)));
    }
    // A token whose own id is the EOS hashes its own window, not the EOS-only one: case 1 is
    // exactly that token followed by the top id.
    const eos_case = (try read_ple_case(ple_bytes[372..])).case;
    assert(i32_at(eos_case.rows, 0) == 9_663_979);
    assert(i32_at(eos_case.rows, 0) != i32_at(first.case.rows, 0));
    assert(i32_at(eos_case.rows, head_count) == i32_at(first.case.rows, 0));
}

fn expectNotEqualI32(a: i32, b: i32) !void {
    try expect(a != b); // the two rows differ, whatever the bound
}

test "every row of every head lies inside that head's own range" {
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |_| {
        const progress = try read_ple_case(rest);
        const item = progress.case;
        rest = progress.rest;
        var widest: u64 = 0;
        for (0..item.token_count * head_count) |row| {
            const head: u32 = @intCast(row % head_count);
            const signed: i64 = i32_at(item.rows, @intCast(row));
            assert(signed >= 0); // a row index is never negative: the offset is added, not xored
            const value: u64 = @intCast(signed);
            assert(head_offsets[head] <= value); // the offset is added last, never subtracted
            assert(value < head_offsets[head] + head_vocab_sizes[head]); // the modulo is the head's
            widest = @max(widest, value - head_offsets[head]);
        }
        assert(widest < head_vocab_sizes[0]);
    }
}

test "the 2-gram heads and the 3-gram heads of one token hold different mixed values" {
    const last = (try read_ple_case(ple_bytes[1932..])).case; // one id, three times
    assert(i32_at(last.rows, 0) == 11_864_469);
    assert(i32_at(last.rows, heads_per_ngram) == 176_514_610);
    assert(i32_at(last.rows, head_count - 1) == 309_928_373);
    assert(i32_at(last.rows, head_count) == 3_035_822);
    assert(i32_at(last.rows, 2 * head_count - 1) != i32_at(last.rows, head_count - 1));
    try expectEqual(last.head_count, (last.ngram_size - 1) * heads_per_ngram);
}

test "a case with an empty section, an unknown kind or a count past a limit is refused" {
    // A header of each framing's own size is enough for these: every guard answers before a section
    // is priced, so a short buffer cannot be what refuses.
    var header: [ple_header_bytes]u8 = undefined;
    write_header(&header, 0, 4, 16, 3);
    try expectError(error.UnknownPleOp, read_ple_case(&header));
    write_header(&header, 6, 0, 16, 3);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 0, 3);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 16, 0);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    // The zero guards run before the limit guards: this header is both empty and over the token
    // limit, and answers with the empty case's error.
    write_header(&header, 6, ple_token_count_max + 1, 0, 3);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    // Each limit on both sides of its bound, a 16-byte buffer throughout: at the bound the answer
    // is the short read, spelled with the limit itself so it moves with the limit; one past the
    // bound it is the count, spelled as a literal, so a bound moved by one stops refusing the
    // header that sits one past the bound this file was written for.
    write_header(&header, 6, ple_token_count_max, 16, 3);
    try expectError(error.TruncatedPleCase, read_ple_case(&header));
    write_header(&header, 6, 4_097, 16, 3);
    try expectError(error.TooManyPleTokens, read_ple_case(&header));
    write_header(&header, 6, 4, ple_head_count_max, 3);
    try expectError(error.TruncatedPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 65, 3);
    try expectError(error.TooManyPleHeads, read_ple_case(&header));
    write_header(&header, 6, 4, 16, ple_ngram_size_max);
    try expectError(error.TruncatedPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 16, 9);
    try expectError(error.TooManyPleNgrams, read_ple_case(&header));
    write_header(&header, 6, 4_097, 65, 3);
    try expectError(error.TooManyPleTokens, read_ple_case(&header));
    write_header(&header, 6, 4, 65, 9);
    try expectError(error.TooManyPleHeads, read_ple_case(&header));
    const first_len: u32 = 372; // bytes of the real first case
    for ([_]u32{ 16 + 8, 16 + 288 + 4 - 1, first_len - 1 }) |cut| {
        try expectError(error.TruncatedPleCase, read_ple_case(ple_bytes[0..cut]));
    }
    try expectError(error.TruncatedPleHeader, read_ple_case(ple_bytes[0 .. ple_header_bytes - 1]));
    try expectError(error.TruncatedPleCase, read_ple_case(ple_bytes[1932 .. file_bytes - 1]));
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |index| {
        const progress = try read_ple_case(rest);
        assert(progress.case.token_count == token_counts[index]);
        rest = progress.rest;
    }
    try expectEqual(@as(u64, 0), rest.len); // the four cases cover the file
    try expectError(error.TruncatedPleHeader, read_ple_case(rest));
}

fn write_header(into: []u8, op_id: u32, tokens: u32, heads: u32, grams: u32) void {
    std.mem.writeInt(u32, into[0..4], op_id, .little);
    std.mem.writeInt(u32, into[4..8], tokens, .little);
    std.mem.writeInt(u32, into[8..12], heads, .little);
    std.mem.writeInt(u32, into[12..16], grams, .little);
}

test "neither framing can read the other's cases" {
    // The second framing reads a file of its own kinds; this file declares the seventh kind, so its
    // header is refused before any section is measured.
    var walk = try sample.OpCases.init(ple_bytes, sample.op_id_hc_mix);
    try expectError(error.UnknownOp, walk.next());
    try expectError(error.UnknownOp, sample.read_op_case(ple_bytes, sample.op_id_mrope));
    try expectError(error.UnknownPleOp, read_ple_case(ops_table.bytes_of("mrope.bin")));
    try expectError(error.UnknownPleOp, read_ple_case(ops_table.bytes_of("hc_mix.bin")));
}

test "the generated README states this file's framing, counts and rows" {
    // The needles are quoted from the regenerated README, one per number-bearing sentence.
    const heading = "## PLE n-gram row lookup (the third framing)";
    try expect(std.mem.indexOf(u8, ops_readme, heading) != null);
    try expectStringEqual(
        "The 10 .bin files this run writes cost 2839684 bytes in all.",
        ops_table.total_sentence,
    );
    try expect(std.mem.indexOf(u8, ops_readme, ops_table.total_sentence) != null);
    const needles = [_][]const u8{
        "`op_id` | `u32` | the case kind, `6`; the second framing's kinds are `0` to `5`",
        "n-gram size 3\n(`qwen4exp.ple.ngram_size`, qwen4exp.cpp:85), heads per n-gram 8",
        "(`qwen4exp.ple.heads_per_ngram`, :86), heads 16 as (ngram_size - 1) x",
        "heads_per_ngram at :95, and the EOS token id 248044",
        "(`qwen4exp.ple.eos_token_id`, :88). All three arrays are uint64 arrays in the shard,",
        "src/llama-hparams.h:322-323 only after that check, while `ple_layer_multipliers` stays",
        "multipliers: 23703573157769 20109073645365 8052911324071",
        "head 0: 0, 20000003, 20000003",
        "head 15: 300001275, 20000171, 320001446",
        "`tokenizer.ggml.tokens` of the shard counts 248320 ids, so the highest id this",
        "file records, `248319`, is one below that size.",
        "| 0 | 1 | 248319 | 16 | 11864469 | 176514610 |",
        "| 1 | 2 | 248044 248319 | 32 | 9663979 | 170054832 |",
        "| 2 | 12 | 248319 248318 248044 248319 248318 7 248319 248318 0 2 248319 248319 | 192 |",
        "| 192 | 11864469 | 176514610 |",
        "| 3 | 3 | 248319 248319 248319 | 48 | 11864469 | 176514610 |",
        "One case costs 16 + 8 x (1 + ngram_size + 2 x head_count) + 4 x token_count x",
        "every row index of `ple_rows.bin`, which Strata computes on the host because",
    };
    for (needles) |needle| {
        try expect(std.mem.indexOf(u8, ops_readme, needle) != null);
    }
    const at_heading = std.mem.indexOf(u8, ops_readme, heading).?;
    const at_table = std.mem.indexOf(u8, ops_readme, "| case | tokens | token ids | rows |").?;
    const at_total = std.mem.indexOf(u8, ops_readme, ops_table.total_sentence).?;
    assert(at_heading < at_table and at_table < at_total); // the section sits where it reads
}
