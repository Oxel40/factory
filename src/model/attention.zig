//! One token through the full-attention mixer, the graph `build_layer_attn` of
//! `src/models/qwen4exp.cpp` builds: the q, k and v projections, an RMSNorm of every query and key
//! head, the mRoPE that turns the first `rope.dimension_count` dimensions of a head, the dense
//! attention over the keys this token has cached, the output gate and the output projection. Every
//! stage is the M2 op of the same name, so the bits this answers are the bits `src/ops/` was
//! measured against.
//!
//! The projection of `attn_q.weight` holds a query and a gate per head, interleaved: the reference
//! reaches head `h` at `2 * head_elements * h` and its gate one `head_elements` later, which is why
//! `Shape.q_columns` is twice `Shape.out_rows`.
//!
//! The cached keys and values live in a `Cache` the caller owns, laid out the way `ops.attention`
//! reads them -- one block per KV head, `Cache.rows` rows of `head_elements` elements each.
//! `Cache.rows` is the capacity, fixed when the cache is carved: the token at position `p` writes
//! row `p` and attends rows `0..p`, so the caller allocates it once and hands the same cache to
//! every step. The mask has one value per cache row and the mixer reads the first `position + 1`
//! of them; a row the mask hides with `-inf` gets a weight of exactly 0, so it cannot move the
//! answer.
//!
//! The layer around the mixer is not here: the hyper-connection mix, the combine and the
//! feed-forward network come later, so this ends at the mixer's own output vector.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");
const ops_attention = @import("../ops/attention.zig");
const ops_matvec = @import("../ops/matvec.zig");
const ops_rope = @import("../ops/rope.zig");
const ops_rms_norm = @import("../ops/rms_norm.zig");

const model_config = @import("config.zig");
const weights = @import("weights.zig");

const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;

const Tensor = gguf_model_files.Tensor;

/// The counts the mixer and its buffers are sized from, read out of `weights.Derived`.
pub const Shape = struct {
    embd: u64, // the vector in and the vector out: `n_embd`
    q_columns: u64, // rows of `attn_q.weight`: a query and a gate per head, `2 * out_rows`
    kv_columns: u64, // rows of `attn_k.weight`: `kv_heads * head_elements`
    v_columns: u64, // rows of `attn_v.weight`: `kv_heads * value_len`
    out_rows: u64, // the concatenated query: `query_heads * head_elements`
    head_elements: u64, // one head of q, of k and of v: `attention.key_length`
    query_heads: u64, // `attention.head_count`
    kv_heads: u64, // `attention.head_count_kv`
    row_elements: u64, // the widest weight row the mixer reads, in elements
    total_elements: u64, // the caller's buffer `Buffers.from_slice` carves
};

/// Why the mixer's caller cannot be answered.
pub const Error = error{
    /// `memory` holds no f32 values at all.
    NoMemory,

    /// `memory` is not exactly `Shape.total_elements` f32 values long.
    BufferLengthMismatch,

    /// `memory` is not exactly `cache_elements` f32 values long.
    CacheLengthMismatch,

    /// The cache holds no row at this position: it is at or past the capacity the cache was carved
    /// with.
    CacheFull,

    /// The position is not the next row the cache offers, so a row inside the range this token
    /// attends would hold nothing any token wrote.
    PositionOutOfOrder,

    /// The capacity is past `cache_positions_max`, where the model stops keeping every token: above
    /// it the indexer of M7 selects a subset and this mixer reads every row it holds.
    CapacityBeyondSelection,

    /// `mask` does not hold one value per row of the cache.
    MaskLengthMismatch,

    /// The largest of the mask values for the rows this token reads is not finite, the guard
    /// `attention` answers `AllKeysMasked` for. The mixer refuses before it writes a row.
    AllKeysMasked,

    /// A `rope.dimension_sections` entry is negative, where the op's widths are unsigned.
    RopeSectionInvalid,

    /// `rope.dimension_count` reaches past one head, so no dimension of it would be left copied.
    RopeBeyondHead,
};

/// The counts of `Shape` for the tensors `weights.Binder.derived` priced. Each guard states a
/// relation between the file's dimensions that `derived` established, so it is asserted rather than
/// answered with an error: no record that function returns breaks one.
pub fn shape(derived: *const weights.Derived) Shape {
    const embd: u64 = derived.n_embd;
    const key_len: u64 = derived.key_len;
    const value_len: u64 = derived.value_len;
    assert(key_len == value_len); // the reference asserts its head key and value lengths match
    const head_elements: u64 = key_len;

    const q_columns: u64 = derived.attn_q_columns;
    const kv_columns: u64 = derived.attn_kv_columns;
    const v_columns: u64 = derived.attn_v_columns;
    const out_rows: u64 = derived.attn_out_rows;
    assert(out_rows >= head_elements); // `require` read a first dimension of at least one
    const gated: u64 = 2 * out_rows; // a query and a gate per head
    assert(gated > out_rows); // the product did not wrap
    assert(q_columns == gated); // the gated QKV the binder priced `attn_q_columns` against

    assert(kv_columns >= head_elements and kv_columns % head_elements == 0); // whole KV heads
    const kv_heads: u64 = kv_columns / head_elements;
    assert(v_columns == kv_heads * value_len); // one value row per KV head
    assert(out_rows % value_len == 0); // whole query heads
    const query_heads: u64 = out_rows / value_len;
    assert(query_heads >= kv_heads and query_heads % kv_heads == 0); // exact groups, the fold

    const row_elements: u64 = @max(embd, out_rows);
    assert(row_elements >= embd and row_elements >= out_rows); // the widest row fits its scratch

    var s: Shape = .{
        .embd = embd,
        .q_columns = q_columns,
        .kv_columns = kv_columns,
        .v_columns = v_columns,
        .out_rows = out_rows,
        .head_elements = head_elements,
        .query_heads = query_heads,
        .kv_heads = kv_heads,
        .row_elements = row_elements,
        .total_elements = 0, // priced below, from the table `from_slice` carves by
    };
    var total: u64 = 0; // units: f32 elements of the caller's buffer
    for (parts_of(&s)) |part| {
        total += part; // 47 104 for the real model, nowhere near `maxInt(u64)`
        assert(total >= part); // the running sum never wrapped
    }
    s.total_elements = total;
    assert(total > row_elements); // the buffer is longer than any one of its views
    return s;
}

/// Every buffer the mixer writes, a view into one caller-owned run of f32 values.
pub const Buffers = struct {
    q_full: []f32, // the q projection: a query row and a gate row per head, interleaved
    gate: []f32, // the gate half of `q_full`, in the order `ops.attention` reads its gate
    q: []f32, // the query half of `q_full`, normalized
    q_turned: []f32, // `q` after mRoPE, the vector the attention scores
    k: []f32, // the k projection, normalized; mRoPE reads it and writes the cache row
    v: []f32, // the v projection
    q_norm_weight: []f32, // `attn_q_norm.weight` dequantized, one `head_elements` row
    k_norm_weight: []f32, // `attn_k_norm.weight` dequantized, the same width
    attn: []f32, // the attention's answer, gated: one value per element of `q`
    input_row: []f32, // scratch for one matvec's quantized input row, four bytes an element
    out: []f32, // the mixer's `n_embd` values, the output projection's answer

    /// Carve this struct's buffers out of `memory`, in the order the fields are declared. The
    /// result borrows `memory`, which the caller owns and keeps alive for as long as the views are
    /// read.
    pub fn from_slice(memory: []f32, s: *const Shape) Error!Buffers {
        if (memory.len == 0) return Error.NoMemory; // an empty run, before any count is read
        const parts: [part_count]u64 = parts_of(s);
        var total: u64 = 0; // units: f32 elements the parts price
        for (parts) |part| {
            total += part;
            assert(total >= part); // the running sum never wrapped
        }
        assert(total == s.total_elements); // `shape` and `parts_of` price one layout
        if (@as(u64, memory.len) != total) return Error.BufferLengthMismatch;

        var cursor: Cursor = .{ .memory = memory };
        const b: Buffers = .{
            .q_full = cursor.take(s.q_columns),
            .gate = cursor.take(s.out_rows),
            .q = cursor.take(s.out_rows),
            .q_turned = cursor.take(s.out_rows),
            .k = cursor.take(s.kv_columns),
            .v = cursor.take(s.v_columns),
            .q_norm_weight = cursor.take(s.head_elements),
            .k_norm_weight = cursor.take(s.head_elements),
            .attn = cursor.take(s.out_rows),
            .input_row = cursor.take(s.row_elements),
            .out = cursor.take(s.embd),
        };
        assert(cursor.at == memory.len); // postcondition: the carve used the whole buffer
        for ([_]u64{ @intCast(b.q_full.len), @intCast(b.q.len), @intCast(b.out.len) }) |len| {
            assert(len > 0); // postcondition: no view came out empty
        }
        return b;
    }
};

/// The number of fields `Buffers` declares: `parts_of` returns one length for each, in the order
/// they are declared, and `from_slice` carves in that same order.
const part_count = @typeInfo(Buffers).@"struct".field_names.len;

/// The length of each field of `Buffers`, in the declaration order `from_slice` carves in.
fn parts_of(s: *const Shape) [part_count]u64 {
    return .{
        s.q_columns, s.out_rows,      s.out_rows,      s.out_rows, s.kv_columns,
        s.v_columns, s.head_elements, s.head_elements, s.out_rows, s.row_elements,
        s.embd,
    };
}

/// A run of f32 values handed out in order, so a carve cannot leave a gap or overlap two views.
/// Both carves below accept a run only at the exact length they price, so the end of every view
/// they hand out sits inside the run; the cursor's own end is asserted at the end of each carve.
const Cursor = struct {
    memory: []f32,
    at: u64 = 0, // units: f32 elements handed out so far

    fn take(self: *Cursor, count: u64) []f32 {
        const view: []f32 = self.memory[self.at .. self.at + count];
        self.at += count;
        return view;
    }
};

/// The largest cache capacity this mixer accepts, in rows. At or below it the model keeps every
/// token: `qsa_parity.cpp` of Strata's kernels keeps `min(n_kv, top_k + REF_R - 1)` of them, and
/// this model's `top_k` of 2048 over a 4-token block is 2051 rows. Above it the indexer selects a
/// subset, which arrives with M7. Units: cache rows.
pub const cache_positions_max: u64 = 2051;

/// The keys and values one token attends over, in the layout `ops.attention` reads: one block of
/// `rows` rows per KV head, each row `head_elements` elements. `written` counts the rows the mixer
/// has appended, and `scores` is the scratch the attention op prices one slot per row.
pub const Cache = struct {
    keys: []f32, // `kv_heads` blocks of `rows` rows of the key head
    values: []f32, // the same shape, the value rows those keys read
    scores: []f32, // one slot per cache row, the attention's weights of the last query head
    rows: u64, // the capacity: rows per KV head the views hold, fixed at the carve
    written: u64, // rows written in order so far, the position the next token must carry

    /// Carve a cache of `rows` rows out of `memory`, which the caller owns and keeps alive for as
    /// long as the mixer reads the views. Nothing here is zeroed: the mixer reads only rows a token
    /// wrote, and every other row is one the caller's mask hides.
    pub fn from_slice(memory: []f32, s: *const Shape, rows: u64) Error!Cache {
        if (memory.len == 0) return Error.NoMemory; // an empty run, before any count is read
        if (rows == 0) return Error.CacheLengthMismatch; // no row prices no memory to carve
        // Above the capacity the model's attention is no longer dense: M7's indexer selects.
        if (rows > cache_positions_max) return Error.CapacityBeyondSelection;
        const want: u64 = cache_elements(s, rows);
        if (@as(u64, memory.len) != want) return Error.CacheLengthMismatch;

        var cursor: Cursor = .{ .memory = memory };
        const block: u64 = s.kv_heads * rows * s.head_elements; // one of keys, one of values
        const c: Cache = .{
            .keys = cursor.take(block),
            .values = cursor.take(block),
            .scores = cursor.take(rows),
            .rows = rows,
            .written = 0,
        };
        assert(cursor.at == memory.len); // postcondition: the carve used the whole buffer
        assert(@as(u64, c.keys.len) == @as(u64, c.values.len)); // the op asserts they match
        assert(@as(u64, c.scores.len) == rows); // one score slot per mask value
        return c;
    }
};

/// The f32 values a `Cache` of `rows` rows needs: the key block, the value block and the score
/// scratch. `rows` is at least one, because a cache with no row has nothing to attend to.
pub fn cache_elements(s: *const Shape, rows: u64) u64 {
    assert(rows >= 1); // no row, no key
    const block: u64 = s.kv_heads * rows * s.head_elements; // one KV head's rows of one operand
    assert(block >= s.kv_heads and block >= rows); // the product did not wrap
    const total: u64 = 2 * block + rows;
    assert(total > block); // nor did the sum of the two blocks and the scratch
    return total;
}

/// The nine parameters of the reference's `ggml_rope_multi` for the model this config describes,
/// the ones `build_layer_attn` passes for `Qcur` and for `Kcur`. The five the config does not carry
/// are the values the `mrope` golden record holds for this model.
pub fn rope_parameters(config: *const model_config.Config) Error!ops_rope.Parameters {
    var sections: [4]u32 = undefined; // the widths the op counts pairs with
    for (config.rope_dimension_sections, 0..) |section, at| {
        if (section < 0) return Error.RopeSectionInvalid; // unsigned widths, from signed metadata
        sections[at] = @intCast(section);
    }
    if (config.rope_dimension_count > config.attention_key_length) return Error.RopeBeyondHead;
    return .{
        .n_rot = config.rope_dimension_count,
        .sections = sections,
        .freq_base = config.rope_freq_base,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = config.context_length,
    };
}

/// One projection: `tensor`'s rows against `x`, the answer in `out`, `row` as `matvec`'s input-row
/// scratch, at least four bytes an element of the row.
fn project(out: []f32, tensor: Tensor, x: []const f32, row: []f32) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    const row_count: u64 = tensor.info.dimensions[1];
    assert(row_count == @as(u64, out.len)); // precondition: one output value per row
    assert(row_elements == @as(u64, x.len)); // and one input value per element of a row
    try ops_matvec.matvec(out, tensor, 0, x, std.mem.sliceAsBytes(row));
}

/// One norm tensor -- `attn_q_norm.weight`, `attn_k_norm.weight` -- dequantized whole into `dest`.
fn dequantize_vector(tensor: Tensor, dest: []f32) !void {
    // The model file stores a head norm as one dimension of `head_elements` values, and
    // `gguf/tensor_info.zig` leaves 1 in every slot past the rank it read, so the row below is
    // `dimensions[0]` wide whether the file wrote one dimension or two.
    assert(tensor.info.dimensions[1] == 1); // one row, read again by every head
    assert(@as(u64, tensor.info.dimensions[0]) == @as(u64, dest.len)); // exactly `dest`
    try quant_dequantize.dequantize_rows(tensor, 0, dest);
    assert(dest.len > 0); // postcondition: a whole row went in, never an empty run
}

/// The split of `q_full` and the RMSNorm of every query head, the reference's `build_norm`:
/// the strided `Qcur` view of it. Head `h`'s query is `q_full`'s elements
/// `2 * head_elements * h .. 2 * head_elements * h + head_elements`, and its gate the
/// `head_elements` after them. The gate is copied, not normalized: the reference norms `Qcur` and
/// leaves the gate view of Qcur_full alone.
fn split_norm_query(b: *Buffers, s: *const Shape, epsilon: f32) void {
    const width: u64 = s.head_elements;
    assert(@as(u64, b.q_norm_weight.len) == width); // precondition: one weight per head element
    assert(@as(u64, b.q_full.len) == s.q_columns and s.q_columns == 2 * s.out_rows);
    assert(@as(u64, b.q.len) == s.out_rows and @as(u64, b.gate.len) == s.out_rows);
    for (0..s.query_heads) |head| {
        const at: u64 = head * (2 * width); // this head's query and gate, interleaved
        const next: u64 = head * width; // and its run of the two output vectors
        assert(at + 2 * width <= b.q_full.len); // the walk stays inside the projection
        assert(next + width <= b.q.len and next + width <= b.gate.len);
        ops_rms_norm.rms_norm(
            b.q[next .. next + width],
            b.q_full[at .. at + width],
            b.q_norm_weight,
            epsilon,
        );
        @memcpy(b.gate[next .. next + width], b.q_full[at + width .. at + 2 * width]);
    }
}

/// The RMSNorm of every key head, in place over `k`: `rms_norm` reads an input element before
/// it writes that element of its output, and the mean comes first, so one buffer holds both.
fn norm_key(b: *Buffers, s: *const Shape, epsilon: f32) void {
    const width: u64 = s.head_elements;
    assert(@as(u64, b.k_norm_weight.len) == width); // precondition: one weight per head element
    assert(@as(u64, b.k.len) == s.kv_columns and s.kv_columns == s.kv_heads * width);
    for (0..s.kv_heads) |head| {
        assert((head + 1) * width <= b.k.len); // the walk stays inside the projection
        ops_rms_norm.rms_norm(
            b.k[head * width .. (head + 1) * width],
            b.k[head * width .. (head + 1) * width],
            b.k_norm_weight,
            epsilon,
        );
    }
    assert(@as(u64, b.k.len) == s.kv_heads * width); // postcondition: every head was normed
}

/// This token's row in the cache, for every KV head: the key mRoPE writes there, and the projected
/// value. The row is `(head, position)`, so head `h`'s block is `rows` rows wide and the token at
/// the next position lands one `head_elements` further in. One rope call per head, because a head's
/// cache row is contiguous while `k`'s heads are strided by the cache's own row count.
fn cache_token(
    b: *Buffers,
    s: *const Shape,
    cache: *Cache,
    position: u64,
    positions: [4]i32,
    rope: ops_rope.Parameters,
) void {
    const width: u64 = s.head_elements;
    assert(cache.rows >= 1 and position < cache.rows); // precondition: the cache holds that row
    assert(cache.keys.len == s.kv_heads * cache.rows * width); // the length `cache_elements` priced
    // a partial rope, the op's own guard: it turns pairs inside `n_rot` and copies the rest
    assert(width <= std.math.maxInt(u32) and rope.n_rot <= @as(u32, @intCast(width)));
    for (0..s.kv_heads) |head| {
        const at: u64 = (head * cache.rows + position) * width;
        assert(at + width <= cache.keys.len and at + width <= cache.values.len);
        ops_rope.mrope(
            cache.keys[at .. at + width],
            b.k[head * width .. (head + 1) * width],
            @intCast(width),
            positions,
            rope,
        );
        @memcpy(cache.values[at .. at + width], b.v[head * width .. (head + 1) * width]);
    }
}

/// One token at position `position`, through the attention mixer. `input` is the `Shape.embd`
/// the layer reads and `b.out` with its `Shape.embd` values; `cache` comes back with this token in
/// row `position` of every KV head, and the token attends the rows `0..position` of the cache.
/// `rope` is the model's `rope_parameters`,
/// `mask` one value per row of `cache` -- `0.0` where the token may attend, `-inf` where it may not
/// -- and `scale` the `kq_scale` of the reference, `1 / sqrt(head_elements)` unless the model
/// overrides it. `epsilon` is the config's `layer_norm_rms_epsilon`, what both norms divide by. A
/// mask that hides every one of the rows this token reads answers `AllKeysMasked` before the mixer
/// writes anything: the cache keeps every byte and every row count it had, so the same position can
/// be stepped again.
pub fn step(
    b: *Buffers,
    s: *const Shape,
    mixer: *const weights.Attention,
    cache: *Cache,
    rope: ops_rope.Parameters,
    position: u64,
    mask: []const f32,
    scale: f32,
    epsilon: f32,
    input: []const f32,
) !void {
    assert(@as(u64, input.len) == s.embd); // precondition: a whole row in
    assert(@as(u64, b.out.len) == s.embd); // and one row out
    assert(epsilon > 0.0 and std.math.isFinite(epsilon)); // both norms divide by a root of it
    assert(scale > 0.0 and std.math.isFinite(scale)); // the scores are scaled, never flipped

    if (@as(u64, mask.len) != cache.rows) return Error.MaskLengthMismatch; // one value per key
    if (position >= cache.rows) return Error.CacheFull; // no row of the cache holds this position
    if (position != cache.written) return Error.PositionOutOfOrder; // rows land in position order
    // The attention's own refusal, read while the cache still holds nothing for this token.
    if (ops_attention.every_key_hidden(mask[0 .. position + 1])) return Error.AllKeysMasked;

    const positions: [4]i32 = @splat(@intCast(position)); // text: one position, every section
    try project(b.q_full, mixer.q, input, b.input_row); // the query and gate projection
    try project(b.k, mixer.k, input, b.input_row); // the key projection
    try project(b.v, mixer.v, input, b.input_row); // and the value projection
    try dequantize_vector(mixer.q_norm, b.q_norm_weight); // the two norm rows
    try dequantize_vector(mixer.k_norm, b.k_norm_weight);
    assert(s.head_elements <= std.math.maxInt(u32)); // the width the two ops take as `u32`
    const width: u32 = @intCast(s.head_elements);

    split_norm_query(b, s, epsilon);
    norm_key(b, s, epsilon);
    // The key is turned as it lands in the cache, by `cache_token`: a head's cache row is one
    // contiguous run and `mrope` refuses an `out` that aliases its `x`.
    ops_rope.mrope(b.q_turned, b.q, width, positions, rope);
    cache_token(b, s, cache, position, positions, rope);
    cache.written += 1; // this token is now one of the keys the next token reads

    // `ops.attention` reads `mask.len` rows for every KV head, so the mixer hands it one KV head at
    // a time: that head's rows `0..position`, contiguous at the head's own stride, and the query
    // heads that read them. The op works one query head at a time, so this answers what one call
    // over the whole cache answers, and no row past `position` is read at all.
    const group: u64 = s.query_heads / s.kv_heads; // query heads sharing one KV head
    const rows_visible: u64 = position + 1; // rows 0..position
    const head_block: u64 = cache.rows * s.head_elements; // one KV head inside the block
    const visible: u64 = rows_visible * s.head_elements; // the prefix of it this token reads
    assert(rows_visible <= cache.rows and visible <= cache.keys.len); // the prefix is inside a view
    assert(@as(u64, cache.scores.len) == cache.rows); // one scratch slot per row of the cache
    for (0..s.kv_heads) |head| {
        const q_at: u64 = head * group * s.head_elements; // this group's query heads
        const k_at: u64 = head * head_block; // and the block of the KV head they read
        try ops_attention.attention(
            b.attn[q_at .. q_at + group * s.head_elements],
            b.q_turned[q_at .. q_at + group * s.head_elements],
            b.gate[q_at .. q_at + group * s.head_elements],
            cache.keys[k_at .. k_at + visible],
            cache.values[k_at .. k_at + visible],
            mask[0..rows_visible],
            cache.scores[0..rows_visible],
            scale,
            width,
        );
    }
    try project(b.out, mixer.out, b.attn, b.input_row);
    assert(@as(u64, b.attn.len) == s.out_rows); // postcondition: one value per query element
}

comptime {
    _ = &step; // anchored so an unbuilt caller cannot hide a compile error in this file
}

// Every fixture tensor is F32: a projection answers an exact integer, and its rows select elements
// a projected value says which row of which tensor the mixer read. The q, k and v rows differ from
// each other, and the norm rows scale by position: a stage reading the wrong tensor, or reading the
// wrong half of `q_full`, answers something else.

/// The one-head fixture: the whole architecture at the smallest size the arithmetic survives. One
/// query head and one KV head of four elements each, and `n_embd` 3.
const small: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 3;
    d.key_len = 4;
    d.value_len = 4;
    d.attn_q_columns = 8; // two rows per head: one query, one gate
    d.attn_kv_columns = 4;
    d.attn_v_columns = 4;
    d.attn_out_rows = 4;
    break :blk d;
};

/// The four-head fixture: four query heads and two KV heads of two elements each, so the walk over
/// heads has room to put a head in the wrong row.
const wide: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 3;
    d.key_len = 2;
    d.value_len = 2;
    d.attn_q_columns = 16; // four heads, two rows each
    d.attn_kv_columns = 4; // two KV heads
    d.attn_v_columns = 4;
    d.attn_out_rows = 8;
    break :blk d;
};

const small_shape: Shape = shape(&small); // one head of 4, `row_elements` 4, 47 elements
const wide_shape: Shape = shape(&wide); // 4 query heads, 2 KV heads of 2, `row_elements` 8, 71

/// The token every fixture projects: three elements, `n_embd`.
const token: [3]f32 = .{ 2, 3, 4 };

/// `attn_q.weight`: head 0's query row (2, 3, 4, 5) then its gate row (6, 7, 9, 4).
const q_values = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 2, 0, 0 };

/// `attn_k.weight`: head 0's key row, 1, 5, 3, 9 of the token above.
const k_values = [_]f32{ 1, 1, -1, 1, 1, 0, 0, 1, 0, 1, 1, 1 };

/// `attn_v.weight`: head 0's value row, 9, 2, 3, 4.
const v_values = [_]f32{ 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1 };

/// `attn_output.weight`: three rows over the four elements of the head; the last sums two of them.
const out_values = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1 };

/// `attn_q_norm.weight` and `attn_k_norm.weight`, one row of four, scaled differently per position.
const q_norm_values = [_]f32{ 1, 2, 3, 4 };
const k_norm_values = [_]f32{ 4, 3, 2, 1 };

/// The four-head fixture: four query heads of two elements each -- query, gate, query, gate, and so
/// on -- and two KV heads. No two heads read the same elements: head 0's rows read elements 0, 1,
/// query is 2, 3 and its gate 5, 6; head 1's 4, 9 and 4, 6; head 2's 7, 8 and 11, 13; head 3's 6, 9
/// and 12, 16.
const wide_q_values = [_]f32{
    1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, // head 0: query 2, 3; gate 5, 6
    0, 0, 1, 1, 1, 1, 2, 0, 0, 0, 2, 0, // head 1: query 4, 9; gate 4, 6
    0, 1, 1, 1, 2, 0, 2, 1, 0, 1, 1, 2, // head 2: query 7, 8; gate 11, 13
    3, 0, 0, 0, 3, 0, 0, 0, 3, 1, 2, 3, // head 3: query 6, 9; gate 12, 16
};
const wide_k_values = [_]f32{ 1, 0, 1, 0, 1, 1, 2, 0, 0, 0, 2, 0 }; // KV head 0: 6, 7; head 1: 4, 6
const wide_v_values = [_]f32{ 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1 }; // KV head 0: 5, 9; head 1: 3, 4
const wide_out_values = [_]f32{
    1, 1, 1, 1, 0, 0, 0, 0, // output element 0 is head 0 and head 1
    0, 0, 0, 0, 1, 1, 1, 1, // output element 1 is head 2 and head 3
    1, 0, 1, 0, 1, 0, 1, 0, // output element 2 is every other element of every head
};
const wide_norm_values = [_]f32{ 3, 5 };

/// Test helper: the bytes of `values`, little-endian f32, the order a `.f32` tensor holds.
fn tensor_bytes(comptime values: []const f32) [values.len * 4]u8 {
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |value, at| {
        const first = at * 4;
        std.mem.writeInt(u32, bytes[first..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

/// Test helper: an F32 tensor of `columns` elements per row and `rows` rows, over `bytes`, the
/// caller keeps alive for as long as the tensor is read.
fn tensor_of(name: []const u8, columns: u64, rows: u64, bytes: []const u8) Tensor {
    assert(@as(u64, bytes.len) == columns * rows * 4); // the bytes hold the whole tensor
    return .{
        .info = .{
            .name = name,
            .dimensions = .{ columns, rows, 1, 1 },
            .dimension_count = 2,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// The six tensors of `weights.Attention` for the one-head fixture.
fn small_mixer() weights.Attention {
    const bytes = struct {
        const q: [q_values.len * 4]u8 = tensor_bytes(&q_values);
        const k: [k_values.len * 4]u8 = tensor_bytes(&k_values);
        const v: [v_values.len * 4]u8 = tensor_bytes(&v_values);
        const out: [out_values.len * 4]u8 = tensor_bytes(&out_values);
        const q_norm: [q_norm_values.len * 4]u8 = tensor_bytes(&q_norm_values);
        const k_norm: [k_norm_values.len * 4]u8 = tensor_bytes(&k_norm_values);
        const one: [4]u8 = tensor_bytes(&[_]f32{0}); // the four tensors `step` never reads
    };
    return .{
        .q = tensor_of("attn_q.weight", 3, 8, &bytes.q),
        .k = tensor_of("attn_k.weight", 3, 4, &bytes.k),
        .v = tensor_of("attn_v.weight", 3, 4, &bytes.v),
        .out = tensor_of("attn_output.weight", 4, 3, &bytes.out),
        .q_norm = tensor_of("attn_q_norm.weight", 4, 1, &bytes.q_norm),
        .k_norm = tensor_of("attn_k_norm.weight", 4, 1, &bytes.k_norm),
        // The indexer's four tensors, which this mixer never reads: the full-attention path of the
        // reference reaches for no indexer weight.
        .index_q = tensor_of("wq_b.weight", 1, 1, &bytes.one),
        .index_k = tensor_of("wk.weight", 1, 1, &bytes.one),
        .index_q_norm = tensor_of("q_norm.weight", 1, 1, &bytes.one),
        .index_k_norm = tensor_of("k_norm.weight", 1, 1, &bytes.one),
    };
}

/// The same for the four-head fixture: `head_elements` 2, four query heads, two KV heads.
fn wide_mixer() weights.Attention {
    const bytes = struct {
        const q: [wide_q_values.len * 4]u8 = tensor_bytes(&wide_q_values);
        const k: [wide_k_values.len * 4]u8 = tensor_bytes(&wide_k_values);
        const v: [wide_v_values.len * 4]u8 = tensor_bytes(&wide_v_values);
        const out: [wide_out_values.len * 4]u8 = tensor_bytes(&wide_out_values);
        const q_norm: [wide_norm_values.len * 4]u8 = tensor_bytes(&wide_norm_values);
        const k_norm: [wide_norm_values.len * 4]u8 = tensor_bytes(&wide_norm_values);
        const one: [4]u8 = tensor_bytes(&[_]f32{0}); // the four tensors `step` never reads
    };
    return .{
        .q = tensor_of("attn_q.weight", 3, 16, &bytes.q),
        .k = tensor_of("attn_k.weight", 3, 4, &bytes.k),
        .v = tensor_of("attn_v.weight", 3, 4, &bytes.v),
        .out = tensor_of("attn_output.weight", 8, 3, &bytes.out),
        .q_norm = tensor_of("attn_q_norm.weight", 2, 1, &bytes.q_norm),
        .k_norm = tensor_of("attn_k_norm.weight", 2, 1, &bytes.k_norm),
        // The indexer's four tensors, which this mixer never reads: the full-attention path of the
        // reference reaches for no indexer weight.
        .index_q = tensor_of("wq_b.weight", 1, 1, &bytes.one),
        .index_k = tensor_of("wk.weight", 1, 1, &bytes.one),
        .index_q_norm = tensor_of("q_norm.weight", 1, 1, &bytes.one),
        .index_k_norm = tensor_of("k_norm.weight", 1, 1, &bytes.one),
    };
}

/// The mRoPE of the fixture: one pair of dimensions out of four, turned by the section that the
/// first position of `positions` drives. The real model's `n_rot` of 64 over a head of 256 is the
/// same shape with more pairs.
const small_rope: ops_rope.Parameters = .{
    .n_rot = 2,
    .sections = .{ 1, 0, 0, 0 },
    .freq_base = 10_000_000.0,
    .freq_scale = 1.0,
    .ext_factor = 0.0,
    .attn_factor = 1.0,
    .beta_fast = 32.0,
    .beta_slow = 1.0,
    .n_ctx_orig = 32,
};

/// The scale of the reference, `1 / sqrt(head_elements)`, for a head of four and of two elements.
const scale_of_four: f32 = 0.5;
const scale_of_two: f32 = 0.70710678118654752440;

/// `layer_norm_rms_epsilon` as the real config reads it.
const rms_epsilon: f32 = 1e-6;

test "shape reads the head counts the projections divide into" {
    try expectEqual(@as(u64, 4), small_shape.head_elements);
    try expectEqual(@as(u64, 1), small_shape.query_heads);
    try expectEqual(@as(u64, 1), small_shape.kv_heads);
    try expectEqual(@as(u64, 4), small_shape.row_elements); // max(n_embd 3, out_rows 4)
    try expectEqual(@as(u64, 47), small_shape.total_elements);

    try expectEqual(@as(u64, 2), wide_shape.head_elements);
    try expectEqual(@as(u64, 4), wide_shape.query_heads); // out_rows 8 over value_len 2
    try expectEqual(@as(u64, 2), wide_shape.kv_heads); // kv_columns 4 over key_len 2
    try expectEqual(@as(u64, 8), wide_shape.row_elements); // max(n_embd 3, out_rows 8)
    try expectEqual(@as(u64, 71), wide_shape.total_elements);
}

test "Buffers carves exactly the run it was given" {
    var memory: [47]f32 = undefined;
    const b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    try expectEqual(@as(u64, 8), b.q_full.len);
    try expectEqual(@as(u64, 4), b.gate.len);
    try expectEqual(@as(u64, 4), b.q.len);
    try expectEqual(@as(u64, 4), b.k.len);
    try expectEqual(@as(u64, 4), b.v.len);
    try expectEqual(@as(u64, 4), b.q_norm_weight.len);
    try expectEqual(@as(u64, 4), b.input_row.len); // max(n_embd 3, out_rows 4) of the fixture
    try expectEqual(@as(u64, 3), b.out.len);

    // The views do not overlap: the buffer holds 47 values and the carve walks it in order.
    const first: u64 = @intCast(@intFromPtr(b.q_full.ptr));
    const last: u64 = @intCast(@intFromPtr(b.out.ptr));
    try expect(last == first + 44 * 4); // the last view starts 44 values into the run
    b.q_full[0] = 7.0;
    try expectEqual(@as(f32, 7.0), memory[0]); // `from_slice` borrows the caller's run

    // The carve refuses a run of any other length, on each side of the price and at one value off.
    var one_short: [46]f32 = undefined; // one value short of the 47 `small_shape` prices
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&one_short, &small_shape));
    var one_long: [48]f32 = undefined; // one value past those 47
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&one_long, &small_shape));
    var five_short: [42]f32 = undefined; // five values short of 47
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&five_short, &small_shape));
    var three_short: [44]f32 = undefined; // three values short of 47
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&three_short, &small_shape));
    try expectError(Error.NoMemory, Buffers.from_slice(&[0]f32{}, &small_shape));

    var wide_memory: [71]f32 = undefined;
    const wb: Buffers = try Buffers.from_slice(&wide_memory, &wide_shape);
    try expectEqual(@as(u64, 16), wb.q_full.len);
    try expectEqual(@as(u64, 8), wb.attn.len);
    try expectEqual(@as(u64, 8), wb.input_row.len);
    try expectError( // one value short of the 71 the wide shape prices
        Error.BufferLengthMismatch,
        Buffers.from_slice(wide_memory[0..70], &wide_shape),
    );
    var wide_one_long: [72]f32 = undefined; // one value past 71
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&wide_one_long, &wide_shape));
}

test "cache_elements prices the two blocks and the score scratch" {
    try expectEqual(@as(u64, 9), cache_elements(&small_shape, 1)); // 4 + 4 of one KV head, 1 score
    try expectEqual(@as(u64, 18), cache_elements(&small_shape, 2));
    try expectEqual(@as(u64, 18), cache_elements(&wide_shape, 2)); // 8 + 8 of two heads, 2 scores

    var memory: [9]f32 = std.mem.zeroes([9]f32);
    const c: Cache = try Cache.from_slice(&memory, &small_shape, 1);
    try expectEqual(@as(u64, 4), c.keys.len);
    try expectEqual(@as(u64, 4), c.values.len);
    try expectEqual(@as(u64, 1), c.scores.len);
    try expectEqual(@as(u64, 1), c.rows);
    try expectEqual(@as(u64, 0), c.written);

    var one_short: [8]f32 = std.mem.zeroes([8]f32);
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(&one_short, &small_shape, 1));
    var one_long: [10]f32 = std.mem.zeroes([10]f32);
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(&one_long, &small_shape, 1));
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(&memory, &small_shape, 2));
    try expectError(Error.NoMemory, Cache.from_slice(&[0]f32{}, &small_shape, 1));
    // A cache of no row prices no memory at all, and the empty run is the guard the carve reads
    // first: this call trips both and answers the empty run's error.
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(&memory, &small_shape, 0));
    try expectError(Error.NoMemory, Cache.from_slice(&[0]f32{}, &small_shape, 0));

    // Two rows of two KV heads: each head's block is `rows` wide, so head 1 starts at element 4.
    var wide_memory: [18]f32 = std.mem.zeroes([18]f32);
    const wc: Cache = try Cache.from_slice(&wide_memory, &wide_shape, 2);
    try expectEqual(@as(u64, 8), wc.keys.len);
    try expectEqual(@as(u64, 2), wc.scores.len);
}

test "rope_parameters maps the rope metadata the config reads" {
    var config = std.mem.zeroes(model_config.Config);
    config.attention_key_length = 4; // the head the fixture's `Shape` reads
    config.context_length = 32;
    config.rope_dimension_count = 2;
    config.rope_dimension_sections = .{ 1, 2, 3, 0 }; // four different widths, in order
    config.rope_freq_base = 10_000_000.0;

    const p: ops_rope.Parameters = try rope_parameters(&config);
    try expectEqual(@as(u32, 2), p.n_rot);
    try expectEqual(@as(u32, 32), p.n_ctx_orig);
    try expectEqual(@as(f32, 10_000_000.0), p.freq_base);
    try expectEqual(@as(f32, 1.0), p.freq_scale); // the five the config does not carry
    try expectEqual(@as(f32, 0.0), p.ext_factor);
    try expectEqual(@as(f32, 1.0), p.attn_factor);
    try expectEqual(@as(f32, 32.0), p.beta_fast);
    try expectEqual(@as(f32, 1.0), p.beta_slow);
    for (p.sections, 0..) |section, at| {
        const want: [4]u32 = .{ 1, 2, 3, 0 };
        try expectEqual(want[at], section); // the order the sections are read in
    }
}

test "rope_parameters refuses metadata no head can hold" {
    var config = std.mem.zeroes(model_config.Config);
    config.attention_key_length = 4;
    config.context_length = 32;
    config.rope_dimension_count = 2;
    config.rope_dimension_sections = .{ 1, 0, 0, 0 };
    config.rope_freq_base = 10_000_000.0;

    var negative = config;
    negative.rope_dimension_sections = .{ 1, -1, 0, 0 }; // the op's widths are unsigned
    try expectError(Error.RopeSectionInvalid, rope_parameters(&negative));

    var past = config;
    past.rope_dimension_count = 5; // past the head of four: no dimension would be left unturned
    try expectError(Error.RopeBeyondHead, rope_parameters(&past));

    var at_head = config; // exactly one head turned, the rest copied, is what a partial rope is
    at_head.rope_dimension_count = 4;
    _ = try rope_parameters(&at_head);
}

test "one token through one query head and one KV head" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [9]f32 = std.mem.zeroes([9]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 1);
    const mixer: weights.Attention = small_mixer();
    const mask: [1]f32 = .{0.0};

    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &mask,
        scale_of_four,
        rms_epsilon,
        &token,
    );

    // The projections, exactly: the query row of head 0 then its gate row, and the key and value
    // rows of the same head.
    try expectEqualSlices(f32, &.{ 2, 3, 4, 5, 6, 7, 9, 4 }, b.q_full);
    try expectEqualSlices(f32, &.{ 6, 7, 9, 4 }, b.gate); // copied, never normalized
    try expectEqualSlices(f32, &.{ 9, 2, 3, 4 }, b.v);
    try expectEqual(@as(u64, 1), cache.written);

    // The key, normalized: squares 1 + 25 + 9 + 81 = 116, mean 29, and the weight row read in
    // order, so position 0 is scaled by the largest weight and position 3 by the smallest.
    try expectEqualSlices(f32, &.{ 0.7427813, 2.7854297, 1.114172, 1.6712579 }, b.k);
    // The query, normalized: squares 4 + 9 + 16 + 25 = 54, mean 13.5.
    try expectEqualSlices(f32, &.{ 0.5443311, 1.6329932, 3.2659864, 5.4433107 }, b.q);
    // Position 0 turns nothing: mRoPE's angle is 0, cosine 1 and sine 0, so the cache row of this
    // token is the normalized key, element for element.
    try expectEqualSlices(f32, &.{ 0.7427813, 2.7854297, 1.114172, 1.6712579 }, cache.keys);
    try expectEqualSlices(f32, &.{ 9, 2, 3, 4 }, cache.values);
    // One visible row: its softmax weight is exactly 1, so the answer is the value times the gate's
    // sigmoid -- 9 times sigmoid(6), 2 times sigmoid(7), 3 times sigmoid(9), 4 times sigmoid(4).
    try expectEqualSlices(f32, &.{ 8.977747, 1.998178, 2.99963, 3.928055 }, b.attn);
    // The output projection, the last row summing two elements of the head.
    try expectEqualSlices(f32, &.{ 8.977747, 1.998178, 6.927685 }, b.out);
}

/// Test helper: one token at `position` through a fresh two-row cache of the one-head fixture, the
/// rows before it filled by a filler token and the mask leaving only its own row visible, the
/// mixer's answer in `answer`.
fn one_token(t: []const f32, position: u64, answer: []f32) !void {
    assert(t.len == 3 and answer.len == 3); // the fixture's `n_embd`, in and out
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [18]f32 = std.mem.zeroes([18]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 2);
    const mixer: weights.Attention = small_mixer();
    var mask: [2]f32 = undefined;
    var filler: [3]f32 = .{ 1, 1, 1 };
    for (0..position) |row| { // the rows the cache must already hold, each with a mask of its own
        for (0..2) |seen| mask[seen] = if (seen <= row) 0.0 else -std.math.inf(f32);
        try step(
            &b,
            &small_shape,
            &mixer,
            &cache,
            small_rope,
            row,
            &mask,
            scale_of_four,
            rms_epsilon,
            &filler,
        );
    }
    for (0..2) |seen| mask[seen] = if (seen == position) 0.0 else -std.math.inf(f32);
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        position,
        &mask,
        scale_of_four,
        rms_epsilon,
        t,
    );
    @memcpy(answer, b.out);
}

test "a position past zero turns the query and the key the cache holds" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [36]f32 = std.mem.zeroes([36]f32); // four rows: keys, values, scores
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 4);
    const mixer: weights.Attention = small_mixer();

    // The same token at positions 0 to 3: each step writes the row its position names, and the mask
    // of each step hides the rows that position has not reached.
    var mask: [4]f32 = undefined;
    for (0..4) |position| {
        for (0..4) |row| mask[row] = if (row <= position) 0.0 else -std.math.inf(f32);
        try step(
            &b,
            &small_shape,
            &mixer,
            &cache,
            small_rope,
            position,
            &mask,
            scale_of_four,
            rms_epsilon,
            &token,
        );
    }
    try expectEqual(@as(u64, 4), cache.written);

    // The op of the same name, run by hand over the normalized vectors: one pair of dimensions of
    // each head, turned by the angle the last position drives.
    const at_three: [4]i32 = @splat(3);
    var turned_q: [4]f32 = undefined;
    var normed_q: [4]f32 = undefined;
    ops_rms_norm.rms_norm(&normed_q, b.q_full[0..4], &q_norm_values, rms_epsilon);
    ops_rope.mrope(&turned_q, &normed_q, 4, at_three, small_rope);
    try expectEqualSlices(f32, &turned_q, b.q_turned);

    // The key the same way: projection, norm, turn, landed in the row its position names.
    var scratch: [16]u8 = undefined; // matvec's input-row scratch, four bytes an element
    var raw_k: [4]f32 = undefined;
    try ops_matvec.matvec(&raw_k, mixer.k, 0, &token, &scratch);
    var turned_k: [4]f32 = undefined;
    var normed_k: [4]f32 = undefined;
    ops_rms_norm.rms_norm(&normed_k, &raw_k, &k_norm_values, rms_epsilon);
    ops_rope.mrope(&turned_k, &normed_k, 4, at_three, small_rope);
    try expectEqualSlices(f32, &turned_k, cache.keys[12..16]);

    // The turn moved both vectors: at position 0 they are the normalized ones the test above pins.
    try expect(@abs(turned_q[0] - 0.5443311) > 0.0001);
    try expect(@abs(turned_k[0] - 0.7427813) > 0.0001);
    // Row 0 is the first of those four steps, whose position turned nothing.
    try expect(!std.mem.eql(f32, &turned_k, cache.keys[0..4]));
}

test "four query heads and two KV heads, normed, turned, cached and attended" {
    var memory: [71]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &wide_shape);
    var cache_memory: [9]f32 = std.mem.zeroes([9]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &wide_shape, 1);
    const mixer: weights.Attention = wide_mixer();
    const mask: [1]f32 = .{0.0};

    try step(
        &b,
        &wide_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &mask,
        scale_of_two,
        rms_epsilon,
        &token,
    );

    // The whole mixer again, by hand from the ops: three projections, one RMSNorm per head, the
    // mRoPE, this token's two cache rows, the attention and the output projection.
    var scratch: [64]u8 = undefined; // matvec's input-row scratch, four bytes an element
    var q_oracle: [16]f32 = undefined;
    var k_oracle: [4]f32 = undefined;
    var v_oracle: [4]f32 = undefined;
    try ops_matvec.matvec(&q_oracle, mixer.q, 0, &token, &scratch);
    try ops_matvec.matvec(&k_oracle, mixer.k, 0, &token, &scratch);
    try ops_matvec.matvec(&v_oracle, mixer.v, 0, &token, &scratch);
    try expectEqualSlices(f32, &q_oracle, b.q_full);
    try expectEqualSlices(f32, &v_oracle, cache.values); // copied, untouched by every stage above

    var normed_q: [8]f32 = undefined;
    var gate_oracle: [8]f32 = undefined;
    for (0..4) |head| {
        ops_rms_norm.rms_norm(
            normed_q[head * 2 ..][0..2],
            q_oracle[head * 4 ..][0..2],
            &wide_norm_values,
            rms_epsilon,
        );
        @memcpy(gate_oracle[head * 2 ..][0..2], q_oracle[head * 4 + 2 ..][0..2]);
    }
    try expectEqualSlices(f32, &gate_oracle, b.gate);

    var normed_k: [4]f32 = undefined;
    ops_rms_norm.rms_norm(normed_k[0..2], k_oracle[0..2], &wide_norm_values, rms_epsilon);
    ops_rms_norm.rms_norm(normed_k[2..4], k_oracle[2..4], &wide_norm_values, rms_epsilon);

    var turned_q: [8]f32 = undefined;
    var turned_k: [4]f32 = undefined;
    ops_rope.mrope(&turned_q, &normed_q, 2, @splat(0), small_rope);
    ops_rope.mrope(&turned_k, &normed_k, 2, @splat(0), small_rope);
    try expectEqualSlices(f32, &turned_q, b.q_turned);
    // One row per KV head in the order the cache lays its blocks out: head 0's two elements, then
    // head 1's, and each one is that head's key turned.
    try expectEqualSlices(f32, &turned_k, cache.keys);

    var attn_oracle: [8]f32 = undefined;
    var scores: [1]f32 = undefined;
    try ops_attention.attention(
        &attn_oracle,
        &turned_q,
        &gate_oracle,
        &turned_k,
        &v_oracle,
        &mask,
        &scores,
        scale_of_two,
        2,
    );
    try expectEqualSlices(f32, &attn_oracle, b.attn);

    var out_oracle: [3]f32 = undefined;
    try ops_matvec.matvec(&out_oracle, mixer.out, 0, &attn_oracle, &scratch);
    try expectEqualSlices(f32, &out_oracle, b.out);
}

/// Two tokens through a two-row cache of the one-head fixture: the first sees only its own row, and
/// the second sees the rows `second_mask` allows. The buffers and the cache come back for the
/// caller to read.
fn two_steps(b: *Buffers, cache: *Cache, second_mask: []const f32) !void {
    const mixer: weights.Attention = small_mixer();
    const second_token: [3]f32 = .{ 4, 4, 4 }; // a token the first step never projects
    try step(
        b,
        &small_shape,
        &mixer,
        cache,
        small_rope,
        0,
        &.{ 0.0, -std.math.inf(f32) },
        scale_of_four,
        rms_epsilon,
        &token,
    );
    try step(
        b,
        &small_shape,
        &mixer,
        cache,
        small_rope,
        1,
        second_mask,
        scale_of_four,
        rms_epsilon,
        &second_token,
    );
    assert(@as(u64, second_mask.len) == 2); // the fixture's two cache rows
}

test "the mask reads the cache in row order, and -inf hides a row" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [18]f32 = std.mem.zeroes([18]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 2);
    try two_steps(&b, &cache, &.{ 0.0, -std.math.inf(f32) }); // the second token reads row 0

    // Two rows, each written by its own token: row 1 holds the second token's key and value.
    try expectEqual(@as(u64, 2), cache.written);
    try expectEqualSlices(f32, &.{ 9, 2, 3, 4 }, cache.values[0..4]);

    // The second answer is that token's query against row 0 alone, the op run by hand over the row
    // the mask names: mask index 0 is cache row 0, not the row the token itself wrote.
    var hand: [4]f32 = undefined;
    var scores: [1]f32 = undefined;
    try ops_attention.attention(
        &hand,
        b.q_turned,
        b.gate,
        cache.keys[0..4],
        cache.values[0..4],
        &.{0.0},
        &scores,
        scale_of_four,
        4,
    );
    try expectEqualSlices(f32, &hand, b.attn);

    // The same pair with the other mask: the second token reads only its own row, which is what
    // it answers through a one-row cache, so the first token's row moved nothing.
    var other_memory: [47]f32 = undefined;
    var ob: Buffers = try Buffers.from_slice(&other_memory, &small_shape);
    var other_cache_memory: [18]f32 = std.mem.zeroes([18]f32);
    var other_cache: Cache = try Cache.from_slice(&other_cache_memory, &small_shape, 2);
    try two_steps(&ob, &other_cache, &.{ -std.math.inf(f32), 0.0 });
    var alone: [3]f32 = undefined;
    try one_token(&.{ 4, 4, 4 }, 1, &alone);
    try expectEqualSlices(f32, &alone, ob.out);

    // The two masks answer differently: a mask read in the other order, or a hidden row left in the
    // sum, is not caught by the run above alone.
    try expect(@abs(b.attn[0] - ob.attn[0]) > 0.0001);
}

test "the turned query is the one the attention scores, over two visible rows" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [18]f32 = std.mem.zeroes([18]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 2);
    const mixer: weights.Attention = small_mixer();
    const second_token: [3]f32 = .{ 4, 4, 4 };

    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{ 0.0, -std.math.inf(f32) },
        scale_of_four,
        rms_epsilon,
        &token,
    );
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &.{ 0.0, 0.0 }, // both rows this time, so the two softmax weights are not both 1
        scale_of_four,
        rms_epsilon,
        &second_token,
    );

    var scores: [2]f32 = undefined;
    var hand: [4]f32 = undefined;
    try ops_attention.attention(
        &hand,
        b.q_turned,
        b.gate,
        cache.keys,
        cache.values,
        &.{ 0.0, 0.0 },
        &scores,
        scale_of_four,
        4,
    );
    try expectEqualSlices(f32, &hand, b.attn);

    // One visible row weights 1 whatever the query is; a second row makes the answer depend on it,
    // so the query mRoPE left alone scores differently and lands the softmax elsewhere.
    var unturned: [4]f32 = undefined;
    try ops_attention.attention(
        &unturned,
        b.q,
        b.gate,
        cache.keys,
        cache.values,
        &.{ 0.0, 0.0 },
        &scores,
        scale_of_four,
        4,
    );
    try expect(@abs(hand[0] - unturned[0]) > 0.0001);
    try expect(!std.mem.eql(f32, &hand, &unturned));
}

test "a full cache, a mask of the wrong length and a short buffer refuse the token" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [9]f32 = std.mem.zeroes([9]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 1);
    const mixer: weights.Attention = small_mixer();

    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{0.0},
        scale_of_four,
        rms_epsilon,
        &token,
    );
    try expectEqual(@as(u64, 1), cache.written);
    try expectError(Error.CacheFull, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &.{0.0},
        scale_of_four,
        rms_epsilon,
        &token,
    ));

    // Both guards apply to this one call: the position is past the one row the cache holds and the
    // mask holds a value too many. The mask is the guard the mixer reads first.
    try expectError(Error.MaskLengthMismatch, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &.{ 0.0, -std.math.inf(f32) },
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectEqual(@as(u64, 1), cache.written); // still the one row the first token wrote

    // A value missing and a value too many both refuse, at a cache that still has a row free.
    var fresh_memory: [9]f32 = std.mem.zeroes([9]f32);
    var fresh: Cache = try Cache.from_slice(&fresh_memory, &small_shape, 1);
    try expectError(Error.MaskLengthMismatch, step(
        &b,
        &small_shape,
        &mixer,
        &fresh,
        small_rope,
        0,
        &.{ 0.0, -std.math.inf(f32) },
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectError(Error.MaskLengthMismatch, step(
        &b,
        &small_shape,
        &mixer,
        &fresh,
        small_rope,
        0,
        &.{},
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectEqual(@as(u64, 0), fresh.written); // a refused token wrote no row

    // A buffer that is not the length the shape prices is refused before any stage runs.
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(memory[0..46], &small_shape));
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(&fresh_memory, &small_shape, 2));
}

test "two tokens fill a two-head cache, one row per head" {
    var memory: [71]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &wide_shape);
    var cache_memory: [18]f32 = std.mem.zeroes([18]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &wide_shape, 2);
    const mixer: weights.Attention = wide_mixer();
    const second_token: [3]f32 = .{ 4, 4, 4 };

    try step(
        &b,
        &wide_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{ 0.0, -std.math.inf(f32) },
        scale_of_two,
        rms_epsilon,
        &token,
    );
    try step(
        &b,
        &wide_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &.{ -std.math.inf(f32), 0.0 },
        scale_of_two,
        rms_epsilon,
        &second_token,
    );

    // One block per KV head, `rows` rows inside it: head 0 holds rows 0 and 1 at elements 0..3 and
    // head 1 at 4..7, so the second token lands at 2 and 6, not next to its own head-0 row.
    var scratch: [64]u8 = undefined;
    var k_oracle: [4]f32 = undefined;
    try ops_matvec.matvec(&k_oracle, mixer.k, 0, &token, &scratch);
    var normed_first: [4]f32 = undefined;
    ops_rms_norm.rms_norm(normed_first[0..2], k_oracle[0..2], &wide_norm_values, rms_epsilon);
    ops_rms_norm.rms_norm(normed_first[2..4], k_oracle[2..4], &wide_norm_values, rms_epsilon);
    var turned_first: [4]f32 = undefined;
    ops_rope.mrope(&turned_first, &normed_first, 2, @splat(0), small_rope);
    var k_second: [4]f32 = undefined;
    try ops_matvec.matvec(&k_second, mixer.k, 0, &second_token, &scratch);
    var normed_second: [4]f32 = undefined;
    ops_rms_norm.rms_norm(normed_second[0..2], k_second[0..2], &wide_norm_values, rms_epsilon);
    ops_rms_norm.rms_norm(normed_second[2..4], k_second[2..4], &wide_norm_values, rms_epsilon);
    var turned_second: [4]f32 = undefined;
    ops_rope.mrope(&turned_second, &normed_second, 2, @splat(1), small_rope);
    try expectEqualSlices(f32, turned_first[0..2], cache.keys[0..2]); // head 0, row 0
    try expectEqualSlices(f32, turned_first[2..4], cache.keys[4..6]); // head 1, row 0
    try expectEqualSlices(f32, turned_second[0..2], cache.keys[2..4]); // head 0, row 1
    try expectEqualSlices(f32, turned_second[2..4], cache.keys[6..8]); // head 1, row 1

    var v_first: [4]f32 = undefined;
    var v_second: [4]f32 = undefined;
    try ops_matvec.matvec(&v_first, mixer.v, 0, &token, &scratch);
    try ops_matvec.matvec(&v_second, mixer.v, 0, &second_token, &scratch);
    try expectEqualSlices(f32, v_first[0..2], cache.values[0..2]);
    try expectEqualSlices(f32, v_first[2..4], cache.values[4..6]);
    try expectEqualSlices(f32, v_second[0..2], cache.values[2..4]);
    try expectEqualSlices(f32, v_second[2..4], cache.values[6..8]);

    // The second token's answer, head by head: query heads 0 and 1 read KV head 0's two rows and
    // query heads 2 and 3 read KV head 1's, each group from its own head's block of the cache.
    const k_head0: [4]f32 = turned_first[0..2].* ++ turned_second[0..2].*;
    const k_head1: [4]f32 = turned_first[2..4].* ++ turned_second[2..4].*;
    const v_head0: [4]f32 = v_first[0..2].* ++ v_second[0..2].*;
    const v_head1: [4]f32 = v_first[2..4].* ++ v_second[2..4].*;
    const both_rows: [2]f32 = .{ -std.math.inf(f32), 0.0 }; // the mask the step was handed
    var attn_oracle: [8]f32 = undefined;
    var scores0: [2]f32 = undefined;
    var scores1: [2]f32 = undefined;
    try ops_attention.attention(
        attn_oracle[0..4],
        b.q_turned[0..4],
        b.gate[0..4],
        &k_head0,
        &v_head0,
        &both_rows,
        &scores0,
        scale_of_two,
        2,
    );
    try ops_attention.attention(
        attn_oracle[4..8],
        b.q_turned[4..8],
        b.gate[4..8],
        &k_head1,
        &v_head1,
        &both_rows,
        &scores1,
        scale_of_two,
        2,
    );
    try expectEqualSlices(f32, &attn_oracle, b.attn);
}

test "a cache of more rows than the model keeps every token at is refused" {
    // `top_k` of 2048 and a 4-token index block: below this the selection keeps every token.
    try expectEqual(@as(u64, 2048 + 4 - 1), cache_positions_max);

    var big: [18459]f32 = undefined; // two blocks of 2051 rows of four, plus 2051 score slots
    try expectEqual(@as(u64, big.len), cache_elements(&small_shape, cache_positions_max));
    const at_limit: Cache = try Cache.from_slice(&big, &small_shape, cache_positions_max);
    try expectEqual(cache_positions_max, at_limit.rows);
    try expectEqual(@as(u64, cache_positions_max), at_limit.scores.len);

    var less: [18450]f32 = undefined; // one row fewer: two blocks of 2050 and 2050 slots
    const below: Cache = try Cache.from_slice(&less, &small_shape, cache_positions_max - 1);
    try expectEqual(cache_positions_max - 1, below.rows);

    // One row past the limit, handed a buffer of the limit's own length: the capacity is the guard
    // the cache reads before it compares any length.
    try expectError(Error.CapacityBeyondSelection, Cache.from_slice(
        &big,
        &small_shape,
        cache_positions_max + 1,
    ));
    // No row at all is still the length guard, not the capacity one.
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(&big, &small_shape, 0));
    try expectError(Error.CacheLengthMismatch, Cache.from_slice(
        big[0..18458],
        &small_shape,
        cache_positions_max,
    ));
}

test "a token at each of four positions attends the rows written so far" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [36]f32 = std.mem.zeroes([36]f32); // four rows: keys, values, scores
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 4);
    const mixer: weights.Attention = small_mixer();
    const tokens: [4][3]f32 = .{ .{ 2, 3, 4 }, .{ 1, 0, 2 }, .{ 5, 1, 1 }, .{ 0, 7, 3 } };

    // The four keys, values and turned queries by hand: projection, norm, and the turn of the
    // position each token carries. They are the rows the cache must hold, in the order a token at
    // each position must read them.
    var hand_k: [16]f32 = undefined;
    var hand_v: [16]f32 = undefined;
    var hand_q: [4][4]f32 = undefined;
    var scratch: [16]u8 = undefined;
    for (0..4) |position| {
        var raw: [16]f32 = undefined; // q_full, then this token's key row and value row
        try ops_matvec.matvec(raw[0..8], mixer.q, 0, &tokens[position], &scratch);
        try ops_matvec.matvec(raw[8..12], mixer.k, 0, &tokens[position], &scratch);
        try ops_matvec.matvec(raw[12..16], mixer.v, 0, &tokens[position], &scratch);
        var normed_q: [4]f32 = undefined;
        var normed_k: [4]f32 = undefined;
        ops_rms_norm.rms_norm(normed_q[0..], raw[0..4], &q_norm_values, rms_epsilon);
        ops_rms_norm.rms_norm(normed_k[0..], raw[8..12], &k_norm_values, rms_epsilon);
        const turn: [4]i32 = @splat(@intCast(position));
        ops_rope.mrope(hand_q[position][0..], normed_q[0..], 4, turn, small_rope);
        ops_rope.mrope(hand_k[position * 4 ..][0..4], normed_k[0..], 4, turn, small_rope);
        @memcpy(hand_v[position * 4 ..][0..4], raw[12..16]);
    }

    var mask: [4]f32 = undefined;
    var answers: [4][4]f32 = undefined;
    for (0..4) |position| {
        for (0..4) |row| mask[row] = if (row <= position) 0.0 else -std.math.inf(f32);
        try step(
            &b,
            &small_shape,
            &mixer,
            &cache,
            small_rope,
            position,
            &mask,
            scale_of_four,
            rms_epsilon,
            &tokens[position],
        );
        @memcpy(&answers[position], b.attn);

        // The op run by hand over exactly the rows this position has reached: the hand rows, not
        // the cache, so the answer pins which rows the mixer read as well as what it wrote.
        var oracle: [4]f32 = undefined;
        var scores: [4]f32 = undefined;
        try ops_attention.attention(
            &oracle,
            hand_q[position][0..],
            b.gate,
            hand_k[0 .. (position + 1) * 4],
            hand_v[0 .. (position + 1) * 4],
            mask[0 .. position + 1],
            &scores,
            scale_of_four,
            4,
        );
        try expectEqualSlices(f32, &oracle, b.attn);
        const at = position * 4; // this token's row of the one-head cache
        try expectEqualSlices(f32, hand_k[at..][0..4], cache.keys[at..][0..4]);
        try expectEqualSlices(f32, hand_v[at..][0..4], cache.values[at..][0..4]);
        try expectEqual(@as(u64, position + 1), cache.written);
    }

    // Four positions, four answers: the turn moved the query every step of the walk.
    try expect(!std.mem.eql(f32, &answers[0], &answers[3]));
    try expect(!std.mem.eql(f32, &answers[1], &answers[2]));
}

test "the token attends the rows up to its position and no further" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [18]f32 = std.mem.zeroes([18]f32); // two rows, and only row 0 is written
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 2);
    const mixer: weights.Attention = small_mixer();

    // The mask leaves both rows visible; the token sits at position 0, so row 1 is out of reach.
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{ 0.0, 0.0 },
        scale_of_four,
        rms_epsilon,
        &token,
    );
    // Row 0 alone, one visible row, weight exactly 1: the answer of the one-row cache above.
    try expectEqualSlices(f32, &.{ 8.977747, 1.998178, 2.99963, 3.928055 }, b.attn);

    // Row 1 is zeroed and unmasked, so a mixer that read the whole capacity would split the softmax
    // weight over two rows and answer a fraction of the value above.
    var both: [4]f32 = undefined;
    var scores: [2]f32 = undefined;
    try ops_attention.attention(
        &both,
        b.q_turned,
        b.gate,
        cache.keys,
        cache.values,
        &.{ 0.0, 0.0 },
        &scores,
        scale_of_four,
        4,
    );
    try expect(!std.mem.eql(f32, &both, b.attn));
    try expect(@abs(both[0] - b.attn[0]) > 0.0001);
}

test "a position at the capacity, a position with a hole, and a rewind are refused" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [18]f32 = std.mem.zeroes([18]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 2);
    const mixer: weights.Attention = small_mixer();
    const both_visible: [2]f32 = .{ 0.0, 0.0 };

    // Row 1 asked for while row 0 holds nothing: the attended range would include an unwritten row.
    try expectError(Error.PositionOutOfOrder, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &both_visible,
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectEqual(@as(u64, 0), cache.written);

    // Past the capacity, at a cache that has written nothing and at one that has written a row: the
    // capacity answers both, ahead of the order guard.
    try expectError(Error.CacheFull, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        2,
        &both_visible,
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{ 0.0, -std.math.inf(f32) },
        scale_of_four,
        rms_epsilon,
        &token,
    );
    try expectEqual(@as(u64, 1), cache.written); // none of the refusals above wrote a row
    try expectError(Error.CacheFull, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        2,
        &both_visible,
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    // The last row the capacity holds is the one that is accepted, and then the cache is full.
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &.{ 0.0, 0.0 },
        scale_of_four,
        rms_epsilon,
        &.{ 4, 4, 4 },
    );
    try expectEqual(@as(u64, 2), cache.written);
    try expectError(Error.PositionOutOfOrder, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &both_visible,
        scale_of_four,
        rms_epsilon,
        &token,
    )); // a row already written is not written twice
    try expectError(Error.MaskLengthMismatch, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        2,
        &.{ 0.0, 0.0, 0.0 },
        scale_of_four,
        rms_epsilon,
        &token,
    )); // the mask keeps its guard ahead of the capacity one
    try expectEqual(@as(u64, 2), cache.written);
}

test "a mask that hides every visible row leaves the cache and the position untouched" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    const mixer: weights.Attention = small_mixer();
    const hidden: f32 = -std.math.inf(f32); // a row the token may not read
    const visible: f32 = 0.0; // and a row it may

    // The carve starts at bits no step of this test can write, so "untouched" is a byte compare.
    var cache_memory: [18]f32 = @splat(@as(f32, @bitCast(@as(u32, 0xDEAD_BEEF))));
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 2);
    var before: [cache_memory.len * 4]u8 = undefined; // those 18 values, as the bytes they are
    @memcpy(&before, std.mem.asBytes(&cache_memory));

    try expectError(Error.AllKeysMasked, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{ hidden, hidden },
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectEqual(@as(u64, 0), cache.written); // no row was appended
    try expectEqualSlices(u8, &before, std.mem.asBytes(&cache_memory));

    // The same position, a mask that shows row 0: one visible row has softmax weight exactly 1, so
    // the answer is the one-row answer the tests above pin.
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        0,
        &.{ visible, hidden },
        scale_of_four,
        rms_epsilon,
        &token,
    );
    try expectEqual(@as(u64, 1), cache.written);
    try expectEqualSlices(f32, &.{ 8.977747, 1.998178, 2.99963, 3.928055 }, b.attn);

    // Position 1 with row 0 visible and its own row hidden: a hidden row at the position itself is
    // nothing to refuse, and the window the guard reads starts at row 0.
    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        1,
        &.{ visible, hidden },
        scale_of_four,
        rms_epsilon,
        &.{ 4, 4, 4 },
    );
    try expectEqual(@as(u64, 2), cache.written);

    // A second cache, refused three times: a value visible past the window names no key this token
    // reads, so the window of row 0 alone hides every key; `+inf` is not finite either; and an
    // out-of-order position answers `PositionOutOfOrder`, the guard ahead of the mask's own.
    var other_memory: [18]f32 = @splat(@as(f32, @bitCast(@as(u32, 0xDEAD_BEEF))));
    var other: Cache = try Cache.from_slice(&other_memory, &small_shape, 2);
    var other_before: [other_memory.len * 4]u8 = undefined;
    @memcpy(&other_before, std.mem.asBytes(&other_memory));

    try expectError(Error.AllKeysMasked, step(
        &b,
        &small_shape,
        &mixer,
        &other,
        small_rope,
        0,
        &.{ hidden, visible },
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectError(Error.AllKeysMasked, step(
        &b,
        &small_shape,
        &mixer,
        &other,
        small_rope,
        0,
        &.{ std.math.inf(f32), hidden },
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectError(Error.PositionOutOfOrder, step(
        &b,
        &small_shape,
        &mixer,
        &other,
        small_rope,
        1,
        &.{ hidden, hidden },
        scale_of_four,
        rms_epsilon,
        &token,
    ));
    try expectEqual(@as(u64, 0), other.written);
    try expectEqualSlices(u8, &other_before, std.mem.asBytes(&other_memory));

    // A third cache, stepped twice: the token's own row hidden while a row below it is visible is a
    // step, not a refusal.
    var third_memory: [18]f32 = @splat(@as(f32, @bitCast(@as(u32, 0xDEAD_BEEF))));
    var third: Cache = try Cache.from_slice(&third_memory, &small_shape, 2);
    try step(
        &b,
        &small_shape,
        &mixer,
        &third,
        small_rope,
        0,
        &.{ visible, hidden },
        scale_of_four,
        rms_epsilon,
        &token,
    );
    try step(
        &b,
        &small_shape,
        &mixer,
        &third,
        small_rope,
        1,
        &.{ hidden, visible },
        scale_of_four,
        rms_epsilon,
        &.{ 4, 4, 4 },
    );
    try expectEqual(@as(u64, 2), third.written);
}
