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
//! reads them -- one block per KV head, `Cache.rows` rows of `head_elements` elements each. One
//! step appends its token as row `Cache.written`, so the caller hands the cache once and reuses it
//! for the next token. The mask has one value per cache row, and a row the mixer has not written
//! yet is hidden there with `-inf`: a hidden row's weight comes out exactly 0, so it cannot move
//! the answer.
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

    /// `memory` is not exactly `cache_elements` f32 values long, or `rows` is 0, which prices no
    /// memory at all.
    CacheLengthMismatch,

    /// The cache has no row left for this token.
    CacheFull,

    /// `mask` does not hold one value per row of the cache.
    MaskLengthMismatch,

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

/// The keys and values one token attends over, in the layout `ops.attention` reads: one block of
/// `rows` rows per KV head, each row `head_elements` elements. `written` counts the rows the mixer
/// has appended, and `scores` is the scratch the attention op prices one slot per row.
pub const Cache = struct {
    keys: []f32, // `kv_heads` blocks of `rows` rows of the key head
    values: []f32, // the same shape, the value rows those keys read
    scores: []f32, // one slot per cache row, the attention's weights of the last query head
    rows: u64, // rows per KV head the views hold
    written: u64, // rows appended so far, the row the next token lands in

    /// Carve a cache of `rows` rows out of `memory`, which the caller owns and keeps alive for as
    /// long as the mixer reads the views. Nothing here is zeroed: every row the mixer has not
    /// written is one the caller's mask hides.
    pub fn from_slice(memory: []f32, s: *const Shape, rows: u64) Error!Cache {
        if (memory.len == 0) return Error.NoMemory; // an empty run, before any count is read
        const want: u64 = try cache_elements(s, rows); // 0 rows is refused here, before the length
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

    /// Start the cache empty again: the row the next token lands in is the first one. The rows
    /// themselves need no clearing -- a row past `written` is one the caller's mask hides.
    pub fn reset(self: *Cache) void {
        assert(self.written <= self.rows); // never more rows written than the views hold
        self.written = 0;
    }
};

/// The f32 values a `Cache` of `rows` rows needs: the key block, the value block and the score
/// scratch. `rows` is a caller's count -- the walk's is one row for one token -- and 0 is answered
/// `CacheLengthMismatch`, because a cache with no row has nothing to attend to and no memory to
/// carve.
pub fn cache_elements(s: *const Shape, rows: u64) Error!u64 {
    if (rows == 0) return Error.CacheLengthMismatch; // no row, no key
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
/// `model/weights.zig` binds both with `require`, which compares all four dimension slots, so the
/// rank the file declares is not what this reads on: the one row is.
fn dequantize_vector(tensor: Tensor, dest: []f32) !void {
    assert(tensor.info.dimensions[1] == 1); // one row, read again by every head
    assert(@as(u64, tensor.info.dimensions[0]) == @as(u64, dest.len)); // exactly `dest`
    assert(@as(u64, tensor.info.dimensions[2]) == 1); // and nothing past that row
    assert(@as(u64, tensor.info.dimensions[3]) == 1); // in either of the two left-over slots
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
/// value. The row is `(head, written)`, so head `h`'s block is `rows` rows wide and the next token
/// lands one `head_elements` further in. One rope call per head, because a head's cache row is
/// contiguous while `k`'s heads are strided by the cache's own row count.
fn cache_token(
    b: *Buffers,
    s: *const Shape,
    cache: *Cache,
    positions: [4]i32,
    rope: ops_rope.Parameters,
) void {
    const width: u64 = s.head_elements;
    assert(cache.rows >= 1 and cache.written < cache.rows); // precondition: a row is free
    assert(cache.keys.len == s.kv_heads * cache.rows * width); // the length `cache_elements` priced
    // a partial rope, the op's own guard: it turns pairs inside `n_rot` and copies the rest
    assert(width <= std.math.maxInt(u32) and rope.n_rot <= @as(u32, @intCast(width)));
    for (0..s.kv_heads) |head| {
        const at: u64 = (head * cache.rows + cache.written) * width;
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

/// One token at position `positions`, through the attention mixer. `input` is the `Shape.embd`
/// the layer reads and `b.out` with its `Shape.embd` values; `cache` comes back with this token
/// appended as one more row per KV head. `rope` is the model's `rope_parameters`,
/// `mask` one value per row of `cache` -- `0.0` where the token may attend, `-inf` where it may not
/// -- and `scale` the `kq_scale` of the reference, `1 / sqrt(head_elements)` unless the model
/// overrides it. `epsilon` is the config's `layer_norm_rms_epsilon`, what both norms divide by.
pub fn step(
    b: *Buffers,
    s: *const Shape,
    mixer: *const weights.Attention,
    cache: *Cache,
    rope: ops_rope.Parameters,
    positions: [4]i32,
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
    if (cache.written >= cache.rows) return Error.CacheFull; // and one row per token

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
    cache_token(b, s, cache, positions, rope);
    cache.written += 1; // this token is now one of the keys the next token reads

    try ops_attention.attention(
        b.attn,
        b.q_turned,
        b.gate,
        cache.keys,
        cache.values,
        mask,
        cache.scores,
        scale,
        width,
    );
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
    try expectEqual(@as(u64, 9), try cache_elements(&small_shape, 1)); // 4 + 4 of one head, 1 score
    try expectEqual(@as(u64, 18), try cache_elements(&small_shape, 2));
    try expectEqual(@as(u64, 18), try cache_elements(&wide_shape, 2)); // 8 + 8, 2 scores
    // A caller handing no row is refused, not asserted away: the count comes from a caller.
    try expectError(error.CacheLengthMismatch, cache_elements(&small_shape, 0));
    try expectError(error.CacheLengthMismatch, cache_elements(&wide_shape, 0));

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
        .{ 0, 0, 0, 0 },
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

/// Test helper: the one token of the one-head fixture, at position 0, stepped over `cache` with the
/// buffers in `b`.
fn step_one_at_zero(b: *Buffers, cache: *Cache) !void {
    const mixer: weights.Attention = small_mixer();
    const mask: [1]f32 = .{0.0};
    try step(
        b,
        &small_shape,
        &mixer,
        cache,
        small_rope,
        .{ 0, 0, 0, 0 },
        &mask,
        scale_of_four,
        rms_epsilon,
        &token,
    );
}

test "reset hands the next token row 0 again, which is what a walk between two blocks needs" {
    var memory: [47]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    var cache_memory: [9]f32 = std.mem.zeroes([9]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 1);

    try step_one_at_zero(&b, &cache);
    try expectEqual(@as(u64, 1), cache.written);
    // The one row is written, so a second token over it has nowhere to land.
    try expectError(Error.CacheFull, step_one_at_zero(&b, &cache));

    cache.reset();
    try expectEqual(@as(u64, 0), cache.written);
    cache.reset(); // an already empty cache: the guard reads `written <= rows` at written 0
    try step_one_at_zero(&b, &cache);
    try expectEqual(@as(u64, 1), cache.written); // row 0 again, and not a second row
}

/// One token through a fresh one-row cache of the one-head fixture, the mixer's answer in `answer`.
fn one_token(t: []const f32, answer: []f32) !void {
    assert(t.len == 3 and answer.len == 3); // the fixture's `n_embd`, in and out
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
        .{ 0, 0, 0, 0 },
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
    var cache_memory: [9]f32 = std.mem.zeroes([9]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &small_shape, 1);
    const mixer: weights.Attention = small_mixer();
    const mask: [1]f32 = .{0.0};
    const positions: [4]i32 = .{ 3, 0, 0, 0 };

    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        positions,
        &mask,
        scale_of_four,
        rms_epsilon,
        &token,
    );

    // The op of the same name, run by hand over the normalized vectors: one pair of dimensions of
    // each head, turned by the angle the first position drives.
    var turned_q: [4]f32 = undefined;
    var normed_q: [4]f32 = undefined;
    ops_rms_norm.rms_norm(&normed_q, b.q_full[0..4], &q_norm_values, rms_epsilon);
    ops_rope.mrope(&turned_q, &normed_q, 4, positions, small_rope);
    try expectEqualSlices(f32, &turned_q, b.q_turned);

    // The key the same way: projection, norm, turn. `b.k` holds the normed key already, so the
    // the projection is taken again for the oracle to start from.
    var scratch: [16]u8 = undefined; // matvec's input-row scratch, four bytes an element
    var raw_k: [4]f32 = undefined;
    try ops_matvec.matvec(&raw_k, mixer.k, 0, &token, &scratch);
    var turned_k: [4]f32 = undefined;
    var normed_k: [4]f32 = undefined;
    ops_rms_norm.rms_norm(&normed_k, &raw_k, &k_norm_values, rms_epsilon);
    ops_rope.mrope(&turned_k, &normed_k, 4, positions, small_rope);
    try expectEqualSlices(f32, &turned_k, cache.keys);

    // The turn moved both vectors: at position 0 they are the normalized ones the test above pins.
    try expect(@abs(turned_q[0] - 0.5443311) > 0.0001);
    try expect(@abs(turned_k[0] - 0.7427813) > 0.0001);
}

test "four query heads and two KV heads, normed, turned, cached and attended" {
    var memory: [71]f32 = undefined;
    var b: Buffers = try Buffers.from_slice(&memory, &wide_shape);
    var cache_memory: [9]f32 = std.mem.zeroes([9]f32);
    var cache: Cache = try Cache.from_slice(&cache_memory, &wide_shape, 1);
    const mixer: weights.Attention = wide_mixer();
    const mask: [1]f32 = .{0.0};
    const positions: [4]i32 = .{ 3, 0, 0, 0 };

    try step(
        &b,
        &wide_shape,
        &mixer,
        &cache,
        small_rope,
        positions,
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
    ops_rope.mrope(&turned_q, &normed_q, 2, positions, small_rope);
    ops_rope.mrope(&turned_k, &normed_k, 2, positions, small_rope);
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
        .{ 0, 0, 0, 0 },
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
        .{ 0, 0, 0, 0 },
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
    try one_token(&.{ 4, 4, 4 }, &alone);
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
    const positions: [4]i32 = .{ 3, 0, 0, 0 }; // a position mRoPE turns, at both tokens
    const second_token: [3]f32 = .{ 4, 4, 4 };

    try step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        positions,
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
        positions,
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
        .{ 0, 0, 0, 0 },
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
        .{ 0, 0, 0, 0 },
        &.{0.0},
        scale_of_four,
        rms_epsilon,
        &token,
    ));

    // Both guards apply to this one call: the cache is full and the mask holds a value too many.
    // The mask is the guard the mixer reads first, so the answer is the mask's error.
    try expectError(Error.MaskLengthMismatch, step(
        &b,
        &small_shape,
        &mixer,
        &cache,
        small_rope,
        .{ 0, 0, 0, 0 },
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
        .{ 0, 0, 0, 0 },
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
        .{ 0, 0, 0, 0 },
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
        .{ 5, 0, 0, 0 },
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
        .{ 5, 0, 0, 0 },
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
    ops_rope.mrope(&turned_first, &normed_first, 2, .{ 5, 0, 0, 0 }, small_rope);
    var k_second: [4]f32 = undefined;
    try ops_matvec.matvec(&k_second, mixer.k, 0, &second_token, &scratch);
    var normed_second: [4]f32 = undefined;
    ops_rms_norm.rms_norm(normed_second[0..2], k_second[0..2], &wide_norm_values, rms_epsilon);
    ops_rms_norm.rms_norm(normed_second[2..4], k_second[2..4], &wide_norm_values, rms_epsilon);
    var turned_second: [4]f32 = undefined;
    ops_rope.mrope(&turned_second, &normed_second, 2, .{ 5, 0, 0, 0 }, small_rope);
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
}
