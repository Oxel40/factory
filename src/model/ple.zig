//! One token's PLE injection: the pair of graphs build_inp_ple and `build_ple` of
//! `src/models/qwen4exp.cpp` build. The token's n-gram heads gather rows of one shared embedding
//! table, `per_layer_token_embd.weight`; key, value and gate come from that gather and the wide
//! residual; three grouped RMSNorms scale them; a short causal convolution over the token's own
//! column, then `ggml_silu`; and the pair is added to every stream of the wide residual before the
//! block's first mix.
//!
//! The gather is the whole of the PLE shard one token reads: `head_count` rows of
//! `embedding_length_per_layer_input` elements each, and no other bytes of the table. The run holds
//! what it gathered, so a model with more than one PLE layer reads those rows once.
//!
//! What the block carries from one token to the next is the caller's: the tokens it has stepped,
//! which fill the n-gram window of the next one, and the `(conv_kernel - 1) * ngram_size` input
//! columns of the convolution, which `build_conv_state_at` of that file pads with zeros at the
//! start of a sequence and which the graph's conv reads dilated by `ngram_size`. A token at the
//! start of its sequence has neither: every history column is zero then, and the n-gram window is
//! the token alone.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");
const ops_conv1d = @import("../ops/conv1d.zig");
const ops_hyper = @import("../ops/hyper.zig");
const ops_matvec = @import("../ops/matvec.zig");
const ops_ple_gate = @import("../ops/ple_gate.zig");
const ops_ple_rows = @import("../ops/ple_rows.zig");
const ops_ple_score = @import("../ops/ple_score.zig");

const model_config = @import("config.zig");
const weights = @import("weights.zig");

const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqualSlices = std.testing.expectEqualSlices;

const Tensor = gguf_model_files.Tensor;

/// The element counts one PLE stage is sized from, read out of `weights.Derived` and the config's
/// PLE group. `heads * head_width` is the row `ple_key.weight` and `ple_value.weight` multiply:
/// this model gathers `head_count` rows of `embedding_length_per_layer_input` and lays them out
/// head first, which is the width `weights.Binder` priced those tensors' rows at.
pub const Shape = struct {
    embd: u64, // one stream of the wide residual: `embedding_length`
    streams: u64, // the hyper-connection streams the gate is one value per
    hc_dim: u64, // the whole wide row: what each of the three norms reads
    head_width: u64, // one gathered row: `embedding_length_per_layer_input`
    heads: u64, // one row per head: `ple_n_heads`
    gathered: u64, // `head_width * heads`, the vector the two projections read
    taps: u64, // the taps of one convolution channel: `ple_conv_kernel`
    dilation: u64, // columns of conv history between two taps: `ple_ngram_size`
    conv_state_elements: u64, // `hc_dim * (taps - 1) * dilation`, the ring behind a token
    kernel_elements: u64, // `hc_dim * taps`, the whole conv weight dequantized
    row_elements: u64, // the widest input row a projection prices, in f32 slots
    total_elements: u64, // the caller's buffer `Buffers.from_slice` carves
};

/// Why this stage cannot be run at all. The lengths of the tensors themselves are refused by the
/// projections and the norms, which read the file's dimensions; these three are about the caller's
/// buffer and the token it names.
pub const Error = error{
    /// `memory` holds no f32 values at all.
    NoMemory,

    /// `memory` is not exactly `Shape.total_elements` f32 values long.
    BufferLengthMismatch,

    /// `token` is past the row index the reference's `int32_t` list can hold.
    TokenOutOfRange,
};

/// The widest window any model's n-gram can ask for. Units: tokens, the slots behind the token
/// being hashed: `ops_ple_rows.token_rows` reads at most `ngram_size - 1` of them.
const predecessor_slots_max: u64 = model_config.ple_ngram_size_max - 1;

/// The tokens a walk has already stepped, oldest first: caller-owned state, one per sequence, reset
/// where the DeltaNet and KV state is reset. `row_indices` hashes `window` with the token it names,
/// and `push` steps the walk after that hash, so a token is never in its own window. A sequence
/// shorter than the n-gram has a shorter window, and `ops_ple_rows.token_rows` reads
/// `eos_token_id` for the slots it does not reach.
pub const History = struct {
    ids: [predecessor_slots_max]u32 = @splat(0), // token ids of the walk, oldest first
    written: u64 = 0, // slots of `ids` this sequence filled, at most `ids.len`

    /// Start a sequence. The ids stay in the ring, unread: `window` hands out only the slots this
    /// sequence fills, so no predecessor of the last sequence is hashed into this one.
    pub fn reset(self: *History) void {
        self.written = 0;
    }

    /// Step the token just hashed. The ring holds the newest `ids.len` tokens of the walk, so a
    /// walk longer than that drops its oldest token from every later n-gram.
    pub fn push(self: *History, token: u32) void {
        assert(self.written <= predecessor_slots_max); // the caller left the ring inside itself
        if (self.written < predecessor_slots_max) {
            self.ids[self.written] = token;
            self.written += 1;
        } else {
            for (0..predecessor_slots_max - 1) |slot| self.ids[slot] = self.ids[slot + 1];
            self.ids[predecessor_slots_max - 1] = token;
        }
    }

    /// The predecessors of the token about to be hashed, oldest first: nothing at the start of a
    /// sequence, and at most `predecessor_slots_max` tokens however long the walk has been.
    pub fn window(self: *const History) []const u32 {
        assert(self.written <= predecessor_slots_max); // the slice below stays inside `ids`
        return self.ids[0..self.written];
    }
};

/// The counts for the PLE shapes `weights.Binder.derived` priced and the config's PLE group read.
/// Each guard states a relation the binder established, so it is asserted rather than answered with
/// an error: no record `derived` returns breaks one.
pub fn shape(derived: *const weights.Derived, config: *const model_config.Config) Shape {
    const embd: u64 = derived.n_embd;
    const streams: u64 = derived.hc;
    const hc_dim: u64 = derived.hc_dim;
    const head_width: u64 = derived.ple_dim;
    const taps: u64 = derived.ple_conv_kernel;
    const ngram: u64 = config.ple.ngram_size;
    const heads: u64 = config.ple.head_count;

    assert(hc_dim == embd * streams); // `derived` priced `hc_dim` as `hc` times `n_embd`
    assert(heads > 0); // `shape` is only taken for a model that declares PLE heads
    assert(taps >= 1); // `PleConvKernelZero` refused a conv window of no taps
    assert(taps <= std.math.maxInt(u32)); // `conv_kernel` arrives as a `u32` from the file
    assert(ngram >= 2); // `check_ple_counts` refused an n-gram of one token
    assert(ngram <= model_config.ple_ngram_size_max); // and one wider than the op addresses
    assert(streams <= std.math.maxInt(u32)); // the norm and score ops count streams in a u32
    assert(heads <= ops_ple_rows.head_count_max); // `row_indices` hands the op this many rows

    const gathered: u64 = head_width * heads; // the vector both projections multiply
    const kernel_elements: u64 = hc_dim * taps; // one row of taps per wide element
    const conv_state_elements: u64 = hc_dim * (taps - 1) * ngram; // the dilated history ring
    assert(gathered >= head_width and kernel_elements >= hc_dim); // the products did not wrap

    // The widest input row a projection prices: `ple_key.weight` and `ple_value.weight` both read
    // the gathered vector, whose row costs four bytes an element at the widest.
    const row_elements: u64 = gathered;

    var s: Shape = .{
        .embd = embd,
        .streams = streams,
        .hc_dim = hc_dim,
        .head_width = head_width,
        .heads = heads,
        .gathered = gathered,
        .taps = taps,
        .dilation = ngram,
        .conv_state_elements = conv_state_elements,
        .kernel_elements = kernel_elements,
        .row_elements = row_elements,
        .total_elements = 0, // priced below, from the same table `from_slice` carves by
    };
    var total: u64 = 0; // units: f32 elements of the caller's buffer
    for (parts_of(&s)) |part| {
        total += part;
        assert(total >= part); // the running sum never wrapped
    }
    s.total_elements = total;
    assert(total > row_elements); // the buffer is longer than any one of its views
    return s;
}

/// The number of fields `Buffers` declares: `parts_of` returns one length for each, in the order
/// they are declared, and `from_slice` carves in that same order.
const part_count = @typeInfo(Buffers).@"struct".field_names.len;

/// The length of each field of `Buffers`, in the declaration order `from_slice` carves in.
fn parts_of(s: *const Shape) [part_count]u64 {
    return .{
        s.gathered,
        s.hc_dim,
        s.hc_dim,
        s.hc_dim,
        s.hc_dim,
        s.embd,
        s.hc_dim,
        s.hc_dim,
        s.hc_dim,
        s.conv_state_elements,
        s.hc_dim,
        s.kernel_elements,
        s.streams,
        s.streams,
        s.row_elements,
    };
}

/// Every buffer one PLE stage writes, a view into one caller-owned run of f32 values. `gamma` is
/// re-used by each of the three norms in turn, so a stage reads one norm weight's bytes at a time.
/// The two normalized rows are kept apart because the capture holds a file for each of them.
pub const Buffers = struct {
    emb: []f32, // the gathered table rows, head first: `heads * head_width` values
    key: []f32, // `ple_key.weight` over `emb`, one value per wide element
    query: []f32, // the wide residual after its own grouped norm
    normed_key: []f32, // `key` after its own grouped norm, the score's first operand
    normed: []f32, // `gated` after its grouped norm: what the convolution reads
    value: []f32, // `ple_value.weight` over `emb`: one row, shared by every stream
    gated: []f32, // `value` times each stream's gate, one value per wide element
    conv: []f32, // the convolution's answer, `silu` applied
    out: []f32, // `wide` as `inject` hands it to the block's mix
    conv_state: []f32, // the inputs behind this token: `(taps - 1) * dilation` per wide element
    gamma: []f32, // one norm weight dequantized: `ple_norm_*.weight`, one value per wide element
    kernel: []f32, // `ple_conv1d.weight` dequantized: one row of taps per wide element
    scores: []f32, // the key-query score of each stream
    gate: []f32, // one gate per stream
    input_row: []f32, // scratch for one projection's quantized input row, four bytes an element

    /// Carve this struct's buffers out of `memory`, in the order the fields are declared. The
    /// result borrows `memory`, which the caller owns and keeps alive while the views are read.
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
            .emb = cursor.take(s.gathered),
            .key = cursor.take(s.hc_dim),
            .query = cursor.take(s.hc_dim),
            .normed_key = cursor.take(s.hc_dim),
            .normed = cursor.take(s.hc_dim),
            .value = cursor.take(s.embd),
            .gated = cursor.take(s.hc_dim),
            .conv = cursor.take(s.hc_dim),
            .out = cursor.take(s.hc_dim),
            .conv_state = cursor.take(s.conv_state_elements),
            .gamma = cursor.take(s.hc_dim),
            .kernel = cursor.take(s.kernel_elements),
            .scores = cursor.take(s.streams),
            .gate = cursor.take(s.streams),
            .input_row = cursor.take(s.row_elements),
        };
        assert(cursor.at == memory.len); // postcondition: the carve used the whole buffer
        for ([_]u64{ @intCast(b.emb.len), @intCast(b.gate.len), @intCast(b.conv.len) }) |len| {
            assert(len > 0); // postcondition: no view came out empty
        }
        assert(@as(u64, b.emb.len) == s.gathered); // the gather fills one row per head
        assert(@as(u64, b.gate.len) == s.streams); // and the gate holds one value per stream
        zero_state(&b); // a stage carved here has walked nothing, so it carries no history
        return b;
    }
};

/// A run of f32 values handed out in order, so `from_slice` cannot leave a gap or overlap two
/// views. `from_slice` accepts a run only at the exact length `parts_of` prices, so the end of
/// every view it hands out sits inside the run; the cursor's own end is asserted above.
const Cursor = struct {
    memory: []f32,
    at: u64 = 0, // units: f32 elements handed out so far

    fn take(self: *Cursor, count: u64) []f32 {
        const view: []f32 = self.memory[self.at .. self.at + count];
        self.at += count;
        return view;
    }
};

/// One PLE stage's counts and buffers together, so a walk hands its injection one pointer.
pub const Run = struct {
    shape: Shape,
    buffers: Buffers,
};

/// The PLE rows of `token`, one per head, in the order the reference fills its index array and the
/// order `gather` lays the gathered rows out. `history` is the walk's: the window it hashes is the
/// tokens before this one, oldest first, fewer near the start of the sequence -- `token_rows` reads
/// the EOS id for the slots it does not reach, and for an older slot behind an EOS predecessor. The
/// token steps the history once its rows are hashed, so a caller that takes one token per call
/// never steps it twice. A token past the `int32_t` row list the reference stores is refused before
/// the hash runs.
pub fn row_indices(
    config: *const model_config.Config,
    token: u64,
    history: *History,
    rows: []u32,
) !void {
    assert(rows.len == config.ple.head_count); // one row per head the config declares
    if (token > std.math.maxInt(u32)) return Error.TokenOutOfRange; // the op's list is `int32_t`
    try ops_ple_rows.token_rows(rows, @intCast(token), history.window(), .{
        .ngram_size = config.ple.ngram_size,
        .heads_per_ngram = config.ple.heads_per_ngram,
        .eos_token_id = config.ple.eos_token_id,
        .multipliers = config.ple.layer_multipliers[0..config.ple.ngram_size],
        .head_offsets = config.ple.head_offsets[0..config.ple.head_count],
        .head_vocab_sizes = config.ple.head_vocab_sizes[0..config.ple.head_count],
    });
    history.push(@intCast(token)); // the token hashed is a predecessor of the next one
}

/// The gathered PLE embedding: `emb` receives row `rows[head]` of `table` at element
/// `head * table.info.dimensions[0]`, which is how `ggml_get_rows` of build_inp_ple lays the head
/// dimension out slowest. Each row costs `row_bytes` of the table's bytes and no other byte of it
/// is read, so one token reads `heads` rows of the table however long the table is. A row the
/// tensor's own bytes do not hold is `error.RowOutOfRange` from the decoder, before anything is
/// written.
pub fn gather(table: Tensor, rows: []const u32, emb: []f32) !void {
    const head_width: u64 = table.info.dimensions[0]; // one gathered row's elements
    assert(head_width > 0); // a row of no elements has no bytes to read
    assert(rows.len > 0); // the config's head count, which `shape` refused at zero
    assert(@as(u64, emb.len) == @as(u64, rows.len) * head_width); // one row per head, end to end

    for (rows, 0..) |row, head| {
        const first: u64 = @as(u64, head) * head_width; // this head's own run of elements
        try quant_dequantize.dequantize_rows(table, row, emb[first .. first + head_width]);
    }
}

/// Clear the convolution's input history, the state `inject` leaves its columns in: a sequence
/// starts with no history. `Buffers.from_slice` calls this on the stage it carves, and the walk
/// that starts a new sequence calls it again. Nothing else clears it: `inject` reads the ring and
/// moves it on by one column.
pub fn zero_state(b: *const Buffers) void {
    @memset(b.conv_state, 0); // the zeros `build_conv_state_at` pads its window with
}

/// The injection itself, in the order `build_ple` builds it: the two projections of the gathered
/// rows, the two grouped norms of key and query, the score and the gate, the gate into the value,
/// the third grouped norm of that, the convolution and its `silu`, and last the pair added to
/// `wide`, which the stage reads and writes in place. `eps` is the model's
/// `layer_norm_rms_epsilon`, the same value `hparams.f_norm_rms_eps` gives all three norms.
///
/// The stage runs before the block's first mix, as the layer loop calls it, and it reads `wide`
/// whole before it writes any of it. A norm weight is dequantized immediately before the norm that
/// uses it, because `gamma` carries one weight at a time.
pub fn inject(run: *Run, mix: *const weights.Ple_mix, wide: []f32, eps: f32) !void {
    const b: *Buffers = &run.buffers;
    const s: *const Shape = &run.shape;
    assert(@as(u64, wide.len) == s.hc_dim); // the whole wide residual, every stream
    assert(@as(u64, b.input_row.len) >= s.gathered); // the widest row either projection prices
    const streams: u32 = @intCast(s.streams); // the norm and score ops count streams in a u32

    // Each tensor's shape is what `weights.Binder` bound it at, so these are asserted: a mix that
    // reads a different width would multiply the wrong number of elements.
    assert(mix.key.info.dimensions[1] == s.hc_dim); // the key projection answers one wide row
    assert(mix.value.info.dimensions[1] == s.embd); // and the value projection one shared row
    assert(mix.norm_key.info.dimensions[0] == s.hc_dim); // one weight per wide element, three times
    assert(mix.norm_query.info.dimensions[0] == s.hc_dim);
    assert(mix.norm_conv.info.dimensions[0] == s.hc_dim);
    assert(mix.conv.info.dimensions[0] == s.taps); // one row of taps per wide element
    assert(mix.conv.info.dimensions[1] == s.hc_dim);
    const taps: u32 = @intCast(s.taps); // `shape` refused a tap count a `u32` cannot hold

    try ops_matvec.matvec(b.key, mix.key, 0, b.emb, std.mem.sliceAsBytes(b.input_row));
    try ops_matvec.matvec(b.value, mix.value, 0, b.emb, std.mem.sliceAsBytes(b.input_row));

    // `query` is the wide residual itself, normalized: the residual before the injection is added,
    // which is why the stage reads `wide` whole before it writes any of it.
    try quant_dequantize.dequantize_rows(mix.norm_query, 0, b.gamma);
    try ops_hyper.grouped_norm(b.query, wide, b.gamma, eps, streams);
    try quant_dequantize.dequantize_rows(mix.norm_key, 0, b.gamma);
    try ops_hyper.grouped_norm(b.normed_key, b.key, b.gamma, eps, streams);

    try ops_ple_score.score(b.scores, b.normed_key, b.query, streams);
    ops_ple_gate.ple_gate(b.gate, b.scores);

    // One value row, multiplied into every stream by that stream's own gate: `ggml_repeat_4d` of
    // the graph broadcasts `[n_embd, 1, 1]` over the streams before the `ggml_mul`.
    for (0..s.streams) |stream| {
        const first: u64 = stream * s.embd; // this stream's run of wide elements
        const g: f32 = b.gate[stream]; // one gate per stream, not one per element
        for (0..s.embd) |element| b.gated[first + element] = b.value[element] * g;
    }

    try quant_dequantize.dequantize_rows(mix.norm_conv, 0, b.gamma);
    try ops_hyper.grouped_norm(b.normed, b.gated, b.gamma, eps, streams);

    // The convolution of one token over the history the walk left in `conv_state`: `taps` taps,
    // each reading the column `(taps - 1 - tap) * dilation` positions behind this token, so the
    // ring holds `(taps - 1) * dilation` inputs per wide element and the first token of a sequence
    // reads the zeros `zero_state` left. `ple_conv1d.weight` is `[taps, hc_dim]` in the file and
    // `ggml_view_2d` of the graph reads channel `c`'s tap `k` at `c * taps + k`, which is one row
    // of taps per wide element: what `dequantize_rows` yields and what `conv1d` reads.
    try quant_dequantize.dequantize_rows(mix.conv, 0, b.kernel);
    try ops_conv1d.conv1d(b.conv, b.conv_state, b.normed, b.kernel, taps, @intCast(s.dilation));
    for (b.conv) |*value| value.* = ops_hyper.silu(value.*); // `ggml_silu` over the conv output

    for (0..s.hc_dim) |element| {
        const added: f32 = b.gated[element] + b.conv[element]; // the graph's own add order
        wide[element] = wide[element] + added;
    }
    @memcpy(b.out, wide); // the row the mix reads next, kept for the capture's `ple_out`
}
