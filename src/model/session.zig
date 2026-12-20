//! One sequence's worth of model state, and the walk of one token over it.
//!
//! A `Session` owns the conv and recurrent state of every DeltaNet block, the KV cache of every
//! attention block, the PLE predecessors and convolution history of the sequence, and the position
//! the next token lands at. Everything it holds is allocated once at `init`, sized for one
//! positions; `forward` allocates nothing, `reset` starts a new sequence in the same memory, and a
//! token past the capacity is refused before any of it is written.
//!
//! The block order and the per-block order inside it are what `src/models/qwen4exp.cpp` of the
//! reference builds its graph in, in the same order `src/model/layer.zig:step` walks one layer.

const std = @import("std");
const assert = std.debug.assert;

const model_attention = @import("attention.zig");
const model_config = @import("config.zig");
const config_rules = @import("config_rules.zig");
const model_delta_net = @import("delta_net.zig");
const model_ffn = @import("ffn.zig");
const model_forward = @import("forward.zig");
const model_layer = @import("layer.zig");
const model_output_head = @import("output_head.zig");
const model_ple = @import("ple.zig");
const model_image = @import("image_writer.zig"); // test-only: the tiny mixer of the run below
const model_testing = @import("testing.zig"); // test-only: the config a test asks about
const model_weights = @import("weights.zig");
const ops_rope = @import("../ops/rope.zig");

const Config = model_config.Config;

/// How many logits the command prints: the ranks of the head's largest values. Units: rows.
pub const top_count: u64 = 10;

/// What one block's step needs: the counts `delta_net.shape` priced from the binder's `Derived`,
/// the views carved out of one caller-owned run of f32 values, and the epsilon the reference graph
/// hands both of the mixer's norms.
pub const Mixer_run = struct {
    shape: model_delta_net.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_delta_net.Buffers,
    epsilon: f32,
};

/// The run of f32 values one block's step writes, allocated and carved. `total_elements` is the
/// shape's own sum of the parts, so `from_slice` takes it; the caller frees `memory`.
pub fn mixer_run(
    gpa: std.mem.Allocator,
    derived: *const model_weights.Derived,
    epsilon: f32,
) !Mixer_run {
    const shape: model_delta_net.Shape = model_delta_net.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const run: Mixer_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_delta_net.Buffers.from_slice(memory, &shape),
        .epsilon = epsilon,
    };
    assert(run.buffers.out.len == shape.embd); // the answer view is one row of the wide residual
    assert(run.buffers.qkv.len == shape.conv_columns); // and the projection view is the whole qkv
    return run;
}

/// What one block's FFN gating needs: the counts `model_ffn.shape` priced from the binder's
/// `Derived` and the config's expert counts, and the views carved from one run of f32 values the
/// caller owns. The run is re-used by every block, as the mixer's is.
pub const Ffn_run = struct {
    shape: model_ffn.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_ffn.Buffers,
};

/// The run of f32 values one block's FFN gating writes, allocated and carved. `total_elements` is
/// the shape's own sum of the parts, so `from_slice` takes it; the caller frees it.
pub fn ffn_run(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
) !Ffn_run {
    const shape: model_ffn.Shape = model_ffn.shape(config, derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const run: Ffn_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_ffn.Buffers.from_slice(memory, &shape),
    };
    assert(run.buffers.logits.len == shape.expert_count); // one logit per expert of the model
    assert(run.buffers.out.len == shape.embd); // one answer row, the width the mixer's row has
    return run;
}

/// What one block's full-attention mixer needs: the counts `model_attention.shape` priced from the
/// binder's `Derived`, the views carved out of one run of f32 values the session owns, the rope
/// parameters the config gives, the score scale `1 / sqrt(head_elements)` the reference graph takes
/// when the model declares none, and the mask over the cache's rows. Every attention block re-uses
/// this run; only the KV cache is per block, and `Cache_run` holds that.
pub const Attention_run = struct {
    shape: model_attention.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_attention.Buffers,
    rope: ops_rope.Parameters,
    mask: []f32, // one value per cache row, `capacity` of them
    scale: f32, // units: score per product of two head elements
};

/// The run of f32 values one block's full-attention mixer writes, allocated and carved, with the
/// mask of `capacity` rows it reads. The caller frees `memory` and `mask`.
pub fn attention_run(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
    capacity: u64,
) !Attention_run {
    assert(capacity >= 1); // Precondition: `init` refused a session with room for no position
    const shape: model_attention.Shape = model_attention.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the next step, and nothing owns the run before it
    const mask: []f32 = try gpa.alloc(f32, @intCast(capacity));
    errdefer gpa.free(mask);
    const run: Attention_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_attention.Buffers.from_slice(memory, &shape),
        .rope = try model_attention.rope_parameters(config),
        .mask = mask,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(shape.head_elements))),
    };
    assert(run.buffers.out.len == shape.embd); // the answer view is one row of the wide residual
    assert(@as(u64, run.mask.len) == capacity); // and the mask holds one value per cache row
    return run;
}

/// What one block's whole layer needs: the counts `model_layer.shape` priced from the binder's
/// `Derived`, the views it carves out of one caller-owned run of f32 values, the two blocks the
/// layer runs between its two mixes, and the two id lists of that block's route. The two blocks'
/// runs are the walk's, re-used by every block as the mixer's and the FFN's are, and this run
/// borrows them: they outlive it, and it is freed first.
pub const Layer_run = struct {
    shape: model_layer.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_layer.Buffers,
    epsilon: f32, // the value the reference graph hands both of a mix's norms
    ids: []u32, // this block's gate kept these: `used` of them per block, in its order
    expected: []u32, // the ones the capture recorded for each block, the same count per block

    fn deinit(self: *Layer_run, gpa: std.mem.Allocator) void {
        assert(self.ids.len == self.expected.len); // the two windows `layer_run` allocated together
        gpa.free(self.memory);
        gpa.free(self.ids);
        gpa.free(self.expected);
    }
};

/// The run of f32 values one whole layer writes, allocated and carved, with the two id lists the
/// walk compares -- `used` of each per block, the count the FFN's own gate keeps, so the report
/// of the last block still reads the ids of the first. The caller frees all three through
/// `Layer_run.deinit`.
pub fn layer_run(
    gpa: std.mem.Allocator,
    derived: *const model_weights.Derived,
    used: u64,
    blocks: u64,
    epsilon: f32,
) !Layer_run {
    const shape: model_layer.Shape = model_layer.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const slots: u64 = blocks * used; // one id list per block of the model
    const ids: []u32 = try gpa.alloc(u32, @intCast(slots)); // zero wide when none are kept
    errdefer gpa.free(ids);
    const expected: []u32 = try gpa.alloc(u32, @intCast(slots));
    errdefer gpa.free(expected);
    const run: Layer_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_layer.Buffers.from_slice(memory, &shape),
        .epsilon = epsilon,
        .ids = ids,
        .expected = expected,
    };
    assert(run.buffers.mixed.len == derived.n_embd); // one row feeds both of the layer's blocks
    assert(run.buffers.inject.len == shape.streams); // one combine weight per stream
    return run;
}

/// What one PLE stage needs: the counts `model_ple.shape` priced from the binder's `Derived` and
/// the config's PLE group, and the views it carves out of one caller-owned run of f32 values. Only
/// a model that declares PLE heads has one, and the walk re-uses it for every block that injects.
pub const Ple_run = struct {
    run: model_ple.Run,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    history: model_ple.History = .{}, // the tokens walked so far, this sequence's own
};

/// The run of f32 values one block's PLE injection writes, allocated and carved. Its two
/// projections multiply the gathered embedding rows, so the head count the config declares prices
/// the run alongside the widths the binder priced.
pub fn ple_run(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
) !Ple_run {
    const shape: model_ple.Shape = model_ple.shape(derived, config);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const run: Ple_run = .{
        .run = .{
            .shape = shape,
            .buffers = try model_ple.Buffers.from_slice(memory, &shape),
        },
        .memory = memory,
    };
    return run;
}

/// What the output head needs: the counts `model/output_head.zig` prices from the binder's
/// `Derived`, the views it carves out of one caller-owned run of f32 values, the logit row the
/// projection writes, the capture's row read beside it, the ranks the command prints, and the
/// scratch for one projection's quantized input row. The caller frees all of it through `deinit`.
pub const Head_run = struct {
    shape: model_output_head.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_output_head.Buffers,
    logits: []f32, // one logit per row of the model's output tensor
    expected: []f32, // and the same width read out of the capture, `compare`'s first operand
    ids: []u32, // the vocabulary ids of the `top_count` largest logits, biggest first
    values: []f32, // and those logits
    scratch: []u8, // one input row of the output tensor's own quantized format
    ranks: u64, // how many of the row's logits the command prints: `top_count`, or the row's own
    epsilon: f32, // the value the reference graph hands the head's norm

    fn deinit(self: *Head_run, gpa: std.mem.Allocator) void {
        gpa.free(self.memory);
        gpa.free(self.logits);
        gpa.free(self.expected);
        gpa.free(self.ids);
        gpa.free(self.values);
        gpa.free(self.scratch);
    }
};

/// The run of f32 values one head pass writes, allocated and carved, with the two logit rows of the
/// comparison and the ranks the command prints. `total_elements` is the shape's own sum of the
/// parts, so `from_slice` takes it.
pub fn head_run(
    gpa: std.mem.Allocator,
    derived: *const model_weights.Derived,
    bound: *const model_weights.Model,
    epsilon: f32,
) !Head_run {
    const shape: model_output_head.Shape = model_output_head.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    // One logit per row of the output tensor: its second dimension is the vocabulary the config
    // counts, whether the checkpoint stores `output.weight` or ties it to the embedding.
    const rows: u64 = bound.output.info.dimensions[1];
    assert(rows >= 1); // a model projects at least one logit
    const ranks: u64 = @min(top_count, rows); // the ranks to print, of the row the model has
    const logits: []f32 = try gpa.alloc(f32, @intCast(rows));
    errdefer gpa.free(logits);
    const expected: []f32 = try gpa.alloc(f32, @intCast(rows));
    errdefer gpa.free(expected);
    const ids: []u32 = try gpa.alloc(u32, @intCast(ranks));
    errdefer gpa.free(ids);
    const values: []f32 = try gpa.alloc(f32, @intCast(ranks));
    errdefer gpa.free(values);
    const scratch: []u8 = try gpa.alloc(
        u8,
        @intCast(model_output_head.project_scratch_elements(bound.output) * 4),
    );
    errdefer gpa.free(scratch);
    const run: Head_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_output_head.Buffers.from_slice(memory, &shape),
        .logits = logits,
        .expected = expected,
        .ids = ids,
        .values = values,
        .scratch = scratch,
        .ranks = ranks,
        .epsilon = epsilon,
    };
    // The row the projection reads is the head's one stream, and its width is the number of columns
    // the output tensor's rows are that wide -- the embedding length the config declares.
    assert(run.buffers.mixed.len == bound.output.info.dimensions[0]);
    assert(run.logits.len == rows and run.expected.len == rows);
    return run;
}

/// The head over the wide residual `wide`: the final hyper-connection mix, which is also the output
/// norm, and the projection of the row it leaves to one logit per vocabulary row. `logits` comes
/// back with that row and `ids` and `values` with its `top_count` largest values.
pub fn head_pass(
    bound: *const model_weights.Model,
    run: *Head_run,
    wide: []f32,
) !void {
    assert(wide.len == run.shape.hc_dim); // the head mixes the whole wide residual, every stream
    try model_output_head.mix(
        &run.buffers,
        &run.shape,
        bound.hc_head_norm,
        bound.hc_head_down,
        bound.hc_head_up,
        wide,
        run.epsilon,
    );
    try model_output_head.project(run.logits, bound.output, run.buffers.mixed, run.scratch);
    model_output_head.top_tokens(run.logits, run.ranks, run.ids, run.values);
}

/// The three wide residuals of the walk, carved out of one run of f32 values: `given` is what the
/// token embedding writes and the input line compares, `residual` is the copy the blocks step
/// over, and `captured` is the scratch each checkpoint read decodes into.
pub const Residuals = struct {
    memory: []f32, // three runs of `width` values, carved in the order of the fields
    width: u64,
    given: []f32,
    residual: []f32,
    captured: []f32,
};

/// The three residuals, at the width `model_forward.residual_width` prices for a stream of `row`
/// values over `streams` of them. Each view is one third of the run, so a `width` that does not
/// divide evenly into it is refused here rather than overlapping two of them.
pub fn residual_run(gpa: std.mem.Allocator, row: u64, streams: u64) !Residuals {
    const width: u64 = try model_forward.residual_width(row, streams);
    const total: u64 = width * 3; // three residuals, each `width` values wide
    assert(total >= width); // the three lengths are priced, not added into a wrap
    assert(width >= row); // each view is wide enough for the row a block's mixer reads
    const memory: []f32 = try gpa.alloc(f32, @intCast(total));
    errdefer gpa.free(memory); // no view of the run is the caller's until this returns
    const run: Residuals = .{
        .memory = memory,
        .width = width,
        .given = memory[0..width],
        .residual = memory[width .. 2 * width],
        .captured = memory[2 * width ..][0..width],
    };
    // three views of one allocation, in order: each starts where the one before it ends
    assert(run.residual.ptr == run.given.ptr + width);
    assert(run.captured.ptr == run.residual.ptr + width);
    return run;
}

/// The one attention run every attention block of the model re-uses: `caches` blocks of that kind
/// share it, and a model with none of them owns no run. The mask it carries is one value per row of
/// each block's own KV cache, which is why it is carved at `capacity`.
fn attention_state(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
    caches: u64,
    capacity: u64,
) !?Attention_run {
    if (caches == 0) return null; // no block of this kind, so no run to share
    const run: Attention_run = try attention_run(gpa, config, derived, capacity);
    assert(run.memory.len == run.shape.total_elements); // the carve is the run `from_slice` priced
    assert(run.mask.len == capacity); // one mask value for every row of a block's cache
    return run;
}

/// One block's own window of a walk's route-id list: `used` ids per block, laid out end to end in
/// block order. The assert is the stride: block N's window starts N times `used` ids into the list,
/// and not one id per block.
pub fn route_window(ids: []u32, block: u64, used: u64) []u32 {
    const window: []u32 = ids[block * used ..][0..used];
    assert(window.ptr == ids.ptr + block * used); // units: ids, from the list's first id
    return window;
}

/// The PLE table rows the token's n-gram hashes select, gathered into the stage's buffer: the row
/// list is `llm_graph_input_ple::set_input` of `src/models/qwen4exp.cpp` and the gather is
/// build_inp_ple of that file. That fills a whole batch at once; this walk takes one token. The
/// stage's `history` holds the tokens this walk stepped before `token`, and `row_indices` steps it
/// past `token`: a token is never one of its own predecessors.
pub fn gather_ple(
    config: *const model_config.Config,
    bound: *const model_weights.Model,
    token: u64,
    history: *model_ple.History,
    buffers: *model_ple.Buffers,
) !void {
    var rows: [model_config.ple_head_count_max]u32 = undefined; // the cap `validate` bounds by
    const heads: []u32 = rows[0..config.ple.head_count]; // one row per head, and no more
    try model_ple.row_indices(config, token, history, heads);
    try model_ple.gather(bound.per_layer_token_embd.?, heads, buffers.emb);
}

/// The largest capacity a session may be carved at: the point where the model's attention is no
/// longer dense and the indexer of M7 selects a subset instead of every row. Units: positions.
pub const capacity_max: u64 = model_attention.cache_positions_max;

/// What one attention block's sequence state needs: the counts `model_attention.shape` priced from
/// the binder's `Derived`, and the KV cache of `capacity` rows carved out of f32 values the
/// session owns. Each attention block owns one, and the token stepped through it writes its row
/// there; the run every block writes through is the session's shared `Attention_run`.
pub const Cache_run = struct {
    memory: []f32, // the run `Cache.from_slice` carved, and the session's to free
    cache: model_attention.Cache,
};

/// The state of one sequence, and the scratch one token of it walks on: the conv and recurrent
/// state of each DeltaNet block, the KV cache of each attention block, the PLE predecessors and
/// convolution history, the next position, and the runs the embedding, the layers and the output
/// head write their rows into. Everything is allocated at `init` for `capacity` positions;
/// `forward` allocates nothing, and a token past `capacity` is refused with its state untouched.
///
/// The session borrows the config, the binder and the bound model that sized it: they outlive it,
/// as the walk of `src/cli/forward.zig` assumed they would.
pub const Session = struct {
    config: *const Config, // the block count and kinds below are this config's
    binder: *model_weights.Binder, // a block's weights are bound when the walk reaches it
    bound: *const model_weights.Model, // the embedding the walk starts from and the head it ends at

    position: u64, // units: tokens stepped: the position the next token lands at
    capacity: u64, // units: positions: `begin_token` refuses at `position == capacity`

    residuals: Residuals, // the three wide rows, one walk's worth
    layer: Layer_run, // one layer's scratch, and the route ids of every block
    ffn: Ffn_run, // one gate's scratch, re-used by every block
    head: Head_run, // the head's scratch, its logit row and its ranks
    ple: ?Ple_run, // null when the model declares no PLE head at all

    delta: []Mixer_run, // one recurrent run per DeltaNet block, each with its own state
    cache: []Cache_run, // one KV cache per attention block, each `capacity` rows
    attention: ?Attention_run, // the run every attention block re-uses, null when none has one

    /// Carve a session for a model of `config`'s blocks over `derived`'s counts, with room for
    /// `capacity` positions. Each block of a kind owns its own state: `delta.len` and `cache.len`
    /// are the block counts of the two kinds, and every view is carved before the session owns it,
    /// so a refusal part-way frees what came before it. The session starts at the start of a new
    /// sequence: `init` resets the state it just took, so the caller's first token lands at
    /// position 0 on zeroed state without calling `reset` first.
    pub fn init(
        gpa: std.mem.Allocator,
        config: *const Config,
        binder: *model_weights.Binder,
        derived: *const model_weights.Derived,
        bound: *const model_weights.Model,
        capacity: u64,
    ) !Session {
        if (capacity == 0) return Error.NoPositions; // no position has room, so no token steps
        assert(config.full_attention_interval >= 1); // `validate` refused an interval of zero
        const blocks: u64 = config.block_count; // units: blocks of the model
        const caches: u64 = blocks / config.full_attention_interval; // every interval-th block
        assert(caches * config.full_attention_interval == blocks); // `validate` tiled the blocks
        const deltas: u64 = blocks - caches;
        assert(deltas + caches == blocks); // the two kinds tile the model's blocks

        const residuals: Residuals = try residual_run(gpa, derived.n_embd, derived.hc);
        errdefer gpa.free(residuals.memory);
        const ffn: Ffn_run = try ffn_run(gpa, config, derived);
        errdefer gpa.free(ffn.memory);
        var head: Head_run = try head_run(gpa, derived, bound, config.layer_norm_rms_epsilon);
        errdefer head.deinit(gpa);
        var layer: Layer_run = try layer_run(
            gpa,
            derived,
            ffn.shape.used,
            blocks,
            config.layer_norm_rms_epsilon,
        );
        errdefer layer.deinit(gpa);
        var ple: ?Ple_run = null;
        // The errdefer is outside the `if`: a later refusal has to free this stage too, and an
        // errdefer written inside the block would cover only the rest of that block.
        errdefer if (ple) |*stage| gpa.free(stage.memory); // the stage of a model that has one
        if (derived.ple_dim != 0) ple = try ple_run(gpa, config, derived);

        var attention: ?Attention_run = try attention_state(gpa, config, derived, caches, capacity);
        errdefer if (attention) |*run| {
            gpa.free(run.memory);
            gpa.free(run.mask);
        };

        var state: State_runs = try carve_state(gpa, config, derived, deltas, caches, capacity);
        errdefer free_state(gpa, &state); // every run of a half-built session leaves with it

        assert(state.delta.len + state.cache.len == blocks); // one state slot per block
        assert(layer.ids.len == blocks * ffn.shape.used); // `used` route ids in one list per block
        assert(residuals.width == layer.shape.hc_dim); // the layer steps the whole wide residual
        var session: Session = .{
            .config = config,
            .binder = binder,
            .bound = bound,
            .position = 0,
            .capacity = capacity,
            .residuals = residuals,
            .layer = layer,
            .ffn = ffn,
            .head = head,
            .ple = ple,
            .delta = state.delta,
            .cache = state.cache,
            .attention = attention,
        };
        // The fresh memory behind the state slots is not zero: this is what puts every sequence
        // at its start, so no caller can walk a session that was never reset.
        session.reset();
        return session;
    }

    /// Free everything `init` took, in the reverse of the order it was taken.
    pub fn deinit(self: *Session, gpa: std.mem.Allocator) void {
        assert(self.residuals.width == self.layer.shape.hc_dim); // one wide row, shared by both
        if (self.ple) |*stage| gpa.free(stage.memory);
        if (self.attention) |*run| {
            gpa.free(run.memory);
            gpa.free(run.mask);
        }
        self.layer.deinit(gpa);
        self.head.deinit(gpa);
        gpa.free(self.ffn.memory);
        free_delta(gpa, self.delta);
        gpa.free(self.delta);
        free_cache(gpa, self.cache);
        gpa.free(self.cache);
        gpa.free(self.residuals.memory);
    }

    /// Start a new sequence: every state slot the last sequence wrote is back at its start, and the
    /// next token lands at position 0. The scratch between the state and the logits is not touched:
    /// the next token's embedding overwrites the row it reads.
    pub fn reset(self: *Session) void {
        // A session that does not hold one slot per block would clear too few of them.
        assert(self.delta.len + self.cache.len == self.config.block_count);
        self.position = 0;
        for (self.delta) |*run| model_delta_net.zero_state(&run.buffers);
        for (self.cache) |*slot| slot.cache.written = 0; // no row of any cache is written yet
        if (self.ple) |*stage| {
            model_ple.zero_state(&stage.run.buffers); // the convolution's history of the sequence
            stage.history.reset(); // and the n-gram window behind it
            assert(stage.history.window().len == 0); // postcondition: no predecessor is left
        }
    }

    /// The state slot of block `block`: which kind of mixer it runs and how many blocks of that
    /// kind come before it. Every `interval`-th block, counting from one, is an attention block, so
    /// the count at or before `block` is its ordinal divided by the interval.
    pub fn state_slot(config: *const Config, block: u64) State_slot {
        assert(block < config.block_count); // a slot of a block the model does not have
        const interval: u64 = config.full_attention_interval;
        assert(interval >= 1); // `validate` refused an interval of zero
        const ordinal: u64 = block + 1; // units: blocks at or before `block`, from one
        const attention: u64 = ordinal / interval; // units: attention blocks at or before `block`
        if (config_rules.is_full_attention(config, @intCast(block))) {
            assert(ordinal % interval == 0); // an attention block's ordinal is a whole interval
            return .{ .kind = .attention, .slot = attention - 1 }; // this block is one of them
        }
        assert(ordinal % interval != 0); // and the others are the recurrent ones
        return .{ .kind = .delta_net, .slot = block - attention };
    }

    /// The token at the session's next position: its embedding row into the wide residual, and the
    /// PLE rows its n-gram hashes select. Past `capacity` the session refuses and writes nothing:
    /// no embedding row, no history slot, no state of any block.
    pub fn begin_token(self: *Session, token: u64) !void {
        if (self.position >= self.capacity) return Error.SessionFull;
        try model_forward.init_wide_residual(
            self.bound.token_embd,
            token,
            self.layer.shape.streams,
            self.residuals.given,
        );
        assert(self.residuals.residual.len == self.residuals.given.len); // the whole row is copied
        @memcpy(self.residuals.residual, self.residuals.given); // block 0 reads the embedding row
        if (self.ple) |*stage| {
            try gather_ple(self.config, self.bound, token, &stage.history, &stage.run.buffers);
        }
        self.position += 1; // this token holds the position it was stepped at
    }

    /// One block of the sequence: its own state, the layer's scratch, the shared gate, and the PLE
    /// stage where the block injects one. `layer` is the block's own bound weights. A block of the
    /// full-attention kind is handed the session's shared attention run, the mask of the rows this
    /// token reads and the position it stands at; a block with no state of its kind answers
    /// `MixerNotBuilt` and writes nothing.
    pub fn step_block(self: *Session, block: u64, layer: *const model_weights.Layer) !void {
        const slot: State_slot = state_slot(self.config, block);
        assert(slot.kind == layer.kind); // the config's kind and the weights the binder bound
        var blocks: model_layer.Blocks = .{
            .ffn = &self.ffn.buffers,
            .ffn_shape = &self.ffn.shape,
        };
        var kit: model_layer.Attention_kit = undefined; // read only on the attention branch below
        if (slot.kind == .delta_net) {
            if (slot.slot >= self.delta.len) return error.MixerNotBuilt;
            const mixer: *Mixer_run = &self.delta[slot.slot];
            blocks.mixer = &mixer.buffers;
            blocks.mixer_shape = &mixer.shape;
        } else {
            if (slot.slot >= self.cache.len) return error.MixerNotBuilt;
            const run: *Attention_run = &self.attention.?; // `init` carved one with the first cache
            kit = .{
                .buffers = &run.buffers,
                .shape = &run.shape,
                .cache = &self.cache[slot.slot].cache,
                .rope = run.rope,
                .position = self.position - 1, // `begin_token` took the position this token holds
                .mask = mask_rows(&run.mask, self.position - 1),
                .scale = run.scale,
            };
            blocks.attention = &kit;
        }
        // The block's route window lies inside the one list every block's ids share.
        assert(@as(u64, self.layer.ids.len) >= (block + 1) * self.ffn.shape.used);
        const ids: []u32 = route_window(self.layer.ids, block, self.ffn.shape.used);
        // Only a block that declares a PLE mix is handed the stage; `layer.step` refuses one at
        // way round as much as this one.
        const ple: ?*model_ple.Run = if (layer.ple != null)
            (if (self.ple) |*stage| &stage.run else null)
        else
            null;
        try model_layer.step(
            &self.layer.buffers,
            &self.layer.shape,
            layer,
            &blocks,
            ple,
            self.residuals.residual,
            ids,
            self.layer.epsilon,
        );
    }

    /// The output head over the residual the last block left.
    pub fn run_head(self: *Session) !void {
        assert(self.position >= 1); // a token's row is what the head projects
        try head_pass(self.bound, &self.head, self.residuals.residual);
        assert(self.head.logits.len > 0); // one logit per row of the model's output tensor
    }

    /// The logits of the token the session stepped last: one per row of the model's output tensor,
    /// in vocabulary order. Borrowed: the next token's head pass writes the same row again.
    pub fn logits(self: *Session) []const f32 {
        assert(self.position >= 1); // no token stepped yet, so no row was written
        assert(self.position <= self.capacity); // and never past the room the session was carved at
        return self.head.logits;
    }

    /// One whole token at the session's next position: the embedding, every block of the model in
    /// the order it declares them, and the head. Each block steps on the state this sequence left.
    /// The answer is `logits`, and the next token lands one position later.
    pub fn forward(self: *Session, token: u64) ![]const f32 {
        try self.begin_token(token);
        assert(self.position <= self.capacity); // the token stepped into the room that was left
        var stepped: u64 = 0; // units: blocks of the model this walk stepped
        var block: u64 = 0; // units: blocks of the model, from the first
        while (block < self.config.block_count) : (block += 1) {
            const layer: model_weights.Layer = try self.binder.bind_layer(@intCast(block));
            try self.step_block(block, &layer);
            stepped += 1;
        }
        assert(stepped == self.config.block_count); // every block of the model was stepped
        assert(self.delta.len + self.cache.len == stepped); // and each took its own state slot
        try self.run_head();
        return self.head.logits;
    }
};

/// Which kind of mixer a block runs, and which slot of that kind's state array holds its own.
pub const State_slot = struct {
    kind: model_config.Layer_kind,
    slot: u64, // units: blocks of this kind before it, from zero
};

/// The refusal of a session that has no room left for another position, and of one carved for no
/// position at all: `capacity` is the model's own context length or the caller's, and zero of them
/// prices no KV row for an attention block.
pub const Error = error{ SessionFull, NoPositions };

/// The mask the token at `position` reads: zero for every row of the cache up to and including the
/// one it writes, and `-inf` for the rows after it, which the mixer weights exactly nil.
pub fn mask_rows(mask: *[]f32, position: u64) []const f32 {
    assert(@as(u64, mask.len) > position); // Precondition: the token stands inside the cache's rows
    for (mask.*, 0..) |*value, row| {
        value.* = if (row <= position) 0.0 else -std.math.inf(f32);
    }
    return mask.*;
}

/// One block of state per block of the model: `delta_count` recurrent runs and `caches` KV caches
/// of `capacity` rows. Each run is carved before the slice that holds it owns it, so a refusal
/// part-way through frees every run made before it.
const State_runs = struct {
    delta: []Mixer_run, // one recurrent run per DeltaNet block
    cache: []Cache_run, // one KV cache per attention block
};

fn carve_state(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
    delta_count: u64,
    caches: u64,
    capacity: u64,
) !State_runs {
    var delta: []Mixer_run = try gpa.alloc(Mixer_run, @intCast(delta_count));
    errdefer gpa.free(delta); // the runs below live in this slice
    var stepped: u64 = 0; // units: delta runs carved so far, the ones this slice owns
    errdefer free_delta(gpa, delta[0..stepped]);
    while (stepped < delta_count) : (stepped += 1) {
        delta[stepped] = try mixer_run(gpa, derived, config.layer_norm_rms_epsilon);
    }

    var cache: []Cache_run = try gpa.alloc(Cache_run, @intCast(caches));
    errdefer gpa.free(cache); // the caches below live in this slice
    var carved: u64 = 0; // units: caches carved so far
    errdefer free_cache(gpa, cache[0..carved]);
    if (caches > 0) {
        assert(capacity <= capacity_max); // past this the model's attention is no longer dense
        const shape: model_attention.Shape = model_attention.shape(derived);
        const elements: u64 = model_attention.cache_elements(&shape, capacity);
        assert(elements >= 2); // the keys and the values of one row, at the least
        while (carved < caches) : (carved += 1) {
            const memory: []f32 = try gpa.alloc(f32, @intCast(elements));
            errdefer gpa.free(memory); // `from_slice` may refuse it, and nothing owns it yet
            cache[carved] = .{
                .memory = memory,
                .cache = try model_attention.Cache.from_slice(memory, &shape, capacity),
            };
        }
    }
    assert(delta.len == delta_count and cache.len == caches); // one slot of each kind per block
    return .{ .delta = delta, .cache = cache };
}

/// Free the state of a session, or of a session `init` refused part-way: the runs first, each of
/// which points into memory of its own, then the two slices that hold them.
fn free_state(gpa: std.mem.Allocator, state: *State_runs) void {
    free_delta(gpa, state.delta);
    gpa.free(state.delta);
    free_cache(gpa, state.cache);
    gpa.free(state.cache);
}

/// Free the recurrent runs of a slice of state, and nothing else.
fn free_delta(gpa: std.mem.Allocator, runs: []Mixer_run) void {
    for (runs) |*run| gpa.free(run.memory); // each run carved its own views out of its own memory
}

/// Free the caches of a slice of state, and nothing else.
fn free_cache(gpa: std.mem.Allocator, runs: []Cache_run) void {
    for (runs) |*run| gpa.free(run.memory);
}

comptime {
    _ = &Session.init;
    _ = &Session.deinit;
    _ = &Session.reset;
    _ = &Session.forward;
    _ = &Session.state_slot;
    _ = &Cache_run;
    _ = &free_delta;
    _ = &free_cache;
    _ = &attention_run;
    _ = &mask_rows;
    _ = &gather_ple;
    _ = &route_window;
    _ = &head_pass;
}

/// Test helper: one block's recurrent run with the allocator named, so `checkAllAllocationFailures`
/// can fail each of its allocations in turn.
fn mixer_run_with_allocator(allocator: std.mem.Allocator, d: *const model_weights.Derived) !void {
    var runs: [1]Mixer_run = .{try mixer_run(allocator, d, 1.0e-6)};
    free_delta(allocator, &runs); // each view leaves with the memory it was carved out of
}

test "the recurrent run of one block reports its allocation and frees what it made" {
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        mixer_run_with_allocator,
        .{&model_image.tiny_mixer},
    );
}

/// Test helper: the walk's residual and route scratch with the allocator named.
fn residual_run_with_allocator(allocator: std.mem.Allocator, row: u64, streams: u64) !void {
    const runs: Residuals = try residual_run(allocator, row, streams);
    gpa_free_residuals(allocator, &runs);
}

fn gpa_free_residuals(allocator: std.mem.Allocator, runs: *const Residuals) void {
    allocator.free(runs.memory); // the three views are slices of this one run
}

test "the walk's residual scratch reports its allocation and frees what it made" {
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        residual_run_with_allocator,
        .{ 4, 4 },
    );
}

/// Test helper: one block's kind and the slot it holds, written the way a test states them.
const Expected_slot = struct { block: u64, kind: model_config.Layer_kind, slot: u64 };

/// Test helper: the state slot of every block of `config`. Each `expected` row states one block's
/// own kind and slot as a literal, and the walk over the whole block list pins that the KV caches
/// take their slots in block order from zero -- so `caches` is the count of blocks of that
/// kind the config's interval answers.
fn expect_slots(config: *const Config, rows: []const Expected_slot, caches: u64) !void {
    var attention_seen: u64 = 0;
    for (0..config.block_count) |block| {
        const got: State_slot = Session.state_slot(config, block);
        if (got.kind == .attention) {
            try std.testing.expectEqual(attention_seen, got.slot);
            attention_seen += 1;
        }
        for (rows) |want| {
            if (want.block != block) continue;
            try std.testing.expectEqual(want.kind, got.kind);
            try std.testing.expectEqual(want.slot, got.slot);
        }
    }
    try std.testing.expectEqual(caches, attention_seen);
}

test "a block's state slot is its own kind's, at the interval the config declares" {
    // The fixture's counts: `block_count` 48 and `full_attention_interval` 4, the real model's.
    // Every fourth block counting from one is the attention one, so block 3 holds the first KV
    // cache and block 4's recurrent state sits in slot 3, past the three delta blocks before it.
    const config: Config = try model_testing.config_of(.{});
    const expected = [_]Expected_slot{
        .{ .block = 0, .kind = .delta_net, .slot = 0 },
        .{ .block = 2, .kind = .delta_net, .slot = 2 },
        .{ .block = 3, .kind = .attention, .slot = 0 },
        .{ .block = 4, .kind = .delta_net, .slot = 3 },
        .{ .block = 7, .kind = .attention, .slot = 1 },
        .{ .block = 11, .kind = .attention, .slot = 2 },
        .{ .block = 12, .kind = .delta_net, .slot = 9 },
        .{ .block = 46, .kind = .delta_net, .slot = 35 },
        .{ .block = 47, .kind = .attention, .slot = 11 },
    };
    try expect_slots(&config, &expected, 12); // 48 blocks, one KV cache every fourth
}

test "one KV cache every twelfth block is the other interval's answer" {
    // The same 48 blocks with `full_attention_interval` 12: four KV caches, at blocks 11, 23, 35
    // and 47, and the 44 recurrent blocks before and between them. A walk that took the interval
    // from zero rather than from one puts block 0 in the KV array instead of slot 0 of the other.
    const config: Config = try model_testing.config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 12 },
    });
    const expected = [_]Expected_slot{
        .{ .block = 0, .kind = .delta_net, .slot = 0 },
        .{ .block = 10, .kind = .delta_net, .slot = 10 },
        .{ .block = 11, .kind = .attention, .slot = 0 },
        .{ .block = 12, .kind = .delta_net, .slot = 11 },
        .{ .block = 22, .kind = .delta_net, .slot = 21 },
        .{ .block = 23, .kind = .attention, .slot = 1 },
        .{ .block = 36, .kind = .delta_net, .slot = 33 },
        .{ .block = 47, .kind = .attention, .slot = 3 },
    };
    try expect_slots(&config, &expected, 4);
}
