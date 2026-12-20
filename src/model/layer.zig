//! One whole layer of the model, the way the layer loop of `src/models/qwen4exp.cpp` chains it: a
//! hyper-connection mix with the attention weights, the mixer, a combine, a mix with the FFN
//! weights, the feed-forward network, and a second combine. Each mix is `build_hc_mix` and each
//! combine `build_hc_combine` of that file, and every one of them is the M2 op of the same name
//! from `src/ops/hyper.zig`, so the bits this answers are the bits M2 was measured against.
//!
//! The residual is the wide one: `hc` streams of `embedding_length` values, stream `s` at
//! `s * embedding_length`, the layout `model/forward.zig` builds and the capture's residual files
//! hold. Nothing is transposed: ggml lays the same row out the same way, `ne0` varying fastest.
//! Each combine reads a stream value and writes that same index, so the layer runs in place over
//! the caller's residual.
//!
//! The PLE injection that comes before the first mix of a PLE layer is here: `step` takes that
//! block's `ple.Run` scratch next to the PLE weights `weights.Binder.bind_layer` bound, and a
//! block that injects nothing carries neither.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");
const ops_hyper = @import("../ops/hyper.zig");
const ops_matvec = @import("../ops/matvec.zig");
const ops_rope = @import("../ops/rope.zig");

const model_attention = @import("attention.zig");
const model_config = @import("config.zig");
const model_delta_net = @import("delta_net.zig");
const model_ffn = @import("ffn.zig");
const model_ple = @import("ple.zig");
const weights = @import("weights.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const expectEqualSlices = std.testing.expectEqualSlices;

const Tensor = gguf_model_files.Tensor;

/// The counts of one layer's run, every one of them an element count.
pub const Shape = struct {
    embd: u64, // one stream of the wide residual: `embedding_length`
    streams: u64, // the hyper-connection streams: `hyper_connection_count`
    hc_dim: u64, // the whole wide row: the values one norm of a mix reads
    hc_lr: u64, // the mix's low rank: `hyper_connection.low_rank`
    row_elements: u64, // the widest row a mix multiplies, priced in f32 slots
    total_elements: u64, // the caller's buffer `Buffers.from_slice` carves
};

/// The counts for the tensors `weights.Binder.derived` priced and the mix names bound at. Each
/// guard states a relation between the file's numbers that `derived` established, so it is
/// asserted rather than answered with an error: no record that function returns breaks one.
pub fn shape(derived: *const weights.Derived) Shape {
    const embd: u64 = derived.n_embd;
    const streams: u64 = derived.hc;
    const hc_dim: u64 = derived.hc_dim;
    const hc_lr: u64 = derived.hc_lr;

    assert(hc_dim == embd * streams); // `derived` priced `hc_dim` as `hc` times `n_embd`
    assert(streams <= std.math.maxInt(u32)); // the mixing ops count streams in a u32
    // The widest row a mix multiplies: one row of `hc_*_down.weight`, of `hc_*_up.weight`, or of
    // `hc_*_inject.weight`, each as wide as the row it multiplies.
    const row_elements: u64 = @max(hc_dim, hc_lr); // every weight row fits this scratch

    var s: Shape = .{
        .embd = embd,
        .streams = streams,
        .hc_dim = hc_dim,
        .hc_lr = hc_lr,
        .row_elements = row_elements,
        .total_elements = 0, // priced below, from the same table `from_slice` carves by
    };
    var total: u64 = 0; // units: f32 elements of the caller's buffer
    for (parts_of(&s)) |part| {
        total += part; // 44 164 for the real model, nowhere near `maxInt(u64)`
        assert(total >= part); // the running sum never wrapped
    }
    s.total_elements = total;
    assert(total > row_elements); // the buffer is longer than any one of its views
    return s;
}

/// Why the layer's caller cannot be answered.
pub const Error = error{
    /// `memory` holds no f32 values at all.
    NoMemory,

    /// `memory` is not exactly `Shape.total_elements` f32 values long.
    BufferLengthMismatch,

    /// The block between the two mixes is a full-attention mixer, which this build does not run.
    MixerNotBuilt,
};

/// Every buffer one layer writes, a view into one caller-owned run of f32 values. The two mixes
/// write the same views: the layer carries no value from one mix into the next.
pub const Buffers = struct {
    xn: []f32, // the wide residual after a mix's grouped RMSNorm
    gamma: []f32, // `hc_*_norm.weight` dequantized, one value per wide element
    low: []f32, // the down projection of `xn`
    act: []f32, // `low` through `silu`, scaled by the stream count
    gate: []f32, // the up projection of `act`, one value per wide element
    inject: []f32, // the inject projection: one value per stream, the combine's weight
    mixed: []f32, // the gated mean: the row the block between the two mixes reads
    input_row: []f32, // scratch for one matvec's quantized input row, four bytes an element
    // The first mix's outputs, kept because the second mix writes the same views above: `hc_norm`,
    // `hc_gate`, `hc_inject` and `hc_mixed` each name two nodes of one block. `attn_combined` is
    // the wide row the first combine left, which the second combine overwrites in place.
    attn_xn: []f32,
    attn_gate: []f32,
    attn_inject: []f32,
    attn_mixed: []f32,
    attn_combined: []f32,

    /// Carve this struct's buffers out of `memory`, in the order the fields are declared. The
    /// result borrows `memory`, which the caller owns and keeps alive for as long as the views
    /// are read.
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
            .xn = cursor.take(s.hc_dim),
            .gamma = cursor.take(s.hc_dim),
            .low = cursor.take(s.hc_lr),
            .act = cursor.take(s.hc_lr),
            .gate = cursor.take(s.hc_dim),
            .inject = cursor.take(s.streams),
            .mixed = cursor.take(s.embd),
            .input_row = cursor.take(s.row_elements),
            .attn_xn = cursor.take(s.hc_dim),
            .attn_gate = cursor.take(s.hc_dim),
            .attn_inject = cursor.take(s.streams),
            .attn_mixed = cursor.take(s.embd),
            .attn_combined = cursor.take(s.hc_dim),
        };
        assert(cursor.at == memory.len); // postcondition: the carve used the whole buffer
        for ([_]u64{
            @intCast(b.xn.len),
            @intCast(b.mixed.len),
            @intCast(b.inject.len),
            @intCast(b.attn_mixed.len),
        }) |len| {
            assert(len > 0); // postcondition: no view came out empty
        }
        assert(@as(u64, b.mixed.len) == s.embd); // the row a block reads is one stream wide
        assert(@as(u64, b.inject.len) == s.streams); // and the inject holds one value per stream
        assert(@as(u64, b.attn_xn.len) == s.hc_dim); // the saved mix reads the whole wide row
        assert(@as(u64, b.attn_inject.len) == s.streams); // and the saved injection one per stream
        assert(@as(u64, b.attn_combined.len) == s.hc_dim); // as does the saved first combine
        return b;
    }
};

/// The number of fields `Buffers` declares: `parts_of` returns one length for each, in the order
/// they are declared, and `from_slice` carves in that same order.
const part_count = @typeInfo(Buffers).@"struct".field_names.len;

/// The length of each field of `Buffers`, in the declaration order `from_slice` carves in.
fn parts_of(s: *const Shape) [part_count]u64 {
    return .{
        s.hc_dim,
        s.hc_dim,
        s.hc_lr,
        s.hc_lr,
        s.hc_dim,
        s.streams,
        s.embd,
        s.row_elements,
        s.hc_dim,
        s.hc_dim,
        s.streams,
        s.embd,
        s.hc_dim,
    };
}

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

/// The two blocks the layer runs between its mixes: the recurrent mixer's shape and buffers, the
/// kit a full-attention block runs on where the block is one, and the feed-forward network's. Each
/// block's `out` view is the row the combine after it adds.
pub const Blocks = struct {
    mixer: ?*model_delta_net.Buffers = null,
    mixer_shape: ?*const model_delta_net.Shape = null,
    attention: ?*const Attention_kit = null,
    ffn: *model_ffn.Buffers,
    ffn_shape: *const model_ffn.Shape,
};

/// What a full-attention block runs its mixer on: the buffers and shape `model_attention.step`
/// writes its scratch through, the block's own KV cache, the rope parameters its token's key is
/// turned with, and the position, mask and score scale the one-row attention of a first token runs
/// at. The caller fills one per attention block, and `layer.step` owns nothing in it.
pub const Attention_kit = struct {
    buffers: *model_attention.Buffers,
    shape: *const model_attention.Shape,
    cache: *model_attention.Cache,
    rope: ops_rope.Parameters,
    position: u64, // units: tokens before this one: the cache row this token writes
    mask: []const f32, // one value per cache row: zero for a visible row, -inf for a hidden one
    scale: f32, // units: score per product of two head elements
};

/// Which of the model's two mixers a block's own config selects, borrowed from `layer.mixer`.
const Mixer = union(enum) {
    delta_net: *const weights.Delta_net,
    attention: *const weights.Attention,
};

/// One hyper-connection mix, `build_hc_mix`: the four tensors of `hc` over the wide residual
/// `wide`, leaving the row the block between the two mixes reads in `b.mixed` and one inject value
/// per stream in `b.inject`. `eps` is the layer's `layer_norm_rms_epsilon`, the value the layer's
/// own norms take. `keep` copies the four outputs to the `attn_*` views, which is how the walk
/// reads the mix a block's attention ran after the mix the FFN ran overwrote the live views.
fn mix(
    b: *Buffers,
    s: *const Shape,
    hc: *const weights.Hc_mix,
    wide: []const f32,
    eps: f32,
    keep: bool,
) !void {
    assert(@as(u64, wide.len) == s.hc_dim); // the whole wide residual, every stream
    // The scratch carries an input row of four bytes an element, priced in the f32 slots the run of
    // memory is carved from: the widest row of any of the four projections fits it.
    assert(@as(u64, b.input_row.len) >= s.hc_dim and @as(u64, b.input_row.len) >= s.hc_lr);
    const streams: u32 = @intCast(s.streams); // the mixing ops count streams in a u32

    // The norm's weight is one row as wide as the whole residual, so it dequantizes in one go.
    assert(hc.norm.info.dimensions[0] == s.hc_dim); // one weight per wide element
    try quant_dequantize.dequantize_rows(hc.norm, 0, b.gamma);
    try ops_hyper.grouped_norm(b.xn, wide, b.gamma, eps, streams);

    try ops_matvec.matvec(b.low, hc.down, 0, b.xn, std.mem.sliceAsBytes(b.input_row));
    try ops_hyper.low_rank_activation(b.act, b.low, streams);
    try ops_matvec.matvec(b.gate, hc.up, 0, b.act, std.mem.sliceAsBytes(b.input_row));
    try ops_hyper.gate_and_mean(b.mixed, b.xn, b.gate, streams);

    // The inject projection reads the normed residual, not the mean: its weight is per stream.
    try ops_matvec.matvec(b.inject, hc.inject, 0, b.xn, std.mem.sliceAsBytes(b.input_row));
    assert(@as(u64, b.inject.len) == s.streams and @as(u64, b.mixed.len) == s.embd);
    if (keep) { // the walk reads this mix once the next one has overwritten the views above
        assert(@as(u64, b.attn_xn.len) == @as(u64, b.xn.len)); // each saved row holds its answer
        @memcpy(b.attn_xn, b.xn);
        @memcpy(b.attn_gate, b.gate);
        @memcpy(b.attn_inject, b.inject);
        @memcpy(b.attn_mixed, b.mixed);
    }
}

/// The block between the two mixes, over the mean row the first mix left. The answer is the row the
/// combine after it adds: the recurrent mixer's `out` view, or the attention run's.
fn run_mixer(which: Mixer, b: *Buffers, blocks: *const Blocks, eps: f32) ![]const f32 {
    return switch (which) {
        .delta_net => blk: {
            try model_delta_net.step(
                blocks.mixer.?,
                blocks.mixer_shape.?,
                which.delta_net,
                b.mixed,
                eps,
            );
            break :blk blocks.mixer.?.out;
        },
        .attention => blk: {
            const kit: *const Attention_kit = blocks.attention.?;
            try model_attention.step(
                kit.buffers,
                kit.shape,
                which.attention,
                kit.cache,
                kit.rope,
                kit.position,
                kit.mask,
                kit.scale,
                eps,
                b.mixed,
            );
            break :blk kit.buffers.out;
        },
    };
}

/// One whole layer, in the order the layer loop builds it: a PLE injection on a block that injects,
/// mix, mixer, combine, mix, FFN, combine.
/// The layer reads and writes `wide` in place. `ids` receives the experts the FFN's gating kept,
/// `Blocks.ffn_shape.used` of them, in that gate's own order; `eps` is the layer's
/// `layer_norm_rms_epsilon`. A block of the other kind answers `MixerNotBuilt` and writes nothing.
/// `ple_run` is the scratch of a block that injects its PLE: it is present with `layer.ple` and
/// absent without it, and `step` writes it and the wide row and nothing else.
pub fn step(
    b: *Buffers,
    s: *const Shape,
    layer: *const weights.Layer,
    blocks: *const Blocks,
    ple_run: ?*model_ple.Run,
    wide: []f32,
    ids: []u32,
    eps: f32,
) !void {
    const which: Mixer = switch (layer.mixer) {
        .delta_net => |*mixer| .{ .delta_net = mixer },
        .attention => |*mixer| .{ .attention = mixer },
    };
    const mixer_given: bool = blocks.mixer != null; // the block's own recurrent run, or none
    const kit_given: bool = blocks.attention != null; // the session's shared attention run, or none
    const wants_mixer: bool = which == .delta_net; // which kind of scratch this block was built for
    const wants_kit: bool = which == .attention;
    // A block is handed exactly its own kind of scratch: the other kind's, both, or neither is a
    // caller's bug, and `run_mixer` unwraps the view its own arm names.
    if (mixer_given != wants_mixer or kit_given != wants_kit) return error.MixerNotBuilt;
    assert(@as(u64, wide.len) == s.hc_dim); // the whole wide residual, every stream
    assert(@as(u64, ids.len) == blocks.ffn_shape.used); // the id list holds the gate's own count
    assert(blocks.ffn.out.len == s.embd); // the gate's answer row is one token wide
    // a block's PLE weights and its scratch travel together, one without the other is a caller bug
    assert((layer.ple != null) == (ple_run != null));

    // The injection comes first, before the block reads the wide row for its first mix.
    if (ple_run) |run| try model_ple.inject(run, &layer.ple.?, wide, eps);

    try mix(b, s, &layer.hc_attn, wide, eps, true); // the mix the mixer reads
    const answer: []const f32 = try run_mixer(which, b, blocks, eps);
    assert(@as(u64, answer.len) == s.embd); // the row the combine adds is one token wide
    var combined: u64 = 0; // units: combines this layer ran
    // Each combine reads `wide` at the index it writes, so writing back over it is in place.
    try ops_hyper.combine(wide, wide, answer, b.inject, @intCast(s.streams));
    combined += 1;
    assert(@as(u64, b.attn_combined.len) == @as(u64, wide.len)); // the row is the whole residual
    @memcpy(b.attn_combined, wide); // the second combine writes over this row again

    try mix(b, s, &layer.hc_ffn, wide, eps, false);
    try model_ffn.step(blocks.ffn, blocks.ffn_shape, &layer.ffn, b.mixed, ids);
    try ops_hyper.combine(wide, wide, blocks.ffn.out, b.inject, @intCast(s.streams));
    combined += 1;
    assert(combined == 2); // both mixes and both combines ran, in that order
}

comptime {
    _ = &mix;
    _ = &step;
    _ = &shape;
}

// ---------------------------------------------------------------------------
// Fixtures: the smallest model with two streams, one recurrent mixer and one
// feed-forward network.
// ---------------------------------------------------------------------------

/// Test helper: the little-endian bytes of `values`, the `data` of an f32 tensor.
fn tensor_bytes(comptime values: []const f32) [values.len * 4]u8 {
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |value, index| {
        const first: u64 = index * 4;
        std.mem.writeInt(u32, bytes[first..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

/// Test helper: a `Tensor` of `dims` with f32 values over `bytes`, which the caller keeps alive.
fn tensor_of(
    name: []const u8,
    comptime dims: [4]u64,
    comptime depth: u8,
    bytes: []const u8,
) Tensor {
    var elements: u64 = 1;
    for (dims) |dimension| elements *= dimension;
    assert(@as(u64, bytes.len) == elements * 4); // the bytes hold the whole tensor
    return .{
        .info = .{
            .name = name,
            .dimensions = dims,
            .dimension_count = depth,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// Two streams of three values, a mixer of one value head of two, and four experts of two.
const small: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 3;
    d.hc = 2;
    d.hc_dim = 6;
    d.hc_lr = 3;
    d.conv_columns = 6;
    d.value_dim = 2;
    d.state_size = 2;
    d.time_step_rank = 1;
    d.conv_kernel = 4;
    d.expert_count = 4;
    d.ff_expert = 2;
    d.ff_shared = 1;
    break :blk d;
};

/// The config the FFN's shape prices: two of the four experts are kept.
fn config_used(comptime used: u32) model_config.Config {
    var c = std.mem.zeroes(model_config.Config);
    c.expert_count = 4;
    c.expert_used_count = used;
    c.expert_feed_forward_length = 2;
    c.expert_shared_feed_forward_length = 1;
    assert(used <= c.expert_count); // `TooManyExperts` stays out of the fixtures
    return c;
}

const keep_two: model_config.Config = config_used(2);

comptime {
    // `Binder.price_experts` prices `ff_expert` and `ff_shared` from these two config keys, so the
    // fixture's `Derived` and its config cannot state two different pairs of FFN widths.
    assert(keep_two.expert_feed_forward_length == small.ff_expert);
    assert(keep_two.expert_shared_feed_forward_length == small.ff_shared);
}

const layer_shape: Shape = shape(&small);
const mixer_shape: model_delta_net.Shape = model_delta_net.shape(&small);
const ffn_shape: model_ffn.Shape = model_ffn.shape(&keep_two, &small);

const norm_attn = [_]f32{ 1, 2, 3, 4, 5, 6 };
const down_attn = [_]f32{
    1, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0,
    0, 0, 0, 0, 1, 0,
};
const up_attn = [_]f32{
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    1, 1, 0,
    0, 1, 1,
    1, 0, 1,
};
const inject_attn = [_]f32{
    1, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 0, 0,
};
const norm_ffn = [_]f32{ 6, 5, 4, 3, 2, 1 };
const down_ffn = [_]f32{
    0, 0, 0, 0, 0, 2,
    0, 0, 0, 2, 0, 0,
    0, 2, 0, 0, 0, 0,
};
const up_ffn = [_]f32{
    0, 0, 2,
    2, 0, 0,
    0, 2, 0,
    1, 1, 1,
    2, 2, 0,
    0, 2, 2,
};
const inject_ffn = [_]f32{
    0, 0, 1, 0, 0, 0,
    0, 0, 0, 0, 0, 1,
};

const qkv = [_]f32{
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    1, 1, 0,
    0, 1, 1,
    1, 0, 1,
};
const gate = [_]f32{ 1, 0, 0, 0, 0, 1 };
const conv = [_]f32{
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    0, 0, 0, 1, 0, 0, 0, 1,
};
const dt_bias = [_]f32{1};
const alpha = [_]f32{ 1, 1, 1 };
const beta = [_]f32{ 1, 0, 0 };
const a = [_]f32{2};
const norm = [_]f32{ 1, 1 };
const out_proj = [_]f32{ 1, 0, 0, 1, 1, 1 };

const router = [_]f32{
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    4, 0, 0,
};
const gate_bias = [_]f32{ 1, 1, 1 };
const gate_exps = [_]f32{
    1, 0, 0, 0, 1, 0, // expert 0
    1, 1, 0, 0, 0, 1, // expert 1
    0, 1, 0, 0, 0, 1, // expert 2
    1, 0, 1, 1, 1, 1, // expert 3
};
const up_exps = [_]f32{
    0, 1, 0, 1, 0, 0, // expert 0
    0, 0, 1, 1, 1, 0, // expert 1
    1, 0, 0, 0, 0, 1, // expert 2
    1, 1, 1, 1, 0, 0, // expert 3
};
const down_exps = [_]f32{
    1, 0, 0, 1, 0, 0, // expert 0
    0, 1, 1, 0, 0, 0, // expert 1
    1, 1, 0, 0, 1, 0, // expert 2
    1, 0, 1, 1, 1, 0, // expert 3
};
const gate_shexp = [_]f32{ 1, 1, 1 };
const up_shexp = [_]f32{ 1, 0, 1 };
const down_shexp = [_]f32{ 1, 2, 3 };

const bytes_norm_attn = tensor_bytes(&norm_attn);
const bytes_down_attn = tensor_bytes(&down_attn);
const bytes_up_attn = tensor_bytes(&up_attn);
const bytes_inject_attn = tensor_bytes(&inject_attn);
const bytes_norm_ffn = tensor_bytes(&norm_ffn);
const bytes_down_ffn = tensor_bytes(&down_ffn);
const bytes_up_ffn = tensor_bytes(&up_ffn);
const bytes_inject_ffn = tensor_bytes(&inject_ffn);
const bytes_qkv = tensor_bytes(&qkv);
const bytes_gate = tensor_bytes(&gate);
const bytes_conv = tensor_bytes(&conv);
const bytes_dt_bias = tensor_bytes(&dt_bias);
const bytes_alpha = tensor_bytes(&alpha);
const bytes_beta = tensor_bytes(&beta);
const bytes_a = tensor_bytes(&a);
const bytes_norm = tensor_bytes(&norm);
const bytes_out_proj = tensor_bytes(&out_proj);
const bytes_router = tensor_bytes(&router);
const bytes_gb = tensor_bytes(&gate_bias);
const bytes_gate_exps = tensor_bytes(&gate_exps);
const bytes_up_exps = tensor_bytes(&up_exps);
const bytes_down_exps = tensor_bytes(&down_exps);
const bytes_gsh = tensor_bytes(&gate_shexp);
const bytes_up_shexp = tensor_bytes(&up_shexp);
const bytes_dsh = tensor_bytes(&down_shexp);

/// The two mixes, the mixer and the FFN of the small layer, and the wide residual it reads.
const Fixture = struct {
    attn: weights.Hc_mix = .{
        .norm = tensor_of("blk.0.hc_attn_norm.weight", .{ 6, 1, 1, 1 }, 2, &bytes_norm_attn),
        .down = tensor_of("blk.0.hc_attn_down.weight", .{ 6, 3, 1, 1 }, 2, &bytes_down_attn),
        .up = tensor_of("blk.0.hc_attn_up.weight", .{ 3, 6, 1, 1 }, 2, &bytes_up_attn),
        .inject = tensor_of("blk.0.hc_attn_inject.weight", .{ 6, 2, 1, 1 }, 2, &bytes_inject_attn),
    },
    ffn_mix: weights.Hc_mix = .{
        .norm = tensor_of("blk.0.hc_ffn_norm.weight", .{ 6, 1, 1, 1 }, 2, &bytes_norm_ffn),
        .down = tensor_of("blk.0.hc_ffn_down.weight", .{ 6, 3, 1, 1 }, 2, &bytes_down_ffn),
        .up = tensor_of("blk.0.hc_ffn_up.weight", .{ 3, 6, 1, 1 }, 2, &bytes_up_ffn),
        .inject = tensor_of("blk.0.hc_ffn_inject.weight", .{ 6, 2, 1, 1 }, 2, &bytes_inject_ffn),
    },
    mixer: weights.Delta_net = .{
        .qkv = tensor_of("blk.0.attn_qkv.weight", .{ 3, 6, 1, 1 }, 2, &bytes_qkv),
        .gate = tensor_of("blk.0.attn_gate.weight", .{ 3, 2, 1, 1 }, 2, &bytes_gate),
        .conv = tensor_of("blk.0.ssm_conv1d.weight", .{ 4, 6, 1, 1 }, 2, &bytes_conv),
        .dt_bias = tensor_of("blk.0.ssm_dt.bias", .{ 1, 1, 1, 1 }, 1, &bytes_dt_bias),
        .alpha = tensor_of("blk.0.ssm_alpha.weight", .{ 3, 1, 1, 1 }, 2, &bytes_alpha),
        .beta = tensor_of("blk.0.ssm_beta.weight", .{ 3, 1, 1, 1 }, 2, &bytes_beta),
        .a = tensor_of("blk.0.ssm_a", .{ 1, 1, 1, 1 }, 1, &bytes_a),
        .norm = tensor_of("blk.0.ssm_norm.weight", .{ 2, 1, 1, 1 }, 2, &bytes_norm),
        .out = tensor_of("blk.0.ssm_out.weight", .{ 2, 3, 1, 1 }, 2, &bytes_out_proj),
    },
    ffn: weights.Ffn = .{
        .router = tensor_of("blk.0.ffn_gate_inp.weight", .{ 3, 4, 1, 1 }, 2, &bytes_router),
        .gate_bias = tensor_of("blk.0.ffn_gate_inp_shexp.weight", .{ 3, 1, 1, 1 }, 2, &bytes_gb),
        .gate_exps = tensor_of("blk.0.ffn_gate_exps.weight", .{ 3, 2, 4, 1 }, 3, &bytes_gate_exps),
        .up_exps = tensor_of("blk.0.ffn_up_exps.weight", .{ 3, 2, 4, 1 }, 3, &bytes_up_exps),
        .down_exps = tensor_of("blk.0.ffn_down_exps.weight", .{ 2, 3, 4, 1 }, 3, &bytes_down_exps),
        .gate_shexp = tensor_of("blk.0.ffn_gate_shexp.weight", .{ 3, 1, 1, 1 }, 2, &bytes_gsh),
        .up_shexp = tensor_of("blk.0.ffn_up_shexp.weight", .{ 3, 1, 1, 1 }, 2, &bytes_up_shexp),
        .down_shexp = tensor_of("blk.0.ffn_down_shexp.weight", .{ 1, 3, 1, 1 }, 2, &bytes_dsh),
    },

    fn layer(self: *const Fixture) weights.Layer {
        return .{
            .index = 0,
            .kind = .delta_net,
            .hc_attn = self.attn,
            .hc_ffn = self.ffn_mix,
            .mixer = .{ .delta_net = self.mixer },
            .ffn = self.ffn,
            .ple = null,
        };
    }
};

/// The wide residual: stream 0 at its start, stream 1 after it, and no two values alike.
const wide_in = [_]f32{ 1, 3, 7, 2, 5, 11 };
const rms_epsilon: f32 = 1.0e-6;

/// Test helper: the layer, its run and the two blocks it runs, all over caller-owned memory.
const Run = struct {
    layer_memory: [layer_shape.total_elements]f32 = @splat(0.0),
    mixer_memory: [mixer_shape.total_elements]f32 = @splat(0.0),
    ffn_memory: [ffn_shape.total_elements]f32 = @splat(0.0),
    buffers: Buffers = undefined,
    mixer: model_delta_net.Buffers = undefined,
    ffn: model_ffn.Buffers = undefined,
    wide: [6]f32 = wide_in,
    ids: [2]u32 = .{ 9, 9 },

    fn arm(self: *Run) !Blocks {
        self.buffers = try Buffers.from_slice(&self.layer_memory, &layer_shape);
        self.mixer = try model_delta_net.Buffers.from_slice(&self.mixer_memory, &mixer_shape);
        self.ffn = try model_ffn.Buffers.from_slice(&self.ffn_memory, &ffn_shape);
        model_delta_net.zero_state(&self.mixer);
        return .{
            .mixer = &self.mixer,
            .mixer_shape = &mixer_shape,
            .ffn = &self.ffn,
            .ffn_shape = &ffn_shape,
        };
    }
};

/// Test helper: the values of one stage, in decimal, for reading into a fixture table.
fn show(label: []const u8, values: []const f32) void {
    std.debug.print("{s}", .{label});
    for (values) |value| std.debug.print(" {d}", .{value});
    std.debug.print("\n", .{});
}

const inject_extreme = [_]f32{
    1000,  0, 0, 0, 0, 0,
    -1000, 0, 0, 0, 0, 0,
};
const bytes_inj_ext = tensor_bytes(&inject_extreme);

test "the run's arm leaves the mixer with an empty state, whichever values its run held" {
    // A walk re-uses one mixer run for every block, so the state views are cleared before each
    // step; the rest of the run holds whatever the block before it wrote there.
    var r: Run = .{};
    @memset(&r.mixer_memory, 7.0);
    const blocks: Blocks = try r.arm();
    for (blocks.mixer.?.conv_state) |value| try expect(value == 0); // the convolution's history
    for (blocks.mixer.?.ssm_state) |value| try expect(value == 0); // and every state matrix
    try expect(blocks.mixer.?.qkv[0] == 7); // a view the zeroing skips still holds the run
}

test "the shape prices one layer: the wide row, the low rank, and one row of scratch" {
    try expectEqual(@as(u64, 3), layer_shape.embd); // one stream
    try expectEqual(@as(u64, 2), layer_shape.streams); // the hyper-connection count
    try expectEqual(@as(u64, 6), layer_shape.hc_dim); // the whole wide row
    try expectEqual(@as(u64, 3), layer_shape.hc_lr); // the low rank
    try expectEqual(@as(u64, 6), layer_shape.row_elements); // the wider of the two projections
    try expectEqual(@as(u64, 58), layer_shape.total_elements); // the thirteen buffers summed
}

test "one mix reads the whole wide row and answers a row of the mean and one weight per stream" {
    const f: Fixture = .{};
    const layer: weights.Layer = f.layer();
    var r: Run = .{};
    _ = try r.arm();
    try mix(&r.buffers, &layer_shape, &layer.hc_attn, &r.wide, rms_epsilon, false);
    // A norm of each stream on its own, then the down projection that reads it.
    const xn = [_]f32{ 0.22549379, 1.3529627, 4.7353697, 1.1313709, 3.5355341, 9.33381 };
    try expectEqualSlices(f32, &xn, r.buffers.xn);
    const low = [_]f32{ 0.22549379, 4.7353697, 3.5355341 };
    try expectEqualSlices(f32, &low, r.buffers.low);
    // silu of the low rank divided by the stream count, then the up projection of that.
    const act = [_]f32{ 0.05954805, 2.1648445, 1.5099908 };
    try expectEqualSlices(f32, &act, r.buffers.act);
    const gate_up = [_]f32{ 0.05954805, 2.1648445, 1.5099908, 2.2243927, 3.6748352, 1.5695388 };
    try expectEqualSlices(f32, &gate_up, r.buffers.gate);
    const mixed = [_]f32{ 0.5685365, 2.3308923, 5.8021564 };
    try expectEqualSlices(f32, &mixed, r.buffers.mixed);
    // One inject weight per stream, and the two streams get different ones.
    const inject = [_]f32{ 0.22549379, 1.1313709 };
    try expectEqualSlices(f32, &inject, r.buffers.inject);
    try expect(r.buffers.inject[0] != r.buffers.inject[1]); // not one weight for both streams
    try expectEqualSlices(f32, &wide_in, &r.wide); // a mix reads the residual and never writes it
}

test "the mix the mixer reads survives the second mix that overwrites the live views" {
    // A walk reads the first mix's four answers after the layer has run, so `step` copies them
    // aside before the second mix writes over `xn`, `gate`, `inject` and `mixed`. The two mixes
    // read different weight sets, so the saved row and the live one hold different numbers.
    const f: Fixture = .{};
    const layer: weights.Layer = f.layer();
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    try step(&r.buffers, &layer_shape, &layer, &blocks, null, &r.wide, &r.ids, rms_epsilon);
    // The four answers of a lone mix over `wide_in` with `hc_attn`'s weights, as the mix test above
    // reads them out of the live views: the saved views hold the same numbers here.
    const attn_xn = [_]f32{ 0.22549379, 1.3529627, 4.7353697, 1.1313709, 3.5355341, 9.33381 };
    try expectEqualSlices(f32, &attn_xn, r.buffers.attn_xn);
    const attn_gate = [_]f32{ 0.05954805, 2.1648445, 1.5099908, 2.2243927, 3.6748352, 1.5695388 };
    try expectEqualSlices(f32, &attn_gate, r.buffers.attn_gate);
    const attn_inject = [_]f32{ 0.22549379, 1.1313709 };
    try expectEqualSlices(f32, &attn_inject, r.buffers.attn_inject);
    const attn_mixed = [_]f32{ 0.5685365, 2.3308923, 5.8021564 };
    try expectEqualSlices(f32, &attn_mixed, r.buffers.attn_mixed);
    try expect(!std.mem.eql(f32, &attn_xn, r.buffers.xn)); // the second mix wrote over the live row
    try expect(!std.mem.eql(f32, &attn_mixed, r.buffers.mixed)); // and over the row the FFN read
    const combined = [_]f32{ 1.7512031, 3.9176044, 8.668807, 2.9071026, 6.108038, 13.015141 };
    try expectEqualSlices(f32, &combined, r.buffers.attn_combined); // not the row of the last line
}

test "one whole layer runs mix, mixer, combine, mix, feed forward, combine" {
    const f: Fixture = .{};
    const layer: weights.Layer = f.layer();
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    try step(&r.buffers, &layer_shape, &layer, &blocks, null, &r.wide, &r.ids, rms_epsilon);
    const after = [_]f32{
        127.77422, 210.84357, 262.5068,
        92.86468,  153.81563, 194.20943,
    };
    try expectEqualSlices(f32, &after, &r.wide);
    const route = [_]u32{ 3, 2 };
    try expectEqualSlices(u32, &route, &r.ids);
    try expect(r.wide[0] != wide_in[0] and r.wide[3] != wide_in[3]); // both streams moved
    const ffn_out = [_]f32{ 65.837234, 108.10274, 132.61064 };
    try expectEqualSlices(f32, &ffn_out, blocks.ffn.out); // the feed forward's own answer row
}

test "the feed forward routes the second mix's row, not the first mix's" {
    const f: Fixture = .{};
    const layer: weights.Layer = f.layer();
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    try mix(&r.buffers, &layer_shape, &layer.hc_attn, &r.wide, rms_epsilon, false);
    var first_ids: [2]u32 = .{ 9, 9 };
    try model_ffn.route(&r.ffn, &ffn_shape, &layer.ffn, r.buffers.mixed, &first_ids);
    const first = [_]u32{ 2, 1 };
    try expectEqualSlices(u32, &first, &first_ids);
    try step(&r.buffers, &layer_shape, &layer, &blocks, null, &r.wide, &r.ids, rms_epsilon);
    const second = [_]u32{ 3, 2 };
    try expectEqualSlices(u32, &second, &r.ids);
    try expect(!std.mem.eql(u32, &first, &r.ids)); // the FFN saw the row the second mix wrote
}

test "the combine weights each stream by its own inject value" {
    const f: Fixture = .{};
    var attn: weights.Hc_mix = f.attn;
    attn.inject =
        tensor_of("blk.0.hc_attn_inject.weight", .{ 6, 2, 1, 1 }, 2, &bytes_inj_ext);
    var r: Run = .{};
    _ = try r.arm();
    try mix(&r.buffers, &layer_shape, &attn, &r.wide, rms_epsilon, false);
    try model_delta_net.step(&r.mixer, &mixer_shape, &f.mixer, r.buffers.mixed, rms_epsilon);
    try ops_hyper.combine(&r.wide, &r.wide, r.mixer.out, r.buffers.inject, 2);
    // The two inject values are so far apart that the weights are exactly two and exactly zero.
    const doubled = [_]f32{
        wide_in[0] + 2.0 * r.mixer.out[0],
        wide_in[1] + 2.0 * r.mixer.out[1],
        wide_in[2] + 2.0 * r.mixer.out[2],
        wide_in[3], // the second stream keeps what it had
        wide_in[4],
        wide_in[5],
    };
    try expectEqualSlices(f32, &doubled, &r.wide);
    try expect(r.wide[3] == wide_in[3]); // a weight of zero adds nothing at all
}

/// The attention counts of the shared run the fixture below carves: one query head and one KV head
/// of four elements each, over the same embedding of three the layer fixture walks on.
const attention_small: weights.Derived = blk: {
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

const attention_shape: model_attention.Shape = model_attention.shape(&attention_small);

const a_q = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 2, 0, 0 };
const a_k = [_]f32{ 1, 1, -1, 1, 1, 0, 0, 1, 0, 1, 1, 1 };
const a_v = [_]f32{ 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1 };
const a_out = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1 };
const a_q_norm = [_]f32{ 1, 2, 3, 4 };
const a_k_norm = [_]f32{ 4, 3, 2, 1 };
const bytes_a_q = tensor_bytes(&a_q);
const bytes_a_k = tensor_bytes(&a_k);
const bytes_a_v = tensor_bytes(&a_v);
const bytes_a_out = tensor_bytes(&a_out);
const bytes_a_qn = tensor_bytes(&a_q_norm);
const bytes_a_kn = tensor_bytes(&a_k_norm);
const bytes_a_one = tensor_bytes(&[_]f32{0}); // the four indexer tensors `step` never reads

/// Test helper: the six projections and two head norms of a full-attention mixer, the four
/// indexer tensors being the zeroes no path of `model_attention.step` reads.
fn attention_mixer() weights.Attention {
    const proj: weights.Attention = .{
        .q = tensor_of("blk.3.attn_q.weight", .{ 3, 8, 1, 1 }, 2, &bytes_a_q),
        .k = tensor_of("blk.3.attn_k.weight", .{ 3, 4, 1, 1 }, 2, &bytes_a_k),
        .v = tensor_of("blk.3.attn_v.weight", .{ 3, 4, 1, 1 }, 2, &bytes_a_v),
        .out = tensor_of("blk.3.attn_output.weight", .{ 4, 3, 1, 1 }, 2, &bytes_a_out),
        .q_norm = tensor_of("blk.3.attn_q_norm.weight", .{ 4, 1, 1, 1 }, 1, &bytes_a_qn),
        .k_norm = tensor_of("blk.3.attn_k_norm.weight", .{ 4, 1, 1, 1 }, 1, &bytes_a_kn),
        .index_q = tensor_of("blk.3.wq_b.weight", .{ 1, 1, 1, 1 }, 1, &bytes_a_one),
        .index_k = tensor_of("blk.3.wk.weight", .{ 1, 1, 1, 1 }, 1, &bytes_a_one),
        .index_q_norm = tensor_of("blk.3.q_norm.weight", .{ 1, 1, 1, 1 }, 1, &bytes_a_one),
        .index_k_norm = tensor_of("blk.3.k_norm.weight", .{ 1, 1, 1, 1 }, 1, &bytes_a_one),
    };
    return proj;
}

/// The rope parameters of the fixture above: two of the four head elements turned, over a context
/// of 32 positions.
const attention_rope: ops_rope.Parameters = .{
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

/// The one mask value of the one-row cache the fixture carves: the row is visible.
const attention_mask: [1]f32 = .{0.0};
const attention_scale: f32 = 0.5; // `1 / sqrt(head_elements)`, for a head of four

/// Test helper: one attention block's worth of the session's shared attention run: the buffers, a
/// cache of one row, and the kit `Blocks.attention` points at for the whole step.
const Attention_run = struct {
    memory: [attention_shape.total_elements]f32 = @splat(0.0),
    cache_memory: [model_attention.cache_elements(&attention_shape, 1)]f32 = @splat(0.0),
    buffers: model_attention.Buffers = undefined,
    cache: model_attention.Cache = undefined,
    kit: Attention_kit = undefined,

    fn arm(self: *Attention_run) !void {
        self.buffers = try model_attention.Buffers.from_slice(&self.memory, &attention_shape);
        self.cache = try model_attention.Cache.from_slice(&self.cache_memory, &attention_shape, 1);
        self.kit = .{
            .buffers = &self.buffers,
            .shape = &attention_shape,
            .cache = &self.cache,
            .rope = attention_rope,
            .position = 0, // the first token of a sequence writes the cache's first row
            .mask = &attention_mask,
            .scale = attention_scale,
        };
        assert(self.buffers.out.len == 3); // one token, the width `step` asserts the answer at
        assert(self.kit.mask.len == 1 and self.kit.position == 0); // the one row the cache holds
    }
};

test "a full-attention block runs the shared mixer, and its answer reaches the combine" {
    // The block between the two mixes is a full-attention one: `run_mixer` hands the session's run,
    // cache, position, mask and scale to `model_attention.step`, and the row that step leaves in
    // the run's `out` view is the row the combine adds into the wide residual. Skipping the mixer
    // would add a row of zeroes and leave the cache empty.
    const f: Fixture = .{};
    var layer: weights.Layer = f.layer();
    layer.index = 3;
    layer.kind = .attention;
    layer.mixer = .{ .attention = attention_mixer() };
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    var run: Attention_run = .{};
    try run.arm();
    blocks.attention = &run.kit;
    blocks.mixer = null; // an attention block owns no recurrent run
    blocks.mixer_shape = null;
    assert(blocks.attention != null and blocks.mixer == null); // the kit is this block's only run
    assert(run.buffers.out.len == layer_shape.embd); // the answer row is one token wide
    assert(run.kit.cache == &run.cache); // the kit names the cache this block's mixer wrote
    assert(run.kit.shape == &attention_shape); // and the shape those buffers were carved for

    try step(&r.buffers, &layer_shape, &layer, &blocks, null, &r.wide, &r.ids, rms_epsilon);

    try std.testing.expectEqual(@as(u64, 1), run.cache.written); // the mixer wrote its cache row
    // The row the mixer appended to the cache, and the row its output projection left: the wide
    // residual below is the combine's answer over that second row.
    try expectEqualSlices(
        f32,
        &.{ 8.701586, 0.5685365, 2.3308923, 5.8021564 },
        run.cache.values,
    );
    try expectEqualSlices(f32, &.{ 8.686723, 0.5683696, 6.7235603 }, run.buffers.out);
    for (run.buffers.out) |value| try expect(value != 0); // and the answer row is not zeroes
    try expect(!std.mem.eql(f32, &wide_in, &r.wide)); // the combine added it to the residual
}

test "a block handed the scratch of the other kind, or both kinds, is refused" {
    // `run_mixer` unwraps the view its own arm names, so a block that was handed the other kind's
    // scratch, or both, is a caller's bug rather than a mix that runs on empty buffers. Each of the
    // two refusals leaves the wide residual exactly as it stood.
    const f: Fixture = .{};
    var run: Attention_run = .{};
    try run.arm();

    var attention_layer: weights.Layer = f.layer();
    attention_layer.index = 3;
    attention_layer.kind = .attention;
    attention_layer.mixer = .{ .attention = attention_mixer() };
    var both: Run = .{};
    var both_blocks: Blocks = try both.arm();
    both_blocks.attention = &run.kit; // the block's own mixer run AND the session's attention run
    try expectError(
        error.MixerNotBuilt,
        step(
            &both.buffers,
            &layer_shape,
            &attention_layer,
            &both_blocks,
            null,
            &both.wide,
            &both.ids,
            rms_epsilon,
        ),
    );
    assert(both_blocks.attention != null and both_blocks.mixer != null); // both kinds at once
    try expectEqualSlices(f32, &wide_in, &both.wide);
    try expectEqual(@as(u64, 0), run.cache.written); // the refused block wrote no cache row

    var recurrent: Run = .{};
    var recurrent_blocks: Blocks = try recurrent.arm();
    recurrent_blocks.attention = &run.kit; // a recurrent block handed an attention kit too
    assert(recurrent_blocks.attention != null and recurrent_blocks.mixer != null);
    try expectError(
        error.MixerNotBuilt,
        step(
            &recurrent.buffers,
            &layer_shape,
            &f.layer(),
            &recurrent_blocks,
            null,
            &recurrent.wide,
            &recurrent.ids,
            rms_epsilon,
        ),
    );
    try expectEqualSlices(f32, &wide_in, &recurrent.wide);
}

test "a full-attention block is refused, and the wide residual is left as it was" {
    const f: Fixture = .{};
    var layer: weights.Layer = f.layer();
    layer.index = 3;
    layer.kind = .attention;
    layer.mixer = .{ .attention = std.mem.zeroes(weights.Attention) };
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    try expectError(
        error.MixerNotBuilt,
        step(&r.buffers, &layer_shape, &layer, &blocks, null, &r.wide, &r.ids, rms_epsilon),
    );
    try expectEqualSlices(f32, &wide_in, &r.wide); // nothing was written
    try expectEqualSlices(u32, &[_]u32{ 9, 9 }, &r.ids); // and nothing was routed
}

test "a run that is not the length the shape prices is refused" {
    var short: [layer_shape.total_elements - 1]f32 = @splat(0.0);
    try expectError(error.BufferLengthMismatch, Buffers.from_slice(&short, &layer_shape));
    var long: [layer_shape.total_elements + 1]f32 = @splat(0.0);
    try expectError(error.BufferLengthMismatch, Buffers.from_slice(&long, &layer_shape));
    const empty: [0]f32 = @splat(0.0);
    try expectError(error.NoMemory, Buffers.from_slice(&empty, &layer_shape));
}

// --- a PLE block: the injection comes before the first mix -------------------------------------

/// The same small layer with a PLE stage: two heads of two embedding values each, and a convolution
/// of two taps. `ple_dim` and `ple_conv_kernel` are the counts `weights.Binder.derived` prices from
/// the config's PLE group and the `qwen4exp.ple.conv_kernel` key.
const ple_small: weights.Derived = blk: {
    var d: weights.Derived = small;
    d.ple_dim = 2;
    d.ple_conv_kernel = 2;
    break :blk d;
};

/// The config those counts come from: `head_count` is `(ngram_size - 1) * heads_per_ngram`, and the
/// one block index in `layers` is the block that injects, which is the kind of block this file can
/// run.
const ple_config: model_config.Config = blk: {
    var c: model_config.Config = std.mem.zeroes(model_config.Config);
    c.ple.ngram_size = 2;
    c.ple.heads_per_ngram = 2;
    c.ple.head_count = 2;
    c.ple.conv_kernel = 2;
    c.ple.layers = 0;
    break :blk c;
};

const ple_layer_shape: model_ple.Shape = model_ple.shape(&ple_small, &ple_config);

/// The embedding rows the block's token gathered: head first, two values each.
const ple_emb = [_]f32{ 1, 2, 3, 4 };

/// The key projection: one unit row per output, so the answer is the gathered values, first come
/// first served: `1, 2, 3, 4, 1, 2`.
const ple_key_values = [_]f32{
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
    1, 0, 0, 0,
    0, 1, 0, 0,
};

/// The value projection: the first three rows of the key above, so the answer is `1, 2, 3`.
const ple_value_values = [_]f32{
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
};

const ple_gamma_values: [6]f32 = @splat(1); // each norm scales by one and keeps the stream's values

const ple_conv_values: [12]f32 = @splat(1); // two taps of one for each of the six wide elements

const ple_key_bytes: [24 * 4]u8 = tensor_bytes(&ple_key_values);
const ple_value_bytes: [12 * 4]u8 = tensor_bytes(&ple_value_values);
const ple_gamma_bytes: [6 * 4]u8 = tensor_bytes(&ple_gamma_values);
const ple_conv_bytes: [12 * 4]u8 = tensor_bytes(&ple_conv_values);

/// The PLE mix of block 0, with the weights `weights.Binder.bind_ple_mix` reads and their dims:
/// each projection takes the four gathered values and gives the number of hyper-connection streams'
/// wide elements, or the embedding length.
const ple_mix: weights.Ple_mix = .{
    .key = tensor_of("blk.0.ple_key.weight", .{ 4, 6, 1, 1 }, 2, &ple_key_bytes),
    .value = tensor_of("blk.0.ple_value.weight", .{ 4, 3, 1, 1 }, 2, &ple_value_bytes),
    .norm_key = tensor_of("blk.0.ple_norm_key.weight", .{ 6, 1, 1, 1 }, 1, &ple_gamma_bytes),
    .norm_query = tensor_of("blk.0.ple_norm_query.weight", .{ 6, 1, 1, 1 }, 1, &ple_gamma_bytes),
    .norm_conv = tensor_of("blk.0.ple_norm_conv.weight", .{ 6, 1, 1, 1 }, 1, &ple_gamma_bytes),
    .conv = tensor_of("blk.0.ple_conv1d.weight", .{ 2, 6, 1, 1 }, 2, &ple_conv_bytes),
};

/// Test helper: a PLE run over the caller's buffer, its embedding rows already gathered.
fn ple_run_over(memory: []f32) !model_ple.Run {
    const run: model_ple.Run = .{
        .shape = ple_layer_shape,
        .buffers = try model_ple.Buffers.from_slice(memory, &ple_layer_shape),
    };
    @memcpy(run.buffers.emb, &ple_emb);
    return run;
}

test "a PLE block injects ahead of its first mix, and the sum walks the whole layer" {
    const f: Fixture = .{};
    var layer: weights.Layer = f.layer();
    layer.ple = ple_mix; // as `bind_layer` sets it for a block `config_rules.injects_ple` names
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    var memory: [ple_layer_shape.total_elements]f32 = @splat(0.0);
    var ple: model_ple.Run = try ple_run_over(&memory);

    try step(&r.buffers, &layer_shape, &layer, &blocks, &ple, &r.wide, &r.ids, rms_epsilon);

    // The sum reached the residual the layer walks on: every one of the values the same layer with
    // no PLE stage leaves is changed, and the routed ids are the gate's own.
    const without_ple = [_]f32{ 127.77422, 210.84357, 262.5068, 92.86468, 153.81563, 194.20943 };
    for (r.wide, without_ple) |now, was| try expect(now != was);

    // The order is the layer loop's: `build_ple` first, then the mix that reads the wide row. Doing
    // the injection by hand ahead of the five pieces answers the same residual, and a stage run in
    // place of the step's own would answer another one.
    const f2: Fixture = .{};
    const plain: weights.Layer = f2.layer();
    var r2: Run = .{};
    const blocks2: Blocks = try r2.arm();
    var memory2: [ple_layer_shape.total_elements]f32 = @splat(0.0);
    var ple2: model_ple.Run = try ple_run_over(&memory2);
    try model_ple.inject(&ple2, &ple_mix, &r2.wide, rms_epsilon);
    try mix(&r2.buffers, &layer_shape, &plain.hc_attn, &r2.wide, rms_epsilon, false);
    try model_delta_net.step(
        blocks2.mixer.?,
        blocks2.mixer_shape.?,
        &plain.mixer.delta_net,
        r2.buffers.mixed,
        rms_epsilon,
    );
    try ops_hyper.combine(
        &r2.wide,
        &r2.wide,
        blocks2.mixer.?.out,
        r2.buffers.inject,
        layer_shape.streams,
    );
    try mix(&r2.buffers, &layer_shape, &plain.hc_ffn, &r2.wide, rms_epsilon, false);
    try model_ffn.step(blocks2.ffn, blocks2.ffn_shape, &plain.ffn, r2.buffers.mixed, &r2.ids);
    try ops_hyper.combine(
        &r2.wide,
        &r2.wide,
        blocks2.ffn.out,
        r2.buffers.inject,
        layer_shape.streams,
    );
    try expectEqualSlices(f32, &r2.wide, &r.wide);
    try expectEqualSlices(u32, &r2.ids, &r.ids);
}

test "a refused block takes no PLE injection" {
    // A full-attention block carrying the PLE stage and its run: the refusal of the mixer this
    // build does not have answers before the assert that pairs the two, and before `inject`.
    // The all-ones bit pattern is a signaling NaN: any arithmetic over it answers a quiet NaN, so a
    // row or scratch buffer some stage wrote would not still hold these bits.
    const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
    const f: Fixture = .{};
    var layer: weights.Layer = f.layer();
    layer.index = 1; // the block the real model injects its PLE at
    layer.kind = .attention;
    layer.mixer = .{ .attention = std.mem.zeroes(weights.Attention) };
    layer.ple = ple_mix;
    var r: Run = .{};
    var blocks: Blocks = try r.arm();
    for (r.wide[0..]) |*slot| slot.* = unwritten;
    var memory: [ple_layer_shape.total_elements]f32 = @splat(0.0);
    var ple: model_ple.Run = try ple_run_over(&memory);
    @memset(ple.buffers.gated[0..], unwritten); // the first term `inject` writes
    @memset(ple.buffers.conv[0..], unwritten); // and the one the convolution answers

    try expectError(
        error.MixerNotBuilt,
        step(&r.buffers, &layer_shape, &layer, &blocks, &ple, &r.wide, &r.ids, rms_epsilon),
    );
    for (r.wide) |value| {
        try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value))); // the row is as it came
    }
    for (ple.buffers.gated, ple.buffers.conv) |first, second| {
        try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(first)));
        try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(second)));
    }
    try expectEqualSlices(u32, &[_]u32{ 9, 9 }, &r.ids); // and nothing was routed
}
