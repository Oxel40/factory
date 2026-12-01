//! One whole `qwen4exp` block of one token: the two hyper-connection mixes and the two combines
//! that carry a block's mixer and its FFN. Ported from `llama_model_qwen4exp::graph::graph` and
//! the `build_hc_mix` and `build_hc_combine` of `src/models/qwen4exp.cpp` that it calls between
//! `build_layer_attn_linear` and `build_layer_ffn`, in the order that graph runs them: mix the
//! streams to one row, run the mixer, add its answer back to the streams, mix again, run the FFN,
//! add its answer back. The mixer and the FFN are `model/delta_net.zig` and `model/ffn.zig`; the
//! four elementwise stages of a mix are `ops/hyper.zig`; every projection is `ops/matvec.zig`.
//!
//! The wide residual is the caller's: `streams` rows of `embd` values, stream `s` at
//! `s * embd`, which is the layout `model/forward.zig:init_wide_residual` writes and the layout
//! `build_hc_mix` reshapes to `(n_embd, hc, nt)`. Both combines write it in place, so what the
//! block ends with is what the next block starts with. PLE, which the reference injects at the top
//! of some blocks, is not here: `config_rules.zig:injects_ple` says where it belongs.

const std = @import("std");
const assert = std.debug.assert;

const quant_dequantize = @import("../quant/dequantize.zig");
const ops_hyper = @import("../ops/hyper.zig");
const ops_matvec = @import("../ops/matvec.zig");

const model_delta_net = @import("delta_net.zig");
const model_ffn = @import("ffn.zig");
const weights = @import("weights.zig");

const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;

/// The counts one block's mix scratch is carved for. Every field is an element count.
pub const Shape = struct {
    embd: u64, // one stream: `n_embd`
    streams: u64, // the hyper-connection streams: `hyper_connection_count`
    hc_dim: u64, // the whole wide residual: `streams * embd`
    low_rank: u64, // one mix's bottleneck: `hyper_connection_low_rank`
    /// The length of the run `Buffers.from_slice` carves.
    total_elements: u64,
};

/// A failed carve: the run does not hold exactly the parts the shape prices.
pub const Error = error{
    NoMemory,
    BufferLengthMismatch,
};

/// The scratch of one block's two mixes: views into the caller's one run, each part as wide as
/// `Shape` prices it, no two views overlapping. The two mixes re-use every part but their own
/// answer row, because a mix is finished before the next one starts.
pub const Buffers = struct {
    xn: []f32, // the grouped-RMSNormed streams, the operand of all three projections
    gamma: []f32, // `hc_*_norm.weight`, one row per stream
    down: []f32, // the down projection's answer, then its `silu` in place
    gate: []f32, // the up projection's answer, one gate value per stream element
    inject: []f32, // the injection projection's answer, one value per stream
    attn_stream: []f32, // the mix's answer row, what the mixer reads
    ffn_stream: []f32, // the second mix's answer row, what the FFN reads
    row: []f32, // scratch for one dequantized weight row, as wide as the widest mix row

    /// Carve these buffers out of `memory`, in the order the fields are declared. The result
    /// borrows `memory`, which the caller owns and keeps alive for as long as the views are read.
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
            .down = cursor.take(s.low_rank),
            .gate = cursor.take(s.hc_dim),
            .inject = cursor.take(s.streams),
            .attn_stream = cursor.take(s.embd),
            .ffn_stream = cursor.take(s.embd),
            .row = cursor.take(s.hc_dim),
        };
        assert(cursor.at == @as(u64, memory.len)); // postcondition: the carve used the whole run
        for ([_]u64{ @intCast(b.xn.len), @intCast(b.attn_stream.len) }) |len| {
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
    return .{ s.hc_dim, s.hc_dim, s.low_rank, s.hc_dim, s.streams, s.embd, s.embd, s.hc_dim };
}

/// A run of f32 values handed out in order, so `from_slice` cannot leave a gap or overlap two
/// views. `from_slice` accepts a run only at the exact length `parts_of` prices.
const Cursor = struct {
    memory: []f32,
    at: u64 = 0, // units: f32 elements handed out so far

    fn take(self: *Cursor, count: u64) []f32 {
        const view: []f32 = self.memory[self.at .. self.at + count];
        self.at += count;
        return view;
    }
};

/// The counts of `Shape` for the tensors `weights.Binder` priced. Each guard states a relation
/// between the counts `derived` established, so it is asserted rather than refused: no `Derived`
/// that function returns breaks one.
pub fn shape(derived: *const weights.Derived) Shape {
    const embd: u64 = derived.n_embd;
    const streams: u64 = derived.hc;
    const hc_dim: u64 = derived.hc_dim;
    assert(embd >= 1 and streams >= 1); // `dimension_range` priced both counts at one or more
    assert(hc_dim == embd * streams); // `derived` took the product, it cannot disagree
    var s: Shape = .{
        .embd = embd,
        .streams = streams,
        .hc_dim = hc_dim,
        .low_rank = derived.hc_lr,
        .total_elements = 0,
    };
    for (parts_of(&s)) |part| {
        s.total_elements += part;
        assert(s.total_elements >= part); // the running sum never wrapped
    }
    assert(s.total_elements > hc_dim); // the run is longer than any one of its parts
    return s;
}

/// One mix: the wide residual down to the one row the block's stage reads, and the injection that
/// its combine scales the answer by. `stream` comes back with `Shape.embd` values and `b.inject`
/// with one value per stream; both are the answer of `build_hc_mix`, in that function's order --
/// the normed streams, the low-rank `silu`, the gate, the gated mean over the streams, and the
/// injection, all three projections read off the same normed streams.
fn mix(
    b: *Buffers,
    s: *const Shape,
    w: *const weights.Hc_mix,
    wide: []const f32,
    epsilon: f32,
    stream: []f32,
) !void {
    assert(@as(u64, wide.len) == s.hc_dim); // precondition: the whole wide residual
    assert(@as(u64, stream.len) == s.embd); // and a row of one stream's width out
    const streams: u32 = @intCast(s.streams); // the count every `hyper.zig` op takes
    assert(w.norm.info.dimensions[0] == s.hc_dim and w.norm.info.dimensions[1] == 1);
    assert(w.down.info.dimensions[0] == s.hc_dim and w.down.info.dimensions[1] == s.low_rank);
    assert(w.up.info.dimensions[0] == s.low_rank and w.up.info.dimensions[1] == s.hc_dim);
    assert(w.inject.info.dimensions[0] == s.hc_dim and w.inject.info.dimensions[1] == s.streams);

    try quant_dequantize.dequantize_rows(w.norm, 0, b.gamma); // (1 + w) folded, one row per stream
    try ops_hyper.grouped_norm(b.xn, wide, b.gamma, epsilon, streams);
    try ops_matvec.matvec(b.down, w.down, 0, b.xn, b.row); // the bottleneck, `hc_lr` values
    try ops_hyper.low_rank_activation(b.down, b.down, streams); // in place: one value per index
    try ops_matvec.matvec(b.gate, w.up, 0, b.down, b.row); // one gate value per stream element
    try ops_hyper.gate_and_mean(stream, b.xn, b.gate, streams);
    try ops_matvec.matvec(b.inject, w.inject, 0, b.xn, b.row); // one value per stream
    assert(@as(u64, b.inject.len) == s.streams and @as(u64, stream.len) == s.embd);
}

/// The combine: the stage's answer added back to every stream, each stream scaled by its own
/// `2 * sigmoid(inject / streams)` -- `b.inject` as the mix left it. `wide` is both the residual
/// and the answer: the op reads and writes one element at a time, so no stream is read after it
/// was written.
fn combine(b: *Buffers, s: *const Shape, wide: []f32, answer: []const f32) !void {
    assert(@as(u64, wide.len) == s.hc_dim); // precondition: the whole wide residual
    assert(@as(u64, answer.len) == s.embd); // and one row of it per stream
    try ops_hyper.combine(wide, wide, answer, b.inject, @intCast(s.streams));
    assert(@as(u64, wide.len) == s.streams * s.embd); // postcondition: every stream was written
}

/// One block, one token. `layer` holds the block's tensors, `wide` its `Streams` streams of
/// `Shape.embd` values, and `ids` comes back with the `ffn_shape.used` experts its FFN kept. The
/// mixer's state views come back holding this token, which is what a one-token walk wants; the
/// caller zeroes them to start a sequence. `epsilon` is the config's
/// `layer_norm_rms_epsilon`, the value the reference graph hands the mix's grouped norm.
pub fn step(
    b: *Buffers,
    s: *const Shape,
    layer: *const weights.Layer,
    mixer: *model_delta_net.Buffers,
    mixer_shape: *const model_delta_net.Shape,
    ffn: *model_ffn.Buffers,
    ffn_shape: *const model_ffn.Shape,
    wide: []f32,
    ids: []u32,
    epsilon: f32,
) !void {
    assert(@as(u64, wide.len) == s.hc_dim); // precondition: the wide residual, all streams
    assert(@as(u64, ids.len) == ffn_shape.used); // and one id per expert the gating keeps
    assert(mixer_shape.embd == s.embd and ffn_shape.embd == s.embd); // one row per stream

    try mix(b, s, &layer.hc_attn, wide, epsilon, b.attn_stream);
    try model_delta_net.step(mixer, mixer_shape, &layer.mixer.delta_net, b.attn_stream, epsilon);
    try combine(b, s, wide, mixer.out);

    try mix(b, s, &layer.hc_ffn, wide, epsilon, b.ffn_stream);
    try model_ffn.step(ffn, ffn_shape, &layer.ffn, b.ffn_stream, ids);
    try combine(b, s, wide, ffn.out);
    assert(@as(u64, b.ffn_stream.len) == s.embd and @as(u64, b.attn_stream.len) == s.embd);
}

comptime {
    _ = &step; // anchored so an unbuilt caller cannot hide a compile error in this file
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A block over two streams of two values, with a bottleneck of one: the wide residual is four
/// values, and one row of it is what the mixer reads.
const small: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 2;
    d.hc = 2;
    d.hc_dim = 4;
    d.hc_lr = 1;
    break :blk d;
};

const small_shape: Shape = shape(&small);

test "a buffer that is not the whole carve is refused" {
    // The run the shape prices holds the eight views at the widths these counts give: 4, 4, 1, 4,
    // 2, 2, 2 and 4 values, 23 in all.
    var exact: [small_shape.total_elements]f32 = @splat(0);
    const carve: Buffers = try Buffers.from_slice(&exact, &small_shape);
    const widths: [part_count]u64 = .{
        carve.xn.len,
        carve.gamma.len,
        carve.down.len,
        carve.gate.len,
        carve.inject.len,
        carve.attn_stream.len,
        carve.ffn_stream.len,
        carve.row.len,
    };
    try expectEqualSlices(u64, &[_]u64{ 4, 4, 1, 4, 2, 2, 2, 4 }, &widths);
    try expectEqual(@as(u64, 23), small_shape.total_elements);

    // One value off each side of the run the shape prices, and the run that holds nothing at all.
    var short_run: [small_shape.total_elements - 1]f32 = @splat(0);
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&short_run, &small_shape));
    var long_run: [small_shape.total_elements + 1]f32 = @splat(0);
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(&long_run, &small_shape));
    var empty_run: [0]f32 = .{};
    try expectError(Error.NoMemory, Buffers.from_slice(&empty_run, &small_shape));
}
