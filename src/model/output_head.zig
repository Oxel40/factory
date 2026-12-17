//! The model's output head: the last hyper-connection mix and the projection to logits.
//!
//! Ported from `lm_head_mix` and `lm_head` of `engine/src/core/layer.cpp`: the mix is `gr_read`
//! with `nullptr` in its `w_inject` slot, which `engine/include/strata/kernels/gr.hpp` documents as
//! the FINAL mixer's -- no write-back to gate, and no combine follows it -- and `lm_head` then
//! multiplies `output.weight` by the mixed row with no separate norm in between, so the mix's own
//! norm is the output norm. `engine/src/split/src/model.cpp` binds the head group to exactly
//! `output_hc_norm.weight`, `output_hc_down.weight`, `output_hc_up.weight` and `output.weight`. The
//! three steps of the mix are the same `ops/hyper.zig` stages `model/layer.zig` runs between the
//! block's two combines, in the same order, over the wide residual the last block left.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");
const ops_hyper = @import("../ops/hyper.zig");
const ops_matvec = @import("../ops/matvec.zig");

const weights = @import("weights.zig");

const Tensor = gguf_model_files.Tensor;

/// The counts of the head's run, every one of them an element count. They are the layer's counts
/// -- one wide residual, one norm over it -- and the head keeps no value from a block.
pub const Shape = struct {
    embd: u64, // one stream of the wide residual: `embedding_length`
    streams: u64, // the hyper-connection streams: `hyper_connection_count`
    hc_dim: u64, // the whole wide row: the values the output norm reads
    hc_lr: u64, // the mix's low rank: `hyper_connection.low_rank`
    row_elements: u64, // the widest weight row the head multiplies, priced in f32 slots
    total_elements: u64, // the caller's buffer `Buffers.from_slice` carves
};

/// The counts for the tensors `weights.Binder.derived` priced and `weights.Model` bound the head's
/// three tensors at. Each guard states a relation `derived` established, so it is asserted and not
/// answered with an error.
pub fn shape(derived: *const weights.Derived) Shape {
    const embd: u64 = derived.n_embd;
    const streams: u64 = derived.hc;
    const hc_dim: u64 = derived.hc_dim;
    const hc_lr: u64 = derived.hc_lr;

    assert(hc_dim == embd * streams); // `derived` priced `hc_dim` as `hc` times `n_embd`
    assert(streams <= std.math.maxInt(u32)); // the mixing ops count streams in a u32
    const row_elements: u64 = @max(hc_dim, hc_lr); // every weight row of the head fits this scratch

    var s: Shape = .{
        .embd = embd,
        .streams = streams,
        .hc_dim = hc_dim,
        .hc_lr = hc_lr,
        .row_elements = row_elements,
        .total_elements = 0, // priced below, from the table `from_slice` carves by
    };
    var total: u64 = 0; // units: f32 elements of the caller's buffer
    for (parts_of(&s)) |part| {
        total += part; // 32 000 for the real model, nowhere near `maxInt(u64)`
        assert(total >= part); // the running sum never wrapped
    }
    s.total_elements = total;
    assert(total > row_elements); // the buffer is longer than any one of its views
    return s;
}

/// Why the head's caller cannot be answered.
pub const Error = error{
    /// `memory` holds no f32 values at all.
    NoMemory,

    /// `memory` is not exactly `Shape.total_elements` f32 values long.
    BufferLengthMismatch,
};

/// Every buffer the head writes, a view into one caller-owned run of f32 values.
pub const Buffers = struct {
    gamma: []f32, // `output_hc_norm.weight` dequantized, one value per wide element
    xn: []f32, // the wide residual after the output norm
    low: []f32, // the down projection of `xn`
    act: []f32, // `low` through `silu`, scaled by the stream count
    gate: []f32, // the up projection of `act`, one value per wide element
    mixed: []f32, // the gated mean: the row the output projection reads
    input_row: []f32, // scratch for one matvec's quantized input row, four bytes an element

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
            .gamma = cursor.take(s.hc_dim),
            .xn = cursor.take(s.hc_dim),
            .low = cursor.take(s.hc_lr),
            .act = cursor.take(s.hc_lr),
            .gate = cursor.take(s.hc_dim),
            .mixed = cursor.take(s.embd),
            .input_row = cursor.take(s.row_elements),
        };
        assert(cursor.at == memory.len); // Postcondition: the carve used the whole buffer
        assert(@as(u64, b.mixed.len) == s.embd); // the row the projection reads is one stream wide
        assert(@as(u64, b.xn.len) == s.hc_dim); // and the normed row is the whole wide residual
        assert(@as(u64, b.input_row.len) >= s.hc_dim); // the widest of the head's input rows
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
        s.embd,
        s.row_elements,
    };
}

/// The cursor `from_slice` hands the buffers out with; the pattern of `model/layer.zig`.
const Cursor = struct {
    memory: []f32,
    at: u64 = 0, // units: f32 elements handed out so far

    fn take(self: *Cursor, count: u64) []f32 {
        const view: []f32 = self.memory[self.at .. self.at + count];
        self.at += count;
        return view;
    }
};

/// The head's mix, `build_hc_mix` over the wide residual `wide` and nothing else: the norm, the
/// down projection, the low-rank activation, the up projection and the gated mean. `norm`, `down`
/// and `up` are `output_hc_norm.weight`, `output_hc_down.weight` and `output_hc_up.weight`, and
/// there is no inject projection -- `lm_head_mix` passes `nullptr` in `gr_read`'s `w_inject` slot,
/// which is why `Buffers` keeps no `inject` view and no combine follows. `eps` is the model's
/// `layer_norm_rms_epsilon`; the answer is `b.mixed`, `s.embd` values.
pub fn mix(
    b: *Buffers,
    s: *const Shape,
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    wide: []const f32,
    eps: f32,
) !void {
    assert(@as(u64, wide.len) == s.hc_dim); // the whole wide residual, every stream
    assert(norm.info.dimensions[0] == s.hc_dim); // one norm weight per wide element
    assert(norm.info.dimensions[1] == 1); // `output_hc_norm.weight` is one row
    assert(up.info.dimensions[0] == s.hc_lr); // the up projection reads the low-rank row
    assert(up.info.dimensions[1] == s.hc_dim); // and answers one gate per wide element
    // The scratch carries an input row of four bytes an element, priced in the f32 slots the run of
    // memory is carved from: the widest row of either projection fits it.
    assert(@as(u64, b.input_row.len) >= s.hc_dim and @as(u64, b.input_row.len) >= s.hc_lr);

    const streams: u32 = @intCast(s.streams); // the mixing ops count streams in a u32
    // The norm's weight is one row as wide as the whole residual, so it dequantizes in one go.
    try quant_dequantize.dequantize_rows(norm, 0, b.gamma);
    try ops_hyper.grouped_norm(b.xn, wide, b.gamma, eps, streams);

    try ops_matvec.matvec(b.low, down, 0, b.xn, std.mem.sliceAsBytes(b.input_row));
    try ops_hyper.low_rank_activation(b.act, b.low, streams);
    try ops_matvec.matvec(b.gate, up, 0, b.act, std.mem.sliceAsBytes(b.input_row));
    try ops_hyper.gate_and_mean(b.mixed, b.xn, b.gate, streams);

    assert(@as(u64, b.mixed.len) == s.embd); // Postcondition: the row is one stream of the residual
    assert(@as(u64, b.gate.len) == s.hc_dim); // Postcondition: one gate value per wide element
}

/// The output projection: `logits[i]` is the dot of row `i` of `output` -- `output.weight`, or
/// `token_embd.weight` when the checkpoint ties them -- with the head's row `row`. `scratch` holds
/// the quantized input row `ops/matvec.zig` writes, `project_scratch_elements` values of it.
/// Everything else the projection can refuse is `ops/matvec.zig`'s own answer.
pub fn project(logits: []f32, output: Tensor, row: []const f32, scratch: []u8) !void {
    assert(scratch.len >= project_scratch_elements(output) * 4); // four bytes per column of the row
    try ops_matvec.matvec(logits, output, 0, row, scratch);
    assert(@as(u64, logits.len) <= output.info.dimensions[1]); // Postcondition: one logit per row
}

/// f32 elements of the scratch `project` needs for `output`: four bytes an element covers the input
/// row of every tensor type this model's `output` can carry, each of which costs at most four bytes
/// per column. Units: f32 elements.
pub fn project_scratch_elements(output: Tensor) u64 {
    assert(output.info.dimensions[0] > 0); // a tensor of no columns prices no row
    return output.info.dimensions[0];
}

/// The `want` largest logits of `logits`, biggest first, in `ids` and `values`: `ids[i]` is the
/// index of the `i`-th largest and `values[i]` its value. Equal logits come out in index order, so
/// a caller comparing two lists of ids gets the same answer twice. The selection pass takes each
/// slot in turn, which is `want` scans of the row -- the vocabulary is 248,320 values and the CLI
/// asks for ten.
pub fn top_tokens(logits: []const f32, want: u64, ids: []u32, values: []f32) void {
    assert(ids.len == values.len); // one id per value
    assert(@as(u64, ids.len) <= want); // the caller asked for at least what it can hold
    assert(@as(u64, want) <= @as(u64, logits.len)); // and no more than the row holds
    var slot: u64 = 0; // units: ranks filled so far
    while (slot < @as(u64, ids.len)) : (slot += 1) {
        var best: u64 = 0; // the index of the largest value not yet taken
        var started = false; // whether `best` holds a free index yet
        var at: u64 = 0; // units: indices of `logits` scanned so far
        while (at < @as(u64, logits.len)) : (at += 1) {
            if (taken(ids, slot, at)) continue; // a rank already filled is not a candidate
            if (~started or logits[at] > logits[best]) { // strictly greater: an earlier index wins
                best = at;
                started = true;
            }
        }
        assert(started); // `ids.len <= logits.len`, so one index of the row is always free
        ids[slot] = @intCast(best);
        values[slot] = logits[best];
        assert(@as(u64, best) < @as(u64, logits.len)); // the winner is an index of the row
    }
    assert(@as(u64, ids.len) == values.len); // Postcondition: nothing was written past the lists
    var rank: u64 = 1; // units: ranks, each compared with the rank above it
    while (rank < @as(u64, ids.len)) : (rank += 1) {
        assert(values[rank - 1] >= values[rank]); // Postcondition: the slots come out biggest first
        assert(values[rank] == logits[ids[rank]]); // Postcondition: each value is its id's own
    }
}

/// Whether index `at` of `logits` was already taken by one of the first `slot` ranks.
fn taken(ids: []const u32, slot: u64, at: u64) bool {
    assert(slot <= @as(u64, ids.len)); // the ranks filled so far, and no more
    for (ids[0..slot]) |id| {
        if (@as(u64, id) == at) return true;
    }
    return false;
}

comptime {
    _ = &mix;
    _ = &project;
    _ = &top_tokens;
    _ = &shape;
}

/// Test helper: a `dimension_count`-D f32 tensor of `values`, the shape
/// `gguf/model_files.zig`'s `Tensor` holds, laid out with `ne0` varying fastest. `data` holds the
/// bytes and outlives the answer, which views it.
fn test_tensor(name: []const u8, dims: [2]u64, values: []const f32, data: []u8) Tensor {
    assert(@as(u64, data.len) >= @as(u64, values.len) * 4); // the bytes hold every value written
    assert(dims[0] * dims[1] == values.len); // the shape counts the values it holds
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, data[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    return .{
        .info = .{
            .name = name,
            .dimensions = .{ dims[0], dims[1], 1, 1 },
            .dimension_count = 2,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = data,
    };
}

/// The head shape of two streams of two values and a low rank of two: the smallest run whose four
/// projections each answer a different count.
const fixture_shape: Shape = .{
    .embd = 2,
    .streams = 2,
    .hc_dim = 4,
    .hc_lr = 2,
    .row_elements = 4,
    .total_elements = 4 + 4 + 2 + 2 + 4 + 2 + 4,
};

test "the head's mix runs the norm, the two projections and the gated mean" {
    // Two streams of two values. The norm weight is all ones; `down`'s two rows read the first and
    // the second element of each stream; `up` is all zeros, so every gate is zero and the gated
    // mean is the mean of the streams scaled by `sigmoid(0)`.
    var norm_data: [4 * 4]u8 = undefined;
    var down_data: [8 * 4]u8 = undefined;
    var up_data: [8 * 4]u8 = undefined;
    const norm: Tensor =
        test_tensor("output_hc_norm.weight", .{ 4, 1 }, &.{ 1, 1, 1, 1 }, &norm_data);
    const down: Tensor = test_tensor(
        "output_hc_down.weight",
        .{ 4, 2 },
        &.{ 1, 0, 0, 0, 0, 1, 0, 0 }, // row 0 reads element 0 of the wide row, row 1 element 1
        &down_data,
    );
    const up: Tensor = test_tensor(
        "output_hc_up.weight",
        .{ 2, 4 },
        &.{ 0, 0, 0, 0, 0, 0, 0, 0 }, // every gate is zero
        &up_data,
    );
    var memory: [fixture_shape.total_elements]f32 = @splat(0);
    var b: Buffers = try Buffers.from_slice(&memory, &fixture_shape);
    assert(@as(u64, b.mixed.len) == fixture_shape.embd); // the carve priced the row the mix writes

    const eps: f32 = 1.0e-6;
    try mix(&b, &fixture_shape, norm, down, up, &.{ 3, 5, 1, 7 }, eps);
    // Each stream is normed on its own: stream 0 holds 3 and 5, stream 1 holds 1 and 7.
    const scale0: f32 = 1.0 / @sqrt(17.0 + eps); // the mean square of 3 and 5 is 17
    const scale1: f32 = 1.0 / @sqrt(25.0 + eps); // and that of 1 and 7 is 25
    try std.testing.expectApproxEqAbs(@as(f32, 3) * scale0, b.xn[0], 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5) * scale0, b.xn[1], 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1) * scale1, b.xn[2], 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 7) * scale1, b.xn[3], 1.0e-6);
    for (b.gate) |value| try std.testing.expectEqual(@as(f32, 0), value);
    for (b.mixed, 0..) |value, at| { // sigmoid(0) is one half, and the mean divides by two streams
        const want: f32 = 0.25 * (b.xn[at] + b.xn[at + 2]);
        try std.testing.expectApproxEqAbs(want, value, 1.0e-6);
    }
}

test "the head's gate comes from the low-rank row, not from the wide row" {
    // `up`'s first row picks the first low-rank value and its other rows are zero, so only wide
    // element 0 is gated by a non-zero value: the gate row holds `act[0]` then nothing.
    var norm_data: [4 * 4]u8 = undefined;
    var down_data: [8 * 4]u8 = undefined;
    var up_data: [8 * 4]u8 = undefined;
    const norm: Tensor =
        test_tensor("output_hc_norm.weight", .{ 4, 1 }, &.{ 1, 1, 1, 1 }, &norm_data);
    const down: Tensor = test_tensor(
        "output_hc_down.weight",
        .{ 4, 2 },
        &.{ 1, 0, 0, 0, 0, 1, 0, 0 },
        &down_data,
    );
    const up: Tensor = test_tensor(
        "output_hc_up.weight",
        .{ 2, 4 },
        &.{ 1, 0, 0, 0, 0, 0, 0, 0 }, // row 0 reads low-rank element 0
        &up_data,
    );
    var memory: [fixture_shape.total_elements]f32 = @splat(0);
    var b: Buffers = try Buffers.from_slice(&memory, &fixture_shape);

    try mix(&b, &fixture_shape, norm, down, up, &.{ 3, 5, 1, 7 }, 1.0e-6);
    try std.testing.expectApproxEqAbs(b.act[0], b.gate[0], 1.0e-6); // the row it was projected from
    for (b.gate[1..]) |value| try std.testing.expectEqual(@as(f32, 0), value);
    // Wide element 0 is gated by a value above zero, so its `sigmoid` is above one half and its
    // mixed value is larger than the ungated mean of the streams; element 1 keeps that mean.
    try std.testing.expect(b.mixed[0] > 0.25 * (b.xn[0] + b.xn[2]));
    try std.testing.expectApproxEqAbs(0.25 * (b.xn[1] + b.xn[3]), b.mixed[1], 1.0e-6);
}

test "a down projection with fewer rows than the low-rank row is refused" {
    var norm_data: [4 * 4]u8 = undefined;
    var down_data: [4 * 4]u8 = undefined; // one row of four values, where two rows are asked for
    var up_data: [8 * 4]u8 = undefined;
    const norm: Tensor =
        test_tensor("output_hc_norm.weight", .{ 4, 1 }, &.{ 1, 1, 1, 1 }, &norm_data);
    const down: Tensor =
        test_tensor("output_hc_down.weight", .{ 4, 1 }, &.{ 1, 0, 0, 0 }, &down_data);
    const up: Tensor =
        test_tensor("output_hc_up.weight", .{ 2, 4 }, &.{ 1, 0, 0, 0, 0, 0, 0, 0 }, &up_data);
    var memory: [fixture_shape.total_elements]f32 = @splat(@bitCast(@as(u32, 0xFFFF_FFFF)));
    var b: Buffers = try Buffers.from_slice(&memory, &fixture_shape);
    for (b.mixed) |value| assert(std.math.isNan(value)); // the prefill below, no more than that
    try std.testing.expectError(
        error.RowOutOfRange,
        mix(&b, &fixture_shape, norm, down, up, &.{ 3, 5, 1, 7 }, 1.0e-6),
    );
    for (b.mixed) |value| assert(std.math.isNan(value)); // and the mixed row is still unwritten
}

test "the projection reads every row of the output tensor" {
    // Three vocabulary rows of two values, and a head row of 2 and 3: the logits are 4, 8, 11.
    var out_data: [6 * 4]u8 = undefined;
    const output: Tensor = test_tensor(
        "output.weight",
        .{ 2, 3 },
        &.{ 1, 1, 2, 2, 1, 3 },
        &out_data,
    );
    var scratch: [8]u8 = @splat(0); // the input row of an f32 tensor is its four-byte values
    var logits: [3]f32 = @splat(0);
    try project(&logits, output, &.{ 2, 3 }, std.mem.sliceAsBytes(&scratch));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 5, 10, 11 }, &logits);
    // A row of another width, and a logit list longer than the vocabulary, are matvec's refusals.
    try std.testing.expectError(
        error.VectorLengthMismatch,
        project(&logits, output, &.{ 2, 3, 4 }, std.mem.sliceAsBytes(&scratch)),
    );
    var too_many: [4]f32 = @splat(0);
    try std.testing.expectError(
        error.RowOutOfRange,
        project(&too_many, output, &.{ 2, 3 }, std.mem.sliceAsBytes(&scratch)),
    );
    try std.testing.expectEqual(@as(u64, 2), project_scratch_elements(output));
}

test "top_tokens answers the largest values in order, ties by the smaller index" {
    // The largest at each end, a tie in the middle, and the smallest in the middle of them all.
    const logits = [_]f32{ 9, 4, 7, 7, -2, 11 };
    var ids: [3]u32 = @splat(0xFFFF_FFFF);
    var values: [3]f32 = @splat(-1.0e30);
    top_tokens(&logits, 3, &ids, &values);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 5, 0, 2 }, &ids); // 11, 9, then the first 7
    try std.testing.expectEqualSlices(f32, &[_]f32{ 11, 9, 7 }, &values);
}

test "top_tokens over the same row reversed never reports a smaller value first" {
    // A scan that kept the first index whose value was the largest would answer index 0 here.
    const logits = [_]f32{ 1, 2, 3, 4, 5 };
    var ids: [5]u32 = @splat(0);
    var values: [5]f32 = @splat(0);
    top_tokens(&logits, 5, &ids, &values);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 4, 3, 2, 1, 0 }, &ids);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 5, 4, 3, 2, 1 }, &values);

    // `want` of zero asks for nothing, and a list shorter than `want` is filled entirely.
    var none: [0]u32 = .{};
    var no_values: [0]f32 = .{};
    top_tokens(&logits, 0, &none, &no_values);
    var one_id: [1]u32 = @splat(0);
    var one_value: [1]f32 = @splat(0);
    top_tokens(&logits, 4, &one_id, &one_value);
    try std.testing.expectEqual(@as(u32, 4), one_id[0]);
}

test "the head's shape and its carve price one layout" {
    const derived: weights.Derived = .{
        .n_embd = 2,
        .hc = 2,
        .hc_dim = 4,
        .hc_lr = 2,
        .key_len = 0,
        .value_len = 0,
        .attn_q_columns = 0,
        .attn_kv_columns = 0,
        .attn_v_columns = 0,
        .attn_out_rows = 0,
        .index_key_len = 0,
        .indexer_heads = 0,
        .index_q_columns = 0,
        .conv_columns = 0,
        .value_dim = 0,
        .state_size = 0,
        .time_step_rank = 0,
        .conv_kernel = 0,
        .expert_count = 0,
        .ff_expert = 0,
        .ff_shared = 0,
        .ple_dim = 0,
        .ple_conv_kernel = 0,
        .ple_rows_min = 0,
    };
    const s: Shape = shape(&derived);
    try std.testing.expectEqual(fixture_shape.total_elements, s.total_elements);
    try std.testing.expectEqual(@as(u64, 4), s.row_elements); // the wider of the row widths

    var memory: [fixture_shape.total_elements]f32 = @splat(0);
    try std.testing.expectError(error.NoMemory, Buffers.from_slice(&[_]f32{}, &s));
    var short: [4]f32 = @splat(0);
    try std.testing.expectError(error.BufferLengthMismatch, Buffers.from_slice(&short, &s));
    const b: Buffers = try Buffers.from_slice(&memory, &s);
    try std.testing.expectEqual(@as(u64, 2), @as(u64, b.mixed.len));
    try std.testing.expectEqual(@as(u64, 4), @as(u64, b.gate.len));
}

/// Test helper: `Buffers.from_slice` over a run of `Shape.total_elements` values, allocated by the
/// caller, so `std.testing.checkAllAllocationFailures` can fail the one allocation in turn. The
/// buffer is freed on every way out, so a leak shows as the checker's leak count.
fn run_with_allocator(allocator: std.mem.Allocator, s: *const Shape) !void {
    const memory: []f32 = try allocator.alloc(f32, s.total_elements);
    errdefer allocator.free(memory);
    const b: Buffers = try Buffers.from_slice(memory, s);
    assert(@as(u64, b.gamma.len) == s.hc_dim); // the carve priced a non-empty run
    allocator.free(memory);
}

test "every allocation of a head run failing is reported, and none of them leaks" {
    const derived: weights.Derived = .{
        .n_embd = 4,
        .hc = 4,
        .hc_dim = 16,
        .hc_lr = 8,
        .key_len = 0,
        .value_len = 0,
        .attn_q_columns = 0,
        .attn_kv_columns = 0,
        .attn_v_columns = 0,
        .attn_out_rows = 0,
        .index_key_len = 0,
        .indexer_heads = 0,
        .index_q_columns = 0,
        .conv_columns = 0,
        .value_dim = 0,
        .state_size = 0,
        .time_step_rank = 0,
        .conv_kernel = 0,
        .expert_count = 0,
        .ff_expert = 0,
        .ff_shared = 0,
        .ple_dim = 0,
        .ple_conv_kernel = 0,
        .ple_rows_min = 0,
    };
    const s: Shape = shape(&derived);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run_with_allocator, .{&s});
}
