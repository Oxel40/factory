//! One PLE stage over a synthetic table: the rows one token gathers, the order they are gathered
/// in, the two projections of them, the three grouped norms, the score and gate of each stream, the
/// convolution's newest tap and its `silu`, and the pair added to the wide residual.
///
/// The fixtures hold f32 tensors of hand-chosen values, so an expected value is either an exact
/// binary number the fixture arranges (a mean square of four, a gate of one half) or a pair of
/// bounds around the one number the fixture cannot make exact.
const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const model_config = @import("config.zig");
const model_ple = @import("ple.zig");
const model_weights = @import("weights.zig");
const ops_conv1d = @import("../ops/conv1d.zig");

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;

const Tensor = gguf_model_files.Tensor;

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
    comptime name: []const u8,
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

// --- the fixture ------------------------------------------------------------------------------

/// Two streams of two values each: `hc` is 2, `n_embd` is 4, `hc_dim` is 8, and a gathered row is
/// two values, so two heads gather exactly the width the two projections read.
const derived: model_weights.Derived = blk: {
    var d: model_weights.Derived = std.mem.zeroes(model_weights.Derived);
    d.n_embd = 4;
    d.hc = 2;
    d.hc_dim = 8;
    d.hc_lr = 2;
    d.ple_dim = 2;
    d.ple_conv_kernel = 3;
    break :blk d;
};

/// The hash the row lookup runs: a window of two ids, two heads of one n-gram order, and the two
/// small moduli and offsets below. The window slot this token has no predecessor for reads `eos`.
const ple_config: model_config.Config = blk: {
    var c: model_config.Config = std.mem.zeroes(model_config.Config);
    c.ple.ngram_size = 2;
    c.ple.heads_per_ngram = 2;
    c.ple.head_count = 2; // `(ngram_size - 1) * heads_per_ngram`, as `config_rules` derives it
    c.ple.conv_kernel = 3;
    c.ple.eos_token_id = 100;
    c.ple.embedding_length_per_layer_input = 2;
    c.ple.layers = 0;
    c.ple.layer_multipliers[0] = 3;
    c.ple.layer_multipliers[1] = 5;
    c.ple.head_offsets[1] = 20;
    c.ple.head_vocab_sizes[0] = 7;
    c.ple.head_vocab_sizes[1] = 11;
    break :blk c;
};

/// The token whose rows are looked up, and the two rows the fixture's hash answers for it:
/// `(7 *% 3) ^ (100 *% 5)` is `21 ^ 500`, which is 481, so head 0 takes `481 % 7 + 0`, which is 5,
/// and head 1 takes `481 % 11 + 20`, which is 28.
const token: u64 = 7;
const want_rows = [_]u32{ 5, 28 };

/// The same table hashed through a window of three ids: one head per n-gram order, so the walk's
/// second predecessor enters the hash at the sequence's third token. `eos_token_id` stands for
/// every slot the sequence does not reach, and for every slot behind an EOS.
const walk_config: model_config.Config = blk: {
    var c: model_config.Config = std.mem.zeroes(model_config.Config);
    c.ple.ngram_size = 3;
    c.ple.heads_per_ngram = 1;
    c.ple.head_count = 2; // `(ngram_size - 1) * heads_per_ngram`, as `config_rules` derives it
    c.ple.conv_kernel = 3;
    c.ple.eos_token_id = 100;
    c.ple.embedding_length_per_layer_input = 2;
    c.ple.layers = 0;
    c.ple.layer_multipliers[0] = 3;
    c.ple.layer_multipliers[1] = 5;
    c.ple.layer_multipliers[2] = 7;
    c.ple.head_offsets[1] = 20;
    c.ple.head_vocab_sizes[0] = 7;
    c.ple.head_vocab_sizes[1] = 11;
    break :blk c;
};

/// One sequence walked six tokens long, and the rows the reference's hash answers at each position:
/// the order-2 head first, then the order-3 head. Past the third token the window holds the two
/// tokens before it and nothing older.
const walked_tokens = [_]u32{ 7, 11, 13, 101, 103, 107 };
const walked_rows = [_][2]u32{
    .{ 5, 23 }, // (7 *% 3) ^ (100 *% 5) ^ (100 *% 7)
    .{ 2, 29 }, // (11 *% 3) ^ (7 *% 5), and the third slot still reads the EOS id
    .{ 2, 20 }, // the window is full: 13, 11, 7
    .{ 2, 25 },
    .{ 1, 28 },
    .{ 1, 20 }, // 107, 103, 101: the tokens before the sequence's first three are gone
};

/// The table: 30 rows of two values. Only the two rows the lookup names hold a value, so a gather
/// that reads the row above or below the one it is told reads zeros instead.
const table_bytes: [30 * 2 * 4]u8 = tensor_bytes(&[_]f32{
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // rows 0 .. 4
    1, 2, // row 5
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // rows 6 .. 16
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // rows 17 .. 27
    4, 8, // row 28
    0, 0, // row 29
});

/// The gathered embedding those two rows come to, head first: `gather` puts row `rows[head]` at
/// element `head * 2`, which is the order `ggml_get_rows` of build_inp_ple lays out.
const want_emb = [_]f32{ 1, 2, 4, 8 };

/// The table above as the `Tensor` a walk hands the gather: 30 rows of two f32 values.
const table_fixture: Tensor =
    tensor_of("per_layer_token_embd.weight", .{ 2, 30, 1, 1 }, 2, &table_bytes);

/// The key projection: rows 0 to 3 for stream 0 and rows 4 to 7 for stream 1, each row scaling one
/// gathered element so the answer over `want_emb` is two for the first two and two for the last two
/// as well. Every row is one-hundredth of the element it reads, which the fixture chose so the mean
/// square of a key stream is exactly four.
const key_bytes: [8 * 4 * 4]u8 = tensor_bytes(&[_]f32{
    2, 0, 0,   0,
    0, 1, 0,   0,
    0, 0, 0.5, 0,
    0, 0, 0,   0.25,
    2, 0, 0,   0,
    0, 1, 0,   0,
    0, 0, 0.5, 0,
    0, 0, 0,   0.25,
});

/// The value projection: four rows, one per value of the answer, and the identity scaled so the
/// answer is `2 * emb[0]`, `2 * emb[1]`, `1 * emb[2]`, `1 * emb[3]`.
const value_bytes: [4 * 4 * 4]u8 = tensor_bytes(&[_]f32{
    2, 0, 0, 0,
    0, 2, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
});

/// The three norm weights, all different. The key weight is two across every element, so a stage
/// that loaded the query weight in its place answers a score of one half instead of one; the query
/// weight is one, so its norm leaves the stream at one half; the conv weight is zero across stream
/// 0, which is what makes that stream's convolution answer exactly zero and its residual exactly
/// predictable.
const gamma_key_bytes: [8 * 4]u8 = tensor_bytes(&[_]f32{ 2, 2, 2, 2, 2, 2, 2, 2 });
const gamma_ones: [8 * 4]u8 = tensor_bytes(&[_]f32{ 1, 1, 1, 1, 1, 1, 1, 1 });
const gamma_conv_bytes: [8 * 4]u8 = tensor_bytes(&[_]f32{
    0, 0, 0, 0, // stream 0: no conv at all
    1, 1, 1, 1, // stream 1: the conv as it is
});

/// The convolution weight: three taps per wide element. The newest tap is one, the middle tap minus
/// sixty-four and the oldest a thousand, so an answer near the newest tap's product says the other
/// two taps were left out of the sum.
const conv_bytes: [8 * 3 * 4]u8 = tensor_bytes(&[_]f32{
    1000, -64, 1, 1000, -64, 1, 1000, -64, 1, 1000, -64, 1, // stream 0's channels
    1000, -64, 1, 1000, -64, 1, 1000, -64, 1, 1000, -64, 1, // stream 1's channels
});

/// The PLE mix of one block, as `weights.Binder` binds it: the two projections over the gathered
/// width, one weight per wide element for each norm, and one row of taps per wide element.
const mix: model_weights.Ple_mix = .{
    .key = tensor_of("ple_key.weight", .{ 4, 8, 1, 1 }, 2, &key_bytes),
    .value = tensor_of("ple_value.weight", .{ 4, 4, 1, 1 }, 2, &value_bytes),
    .norm_key = tensor_of("ple_norm_key.weight", .{ 8, 1, 1, 1 }, 1, &gamma_key_bytes),
    .norm_query = tensor_of("ple_norm_query.weight", .{ 8, 1, 1, 1 }, 1, &gamma_ones),
    .norm_conv = tensor_of("ple_norm_conv.weight", .{ 8, 1, 1, 1 }, 1, &gamma_conv_bytes),
    .conv = tensor_of("ple_conv1d.weight", .{ 3, 8, 1, 1 }, 2, &conv_bytes),
};

/// The wide residual before the injection: stream 0 reads `[2, 2, -2, -2]` and stream 1
/// `[2, 2, 2, 2]`, each with a mean square of exactly four.
const wide_before = [_]f32{ 2, 2, -2, -2, 2, 2, 2, 2 };

/// The same eight wide elements at minus sixteen: the gated term and the convolution each come to
/// well under one, and the two associations of the injection's last add answer different bits here.
const wide_far = [_]f32{ -16, -16, -16, -16, -16, -16, -16, -16 };

/// One epsilon for all three norms, chosen so that a mean square of four normalizes by a quarter:
/// `sqrt(4 + 12)` is `sqrt(16)`, which is four.
const eps: f32 = 12;

/// The stage's counts, and a run carved from the caller's buffer.
const ple_shape: model_ple.Shape = model_ple.shape(&derived, &ple_config);

/// Test helper: a run over the caller's buffer, carved by `Buffers.from_slice`.
fn make_run(memory: []f32) !model_ple.Run {
    return .{
        .shape = ple_shape,
        .buffers = try model_ple.Buffers.from_slice(memory, &ple_shape),
    };
}

// --- the tests --------------------------------------------------------------------------------

test "one token with nothing before it reads the EOS window and one row per head" {
    var rows: [ple_config.ple.head_count]u32 = undefined;
    var history: model_ple.History = .{}; // nothing stepped: the window this token hashes is empty
    try model_ple.row_indices(&ple_config, token, &history, &rows);
    // `(7 *% 3) ^ (100 *% 5)`, reduced into each head's own range.
    try expectEqualSlices(u32, &want_rows, &rows);
}

test "a token past the reference's int32 row list is refused, and its last row is not" {
    var rows: [ple_config.ple.head_count]u32 = undefined;
    var history: model_ple.History = .{};
    const last_u32: u64 = std.math.maxInt(u32); // the highest id the reference's list holds
    try model_ple.row_indices(&ple_config, last_u32, &history, &rows);
    const past_u32: u64 = 4_294_967_296; // one past it
    const refused = model_ple.row_indices(&ple_config, past_u32, &history, &rows);
    try expectError(error.TokenOutOfRange, refused);
}

test "an appended token is a predecessor of the next one, oldest first" {
    var history: model_ple.History = .{};
    try expectEqual(@as(u64, 0), history.window().len); // a sequence that has stepped nothing
    history.push(7);
    try expectEqualSlices(u32, &[_]u32{7}, history.window());
    history.push(11);
    try expectEqualSlices(u32, &[_]u32{ 7, 11 }, history.window()); // walked order, newest last
    try expectEqual(@as(u64, 2), history.written);
    try expect(history.window().len < history.ids.len); // the ring has room left
}

test "a full ring drops the oldest token from every later window" {
    var history: model_ple.History = .{};
    const slots: u64 = history.ids.len; // the widest window any n-gram addresses
    for (0..slots) |stepped| history.push(@intCast(1 + stepped)); // tokens 1 to `slots`
    try expectEqual(slots, history.written); // exactly full, and one token past it stays that wide
    history.push(8);
    try expectEqual(slots, history.written);
    try expectEqual(@as(u32, 2), history.window()[0]); // token 1 left every later n-gram
    try expectEqual(@as(u32, 8), history.window()[slots - 1]); // newest is the token just stepped
    history.push(9);
    try expectEqual(@as(u32, 3), history.window()[0]); // and 2 followed it one token later
}

test "reset starts a sequence whose window holds nothing of the one before it" {
    var history: model_ple.History = .{};
    history.push(7);
    history.push(11);
    history.reset(); // the ids stay in the ring, unread
    try expectEqual(@as(u64, 0), history.window().len);
    try expectEqual(@as(u32, 7), history.ids[0]);
    history.push(13);
    try expectEqualSlices(u32, &[_]u32{13}, history.window()); // hashed with nothing in front of it
}

test "the n-gram rows of a walked sequence, at positions 0, 1, 2 and 5" {
    var history: model_ple.History = .{};
    var rows: [2]u32 = undefined;
    for (walked_tokens, 0..) |stepped, position| {
        try model_ple.row_indices(&walk_config, stepped, &history, &rows);
        try expectEqualSlices(u32, &walked_rows[position], &rows); // the window steps with the walk
    }
    // The same token hashed after a reset answers its first-position pair again, not the pair the
    // walk had reached: a reset window holds neither the tokens before it nor the ones behind it.
    history.reset();
    try model_ple.row_indices(&walk_config, walked_tokens[0], &history, &rows);
    try expectEqualSlices(u32, &walked_rows[0], &rows);
    try expect(!std.mem.eql(u32, &walked_rows[5], &rows));
}

test "an EOS predecessor cuts the window behind it, and the token's own EOS does not" {
    var history: model_ple.History = .{};
    var rows: [2]u32 = undefined;

    // The token itself is the EOS id: its own slot keeps it and its two predecessors stay in the
    // hash, so this is not the pair a window of nothing answers.
    history.push(11);
    history.push(13);
    try model_ple.row_indices(&walk_config, walk_config.ple.eos_token_id, &history, &rows);
    try expectEqualSlices(u32, &[_]u32{ 1, 22 }, &rows);

    // The newest predecessor is the EOS id: the older slot reads the EOS id too, which is the pair
    // the very first token of a sequence answers.
    history.reset();
    history.push(13);
    history.push(100);
    try model_ple.row_indices(&walk_config, 7, &history, &rows);
    try expectEqualSlices(u32, &walked_rows[0], &rows);

    // The older predecessor is the EOS id and the newest is a real token: only the older slot cuts.
    history.reset();
    history.push(100);
    history.push(13);
    try model_ple.row_indices(&walk_config, 7, &history, &rows);
    try expectEqualSlices(u32, &[_]u32{ 0, 27 }, &rows);
}

test "the gather puts each head's row at its own stride, and a row off the table is refused" {
    var emb: [4]f32 = undefined;
    try model_ple.gather(table_fixture, &want_rows, &emb);
    try expectEqualSlices(f32, &want_emb, &emb);

    // One row past the 30 the tensor holds, and the row index one below it: the guard is on the run
    // of bytes the table came with, not on a count of rows.
    var past: [4]f32 = undefined;
    const out_of_range = [_]u32{ 5, 30 };
    try expectError(error.RowOutOfRange, model_ple.gather(table_fixture, &out_of_range, &past));
    const last_row = [_]u32{ 5, 28 }; // the same rows, and the run ends at the last byte
    try model_ple.gather(table_fixture, &last_row, &past);
    try expectEqualSlices(f32, &want_emb, &past);
}

test "the buffer carve answers a mismatched length, and no length at all for an empty run" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    const run: model_ple.Run = try make_run(&memory);
    try expectEqual(ple_shape.gathered, @as(u64, run.buffers.emb.len)); // one row per head
    try expectEqual(ple_shape.streams, @as(u64, run.buffers.gate.len)); // one gate per stream
    try expectEqual(ple_shape.hc_dim, @as(u64, run.buffers.gated.len)); // and one value per element

    const short: []f32 = memory[0 .. memory.len - 1];
    try expectError(error.BufferLengthMismatch, model_ple.Buffers.from_slice(short, &ple_shape));
    try expectError(error.NoMemory, model_ple.Buffers.from_slice(&.{}, &ple_shape));
}

test "the shape prices one PLE stage: its parts, the gather and the row scratch" {
    // The fixture's counts: two heads of two embedding values, three taps for each of the eight
    // wide elements, and a projection input row as wide as the whole gather.
    try expectEqual(@as(u64, 4), ple_shape.gathered); // head_width 2 times heads 2
    try expectEqual(@as(u64, 24), ple_shape.kernel_elements); // hc_dim 8 times taps 3
    try expectEqual(@as(u64, 4), ple_shape.row_elements); // both projections read the gather
    try expect(ple_shape.row_elements >= ple_shape.embd); // one row covers one stream's row
    // The 15 views `Buffers` declares, in `parts_of`'s order: 4 gathered; key, query, normed_key,
    // normed, gated, conv, gamma and out at hc_dim 8 each; value at embd 4; conv_state at the 8
    // elements times 2 taps-less-one times 2 of dilation; the kernel at 24; two values per stream;
    // and one projection row.
    try expectEqual(@as(u64, 136), ple_shape.total_elements);
    try expectEqual(@as(u64, 2), ple_shape.dilation); // the config's `ple_ngram_size`
    try expectEqual(@as(u64, 32), ple_shape.conv_state_elements); // 8 elements, 4 columns each

    var memory: [ple_shape.total_elements]f32 = undefined;
    const run: model_ple.Run = try make_run(&memory);
    try expectEqual( // one gathered row per head the config declares
        @as(u64, ple_shape.heads * ple_shape.head_width),
        @as(u64, run.buffers.emb.len),
    );
    try expectEqual(@as(u64, ple_shape.kernel_elements), @as(u64, run.buffers.kernel.len));
    try expectEqual(@as(u64, ple_shape.conv_state_elements), @as(u64, run.buffers.conv_state.len));
    for (run.buffers.conv_state) |column| {
        try expectEqual(@as(f32, 0), column); // `memory` was undefined: this is the clear
    }
    try expectEqual(@as(u64, ple_shape.row_elements), @as(u64, run.buffers.input_row.len));

    // The same widths over a window of three ids and the same two heads: the ring grows to 6
    // columns per element and nothing else does, so the dilation is the n-gram size and not the
    // head count, which this config also leaves at 2.
    const walked_stage: model_ple.Shape = model_ple.shape(&derived, &walk_config);
    try expectEqual(@as(u64, 3), walked_stage.dilation);
    try expectEqual(@as(u64, 2), walked_stage.heads);
    try expectEqual(@as(u64, 48), walked_stage.conv_state_elements);
    try expectEqual(@as(u64, 152), walked_stage.total_elements);
}

test "the injection leaves the exact stream at its hand-computed residual" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    var run: model_ple.Run = try make_run(&memory);
    var wide: [8]f32 = wide_before;
    model_ple.zero_state(&run.buffers); // the caller starts a sequence with an empty history

    try model_ple.gather(table_fixture, &want_rows, run.buffers.emb[0..4]);
    try model_ple.inject(&run, &mix, &wide, eps);

    // The gather and both projections, in the order the heads were gathered in.
    try expectEqualSlices(f32, &want_emb, run.buffers.emb[0..4]);
    try expectEqualSlices(f32, &[_]f32{ 2, 2, 2, 2, 2, 2, 2, 2 }, run.buffers.key[0..8]);
    try expectEqualSlices(f32, &[_]f32{ 2, 4, 4, 8 }, run.buffers.value[0..4]);

    // Stream 0's key and query normalize to one half each and are opposite in sign, so its score is
    // exactly zero; stream 1's two agree, so its score is the four products of a half and a whole,
    // halved again by the scale the stream's width gives.
    try expectEqual(@as(f32, 0), run.buffers.scores[0]);
    try expectEqual(@as(f32, 1), run.buffers.scores[1]);
    try expectEqual(@as(f32, 0.5), run.buffers.gate[0]); // sigmoid of zero
    // sigmoid of the score's square root, which is not one half
    try expect(run.buffers.gate[1] > 0.731 and run.buffers.gate[1] < 0.732);

    // One value row, each stream scaled by its own gate.
    try expectEqualSlices(f32, &[_]f32{ 1, 2, 2, 4 }, run.buffers.gated[0..4]);
    try expect(run.buffers.gated[4] > 1.462 and run.buffers.gated[4] < 1.463);

    // Only the newest tap has a token in front of it -- the ring `zero_state` left is all zeros --
    // and only stream 1's channels are normalized anything at all: stream 0's conv weight is zero,
    // so its answer is `silu(0)`, exactly zero.
    try expectEqualSlices(f32, &[_]f32{ 0, 0, 0, 0 }, run.buffers.conv[0..4]);
    // silu of the newest tap's product, not the product itself
    try expect(run.buffers.conv[4] > 0.166 and run.buffers.conv[4] < 0.167);
    try expect(run.buffers.conv[7] > 0.884 and run.buffers.conv[7] < 0.885);

    // Stream 0 in full: two plus one, two plus two, minus two plus two, minus two plus four.
    try expectEqualSlices(f32, &[_]f32{ 3, 4, 0, 2 }, wide[0..4]);
    try expect(wide[4] > 3.628 and wide[4] < 3.629);
    try expect(wide[7] > 8.732 and wide[7] < 8.733);
    // The row the stage hands on is the row the mix was left with, copy and all: a `out` that was
    // written before the injection, or never written, is not this row.
    try expectEqualSlices(f32, &wide, run.buffers.out);
}

test "the injection adds the gated term and the convolution in the graph's order" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    var run: model_ple.Run = try make_run(&memory);
    var wide: [8]f32 = wide_far;
    model_ple.zero_state(&run.buffers);
    try model_ple.gather(table_fixture, &want_rows, run.buffers.emb[0..4]);
    try model_ple.inject(&run, &mix, &wide, eps);

    // `wide + (gated + conv)`: the graph's `ggml_add(hidden, ggml_add(gated, conv_out))`.
    try expectEqual(@as(f32, @bitCast(@as(u32, 0xc178_bb6f))), wide[4]);
    try expectEqual(@as(f32, @bitCast(@as(u32, 0xc171_5e45))), wide[5]);
    // The other association answers other bits at both elements, so the two asserts above pin
    // the order of the add and not only the values it lands on.
    const other4: f32 = (wide_far[4] + run.buffers.gated[4]) + run.buffers.conv[4];
    const other5: f32 = (wide_far[5] + run.buffers.gated[5]) + run.buffers.conv[5];
    try expect(@as(u32, @bitCast(other4)) != @as(u32, @bitCast(wide[4])));
    try expect(@as(u32, @bitCast(other5)) != @as(u32, @bitCast(wide[5])));
    // Exactly zero for stream 0, whose conv norm weight the fixture sets to zero.
    try expectEqualSlices(f32, &[_]f32{ 0, 0, 0, 0 }, run.buffers.conv[0..4]);
    try expectEqualSlices(f32, &wide, run.buffers.out); // the mix consumes the row it was handed
}

test "the injection reads the residual it is handed and leaves no element unwritten" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    var run: model_ple.Run = try make_run(&memory);
    var wide: [8]f32 = wide_before;
    model_ple.zero_state(&run.buffers);
    try model_ple.gather(table_fixture, &want_rows, run.buffers.emb[0..4]);
    const before: [8]f32 = wide;
    try model_ple.inject(&run, &mix, &wide, eps);

    // Every element moved: the gate of stream 1 is not one half and stream 0's value row is not
    // zero, so an element left at `before` would say a stream or a view was skipped.
    var moved: u64 = 0;
    for (wide, before) |now, was| {
        if (now != was) moved += 1;
    }
    try expectEqual(@as(u64, 8), moved);
    // The query is the residual before the injection, not after it: the stage reads `wide` whole.
    try expectEqualSlices(f32, &[_]f32{ 0.5, 0.5, -0.5, -0.5 }, run.buffers.query[0..4]);
}

test "the conv ring holds taps minus one times dilation inputs and drops the oldest" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    var run: model_ple.Run = try make_run(&memory);
    model_ple.zero_state(&run.buffers);
    const columns: u64 = (ple_shape.taps - 1) * ple_shape.dilation; // 4 inputs behind a token
    try expectEqual(columns * ple_shape.hc_dim, @as(u64, run.buffers.conv_state.len));

    // One row of taps per wide element: channels 0 and 1 read only the column 4 back, 2 and 3 the
    // column 2 back, 4 and 5 the token itself, and 6 and 7 no tap at all. Every other tap is zero,
    // so each answer names one column of the ring and nothing else.
    const read_tap = [_]u64{ 0, 0, 1, 1, 2, 2, 9, 9 }; // 9 names no tap of a kernel of 3 taps
    for (0..ple_shape.hc_dim) |element| {
        for (0..ple_shape.taps) |tap| {
            const one: f32 = if (read_tap[element] == tap) 1 else 0;
            run.buffers.kernel[element * ple_shape.taps + tap] = one;
        }
    }

    // Six tokens, each channel's input a value no other (token, channel) pair answers, so a column
    // read one position off shows up as a number that is not in the table at all.
    const want = [_][8]f32{
        .{ 0, 0, 0, 0, 14, 15, 0, 0 }, // the ring is the zeros `zero_state` left
        .{ 0, 0, 0, 0, 24, 25, 0, 0 },
        .{ 0, 0, 12, 13, 34, 35, 0, 0 }, // the column 2 back is the first token's row
        .{ 0, 0, 22, 23, 44, 45, 0, 0 },
        .{ 10, 11, 32, 33, 54, 55, 0, 0 }, // and the column 4 back reaches it at the fifth token
        .{ 20, 21, 42, 43, 64, 65, 0, 0 }, // the first token has dropped out of every tap
    };
    for (0..6) |stepped| {
        for (0..ple_shape.hc_dim) |element| {
            run.buffers.normed[element] = @floatFromInt(10 * (stepped + 1) + element);
        }
        try ops_conv1d.conv1d(
            run.buffers.conv,
            run.buffers.conv_state,
            run.buffers.normed,
            run.buffers.kernel,
            ple_shape.taps,
            @intCast(ple_shape.dilation),
        );
        try expectEqualSlices(f32, &want[stepped], run.buffers.conv[0..8]);
    }
    // The ring holds the last `columns` inputs of each channel, oldest first: the walk's first two
    // tokens are gone from every later tap, and channel 7, which reads no tap, still carries them.
    try expectEqualSlices(f32, &[_]f32{ 30, 40, 50, 60 }, run.buffers.conv_state[0..columns]);
    try expectEqualSlices(
        f32,
        &[_]f32{ 37, 47, 57, 67 },
        run.buffers.conv_state[7 * columns .. 8 * columns],
    );
}

test "zero_state clears the ring, and an injection leaves its own column for the next token" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    var run: model_ple.Run = try make_run(&memory);
    var wide: [8]f32 = wide_before;
    try model_ple.gather(table_fixture, &want_rows, run.buffers.emb[0..4]);
    model_ple.zero_state(&run.buffers);
    for (run.buffers.conv_state) |column| try expectEqual(@as(f32, 0), column);

    try model_ple.inject(&run, &mix, &wide, eps);
    const first: f32 = run.buffers.normed[4]; // stream 1's normalized input, the row the ring keeps
    try expect(first != 0);
    try model_ple.inject(&run, &mix, &wide, eps); // one token later, over the row the first left
    const second: f32 = run.buffers.normed[4];
    try expect(second != first); // the injection read the residual the injection wrote

    // Channel 4's ring, oldest to newest: two columns still at the zeros `zero_state` left, because
    // the ring rolls by one column a token, and the two newest holding each token's own input.
    const base: u64 = 4 * (ple_shape.taps - 1) * ple_shape.dilation;
    try expectEqual(@as(f32, 0), run.buffers.conv_state[base]); // 4 columns back
    try expectEqual(@as(f32, 0), run.buffers.conv_state[base + 1]); // 3 columns back
    try expectEqual(first, run.buffers.conv_state[base + 2]); // 2 columns back, the first token
    try expectEqual(second, run.buffers.conv_state[base + 3]); // 1 column back, the second
}
