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
/// element `head * 2`, which is the order `ggml_get_rows` of `build_inp_ple` lays out.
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
    try model_ple.row_indices(&ple_config, token, &rows);
    // `(7 *% 3) ^ (100 *% 5)`, reduced into each head's own range.
    try expectEqualSlices(u32, &want_rows, &rows);
}

test "a token past the reference's int32 row list is refused, and its last row is not" {
    var rows: [ple_config.ple.head_count]u32 = undefined;
    try model_ple.row_indices(&ple_config, std.math.maxInt(u32), &rows); // the highest accepted id
    const past_u32: u64 = 4_294_967_296; // one past it
    try expectError(error.TokenOutOfRange, model_ple.row_indices(&ple_config, past_u32, &rows));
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
    // normed, gated, conv, gamma and out at hc_dim 8 each; value at embd 4; conv_state at 8
    // taps-less-one; the kernel at 24; two values per stream; and one projection row.
    try expectEqual(@as(u64, 120), ple_shape.total_elements);

    var memory: [ple_shape.total_elements]f32 = undefined;
    const run: model_ple.Run = try make_run(&memory);
    try expectEqual( // one gathered row per head the config declares
        @as(u64, ple_shape.heads * ple_shape.head_width),
        @as(u64, run.buffers.emb.len),
    );
    try expectEqual(@as(u64, ple_shape.kernel_elements), @as(u64, run.buffers.kernel.len));
    try expectEqual(
        @as(u64, ple_shape.hc_dim * (ple_shape.taps - 1)),
        @as(u64, run.buffers.conv_state.len),
    );
    try expectEqual(@as(u64, ple_shape.row_elements), @as(u64, run.buffers.input_row.len));
}

test "the injection leaves the exact stream at its hand-computed residual" {
    var memory: [ple_shape.total_elements]f32 = undefined;
    var run: model_ple.Run = try make_run(&memory);
    var wide: [8]f32 = wide_before;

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

    // Only the newest tap has a token in front of it, and only stream 1's channels are normalized
    // anything at all: stream 0's conv weight is zero, so its answer is `silu(0)`, exactly zero.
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
