//! The synthetic model image the `forward` tests share: the specs, tensor rows and file-size
//! caps that build it, and the writers that put it and its capture in a temporary directory.

const std = @import("std");
const assert = std.debug.assert;

const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_delta_net = @import("../model/delta_net.zig");
const model_image = @import("../model/image_writer.zig"); // test-only: the whole-image writer
const model_testing = @import("../model/testing.zig"); // test-only: the fixture's metadata entries
const model_weights = @import("../model/weights.zig");

const forward_module = @import("forward.zig"); // the command every test below runs

const check_model = forward_module.check_model;
const print_tokens_model = forward_module.print_tokens_model;
const reference_token = forward_module.reference_token;
const top_count = forward_module.top_count;

/// The counts of the mixer these fixtures build come from `model/image_writer.zig`: the same counts
/// `cli/forward.zig`'s own allocation test runs a mixer over.
pub const tiny_derived = model_image.tiny_mixer;

const tiny_shape: model_delta_net.Shape = model_delta_net.shape(&tiny_derived);

/// Test helper: the value the reference model records for both of its norms.
pub const fixture_epsilon: f32 = 1.0e-6;

comptime {
    // The 19 parts `parts_of` prices for this shape, summed by hand: 6+6+12+6+2+1+1+1+1+2+2+2+
    // 2+2+1+1+4+2+2.
    assert(tiny_shape.total_elements == 56);
}

/// Test helper: the little-endian bytes of an f32 tensor's data section.
fn tensor_bytes(comptime values: []const f32) [values.len * 4]u8 {
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |value, at| {
        const first = at * 4;
        std.mem.writeInt(u32, bytes[first..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

/// Test helper: an f32 tensor of `columns` elements per row and `rows` rows, over `bytes`, kept
/// alive by the caller for as long as the tensor is read.
fn tensor_of(name: []const u8, columns: u64, rows: u64, bytes: []const u8) gguf_model.Tensor {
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

// The nine tables of the fixture mixer. Each row of each projection picks coefficients of the input
// row `1, 2`, so a projection answers the integers written into its rows: `qkv`'s six channels
// answer `1, 2, 3, 2, 4, 5`, all distinct, which is how a test tells the channels apart.
const qkv_weights: [12]f32 = .{ 1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2 };
const gate_weights: [4]f32 = .{ 1, 0, 0, 1 };
const conv_weights: [12]f32 = @splat(1); // every tap weighs one: the channel's columns are summed
const dt_bias_weights: [1]f32 = .{1};
const alpha_weights: [2]f32 = .{ 3, 4 };
const beta_weights: [2]f32 = .{ 1, 1 };
const a_weights: [1]f32 = .{2};
const norm_weights: [2]f32 = .{ 1, 1 };
const out_closed: [4]f32 = @splat(0);
const out_open: [4]f32 = .{ 1, 0, 0, 1 };

const qkv_bytes = tensor_bytes(&qkv_weights);
const gate_bytes = tensor_bytes(&gate_weights);
const conv_bytes = tensor_bytes(&conv_weights);
const dt_bias_bytes = tensor_bytes(&dt_bias_weights);
const alpha_bytes = tensor_bytes(&alpha_weights);
const beta_bytes = tensor_bytes(&beta_weights);
const a_bytes = tensor_bytes(&a_weights);
const norm_bytes = tensor_bytes(&norm_weights);
const closed_bytes = tensor_bytes(&out_closed);
const open_bytes = tensor_bytes(&out_open);

/// Test helper: the fixture mixer, with `out` as its output projection.
fn fixture_mixer(out: []const u8) model_weights.Delta_net {
    const mixer: model_weights.Delta_net = .{
        .qkv = tensor_of("blk.0.attn_qkv.weight", 2, 6, &qkv_bytes),
        .gate = tensor_of("blk.0.attn_gate.weight", 2, 2, &gate_bytes),
        .conv = tensor_of("blk.0.conv1d.weight", 2, 6, &conv_bytes),
        .dt_bias = tensor_of("blk.0.dt_bias", 1, 1, &dt_bias_bytes),
        .alpha = tensor_of("blk.0.alpha.weight", 2, 1, &alpha_bytes),
        .beta = tensor_of("blk.0.beta.weight", 2, 1, &beta_bytes),
        .a = tensor_of("blk.0.ssm_a", 1, 1, &a_bytes),
        .norm = tensor_of("blk.0.norm.weight", 2, 1, &norm_bytes),
        .out = tensor_of("blk.0.out.weight", 2, 2, out),
    };
    // The nine tensors are the shape `tiny_derived` prices: `qkv`'s rows are its convolution
    // channels, and `out` reads a row of `v` and writes it back into the stream.
    assert(mixer.qkv.info.dimensions[1] == tiny_derived.conv_columns);
    assert(mixer.out.info.dimensions[0] == tiny_derived.value_dim);
    return mixer;
}

/// One whose output projection is the identity, so whatever the gated norm leaves reaches the
/// residual.
const open_mixer: model_weights.Delta_net = fixture_mixer(&open_bytes);

// --- A whole model image: two blocks, walked end to end by `check_model` ----------------------

/// The image's rows, its name builder and its zero-row builder are `model/image_writer.zig`'s: this
/// fixture supplies the tensor table, the metadata table and the router logits, and that file's
/// `image_file` writes the bytes.
const Image_row = model_image.Image_row;
const image_name = model_image.image_name;
const image_zeros = model_image.image_zeros;
const zero_row = model_image.zero_row;

/// The token embedding: 8 rows of 2, row `k` holding `(k + 1) / 8` and `(k + 1) / 4` -- a distinct
/// pair per row, in exact binary fractions, so the token 7 the capture names reads the row `{1, 2}`
/// and no other row answers it.
const image_embd_values: [16]f32 = blk: {
    var values: [16]f32 = undefined;
    for (0..8) |row| {
        values[row * 2] = @as(f32, @floatFromInt(row + 1)) / 8.0;
        values[row * 2 + 1] = @as(f32, @floatFromInt(row + 1)) / 4.0;
    }
    break :blk values;
};
const image_embd_bytes: [64]u8 = tensor_bytes(&image_embd_values);

/// Test helper: the model-level tensors: the embedding, and the three output hyper-connection
/// tensors. `output.weight` is absent on purpose: the file declares no output vocabulary of its
/// own, so the binder ties it to the embedding, which is what the reference model does too.
pub const image_model_rows: [4]Image_row = .{
    .{
        .name = "token_embd.weight",
        .dims = .{ 2, 8, 1, 1 },
        .bytes = &image_embd_bytes,
    },
    zero_row("output_hc_norm.weight", 8, 1),
    zero_row("output_hc_down.weight", 8, 1),
    zero_row("output_hc_up.weight", 1, 8),
};

/// Test helper: the eight tensors of block `layer`'s two hyper-connection mixes: attention and FFN,
/// each a norm, a low-rank down projection, an up projection and an injection.
fn image_mix_rows(comptime layer: []const u8) [8]Image_row {
    return .{
        zero_row(image_name(layer, "hc_attn_norm.weight"), 8, 1),
        zero_row(image_name(layer, "hc_attn_down.weight"), 8, 1),
        zero_row(image_name(layer, "hc_attn_up.weight"), 1, 8),
        zero_row(image_name(layer, "hc_attn_inject.weight"), 8, 4),
        zero_row(image_name(layer, "hc_ffn_norm.weight"), 8, 1),
        zero_row(image_name(layer, "hc_ffn_down.weight"), 8, 1),
        zero_row(image_name(layer, "hc_ffn_up.weight"), 1, 8),
        zero_row(image_name(layer, "hc_ffn_inject.weight"), 8, 4),
    };
}

/// Test helper: the eight tensors of block `layer`'s mixture-of-experts FFN: the router and its
/// bias, the routed experts' gate, up and down, and the shared expert's three.
fn image_ffn_rows(comptime layer: []const u8, comptime logits: [3]f32) [8]Image_row {
    const router: [6]f32 = .{ logits[0], 0, logits[1], 0, logits[2], 0 }; // 3 rows of 2
    const image_expert_count: u64 = 3; // the `qwen4exp.expert_count` the metadata table writes
    const image_expert_ff: u64 = 2; // and the `qwen4exp.expert_feed_forward_length` it writes
    assert(router.len == image_expert_count * 2); // one router row of two values per expert
    const gate_stack: Image_row = .{
        .name = image_name(layer, "ffn_gate_exps.weight"),
        .dims = .{ 2, 2, 3, 1 }, // `expert_ff` rows of `n_embd` values, one plane per expert
        .bytes = &image_zeros(12),
    };
    // the stack's own dimensions, against the counts the metadata table writes
    assert(gate_stack.dims[1] == image_expert_ff and gate_stack.dims[2] == image_expert_count);
    return .{
        .{
            .name = image_name(layer, "ffn_gate_inp.weight"),
            .dims = .{ 2, 3, 1, 1 },
            .bytes = &tensor_bytes(&router),
        },
        zero_row(image_name(layer, "ffn_gate_inp_shexp.weight"), 2, 1),
        gate_stack,
        .{
            .name = image_name(layer, "ffn_up_exps.weight"),
            .dims = .{ 2, 2, 3, 1 },
            .bytes = &image_zeros(12),
        },
        .{
            .name = image_name(layer, "ffn_down_exps.weight"),
            .dims = .{ 2, 2, 3, 1 },
            .bytes = &image_zeros(12),
        },
        zero_row(image_name(layer, "ffn_gate_shexp.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_up_shexp.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_down_shexp.weight"), 1, 2),
    };
}

/// Test helper: the ten tensors of block `layer`'s full-attention mixer: `q` and its gate, `k`,
/// `v`, the output projection, the two head norms, and the indexer's two projections and two
/// norms. The head is the image's `attention.key_length` of two elements over one query head and
/// one key-value head, so `q` holds the gated pair of two rows of head and two rows of gate, and
/// `k` and `v` two rows each. The two head norms are rank 1, the way the model file this mirrors
/// stores them. `q` and `v` are the identity on the head, `k` weighs the head's two values by 1 and
/// 2 and 3 and 4, and the output projection weighs them by 2 and 3, so a mixer that read the wrong
/// row of any of them leaves a row a test can tell apart.
fn image_attention_rows(comptime layer: []const u8) [10]Image_row {
    const head: u64 = image_head_elements; // the `attention.key_length` the metadata declares
    const q: Image_row = .{
        .name = image_name(layer, "attn_q.weight"),
        .dims = .{ 2, 2 * head, 1, 1 },
        .bytes = &attn_q_bytes,
    };
    const k: Image_row = .{
        .name = image_name(layer, "attn_k.weight"),
        .dims = .{ 2, head, 1, 1 },
        .bytes = &attn_k_bytes,
    };
    const norm: Image_row = .{
        .name = image_name(layer, "attn_q_norm.weight"),
        .dims = .{ head, 1, 1, 1 },
        .bytes = &head_norm_bytes,
        .rank = 1, // the rank the real model's `blk.N.attn_q_norm.weight` carries
    };
    assert(q.dims[1] == 2 * k.dims[1]); // the gated pair: one head of query, one head of gate
    assert(norm.dims[0] == k.dims[1]); // one weight per element of the key head
    return .{
        q,
        k,
        .{
            .name = image_name(layer, "attn_v.weight"),
            .dims = .{ 2, head, 1, 1 },
            .bytes = &attn_v_bytes,
        },
        .{
            .name = image_name(layer, "attn_output.weight"),
            .dims = .{ head, 2, 1, 1 },
            .bytes = &attn_out_bytes,
        },
        norm,
        .{
            .name = image_name(layer, "attn_k_norm.weight"),
            .dims = norm.dims,
            .bytes = norm.bytes,
            .rank = norm.rank,
        },
        zero_row(image_name(layer, "indexer.q_proj.weight"), 2, 1),
        zero_row(image_name(layer, "indexer.k_proj.weight"), 2, 1),
        zero_row(image_name(layer, "indexer.q_norm.weight"), 1, 1),
        zero_row(image_name(layer, "indexer.k_norm.weight"), 1, 1),
    };
}

/// The head width the metadata below declares, and the bytes its four projections and two head
/// norms hold. Units: elements of one key head.
const image_head_elements: u64 = 2;
const attn_q_values: [8]f32 = .{ 1, 0, 0, 1, 1, 1, 1, 1 }; // the head, then its gate
const attn_k_values: [4]f32 = .{ 1, 2, 3, 4 }; // one row of the head, weighed by the row's values
const attn_v_values: [4]f32 = .{ 1, 0, 0, 1 }; // the head, unchanged
const attn_out_values: [4]f32 = .{ 2, 0, 0, 3 }; // the answer, weighed per element of the head
const head_norm_values: [2]f32 = .{ 1, 1 };
const attn_q_bytes: [32]u8 = tensor_bytes(&attn_q_values);
const attn_k_bytes: [16]u8 = tensor_bytes(&attn_k_values);
const attn_v_bytes: [16]u8 = tensor_bytes(&attn_v_values);
const attn_out_bytes: [16]u8 = tensor_bytes(&attn_out_values);
const head_norm_bytes: [8]u8 = tensor_bytes(&head_norm_values);

/// Test helper: block `layer`'s nine DeltaNet tensors, over the fixture mixer's bytes with the
/// identity output projection, so what the gated norm leaves reaches the residual.
fn image_delta_rows(comptime layer: []const u8) [9]Image_row {
    const rows: [9]Image_row = .{
        .{
            .name = image_name(layer, "attn_qkv.weight"),
            .dims = .{ 2, 6, 1, 1 },
            .bytes = &qkv_bytes,
        },
        .{
            .name = image_name(layer, "attn_gate.weight"),
            .dims = .{ 2, 2, 1, 1 },
            .bytes = &gate_bytes,
        },
        .{
            .name = image_name(layer, "ssm_conv1d.weight"),
            .dims = .{ 2, 6, 1, 1 },
            .bytes = &conv_bytes,
        },
        .{
            .name = image_name(layer, "ssm_dt.bias"),
            .dims = .{ 1, 1, 1, 1 },
            .bytes = &dt_bias_bytes,
        },
        .{
            .name = image_name(layer, "ssm_alpha.weight"),
            .dims = .{ 2, 1, 1, 1 },
            .bytes = &alpha_bytes,
        },
        .{
            .name = image_name(layer, "ssm_beta.weight"),
            .dims = .{ 2, 1, 1, 1 },
            .bytes = &beta_bytes,
        },
        .{ .name = image_name(layer, "ssm_a"), .dims = .{ 1, 1, 1, 1 }, .bytes = &a_bytes },
        .{
            .name = image_name(layer, "ssm_norm.weight"),
            .dims = .{ 2, 1, 1, 1 },
            .bytes = &norm_bytes,
        },
        .{
            .name = image_name(layer, "ssm_out.weight"),
            .dims = .{ 2, 2, 1, 1 },
            .bytes = &open_bytes,
        },
    };
    // The nine tensors are the shapes `tiny_derived` prices: `qkv`'s rows are the convolution's
    // channels, and `out` reads a row of `value_dim`.
    assert(rows[0].dims[1] == tiny_derived.conv_columns);
    assert(rows[2].dims[1] == tiny_derived.conv_columns);
    assert(rows[8].dims[0] == tiny_derived.value_dim);
    return rows;
}

/// Test helper: the eight mix tensors of block `layer`, with both of that block's norms weighing
/// every element of the wide row by one. The row the mixer reads and the row the router read are
/// then not all zeros: the block leaves a state behind for the next one, and its gate keeps the
/// experts its own router rows single out.
fn image_mix_rows_normed(comptime layer: []const u8) [8]Image_row {
    var rows: [8]Image_row = image_mix_rows(layer);
    assert(rows[0].dims[0] == 8 and rows[4].dims[0] == 8); // both norms, wide as `hc_dim`
    rows[0].bytes = &norm_ones_bytes; // `hc_attn_norm.weight`, the first of the eight
    rows[4].bytes = &norm_ones_bytes; // `hc_ffn_norm.weight`, the fifth
    return rows;
}

/// The wide row's norm weight: one value per element of the image's `hc_dim` of 8.
const norm_ones_bytes: [8 * 4]u8 = tensor_bytes(&@as([8]f32, @splat(1.0)));

/// The image's tensor table, in the order the data section holds it: the model's own tensors, then
/// block 0 (the DeltaNet mixer), then block 1 (full attention). `image_block_one_row` is where a
/// table stops short of block 1, which is a file with no weights for that block.
pub const image_rows = image_model_rows ++
    image_mix_rows("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows("0") ++
    image_mix_rows("1") ++ image_ffn_rows("1", block_one_logits) ++ image_attention_rows("1");
/// Test helper: the number of rows before block 1's tensors: a table cut here is a file with no
/// weights for that block.
pub const image_block_one_row: u64 = image_model_rows.len + image_mix_rows("0").len +
    image_ffn_rows("0", block_zero_logits).len + image_delta_rows("0").len;

/// A second table, walked by its own test below: three blocks with `full_attention_interval` 3, the
/// count `validate` insists divides `block_count`, so the first two blocks bind the recurrent mixer
/// and the third binds full attention, and each of those two norms the wide row into both of its
/// mixes. Two blocks that each run a whole layer is where the walk hands one block's ids and
/// expected ids a window of their own, and the attention block after them is where a route line and
/// a layer line carry nothing at all.
pub const image_rows_two_delta = image_model_rows ++
    image_mix_rows_normed("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows("0") ++
    image_mix_rows_normed("1") ++ image_ffn_rows("1", block_one_logits) ++ image_delta_rows("1") ++
    image_mix_rows("2") ++ image_ffn_rows("2", block_one_logits) ++ image_attention_rows("2");

/// The image's router rows, three rows of two per block: the row of expert `e` holds `logits[e]`
/// and a zero, so over a mean row whose first value is `v` the three logits are the elements of
/// these rows times `v`. Where the mix left `v` at zero every logit ties and the gate keeps the
/// lower expert indices first; where the mix normed its row `v` is above zero, and the one logit
/// above zero singles its expert out first. Each walk test below pins the pair its block's own gate
/// kept: `0x1` over the un-normed image, `1x0` and `2x0` over the normed one.
const block_zero_logits: [3]f32 = .{ 0, 1, 0 }; // the middle expert leads once the row is normed
const block_one_logits: [3]f32 = .{ 0, 0, 1 }; // and the last one, once that row is normed

/// Test helper: bytes the widest of the two images above holds in its data section. Units: bytes.
const image_data_bytes_max: u64 = @max(
    model_image.image_data_bytes(&image_rows, gguf_file.alignment_default),
    model_image.image_data_bytes(&image_rows_two_delta, gguf_file.alignment_default),
);
/// Test helper: the capacity, in bytes, of the buffer the first of the two images above is written
/// into: its metadata, its infos, the padding before its data section and the section itself.
pub const image_file_bytes_max: u64 = 8068;

/// Test helper: bytes of the buffer the two-recurrent-block image is written into. Units: bytes.
pub const image_two_delta_file_bytes_max: u64 = 11204;

/// Test helper: the wide residual each recurrent block of that image leaves, and the experts each
/// block's gate kept. The capture's `ffn_moe_topk-N.bin` holds the ids, so each of the two route
/// lines prints the word `match`. Its `l_last-0.bin` holds block 0's residual, so that block's
/// layer line prints a distance of zero; its `l_last-1.bin` holds `two_delta_captured_1` below, so
/// block 1's line measures a distance instead. The residuals are hex float literals because they
/// are the bits this fixture's layer leaves, and those lines compare them element for element.
pub const two_delta_after_0: [8]f32 = .{
    0x1.7de25ep0, 0x1.5e77fp1, 0x1.7de25ep0, 0x1.5e77fp1,
    0x1.7de25ep0, 0x1.5e77fp1, 0x1.7de25ep0, 0x1.5e77fp1,
};
/// Test helper: the wide residual block 1's layer leaves: its first two values differ from block
/// 0's, so reading one block's window at the other block's offset meets a capture that does not
/// hold it.
pub const two_delta_after_1: [8]f32 = .{
    0x1.fb17b2p0, 0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
    0x1.fb17b2p0, 0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
};
/// Test helper: the residual block 1's capture records: `two_delta_after_1` with its first value
/// above what this build leaves. One value of the eight moved, so the two operands of that one
/// compare have different norms, and the `rel_l2` the block's line prints names the capture as the
/// side it divides by.
pub const two_delta_captured_1: [8]f32 = .{
    0x1.8p1,      0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
    0x1.fb17b2p0, 0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
};
/// Test helper: the two expert ids block 0's gate kept.
pub const two_delta_ids_0: [2]u32 = .{ 1, 0 };
/// Test helper: the two expert ids block 1's gate kept: a different pair from block 0's.
pub const two_delta_ids_1: [2]u32 = .{ 2, 0 };

comptime {
    // What makes that walk measure the windows at all: the second block moved the residual again,
    // and its gate kept a different pair, so reading one block's window at another block's offset
    // meets a capture that does not hold it.
    assert(two_delta_after_0[0] != two_delta_after_1[0]);
    assert(two_delta_after_1[0] != two_delta_captured_1[0]); // block 1's capture disagrees by one
    assert(two_delta_after_0[1] != two_delta_after_1[1]);
    assert(!std.mem.eql(u32, &two_delta_ids_0, &two_delta_ids_1));
}

/// Test helper: the metadata the image declares: the architecture, the 26 `qwen4exp.*` counts
/// `model/config.zig` reads, and one entry more, which `from_metadata` asserts a file holds. The
/// PLE gate is absent, which is what leaves the model with no PLE block to bind. The counts are
/// the ones the table above holds dimensions for: an embedding of 2 over 4 streams of a low rank
/// of 1, one key head and one value head of two elements each, one DeltaNet mixer of 6 channels
/// and 2 taps over a state of 2 by 2, and three experts of two values each, `kept` of them kept.
/// `interval` is `full_attention_interval`, the count that decides which blocks bind a
/// full-attention mixer: every `interval`-th block, counting from one. `count` is `block_count`,
/// which `validate` insists the interval divides. `kept` is `expert_used_count`, the number of the
/// three experts one block's gate keeps; `validate` refuses a count only above `expert_count`, so a
/// model may keep none.
pub const image_scalar_specs = [_]model_testing.Spec{
    .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
    .{ .key = "general.name", .value = .{ .string = "tiny" } },
    .{ .key = "qwen4exp.block_count", .value = .{ .int32 = 0 } }, // the count the walk varies
    .{ .key = "qwen4exp.context_length", .value = .{ .int32 = 32 } },
    .{ .key = "qwen4exp.embedding_length", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.attention.head_count", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.key_length", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.attention.value_length", .value = .{ .int32 = 2 } },
    .{
        .key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .value = .{ .float32 = fixture_epsilon },
    },
    .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.rope.freq_base", .value = .{ .float32 = 10000.0 } },
    .{ .key = "qwen4exp.expert_count", .value = .{ .int32 = 3 } },
    .{ .key = "qwen4exp.expert_used_count", .value = .{ .int32 = 0 } }, // the count the walk varies
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.full_attention_interval", .value = .{ .int32 = 0 } }, // and this one
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.ssm.state_size", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.ssm.group_count", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.ssm.inner_size", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .int32 = 4 } },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .int32 = 1 } },
};

/// Test helper: the one array-valued entry of the image's metadata.
pub const image_array_specs = [_]model_testing.Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &[_]i32{ 1, 0, 0, 0 } },
    },
};

/// Test helper: the scalar metadata entries with the three counts the walk tests vary filled in.
pub fn image_specs(
    count: i32,
    interval: i32,
    kept: i32,
) [image_scalar_specs.len]model_testing.Spec {
    var specs: [image_scalar_specs.len]model_testing.Spec = image_scalar_specs;
    var varied: u64 = 0; // units: of the three varying counts, the rows the table holds
    for (&specs) |*spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.block_count")) {
            spec.value = .{ .int32 = count };
            varied += 1;
        } else if (std.mem.eql(u8, spec.key, "qwen4exp.expert_used_count")) {
            spec.value = .{ .int32 = kept };
            varied += 1;
        } else if (std.mem.eql(u8, spec.key, "qwen4exp.full_attention_interval")) {
            spec.value = .{ .int32 = interval };
            varied += 1;
        }
    }
    assert(varied == 3); // each varying count is one row of the table, named once
    assert(image_scalar_specs.len + image_array_specs.len == 28); // units: entries in the metadata
    return specs;
}

/// Test helper: the image file: `rows` as its tensor table, each row at its own aligned offset in
/// the data section, over the metadata above. The answer views `buffer`, which the caller keeps
/// alive.
pub fn image_file(
    buffer: []u8,
    rows: []const Image_row,
    count: i32,
    interval: i32,
    kept: i32,
) ![]const u8 {
    var section: [image_data_bytes_max]u8 = undefined; // the section, assembled before it is placed
    const specs: [image_scalar_specs.len]model_testing.Spec = image_specs(count, interval, kept);
    return model_image.image_file(buffer, &section, .{
        .entries = &specs,
        .arrays = &image_array_specs,
        .tensors = rows,
        .alignment_bytes = gguf_file.alignment_default,
    });
}

/// Test helper: the two paths `check_model` opens a capture at: the shard inside the capture
/// directory, and that directory itself, named from the temporary root the parser is given.
pub const image_paths = struct {
    shard: []const u8,
    reference: []const u8,
    image_bytes: u64, // units: bytes of the image written as the shard
};

/// Test helper: the image built from `rows`, written as the capture's shard, and the two paths
/// above. The answers view `buffer`, which the caller keeps alive.
pub fn write_image_capture(
    io: std.Io,
    captured: *std.testing.TmpDir,
    buffer: []u8,
    shard_buffer: []u8,
    reference_buffer: []u8,
    rows: []const Image_row,
    count: i32,
    interval: i32,
    kept: i32,
) !image_paths {
    const image: []const u8 = try image_file(buffer, rows, count, interval, kept);
    try captured.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    return .{
        .shard = gguf_testing.tmp_path(shard_buffer, captured, gguf_testing.fixture_shard_name),
        .image_bytes = image.len,
        .reference = std.fmt.bufPrint(
            reference_buffer,
            "{s}/{s}",
            .{ gguf_testing.tmp_subdirectory, captured.sub_path },
        ) catch unreachable, // two path parts, which `tmp_path`'s buffers already fit
    };
}

/// Test helper: the counts that ask for a PLE block, and the counts `read_ple` reads with them: the
/// gate names block 1, over one n-gram order of one head, a convolution of three taps, and a
/// per-layer embedding as wide as the model's own embedding. The two multipliers, the EOS id and
/// the token the capture names are the ones `src/model/ple_test.zig` hashes a row index from by
/// hand, and the head's modulus is the row count of the table below.
pub const image_ple_scalar_specs = [_]model_testing.Spec{
    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .int32 = 3 } },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .int32 = 100 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .int32 = 2 } },
};

/// Test helper: the array entries of that group: the gate of the one block, the multiplier of each
/// of the two n-gram orders, and the one head's offset and modulus in the table below.
pub const image_ple_array_specs = [_]model_testing.Array_spec{
    .{ .key = "qwen4exp.ple.layers", .elements = .{ .int32_array = &[_]i32{1} } },
    .{ .key = "qwen4exp.ple.layer_multipliers", .elements = .{ .uint64_array = &[_]u64{ 3, 5 } } },
    .{ .key = "qwen4exp.ple.head_offsets", .elements = .{ .uint64_array = &[_]u64{0} } },
    .{ .key = "qwen4exp.ple.head_vocab_sizes", .elements = .{ .uint64_array = &[_]u64{3} } },
};

/// The per-layer embedding the one head gathers from: three rows of the image's two values, only
/// row 1 of which weighs anything. Token 7 with nothing in front of it hashes `(7 *% 3) ^ (100 *%
/// 5)`, which is 481, and the head takes `481 % 3 + 0` -- row 1, the row of 4 and 8.
const ple_table_values: [6]f32 = .{ 0, 0, 4, 8, 0, 0 };
const ple_table_bytes: [ple_table_values.len * 4]u8 = tensor_bytes(&ple_table_values);

/// The value projection, two rows of two: it doubles each value of the gathered row.
const ple_value_bytes: [4 * 4]u8 = tensor_bytes(&[_]f32{ 2, 0, 0, 2 });

/// Test helper: block `layer`'s six PLE tensors. The key projection is all zeros under norm weights
/// of one, so every stream's score is zero and its gate exactly one half; the value projection
/// doubles the gathered row, so the half gate hands each stream that row whole; and every conv tap
/// is zero, which after `silu` adds nothing to it.
fn image_ple_rows(comptime layer: []const u8) [6]Image_row {
    return .{
        .{
            .name = image_name(layer, "ple_key.weight"),
            .dims = .{ 2, 8, 1, 1 }, // `n_embd` values by `hc_dim` rows
            .bytes = &image_zeros(16),
        },
        .{
            .name = image_name(layer, "ple_value.weight"),
            .dims = .{ 2, 2, 1, 1 }, // `n_embd` values by `n_embd` rows
            .bytes = &ple_value_bytes,
        },
        .{
            .name = image_name(layer, "ple_norm_key.weight"),
            .dims = .{ 8, 1, 1, 1 }, // one weight per element of the wide row
            .bytes = &norm_ones_bytes,
        },
        .{
            .name = image_name(layer, "ple_norm_query.weight"),
            .dims = .{ 8, 1, 1, 1 },
            .bytes = &norm_ones_bytes,
        },
        .{
            .name = image_name(layer, "ple_norm_conv.weight"),
            .dims = .{ 8, 1, 1, 1 },
            .bytes = &norm_ones_bytes,
        },
        .{
            .name = image_name(layer, "ple_conv1d.weight"),
            .dims = .{ 3, 8, 1, 1 }, // `ple_conv_kernel` taps per element of the wide row
            .bytes = &image_zeros(24),
        },
    };
}

/// A third table, walked by the test below: the two-recurrent-block image, its PLE table, and a PLE
/// mix at block 1. That block's own eight mix tensors are the zero rows of `image_mix_rows`, so its
/// mixer and its feed forward each answer a zero row and the injection is the only thing that moves
/// the wide row on its way through block 1. Block 0 is the normed one, unchanged.
pub const image_rows_ple = image_model_rows ++ [_]Image_row{.{
    .name = "per_layer_token_embd.weight",
    .dims = .{ 2, 3, 1, 1 }, // `ple_dim` values in each of the `ple_rows_min` rows
    .bytes = &ple_table_bytes,
}} ++
    image_mix_rows_normed("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows("0") ++
    image_mix_rows("1") ++ image_ffn_rows("1", block_one_logits) ++ image_delta_rows("1") ++
    image_ple_rows("1") ++
    image_mix_rows("2") ++ image_ffn_rows("2", block_one_logits) ++ image_attention_rows("2");

/// Test helper: bytes the PLE image above holds in its data section. Units: bytes.
pub const image_ple_data_bytes_max: u64 = model_image.image_data_bytes(
    &image_rows_ple,
    gguf_file.alignment_default,
);

/// Test helper: the capacity, in bytes, of the buffer that image is written into: its metadata, its
/// infos, the padding before its data section and the section itself.
pub const image_ple_file_bytes_max: u64 = 12_548;

/// Test helper: the vocabulary of the run fixture: `token_embd.weight` over 762 rows of two values,
/// one row more than the token id `cli/forward.zig` names -- the row the walk starts from has to
/// exist -- and far above the number of ranks the command prints, which is what makes the print
/// loop's bound and the rank count's minimum visible. Row `k` holds the pair of
/// `image_embd_values`: exact binary fractions, so every row of the projection answers a different
/// value.
const run_vocab_rows: u64 = 762;

comptime {
    assert(run_vocab_rows > reference_token); // the token the command names has a row here
    assert(run_vocab_rows > top_count + 1); // and the head projects rows past the ranks it prints
}

const run_embd_values: [run_vocab_rows * 2]f32 = blk: {
    var values: [run_vocab_rows * 2]f32 = undefined;
    for (0..run_vocab_rows) |row| {
        values[row * 2] = @as(f32, @floatFromInt(row + 1)) / 8.0;
        values[row * 2 + 1] = @as(f32, @floatFromInt(row + 1)) / 4.0;
    }
    break :blk values;
};
const run_embd_bytes: [run_vocab_rows * 2 * 4]u8 = blk: {
    @setEvalBranchQuota(20_000); // one write per value of the embedding table, at comptime
    break :blk tensor_bytes(&run_embd_values);
};

/// Test helper: the three output hyper-connection tensors with their rows filled in -- norm weights
/// of one, a down row that reads the wide row's first value, and an up column that hands each
/// stream a different multiple of it. The three of `image_model_rows` are zero rows, which leaves
/// the head's row at zero and every logit equal to every other; these three make the row the head
/// projects depend on the residual the walk left.
const run_down_values: [8]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
const run_up_values: [8]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
const run_down_bytes: [8 * 4]u8 = tensor_bytes(&run_down_values);
const run_up_bytes: [8 * 4]u8 = tensor_bytes(&run_up_values);

const run_model_rows: [4]Image_row = .{
    .{
        .name = "token_embd.weight",
        .dims = .{ 2, run_vocab_rows, 1, 1 },
        .bytes = &run_embd_bytes,
    },
    .{ .name = "output_hc_norm.weight", .dims = .{ 8, 1, 1, 1 }, .bytes = &norm_ones_bytes },
    .{ .name = "output_hc_down.weight", .dims = .{ 8, 1, 1, 1 }, .bytes = &run_down_bytes },
    .{ .name = "output_hc_up.weight", .dims = .{ 1, 8, 1, 1 }, .bytes = &run_up_bytes },
};

/// The run image: the model rows above, and then the three blocks of the two-recurrent-block table,
/// which is where the walk leaves a residual that its two recurrent blocks moved.
const image_rows_run = run_model_rows ++ image_rows_two_delta[image_model_rows.len..];

/// Test helper: bytes the run image's data section holds. Units: bytes. The section is the
/// embedding table, wider than the two images `image_file` builds, so it needs a scratch of its
/// own.
const image_run_data_bytes: u64 = model_image.image_data_bytes(
    image_rows_run,
    gguf_file.alignment_default,
);

/// Test helper: the capacity, in bytes, of the buffer the run image is written into.
pub const image_run_file_bytes_max: u64 = 17_252;

/// Test helper: the run image.
fn run_image_file(buffer: []u8) ![]const u8 {
    var section: [image_run_data_bytes]u8 = undefined;
    const specs: [image_scalar_specs.len]model_testing.Spec = image_specs(3, 3, 2);
    const image: []const u8 = try model_image.image_file(buffer, &section, .{
        .entries = &specs,
        .arrays = &image_array_specs,
        .tensors = image_rows_run,
        .alignment_bytes = gguf_file.alignment_default,
    });
    // Pinned to the fixture: the image is exactly as long as the buffer it was built into, so the
    // constant above is the table's size and not slack above it.
    assert(image.len == image_run_file_bytes_max);
    return image;
}

/// Test helper: the run image as a shard in a capture directory of its own, and the path
/// `print_tokens_model` opens it at.
pub fn write_run_shard(
    io: std.Io,
    dir: *std.testing.TmpDir,
    buffer: []u8,
    path_buffer: []u8,
) ![]const u8 {
    const image: []const u8 = try run_image_file(buffer);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    return gguf_testing.tmp_path(path_buffer, dir, gguf_testing.fixture_shard_name);
}

/// The run image with a PLE mix at block 1: the model rows above, and then the PLE table, the block
/// rows and the PLE tensors of `image_rows_ple`. Block 1 is the one block that declares a PLE mix,
/// and its own eight mix tensors are the zero rows of `image_mix_rows`, so that block's mixer and
/// its feed forward each answer a zero row and the injection is the only thing that moves the wide
/// row on its way through block 1: skip the stage and the head mixes another row, so these are not
/// the rows the command prints.
const image_rows_run_ple = run_model_rows ++ image_rows_ple[image_model_rows.len..];

/// Test helper: bytes that image's data section holds. Units: bytes.
const image_run_ple_data_bytes: u64 = model_image.image_data_bytes(
    image_rows_run_ple,
    gguf_file.alignment_default,
);

/// Test helper: the capacity, in bytes, of the buffer that image is written into.
pub const image_run_ple_file_bytes_max: u64 = 18_596;

/// Test helper: the run image with PLE: the metadata and the PLE tensor rows of
/// `walk_ple_capture`, over the model rows of `run_image_file`.
pub fn run_ple_image_file(buffer: []u8) ![]const u8 {
    var section: [image_run_ple_data_bytes]u8 = undefined;
    const specs: [image_scalar_specs.len + image_ple_scalar_specs.len]model_testing.Spec =
        image_specs(3, 3, 2) ++ image_ple_scalar_specs;
    const arrays: [image_array_specs.len + image_ple_array_specs.len]model_testing.Array_spec =
        image_array_specs ++ image_ple_array_specs;
    const image: []const u8 = try model_image.image_file(buffer, &section, .{
        .entries = &specs,
        .arrays = &arrays,
        .tensors = image_rows_run_ple,
        .alignment_bytes = gguf_file.alignment_default,
    });
    // Pinned to the fixture: the image is exactly as long as the buffer it was built into.
    assert(image.len == image_run_ple_file_bytes_max);
    return image;
}
