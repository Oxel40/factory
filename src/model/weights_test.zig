//! The tests of `weights.zig`: each one builds a small model as the bytes
//! `gguf/builder.zig` writes, parses them back with `gguf/file.zig`, and asks the binder the
//! question under test, so the tensor table every shape is priced against is one this
//! repository's own writer wrote. The fixture's rows are the checkpoint's tensor names and
//! dimensions, and its `Config` prices them through `config.zig`; no tensor byte is ever read.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
// test-only: the writer the fixtures build with
const gguf_builder = @import("../gguf/builder.zig");
const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model_files = @import("../gguf/model_files.zig"); // the tensors the fixtures name
const gguf_tensor_info = @import("../gguf/tensor_info.zig");
const weights_module = @import("weights.zig");

const Attention = weights_module.Attention;
const Binder = weights_module.Binder;
const Config = model_config.Config;
const Delta_net = weights_module.Delta_net;
const Derived = weights_module.Derived;
const Dims = weights_module.Dims;
const Error = weights_module.Error;
const Ffn = weights_module.Ffn;
const Hc_mix = weights_module.Hc_mix;
const Layer = weights_module.Layer;
const Model = weights_module.Model;
const ModelFiles = gguf_model_files.ModelFiles;
const Ple_mix = weights_module.Ple_mix;
const Trace = weights_module.Trace;
const layer_none = weights_module.layer_none;
const tensor_field_count = weights_module.tensor_field_count;

// --------------------------------------------------------------------------- fixtures

/// Test helper: one row of a fixture's tensor table: the name a shard stores, and the four
/// dimensions it stores. Every fixture tensor is `f32`, four bytes an element.
const Fix_row = struct {
    name: []const u8,
    dims: Dims,
};

/// Test helper: the `f32` byte count of one row's four dimensions. Units: bytes.
fn fix_row_bytes(dims: Dims) u64 {
    var elements: u64 = 1;
    for (dims) |dimension| elements *= dimension;
    return elements * 4;
}

/// Test helper: the fixture file's alignment. Units: bytes. `gguf/file.zig`'s default, and every
/// stored offset must be a multiple of it.
const fix_alignment: u64 = 32;

/// Test helper: `bytes` rounded up to a whole number of alignment units. Units: bytes.
fn fix_align_up(bytes: u64) u64 {
    return (bytes + fix_alignment - 1) / fix_alignment * fix_alignment;
}

/// Test helper: the four hyper-connection tensors of one mix, in the order `Hc_mix` declares its
/// fields. `fix_under` puts the block and the mix tag in the prefix and the leaf opens with the
/// underscore that joins them: `blk.0.hc_attn` plus `_norm.weight` is the checkpoint's
/// `blk.0.hc_attn_norm.weight`, the name `tests/golden/ops/README.md` records.
const fix_hc = [_]Fix_row{
    .{ .name = "_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "_inject.weight", .dims = .{ 16, 2, 1, 1 } },
};

/// Test helper: the MoE FFN of one block, names below the block prefix, in the order `Ffn`
/// declares its fields.
const fix_ffn = [_]Fix_row{
    .{ .name = "ffn_gate_inp.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ffn_gate_inp_shexp.weight", .dims = .{ 8, 1, 1, 1 } },
    .{ .name = "ffn_gate_exps.weight", .dims = .{ 8, 5, 3, 1 } },
    .{ .name = "ffn_up_exps.weight", .dims = .{ 8, 5, 3, 1 } },
    .{ .name = "ffn_down_exps.weight", .dims = .{ 5, 8, 3, 1 } },
    .{ .name = "ffn_gate_shexp.weight", .dims = .{ 8, 5, 1, 1 } },
    .{ .name = "ffn_up_shexp.weight", .dims = .{ 8, 5, 1, 1 } },
    .{ .name = "ffn_down_shexp.weight", .dims = .{ 5, 8, 1, 1 } },
};

/// Test helper: the nine DeltaNet tensors of a recurrent block, in the order `Delta_net`
/// declares its fields.
const fix_delta = [_]Fix_row{
    .{ .name = "attn_qkv.weight", .dims = .{ 8, 14, 1, 1 } },
    .{ .name = "attn_gate.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "ssm_conv1d.weight", .dims = .{ 2, 14, 1, 1 } },
    .{ .name = "ssm_dt.bias", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_alpha.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_beta.weight", .dims = .{ 8, 3, 1, 1 } },
    .{ .name = "ssm_a", .dims = .{ 3, 1, 1, 1 } },
    .{ .name = "ssm_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "ssm_out.weight", .dims = .{ 6, 8, 1, 1 } },
};

/// Test helper: the ten attention and indexer tensors of a full-attention block, in the order
/// `Attention` declares its fields. `attn_v` is 6 columns to `attn_k`'s 4: the config prices a
/// wider value than key, which is what tells those two names apart.
const fix_attn = [_]Fix_row{
    .{ .name = "attn_q.weight", .dims = .{ 8, 24, 1, 1 } },
    .{ .name = "attn_k.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "attn_v.weight", .dims = .{ 8, 6, 1, 1 } },
    .{ .name = "attn_output.weight", .dims = .{ 12, 8, 1, 1 } },
    .{ .name = "attn_q_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "attn_k_norm.weight", .dims = .{ 4, 1, 1, 1 } },
    .{ .name = "indexer.q_proj.weight", .dims = .{ 8, 4, 1, 1 } },
    .{ .name = "indexer.k_proj.weight", .dims = .{ 8, 2, 1, 1 } },
    .{ .name = "indexer.q_norm.weight", .dims = .{ 2, 1, 1, 1 } },
    .{ .name = "indexer.k_norm.weight", .dims = .{ 2, 1, 1, 1 } },
};

/// Test helper: the six PLE tensors of the one block the config injects at, in the order `Ple_mix`
/// declares its fields.
const fix_ple = [_]Fix_row{
    .{ .name = "ple_key.weight", .dims = .{ 8, 16, 1, 1 } },
    .{ .name = "ple_value.weight", .dims = .{ 8, 8, 1, 1 } },
    .{ .name = "ple_norm_key.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_query.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_norm_conv.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "ple_conv1d.weight", .dims = .{ 2, 16, 1, 1 } },
};

/// Test helper: the tensors that are not inside a block. `token_embd` holds 12 rows and
/// `output.weight` the same 12: the vocabulary count the metadata does not carry.
const fix_model = [_]Fix_row{
    .{ .name = "token_embd.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output.weight", .dims = .{ 8, 12, 1, 1 } },
    .{ .name = "output_hc_norm.weight", .dims = .{ 16, 1, 1, 1 } },
    .{ .name = "output_hc_down.weight", .dims = .{ 16, 4, 1, 1 } },
    .{ .name = "output_hc_up.weight", .dims = .{ 4, 16, 1, 1 } },
    .{ .name = "per_layer_token_embd.weight", .dims = .{ 4, 9, 1, 1 } },
};

/// Test helper: `rows` with `prefix` put in front of every name.
fn fix_under(comptime prefix: []const u8, comptime rows: []const Fix_row) [rows.len]Fix_row {
    var out: [rows.len]Fix_row = undefined;
    for (rows, 0..) |row, index| out[index] = .{ .name = prefix ++ row.name, .dims = row.dims };
    return out;
}

/// Test helper: the whole two-block model: block 0 recurrent and PLE-injected, block 1
/// full-attention, the interval of 2 deciding which is which. Units: tensors.
const fix_rows = fix_model ++
    fix_under("blk.0.hc_attn", &fix_hc) ++
    fix_under("blk.0.hc_ffn", &fix_hc) ++
    fix_under("blk.0.", &fix_delta) ++
    fix_under("blk.0.", &fix_ple) ++
    fix_under("blk.0.", &fix_ffn) ++
    fix_under("blk.1.hc_attn", &fix_hc) ++
    fix_under("blk.1.hc_ffn", &fix_hc) ++
    fix_under("blk.1.", &fix_attn) ++
    fix_under("blk.1.", &fix_ffn);

/// Test helper: the tensor count of the full fixture. Units: tensors. Six model-level, 16
/// hyper-connection and FFN for each of two blocks, nine DeltaNet and six PLE for block 0, ten
/// attention and indexer for block 1.
const fix_tensor_count: u64 =
    6 + 2 * (4 * 2 + fix_ffn.len) + fix_delta.len + fix_ple.len + fix_attn.len;

/// Test helper: the backwards-branch quota the three helpers that walk `fix_rows` comparing names
/// need at compile time: 63 rows times the length of the name each is matched against.
const fix_eval_branch_quota = 100_000;

/// Test helper: the fixture with one name left out of its tensor table. `count` is how many rows
/// survive; the rows past it are never handed to the builder.
const Fix_subset = struct {
    rows: [fix_rows.len]Fix_row = @splat(.{ .name = "", .dims = @splat(0) }),
    count: u64 = 0,
};

fn fix_without(comptime drop: []const u8) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        if (std.mem.eql(u8, row.name, drop)) continue;
        out.rows[out.count] = row;
        out.count += 1;
    }
    return out;
}

/// Test helper: the complete fixture table, no name dropped. No row of `fix_rows` has an empty
/// name, so dropping `""` removes nothing and the count stays `fix_rows.len`.
const fix_all: Fix_subset = fix_without("");

/// Test helper: the names the no-PLE fixture loses: the per-layer table, and the six rows of the
/// block's PLE mix. Seven names, all of them in `fix_rows` once.
const fix_no_ple_names = [_][]const u8{
    "per_layer_token_embd.weight",
    "blk.0.ple_key.weight",
    "blk.0.ple_value.weight",
    "blk.0.ple_norm_key.weight",
    "blk.0.ple_norm_query.weight",
    "blk.0.ple_norm_conv.weight",
    "blk.0.ple_conv1d.weight",
};

/// Test helper: the fixture with every name of `drops` left out — more than one name for a config
/// that declares no PLE, whose table loses its per-layer row with the six mix rows of the block.
fn fix_drop(comptime drops: []const []const u8) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        var listed: bool = false;
        for (drops) |name| listed = listed or std.mem.eql(u8, row.name, name);
        if (!listed) {
            out.rows[out.count] = row;
            out.count += 1;
        }
    }
    // Postcondition: each name listed took exactly one row out of the table.
    assert(out.count + drops.len == fix_rows.len);
    return out;
}

/// Test helper: the fixture with one row's stored dimensions replaced — the name stays, so the
/// lookup succeeds and only the shape guard can answer.
fn fix_patched(comptime name: []const u8, comptime dims: Dims) Fix_subset {
    @setEvalBranchQuota(fix_eval_branch_quota);
    var out: Fix_subset = .{};
    for (fix_rows) |row| {
        out.rows[out.count] = if (std.mem.eql(u8, row.name, name))
            .{ .name = row.name, .dims = dims }
        else
            row;
        out.count += 1;
    }
    return out;
}

/// Test helper: the room a fixture file needs: 60 bytes of info per tensor at most, the names all
/// shorter than that, and a data section past the largest offset any table reaches. Units: bytes.
const fix_buffer_bytes: u64 = 24 + 8192 + fix_data_bytes;
const fix_data_bytes: u64 = 16_384;

/// Test helper: one fixture model as the bytes `gguf/file.zig`'s `parse` takes. `rows` is the
/// tensor table; the offsets walk the data section in table order, each one a multiple of
/// `fix_alignment`.
fn fix_file(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    comptime rows: []const Fix_row,
) gguf_builder.Error![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, rows.len, 0);
    var cursor: u64 = 0;
    for (rows) |row| {
        try builder.add_tensor(row.name, &row.dims, .f32, cursor);
        // the next tensor starts on an aligned byte
        cursor += fix_align_up(fix_row_bytes(row.dims));
    }
    assert(cursor <= fix_data_bytes); // Precondition: the data section holds the whole table
    // Precondition: the fixture's own arithmetic, checked before any of it is trusted below.
    assert(fix_row_bytes(.{ 8, 12, 1, 1 }) == 384); // the embedding table, 96 `f32`
    assert(fix_align_up(1) == fix_alignment); // one byte is a whole alignment unit
    assert(fix_align_up(33) == 64); // and 33 bytes are two units
    assert(fix_align_up(fix_row_bytes(.{ 2, 14, 1, 1 })) == 128); // the conv cube is padded up
    return builder.finish(fix_alignment, data);
}

/// Test helper: the config the fixture's shapes are priced from. Every count is small and distinct
/// from the counts it could be confused with, so a dimension priced from the wrong one cannot
/// match a tensor bound under another name: 8 streams wide, 2 hyper-connection streams of 4 low
/// rank, 3 attention heads of 4 with 1 KV head and a value length of 6, 2 indexer heads of 2, a
/// DeltaNet of 2 by 2 groups and a rank of 3, 3 experts of width 5, and a PLE of two heads holding
/// 5 and 4 rows.
fn fix_config() Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 2;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 3;
    config.head_count_kv = 1;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 3;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 2;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 2;
    config.hyper_connection_low_rank = 4;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 2;
    config.ple.heads_per_ngram = 2;
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 4;
    config.ple.head_count = 2;
    config.ple.layers = 0; // block 0 is the PLE block, and block 1 is not
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(0);
    config.ple.head_vocab_sizes = @splat(0);
    config.ple.head_offsets[1] = 5; // head 1 starts at row 5 ...
    config.ple.head_vocab_sizes[0] = 5; // ... and head 0 holds rows 0 .. 5
    config.ple.head_vocab_sizes[1] = 4; // so the table reaches row 9 at least
    // Precondition: the config prices the shapes the fixture's table stores, each pair an
    // expression `derived` computes, and every two counts a binding could trade places with a
    // different number here.
    assert(config.head_count * config.attention_key_length == 12); // `attn_output` is [12, 8]
    assert(config.ssm_group_count * config.ssm_state_size == 4); // `key` is 4 wide, not 8
    assert(config.ssm_group_count * config.ssm_state_size * 2 + config.ssm_state_size *
        config.ssm_time_step_rank == 14); // `qkv` is [8, 14]
    assert(config.hyper_connection_count * config.embedding_length == 16); // `down` is [16, 4]
    assert(config.indexer_key_length != config.attention_key_length); // the `q_proj` widths differ
    assert(config.head_count_kv * config.attention_value_length == 6); // `attn_v` is [8, 6]
    assert(config.attention_value_length != config.attention_key_length); // `k` and `v` differ
    assert(config.indexer_head_count * config.indexer_key_length == 4); // `q_proj` is [8, 4]
    assert(config.ple.head_offsets[1] + config.ple.head_vocab_sizes[1] == 9); // the table's 9 rows
    assert(config.expert_count != config.expert_used_count); // 3 stored against 2 used
    assert(config.expert_feed_forward_length != config.embedding_length); // 5 wide against 8
    return config;
}

/// Test helper: a `ModelFiles` of one parsed shard. The parsed file views `buffer`, which the
/// caller owns for as long as the binding lives; no bytes of `data` are ever read by a bind.
fn fix_files(files: *ModelFiles, file: *gguf_file.File) void {
    files.files[0] = file.*;
    files.shard_count = 1;
}

/// Test helper: the rows of `subset` written to a fixture file, parsed back, and assembled into
/// `files`. `buffer` and `data` belong to the caller and hold the bytes every view points at, and
/// the caller releases the two arrays the parse allocated with `gguf_file.deinit`.
fn fix_parse(
    buffer: *[fix_buffer_bytes]u8,
    data: *[fix_data_bytes]u8,
    file: *gguf_file.File,
    files: *ModelFiles,
    comptime subset: Fix_subset,
) !void {
    const bytes: []const u8 = try fix_file(buffer, data, subset.rows[0..subset.count]);
    file.* = try gguf_file.parse(std.testing.allocator, bytes);
    // Postcondition: the reader found the number of tensor infos the writer was told to write,
    // so a helper that dropped the wrong rows is caught before any binding reads the table.
    assert(file.*.tensors.len == subset.count);
    // Paired: the reader's first info answers the writer's first row, so a subset that wrote the
    // table in another order shows here rather than as a wrong lookup below.
    assert(std.mem.eql(u8, file.*.tensors[0].name, subset.rows[0].name));
    fix_files(files, file);
}

/// Test helper: what one fixture answered, and the trace it left behind. The parsed shard is
/// released before this returns, so only the refusal code and the trace's own copy of the refused
/// name outlive it: a test that wants a bound field parses the fixture itself with `fix_parse`.
const Fix_answer = struct {
    reason: ?Error, // null when the bind succeeded
    trace: Trace,
};

/// Test helper: `bind_model` over the fixture whose table is `subset`.
fn fix_bind_model(comptime subset: Fix_subset, config: *const Config) !Fix_answer {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, subset);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, config);
    // The answer, kept as the reason it refused, or `null` when the bind succeeded.
    const answer: Error!Model = binder.bind_model();
    const reason: ?Error = if (answer) |_| null else |err| err;
    // Postcondition: every name `bind_model` asks for is a model-level one, so a trace filled by a
    // refusal names no block.
    assert(binder.trace.layer == layer_none);
    return .{ .reason = reason, .trace = binder.trace };
}

/// Test helper: `bind_layer` of block `layer` over the fixture whose table is `subset`.
fn fix_bind_layer(
    comptime subset: Fix_subset,
    config: *const Config,
    layer: u32,
) !Fix_answer {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, subset);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, config);
    // The answer, kept as the reason it refused, or `null` when the bind succeeded.
    const answer: Error!Layer = binder.bind_layer(layer);
    const reason: ?Error = if (answer) |_| null else |err| err;
    // Postcondition: a refusal that named a tensor named one of the block this helper asked for;
    // the config-level refusals fill nothing and leave the trace at `layer_none`.
    assert(binder.trace.layer == layer or binder.trace.layer == layer_none);
    return .{ .reason = reason, .trace = binder.trace };
}

comptime {
    assert(fix_rows.len == fix_tensor_count); // the table is the count the tests assert
    assert(fix_under("blk.7.", &fix_hc).len == 4); // the prefix adds bytes, never a row
    assert(fix_row_bytes(.{ 8, 5, 3, 1 }) == 480); // the cube is 120 elements of four bytes, `f32`
    assert(fix_without("output.weight").count == fix_rows.len - 1); // one name out, one row gone
    assert(fix_all.count == fix_rows.len); // and the helper that drops nothing really drops nothing
    // The seven names the no-PLE fixture loses: the per-layer table and the six rows of the mix.
    assert(fix_drop(&fix_no_ple_names).count == fix_rows.len - 7);
    // Each table holds one row per `Tensor` field of the struct it names, in field order, which is
    // how the two whole-block tests pair a name with the field that must hold it.
    assert(fix_hc.len == tensor_field_count(Hc_mix));
    assert(fix_delta.len == tensor_field_count(Delta_net));
    assert(fix_attn.len == tensor_field_count(Attention));
    assert(fix_ffn.len == tensor_field_count(Ffn));
    assert(fix_ple.len == tensor_field_count(Ple_mix));
}

// --------------------------------------------------------------------------- tests

test "the model's own tensors bind, and the views are priced rather than read" {
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding below reads a byte of this
    var files_array: ModelFiles = .{};
    const config: Config = fix_config();
    const bytes: []const u8 = try fix_file(&buffer, &data, fix_rows[0..]);
    var file: gguf_file.File = try gguf_file.parse(std.testing.allocator, bytes);
    defer gguf_file.deinit(&file, std.testing.allocator);
    fix_files(&files_array, &file);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expectEqualStrings("token_embd.weight", model.token_embd.info.name);
    try std.testing.expectEqualStrings("output.weight", model.output.info.name);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.token_embd.info.dimensions);
    try std.testing.expectEqualStrings("output_hc_down.weight", model.hc_head_down.info.name);
    try std.testing.expectEqualStrings("output_hc_up.weight", model.hc_head_up.info.name);
    try std.testing.expect(!model.output_tied); // this checkpoint holds its own output
    try std.testing.expect(model.per_layer_token_embd != null);
    try std.testing.expectEqualStrings(
        "per_layer_token_embd.weight",
        model.per_layer_token_embd.?.info.name,
    );
    // five fields plus the PLE table
    try std.testing.expectEqual(@as(u64, 6), binder.tensors_bound);
    // The view is the shard's own bytes: 8 * 12 `f32`, none of them read.

    try std.testing.expectEqual(@as(u64, 384), model.token_embd.data.len);
    try std.testing.expectEqual(@as(u64, 144), model.per_layer_token_embd.?.data.len);
}

test "a name the file does not hold is refused, and the trace names it" {
    var config: Config = fix_config();
    // An absent `output.weight` is the tied case a test below covers, not a refusal, so the
    // model-level name dropped here is one the binder has no fallback for.
    const hc_norm: Fix_answer = try fix_bind_model(fix_without("output_hc_norm.weight"), &config);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_norm.reason);
    try std.testing.expectEqualStrings("output_hc_norm.weight", hc_norm.trace.name_of());
    try std.testing.expectEqual(layer_none, hc_norm.trace.layer); // no block owns a model name
    // A name the file does not hold has no stored shape, and the config's price is still kept.
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, hc_norm.trace.expected);
    try std.testing.expectEqual(Dims{ 0, 0, 0, 0 }, hc_norm.trace.found);

    // One case per struct below it: the hyper-connection mix, the DeltaNet, the indexer, the
    // stacked FFN cube, and the PLE mix.
    const hc_up: Fix_answer = try fix_bind_layer(fix_without("blk.0.hc_ffn_up.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), hc_up.reason);
    try std.testing.expectEqualStrings("blk.0.hc_ffn_up.weight", hc_up.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), hc_up.trace.layer);

    // `ssm_a` is the one name of the table that carries no `.weight` suffix.
    const ssm_a: Fix_answer = try fix_bind_layer(fix_without("blk.0.ssm_a"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), ssm_a.reason);
    try std.testing.expectEqualStrings("blk.0.ssm_a", ssm_a.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), ssm_a.trace.layer);

    const index_norm: Fix_answer =
        try fix_bind_layer(fix_without("blk.1.indexer.k_norm.weight"), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), index_norm.reason);
    try std.testing.expectEqualStrings("blk.1.indexer.k_norm.weight", index_norm.trace.name_of());
    try std.testing.expectEqual(@as(u32, 1), index_norm.trace.layer); // block 1 was asked for

    const down_exps: Fix_answer =
        try fix_bind_layer(fix_without("blk.0.ffn_down_exps.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), down_exps.reason);
    try std.testing.expectEqualStrings("blk.0.ffn_down_exps.weight", down_exps.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), down_exps.trace.layer);

    const ple_norm: Fix_answer =
        try fix_bind_layer(fix_without("blk.0.ple_norm_conv.weight"), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.MissingTensor), ple_norm.reason);
    try std.testing.expectEqualStrings("blk.0.ple_norm_conv.weight", ple_norm.trace.name_of());
    try std.testing.expectEqual(@as(u32, 0), ple_norm.trace.layer);
}

test "a stored shape that disagrees with the config's price is refused" {
    var config: Config = fix_config();
    // One case per family, each on a different dimension slot, so a comparison widened to the
    // neighbouring slots cannot pass: slots 0, 1, 0, 1, 2 and 1 of the six shapes below.
    const emb: Fix_answer =
        try fix_bind_model(fix_patched("token_embd.weight", .{ 7, 12, 1, 1 }), &config);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), emb.reason);
    // The config prices 8 rows of the stream; the file stores 7 of them.
    try std.testing.expectEqual(Dims{ 8, 1, 1, 1 }, emb.trace.expected);
    try std.testing.expectEqual(Dims{ 7, 12, 1, 1 }, emb.trace.found);

    // The stream count of a hyper-connection mix: 2 by the config, 3 as stored.
    const inject: Fix_answer = try fix_bind_layer(
        fix_patched("blk.0.hc_attn_inject.weight", .{ 16, 3, 1, 1 }),
        &config,
        0,
    );
    try std.testing.expectEqual(@as(?Error, error.WrongShape), inject.reason);
    try std.testing.expectEqual(Dims{ 16, 2, 1, 1 }, inject.trace.expected);
    try std.testing.expectEqual(Dims{ 16, 3, 1, 1 }, inject.trace.found);

    // The convolution window: 2 taps priced, 3 stored, and the channels agree.
    const conv: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ssm_conv1d.weight", .{ 3, 14, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), conv.reason);
    try std.testing.expectEqual(Dims{ 2, 14, 1, 1 }, conv.trace.expected);
    try std.testing.expectEqual(Dims{ 3, 14, 1, 1 }, conv.trace.found);

    // The doubled columns of `attn_q`: half of them stored, a wrong width either way.
    const q: Fix_answer =
        try fix_bind_layer(fix_patched("blk.1.attn_q.weight", .{ 8, 12, 1, 1 }), &config, 1);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), q.reason);
    try std.testing.expectEqual(Dims{ 8, 24, 1, 1 }, q.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, q.trace.found);

    // The depth of the stacked-expert cube: 3 experts by the config, 4 as stored.
    const gate_exps: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ffn_gate_exps.weight", .{ 8, 5, 4, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), gate_exps.reason);
    try std.testing.expectEqual(Dims{ 8, 5, 3, 1 }, gate_exps.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 5, 4, 1 }, gate_exps.trace.found);

    // `ple_key`'s width, stored at `ple_dim` instead of the `hc * n_embd` the mix maps to.
    const ple_key: Fix_answer =
        try fix_bind_layer(fix_patched("blk.0.ple_key.weight", .{ 8, 4, 1, 1 }), &config, 0);
    try std.testing.expectEqual(@as(?Error, error.WrongShape), ple_key.reason);
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple_key.trace.expected);
    try std.testing.expectEqual(Dims{ 8, 4, 1, 1 }, ple_key.trace.found);
}

test "a tied output binds token_embd twice and says so" {
    var config: Config = fix_config();
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_without("output.weight"));
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expect(model.output_tied); // the negative space of the first test's `false`
    try std.testing.expectEqualStrings("token_embd.weight", model.output.info.name);
    // The same view twice, not a copy: one run of bytes, one length.
    try std.testing.expectEqual(model.token_embd.data.ptr, model.output.data.ptr);
    try std.testing.expectEqual(Dims{ 8, 12, 1, 1 }, model.output.info.dimensions);
    // Five lookups rather than six: the tied `output` stands behind no lookup of its own.
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound);
    // The absent name was refused and the trace kept it; the caller caught that refusal.
    try std.testing.expectEqualStrings("output.weight", binder.trace.name_of());
    try std.testing.expectEqual(layer_none, binder.trace.layer);
}

test "a config with no PLE heads binds no per-layer table" {
    var config: Config = fix_config();
    // A file with no `qwen4exp.ple.layers` key leaves the whole group at the zeros `read_ple`
    // returns before it reads a single PLE key, and `validate` reads that zero head count as the
    // marker for a model with no PLE block: `Ple`'s doc names it and `injects_ple` reads it.
    config.ple = std.mem.zeroes(model_config.Ple);
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_drop(&fix_no_ple_names));
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd == null); // no table to price
    try std.testing.expectEqual(@as(u64, 5), binder.tensors_bound); // five lookups, no table

    const layer: Layer = try binder.bind_layer(0); // the other entry point, same config
    try std.testing.expectEqual(@as(u32, 0), layer.index);
    try std.testing.expectEqual(model_config.Layer_kind.delta_net, layer.kind);
    try std.testing.expect(layer.ple == null); // and this block injects nothing

    // The second block of the fixture, bound whole: the only test that reaches every name of the
    // full-attention block, whose indexer and attention tensors no refusal test gets past.
    const other: Layer = try binder.bind_layer(1);
    try std.testing.expectEqual(@as(u32, 1), other.index);
    try std.testing.expectEqual(model_config.Layer_kind.attention, other.kind);
    try std.testing.expect(other.ple == null);
    // Every name of the whole full-attention block, paired with the struct field that must hold
    // it. Among the pairs the fixture prices at the same four dimensions are
    // `attn_q_norm.weight`/`attn_k_norm.weight`, `indexer.q_norm.weight`/
    // `indexer.k_norm.weight`, `attn_k.weight`/`indexer.q_proj.weight` and
    // `ffn_gate_exps.weight`/`ffn_up_exps.weight`, so no shape comparison tells the two of a pair
    // apart. The fixture row at a field's index names the tensor that field holds, and 4 plus 4
    // plus 10 plus 8 covers every field of this block.
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1.hc_attn" ++ row.name,
            @field(other.hc_attn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1.hc_ffn" ++ row.name,
            @field(other.hc_ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Attention).@"struct".field_names, fix_attn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1." ++ row.name,
            @field(other.mixer.attention, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ffn).@"struct".field_names, fix_ffn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.1." ++ row.name,
            @field(other.ffn, field_name).info.name,
        );
    }
}

test "PLE injected at a full-attention layer is refused before any name is looked up" {
    var config: Config = fix_config();
    config.ple.layers = 1; // the interval of 2 makes block 1 the full-attention block
    // The table is left complete, so a missing name cannot be what this config answers.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 1);
    try std.testing.expectEqual(@as(?Error, error.PleLayerIsAttention), refused.reason);
    // Nothing was looked up, so the trace names no tensor and no block.
    try std.testing.expectEqualStrings("", refused.trace.name_of());
    try std.testing.expectEqual(layer_none, refused.trace.layer);

    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);
    // The model level holds no PLE mix, so the contradictory config binds it whole.
    const model: Model = try binder.bind_model();
    try std.testing.expect(model.per_layer_token_embd != null);
    // And block 0, recurrent and not injected at, binds with its `ple` field null.
    const layer: Layer = try binder.bind_layer(0);
    try std.testing.expectEqual(@as(u32, 0), layer.index);
    try std.testing.expectEqual(model_config.Layer_kind.delta_net, layer.kind);
    try std.testing.expect(layer.ple == null);
}

test "the PLE mix of the injected block binds whole" {
    var config: Config = fix_config(); // two PLE heads, injected at block 0, which is recurrent
    var buffer: [fix_buffer_bytes]u8 = undefined;
    var data: [fix_data_bytes]u8 = @splat(0xff); // no binding reads a byte of this
    var files_array: ModelFiles = .{};
    var file: gguf_file.File = undefined;
    try fix_parse(&buffer, &data, &file, &files_array, fix_all);
    defer gguf_file.deinit(&file, std.testing.allocator);
    var binder: Binder = Binder.init(&files_array, &config);

    const layer: Layer = try binder.bind_layer(0);
    try std.testing.expect(layer.ple != null); // the config injects at this block
    const ple: Ple_mix = layer.ple.?;
    // The conv window is the config's two taps over the `hc_dim` channels the mix maps to.
    try std.testing.expectEqual(Dims{ 2, 16, 1, 1 }, ple.conv.info.dimensions);
    try std.testing.expectEqualStrings("blk.0.ple_conv1d.weight", ple.conv.info.name);
    // The two projections face the stream at both ends, and the three norms price its width.
    try std.testing.expectEqual(Dims{ 8, 16, 1, 1 }, ple.key.info.dimensions);
    try std.testing.expectEqual(Dims{ 8, 8, 1, 1 }, ple.value.info.dimensions);
    try std.testing.expectEqual(Dims{ 16, 1, 1, 1 }, ple.norm_conv.info.dimensions);
    // Eight hyper-connection, nine DeltaNet, eight FFN, and the six this mix holds.
    try std.testing.expectEqual(@as(u64, 31), binder.tensors_bound);
    // The 31 names behind that count, each paired with the field that must hold it. Among the
    // pairs of this block priced at the same four dimensions are `ssm_dt.bias`/`ssm_a`,
    // `ssm_alpha.weight`/`ssm_beta.weight`, `ffn_gate_shexp.weight`/`ffn_up_shexp.weight`, and all
    // three `ple_norm_*` — so a field holding one of its neighbours answers every shape comparison
    // of the binder with the right number.
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0.hc_attn" ++ row.name,
            @field(layer.hc_attn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Hc_mix).@"struct".field_names, fix_hc) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0.hc_ffn" ++ row.name,
            @field(layer.hc_ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Delta_net).@"struct".field_names, fix_delta) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.mixer.delta_net, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ffn).@"struct".field_names, fix_ffn) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.ffn, field_name).info.name,
        );
    }
    inline for (@typeInfo(Ple_mix).@"struct".field_names, fix_ple) |field_name, row| {
        try std.testing.expectEqualStrings(
            "blk.0." ++ row.name,
            @field(layer.ple.?, field_name).info.name,
        );
    }
}

test "a config that prices a dimension of no elements is refused" {
    // `dimension_range` answers for one config count at a time, before any name is looked up.
    var zero_rows: Config = fix_config();
    zero_rows.embedding_length = 0; // the factor every `hc_dim` product takes
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, &zero_rows);
    try std.testing.expectError(error.ShapeOutOfRange, binder.derived());

    var zero_window: Config = fix_config();
    zero_window.attention_key_length = 0; // the length `attn_output`'s rows multiply out from
    var other: Binder = Binder.init(&no_shards, &zero_window);
    try std.testing.expectError(error.ShapeOutOfRange, other.derived());
}

test "a config that prices a dimension no tensor can hold is refused" {
    var config: Config = fix_config();
    config.ssm_state_size = std.math.maxInt(u32);
    config.ssm_time_step_rank = std.math.maxInt(u32);
    // Each count is still a stored one — `element_count_max` is 35_184_372_088_832, past a `u32` —
    // while the `value_dim` they price, 18_446_744_065_119_617_025 elements, is not.
    try std.testing.expect(config.ssm_state_size < gguf_tensor_info.element_count_max);
    try std.testing.expect(config.ssm_time_step_rank < gguf_tensor_info.element_count_max);

    // Every name of the fixture is present, and the config is refused before one is looked up.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &config, 0);
    try std.testing.expectEqual(@as(?Error, error.ShapeOutOfRange), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no tensor was named
    // The same guard answers the pricing call itself, with no shard behind it at all.
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors
    var binder: Binder = Binder.init(&no_shards, &config);
    try std.testing.expectError(error.ShapeOutOfRange, binder.derived());

    // A product sitting exactly on `element_count_max` is priced, not refused: 2^23 streams of
    // 2^22 rows is 2^45, which is what a stored dimension may hold.
    var at_bound: Config = fix_config();
    at_bound.hyper_connection_count = 8_388_608; // 2^23
    at_bound.embedding_length = 4_194_304; // 2^22
    var bound_binder: Binder = Binder.init(&no_shards, &at_bound);
    const wide: Derived = try bound_binder.derived();
    try std.testing.expectEqual(@as(u64, gguf_tensor_info.element_count_max), wide.hc_dim);
    // One row more in the second factor passes the bound, and this time the config is refused.
    var past_bound: Config = at_bound;
    past_bound.embedding_length = 4_194_305;
    var past_binder: Binder = Binder.init(&no_shards, &past_bound);
    try std.testing.expectError(error.ShapeOutOfRange, past_binder.derived());

    // The same pair around a sum instead of a product. The conv columns are `2 × key_dim +
    // value_dim`, `key_dim` is `state_size × group_count` and `value_dim` is `state_size ×
    // time_step_rank`: at 2^22 states, 4_194_303 groups and a rank of 2 the sum is 2^45 exactly,
    // which is what one stored dimension may hold.
    var conv_at: Config = fix_config();
    conv_at.ssm_state_size = 4_194_304;
    conv_at.ssm_group_count = 4_194_303;
    conv_at.ssm_time_step_rank = 2;
    var conv_binder: Binder = Binder.init(&no_shards, &conv_at);
    const conv_wide: Derived = try conv_binder.derived();
    try std.testing.expectEqual(8_388_608, conv_wide.value_dim); // the addend the sum ends with
    try std.testing.expectEqual(gguf_tensor_info.element_count_max, conv_wide.conv_columns);
    // One state more, and the same groups and rank price the sum 8_388_608 elements past that
    // bound: every stored count and product before it stays inside the range, so this is the sum.
    var conv_past: Config = conv_at;
    conv_past.ssm_state_size = 4_194_305;
    var conv_past_binder: Binder = Binder.init(&no_shards, &conv_past);
    try std.testing.expectError(error.ShapeOutOfRange, conv_past_binder.derived());
}

test "a PLE block of no taps or no width is refused before it is priced at zero" {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors

    // A PLE block with no conv window or no per-layer width is refused by `model/config.zig`'s
    // `validate`, naming the field that is zero, before either count is priced into a shape.
    var no_taps: Config = fix_config();
    no_taps.ple.conv_kernel = 0;
    var taps_binder: Binder = Binder.init(&no_shards, &no_taps);
    try std.testing.expectError(error.PleConvKernelZero, taps_binder.derived());

    var no_width: Config = fix_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    var width_binder: Binder = Binder.init(&no_shards, &no_width);
    try std.testing.expectError(error.PleEmbeddingLengthZero, width_binder.derived());

    // Both counts now go through `dimension_range` with every other count, so the widest `u32` a
    // config can hold is priced as itself -- inside what a stored dimension can hold -- and a tap
    // count of 7 is 7 taps, not a number the price changed.
    var wide: Config = fix_config();
    wide.ple.embedding_length_per_layer_input = std.math.maxInt(u32);
    wide.ple.conv_kernel = 7;
    var wide_binder: Binder = Binder.init(&no_shards, &wide);
    const priced: Derived = try wide_binder.derived();
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)), priced.ple_dim);
    try std.testing.expectEqual(@as(u64, 7), priced.ple_conv_kernel);
}

test "a PLE head table the config refuses is never priced" {
    var no_shards: ModelFiles = .{}; // `ModelFiles{}` is a valid model of no tensors

    // `model/config.zig` stores the two arrays the sums come from at `ple_head_count_max` slots,
    // which `src/ops/ple_rows.zig:27` prices at 64, so 64 heads is the most the walk can read. Its
    // highest pair is the head starting at row 630 and holding 7, which reaches row 637. The two
    // factors derive that count: n-grams of 2 over 64 heads per n-gram.
    var full_heads: Config = fix_config();
    full_heads.ple.heads_per_ngram = 64;
    full_heads.ple.head_count = 64;
    for (0..64) |head| {
        full_heads.ple.head_offsets[head] = head * 10;
        full_heads.ple.head_vocab_sizes[head] = 7;
    }
    var full_binder: Binder = Binder.init(&no_shards, &full_heads);
    const priced: Derived = try full_binder.derived();
    try std.testing.expectEqual(@as(u64, 637), priced.ple_rows_min);

    // One head past those two arrays: the head walk in `ple_rows_min` would index a slot neither
    // array holds.
    // `model/config.zig`'s `validate` answers this one, and not `ShapeOutOfRange`, because the
    // count that indexes an array is the config's business, not the price's.
    var past_arrays: Config = full_heads;
    past_arrays.ple.head_count = 65;
    var past_binder: Binder = Binder.init(&no_shards, &past_arrays);
    try std.testing.expectError(error.PleHeadCountInvalid, past_binder.derived());

    // The same config through the binder's own entry point: the refusal arrives with the config's
    // name for it, and no tensor was named, so `derived` priced nothing.
    const refused: Fix_answer = try fix_bind_layer(fix_all, &past_arrays, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountInvalid), refused.reason);
    try std.testing.expectEqualStrings("", refused.trace.name_of()); // no lookup happened

    // A `head_count` its two factors do not derive: 3 is what (2 - 1) * 3 gives and the config
    // names 2, so the count that indexes the two arrays matches no model. The config answers its
    // own name for it, through `derived` and through `bind_layer` alike.
    var no_shape: Config = fix_config();
    no_shape.ple.heads_per_ngram = 3;
    var shape_binder: Binder = Binder.init(&no_shards, &no_shape);
    try std.testing.expectError(error.PleHeadCountMismatch, shape_binder.derived());
    const refused_shape: Fix_answer = try fix_bind_layer(fix_all, &no_shape, 0);
    try std.testing.expectEqual(@as(?Error, error.PleHeadCountMismatch), refused_shape.reason);

    // A pair whose sum would overflow the `u64` it is added in: each half is bounded before the
    // sum is taken, in the config's own check, and that is the answer the binder passes on.
    var wrapped: Config = fix_config();
    wrapped.ple.heads_per_ngram = 1; // (2 - 1) * 1 = the one head the walk reads
    wrapped.ple.head_count = 1;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    wrapped.ple.head_vocab_sizes[0] = 1;
    var wrapped_binder: Binder = Binder.init(&no_shards, &wrapped);
    try std.testing.expectError(error.PleHeadRangeInvalid, wrapped_binder.derived());

    // The same pair one row short of the row index the gather addresses, summing to exactly that
    // bound: a guard of `>=` there would refuse a config whose table is not one row too large.
    var at_rows: Config = fix_config();
    at_rows.ple.heads_per_ngram = 1; // (2 - 1) * 1 = the one head the walk reads
    at_rows.ple.head_count = 1;
    at_rows.ple.head_offsets[0] = model_config.ple_head_range_max - 1;
    at_rows.ple.head_vocab_sizes[0] = 1;
    var rows_binder: Binder = Binder.init(&no_shards, &at_rows);
    const rows: Derived = try rows_binder.derived();
    try std.testing.expectEqual(model_config.ple_head_range_max, rows.ple_rows_min);

    // One row past it, and the price is refused before the walk that would add it.
    var past_rows: Config = at_rows;
    past_rows.ple.head_offsets[0] = model_config.ple_head_range_max;
    var past_rows_binder: Binder = Binder.init(&no_shards, &past_rows);
    try std.testing.expectError(error.PleHeadRangeInvalid, past_rows_binder.derived());
}
