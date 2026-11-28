//! Bind a layer's weights by name.
//!
//! A model block is found by name, never by index: a `qwen4exp` checkpoint writes 16
//! hyper-connection and FFN tensors for every block, 9 more DeltaNet tensors for a recurrent
//! block, 10 more attention and indexer tensors for a full-attention block, and 6 PLE tensors for
//! the block the PLE config injects at. This file turns those names and `model/config.zig` into a
//! struct of `gguf/model_files.zig` tensor views: every name is looked up, and its four stored
//! dimensions are compared with the shape the config prices. No tensor byte is read on the way —
//! the views handed back are the shard's own bytes, bounded by `gguf/file.zig`'s `check_data`.
//!
//! A shape mismatch is an error, never a fallback: the config and the tensor table disagree, and
//! no number read out of that pair means anything. `Binder.trace` names the tensor that failed and
//! the layer it was looked for at, because the parsed table holds every name of the model and the
//! one that is wrong has to be findable.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
// test-only: the writer the fixtures build with
const gguf_model_files = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // the width of a stored dimension

const Config = model_config.Config;
const ModelFiles = gguf_model_files.ModelFiles;
const Tensor = gguf_model_files.Tensor;

/// One tensor's stored shape, the four slots a GGUF tensor info holds. Units: elements. A slot
/// this runtime does not use stays 1, which is what the real checkpoint writes there.
pub const Dims = [gguf_tensor_info.dimension_count_max]u64;

/// Room for one tensor name. Units: bytes. `name_of` builds into this and the trace copies it out.
const name_bytes_max: u64 = 64;

/// Every per-block name sits behind this prefix; a model-level name does not.
const layer_prefix: []const u8 = "blk.";

/// The `layer` a model-level tensor's refusal carries: no block owns it.
pub const layer_none: u32 = std.math.maxInt(u32);

comptime {
    // The buffer holds the longest name `name_of` can build: the prefix, the ten digits a `u32`
    // layer index can write, the dot, and the longest per-block name of the table below.
    assert(name_bytes_max > layer_prefix.len + 10 + 1 + "ffn_gate_inp_shexp.weight".len);
    assert(name_bytes_max > "per_layer_token_embd.weight".len); // the longest model-level name
    assert(name_bytes_max <= 4096); // a buffer inside one Binder, not a heap allocation
}

/// Why a binding stopped. Each one is reachable from a real file or a real config: a name the
/// checkpoint does not write, a tensor whose shape is not the config's, a shape the config prices
/// outside what a tensor can hold, and a PLE layer that is also a full-attention layer. The set
/// carries `model/config.zig`'s refusals too, because `derived` runs that file's `validate` over
/// the config before it prices a shape from it, and a config that fails it is refused with the
/// name of the count that failed, not with a binder's own.
pub const Error = error{
    MissingTensor,
    WrongShape,
    ShapeOutOfRange,
    PleLayerIsAttention,
} || model_config.Error;

/// What the last lookup refused, filled by `refuse` and read by the caller that reports the error.
/// `expected` is the shape the config priced; `found` is the shape the file stored, or all zeros
/// when the name was missing. Both are the shape of `name`, which `name_of` reads back.
pub const Trace = struct {
    name: [name_bytes_max]u8 = undefined,
    name_length: u64 = 0,
    layer: u32 = layer_none,
    expected: Dims = @splat(0),
    found: Dims = @splat(0),

    /// The refused name, as far as the buffer holds it.
    pub fn name_of(self: *const Trace) []const u8 {
        return self.name[0..self.name_length];
    }
};

/// The four hyper-connection tensors of one mix. The stored shapes are the checkpoint's: `norm`
/// holds `hc * embedding_length` values in one column, not the `embedding_length` the reference's
/// own declaration says (`src/models/qwen4exp.cpp:275`).
pub const Hc_mix = struct {
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    inject: Tensor,
};

/// A recurrent block's mixer: the DeltaNet tensors the checkpoint writes under `attn_*` and
/// `ssm_*`. `conv_columns` is `2 * group_count * state_size + time_step_rank * state_size`.
pub const Delta_net = struct {
    qkv: Tensor,
    gate: Tensor,
    conv: Tensor,
    dt_bias: Tensor,
    alpha: Tensor,
    beta: Tensor,
    a: Tensor,
    norm: Tensor,
    out: Tensor,
};

/// A full-attention block's mixer: the attention projections and the four-factor indexer's
/// projections and norms. `q` holds `q` and `gate` side by side, twice the rows `out` maps to.
pub const Attention = struct {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    index_q: Tensor,
    index_k: Tensor,
    index_q_norm: Tensor,
    index_k_norm: Tensor,
};

/// The MoE FFN: the router, the shared expert's three projections and gate, and the stacked
/// experts' three. The stacked rows are the `[n, ff, experts]` cube the checkpoint stores.
pub const Ffn = struct {
    router: Tensor,
    gate_bias: Tensor,
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    gate_shexp: Tensor,
    up_shexp: Tensor,
    down_shexp: Tensor,
};

/// The PLE injection of one layer: its two projections, three norms and short causal convolution.
/// `conv1d` stores `[conv_kernel, ple_dim]`, transposed against the reference's declaration.
pub const Ple_mix = struct {
    key: Tensor,
    value: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv: Tensor,
};

/// Which mixer a layer runs, the same two kinds `model/config.zig`'s `layer_kind` names.
pub const Mixer = union(model_config.Layer_kind) {
    delta_net: Delta_net,
    attention: Attention,
};

/// One model block: the two hyper-connection mixes, the mixer, the FFN, and the PLE injection
/// when the config injects at this layer. `index` is the layer these names were built from.
pub const Layer = struct {
    index: u32,
    kind: model_config.Layer_kind,
    hc_attn: Hc_mix,
    hc_ffn: Hc_mix,
    mixer: Mixer,
    ffn: Ffn,
    ple: ?Ple_mix,
};

/// The tensors that are not inside a block. `output` is `token_embd` when the checkpoint leaves
/// `output.weight` out, and `output_tied` says that happened; the two are then the same view.
/// `per_layer_token_embd` is null exactly when `config.ple.head_count` is 0, the same condition
/// that makes `Layer.ple` null.
pub const Model = struct {
    token_embd: Tensor,
    output: Tensor,
    hc_head_norm: Tensor,
    hc_head_down: Tensor,
    hc_head_up: Tensor,
    per_layer_token_embd: ?Tensor,
    output_tied: bool,
};

/// Dimensions the names are priced from, computed from `Config` once per bind. Every one is a
/// product of config counts: `hc_dim` is `hyper_connection_count * embedding_length`, the DeltaNet
/// projections' columns are `2 * ssm_group_count * ssm_state_size + ssm_time_step_rank *
/// ssm_state_size`, and `attn_q`'s columns are `head_count * attention_key_length * 2`.
pub const Derived = struct {
    n_embd: u64,
    hc: u64,
    hc_dim: u64,
    hc_lr: u64,
    key_len: u64,
    value_len: u64,
    attn_q_columns: u64,
    attn_kv_columns: u64,
    attn_v_columns: u64,
    attn_out_rows: u64,
    index_key_len: u64,
    indexer_heads: u64,
    index_q_columns: u64,
    conv_columns: u64,
    value_dim: u64,
    state_size: u64,
    time_step_rank: u64,
    conv_kernel: u64,
    expert_count: u64,
    ff_expert: u64,
    ff_shared: u64,
    /// The first dimension of `per_layer_token_embd.weight`: the row width the config's
    /// `embedding_length_per_layer_input` prices. The mix's own `blk.N.ple_*` tensors are `hc_dim`
    /// wide instead — in the real checkpoint 160 against 10 240 — so the two never trade places.
    /// A PLE block whose conv kernel or per-layer width is 0 is refused by the config's own
    /// `validate`, so neither price below is a window of no taps or a stream of no columns; a
    /// config that declares no PLE block at all -- the group `read_ple` leaves at zero -- prices
    /// neither of them, and so what `dimension_range` refuses for a block that has heads is a count
    /// past what a stored dimension can hold, never one of these two zeros.
    ple_dim: u64,
    ple_conv_kernel: u64,
    ple_rows_min: u64,
};

/// How many `Tensor` fields the struct `S` declares: the count every bind function asserts its own
/// lookups against, so a field added without its lookup, or a lookup dropped, fails the run.
pub fn tensor_field_count(comptime S: type) u64 {
    const info = @typeInfo(S).@"struct";
    var count: u64 = 0;
    inline for (info.field_types) |field_type| {
        if (field_type == Tensor) count += 1;
    }
    return count;
}

/// A view of one model's tensors, found by name. `bind_model` once, `bind_layer` per layer.
pub const Binder = struct {
    files: *const ModelFiles,
    config: *const Config,
    trace: Trace = .{},
    name_buffer: [name_bytes_max]u8 = undefined,
    tensors_bound: u64 = 0,

    pub fn init(files: *const ModelFiles, config: *const Config) Binder {
        return .{ .files = files, .config = config };
    }

    /// The refused `name`, its `layer`, and the two shapes, in `trace`; then `reason`. Every
    /// refusal in this file goes through here, so a caller that reports a binding failure has the
    /// whole story without the file's name list.
    fn refuse(
        self: *Binder,
        name: []const u8,
        layer: u32,
        reason: Error,
        expected: Dims,
        found: Dims,
    ) Error {
        // Precondition: the trace copies the whole name
        assert(@as(u64, name.len) <= name_bytes_max);
        self.trace.name_length = @intCast(name.len);
        self.trace.layer = layer;
        self.trace.expected = expected;
        self.trace.found = found;
        @memcpy(self.trace.name[0..name.len], name);
        // Postcondition: the refused name is stored
        assert(std.mem.eql(u8, self.trace.name_of(), name));
        return reason;
    }

    /// The name of `suffix` under `layer` — `blk.<layer>.<suffix>`, or `suffix` alone when `layer`
    /// is `layer_none`. The buffer is reused by the next lookup: the answer's own name views the
    /// shard's bytes, never this buffer.
    fn name_of(self: *Binder, layer: u32, comptime suffix: []const u8) []const u8 {
        if (layer == layer_none) return suffix; // a model-level name is the suffix itself
        const built: []const u8 = std.fmt.bufPrint(
            &self.name_buffer,
            "{s}{d}.{s}",
            .{ layer_prefix, layer, suffix },
        ) catch unreachable; // the `comptime` block above prices the longest name this can build
        assert(std.mem.startsWith(u8, built, layer_prefix)); // the prefix opens every block's name
        assert(built.len > suffix.len); // and it is real bytes, not a forgotten argument
        return built;
    }

    /// One lookup. `rows_slot` is the slot whose value the file chooses rather than the config —
    /// the row count of an embedding — and must be at least `expected[rows_slot]`; `null` prices
    /// every slot. A name that is missing and a shape that disagrees both fill `trace` first.
    fn lookup(
        self: *Binder,
        layer: u32,
        comptime suffix: []const u8,
        expected: Dims,
        rows_slot: ?u64,
    ) Error!Tensor {
        const name: []const u8 = self.name_of(layer, suffix);
        const found: Tensor = gguf_model_files.find_tensor(self.files, name) orelse
            return self.refuse(name, layer, error.MissingTensor, expected, @splat(0));
        assert(std.mem.eql(u8, found.info.name, name)); // the answer is the name that was asked for
        const actual: Dims = found.info.dimensions;
        for (0..expected.len) |slot| {
            const index: u64 = @intCast(slot);
            if (rows_slot != null and rows_slot.? == index) {
                if (actual[index] < expected[index]) {
                    return self.refuse(name, layer, error.WrongShape, expected, actual);
                }
                continue;
            }
            if (actual[index] != expected[index]) {
                return self.refuse(name, layer, error.WrongShape, expected, actual);
            }
        }
        self.tensors_bound += 1;
        return found;
    }

    /// A tensor whose every stored dimension the config prices.
    fn require(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, null);
    }

    /// A tensor whose second stored dimension is the file's own row count: at least
    /// `expected[1]` rows, more rows than the config needs being the checkpoint's business.
    fn require_rows(self: *Binder, layer: u32, comptime leaf: []const u8, dims: Dims) Error!Tensor {
        return self.lookup(layer, leaf, dims, 1);
    }

    /// The dimensions the names are priced from. `model/config.zig`'s `validate` runs before the
    /// first price below: it is the one place a `Config`'s relations and ranges are checked, and it
    /// reaches a `Config` assembled by hand, which is what `ple_rows_min` walks. Its refusals carry
    /// their own names. Then this refuses a count that is a valid config number but no valid
    /// dimension (`ShapeOutOfRange`), which covers every product of two counts and the conv sum of
    /// two products too large for one: the guard is the same one `gguf/tensor_info.zig` prices a
    /// tensor's element count with, so a config that cannot be priced never reaches a lookup.
    pub fn derived(self: *const Binder) Error!Derived {
        // Every count priced below comes out of this config, and `ple_rows_min` walks the two
        // per-head arrays at `head_count`, so the config's own bounds run before a price does.
        try model_config.validate(self.config);
        var out: Derived = .{
            .n_embd = 0,
            .hc = 0,
            .hc_dim = 0,
            .hc_lr = 0,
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
        try self.price_stream(&out);
        try self.price_attention(&out);
        try self.price_delta_net(&out);
        try self.price_experts(&out);
        try self.price_ple(&out);
        return out;
    }

    /// The residual stream's width, the hyper-connection mix's count and low rank, and
    /// `hc_dim`, that count times the stream width.
    fn price_stream(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.n_embd = try dimension_range(@intCast(config.embedding_length));
        out.hc = try dimension_range(@intCast(config.hyper_connection_count));
        out.hc_lr = try dimension_range(@intCast(config.hyper_connection_low_rank));
        out.hc_dim = try product(out.hc, out.n_embd);
    }

    /// The full-attention mixer's shapes: the two head lengths, the projections that price their
    /// columns off them, and the four-factor indexer's own two counts.
    fn price_attention(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.key_len = try dimension_range(@intCast(config.attention_key_length));
        out.value_len = try dimension_range(@intCast(config.attention_value_length));
        const heads: u64 = try dimension_range(@intCast(config.head_count));
        const heads_kv: u64 = try dimension_range(@intCast(config.head_count_kv));
        out.attn_out_rows = try product(heads, out.key_len);
        out.attn_q_columns = try product(out.attn_out_rows, 2); // `attn_q` holds `q` and `gate`
        out.attn_kv_columns = try product(heads_kv, out.key_len);
        out.attn_v_columns = try product(heads_kv, out.value_len);
        out.index_key_len = try dimension_range(@intCast(config.indexer_key_length));
        const index_heads: u64 = try dimension_range(@intCast(config.indexer_head_count));
        out.indexer_heads = index_heads;
        out.index_q_columns = try product(index_heads, out.index_key_len);
    }

    /// The recurrent mixer's shapes: the DeltaNet state's width and rank, the conv window, and
    /// the channel count the `qkv` projection and its conv share.
    fn price_delta_net(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.state_size = try dimension_range(@intCast(config.ssm_state_size));
        out.time_step_rank = try dimension_range(@intCast(config.ssm_time_step_rank));
        out.conv_kernel = try dimension_range(@intCast(config.ssm_conv_kernel));
        const groups: u64 = try dimension_range(@intCast(config.ssm_group_count));
        const key_dim: u64 = try product(out.state_size, groups);
        out.value_dim = try product(out.state_size, out.time_step_rank);
        // The sum of two stored dimensions, so past what one dimension can hold on its own.
        out.conv_columns = try dimension_range(try product(2, key_dim) + out.value_dim);
    }

    /// The MoE FFN's shapes: the router's expert count and the two stacked-expert widths.
    fn price_experts(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        out.expert_count = try dimension_range(@intCast(config.expert_count));
        out.ff_expert = try dimension_range(@intCast(config.expert_feed_forward_length));
        out.ff_shared = try dimension_range(@intCast(config.expert_shared_feed_forward_length));
    }

    /// The PLE shapes: the per-layer table's width and conv taps, and the least row count that
    /// table holds over the heads of a block.
    fn price_ple(self: *const Binder, out: *Derived) Error!void {
        const config: *const Config = self.config;
        // The two PLE counts price a dimension only for a config that declares a PLE block: a file
        // with no `qwen4exp.ple.layers` key leaves the group all zero, `validate` skips its PLE
        // guards at that zero head count, and `dimension_range` refuses a dimension of no elements.
        if (config.ple.head_count != 0) {
            out.ple_dim = try dimension_range(config.ple.embedding_length_per_layer_input);
            out.ple_conv_kernel = try dimension_range(config.ple.conv_kernel);
        }
        out.ple_rows_min = ple_rows_min(config);
        assert(out.ple_rows_min >= 1 or config.ple.head_count == 0); // the head walk found its rows
    }

    /// The model-level tensors. `token_embd` is bound first: the checkpoint has no vocabulary
    /// count in its metadata, so its own row count is what `output.weight` is priced against.
    pub fn bind_model(self: *Binder) Error!Model {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        const token_embd: Tensor = try self.require_rows(
            layer_none,
            "token_embd.weight",
            .{ d.n_embd, 1, 1, 1 },
        );
        const vocab: Dims = token_embd.info.dimensions;
        const found: Error!Tensor = self.require(layer_none, "output.weight", vocab);
        const output: Tensor = found catch |err| switch (err) {
            error.MissingTensor => token_embd, // the tied case: the embedding doubles as the output
            else => |e| return e,
        };
        const ple_table: ?Tensor = try self.bind_ple_table(&d);
        const model: Model = .{
            .token_embd = token_embd,
            .output = output,
            .hc_head_norm = try self.require(
                layer_none,
                "output_hc_norm.weight",
                .{ d.hc_dim, 1, 1, 1 },
            ),
            .hc_head_down = try self.require(
                layer_none,
                "output_hc_down.weight",
                .{ d.hc_dim, d.hc_lr, 1, 1 },
            ),
            .hc_head_up = try self.require(
                layer_none,
                "output_hc_up.weight",
                .{ d.hc_lr, d.hc_dim, 1, 1 },
            ),
            .per_layer_token_embd = ple_table,
            .output_tied = gguf_model_files.find_tensor(self.files, "output.weight") == null,
        };
        const optional: u64 = @intFromBool(self.config.ple.head_count != 0);
        // A tied `output` reuses `token_embd`'s view instead of standing on a lookup of its own,
        // so one fewer name was bound than this struct has fields.
        const tied: u64 = @intFromBool(model.output_tied);
        const bound: u64 = tensor_field_count(Model) + optional - tied;
        assert(self.tensors_bound - before == bound); // Postcondition: every lookup is counted
        // Paired with the count above: the flag it subtracted names the view `output` holds.
        assert(model.output_tied == std.mem.eql(u8, model.output.info.name, "token_embd.weight"));
        // `down` and `up` share `hc_dim`
        assert(model.hc_head_down.info.dimensions[0] == model.hc_head_up.info.dimensions[1]);
        return model;
    }

    /// `per_layer_token_embd.weight`, whose row count is the least a head of a block's
    /// PLE group prices: null exactly when `config.ple.head_count` is 0.
    fn bind_ple_table(self: *Binder, d: *const Derived) Error!?Tensor {
        if (self.config.ple.head_count == 0) return null; // the config says whether one exists
        return try self.require_rows(
            layer_none,
            "per_layer_token_embd.weight",
            .{ d.ple_dim, d.ple_rows_min, 1, 1 },
        );
    }

    /// The tensors of block `layer`, its kind taken from the config's interval. Refuses
    /// `PleLayerIsAttention` when the config injects PLE at a layer the interval makes
    /// full-attention: the checkpoint holds `ple_*` for that block and none of `indexer.*`, and a
    /// struct cannot hold both halves of that contradiction.
    pub fn bind_layer(self: *Binder, layer: u32) Error!Layer {
        const before: u64 = self.tensors_bound;
        const d: Derived = try self.derived();
        // `is_full_attention` is total: it answers `false` for every layer when the interval is 0,
        // and `from_metadata` has already refused that config (`src/model/config.zig`'s
        // `check_recurrent_layers`), so no error can come out of the interval here.
        const full: bool = model_config.is_full_attention(self.config, layer);
        if (self.config.ple.head_count != 0 and model_config.injects_ple(self.config, layer) and
            full) return error.PleLayerIsAttention;
        const ple_present: bool = self.config.ple.head_count != 0 and
            model_config.injects_ple(self.config, layer);
        const layer_struct: Layer = .{
            .index = layer,
            .kind = if (full) .attention else .delta_net,
            .hc_attn = try self.bind_hc(layer, &d, "attn"),
            .hc_ffn = try self.bind_hc(layer, &d, "ffn"),
            .mixer = if (full)
                .{ .attention = try self.bind_attention(layer, &d) }
            else
                .{ .delta_net = try self.bind_delta_net(layer, &d) },
            .ffn = try self.bind_ffn(layer, &d),
            .ple = if (ple_present) try self.bind_ple_mix(layer, &d) else null,
        };
        var bound: u64 = 2 * tensor_field_count(Hc_mix) + tensor_field_count(Ffn);
        bound += if (full) tensor_field_count(Attention) else tensor_field_count(Delta_net);
        bound += if (ple_present) tensor_field_count(Ple_mix) else 0;
        assert(self.tensors_bound - before == bound); // Postcondition: every field above was bound
        assert(layer_struct.index == layer); // and the struct says which block it is
        assert(layer_struct.hc_attn.inject.info.dimensions[1] ==
            layer_struct.hc_ffn.inject.info.dimensions[1]); // the two mixes hold the same streams
        return layer_struct;
    }

    fn bind_hc(
        self: *Binder,
        layer: u32,
        d: *const Derived,
        comptime tag: []const u8,
    ) Error!Hc_mix {
        const before: u64 = self.tensors_bound;
        const mix: Hc_mix = .{
            .norm = try self.require(
                layer,
                "hc_" ++ tag ++ "_norm.weight",
                .{ d.hc_dim, 1, 1, 1 },
            ),
            .down = try self.require(
                layer,
                "hc_" ++ tag ++ "_down.weight",
                .{ d.hc_dim, d.hc_lr, 1, 1 },
            ),
            .up = try self.require(
                layer,
                "hc_" ++ tag ++ "_up.weight",
                .{ d.hc_lr, d.hc_dim, 1, 1 },
            ),
            .inject = try self.require(
                layer,
                "hc_" ++ tag ++ "_inject.weight",
                .{ d.hc_dim, d.hc, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Hc_mix)); // four tensors per mix
        assert(mix.inject.info.dimensions[1] == d.hc); // `inject` maps to one column per stream
        // the low-rank face is shared
        assert(mix.down.info.dimensions[1] == mix.up.info.dimensions[0]);
        return mix;
    }

    fn bind_delta_net(self: *Binder, layer: u32, d: *const Derived) Error!Delta_net {
        const before: u64 = self.tensors_bound;
        const mixer: Delta_net = .{
            .qkv = try self.require(layer, "attn_qkv.weight", .{ d.n_embd, d.conv_columns, 1, 1 }),
            .gate = try self.require(layer, "attn_gate.weight", .{ d.n_embd, d.value_dim, 1, 1 }),
            .conv = try self.require(
                layer,
                "ssm_conv1d.weight",
                .{ d.conv_kernel, d.conv_columns, 1, 1 },
            ),
            .dt_bias = try self.require(layer, "ssm_dt.bias", .{ d.time_step_rank, 1, 1, 1 }),
            .alpha = try self.require(
                layer,
                "ssm_alpha.weight",
                .{ d.n_embd, d.time_step_rank, 1, 1 },
            ),
            .beta = try self.require(
                layer,
                "ssm_beta.weight",
                .{ d.n_embd, d.time_step_rank, 1, 1 },
            ),
            .a = try self.require(layer, "ssm_a", .{ d.time_step_rank, 1, 1, 1 }),
            .norm = try self.require(layer, "ssm_norm.weight", .{ d.state_size, 1, 1, 1 }),
            .out = try self.require(layer, "ssm_out.weight", .{ d.value_dim, d.n_embd, 1, 1 }),
        };
        // nine tensors, no more
        assert(self.tensors_bound - before == tensor_field_count(Delta_net));
        assert(mixer.out.info.dimensions[1] == d.n_embd); // `out` writes back into the stream
        // `qkv` and `conv` agree on the channel count
        assert(mixer.qkv.info.dimensions[1] == mixer.conv.info.dimensions[1]);
        return mixer;
    }

    fn bind_attention(self: *Binder, layer: u32, d: *const Derived) Error!Attention {
        const before: u64 = self.tensors_bound;
        const mixer: Attention = .{
            .q = try self.require(layer, "attn_q.weight", .{ d.n_embd, d.attn_q_columns, 1, 1 }),
            .k = try self.require(layer, "attn_k.weight", .{ d.n_embd, d.attn_kv_columns, 1, 1 }),
            .v = try self.require(layer, "attn_v.weight", .{ d.n_embd, d.attn_v_columns, 1, 1 }),
            .out = try self.require(
                layer,
                "attn_output.weight",
                .{ d.attn_out_rows, d.n_embd, 1, 1 },
            ),
            .q_norm = try self.require(layer, "attn_q_norm.weight", .{ d.key_len, 1, 1, 1 }),
            .k_norm = try self.require(layer, "attn_k_norm.weight", .{ d.key_len, 1, 1, 1 }),
            .index_q = try self.require(
                layer,
                "indexer.q_proj.weight",
                .{ d.n_embd, d.index_q_columns, 1, 1 },
            ),
            .index_k = try self.require(
                layer,
                "indexer.k_proj.weight",
                .{ d.n_embd, d.index_key_len, 1, 1 },
            ),
            .index_q_norm = try self.require(
                layer,
                "indexer.q_norm.weight",
                .{ d.index_key_len, 1, 1, 1 },
            ),
            .index_k_norm = try self.require(
                layer,
                "indexer.k_norm.weight",
                .{ d.index_key_len, 1, 1, 1 },
            ),
        };
        // ten tensors, no more
        assert(self.tensors_bound - before == tensor_field_count(Attention));
        assert(mixer.q.info.dimensions[1] == mixer.out.info.dimensions[0] * 2); // `out` transposed
        // `q_proj` is one `index_key_len` table per indexer head
        assert(mixer.index_q.info.dimensions[1] == mixer.index_k.info.dimensions[1] *
            d.indexer_heads);
        return mixer;
    }

    fn bind_ffn(self: *Binder, layer: u32, d: *const Derived) Error!Ffn {
        const before: u64 = self.tensors_bound;
        const ffn: Ffn = .{
            .router = try self.require(
                layer,
                "ffn_gate_inp.weight",
                .{ d.n_embd, d.expert_count, 1, 1 },
            ),
            .gate_bias = try self.require(
                layer,
                "ffn_gate_inp_shexp.weight",
                .{ d.n_embd, 1, 1, 1 },
            ),
            .gate_exps = try self.require(
                layer,
                "ffn_gate_exps.weight",
                .{ d.n_embd, d.ff_expert, d.expert_count, 1 },
            ),
            .up_exps = try self.require(
                layer,
                "ffn_up_exps.weight",
                .{ d.n_embd, d.ff_expert, d.expert_count, 1 },
            ),
            .down_exps = try self.require(
                layer,
                "ffn_down_exps.weight",
                .{ d.ff_expert, d.n_embd, d.expert_count, 1 },
            ),
            .gate_shexp = try self.require(
                layer,
                "ffn_gate_shexp.weight",
                .{ d.n_embd, d.ff_shared, 1, 1 },
            ),
            .up_shexp = try self.require(
                layer,
                "ffn_up_shexp.weight",
                .{ d.n_embd, d.ff_shared, 1, 1 },
            ),
            .down_shexp = try self.require(
                layer,
                "ffn_down_shexp.weight",
                .{ d.ff_shared, d.n_embd, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Ffn)); // eight tensors, no more
        assert(ffn.down_exps.info.dimensions[0] == d.ff_expert); // the stacked cube is transposed
        // and its `n_embd` face matches
        assert(ffn.gate_exps.info.dimensions[0] == ffn.down_exps.info.dimensions[1]);
        return ffn;
    }

    fn bind_ple_mix(self: *Binder, layer: u32, d: *const Derived) Error!Ple_mix {
        const before: u64 = self.tensors_bound;
        const mix: Ple_mix = .{
            .key = try self.require(layer, "ple_key.weight", .{ d.n_embd, d.hc_dim, 1, 1 }),
            .value = try self.require(layer, "ple_value.weight", .{ d.n_embd, d.n_embd, 1, 1 }),
            .norm_key = try self.require(layer, "ple_norm_key.weight", .{ d.hc_dim, 1, 1, 1 }),
            .norm_query = try self.require(layer, "ple_norm_query.weight", .{ d.hc_dim, 1, 1, 1 }),
            .norm_conv = try self.require(layer, "ple_norm_conv.weight", .{ d.hc_dim, 1, 1, 1 }),
            .conv = try self.require(
                layer,
                "ple_conv1d.weight",
                .{ d.ple_conv_kernel, d.hc_dim, 1, 1 },
            ),
        };
        assert(self.tensors_bound - before == tensor_field_count(Ple_mix)); // six tensors, no more
        // `value` is a square table over the stream, and the three norms price `key`'s width
        assert(mix.value.info.dimensions[1] == mix.value.info.dimensions[0]);
        assert(mix.norm_key.info.dimensions[0] == mix.key.info.dimensions[1]);
        return mix;
    }
};

/// A stored dimension must hold at least one element and no more than the element count
/// `gguf/tensor_info.zig` prices a tensor's bytes with. Units: elements.
fn dimension_range(value: u64) Error!u64 {
    if (value < 1 or value > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return value;
}

/// The product of two config counts, refused when it leaves that range: a config whose derived
/// dimension cannot be a stored one prices a tensor no checkpoint can hold. Units: elements.
fn product(a: u64, b: u64) Error!u64 {
    const wide: u128 = @as(u128, a) * @as(u128, b);
    if (wide > gguf_tensor_info.element_count_max) return error.ShapeOutOfRange;
    return @intCast(wide);
}

/// The least number of rows `per_layer_token_embd.weight` can hold: the highest
/// `head_offsets[h] + head_vocab_sizes[h]` over the heads the config declares. Units: rows. The
/// reference takes its maximum over that same sum (`src/models/qwen4exp.cpp:175`). It prices no
/// error of its own: the caller has run `model/config.zig`'s `validate`, which bounds `head_count`
/// by the length of the two arrays walked here and each half of the pair, and their sum, by
/// `model_config.ple_head_range_max` -- the `comptime` block below is what makes that bound
/// sufficient for the addition.
fn ple_rows_min(config: *const Config) u64 {
    var least: u64 = 0;
    var head: u64 = 0;
    while (head < config.ple.head_count) : (head += 1) {
        const sum: u64 = config.ple.head_offsets[head] + config.ple.head_vocab_sizes[head];
        if (sum > least) least = sum;
    }
    return least;
}

comptime {
    // Two `ple_head_range_max` halves sum inside a `u64`, and the bound sits inside the range a
    // stored dimension may hold: what `model/config.zig`'s `validate` guarantees of every head is
    // what lets `ple_rows_min` add and price without a guard of its own.
    assert(2 * model_config.ple_head_range_max < std.math.maxInt(u64));
    assert(model_config.ple_head_range_max < gguf_tensor_info.element_count_max);
}
