//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them -- which
//! mixer layer *n* runs, and the scalars of the PLE block that turns a token window into the hashed
//! n-gram embedding PLE injects. The reads are strict about types and the relations between the
//! counts are operating errors, never assertions: a wrong number here is a wrong shape everywhere.
//! Ported from src/models/qwen4exp.cpp, `llama_model_qwen4exp::load_arch_hparams`, and its array
//! reads from src/llama-model-loader.cpp, `llama_model_loader::get_arr`.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig");
const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

const Value = gguf_metadata.Value;

/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file is
/// attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
pub const Error = error{
    MissingKey, // the key is not in the file
    UnsupportedArchitecture, // general.architecture holds another name, or not a name
    InvalidValueType, // the key is there but holds the wrong kind of value
    OutOfRange, // a number, but not one this field can hold
    HeadCountNotMultiple, // head_count not tiled by head_count_kv (including head_count_kv == 0)
    TooManyExperts, // expert_used_count > expert_count
    BlockCountNotMultiple, // block_count not tiled by full_attention_interval (including 0)
    RecurrentLayersUnsupported, // the file lists its recurrent layers one by one
    FullAttentionIntervalZero, // an interval that tiles no layer at all
    PleConvKernelZero, // a PLE conv with no window reads no tap
    PleEmbeddingLengthZero, // a PLE embedding with no width holds nothing
    PleNgramSizeInvalid, // an n-gram length the PLE op does not implement
    PleHeadCountInvalid, // a PLE head count outside what its op addresses
    PleHeadCountMismatch, // head_count is not (ngram_size - 1) * heads_per_ngram
    InvalidArrayElementType, // the array under an array key holds elements of another type
    InvalidArrayLength, // the array's element count is not the count this key must hold
    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`), the prefix of every key below.
pub const architecture_name: []const u8 = "qwen4exp";

const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence asks "does this model have PLE layers at all"; `read_ple` reads it.
pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays: the rolling-hash multipliers, and each head's row offset and row count.
pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one; the interval is the rule here.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them.
pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
pub const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds: the reference reads it into
/// `rope_sections`, a `std::array<int, 4>` in `llama-hparams.h`. Units: sections.
pub const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. Units: layers.
pub const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address; the row index it computes is signed 32-bit.
pub const ple_head_range_max: u64 = std.math.maxInt(i32);

/// The element type an array key must declare for a field of Zig type `T`.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: it substitutes the EOS id this very table reads one row above.
const Ple_key_read = struct {
    field: []const u8,
    key: []const u8,
    optional: bool = false,
};

pub const ple_key_reads = [_]Ple_key_read{
    .{ .field = "ngram_size", .key = "qwen4exp.ple.ngram_size" },
    .{ .field = "heads_per_ngram", .key = "qwen4exp.ple.heads_per_ngram" },
    .{ .field = "conv_kernel", .key = "qwen4exp.ple.conv_kernel" },
    .{ .field = "eos_token_id", .key = "qwen4exp.ple.eos_token_id" },
    .{ .field = "image_token_id", .key = "qwen4exp.ple.image_token_id", .optional = true },
    .{
        .field = "embedding_length_per_layer_input",
        .key = "qwen4exp.embedding_length_per_layer_input", // the width of a PLE embedding
    },
};

/// One metadata key and the `Config` field it fills. The pair is written as a row rather than
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`.
const Key_read = struct { field: []const u8, key: []const u8 };

pub const key_reads = [_]Key_read{
    .{ .field = "block_count", .key = "qwen4exp.block_count" },
    .{ .field = "context_length", .key = "qwen4exp.context_length" },
    .{ .field = "embedding_length", .key = "qwen4exp.embedding_length" },
    .{ .field = "head_count", .key = "qwen4exp.attention.head_count" },
    .{ .field = "head_count_kv", .key = "qwen4exp.attention.head_count_kv" },
    .{ .field = "attention_key_length", .key = "qwen4exp.attention.key_length" },
    .{ .field = "attention_value_length", .key = "qwen4exp.attention.value_length" },
    .{ .field = "layer_norm_rms_epsilon", .key = "qwen4exp.attention.layer_norm_rms_epsilon" },
    .{ .field = "rope_dimension_count", .key = "qwen4exp.rope.dimension_count" },
    .{ .field = "rope_dimension_sections", .key = "qwen4exp.rope.dimension_sections" },
    .{ .field = "rope_freq_base", .key = "qwen4exp.rope.freq_base" },
    .{ .field = "expert_count", .key = "qwen4exp.expert_count" },
    .{ .field = "expert_used_count", .key = "qwen4exp.expert_used_count" },
    .{ .field = "expert_feed_forward_length", .key = "qwen4exp.expert_feed_forward_length" },
    .{
        .field = "expert_shared_feed_forward_length",
        .key = "qwen4exp.expert_shared_feed_forward_length",
    },
    .{ .field = "full_attention_interval", .key = "qwen4exp.full_attention_interval" },
    .{ .field = "ssm_conv_kernel", .key = "qwen4exp.ssm.conv_kernel" },
    .{ .field = "ssm_state_size", .key = "qwen4exp.ssm.state_size" },
    .{ .field = "ssm_group_count", .key = "qwen4exp.ssm.group_count" },
    .{ .field = "ssm_time_step_rank", .key = "qwen4exp.ssm.time_step_rank" },
    .{ .field = "ssm_inner_size", .key = "qwen4exp.ssm.inner_size" },
    .{ .field = "hyper_connection_count", .key = "qwen4exp.hyper_connection.count" },
    .{ .field = "hyper_connection_low_rank", .key = "qwen4exp.hyper_connection.low_rank" },
    .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
    .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
    .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
    .{ .field = "ple", .key = key_ple_layers },
};

/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects,
/// at the layers the `qwen4exp.ple.layers` array names. A file with no such key has no PLE at all
/// and this group is all zeroes; `head_count` is zero exactly then, because `check_ple_counts`
/// refuses a declared block with no heads. Every count is bounded by `src/ops/ple_rows.zig`.
pub const Ple = struct {
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    conv_kernel: u32 = 0,
    eos_token_id: u32 = 0,
    image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0,
    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`. Zero says no PLE block.
    /// `read_ple` stores that product; `validate` refuses a hand-built group whose count differs.
    head_count: u32 = 0,
    /// The one layer index the `qwen4exp.ple.layers` array holds; 0 says the file declares none.
    layers: u32 = 0,
    /// One entry per n-gram position: the rolling-hash multiplier; past `ngram_size`, all zero.
    layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
    /// Per head: the first row of that head's hashed-embedding table and its row count, both
    /// `uint64` in the file. `check_ple_head_ranges` refuses a pair the `int32` row index cannot
    /// hold, so a later op can narrow them without re-checking; slots past `head_count` are zero.
    head_offsets: [ple_head_count_max]u64 = @splat(0),
    head_vocab_sizes: [ple_head_count_max]u64 = @splat(0),
};

comptime {
    // The two per-head fields are sized to one bound, which `check_ple_head_ranges` indexes alike.
    const no_ple: Ple = std.mem.zeroes(Ple);
    assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);
    assert(no_ple.head_offsets.len == ple_head_count_max); // the cap `validate` bounds by
}

/// Which kind of mixer one layer runs -- the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset.
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: only `from_metadata` fills every one, and a `Config` assembled by hand owes its
/// holder a `validate` call before any consumer indexes an array by one of these counts.
pub const Config = struct {
    block_count: u32,
    context_length: u32,
    embedding_length: u32,
    head_count: u32,
    head_count_kv: u32,
    attention_key_length: u32,
    attention_value_length: u32,
    layer_norm_rms_epsilon: f32,
    rope_dimension_count: u32,
    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`. Their
    /// sum, 32, is half the `rope_dimension_count` of 64 this file reads; nothing checks that sum.
    rope_dimension_sections: [rope_section_count]i32,
    rope_freq_base: f32,
    expert_count: u32,
    expert_used_count: u32,
    expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32,
    full_attention_interval: u32,
    ssm_conv_kernel: u32,
    ssm_state_size: u32,
    ssm_group_count: u32,
    ssm_time_step_rank: u32,
    ssm_inner_size: u32,
    hyper_connection_count: u32,
    hyper_connection_low_rank: u32,
    indexer_head_count: u32,
    indexer_key_length: u32,
    indexer_top_k: u32,
    /// The PLE block, read as one group; the `ple` row of `key_reads` carries its gate key.
    ple: Ple,
};

/// The `Config` this file declares: architecture checked first, then one read per `Config` field in
/// field order, then the relations between them -- a wrong architecture answers before a missing
/// key is noticed. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`, so a struct field with no row reads an
    // out-of-bounds row -- a compile error, never an `undefined` field.
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader; another type fails the assignment below.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                // order, so the row that fills `block_count` has to come before the `ple` row.
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            var sections: Rope_sections = undefined;
            try get_int_array(file, read.key, i32, &sections, rope_section_count);
            @field(&config, name) = sections;
        } else if (field_type == f32) {
            @field(&config, name) = try get_f32(file, read.key);
        } else {
            @field(&config, name) = try get_u32(file, read.key);
        }
    }
    try validate(&config); // the one place a `Config`'s counts are bounded
    assert(info.field_names.len == key_reads.len);
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name: a
/// wrong or non-string value is `UnsupportedArchitecture`, because the key *is* there.
fn check_architecture(file: *const gguf.File) Error!void {
    const value: Value = gguf.find_metadata(file, key_general_architecture) orelse
        return error.MissingKey;
    const name: []const u8 = switch (value) {
        .string => |v| v,
        else => return error.UnsupportedArchitecture, // a number under this key is not a name
    };
    if (!std.mem.eql(u8, name, architecture_name)) return error.UnsupportedArchitecture;
    assert(name.len == architecture_name.len); // Paired: only an exact match gets this far.
    assert(std.mem.eql(u8, architecture_name, "qwen4exp")); // The constant's value, as a literal.
}

/// A file that names its recurrent layers one by one is one this runtime cannot honour: the
/// interval is the rule here, and the reference lets the list win wherever both keys are present.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks look for different keys, and both name this architecture.
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every zero default is a rejection.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the reference substitutes
            // the EOS id this table reads one row above.
            const image: ?Value = gguf.find_metadata(file, read.key);
            if (image == null) {
                @field(&ple, read.field) = ple.eos_token_id; // the row above, as the reference does
            } else {
                @field(&ple, read.field) = try get_u32(file, read.key);
            }
        } else {
            @field(&ple, read.field) = try get_u32(file, read.key);
        }
    }
    try check_ple_lengths(&ple);
    ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The gate key is read again here, as the array it is: the check above only asked whether
    // it exists. The two per-head ranges are not checked here: `validate` takes the `Config`.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange;
    }
    ple.layers = @intCast(layers[0]); // both halves of the guard above ran first
    assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.

    const mult = &ple.layer_multipliers;
    try get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size);
    try get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count);
    try get_int_array(file, key_ple_head_vocab_sizes, u64, &ple.head_vocab_sizes, ple.head_count);
    return ple;
}

/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, a
/// size past it, or a pair whose sum passes it, names a table this runtime cannot address. Each
/// half is bounded before the sum is taken because `+` on a `u64` traps on overflow, and the bound
/// is `ple_head_range_max` rather than `maxInt(u32)` because the row index is signed.
fn check_ple_head_ranges(ple: *const Ple) Error!void {
    // Precondition: the count the walk runs to is bounded by the two fields' own length.
    assert(ple.head_count <= ple.head_offsets.len);
    for (0..ple.head_count) |index| {
        const offset: u64 = ple.head_offsets[index];
        const size: u64 = ple.head_vocab_sizes[index];
        if (size == 0 or offset > ple_head_range_max or size > ple_head_range_max or
            offset + size > ple_head_range_max)
        {
            return error.PleHeadRangeInvalid; // Before any op addresses a row it cannot reach.
        }
    }
}

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards in
/// order: the key must exist, then it must hold an array, then the array's element type, then the
/// element count must be exactly `count`; nothing is decoded before all four hold. A scalar under
/// an array key is `InvalidValueType`. The slots from `count` on are zeroed.
pub fn get_int_array(
    file: *const gguf.File,
    key: []const u8,
    comptime T: type,
    out: []T,
    count: u64,
) Error!void {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    if (value != .array) return error.InvalidValueType; // a scalar or a string under an array key
    const array: gguf_metadata.Array = value.array;
    if (array.element_type != array_element_type(T)) return error.InvalidArrayElementType;
    if (array.count != count) return error.InvalidArrayLength; // neither more nor fewer elements
    // Precondition: the field holds every element the count may carry.
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times count.
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
/// other. The reference aborts the process for an index at or past `n_layer_all`; here such an
/// index answers false, because a file whose index is out of range never gets this far: `read_ple`
/// refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by hand, so nothing asserts.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
    return layer == config.ple.layers;
}

/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
/// block makes, each a rejection naming its own key. A key the file leaves out is `MissingKey`.
fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    assert(ple.embedding_length_per_layer_input > 0);
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`, and the two
/// bounds it has to land inside. The n-gram size is checked **before** the product: the reference
/// derives first, and there an n-gram of 0 wraps the subtraction into a huge count.
fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32 {
    if (ngram_size < 2 or ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;
    const heads: u64 = @as(u64, ngram_size - 1) * @as(u64, heads_per_ngram);
    if (heads == 0 or heads > ple_head_count_max) return error.PleHeadCountInvalid;
    const head_count: u32 = @intCast(heads);
    assert(@as(u64, head_count) == heads); // Postcondition: the narrowing to `u32` lost nothing.
    assert(heads % @as(u64, ngram_size - 1) == 0); // Invariant: the heads split into whole n-grams.
    return head_count;
}

/// The `u32` under `key`, from any of the eight GGUF integer types. Guards in order: the key must
/// exist, then its type must be an integer, then the value must fit a `u32` -- the bound is on the
/// widened value, **before** any narrowing, so truncation cannot smuggle a large number past it.
fn get_u32(file: *const gguf.File, key: []const u8) Error!u32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const widened: u64 = switch (value) {
        .uint8 => |v| v,
        .uint16 => |v| v,
        .uint32 => |v| v,
        .uint64 => |v| v,
        .int8 => |v| try widen_signed(i8, v),
        .int16 => |v| try widen_signed(i16, v),
        .int32 => |v| try widen_signed(i32, v),
        .int64 => |v| try widen_signed(i64, v),
        else => return error.InvalidValueType, // bool, string, array, float32, float64: no count
    };
    if (widened > std.math.maxInt(u32)) return error.OutOfRange; // Before any narrowing.
    const count: u32 = @truncate(widened);
    assert(@as(u64, count) == widened); // The narrowing lost no bit.
    assert(widened <= 4_294_967_295); // The bound as a literal, not as the guard above.
    return count;
}

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and `@intCast`
/// of a negative is undefined rather than an error, so the sign is checked as an operating error.
fn widen_signed(comptime T: type, value: T) Error!u64 {
    comptime {
        assert(@typeInfo(T) == .int); // Only the four signed GGUF types reach this.
        assert(@typeInfo(T).int.signedness == .signed); // Paired: unsigned never widens here.
    }
    if (value < 0) return error.OutOfRange; // Before the cast: a negative one is UB.
    const widened: u64 = @intCast(value);
    assert(widened <= std.math.maxInt(i64)); // Postcondition: non-negative, sign-extended.
    return widened;
}

/// The `float32` under `key`, strictly: an integer or a `float64` under a float key is refused
/// rather than converted, and a zero, negative, NaN or infinite value is `OutOfRange`.
fn get_f32(file: *const gguf.File, key: []const u8) Error!f32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const number: f32 = switch (value) {
        .float32 => |v| v,
        else => return error.InvalidValueType, // only float32 is a hyperparameter here
    };
    if (!(number > 0.0) or !std.math.isFinite(number)) return error.OutOfRange;
    assert(number > 0.0); // Postcondition, paired with the guard above.
    assert(std.math.isFinite(number)); // Paired: the other half of the same guard.
    return number;
}

/// Every relation and range a `Config` must satisfy, in the one place they are checked. All
/// operating errors, never assertions: a `Config` from a corrupt file is bad input, and a caller
/// that assembles one by hand can put any number in it, so a consumer that indexes an array by a
/// config count relies on this having run. The three `u32` relations come first: a `Config` that
/// declares no PLE block returns at its zero head count and still has to satisfy them.
pub fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
    const ple: *const Ple = &config.ple;
    if (ple.head_count == 0) return; // no PLE block: the marker every consumer reads
    try check_ple_lengths(ple);
    if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) {
        return error.PleNgramSizeInvalid;
    }
    if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;
    // The count is the one the two factors the file declares derive, so this guard is a hand-built
    // `Config`'s. The product is taken in `u64` because `*` on a `u32` traps.
    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
    if (ple.layers >= config.block_count) return error.PleLayerOutOfRange; // a layer of this model
    try check_ple_head_ranges(ple);
    assert(ple.head_count <= ple.head_offsets.len);
    assert(ple.layers < config.block_count); // Paired with the guard, in the field's own width.
    assert(ple.ngram_size <= ple.layer_multipliers.len); // the other array these counts price
    assert(ple.head_count == derived); // Paired with the guard that compared the product.
}

/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**: a
/// `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it would
/// stop the process instead of reporting it.
fn divides(count: u32, group: u32) bool {
    if (group == 0) return false; // Before the division below.
    const groups: u32 = count / group;
    assert(groups <= count); // Groups of at least one never outnumber the total.
    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
    return groups * group == count; // Exact tiling, nothing left over.
}

/// Which kind of mixer `layer` runs, as a value rather than a `bool`; `layer` is zero-based. An
/// interval of 0 is refused, not answered `.delta_net`, because `validate` rules it out.
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
    return if (is_full_attention(config, layer)) .attention else .delta_net;
}

/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be `maxInt(u32)`
/// and a `u32` `+ 1` there would panic; the interval is zero-checked because a `Config` can be
/// assembled by hand as well as by `from_metadata`.
pub fn is_full_attention(config: *const Config, layer: u32) bool {
    const interval: u64 = config.full_attention_interval;
    if (interval == 0) return false; // No interval divides; refuse rather than trap.
    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer.
    assert(ordinal > @as(u64, layer)); // Cannot wrap: one bit wider than `layer`.
    const group: u64 = ordinal % interval;
    assert(group < interval); // A real remainder, for a non-zero interval.
    return group == 0;
}
