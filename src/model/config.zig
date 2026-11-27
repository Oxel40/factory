//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the questions every later layer asks of them — which
//! mixer layer *n* runs, a full-attention one or a DeltaNet one, and the scalars of the PLE block
//! that turns a token window into the hashed n-gram embedding PLE injects. Everything above this
//! file gets its shapes from here, so
//! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
//! relations between the counts are checked as operating errors, never asserted.
//!
//! `general.architecture` is checked **before** any hyperparameter is read, because a file for
//! another architecture may hold these same keys with meanings that do not apply here: refusing
//! has to come first, not after the hyperparameter keys happened to parse. The architecture key is
//! the only one read here that carries no `qwen4exp.` prefix (`docs/GGUF.md`, "Metadata").
//!
//! Integer keys may hold any of the eight GGUF integer types — the format does not fix which, and
//! this repository has seen the same key written `uint32` by one writer and `int32` by another —
//! so `get_u32` widens every one to `u64` and range-checks it before narrowing. Float keys are
//! strict `float32`, which is what the real file holds; rounding a `float64` down into a count
//! would invent a hyperparameter the file never declared.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture writer
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width
const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

const Value = gguf_metadata.Value;

/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file
/// is attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
/// One name per reason, so a caller can tell a missing key from a wrong kind of value.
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
    InvalidArrayElementType, // the array under an array key holds elements of another type
    InvalidArrayLength, // the array's element count is not the count this key must hold
    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus
/// a dot, which is why the name is a constant rather than a literal inside `check_architecture`.
pub const architecture_name: []const u8 = "qwen4exp";

/// The architecture key, the one key `from_metadata` reads that carries no architecture prefix.
const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence is the question "does this model have PLE layers at all".
/// `from_metadata` asks only whether the key is in the file, and `read_ple` reads the one layer
/// index it holds. The reference asks the same question before it reads any of the scalars below:
/// it counts the array (`src/models/qwen4exp.cpp:69-70`) and enters the block only when the count
/// is above zero.
const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays the reference reads after the scalars: the rolling-hash multipliers, and
/// the per-head offset and size of each head's hashed-embedding table. The reference reads them
/// with its array reader, which compares the element count against the length it asked for
/// (`src/llama-model-loader.cpp:375-381`); the length of each comes from a count read above it.
const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one. The interval is the rule this runtime
/// uses, and the reference lets this list win wherever both keys are present
/// (`src/models/qwen4exp.cpp:128`), so a file that carries it is refused rather than half-read.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them: a `Config` whose PLE counts fall
/// outside them describes a block this runtime cannot address.
const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds. The reference reads it into a
/// `std::array<int, 4>` and requires exactly that length
/// (`src/llama-hparams.h:164`, `src/models/qwen4exp.cpp:31`). Units: sections.
const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. The reference loops the array but refuses
/// a second PLE layer (`src/models/qwen4exp.cpp:73-77`), so this runtime reads one. Units: layers.
const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address. The reference narrows the file's `uint64`
/// offset and size to a `uint32` row index and rejects a pair that does not fit
/// (`src/models/qwen4exp.cpp:115-124`), so a pair has to stay inside a signed 32-bit range.
/// Units: vocabulary rows.
const ple_head_range_max: u64 = std.math.maxInt(i32);

/// The element type an array key must declare for a field of Zig type `T`: `int32` for the two
/// index arrays, `uint64` for the three value arrays. Any other element type is
/// `InvalidArrayElementType`, never a conversion.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: the optional row is the one the reference marks optional because "files written
/// before this key fall back to the EOS token" (`src/models/qwen4exp.cpp:89-90`), and the fallback
/// below substitutes the EOS id this very table reads one row above it.
const Ple_key_read = struct {
    field: []const u8,
    key: []const u8,
    optional: bool = false,
};

const ple_key_reads = [_]Ple_key_read{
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
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
/// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
/// reads one row per `Config` field, in field order; a field with no row here is a compile error.
const Key_read = struct { field: []const u8, key: []const u8 };

const key_reads = [_]Key_read{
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
    // The PLE group's gate: the only row that does not name a `u32` or `f32` field, because the
    // group is read behind this key's presence and its value is never looked at.
    .{ .field = "ple", .key = key_ple_layers },
};

/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects.
/// The reference injects it at the layers the `qwen4exp.ple.layers` array names, and refuses a list
/// of more than one (`src/models/qwen4exp.cpp:73-77`); this file reads only that array's presence,
/// so the group is read for any file that carries the key. A file with no such key has no PLE at
/// all, and this group is all zeroes; `head_count` is zero exactly then, because
/// `check_ple_counts` refuses a declared block with no heads. Every count is bounded by what
/// `src/ops/ple_rows.zig` addresses. Every field defaults to zero: that is what a `Ple` assembled
/// field by field carries, and the same starting point `read_ple` gives the struct before it reads
/// any key.
pub const Ple = struct {
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    conv_kernel: u32 = 0,
    eos_token_id: u32 = 0,
    image_token_id: u32 = 0,
    embedding_length_per_layer_input: u32 = 0,
    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`, which the reference derives the
    /// same way (`src/models/qwen4exp.cpp:95`). Zero says the file declared no PLE block.
    head_count: u32 = 0,
    /// The one layer index the `qwen4exp.ple.layers` array holds, 0 when the file declares no PLE
    /// block. The reference loops that array but refuses a second entry
    /// (`src/models/qwen4exp.cpp:73-77`), and rejects an index outside `0 .. n_layer_all - 1`
    /// (`:79-81`); `read_ple` does both, so this field is always a layer of this model.
    layers: u32 = 0,
    /// One entry per n-gram position: the multiplier of the rolling hash
    /// (`src/models/qwen4exp.cpp:104,108`). Slots past `ngram_size` are zero.
    layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
    /// Per head: the first row of that head's hashed-embedding table, and how many rows it holds
    /// (`src/models/qwen4exp.cpp:105-106`). The file holds both as `uint64`;
    /// `check_ple_head_ranges` refuses a pair that does not fit the `int32` row index the gather
    /// computes (`:115-124`), so a later op can narrow them without re-checking. Slots past
    /// `head_count` are zero.
    head_offsets: [ple_head_count_max]u64 = @splat(0),
    head_vocab_sizes: [ple_head_count_max]u64 = @splat(0),
};

comptime {
    // The two per-head fields hold one entry per head, alike in length, because both are sized to
    // the same bound: the walk in `check_ple_head_ranges` reads them at one and the same index.
    // The length is a fact of the field types, so the compiler checks it and no input can.
    const no_ple: Ple = std.mem.zeroes(Ple);
    assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);
}

/// Which kind of mixer one layer runs — the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset (`src/models/qwen4exp.cpp:127-134`).
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: a `Config` only ever comes out of `from_metadata`, which requires every key the
/// table holds and runs `validate` over the three `u32` relations. Nothing is derived except the
/// PLE group's head count, whose two factors the file does declare, so every later layer reads
/// what the file said.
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
    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`
    /// (`src/models/qwen4exp.cpp:31`). Their sum, 32, is half the `rope_dimension_count` of 64 this
    /// file reads; the runtime that applies them is a later task, and nothing here checks that sum.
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

/// The `Config` this file declares: architecture checked first, then one read per `Config` field
/// in field order, then the relations between them. The function owns no check of its own — every
/// guard lives in the helper it belongs to, so the order of the guards is the order of the calls
/// here: a wrong architecture answers before a missing key is noticed, and a value no `u32` holds
/// is refused before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    // Zig 0.17 gives the field names and the field types as two parallel arrays of `@typeInfo`.
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`. The walk is over the fields, so a struct field
    // with no row is an out-of-bounds row -- a compile error, never an `undefined` field -- and the
    // test below names each row's field to catch a row put at the wrong index.
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader: `f32` goes to `get_f32`, every other field the
        // struct holds today is a count and goes to `get_u32`. A field of another type -- a future
        // array key such as a `[4]u32` -- is refused at the assignment below, where the value the
        // reader hands back no longer fits the field, and that is where a new reader goes. The one
        // field that is neither is the `Ple` group: its row names the key that opens a whole block.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                // order, so the row that fills `block_count` has to come before the `ple` row.
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            // The one array key outside the PLE block. Its length is the field's own, so a file
            // with three or five sections is refused rather than half-read.
            var sections: Rope_sections = undefined;
            try get_int_array(file, read.key, i32, &sections, rope_section_count);
            @field(&config, name) = sections;
        } else if (field_type == f32) {
            @field(&config, name) = try get_f32(file, read.key);
        } else {
            @field(&config, name) = try get_u32(file, read.key);
        }
    }
    try validate(&config);
    // Postcondition: the walk read one key for every row of the table, in field order.
    assert(info.field_names.len == key_reads.len);
    // Reaching here means every row of the table and the architecture key were found in the file.
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name.
/// A wrong or non-string architecture is `UnsupportedArchitecture` rather than `MissingKey`: the
/// key *is* there, the file is just not for this runtime.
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

/// A file that names its recurrent layers one by one is a file this runtime cannot honour: the
/// interval is the rule here, and the reference lets the list override the interval wherever both
/// are present (`src/models/qwen4exp.cpp:128`). The check runs after the architecture and
/// before a single hyperparameter, so the refusal does not depend on the rest of the metadata.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks of this file must look for two different keys, and both of them must
    // name this architecture: change either constant and one of these two fires.
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every key of the block is an integer;
/// the reference reads the same six (`src/models/qwen4exp.cpp:85-91`) and turns every zero default
/// into a rejection (`:92-93`), which is what `check_ple_lengths` and `check_ple_counts` do here.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the EOS id read one row
            // above is what the reference substitutes for it.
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
    // Postcondition: the block fits the op the layer will call -- the two limits the checks above
    // each refused outside of.
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The four arrays, in the order the reference reads them
    // (`src/models/qwen4exp.cpp:71,104-106`), each with the length its own count prices. The gate
    // key is read again here, as the array it is: the check above only asked whether it exists.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange; // the reference's own bound (`qwen4exp.cpp:79-81`)
    }
    ple.layers = @intCast(layers[0]); // both halves of the guard above ran first
    assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.

    const mult = &ple.layer_multipliers;
    try get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size);
    try get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count);
    try get_int_array(file, key_ple_head_vocab_sizes, u64, &ple.head_vocab_sizes, ple.head_count);
    try check_ple_head_ranges(&ple);
    return ple;
}

/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, a
/// size past it, or a pair whose sum passes it, names a table this runtime cannot address
/// (`src/models/qwen4exp.cpp:115-124`, where the reference narrows both `uint64` to a `uint32` row
/// index and rejects what does not fit, its size test at `:118` running before the sum at `:119`).
/// Each half is bounded on its own before the sum is taken because `+` on a `u64` traps on
/// overflow: a size past the bound answers this error rather than a panic. The bound is
/// `ple_head_range_max` rather than `maxInt(u32)`: the row index is signed.
fn check_ple_head_ranges(ple: *const Ple) Error!void {
    // Precondition: the count the walk runs to is bounded by the number the fields' own length is
    // sized to, one number named in two places -- `src/ops/ple_rows.zig` and `Ple` above.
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

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards
/// in order: the key must exist, then it must hold an array, then the array's element type must be
/// the one this key holds, then the element count must be exactly `count` -- the reference
/// compares the length and refuses a mismatch rather than filling the first slots
/// (`src/llama-model-loader.cpp:375-381`). Nothing is decoded before all four hold. A scalar under
/// an array key is `InvalidValueType`, the answer the scalar readers give an array. The slots from
/// `count` on are zeroed, so a caller that walks the whole field stops where the file stops.
fn get_int_array(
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
    // Precondition: the field holds every element the count may carry. The bound comes from
    // `src/ops/ple_rows.zig` and the field's length from `Ple` above, two owners of one number.
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times its
    // count, so every element slice below sits inside the file. The count guard above is what makes
    // the payload's own length the length this call reads.
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
/// other: the reference sets its `is_ple_impl` bit for the layers of that array
/// (`src/models/qwen4exp.cpp:78-83`) and `is_ple` answers from that bitset
/// (`src/llama-hparams.cpp:277-283`), where an index at or past `n_layer_all` aborts the process.
/// Here such an index answers false, and a file whose layer index is out of range never reaches
/// this function: `read_ple` refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by
/// hand as well as by `from_metadata`, so nothing here asserts -- the shape of
/// `is_full_attention`.
pub fn injects_ple(config: *const Config, layer: u32) bool {
    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
    return layer == config.ple.layers;
}

/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
/// block makes (`src/models/qwen4exp.cpp:92-93`, each a rejection naming its own key). A key the
/// file leaves out is `MissingKey` from the read above, before either guard here.
fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    // Paired with the other guard of this function.
    assert(ple.embedding_length_per_layer_input > 0);
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`
/// (`src/models/qwen4exp.cpp:95`), and the two bounds it has to land inside. The n-gram size is
/// checked **before** the product: the reference derives first (`:95`) and bounds after (`:97`,
/// `:100`), so there an n-gram of 0 wraps the subtraction into a huge count, where here the same
/// subtraction would stop the process. The product is taken wide, so `heads_per_ngram` cannot
/// overflow it either.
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
/// exist, then its type must be an integer, then the value must fit a `u32` — the bound is
/// on the widened value, **before** any narrowing, so truncation can never smuggle a too-large
/// number past it. A negative signed value is `OutOfRange` at `widen_signed`, before the bound.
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

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and
/// `@intCast` of a negative is undefined rather than an error, so the sign is checked as an
/// operating error first: a negative count is corrupt input, not a programmer error.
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
/// rather than converted. Both hyperparameters of this kind are positive and finite in the
/// models this runtime loads, so a zero, negative, NaN or infinite one is `OutOfRange`.
/// The test `!(number > 0.0)` catches NaN on the same line as zero and the negatives.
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

/// Checks the three relations every `Config` must satisfy. All operating errors, never
/// assertions: a `Config` from a corrupt file is bad input, and the caller has to be told which
/// relation broke.
fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
}

/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**:
/// a `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it
/// would stop the process instead of reporting it. Multiplication replaces `%` so the remainder
/// question is asked in the direction the model uses: `count` split into `groups` of `group`.
fn divides(count: u32, group: u32) bool {
    if (group == 0) return false; // Before the division below.
    const groups: u32 = count / group;
    assert(groups <= count); // Groups of at least one never outnumber the total.
    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
    return groups * group == count; // Exact tiling, nothing left over.
}

/// Which kind of mixer `layer` runs: the same answer `is_full_attention` gives, as a value rather
/// than a `bool`, and the same recurrence `(layer + 1) % full_attention_interval == 0`
/// (`src/models/qwen4exp.cpp:128-133`). `layer` is a zero-based index, not a one-based count —
/// the `+ 1` inside `is_full_attention` is what turns it into one. An interval of 0 is refused here
/// rather than answered `.delta_net`, because `validate` rules it out of every `Config` this file
/// hands back and an interval that tiles nothing has no kind to name.
pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
    return if (is_full_attention(config, layer)) .attention else .delta_net;
}

/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be
/// `maxInt(u32)` and a `u32` `+ 1` there would panic; the interval is zero-checked because a
/// `Config` can be assembled by hand, not only by `from_metadata`.
pub fn is_full_attention(config: *const Config, layer: u32) bool {
    const interval: u64 = config.full_attention_interval;
    if (interval == 0) return false; // No interval divides; refuse rather than trap.
    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer.
    assert(ordinal > @as(u64, layer)); // Cannot wrap: one bit wider than `layer`.
    const group: u64 = ordinal % interval;
    assert(group < interval); // A real remainder, for a non-zero interval.
    return group == 0;
}

// ---------------------------------------------------------------------------
// Tests: a GGUF fixture with one entry per key of `key_reads` and of `ple_key_reads`, plus the
// architecture key, built
// by this repository's own writer. Each test declares its own `fixture_buffer_bytes` buffer and
// keeps it alive as long as it holds the `File`: `gguf.parse` copies no bytes, so every key and
// string value it hands back is a view into that buffer.
// ---------------------------------------------------------------------------

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate. Sharing `key_reads` between this table and the reads above would
/// move a typo in a row to both sides at once, and every test below would still pass while the
/// real file's keys went unread. The comptime block below is what keeps the two tables aligned.
const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
/// and one row per key of `ple_key_reads`, holding the values dumped out of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them `uint32` or
/// `float32` in the real file, as `docs/ROADMAP.md` records them. The two rows whose value here is
/// not the value the real file holds are marked below.
const fixture_specs = [_]Spec{
    .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
    .{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.context_length", .value = .{ .uint32 = 262_144 } },
    .{ .key = "qwen4exp.embedding_length", .value = .{ .uint32 = 2_560 } },
    .{ .key = "qwen4exp.attention.head_count", .value = .{ .uint32 = 24 } },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .uint32 = 2 } },
    .{ .key = "qwen4exp.attention.key_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.value_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = .{ .float32 = 1e-6 } },
    .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .uint32 = 64 } },
    .{ .key = "qwen4exp.rope.freq_base", .value = .{ .float32 = 1e7 } },
    .{ .key = "qwen4exp.expert_count", .value = .{ .uint32 = 512 } },
    .{ .key = "qwen4exp.expert_used_count", .value = .{ .uint32 = 10 } },
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.full_attention_interval", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.state_size", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.ssm.group_count", .value = .{ .uint32 = 16 } },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.ssm.inner_size", .value = .{ .uint32 = 6_144 } },
    .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .uint32 = 320 } },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .uint32 = 2_048 } },
    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .uint32 = 3 } },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .uint32 = 8 } },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .uint32 = 248_044 } },
    // The other row whose value here is not the real file's. What is written is the end-of-text id
    // plus one, so the id read from this key and the id the fallback substitutes can never be
    // mistaken for each other, and the fallback test leaves this key out to run the case the
    // reference marks optional.
    .{ .key = "qwen4exp.ple.image_token_id", .value = .{ .uint32 = 248_045 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .uint32 = 160 } },
};

/// One array row of the fixture: the key, and the file's own elements typed. They live in their
/// own table because `Value`'s array payload is raw bytes, while the five array keys of the real
/// file hold `int32` (the two index arrays) or `uint64` (the three value arrays) — and the element
/// type of the row is exactly the thing `get_int_array`'s guard is about, so a row states it.
const Array_spec = struct { key: []const u8, elements: Array_elements };
const Array_elements = union(enum) {
    int32_array: []const i32,
    uint64_array: []const u64,
};

/// The five array rows, in the order the reader asks for them. Every value is the value shard 1 of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` holds there, read back with the
/// product's own parser: four `int32` sections whose sum, 32, is half the `rope.dimension_count`
/// above, one layer index, `ngram_size` multipliers, and `head_count` offsets and sizes.
const array_specs = [_]Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &.{ 11, 11, 10, 0 } },
    },
    .{ .key = "qwen4exp.ple.layers", .elements = .{ .int32_array = &.{1} } },
    .{
        .key = "qwen4exp.ple.layer_multipliers",
        .elements = .{ .uint64_array = &.{
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_offsets",
        .elements = .{ .uint64_array = &.{
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_vocab_sizes",
        .elements = .{ .uint64_array = &.{
            20_000_003,
            20_000_023,
            20_000_033,
            20_000_047,
            20_000_059,
            20_000_063,
            20_000_069,
            20_000_077,
            20_000_081,
            20_000_093,
            20_000_107,
            20_000_147,
            20_000_153,
            20_000_159,
            20_000_161,
            20_000_171,
        } },
    },
};

/// How to vary the fixture: drop one entry, or write a different value under one entry. Both name
/// keys by literal string, and both are `null` in the default, which is the real model's file.
const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
    added_key: ?[]const u8 = null, // a key the table above does not hold, written after its rows
    added_value: Value = .{ .uint32 = 0 },
    // One row of `array_specs` written differently from the file: `broken_array_key` names the
    // row and `broken_array` says how. Those are the ways an array can disagree with what the rest
    // of the file declares -- the type its elements are, the count they must be, and the value of
    // one element this runtime has to address.
    broken_array_key: ?[]const u8 = null,
    broken_array: Broken_array = .{ .element_count = 0 },
    broken_array_key2: ?[]const u8 = null,
    broken_array2: Broken_array = .{ .element_count = 0 },
};

/// How `broken_array_key`'s row differs from the file's. `element_at`'s value is `i64` so a test
/// write a negative layer index as easily as a row index past the bound; the row's own type bounds
/// it, asserted where the value is applied.
const Broken_array = union(enum) {
    wrong_element_type, // the count the key prices, at the other array type's width
    element_type_at_count: u64, // that other type, at exactly this many elements
    element_count: u64, // exactly this many elements, whatever the file's counts imply
    element_at: Element_at, // the file's own elements, one of them rewritten
};

/// One element of an array row, named by index and rewritten to `value`. Units: elements, and the
/// row's own integer type for the value.
const Element_at = struct { index: u64, value: i64 };

/// The fixture declares no tensors, so it has no data section: `finish` only pads.
const no_data: []const u8 = &.{};

/// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
/// the exact prefix, so the slack never reaches a test.
const fixture_buffer_bytes: u64 = 3_072;

/// Bytes of the fixture's GGUF header: magic 4, version 4, tensor count 8, entry count 8. Units:
/// bytes -- the 24 `gguf/header.zig` declares as `header_size_bytes` and its `parse` reads.
const fixture_header_bytes: u64 = gguf_header.header_size_bytes;

/// Bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix and its
/// bytes, the value's 4-byte type id, and the value at its own width — the eight integers at
/// theirs, `bool` at 1, a string as its 8-byte length plus its bytes. The `array` tag is the one
/// the fixture never writes and `write_entry` refuses, so it is refused here too. The price is
/// checked entry by entry against what the writer really did, in `build_fixture`. Units: bytes.
fn spec_bytes(spec: Spec) u64 {
    const value: u64 = switch (spec.value) {
        .uint8, .int8, .bool => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string => |v| 8 + @as(u64, v.len),
        .array => unreachable, // no `Config` key holds an array, here or in `write_entry`
    };
    assert(value >= 1); // no GGUF value is zero bytes, so no entry is only its key
    return 8 + @as(u64, spec.key.len) + 4 + value;
}

/// Test helper: the `fixture_specs` row written under `key`, so a test that drops or lengthens
/// that one entry takes its size from the table instead of typing a byte count by hand.
fn spec_row(key: []const u8) Spec {
    var found: ?Spec = null;
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) found = spec;
    }
    assert(found != null); // Precondition: the caller names a key the table holds
    return found.?;
}

/// Bytes one `array_specs` row costs `write_entry`: the row's key as `spec_bytes` prices it, plus
/// the array's own head — the element type's 4-byte id and the 8-byte element count — and the
/// elements at their own width. `metadata.zig`'s `array_header_size_bytes` is the same head seen
/// from the reader's side. Units: bytes.
fn array_spec_bytes(spec: Array_spec) u64 {
    const elements: u64 = switch (spec.elements) {
        .int32_array => |values| 4 * @as(u64, values.len),
        .uint64_array => |values| 8 * @as(u64, values.len),
    };
    // A row with no elements still costs its key and the two heads: twelve bytes of array, the
    // shape `builder.zig`'s own empty-array test writes.
    return 8 + @as(u64, spec.key.len) + 4 + gguf_metadata.array_header_size_bytes + elements;
}

/// How many elements the fixture writes under `key`. The two index arrays are as long as the field
/// they fill, whatever the file says; the three PLE value arrays are as long as the counts this
/// fixture writes, because that is what a real file does -- the reference prices
/// `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at `ple_n_head`
/// (`src/models/qwen4exp.cpp:104-106`). A test that moves a PLE count therefore moves their length
/// with it, and reaches the guard it aims at instead of the length guard waiting behind it.
/// Units: elements.
fn array_element_count(key: []const u8, ngram_written: u64, head_count_written: u64) u64 {
    if (std.mem.eql(u8, key, "qwen4exp.rope.dimension_sections")) return rope_section_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layers")) return ple_layer_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layer_multipliers")) return ngram_written;
    return head_count_written; // the two per-head arrays, one element per derived head
}

/// The longest array row the fixture ever writes. A file whose PLE head count passes the bound
/// is refused by `check_ple_counts` before its arrays are read, so no test needs a longer row, and
/// this is what the scratch of `build_fixture` is sized to. Units: elements.
const array_elements_max: u64 = ple_head_count_max;

comptime {
    // The two fixed-length rows of the table above fit the scratch `build_fixture` hands them.
    // Both sides are constants, so the compiler checks this; the element count a call answers is
    // the runtime number, and it is asserted where the row is written.
    assert(rope_section_count <= array_elements_max);
    assert(ple_layer_count <= array_elements_max);
}

/// Test helper: the value an element of a row of the wrong element type carries. Such a row's
/// elements come from the scratch of the other width, which this row never wrote, so they are set
/// to a value no row of `array_specs` holds: an element this fixture never wrote, told apart from
/// one it did. The sweep in `array_elements_for` is what says neither marker is in the table.
const fixture_unwritten_i32: i32 = std.math.maxInt(i32);
const fixture_unwritten_u64: u64 = std.math.maxInt(u64);

/// Test helper: the elements of `spec` as this fixture writes them -- the row's own values, its
/// one repeated to reach `count` or its tail dropped to stop there, and `broken` rewriting the row
/// the way the test asked. The two scratch arrays belong to the caller, because the slices this
/// returns have to outlive the call that writes the entry.
fn array_elements_for(
    spec: Array_spec,
    count: u64,
    broken: ?Broken_array,
    int32_scratch: []i32,
    uint64_scratch: []u64,
) Array_elements {
    assert(count <= array_elements_max); // Precondition: a row the table bounds, or a test's count
    // Precondition: the marker of the broken rows below marks an unwritten element only because no
    // row of the table holds it -- a row that did would make an unwritten element look written.
    for (array_specs) |row| {
        switch (row.elements) {
            .int32_array => |values| for (values) |value| assert(value != fixture_unwritten_i32),
            .uint64_array => |values| for (values) |value| assert(value != fixture_unwritten_u64),
        }
    }
    const at: ?Element_at = if (broken != null and broken.? == .element_at)
        broken.?.element_at
    else
        null;
    if (broken != null and
        (broken.? == .wrong_element_type or broken.? == .element_type_at_count))
    {
        // The count the key prices, at the other array type's width: a file holding the right
        // number of the wrong kind of element, and nothing else about it wrong. Its elements are
        // the marker above: the two scratches serve every row of `array_specs` in turn, so the
        // slots of this one hold another row's values unless they are set.
        switch (spec.elements) {
            .int32_array => {
                @memset(uint64_scratch, fixture_unwritten_u64);
                return .{ .uint64_array = uint64_scratch[0..count] };
            },
            .uint64_array => {
                @memset(int32_scratch, fixture_unwritten_i32);
                return .{ .int32_array = int32_scratch[0..count] };
            },
        }
    }
    return switch (spec.elements) {
        .int32_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                int32_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= std.math.minInt(i32)); // both halves, or `@intCast` traps
                assert(element.value <= std.math.maxInt(i32));
                int32_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .int32_array = int32_scratch[0..count] };
        },
        .uint64_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                uint64_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= 0); // Precondition: a `uint64` row from a signed value
                uint64_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .uint64_array = uint64_scratch[0..count] };
        },
    };
}

/// Test helper: the `uint32` the table itself holds under `key`, before any replacement. The two
/// counts are read this way so the three value arrays are priced from the same table a test varies.
fn table_u32(key: []const u8) u32 {
    for (fixture_specs) |spec| {
        if (!std.mem.eql(u8, spec.key, key)) continue;
        assert(spec.value == .uint32); // Precondition: the row named is a `uint32` one
        return spec.value.uint32;
    }
    unreachable; // Precondition: the caller names a key the table holds
}

/// Where the fixture's entries end: the header plus one entry per row of `fixture_specs` and of
/// `array_specs`, priced by the two functions above. Add a row to either table and this moves with
/// it. Units: bytes.
const fixture_infos_end: u64 = blk: {
    var total: u64 = fixture_header_bytes;
    for (fixture_specs) |spec| total += spec_bytes(spec);
    for (array_specs) |spec| total += array_spec_bytes(spec);
    break :blk total;
};

/// The whole fixture: `fixture_infos_end` rounded up to the alignment `finish` pads to. Units:
/// bytes. `gguf_tensor_info.data_start` is the rounding rule `parse` uses and `finish` calls.
const fixture_bytes: u64 = gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);

/// Entries in the fixture: one per row of `fixture_specs` and of `array_specs`. Units: entries.
const fixture_entry_count: u64 = fixture_specs.len + array_specs.len;

comptime {
    assert(fixture_infos_end < fixture_buffer_bytes); // The scratch space holds the entries.
    assert(fixture_bytes >= fixture_infos_end); // Padded up, never down ...
    // ... and to the nearest boundary, so the padding is never a whole extra step.
    assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
    // The fixture holds one entry per key this file reads, plus the architecture key: a row added
    // to one table and not the other trips here rather than in every test below. The `ple` row of
    // `key_reads` names the gate key of the group, so the group's own keys count once more. The
    // array rows under no read-table key are read inside `read_ple`, at a count that comes from
    // another key.
    assert(@as(u64, fixture_specs.len) == @as(u64, key_reads.len) + 1 +
        @as(u64, ple_key_reads.len) - arrays_named_by_reads);
    // The one row of `key_reads` that does not name a `u32` or `f32` field is the PLE gate.
    assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
    // The walks below price the two read tables against the two fixture tables, one key pair at a
    // time: about 1 500 comptime branches, past the default quota of 1 000.
    @setEvalBranchQuota(10_000);
    for (key_reads) |read| {
        assert(has_fixture_key(read.key)); // every key `from_metadata` asks for is in the fixture
    }
    for (ple_key_reads) |read| {
        assert(has_fixture_key(read.key)); // and the same for the PLE group's keys
    }
    // Two of the array rows sit under keys a read table names: the RoPE sections row, and the PLE
    // gate key, whose row in `key_reads` is the gate of the group. The rest are read inside
    // `read_ple`, with a count that comes from another key, so they have no `Key_read` row.
    assert(arrays_named_by_reads == 2); // which rows those are, not merely how many
}

/// Array rows whose key one of the two read tables names: the RoPE sections row, and the PLE gate
/// key, whose `key_reads` row is the gate of the group. The rest are read inside `read_ple`, at a
/// count that comes from another key, so they have no `Key_read` row of their own. Units: keys.
const arrays_named_by_reads: u64 = blk: {
    var count: u64 = 0;
    for (array_specs) |spec| {
        if (names_key(spec.key)) count += 1;
    }
    break :blk count;
};

/// Test helper: does one of the two fixture tables hold `key`?
fn has_fixture_key(key: []const u8) bool {
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    for (array_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    return false;
}

/// Test helper: does one of the two read tables ask for `key`?
fn names_key(key: []const u8) bool {
    for (key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    for (ple_key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    return false;
}

/// Does the fixture name `name` with its optional key? `null` names nothing, so matches none.
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// One fixture entry, whichever of the 13 `Value` tags it carries — which is what lets a test put
/// any GGUF type under any key, an array of the wrong element type or length included. The five
/// array rows of `array_specs` go through `write_array_entry`; this function is the scalar half,
/// and the `array` tag of `Value` is the one the fixture never builds by hand.
fn write_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    value: Value,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    comptime {
        // Every tag of `metadata.zig`'s `Value` is written here except `array`: the fixture must
        // keep up with the type table rather than with what a test happens to ask for.
        assert(@typeInfo(Value).@"union".field_names.len == 13);
    }
    switch (value) {
        .uint8 => |v| try builder.add_int(key, u8, v),
        .int8 => |v| try builder.add_int(key, i8, v),
        .uint16 => |v| try builder.add_int(key, u16, v),
        .int16 => |v| try builder.add_int(key, i16, v),
        .uint32 => |v| try builder.add_int(key, u32, v),
        .int32 => |v| try builder.add_int(key, i32, v),
        .uint64 => |v| try builder.add_int(key, u64, v),
        .int64 => |v| try builder.add_int(key, i64, v),
        .float32 => |v| try builder.add_f32(key, v),
        .float64 => |v| try builder.add_f64(key, v),
        .bool => |v| try builder.add_bool(key, v),
        .string => |v| try builder.add_string(key, v),
        .array => unreachable, // an array entry comes from `array_specs`, with its elements typed
    }
    assert(builder.position > before); // Something landed.
    // A key always costs its eight-byte length prefix and its bytes, and no value is zero bytes.
    assert(builder.position - before >= 8 + @as(u64, key.len));
}

/// Test helper: one row of `array_specs`, written with its elements' own width and type id. The
/// break of `Fixture` goes through here too, which is how a test writes four-byte elements under
/// a key whose count is sixteen, or sixteen elements under a key whose count is four.
fn write_array_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    elements: Array_elements,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    switch (elements) {
        .int32_array => |values| try builder.add_int_array(key, i32, values),
        .uint64_array => |values| try builder.add_int_array(key, u64, values),
    }
    // The price the byte map charges for this row, against what the writer really did.
    assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));
}

/// The fixture's bytes: the entries of `fixture_specs` and `array_specs` (minus `omitted_key`, with
/// `replacement` under `replaced_key`, `replacement2` under `replaced_key2`, and one `array_specs`
/// row broken in place), no tensor infos, padding to the default alignment, and no data section.
/// The entry count is counted before `init` sees it, and again after, because `finish` asserts the
/// promise and an off-by-one here would abort the test rather than report it.
fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
    assert(@as(u64, buffer.len) == fixture_buffer_bytes); // Precondition: sized scratch.

    var entries: u64 = 0;
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    // An array row broken in place still costs one entry either way, so the array half of
    // `Fixture` never moves the count. The one key the two tables do not hold at all is one
    // entry more than their rows.
    entries += @as(u64, @intFromBool(fixture.added_key != null));
    // The drop is real exactly when a key was named, and the one key the table does not hold is
    // real exactly when it is named: this is what a no-op omission or addition would trip.
    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
        @as(u64, @intFromBool(fixture.added_key != null)));

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
    // The table's own two PLE counts, until a replacement moves one: they price the three PLE
    // value arrays, and a replacement moves them where it names one of the two keys.
    var ngram_written: u64 = table_u32("qwen4exp.ple.ngram_size");
    var heads_written: u64 = table_u32("qwen4exp.ple.heads_per_ngram");
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var value: Value = spec.value;
        if (matches(spec.key, fixture.replaced_key)) value = fixture.replacement;
        if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.ngram_size")) {
            ngram_written = value.uint32;
        }
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.heads_per_ngram")) {
            heads_written = value.uint32;
        }
        const before: u64 = builder.position;
        try write_entry(&builder, spec.key, value);
        // The row's own price, checked against the writer entry by entry rather than only in the
        // sum below: a `spec_bytes` that misprices one tag moves this on that entry.
        assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
    }
    try write_array_entries(&builder, fixture, ngram_written, heads_written);
    if (fixture.added_key) |key| {
        // A key the table above does not hold, written after its rows: the file this runtime has to
        // refuse. Priced by the same function, so an addition moves the header's entry count too.
        const at: u64 = builder.position;
        try write_entry(&builder, key, fixture.added_value);
        assert(builder.position - at == spec_bytes(.{ .key = key, .value = fixture.added_value }));
    }
    // The promise `init` was given, counted independently above. The computed byte map —
    // `fixture_infos_end` of header and entries — only describes the unmodified fixture: dropping
    // an entry or writing a narrower value under one moves every entry after it.
    assert(builder.metadata_written == entries);
    const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null; // and the key it adds
    if (plain_file) {
        assert(builder.position == fixture_infos_end);
    }
    return builder.finish(gguf.alignment_default, no_data);
}

/// Test helper: the `array_specs` rows, written after the scalar entries. Each row's length comes
/// from the PLE counts as this fixture writes them, because that is what a real file does: the
/// reference prices `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at the
/// head count it derives (`src/models/qwen4exp.cpp:104-106`). A test that moves one of those
/// counts moves the array's length with it, and so reaches the guard it aims at instead of the
/// length guard waiting behind it.
fn write_array_entries(
    builder: *gguf_builder.Builder,
    fixture: Fixture,
    ngram_written: u64,
    heads_written: u64,
) gguf_builder.Error!void {
    // The product `check_ple_counts` derives, clamped because no fixture row is longer than the
    // bound that check enforces: a file past it is refused before its arrays are read.
    // `ngram_written == 0` cannot reach here -- the same check refuses it -- but the subtraction
    // below would trap on it, and a helper of the fixture does not assume what the reader refuses.
    var head_count_written: u64 = 0;
    if (ngram_written != 0) {
        head_count_written = @min((ngram_written - 1) * heads_written, array_elements_max);
    }
    var int32_scratch: [array_elements_max]i32 = undefined;
    var uint64_scratch: [array_elements_max]u64 = undefined;
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var count: u64 = array_element_count(spec.key, ngram_written, head_count_written);
        var broken: ?Broken_array = null;
        // Precondition: no row is broken two ways at once -- the two edits would fight over one
        // entry, and the test would not know which one the file holds.
        assert(fixture.broken_array_key == null or fixture.broken_array_key2 == null or
            !std.mem.eql(u8, fixture.broken_array_key.?, fixture.broken_array_key2.?));
        if (matches(spec.key, fixture.broken_array_key2)) {
            broken = fixture.broken_array2;
        }
        if (matches(spec.key, fixture.broken_array_key)) {
            broken = fixture.broken_array;
            // A count the test states itself rather than the one the file's counts imply: the two
            // sides of a length guard, each written as a literal count by the test that asks.
            if (fixture.broken_array == .element_count) {
                count = fixture.broken_array.element_count;
            }
            if (fixture.broken_array == .element_type_at_count) {
                count = fixture.broken_array.element_type_at_count;
            }
        }
        const elements: Array_elements =
            array_elements_for(spec, count, broken, &int32_scratch, &uint64_scratch);
        try write_array_entry(builder, spec.key, elements);
    }
}

/// The fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a real `File` and
/// not a hand-made one. The caller owns the buffer and deinits the file: `gguf.parse` copies
/// nothing, so every key and string value in `file.entries` is a view of `buffer`, which is why
/// the buffer comes in from the test instead of being declared here — a local array of this
/// function's own frame would be dead before the caller read a single entry back.
fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
    const bytes: []const u8 = try build_fixture(buffer, fixture);
    const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
    const added: u64 = @as(u64, @intFromBool(fixture.added_key != null)); // the one entry added
    assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
    const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null;
    if (plain_bytes) {
        // The unmodified fixture, byte for byte: `fixture_infos_end` of entries, then the padding
        // up to `fixture_bytes`.
        assert(@as(u64, bytes.len) == fixture_bytes);
    }
    const file: gguf.File = try gguf.parse(allocator, bytes);
    // Every entry the header promised parsed: `dropped` of them were never written, and `added` of
    // them are not in the table at all.
    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added);
    return file;
}

test "the parsed fixture's keys and values view the caller's own buffer" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);

    // `gguf.parse` copies no bytes, so every key and string value must sit inside the buffer the
    // test owns. A pointer outside this span means a fixture helper wrote its bytes into a frame
    // of its own — memory that is dead by the time `from_metadata` reads the key back, which is
    // how a missing-key test could pass for the wrong reason.
    const low: u64 = @intFromPtr(&buffer);
    const high: u64 = low + fixture_buffer_bytes; // the caller's span, from its own address
    for (file.entries) |entry| {
        const key_start: u64 = @intFromPtr(entry.key.ptr);
        try std.testing.expect(key_start >= low); // the key starts inside the buffer ...
        try std.testing.expect(key_start + @as(u64, entry.key.len) <= high); // ... and ends there
    }
    const architecture: Value = gguf.find_metadata(&file, "general.architecture").?;
    const name_start: u64 = @intFromPtr(architecture.string.ptr);
    try std.testing.expect(name_start >= low); // the value the architecture name points at too
    try std.testing.expect(name_start + @as(u64, architecture.string.len) <= high);
    try std.testing.expectEqualStrings("qwen4exp", architecture.string);
}

test "the fixture's byte map moves with the fixture, and the helper's guard knows it" {
    // Both fixture helpers assert where the plain fixture's bytes end — `fixture_infos_end` of
    // header and entries, padded to `fixture_bytes` — and both switch that assert off for a
    // modified fixture. Each of the four shapes below moves the entries by a whole alignment step
    // or more, so the padded file length moves with them and a helper that left its byte-map assert
    // switched on for one of these panics. Every expected length below is priced from
    // `fixture_specs` and `array_specs`, so adding a row to either table moves it too.
    const architecture: Spec = spec_row("general.architecture");
    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops

    // A dropped key: `general.architecture` costs 8 + 20 key bytes + 4 type id + 8 + 8 value = 48
    // bytes, so the entries stop 48 below `fixture_infos_end` and the file is that rounded up, two
    // alignment steps below the plain fixture. And a file with no architecture key misses a key.
    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required

    // A longer architecture name: the value grows from 16 bytes (a `u64` length plus "qwen4exp")
    // to 48 (a length plus 40 bytes), so the entries end 32 bytes above the plain fixture's and the
    // file is that rounded up, one alignment step *above* `fixture_bytes`. The name is still not
    // this runtime's.
    const other_name: []const u8 = "qwen4exp-not-the-architecture-and-longer"; // 40 bytes, 32 more
    const renamed: Spec = .{ .key = architecture.key, .value = .{ .string = other_name } };
    const longer_infos_end: u64 = fixture_infos_end - architecture_bytes + spec_bytes(renamed);
    const longer_len: u64 = gguf_tensor_info.data_start(longer_infos_end, gguf.alignment_default);
    var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
    var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .string = other_name },
    });
    defer gguf.deinit(&longer, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, longer.bytes.len)); // the 32-byte growth
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));

    // The same move through the fixture's *second* replacement, which no other test combines with
    // a length change: both helpers must keep their byte-map assert switched off for it too.
    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));

    // A broken array row in the fixture's *second* break slot, on its own. The derived head count
    // prices this row, so writing its 16 sizes as `int32` rather than `uint64` takes away half a
    // row: the entries stop 64 bytes below `fixture_infos_end` and the file is that rounded up,
    // two alignment steps below `fixture_bytes`. The row now carries the wrong element type.
    const head_count_of_fixture: u64 = (table_u32("qwen4exp.ple.ngram_size") - 1) *
        table_u32("qwen4exp.ple.heads_per_ngram"); // the derived head count, (3 - 1) * 8
    const halved_infos_end: u64 = fixture_infos_end - head_count_of_fixture * 4; // 8 bytes to 4
    const halved_len: u64 = gguf_tensor_info.data_start(halved_infos_end, gguf.alignment_default);
    var halved_buffer: [fixture_buffer_bytes]u8 = undefined;
    var halved: gguf.File = try parse_fixture(std.testing.allocator, &halved_buffer, .{
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .wrong_element_type = {} },
    });
    defer gguf.deinit(&halved, std.testing.allocator);
    try std.testing.expectEqual(halved_len, @as(u64, halved.bytes.len)); // half a row shorter
    try std.testing.expectError(error.InvalidArrayElementType, from_metadata(&halved));
}

test "the real model's hyperparameters parse into every Config field" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    try std.testing.expectEqual(@as(u32, 48), config.block_count);
    try std.testing.expectEqual(@as(u32, 262_144), config.context_length);
    try std.testing.expectEqual(@as(u32, 2_560), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 24), config.head_count);
    try std.testing.expectEqual(@as(u32, 2), config.head_count_kv);
    try std.testing.expectEqual(@as(u32, 256), config.attention_key_length);
    try std.testing.expectEqual(@as(u32, 256), config.attention_value_length);
    try std.testing.expectEqual(@as(u32, 64), config.rope_dimension_count);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[0]);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[1]);
    try std.testing.expectEqual(@as(i32, 10), config.rope_dimension_sections[2]);
    try std.testing.expectEqual(@as(i32, 0), config.rope_dimension_sections[3]);
    try std.testing.expectEqual(@as(u32, 512), config.expert_count);
    try std.testing.expectEqual(@as(u32, 10), config.expert_used_count);
    try std.testing.expectEqual(@as(u32, 640), config.expert_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 640), config.expert_shared_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 4), config.full_attention_interval);
    try std.testing.expectEqual(@as(u32, 4), config.ssm_conv_kernel);
    try std.testing.expectEqual(@as(u32, 128), config.ssm_state_size);
    try std.testing.expectEqual(@as(u32, 16), config.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 6_144), config.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 4), config.hyper_connection_count);
    try std.testing.expectEqual(@as(u32, 320), config.hyper_connection_low_rank);
    try std.testing.expectEqual(@as(u32, 4), config.indexer_head_count);
    try std.testing.expectEqual(@as(u32, 128), config.indexer_key_length);
    try std.testing.expectEqual(@as(u32, 2_048), config.indexer_top_k);

    // The two float keys as the exact f32 bit patterns the real file holds, not as approximate
    // decimals: 1e-6 is 9.999999974752427e-07 in f32, and 1e7 is 0x4B189680.
    const epsilon_bits: u32 = @bitCast(config.layer_norm_rms_epsilon);
    const freq_bits: u32 = @bitCast(config.rope_freq_base);
    try std.testing.expectEqual(@as(u32, 0x3586_37bd), epsilon_bits);
    try std.testing.expectEqual(@as(u32, 0x4B18_9680), freq_bits);
}

test "row i of `key_reads` names field i of `Config`, and the fixture holds every key" {
    // The read walk pairs row `i` of the table with field `i` of the struct, so a row put at the
    // wrong index reads the neighbouring key into the wrong field. Nothing at compile time joins
    // `Key_read.field` to the struct -- the walk reads `read.key`, never `read.field` -- so these
    // name comparisons are what a misnamed or misplaced row trips.
    const info = @typeInfo(Config).@"struct";
    try std.testing.expectEqual(info.field_names.len, key_reads.len); // one row per field, no spare
    for (key_reads, info.field_names) |read, name| {
        try std.testing.expectEqualStrings(read.field, name); // the row names this field
        try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
        if (std.mem.eql(u8, read.field, "ple")) {
            // The gate key, and nothing else: the group's six keys belong to `ple_key_reads`.
            try std.testing.expectEqualStrings("qwen4exp.ple.layers", read.key);
        }
    }
    // The fixture holds exactly the keys this file reads, plus the architecture key: the gate key
    // in `key_reads` and the group's own keys in `ple_key_reads`.
    try std.testing.expectEqual(
        @as(u64, key_reads.len) + 1 + @as(u64, ple_key_reads.len) - arrays_named_by_reads,
        @as(u64, fixture_specs.len),
    ); // the array rows a read table does not name are not in the scalar table

    for (key_reads) |read| {
        // every key asked for is in one of the two fixture tables
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (ple_key_reads) |read| {
        // the group's keys too, or its reader reads a key nobody wrote
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
        var asked: bool = false;
        for (key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        for (ple_key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        try std.testing.expect(asked); // and no row of the fixture asks for nothing
    }
}

test "a row's price is its key, its type id and its value's own width" {
    // Three prices pinned by a literal and not by the table: a `bool`, an `int64` and a 3-byte
    // string, each under the one-byte key "k" -- 8 bytes of key length, the key's own byte, a
    // value's 4-byte type id, and the value at 1, 8 and 8+3 bytes. `build_fixture` checks the same
    // function against the writer for every row the fixture writes, entry by entry.
    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
        .bool = true,
    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
        .int64 = -1,
    } })); // 8 + 1 + 4 + 8 for an `int64`
    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
        .string = "abc",
    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
    // The fixture's own first row: "general.architecture" is 20 bytes, the value an 8-byte name.
    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
}

test "every key of the fixture's table is required: dropping any one is MissingKey" {
    // Two rows of the table are not required: the gate key of the PLE block, whose *presence* is
    // the question and whose value is never read, and the one key the reference marks optional.
    // Both answers belong to the tests below, each naming the key it drops.
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.layers")) continue;
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.image_token_id")) continue;
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
        try std.testing.expect(@as(u64, bytes.len) < fixture_bytes); // the entry really vanished
        var file: gguf.File = try gguf.parse(std.testing.allocator, bytes);
        defer gguf.deinit(&file, std.testing.allocator);
        // Including `general.architecture`: a file with no architecture key misses a key, which
        // is a different answer from a file naming another architecture.
        try std.testing.expectError(error.MissingKey, from_metadata(&file));
    }
}

test "a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read" {
    for ([_][]const u8{ "llama", "qwen4exp2", "Qwen4exp", "qwen4exp ", "" }) |name| {
        // `block_count` is dropped in the same file: an implementation that read every
        // hyperparameter key first would answer `MissingKey`, leaving the guard order untested.
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .omitted_key = "qwen4exp.block_count",
            .replaced_key = "general.architecture",
            .replacement = .{ .string = name },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&file));
    }

    var typed_buffer: [fixture_buffer_bytes]u8 = undefined;
    var typed: gguf.File = try parse_fixture(std.testing.allocator, &typed_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .uint32 = 4 }, // the key is there; it is not a name
    });
    defer gguf.deinit(&typed, std.testing.allocator);
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&typed));
}

test "an integer key is accepted in every GGUF integer type" {
    const forty_eight = [_]Value{
        .{ .uint8 = 48 },
        .{ .int8 = 48 },
        .{ .uint16 = 48 },
        .{ .int16 = 48 },
        .{ .uint32 = 48 },
        .{ .int32 = 48 },
        .{ .uint64 = 48 },
        .{ .int64 = 48 },
    };
    for (forty_eight) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
        // The key this test did not touch holds the same 48: an arm that read the wrong tag would
        // have shifted every other read by the width it got wrong.
        try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    }

    // The widest value each unsigned type holds, read back under `context_length`. Width alone is
    // not enough to pin the writer: an unsigned type written under a signed type id comes back
    // negative and is refused, so these three have to come back as the numbers they are.
    const widest = [_]struct { value: Value, want: u32 }{
        .{ .value = .{ .uint8 = 255 }, .want = 255 },
        .{ .value = .{ .uint16 = 65_535 }, .want = 65_535 },
        .{ .value = .{ .uint32 = 4_294_967_295 }, .want = 4_294_967_295 },
    };
    for (widest) |entry| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = entry.value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(entry.want, config.context_length);
    }
}

test "an integer key accepts zero in every signed GGUF type" {
    // Zero is the value `widen_signed`'s `value < 0` guard lets through: the smallest value that
    // is not negative, in each of the four signed GGUF types. `context_length` carries it because
    // it enters no relation in `validate`, so an accepted zero here is accepted by the whole of
    // `from_metadata`, not by one guard on its own. A guard weakened to `value <= 0` refuses
    // every one of the four zeros below, which is what these four pin.
    const zeros = [_]Value{
        .{ .int8 = 0 },
        .{ .int16 = 0 },
        .{ .int32 = 0 },
        .{ .int64 = 0 },
    };
    for (zeros) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 0), config.context_length);
        // The key this test did not touch still holds the fixture's own 48: an arm that read the
        // wrong signed tag would have moved the reads around it.
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
    }

    // One below zero, same four types: the guard stays pinned, so the four cases above are a
    // boundary and not a missing check.
    const below_zero = [_]Value{
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -1 },
        .{ .int64 = -1 },
    };
    for (below_zero) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }
}

test "an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not" {
    // `context_length` carries the boundary: it enters no relation, so an accepted value here is
    // accepted by `from_metadata`, not merely by `get_u32`.
    const too_big = [_]Value{
        .{ .uint64 = 4_294_967_296 }, // maxInt(u32) + 1
        .{ .uint64 = std.math.maxInt(u64) },
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -2_147_483_648 },
        .{ .int64 = -1 },
        .{ .int64 = std.math.maxInt(i64) },
    };
    for (too_big) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var last_buffer: [fixture_buffer_bytes]u8 = undefined;
    var last: gguf.File = try parse_fixture(std.testing.allocator, &last_buffer, .{
        .replaced_key = "qwen4exp.context_length",
        .replacement = .{ .uint64 = std.math.maxInt(u32) }, // the largest accepted value
    });
    defer gguf.deinit(&last, std.testing.allocator);
    const config: Config = try from_metadata(&last);
    try std.testing.expectEqual(@as(u32, 4_294_967_295), config.context_length);
}

test "a value that is not an integer is InvalidValueType, not MissingKey" {
    const not_counts = [_]Value{
        .{ .string = "48" },
        .{ .bool = true },
        .{ .bool = false },
        .{ .float32 = 48.0 },
        .{ .float64 = 48.0 },
    };
    for (not_counts) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }
}

test "a float key takes a float32 only, and a positive finite one" {
    const not_floats = [_]Value{
        .{ .float64 = 1e-6 }, // the right number, the wrong width
        .{ .uint32 = 10_000_000 }, // the right value as a count
        .{ .string = "1e7" },
        .{ .bool = true },
    };
    for (not_floats) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.rope.freq_base",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }

    // The value has to be usable as well as a `float32`: a file declaring an epsilon of zero or
    // an infinite freq_base is corrupt, and `get_f32` refuses it. NaN is here because the
    // comparison that catches zero and the negatives has to catch it too.
    const unusable = [_]Value{
        .{ .float32 = 0.0 },
        .{ .float32 = -1e-6 },
        .{ .float32 = std.math.inf(f32) },
        .{ .float32 = -std.math.inf(f32) },
        .{ .float32 = @bitCast(@as(u32, 0x7fc0_0001)) }, // a quiet NaN, from its bits
    };
    for (unusable) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var tiny_buffer: [fixture_buffer_bytes]u8 = undefined;
    var tiny: gguf.File = try parse_fixture(std.testing.allocator, &tiny_buffer, .{
        .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .replacement = .{ .float32 = 1e-38 }, // the smallest usable value still reads
    });
    defer gguf.deinit(&tiny, std.testing.allocator);
    const small: Config = try from_metadata(&tiny);
    try std.testing.expect(small.layer_norm_rms_epsilon > 0.0);
    try std.testing.expect(small.layer_norm_rms_epsilon < 1e-6);
}

test "head_count must be a whole multiple of head_count_kv, which may not be zero" {
    var odd_buffer: [fixture_buffer_bytes]u8 = undefined;
    var odd: gguf.File = try parse_fixture(std.testing.allocator, &odd_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count",
        .replacement = .{ .uint32 = 25 }, // 25 of 2: one head left over
    });
    defer gguf.deinit(&odd, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&odd));

    var none_buffer: [fixture_buffer_bytes]u8 = undefined;
    var none: gguf.File = try parse_fixture(std.testing.allocator, &none_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 0 }, // refused as a relation, not as a division by zero
    });
    defer gguf.deinit(&none, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&none));

    var other_buffer: [fixture_buffer_bytes]u8 = undefined;
    var other: gguf.File = try parse_fixture(std.testing.allocator, &other_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 3 }, // 24 of 3: the rule is divisibility, not this model's 2
    });
    defer gguf.deinit(&other, std.testing.allocator);
    const config: Config = try from_metadata(&other);
    try std.testing.expectEqual(@as(u32, 8), config.head_count / config.head_count_kv);
}

test "expert_used_count may equal expert_count but not exceed it" {
    var equal_buffer: [fixture_buffer_bytes]u8 = undefined;
    var equal: gguf.File = try parse_fixture(std.testing.allocator, &equal_buffer, .{
        .replaced_key = "qwen4exp.expert_used_count",
        .replacement = .{ .uint32 = 512 }, // the boundary: equal is allowed
    });
    defer gguf.deinit(&equal, std.testing.allocator);
    const config: Config = try from_metadata(&equal);
    try std.testing.expectEqual(config.expert_count, config.expert_used_count);

    const over = [_]u32{ 513, 1_000, std.math.maxInt(u32) };
    for (over) |used| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.expert_used_count",
            .replacement = .{ .uint32 = used },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.TooManyExperts, from_metadata(&file));
    }
}

test "block_count must be a whole multiple of full_attention_interval, which may not be zero" {
    const intervals = [_]u32{ 5, 0 };
    for (intervals) |interval| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.full_attention_interval",
            .replacement = .{ .uint32 = interval },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.BlockCountNotMultiple, from_metadata(&file));
    }

    var six_buffer: [fixture_buffer_bytes]u8 = undefined;
    var six: gguf.File = try parse_fixture(std.testing.allocator, &six_buffer, .{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 6 }, // 48 of 6, and not this model's 4
    });
    defer gguf.deinit(&six, std.testing.allocator);
    const config: Config = try from_metadata(&six);
    try std.testing.expect(is_full_attention(&config, 5)); // layers 5 and 11, not 3 and 7
    try std.testing.expect(!is_full_attention(&config, 4));
}

test "two broken relations report the first one: head count before experts" {
    // The fixture's own numbers, from the untouched file: 24 attention heads, and 10 of its 512
    // experts used. They are what the two replacements below break, one per guard of `validate`.
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    // Both relations broken in the same file: 24 heads are not tiled by 5 KV heads (24 / 5 leaves
    // 4 over), and 10 experts are used out of 1. The head guard comes first in `validate`, so it
    // is the error that reaches the caller; a `validate` that asked the expert question first
    // answers `TooManyExperts` here, and no single-relation test can tell.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 5 }, // 24 heads, and 5 does not tile 24
        .replaced_key2 = "qwen4exp.expert_count",
        .replacement2 = .{ .uint32 = 1 }, // below the fixture's 10 experts used
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));
}

test "is_full_attention is true for layers 3, 7, ... 47 of the real model" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    const first_eight = [_]bool{ false, false, false, true, false, false, false, true };
    for (first_eight, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, is_full_attention(&config, layer));
    }
    try std.testing.expect(!is_full_attention(&config, 46));
    try std.testing.expect(is_full_attention(&config, 47)); // the model's last layer
    try std.testing.expect(!is_full_attention(&config, 48)); // and one past it

    var full_layers: u32 = 0;
    for (0..config.block_count) |layer_index| {
        const layer: u32 = @intCast(layer_index);
        if (is_full_attention(&config, layer)) full_layers += 1;
    }
    try std.testing.expectEqual(@as(u32, 48), config.block_count); // the loop's own bound
    try std.testing.expectEqual(@as(u32, 12), full_layers); // 48 / 4, the roadmap's 12 layers
}

test "is_full_attention does not divide by zero and does not overflow at maxInt(u32)" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    // Patched by hand rather than read from a file: `validate` refuses a zero interval, and a
    // `Config` is a plain struct that a caller can assemble without going through it.
    var config: Config = try from_metadata(&file);

    config.full_attention_interval = 0;
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(!is_full_attention(&config, 47));
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 1; // every layer
    try std.testing.expect(is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 2; // 4_294_967_296 is a multiple of 2
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, 1));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 3; // and 4_294_967_296 is not a multiple of 3
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));
}

/// Test helper: the `Config` the fixture answers when varied by `fixture`. The buffer ends inside:
/// every field of `Config` is a number, so nothing in the answer views the fixture's bytes.
fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

/// Test helper: the error the varied fixture answers. A fixture that builds a `Config` instead of
/// answering fails here, so an expected error is an answer and not a crash on the way to it.
fn expect_config_error(fixture: Fixture, expected: Error) !void {
    try std.testing.expectError(expected, config_of(fixture));
}

test "the PLE scalars are read as a group, every one into its own field" {
    const config: Config = try config_of(.{});

    try std.testing.expectEqual(@as(u32, 3), config.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 8), config.ple.heads_per_ngram);
    try std.testing.expectEqual(@as(u32, 4), config.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 248_044), config.ple.eos_token_id);
    // The fixture writes an id different from the EOS id, so the fallback of the test below can
    // never pass in place of this read.
    try std.testing.expectEqual(@as(u32, 248_045), config.ple.image_token_id);
    try std.testing.expectEqual(@as(u32, 160), config.ple.embedding_length_per_layer_input);
    // Derived from the two counts above, never read: `(3 - 1) * 8`. A reader that took a seventh
    // key out of the file has no 16 to answer with.
    try std.testing.expectEqual(@as(u32, 16), config.ple.head_count);
}

test "the image token id falls back to the EOS id, and only that one key is optional" {
    const without_image: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.image_token_id",
    });
    try std.testing.expectEqual(@as(u32, 248_044), without_image.ple.image_token_id);
    try std.testing.expectEqual(without_image.ple.eos_token_id, without_image.ple.image_token_id);

    // The other id of the pair is required: a fallback needs a value to fall back to, and the row
    // above has no `optional` set, so an absent EOS id is a missing key, not a zero.
    try expect_config_error(.{ .omitted_key = "qwen4exp.ple.eos_token_id" }, error.MissingKey);
}

test "a file with no PLE group leaves every field of it zero, keys and all" {
    // Only the gate key is gone: the block's six other keys are still in this file, so a reader
    // that went straight to them would answer 3, 8, 4, 248044, 248045, 160 -- and a head count
    // derived from the first two of those. `head_count == 0` is the "no PLE" signal.
    const config: Config = try config_of(.{ .omitted_key = "qwen4exp.ple.layers" });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "the gate key is what opens the block: without it its keys are not read at all" {
    // A non-integer under a PLE key is accepted once the gate is gone, because nothing behind the
    // gate is read. The same replacement with the gate present is the test below, so the pair pins
    // the gate before every read of the block.
    const config: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.layers",
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
    });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "a PLE key that is not an integer is InvalidValueType, before the zero checks beside it" {
    // Two PLE keys hold a `bool` in one file. The n-gram read answers `InvalidValueType` first; a
    // reader that asked the two zero questions before reading would answer `PleConvKernelZero`
    // here, because the conv kernel it never read is still zero.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .bool = true },
    }, error.InvalidValueType);
}

test "the conv kernel and the per-layer width are refused at zero, the conv kernel first" {
    // Both zero in one file: the conv guard is the first of the two, so it is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
    }, error.PleConvKernelZero); // the width still holds the fixture's own 160

    try expect_config_error(.{
        .replaced_key = "qwen4exp.embedding_length_per_layer_input",
        .replacement = .{ .uint32 = 0 },
    }, error.PleEmbeddingLengthZero); // the conv kernel still holds the fixture's own 4

    // The other side of both bounds: one tap and one column are a window and an embedding.
    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 1 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 1), one.ple.embedding_length_per_layer_input);
}

test "the n-gram size is refused outside 2..8, and its bound runs before the product" {
    // The three refusals are written as literals, so moving a bound in `check_ple_counts` moves no
    // input along with it. `0` is the n-gram whose subtraction would trap unguarded.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        try expect_config_error(.{
            .replaced_key = "qwen4exp.ple.ngram_size",
            .replacement = .{ .uint32 = ngram },
        }, error.PleNgramSizeInvalid);
    }

    const two: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 }, // the lower bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), two.ple.head_count); // (2 - 1) * the fixture's 8

    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 8 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), wide.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 56), wide.ple.head_count); // (8 - 1) * the fixture's 8
}

test "the head count is derived and bounded, after the n-gram bound" {
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid); // (3 - 1) * 0 heads

    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.head_count); // (2 - 1) * 1, the smallest

    const full: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 64), full.ple.head_count); // (2 - 1) * 64

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 65 }, // one past the bound
    }, error.PleHeadCountInvalid);

    // Reachable only because the product is `u64`: `2 * 4_294_967_295` in `u32` would trap.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = std.math.maxInt(u32) },
    }, error.PleHeadCountInvalid); // (3 - 1) * 4_294_967_295
}

test "the two PLE bounds refuse each other's neighbour: n-gram before head count" {
    // Both PLE counts broken in one file. The n-gram question comes first, so a file with n-gram 9
    // and no heads answers `PleNgramSizeInvalid`; the heads-only refusal above cannot tell that
    // order from the other way round.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleNgramSizeInvalid);

    // An n-gram the count check refuses and a conv kernel the length check refuses, in one file:
    // `check_ple_lengths` runs before `check_ple_counts`, so the conv kernel is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);
}

test "a file that names its recurrent layers is refused, before any key is read" {
    // A key the fixture's table does not hold, added after its rows.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
    }, error.RecurrentLayersUnsupported);

    // The junction: `block_count` is missing in the same file. The check runs before the field
    // walk, so the refusal is the answer and not the missing key's `MissingKey`.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
        .omitted_key = "qwen4exp.block_count",
    }, error.RecurrentLayersUnsupported);

    // The value under the key is never looked at, so its type changes nothing.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .bool = false },
    }, error.RecurrentLayersUnsupported);
}

test "layer_kind names the four-layer cycle" {
    const four: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 4 }, // 4 tiles the fixture's interval 4
    });
    try std.testing.expectEqual(@as(u32, 4), four.block_count); // the cycle this array describes

    const kinds = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (kinds, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&four, layer));
    }
}

test "layer_kind names the eight-layer cycle and the interval that tiles it twice" {
    const eight: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 8 }, // 8 tiles the fixture's interval 4: attention at 3 and 7
    });
    try std.testing.expectEqual(@as(u32, 8), eight.block_count); // the cycle this array describes
    const cycle = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (cycle, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&eight, layer));
    }

    const twice: Config = try config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 2 }, // the fixture's 48 tiles 2: every other layer
    });
    try std.testing.expectEqual(@as(u32, 48), twice.block_count);
    const alternating = [_]Layer_kind{
        .delta_net, .attention, .delta_net, .attention,
        .delta_net, .attention, .delta_net, .attention,
    };
    for (alternating, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&twice, layer));
    }

    // Patched by hand, as the zero-interval test of `is_full_attention` does: `validate` keeps a
    // zero interval out of every `Config` this file reads, and `layer_kind` has to answer the
    // hand-made one at every layer index, not only at the first.
    var zero: Config = try config_of(.{});
    zero.full_attention_interval = 0;
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 0));
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 47));
}
test "an array of the wrong element type is InvalidArrayElementType, whatever its length" {
    // The two array guards and which one answers: this file holds the wrong *kind* of element at a
    // count that is also wrong, 17 offsets where `head_count` prices 16, and the type guard sits
    // in front of the length guard. The count-only cases below, each with the type the key holds,
    // are what keep the pair from being one guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_type_at_count = 17 },
    }, error.InvalidArrayElementType);
    // The same shape on the other key type: five sections where the field holds four, and each
    // element is a `uint64` where the key holds `int32`.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_type_at_count = 5 },
    }, error.InvalidArrayElementType);
}

test "a row of the wrong element type holds elements this fixture never writes" {
    // Every reader refuses a row of the wrong element type before it decodes one of its elements,
    // so no error test sees these bytes. They are the file's own, read back from the parsed entry:
    // the `qwen4exp.ple.head_offsets` row is a `uint64` one of 16 elements, and this file writes it
    // as 16 `int32`, every one the marker -- not the offsets of the row it breaks, and not what the
    // same scratch held for the `int32` rows written before it, the four sections and the one
    // layer index.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .wrong_element_type,
    });
    defer gguf.deinit(&file, std.testing.allocator);
    const value: Value = gguf.find_metadata(&file, key_ple_head_offsets) orelse
        return error.TestUnexpectedError; // the row is in the file; only its element type differs
    const array: gguf_metadata.Array = switch (value) {
        .array => |v| v,
        else => return error.TestUnexpectedError, // an array row, written by `write_array_entry`
    };
    try std.testing.expectEqual(gguf_metadata.ValueType.int32, array.element_type);
    try std.testing.expectEqual(@as(u64, 16), array.count); // the count this fixture prices
    // 16 elements at the 4 bytes that the `int32` element type prices.
    try std.testing.expectEqual(@as(u64, 16 * 4), @as(u64, array.bytes.len));
    for (0..16) |index| {
        const element: i32 = std.mem.readInt(i32, array.bytes[index * 4 ..][0..4], .little);
        try std.testing.expectEqual(@as(i32, 2_147_483_647), element); // the unwritten marker
    }
}

test "an array's element count is the one its key prices, and both sides refuse" {
    // Every count below is a literal the test states, never the count the file's own scalars imply
    // plus or minus one: moving a bound would move such an input with it, so only a stated count
    // tells the two answers apart. The counts this fixture's scalars price are four sections, one
    // layer, `ngram_size` 3 multipliers, and the derived `head_count` 16 per-head values.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 3 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 5 },
    }, error.InvalidArrayLength);

    // The reference's two refusals of `ple.layers`: "more than one element" and "zero elements".
    // The empty one is refused here and not by the gate above, because the key's *presence* already
    // opened the block: the entry exists, its array holds nothing, and the absence branch of the
    // gate check never runs.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 0 },
    }, error.InvalidArrayLength);

    // One element either side of the three multipliers, and of the sixteen per-head values. The
    // two per-head keys share one count, so breaking only one of them pins the read of the other:
    // a reader that asked for 16 offsets and 15 sizes would answer `InvalidArrayLength` for the
    // second key here rather than the first.
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 4 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_count = 15 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 17 },
    }, error.InvalidArrayLength);

    // One element short of a field's bound, and the bound itself: 64 offsets are `head_count_max`,
    // which the fixture only writes when its two counts derive 64 heads. The counts below reach it,
    // so this is a length at the bound and not a count outside it.
    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // (2 - 1) * 64 heads, the bound
    });
    try std.testing.expectEqual(@as(u32, 64), wide.ple.head_count);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[15]);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[63]);
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 },
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 63 }, // one short of the count this file prices
    }, error.InvalidArrayLength);
}

test "every array key the reader asks for is required: dropping it is MissingKey" {
    // Four of the five array keys. The fifth, `qwen4exp.ple.layers`, is the gate of the whole PLE
    // block: dropping it closes the block instead of missing a key, and the PLE tests above pin
    // that answer for every field of it. The table walk of the missing-scalar test never sees these
    // four rows, because array rows live in `array_specs`, not `fixture_specs`.
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
    }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_layer_multipliers }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_offsets }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_vocab_sizes }, error.MissingKey);
}

test "an array key holding a scalar is InvalidValueType, not MissingKey" {
    // The key is in the file and its entry is a scalar: the array row is dropped and the value
    // written back under the same key, so one entry of a scalar type sits where `get_int_array`
    // asks for `.array`. A reader that treated "not an array" as "absent" answers `MissingKey`
    // here, and a caller cannot tell a wrong type from a missing key.
    try expect_config_error(.{
        .omitted_key = key_ple_head_offsets,
        .added_key = key_ple_head_offsets,
        .added_value = .{ .uint32 = 16 }, // the count the key prices, as a scalar instead
    }, error.InvalidValueType);
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
        .added_key = "qwen4exp.rope.dimension_sections",
        .added_value = .{ .bool = true },
    }, error.InvalidValueType);
    // The other junction of the same chain: a *string* is an array of one element to the reference,
    // and this reader refuses every non-array alike.
    try expect_config_error(.{
        .omitted_key = key_ple_head_vocab_sizes,
        .added_key = key_ple_head_vocab_sizes,
        .added_value = .{ .string = "offsets" },
    }, error.InvalidValueType);
}

test "the PLE counts are bounded before the arrays they price are read" {
    // `ngram_size` 9 is one past `ple_ngram_size_max`, and the fixture prices each array's length
    // from the count it writes, so this file carries nine multipliers where the field holds eight
    // slots. A reader that filled the field before bounding the count would write past it; bounding
    // first answers `PleNgramSizeInvalid` and never reaches the array.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
    }, error.PleNgramSizeInvalid);

    // `heads_per_ngram` 0 derives `head_count` 0, so the fixture writes the two per-head arrays
    // empty: the derived count is refused before their lengths are asked for, which is what keeps
    // an empty per-head array from being the `InvalidArrayLength` answer instead.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid);

    // And the array length is not what bounds the counts: the same nine-element multiplier row
    // under a legal `ngram_size` is the length answer, because the count guard sits in front.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 3 },
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 9 },
    }, error.InvalidArrayLength);
}

test "a PLE layer index names a layer of this model, on both sides of block_count" {
    // The fixture's `block_count` is 48, so 47 is the last index the file can name.
    const last: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expectEqual(@as(u32, 47), last.ple.layers); // the accepted side, read back

    // The other accepted end: 0 is a layer of this model too, so a guard that refused it alongside
    // the negatives would answer `PleLayerOutOfRange` on this file. The block at layer 0 is a
    // DeltaNet block, and the array puts the PLE block there.
    const first: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 0 } },
    });
    try std.testing.expectEqual(@as(u32, 0), first.ple.layers); // the layer index, read back
    try std.testing.expect(injects_ple(&first, 0)); // and the block sits at the layer it names
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
    }, error.PleLayerOutOfRange);

    // The half an `int32` key alone never shows: the file's element is signed, and `-1` reads as
    // 4_294_967_295 in the `u32` field -- past every model's layer count, and a value the
    // reference's own `static_assert` never had to catch.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = -1 } },
    }, error.PleLayerOutOfRange);

    // Both range guards in one file, and which answers: the layer index is out of range *and* head
    // 15's size is zero. The layer guard runs first, because it prices the layer the block belongs
    // to before any head is looked at.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleLayerOutOfRange);
    // The same file with the layer index back inside answers the head guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);
}

test "a head's offset and row count fit the row index the gather addresses" {
    // The reference's guard, over every element. The fixture's own sizes are ~2e7, so a pair can
    // pass each half alone and fail the sum: offset 2_147_483_646 fits `int32`, and adding the
    // fixture's size for head 7, 20_000_077, gives 2_167_483_723 -- past `maxInt(i32)`.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 7, .value = 2_147_483_646 } },
    }, error.PleHeadRangeInvalid);

    // The offset past the row index on its own, before any sum is taken.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 3, .value = 2_147_483_648 } },
    }, error.PleHeadRangeInvalid);

    // The pair exactly at the bound is accepted: the fixture's size for head 5 is 20_000_063, so
    // offset 2_127_483_584 puts the sum at 2_147_483_647, `maxInt(i32)`. `>` instead of `>=` in the
    // guard would refuse this file, and every other answer here stays green.
    const at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 5, .value = 2_127_483_584 } },
    });
    try std.testing.expectEqual(@as(u64, 2_127_483_584), at_bound.ple.head_offsets[5]);

    // A head with no rows: its offset is the fixture's own 180_000_455, so the offset and the sum
    // both fit and only the zero half of the guard refuses. Dropping that conjunct survives every
    // other case in this file.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 9, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The size half at the bound, accepted: the fixture's offset for head 0 is 0, so a size of
    // exactly `maxInt(i32)` sums to the bound. Widening that half to `>=` refuses this file, and
    // the test below, where the same half answers before the sum would trap, is what keeps it from
    // being a guard that only ever refuses.
    const size_at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 2_147_483_647 } },
    });
    try std.testing.expectEqual(@as(u64, 2_147_483_647), size_at_bound.ple.head_vocab_sizes[0]);

    // The last head is the one the guard has to reach, not only the first: this is the sixteenth of
    // sixteen, so a walk that stopped one short of `head_count` would let it through.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head, accepted: the fixture's offset for head 15 is 300_001_275, and a size of
    // 1_800_000_000 puts the sum at 2_100_001_275, inside the bound. The element is the sixteenth,
    // so an accepted file shows the guard walked to it and the value came back in the field.
    const extra: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 1_800_000_000 } },
    });
    try std.testing.expectEqual(@as(u64, 1_800_000_000), extra.ple.head_vocab_sizes[15]);
    const short_of_range: Config = try config_of(.{});
    try std.testing.expectEqual(@as(u64, 0), short_of_range.ple.head_vocab_sizes[16]);
}

test "injects_ple names exactly the layer the `ple.layers` array holds" {
    const config: Config = try config_of(.{});
    try std.testing.expect(injects_ple(&config, 1)); // the real shard's layer: PLE injects
    try std.testing.expect(!injects_ple(&config, 0)); // below it
    try std.testing.expect(!injects_ple(&config, 2)); // above it, a DeltaNet layer
    try std.testing.expect(!injects_ple(&config, 47)); // the last layer of the fixture's model

    // The layer the file names, read from the array and asked back: a reader that hard-coded 1, or
    // left the field at its zero, answers differently at 47 and at 1.
    const high: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expect(injects_ple(&high, 47));
    try std.testing.expect(!injects_ple(&high, 1));

    // No PLE block at all: the gate key is gone, so every field of `Ple` is zero and no layer
    // injects -- including layer 0, which is the index the zeroed field names.
    const none: Config = try config_of(.{ .omitted_key = key_ple_layers });
    try std.testing.expect(!injects_ple(&none, 0));
    try std.testing.expect(!injects_ple(&none, 1));
}

test "a PLE head size past the row index is refused before that sum is taken" {
    // The fixture cannot express this pair: `Element_at.value` is `i64`, so the largest size a
    // broken row can carry is `maxInt(i64)`, and the bound plus that still fits a `u64` -- that sum
    // would not trap. The call goes to the guard directly, the way the test below goes to the array
    // reader. The offset is at the bound and the size is `maxInt(u64)`, the pair whose sum would
    // trap: without the size half of the guard, `offset + size` is a `u64` overflow and the answer
    // is `panic: integer overflow`, not the `PleHeadRangeInvalid` the test asks for.
    var ple: Ple = .{};
    // A `Ple` assembled field by field starts where `read_ple` starts: every field at zero, the
    // three array fields included, which is the answer a file with no PLE block gives back.
    try std.testing.expectEqual(std.mem.zeroes(Ple), ple);
    ple.head_count = 1;
    ple.head_offsets[0] = ple_head_range_max; // `maxInt(i32)`, the bound itself
    ple.head_vocab_sizes[0] = std.math.maxInt(u64); // past any bound the sum could hold
    try std.testing.expectError(error.PleHeadRangeInvalid, check_ple_head_ranges(&ple));
}

test "an array read zeroes the caller's slots past the elements the file holds" {
    // `read_ple` zeroes the whole `Ple` struct before it asks for any array, so no fixture shows
    // what this reader does with the slots past an array's count. This call hands it a field full
    // of a value the fixture's rows never hold, and asks for the fixture's three multiplier rows
    // out of the eight slots the field has.
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var slots: [ple_ngram_size_max]u64 = @splat(std.math.maxInt(u64));
    try get_int_array(&file, key_ple_layer_multipliers, u64, &slots, 3);
    try std.testing.expectEqual(@as(u64, 23_703_573_157_769), slots[0]);
    try std.testing.expectEqual(@as(u64, 20_109_073_645_365), slots[1]);
    try std.testing.expectEqual(@as(u64, 8_052_911_324_071), slots[2]);
    for (slots[3..]) |slot| try std.testing.expectEqual(@as(u64, 0), slot); // the five others
}
