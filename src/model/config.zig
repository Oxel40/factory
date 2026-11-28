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
const gguf_metadata = @import("../gguf/metadata.zig");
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
    PleHeadCountMismatch, // head_count is not (ngram_size - 1) * heads_per_ngram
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
pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays the reference reads after the scalars: the rolling-hash multipliers, and
/// the per-head offset and size of each head's hashed-embedding table. The reference reads them
/// with its array reader, which compares the element count against the length it asked for
/// (`src/llama-model-loader.cpp:375-381`); the length of each comes from a count read above it.
pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one. The interval is the rule this runtime
/// uses, and the reference lets this list win wherever both keys are present
/// (`src/models/qwen4exp.cpp:128`), so a file that carries it is refused rather than half-read.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// The two limits of the PLE op, named by the file that owns them: a `Config` whose PLE counts fall
/// outside them describes a block this runtime cannot address.
pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
pub const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds. The reference reads it into a
/// `std::array<int, 4>` and requires exactly that length
/// (`src/llama-hparams.h:164`, `src/models/qwen4exp.cpp:31`). Units: sections.
pub const rope_section_count: u32 = 4;

/// How many layer indices `qwen4exp.ple.layers` may hold. The reference loops the array but refuses
/// a second PLE layer (`src/models/qwen4exp.cpp:73-77`), so this runtime reads one. Units: layers.
pub const ple_layer_count: u32 = 1;

/// The largest row index the PLE gather can address. The reference narrows the file's `uint64`
/// offset and size to a `uint32` row index and rejects a pair that does not fit
/// (`src/models/qwen4exp.cpp:115-124`), so a pair has to stay inside a signed 32-bit range.
/// Units: vocabulary rows.
pub const ple_head_range_max: u64 = std.math.maxInt(i32);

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
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`, and `hyper_connection
/// .count` is `hyper_connection_count`, so no rule turns one name into the other. `from_metadata`
/// reads one row per `Config` field, in field order; a field with no row here is a compile error.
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
    /// `read_ple` always stores that product; `validate` refuses a hand-built group whose count
    /// differs from it, so every consumer that indexes an array by it reads the product.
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
    assert(no_ple.head_offsets.len == ple_head_count_max); // the cap `validate` bounds by
}

/// Which kind of mixer one layer runs — the two kinds the reference sets per layer in its
/// `is_recr_impl` bitset (`src/models/qwen4exp.cpp:127-134`).
pub const Layer_kind = enum { delta_net, attention };

/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
/// No defaults: a `Config` of a real model only ever comes out of `from_metadata`, which requires
/// every key the table holds and runs `validate` over the relations and ranges below. A `Config`
/// assembled by hand is the same plain struct, so its holder owes that same `validate` call to
/// every consumer that indexes an array by one of these counts or prices a dimension from one.
/// Nothing is derived except the PLE group's head count, whose two factors the file does declare,
/// so every later layer reads what the file said.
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
    try validate(&config); // the one place a `Config`'s counts are bounded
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
    // The two per-head ranges are not checked here: `validate` takes the whole `Config`, which is
    // where every consumer of one can rely on them, and it reaches a hand-assembled `Config` too.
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
    return ple;
}

/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, a
/// size past it, or a pair whose sum passes it, names a table this runtime cannot address
/// (`src/models/qwen4exp.cpp:115-124`, where the reference narrows both `uint64` to a `uint32` row
/// index and rejects what does not fit, its size test at `:118` running before the sum at `:119`).
/// Each half is bounded on its own before the sum is taken because `+` on a `u64` traps on
/// overflow: a size past the bound answers this error rather than a panic. The bound is
/// `ple_head_range_max` rather than `maxInt(u32)`: the row index is signed. `validate` runs this
/// over the whole `Config`, so a `Config` assembled by hand is bounded the same way as one read
/// out of a file, and it has bounded `head_count` by the two fields' own length before the walk
/// below runs, which is what the assert there is paired with.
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

/// Every relation and range a `Config` must satisfy, in the one place they are checked. All
/// operating errors, never assertions: a `Config` from a corrupt file is bad input, and a caller
/// that assembles one by hand can put any number in it, so a consumer that indexes an array by a
/// config count, or multiplies counts into a dimension, relies on this having run. Guards in
/// order: the three `u32` relations first, because a `Config` that declares no PLE block returns
/// at its zero head count and still has to satisfy them; then the PLE group, whose zero head count
/// is the marker `injects_ple` reads for a model with no PLE block at all -- `read_ple` zeroes the
/// whole group in that case, so a block with no heads has no range of its own left to bound.
/// `from_metadata` calls this last, over the `Config` it read; the bounds `read_ple` sets on its
/// own numbers are the same ones earlier, because the counts there price the length of the array
/// read after them.
pub fn validate(config: *const Config) Error!void {
    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
    if (!divides(config.block_count, config.full_attention_interval)) {
        return error.BlockCountNotMultiple;
    }
    const ple: *const Ple = &config.ple;
    if (ple.head_count == 0) return; // no PLE block: the marker every consumer reads
    try check_ple_lengths(ple);
    // The n-gram length the PLE op implements, and the length `layer_multipliers` holds slots for.
    if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) {
        return error.PleNgramSizeInvalid;
    }
    // The head count indexes the two per-head arrays, so it is bounded by their own length before
    // any walk of them runs.
    if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;
    // The count is the one the two factors the file declares derive. `read_ple` stores only that
    // product, so this guard is a hand-built `Config`'s: every later layer sizes and indexes its
    // per-head arrays by `head_count`, and a count no `(ngram_size - 1) * heads_per_ngram` gives
    // is a set of counts no model has. The product is taken in `u64` because `*` on a `u32` traps,
    // and the subtraction is safe because the n-gram guard above refused everything below 2.
    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
    if (ple.layers >= config.block_count) return error.PleLayerOutOfRange; // a layer of this model
    try check_ple_head_ranges(ple);
    // Postcondition: the two arrays a consumer indexes by `head_count` hold the slots it names.
    assert(ple.head_count <= ple.head_offsets.len);
    assert(ple.layers < config.block_count); // Paired with the guard, in the field's own width.
    assert(ple.ngram_size <= ple.layer_multipliers.len); // the other array these counts price
    assert(ple.head_count == derived); // Paired with the guard that compared the product.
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
