//! What a `Config` is and what holds of one: the types that the reader of `config.zig` fills, the
//! relations and ranges that bound a filled `Config`, and the two questions every later layer asks
//! of one -- which mixer layer *n* runs, and whether PLE injects there. The relations are operating
//! errors, never assertions: a `Config` from a corrupt file is bad input, and a caller that
//! assembles one by hand can put any number in it. Nothing here reads a file: `config.zig` imports
//! this file, and this file imports no model file, so the two concerns change apart.

const std = @import("std");
const assert = std.debug.assert;

const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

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

/// The two limits of the PLE op, named by the file that owns them.
pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
pub const ple_head_count_max: u32 = ple_rows.head_count_max;

/// How many sections `qwen4exp.rope.dimension_sections` holds: the reference reads it into
/// `rope_sections`, a `std::array<int, 4>` in `llama-hparams.h`. Units: sections.
pub const rope_section_count: u32 = 4;

/// The largest row index the PLE gather can address; the row index it computes is signed 32-bit.
pub const ple_head_range_max: u64 = std.math.maxInt(i32);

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
pub fn check_ple_lengths(ple: *const Ple) Error!void {
    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
    assert(ple.conv_kernel > 0); // Paired with the guard above.
    assert(ple.embedding_length_per_layer_input > 0);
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
