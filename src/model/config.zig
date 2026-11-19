//! The model's hyperparameters: the 25 `qwen4exp.*` keys of `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`, and the one question every later layer asks of them —
//! is layer *n* a full-attention layer. Everything above this file gets its shapes from here, so
//! a wrong number here is a wrong shape everywhere: the reads are strict about types and the
//! relations between the counts are checked as operating errors, never asserted.
//!
//! `general.architecture` is checked **before** any hyperparameter is read, because a file for
//! another architecture may hold these same keys with meanings that do not apply here: refusing
//! has to come first, not after 25 keys happened to parse. `general.architecture` is the only key
//! of the 26 that is not prefixed with `qwen4exp.` (`docs/GGUF.md`, "Metadata").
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
};

/// The only architecture this runtime runs (`docs/ROADMAP.md`). Every key below is this name plus
/// a dot, which is why the name is a constant rather than a literal inside `check_architecture`.
pub const architecture_name: []const u8 = "qwen4exp";

/// The architecture key, the one of the 26 that carries no architecture prefix.
const key_general_architecture: []const u8 = "general.architecture";

// The 25 hyperparameter keys, spelled exactly as `docs/ROADMAP.md` names them. Each is read once,
// by name, into the field of the same name.
const key_block_count: []const u8 = "qwen4exp.block_count";
const key_context_length: []const u8 = "qwen4exp.context_length";
const key_embedding_length: []const u8 = "qwen4exp.embedding_length";
const key_head_count: []const u8 = "qwen4exp.attention.head_count";
const key_head_count_kv: []const u8 = "qwen4exp.attention.head_count_kv";
const key_attention_key_length: []const u8 = "qwen4exp.attention.key_length";
const key_attention_value_length: []const u8 = "qwen4exp.attention.value_length";
const key_layer_norm_rms_epsilon: []const u8 = "qwen4exp.attention.layer_norm_rms_epsilon";
const key_rope_dimension_count: []const u8 = "qwen4exp.rope.dimension_count";
const key_rope_freq_base: []const u8 = "qwen4exp.rope.freq_base";
const key_expert_count: []const u8 = "qwen4exp.expert_count";
const key_expert_used_count: []const u8 = "qwen4exp.expert_used_count";
const key_expert_feed_forward_length: []const u8 = "qwen4exp.expert_feed_forward_length";
const key_expert_shared_feed_forward_length: []const u8 =
    "qwen4exp.expert_shared_feed_forward_length";
const key_full_attention_interval: []const u8 = "qwen4exp.full_attention_interval";
const key_ssm_conv_kernel: []const u8 = "qwen4exp.ssm.conv_kernel";
const key_ssm_state_size: []const u8 = "qwen4exp.ssm.state_size";
const key_ssm_group_count: []const u8 = "qwen4exp.ssm.group_count";
const key_ssm_time_step_rank: []const u8 = "qwen4exp.ssm.time_step_rank";
const key_ssm_inner_size: []const u8 = "qwen4exp.ssm.inner_size";
const key_hyper_connection_count: []const u8 = "qwen4exp.hyper_connection.count";
const key_hyper_connection_low_rank: []const u8 = "qwen4exp.hyper_connection.low_rank";
const key_indexer_head_count: []const u8 = "qwen4exp.attention.indexer.head_count";
const key_indexer_key_length: []const u8 = "qwen4exp.attention.indexer.key_length";
const key_indexer_top_k: []const u8 = "qwen4exp.attention.indexer.top_k";

/// The hyperparameters of `architecture_name`, one field per key, in key order. No defaults: a
/// `Config` only ever comes out of `from_metadata`, which requires all 25 keys. The three `u32`
/// relations the task names are checked there; nothing is derived, so every later layer reads
/// exactly what the file declared.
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
};

/// The `Config` this file declares: architecture checked first, then the 25 reads in field order,
/// then the relations between them. The function owns no check of its own — every guard lives in
/// the helper it belongs to, so the order of the guards is the order of the calls here: a wrong
/// architecture answers before a missing key is noticed, and a value no `u32` holds is refused
/// before any relation looks at it. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    // The longest of the 25 reads: its key constant and its field name do not fit on one line, so
    // it is named here and the literal below stays inside the column limit.
    const shared_feed_forward: u32 = try get_u32(file, key_expert_shared_feed_forward_length);

    const config: Config = .{
        .block_count = try get_u32(file, key_block_count),
        .context_length = try get_u32(file, key_context_length),
        .embedding_length = try get_u32(file, key_embedding_length),
        .head_count = try get_u32(file, key_head_count),
        .head_count_kv = try get_u32(file, key_head_count_kv),
        .attention_key_length = try get_u32(file, key_attention_key_length),
        .attention_value_length = try get_u32(file, key_attention_value_length),
        .layer_norm_rms_epsilon = try get_f32(file, key_layer_norm_rms_epsilon),
        .rope_dimension_count = try get_u32(file, key_rope_dimension_count),
        .rope_freq_base = try get_f32(file, key_rope_freq_base),
        .expert_count = try get_u32(file, key_expert_count),
        .expert_used_count = try get_u32(file, key_expert_used_count),
        .expert_feed_forward_length = try get_u32(file, key_expert_feed_forward_length),
        .expert_shared_feed_forward_length = shared_feed_forward,
        .full_attention_interval = try get_u32(file, key_full_attention_interval),
        .ssm_conv_kernel = try get_u32(file, key_ssm_conv_kernel),
        .ssm_state_size = try get_u32(file, key_ssm_state_size),
        .ssm_group_count = try get_u32(file, key_ssm_group_count),
        .ssm_time_step_rank = try get_u32(file, key_ssm_time_step_rank),
        .ssm_inner_size = try get_u32(file, key_ssm_inner_size),
        .hyper_connection_count = try get_u32(file, key_hyper_connection_count),
        .hyper_connection_low_rank = try get_u32(file, key_hyper_connection_low_rank),
        .indexer_head_count = try get_u32(file, key_indexer_head_count),
        .indexer_key_length = try get_u32(file, key_indexer_key_length),
        .indexer_top_k = try get_u32(file, key_indexer_top_k),
    };
    try validate(&config);
    // A field added without a read, or a read without a field, trips the first; the second is the
    // arithmetic of the contract: reaching here means 25 keys plus the architecture were found.
    assert(@typeInfo(Config).@"struct".field_names.len == 25);
    assert(file.entries.len >= 26);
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

/// The three relations the task names. All operating errors, never assertions: a `Config` from a
/// corrupt file is bad input, and the caller has to be told which relation broke.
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
// Tests: a GGUF fixture with the real model's 26 entries, built by this repository's own writer.
// Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long as it holds
// the `File`: `gguf.parse` copies no bytes, so every key and string value it hands back is a view
// into that buffer.
// ---------------------------------------------------------------------------

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate. Sharing `key_*` constants between this table and the reads above
/// would move a typo in a constant to both sides at once, and every test below would still pass
/// while the real file's keys went unread.
const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The 26 entries, in file order: `general.architecture` and the 25 keys, holding the values
/// dumped out of `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them
/// `uint32` or `float32` in the real file, as `docs/ROADMAP.md` records them.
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
};

/// How to vary the fixture: drop one entry, or write a different value under one entry. Both name
/// keys by literal string, and both are `null` in the default, which is the real model's file.
const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
};

/// The fixture declares no tensors, so it has no data section: `finish` only pads.
const no_data: []const u8 = &.{};

/// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
/// the exact prefix, so the slack never reaches a test.
const fixture_buffer_bytes: u64 = 1_536;

/// Where the 26 entries end: 24 header + 1178 entry bytes. Units: bytes.
const fixture_infos_end: u64 = 1_202;

/// The whole fixture: `fixture_infos_end` rounded up to `gguf.alignment_default`. Units: bytes.
const fixture_bytes: u64 = 1_216;

/// Entries in the fixture: `general.architecture` plus the 25 keys. Units: entries.
const fixture_entry_count: u64 = 26;

comptime {
    assert(fixture_entry_count == fixture_specs.len); // The count the header will declare.
    assert(fixture_infos_end < fixture_buffer_bytes); // And the scratch space holds it.
}

/// Does the fixture name `name` with its optional key? `null` names nothing, so matches none.
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// One fixture entry, whichever of the 13 `Value` tags it carries — which is what lets a test put
/// any GGUF type under any key. Arrays are the one tag the fixture never uses: no config key of
/// this task holds one, and the builder writes arrays of strings only.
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
        .array => unreachable, // no config key of this task holds an array
    }
    assert(builder.position > before); // Something landed.
    // A key always costs its eight-byte length prefix and its bytes, and no value is zero bytes.
    assert(builder.position - before >= 8 + @as(u64, key.len));
}

/// The fixture's bytes: the 26 entries (minus `omitted_key`, with `replacement` under
/// `replaced_key`), no tensor infos, padding to the default alignment, and no data section. The
/// entry count is counted before `init` sees it, and again after, because `finish` asserts the
/// promise and an off-by-one here would abort the test rather than report it.
fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
    assert(@as(u64, buffer.len) == fixture_buffer_bytes); // Precondition: sized scratch.
    assert(fixture_specs.len == fixture_entry_count); // The table is the count, not the constant.

    var entries: u64 = 0;
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    // The drop is real exactly when a key was named: this is what a no-op omission would trip.
    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)));

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var value: Value = spec.value;
        if (matches(spec.key, fixture.replaced_key)) value = fixture.replacement;
        if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
        try write_entry(&builder, spec.key, value);
    }
    // The promise `init` was given, counted independently above. The absolute byte map — 1_202
    // bytes of entries — only describes the unmodified fixture: dropping an entry or writing a
    // narrower value under one moves every entry after it.
    assert(builder.metadata_written == entries);
    const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null; // the third key a test may rewrite, in a file of its own
    if (plain_file) {
        assert(builder.position == fixture_infos_end);
    }
    return builder.finish(gguf.alignment_default, no_data);
}

/// The fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a real `File` and
/// not a hand-made one. The caller owns the buffer and deinits the file: `gguf.parse` copies
/// nothing, so every key and string value in `file.entries` is a view of `buffer`, which is why
/// the buffer comes in from the test instead of being declared here — a local array of this
/// function's own frame would be dead before the caller read a single entry back.
fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
    const bytes: []const u8 = try build_fixture(buffer, fixture);
    const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
    assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
    const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null; // the third key a test may rewrite, in a file of its own
    if (plain_bytes) {
        // The unmodified fixture, byte for byte: 1_202 of entries plus the padding to 1_216.
        assert(@as(u64, bytes.len) == fixture_bytes);
    }
    const file: gguf.File = try gguf.parse(allocator, bytes);
    // Every entry the header promised parsed, and exactly `dropped` of them were never written.
    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count);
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
    // Both fixture helpers assert where the plain fixture's bytes end — 1_202 of entries, padded
    // to 1_216 — and both switch that assert off for a modified fixture. Every modification the
    // other tests make lands inside the same 32-byte padding window (1_185..1_216), so a helper
    // that asserted on a *modified* fixture still passed. These three shapes leave the window, so
    // each one is an input a wrongly-timed byte-map assert panics on.

    // A dropped key: `general.architecture` costs 8 + 20 key bytes + 4 type id + 8 + 8 value = 48
    // bytes, so the entries stop at 1_202 - 48 = 1_154 and the file at 1_184, one alignment step
    // below the plain fixture. And a file with no architecture key misses a key.
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 1_184), @as(u64, dropped.bytes.len)); // 1_154 rounded up
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // all 26 are required

    // A longer architecture name: the value grows from 16 bytes (a `u64` length plus "qwen4exp")
    // to 37 (a length plus 29 bytes), so the entries end at 1_202 + 21 = 1_223 and the file at
    // 1_248, one alignment step *above* the plain fixture. The name is still not this runtime's.
    const other_name: []const u8 = "qwen4exp-not-the-architecture"; // 29 bytes, 21 more
    var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
    var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .string = other_name },
    });
    defer gguf.deinit(&longer, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 1_248), @as(u64, longer.bytes.len)); // 1_223 rounded up
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));

    // The same move through the fixture's *second* replacement, which no other test combines with
    // a length change: both helpers must keep their byte-map assert switched off for it too.
    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 1_248), @as(u64, second.bytes.len)); // one step above
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));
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

test "each of the 26 keys is required: dropping any one of them is MissingKey" {
    for (fixture_specs) |spec| {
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
        // `block_count` is dropped in the same file: an implementation that read the 25 keys
        // would answer `MissingKey` here, and the ordering of the guards would be untested.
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
    // every one of the four zeros below, which is the mutant this test exists to kill.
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
    // The fixture's own numbers, from the untouched file: 24 attention heads and 10 experts used.
    // They are what the two replacements below break, each in a different guard of `validate`.
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);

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
