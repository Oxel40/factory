//! The GGUF fixture every test of `config.zig` builds its `Config` on: one whole metadata-only
//! shard written by this repository's own writer `gguf/builder.zig`, with one entry per key of
//! `key_reads` and of `ple_key_reads`, plus the architecture key, the byte map that prices that
//! shard entry by entry, and the helpers that write it, vary it one key at a time, and read it
//! back. Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long as
//! it holds the `File`: `gguf.parse` copies no bytes, so every key and string value it hands back
//! is a view into that buffer.
const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture writer
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width

const config = @import("config.zig"); // the two read tables this fixture is built from

const Value = gguf_metadata.Value;
const Config = config.Config;
const Error = config.Error;
const from_metadata = config.from_metadata;
const key_reads = config.key_reads;
const ple_key_reads = config.ple_key_reads;
const ple_head_count_max = config.ple_head_count_max;
const rope_section_count = config.rope_section_count;
const ple_layer_count = config.ple_layer_count;

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate: sharing `key_reads` between this table and the reads above would
/// move a typo in a row to both sides at once, and every test below would still pass while the
/// real file's keys went unread.
pub const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
/// and one row per key of `ple_key_reads`, holding the values dumped out of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. The one row whose value here is
/// not the real file's is marked below (the file holds 248056 under that key).
pub const fixture_specs = [_]Spec{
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
    // What is written is the end-of-text id plus one, so the id read from this key and the id the
    // fallback substitutes can never be mistaken for each other.
    .{ .key = "qwen4exp.ple.image_token_id", .value = .{ .uint32 = 248_045 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .uint32 = 160 } },
};

/// One array row of a fixture: the key, and the file's own elements typed. They live in their own
/// table because `Value`'s array payload is raw bytes, while the element type of the row is exactly
/// what `get_int_array` guards.
pub const Array_spec = struct { key: []const u8, elements: Array_elements };
/// The elements of one array row, typed: the width of an element and the type id the file stores
/// for it go together.
pub const Array_elements = union(enum) {
    int32_array: []const i32,
    uint64_array: []const u64,
};

/// The five array rows, in the order the reader asks for them. Every value is the value shard 1
/// of `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` holds there, read back with the
/// product's own parser.
pub const array_specs = [_]Array_spec{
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

/// How to vary the fixture: one entry omitted, two written with a different value, one added
/// after the rows, and up to two `array_specs` rows written differently from the file.
pub const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
    added_key: ?[]const u8 = null, // a key the table above does not hold, written after its rows
    added_value: Value = .{ .uint32 = 0 },
    // One row of `array_specs` written differently from the file: `broken_array_key` names the
    // row and `broken_array` says how -- the type its elements are, their count, or the value of
    // one element this runtime has to address.
    broken_array_key: ?[]const u8 = null,
    broken_array: Broken_array = .{ .element_count = 0 },
    broken_array_key2: ?[]const u8 = null,
    broken_array2: Broken_array = .{ .element_count = 0 },
};

/// How `broken_array_key`'s row differs from the file's. `element_at`'s value is `i64` so a test
/// can write a negative layer index as easily as a row index past the bound; the row's own type
/// bounds it.
const Broken_array = union(enum) {
    wrong_element_type, // the count the key prices, at the other array type's width
    element_type_at_count: u64, // that other type, at exactly this many elements
    element_count: u64, // exactly this many elements, whatever the file's counts imply
    element_at: Element_at, // the file's own elements, one of them rewritten
};

const Element_at = struct { index: u64, value: i64 };

/// The fixture declares no tensors, so it has no data section: `finish` only pads.
const no_data: []const u8 = &.{};

/// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
/// the exact prefix, so the slack never reaches a test.
pub const fixture_buffer_bytes: u64 = 3_072;

/// Bytes of the fixture's GGUF header. Units: bytes -- the 24 `gguf/header.zig` declares as
/// `header_size_bytes` and its `parse` reads.
const fixture_header_bytes: u64 = gguf_header.header_size_bytes;

/// Test helper: bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix
/// and its bytes, the value's 4-byte type id, and the value at its own width. The `array` tag is
/// the one the fixture never writes and `write_entry` refuses, so it is refused here too.
pub fn spec_bytes(spec: Spec) u64 {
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

/// Test helper: the `fixture_specs` row written under `key`, so a test names the key it varies.
pub fn spec_row(key: []const u8) Spec {
    var found: ?Spec = null;
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) found = spec;
    }
    assert(found != null); // Precondition: the caller names a key the table holds
    return found.?;
}

/// Test helper: bytes one `array_specs` row costs `write_entry`: the key as `spec_bytes` prices
/// it, the array's head -- the element type's 4-byte id and the 8-byte count -- and the elements.
fn array_spec_bytes(spec: Array_spec) u64 {
    const elements: u64 = switch (spec.elements) {
        .int32_array => |values| 4 * @as(u64, values.len),
        .uint64_array => |values| 8 * @as(u64, values.len),
    };
    // A row with no elements still costs its key and the two heads.
    return 8 + @as(u64, spec.key.len) + 4 + gguf_metadata.array_header_size_bytes + elements;
}

/// Test helper: how many elements the fixture writes under `key`. The two index arrays are as
/// long as the field they fill, whatever the file says; the three PLE value arrays are as long as
/// the counts this fixture writes, because that is what a real file does: the reference prices
/// `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at the head count it
/// derives, in `llama_model_qwen4exp::load_arch_hparams`. A test that moves a PLE count moves the
/// array length with it, so the count guard stays separate from the guard on the array length.
fn array_element_count(key: []const u8, ngram_written: u64, head_count_written: u64) u64 {
    if (std.mem.eql(u8, key, "qwen4exp.rope.dimension_sections")) return rope_section_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layers")) return ple_layer_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layer_multipliers")) return ngram_written;
    return head_count_written; // the two per-head arrays, one element per derived head
}

/// The longest array row the fixture ever writes: a file whose PLE head count passes the bound is
/// refused before its arrays are read. Units: elements.
const array_elements_max: u64 = ple_head_count_max;

comptime {
    assert(rope_section_count <= array_elements_max);
    assert(ple_layer_count <= array_elements_max);
}

/// Test helper: the value an element of a row of the wrong element type carries. Such a row's
/// elements come from the scratch of the other width, which this row never wrote, so they hold a
/// value no correct fixture can hold.
const fixture_unwritten_i32: i32 = std.math.maxInt(i32);
const fixture_unwritten_u64: u64 = std.math.maxInt(u64);

/// Test helper: the elements of `spec` as this fixture writes them -- the row's own values, its
/// one value repeated to reach `count` or its tail dropped to stop there, and `broken` in place.
fn array_elements_for(
    spec: Array_spec,
    count: u64,
    broken: ?Broken_array,
    int32_scratch: []i32,
    uint64_scratch: []u64,
) Array_elements {
    assert(count <= array_elements_max); // Precondition: a row the table bounds, or a test's count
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

/// Test helper: the `uint32` the table itself holds under `key`, before any replacement.
pub fn table_u32(key: []const u8) u32 {
    for (fixture_specs) |spec| {
        if (!std.mem.eql(u8, spec.key, key)) continue;
        assert(spec.value == .uint32); // Precondition: the row named is a `uint32` one
        return spec.value.uint32;
    }
    unreachable; // Precondition: the caller names a key the table holds
}

/// Where the fixture's entries end: the header plus one entry per row of each table. Units: bytes.
pub const fixture_infos_end: u64 = blk: {
    var total: u64 = fixture_header_bytes;
    for (fixture_specs) |spec| total += spec_bytes(spec);
    for (array_specs) |spec| total += array_spec_bytes(spec);
    break :blk total;
};

/// The whole fixture: `fixture_infos_end` rounded up to `finish`'s padding. Units: bytes.
pub const fixture_bytes: u64 =
    gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);

const fixture_entry_count: u64 = fixture_specs.len + array_specs.len;

comptime {
    assert(fixture_infos_end < fixture_buffer_bytes); // The scratch space holds the entries.
    assert(fixture_bytes >= fixture_infos_end); // Padded up, never down ...
    assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
    // The fixture holds one entry per key this file reads, plus the architecture key: a row
    // added to one table and not the other trips here rather than in every test below.
    assert(@as(u64, fixture_specs.len) == @as(u64, key_reads.len) + 1 +
        @as(u64, ple_key_reads.len) - arrays_named_by_reads);
    assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
    @setEvalBranchQuota(10_000);
    for (key_reads) |read| {
        assert(has_fixture_key(read.key)); // every key `from_metadata` asks for is in the fixture
    }
    for (ple_key_reads) |read| {
        assert(has_fixture_key(read.key)); // and the same for the PLE group's keys
    }
    assert(arrays_named_by_reads == 2); // which rows those are, not merely how many
}

/// Array rows whose key one of the two read tables names: the RoPE sections row, and the PLE gate
/// key. The rest are read inside `read_ple`, so they have no `Key_read` row of their own.
pub const arrays_named_by_reads: u64 = blk: {
    var count: u64 = 0;
    for (array_specs) |spec| {
        if (names_key(spec.key)) count += 1;
    }
    break :blk count;
};

/// Test helper: does one of the two fixture tables hold `key`?
pub fn has_fixture_key(key: []const u8) bool {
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

/// Test helper: does the fixture name `name` with its optional key? `null` names nothing.
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// Test helper: one fixture entry, whichever of the 13 `Value` tags it carries.
pub fn write_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    value: Value,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    comptime {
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
    assert(builder.position - before >= 8 + @as(u64, key.len));
}

/// Test helper: one row of `array_specs`, written with its elements' own width and type id.
pub fn write_array_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    elements: Array_elements,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    switch (elements) {
        .int32_array => |values| try builder.add_int_array(key, i32, values),
        .uint64_array => |values| try builder.add_int_array(key, u64, values),
    }
    assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));
}

/// Test helper: the fixture's bytes -- the entries of `fixture_specs` and `array_specs` (minus
/// `omitted_key`, with `replacement` under `replaced_key`, `replacement2` under `replaced_key2`,
/// and one `array_specs` row broken in place), no tensor infos, and padding to the alignment.
pub fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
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
    entries += @as(u64, @intFromBool(fixture.added_key != null));
    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
        @as(u64, @intFromBool(fixture.added_key != null)));

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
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
        assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
    }
    try write_array_entries(&builder, fixture, ngram_written, heads_written);
    if (fixture.added_key) |key| {
        const at: u64 = builder.position;
        try write_entry(&builder, key, fixture.added_value);
        assert(builder.position - at == spec_bytes(.{ .key = key, .value = fixture.added_value }));
    }
    assert(builder.metadata_written == entries);
    const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null; // and the key it adds
    if (plain_file) {
        assert(builder.position == fixture_infos_end);
    }
    return builder.finish(gguf.alignment_default, no_data);
}

/// Test helper: the `array_specs` rows, written after the scalar entries.
fn write_array_entries(
    builder: *gguf_builder.Builder,
    fixture: Fixture,
    ngram_written: u64,
    heads_written: u64,
) gguf_builder.Error!void {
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
        assert(fixture.broken_array_key == null or fixture.broken_array_key2 == null or
            !std.mem.eql(u8, fixture.broken_array_key.?, fixture.broken_array_key2.?));
        if (matches(spec.key, fixture.broken_array_key2)) {
            broken = fixture.broken_array2;
        }
        if (matches(spec.key, fixture.broken_array_key)) {
            broken = fixture.broken_array;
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

/// Test helper: the fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a
/// real `File` and not a hand-made one. The caller owns the buffer and deinits the file.
pub fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
    const bytes: []const u8 = try build_fixture(buffer, fixture);
    const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
    const added: u64 = @as(u64, @intFromBool(fixture.added_key != null)); // the one entry added
    assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
    const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null;
    if (plain_bytes) {
        assert(@as(u64, bytes.len) == fixture_bytes);
    }
    const file: gguf.File = try gguf.parse(allocator, bytes);
    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added);
    return file;
}

/// Test helper: the fixture of this file built and parsed, then read by `config.zig` into the
/// `Config` a test asks about. The caller owns the buffer.
pub fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

/// Test helper: asserts that the file one of these fixtures describes is refused by
/// `from_metadata` with `expected`.
pub fn expect_config_error(fixture: Fixture, expected: Error) !void {
    try std.testing.expectError(expected, config_of(fixture));
}
