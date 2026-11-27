//! The GGUF fixture every test of `config.zig` builds its `Config` on: one whole metadata-only
//! shard written by this repository's own writer `gguf/builder.zig`, with one entry per key of
//! `key_reads` and of `ple_key_reads` of `config.zig`, plus the architecture key; the byte map
//! that prices that shard entry by entry; the two tables of values it is written from; and the
//! helpers that write it, vary it one key at a time, and read it back. Tests are its only callers,
//! as `gguf/builder.zig`'s are: nothing in the runtime imports this file, and the runtime reaches
//! the same reader through `config.zig`'s `from_metadata`. Each test declares its own
//! `fixture_buffer_bytes` buffer and keeps it alive as long as it holds the `File`: `gguf.parse`
//! copies no bytes, so every key and string value it hands back is a view into that buffer.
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
const key_reads = config.key_reads;
const ple_key_reads = config.ple_key_reads;
const ple_head_count_max = config.ple_head_count_max;
const rope_section_count = config.rope_section_count;
const ple_layer_count = config.ple_layer_count;

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate. Sharing `key_reads` between this table and the reads above would
/// move a typo in a row to both sides at once, and every test below would still pass while the
/// real file's keys went unread. The comptime block below is what keeps the two tables aligned.
pub const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
/// and one row per key of `ple_key_reads`, holding the values dumped out of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — every one of them `uint32` or
/// `float32` in the real file, as `docs/ROADMAP.md` records them. The two rows whose value here is
/// not the value the real file holds are marked below.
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

/// How to vary the fixture: drop one entry, or write a different value under one entry. Both name
/// keys by literal string, and both are `null` in the default, which is the real model's file.
pub const Fixture = struct {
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
pub const fixture_buffer_bytes: u64 = 3_072;

/// Bytes of the fixture's GGUF header: magic 4, version 4, tensor count 8, entry count 8. Units:
/// bytes -- the 24 `gguf/header.zig` declares as `header_size_bytes` and its `parse` reads.
const fixture_header_bytes: u64 = gguf_header.header_size_bytes;

/// Test helper: prices one row of `fixture_specs` for the byte map a test checks.
/// Bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix and its
/// bytes, the value's 4-byte type id, and the value at its own width — the eight integers at
/// theirs, `bool` at 1, a string as its 8-byte length plus its bytes. The `array` tag is the one
/// the fixture never writes and `write_entry` refuses, so it is refused here too. The price is
/// checked entry by entry against what the writer really did, in `build_fixture`. Units: bytes.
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

/// Test helper: the `fixture_specs` row written under `key`, so a test that drops or lengthens
/// that one entry takes its size from the table instead of typing a byte count by hand.
pub fn spec_row(key: []const u8) Spec {
    var found: ?Spec = null;
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) found = spec;
    }
    assert(found != null); // Precondition: the caller names a key the table holds
    return found.?;
}

/// Test helper: prices one row of `array_specs` for the byte map a test checks.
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

/// Test helper: how many elements the fixture writes under an array key.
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
pub fn table_u32(key: []const u8) u32 {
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
pub const fixture_infos_end: u64 = blk: {
    var total: u64 = fixture_header_bytes;
    for (fixture_specs) |spec| total += spec_bytes(spec);
    for (array_specs) |spec| total += array_spec_bytes(spec);
    break :blk total;
};

/// The whole fixture: `fixture_infos_end` rounded up to the alignment `finish` pads to. Units:
/// bytes. `gguf_tensor_info.data_start` is the rounding rule `parse` uses and `finish` calls.
pub const fixture_bytes: u64 =
    gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);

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

/// Test helper: does one of this fixture's optional keys name `name`?
/// Does the fixture name `name` with its optional key? `null` names nothing, so matches none.
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// Test helper: writes one fixture entry, whichever `Value` tag it carries.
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
    // The price the byte map charges for this row, against what the writer really did.
    assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));
}

/// Test helper: writes the fixture's whole metadata-only shard into `buffer`.
/// The fixture's bytes: the entries of `fixture_specs` and `array_specs` (minus `omitted_key`, with
/// `replacement` under `replaced_key`, `replacement2` under `replaced_key2`, and one `array_specs`
/// row broken in place), no tensor infos, padding to the default alignment, and no data section.
/// The entry count is counted before `init` sees it, and again after, because `finish` asserts the
/// promise and an off-by-one here would abort the test rather than report it.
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

/// Test helper: the fixture's bytes, built and parsed back into a `gguf.File`.
/// The fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a real `File` and
/// not a hand-made one. The caller owns the buffer and deinits the file: `gguf.parse` copies
/// nothing, so every key and string value in `file.entries` is a view of `buffer`, which is why
/// the buffer comes in from the test instead of being declared here — a local array of this
/// function's own frame would be dead before the caller read a single entry back.
pub fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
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
