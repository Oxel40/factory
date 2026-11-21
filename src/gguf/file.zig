//! A whole GGUF file in memory: the header's two counts size two arrays, and everything else the
//! `File` holds is a view into the caller's bytes (`docs/GGUF.md`, "Layout"). `parse` allocates
//! exactly twice, once for the metadata entries and once for the tensor infos, and never again;
//! `deinit` is the mirror of those two allocations.
//!
//! Two rules make a parsed `File` safe for as long as the buffer it borrows lives: every key,
//! name and array slice points into `bytes` (nothing is copied), and `check_data` refuses any
//! tensor whose bytes would run past the end of `bytes` **during the parse**, so no lookup on a
//! parsed file has to re-check anything. `tensor_data` re-checks anyway, with the same
//! arithmetic, because a `File` can also be assembled by hand.
//!
//! `general.alignment` is read before a single tensor info is parsed, because that alignment
//! governs the offsets inside those infos. An alignment that is not a power of two in
//! 1..alignment_max is refused as itself; falling back to the default instead would report
//! `MisalignedTensor` against a value the file never declared.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("builder.zig"); // test-only: the writer these tests build with
const gguf_cursor = @import("cursor.zig");
const gguf_header = @import("header.zig");
const gguf_metadata = @import("metadata.zig");
const gguf_tensor_info = @import("tensor_info.zig");
const gguf_tensor_type = @import("tensor_type.zig");

const Cursor = gguf_cursor.Cursor;
const Array = gguf_metadata.Array;
const Entry = gguf_metadata.Entry;
const Value = gguf_metadata.Value;
const ValueType = gguf_metadata.ValueType;
const TensorInfo = gguf_tensor_info.TensorInfo;
const TensorType = gguf_tensor_type.TensorType;

/// Every way `parse` can fail: the cursor's and the sub-parsers' failures, the two allocations',
/// and this file's own (`InvalidAlignment`, `TensorOutOfBounds`). Corrupt input is an error,
/// never an assertion. The tail is exactly `tensor_info.parse`'s and `byte_count`'s error sets,
/// so no sub-parser's error is lost on the way out.
pub const Error = gguf_header.Error || gguf_metadata.Error || error{
    InvalidAlignment,
    InvalidDimensionCount,
    MisalignedTensor,
    NotBlockAligned,
    OutOfMemory,
    Overflow,
    TensorOutOfBounds,
    TooManyElements,
    UnsupportedTensorType,
    ZeroDimension,
};

/// The metadata key that overrides the data section's alignment (`docs/GGUF.md`, "Metadata").
pub const key_general_alignment: []const u8 = "general.alignment";

/// The alignment of a file that does not declare one. Units: bytes. `docs/GGUF.md` states 32.
pub const alignment_default: u32 = 32;

/// Largest alignment this runtime accepts. Units: bytes. Beyond it a file's padding would be
/// larger than the tensors some models store next to it.
pub const alignment_max: u32 = 4_096;

comptime {
    // `read_alignment` divides offsets by the alignment, so the default has to be usable: a
    // power of two, and inside the range it enforces on declared values.
    assert(std.math.isPowerOfTwo(alignment_default));
    assert(alignment_default <= alignment_max);
    // A key the length of zero would make `find_entry` match every empty key in the file.
    assert(key_general_alignment.len > 0);
}

/// A parsed GGUF file. `bytes` is **borrowed**: every key, name and array slice in `entries` and
/// `tensors` points into it, so the caller must keep that buffer alive. `entries` and `tensors`
/// are the only owned fields, and `deinit` releases them. `data_start` is the offset in `bytes`
/// where the tensor data section begins, and every `TensorInfo.offset` is relative to it.
pub const File = struct {
    bytes: []const u8,
    alignment: u32,
    data_start: u64,
    entries: []Entry,
    tensors: []TensorInfo,
};

/// The whole file in `bytes`: header, `metadata_count` entries and `tensor_count` tensor infos,
/// into two arrays sized by the header's own counts and never resized. The counts come from
/// `header.parse`, which already bounds them, so these are the only two allocations this function
/// makes. The alignment is read after the entries and **before** the tensor infos, because the
/// infos' offsets are only meaningful against it.
pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) Error!File {
    const length: u64 = @intCast(bytes.len);
    var cursor: Cursor = .{ .bytes = bytes, .position = 0 };
    const header = try gguf_header.parse(&cursor);

    const entries: []Entry = try allocator.alloc(Entry, header.metadata_count);
    errdefer allocator.free(entries);
    for (entries) |*entry| entry.* = try gguf_metadata.parse_entry(&cursor);

    // Before any tensor info: `gguf_tensor_info.parse` divides each offset by this value, so
    // a bad alignment has to be refused rather than defaulted, whatever the infos say.
    const alignment: u32 = try read_alignment(entries);

    const tensors: []TensorInfo = try allocator.alloc(TensorInfo, header.tensor_count);
    errdefer allocator.free(tensors);
    for (tensors) |*tensor| tensor.* = try gguf_tensor_info.parse(&cursor, alignment);

    var file: File = .{
        .bytes = bytes,
        .alignment = alignment,
        .data_start = gguf_tensor_info.data_start(cursor.position, alignment),
        .entries = entries,
        .tensors = tensors,
    };
    // Every tensor's bytes are checked here, so a caller that holds a `File` never reads past
    // `bytes` again. A file cut off inside the padding counts as out of bounds too.
    try check_data(&file);

    assert(file.data_start % @as(u64, alignment) == 0); // A multiple of the declared alignment.
    assert(file.data_start >= cursor.position); // The nearest multiple at or after the infos.
    assert(file.data_start <= length); // And inside the caller's buffer, which `check_data` read.
    return file;
}

/// The file's alignment: the first `general.alignment` entry if there is one, else
/// `alignment_default`. Guards are ordered: a non-`u32` entry is refused without touching its
/// value, zero before `isPowerOfTwo` (which asserts its argument is positive), then the power of
/// two, then the ceiling. There is no silent fallback: a declared alignment this runtime cannot
/// use is a corrupt file, not a hint to ignore.
fn read_alignment(entries: []const Entry) Error!u32 {
    var alignment: u32 = alignment_default;
    const found: ?Entry = find_entry(entries, key_general_alignment);
    if (found) |entry| {
        if (std.meta.activeTag(entry.value) != .uint32) return error.InvalidAlignment;
        alignment = entry.value.uint32;
    }
    if (alignment == 0) return error.InvalidAlignment; // Must precede isPowerOfTwo: it asserts.
    if (!std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment; // 3, 6, 48, 4095 ...
    if (alignment > alignment_max) return error.InvalidAlignment; // 4097, 8192, maxInt(u32) ...
    assert(alignment >= 1); // Postcondition: safe to divide an offset by it.
    assert(alignment <= alignment_max); // Paired: inside the range callers may assume.
    return alignment;
}

/// Refuses any tensor whose bytes do not fit in what is left of `bytes` after `data_start`. This
/// is the parse-time check that makes `tensor_data` total for a parsed file. A file whose data
/// section never starts at all (cut off inside the padding after the last tensor info) is
/// `TensorOutOfBounds` like any other, because nothing was misread in the headers to report.
fn check_data(file: *const File) Error!void {
    const length: u64 = @intCast(file.bytes.len);
    if (file.data_start > length) return error.TensorOutOfBounds; // The padding was cut off.
    const capacity: u64 = length - file.data_start; // Cannot underflow: the guard above.
    assert(capacity < length); // The whole header region is subtracted, never zero bytes.

    for (file.tensors) |info| {
        const size: u64 = try gguf_tensor_info.byte_count(&info);
        assert(size >= 1); // A parsed tensor is at least one whole block of its type.
        // The offset is bounded before it is subtracted, so an offset past the data section is
        // refused rather than underflowing the comparison that follows.
        if (info.offset > capacity) return error.TensorOutOfBounds;
        if (size > capacity - info.offset) return error.TensorOutOfBounds;
    }
}

/// The first entry with this key, or null. Duplicate keys are legal GGUF, and the first wins:
/// the postcondition below is what pins that, since a last-wins implementation reaches it with a
/// later duplicate still in the array.
fn find_entry(entries: []const Entry, key: []const u8) ?Entry {
    for (entries, 0..) |entry, index| {
        if (std.mem.eql(u8, entry.key, key)) {
            for (entries[0..index]) |earlier| assert(!std.mem.eql(u8, earlier.key, key));
            return entry;
        }
    }
    return null; // Negative space: no entry has this key, exactly as searched.
}

/// The value of the first entry with this key, or null. Keys are compared exactly: GGUF keys are
/// case-sensitive and a prefix of a key is not that key.
pub fn find_metadata(file: *const File, key: []const u8) ?Value {
    const entry: Entry = find_entry(file.entries, key) orelse return null;
    // Paired with `find_entry`'s comparison: the value handed back belongs to this exact key.
    assert(std.mem.eql(u8, entry.key, key));
    return entry.value;
}

/// The first tensor info with this name, or null. Duplicate names are legal GGUF and the first
/// wins, the same rule `find_entry` states for keys.
pub fn find_tensor(file: *const File, name: []const u8) ?TensorInfo {
    for (file.tensors, 0..) |info, index| {
        if (std.mem.eql(u8, info.name, name)) {
            for (file.tensors[0..index]) |earlier| assert(!std.mem.eql(u8, earlier.name, name));
            return info;
        }
    }
    return null; // Negative space: no tensor has this name.
}

/// The `size` bytes of one tensor, a slice of `file.bytes` and never a copy. The bounds are
/// re-checked with `check_data`'s arithmetic, because `File` is a plain struct and a caller can
/// assemble one by hand. `find_tensor` and `file.tensors` hand out copies, so the info a caller
/// holds is not necessarily one this parse produced.
pub fn tensor_data(file: *const File, info: *const TensorInfo) Error![]const u8 {
    assert(info.offset % @as(u64, file.alignment) == 0); // Precondition `parse` established.
    const size: u64 = try gguf_tensor_info.byte_count(info);
    const length: u64 = @intCast(file.bytes.len);
    if (file.data_start > length) return error.TensorOutOfBounds; // As in `check_data`.
    const capacity: u64 = length - file.data_start; // Cannot underflow: the guard above.
    if (info.offset > capacity) return error.TensorOutOfBounds; // Before the subtraction below.
    if (size > capacity - info.offset) return error.TensorOutOfBounds;

    const first: u64 = file.data_start + info.offset;
    assert(first >= file.data_start); // Offsets add to a later byte, never wrap or precede.
    const data: []const u8 = file.bytes[first .. first + size];
    assert(data.len + first <= @as(u64, file.bytes.len)); // The slice ends inside `bytes`.
    return data;
}

/// Releases the two arrays `parse` allocated. `bytes` is borrowed and stays the caller's. The two
/// lengths are zeroed so a lookup after `deinit` finds nothing instead of walking freed memory;
/// freeing twice, or leaking one array, is what `std.testing.allocator` catches in the test.
pub fn deinit(file: *File, allocator: std.mem.Allocator) void {
    // Precondition, read before anything is released: `parse` sized both arrays from the header's
    // own counts, and `header.parse` bounds those. Longer arrays never came from `parse`, and
    // freeing them would free memory this file does not own.
    assert(file.entries.len <= gguf_header.metadata_count_max);
    assert(file.tensors.len <= gguf_header.tensor_count_max);
    allocator.free(file.tensors);
    allocator.free(file.entries);
    file.entries.len = 0; // A length, not the pointer: a lookup after this loops zero times.
    file.tensors.len = 0;
}

// The layout of the file every test below builds, mirroring the example file of
// `builder.zig`'s own tests: the same three entries and the same two tensors, so these offsets
// are the ones that file already pins. Units: bytes.
const example_data_bytes: u64 = 288 + 68; // blk.weight's 288 plus blk.bias' 68
const example_infos_end: u64 = 24 + 159 + 90; // header, entries, tensor infos: 273
const example_data_start: u64 = 288; // 273 rounded up to 32, the default alignment
const example_file_bytes: u64 = example_data_start + example_data_bytes; // 644
const example_weight_name: u64 = 191; // "blk.weight", just past its length prefix
const example_weight_offset_field: u64 = 225; // blk.weight's offset field, the first tensor's
const example_offset_field: u64 = 265; // blk.bias' offset field, eight bytes wide

/// Test helper: the example file's data section, byte `i` holding `i + 1` truncated to `u8`,
/// exactly as `builder.zig`'s `example_data` writes it.
fn write_pattern(target: []u8) void {
    assert(@as(u64, target.len) == example_data_bytes); // Precondition: exactly the section.
    for (0..example_data_bytes) |index| target[index] = @truncate(index + 1);
    assert(target[0] == 1); // Paired: the pattern starts at 1 ...
    // ... and wraps below 356: truncated to `u8`, the last byte is 100, which is what the bias's
    // final byte is expected to be.
    assert(target[example_data_bytes - 1] == @as(u8, @truncate(example_data_bytes)));
}

/// Test helper: the example file into `buffer` — three entries, two tensor infos, padding to
/// `alignment_default`, then `data`.
fn build_example_file(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 2, 3);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_u32("qwen4exp.block_count", 48);
    try builder.add_string_array("tokenizer.ggml.tokens", &example_tokens);
    try builder.add_tensor("blk.weight", &example_weight_dims, .q4_k, 0);
    try builder.add_tensor("blk.bias", &example_bias_dims, .q8_0, 288);
    assert(builder.position == example_infos_end); // Paired: the byte map the tests patch.
    const bytes: []const u8 = try builder.finish(alignment_default, data);
    assert(@as(u64, bytes.len) == example_file_bytes); // Postcondition: the whole file fits.
    return bytes;
}

const example_tokens = [_][]const u8{ "a", "bb", "ccc" };
const example_weight_dims = [_]u64{ 256, 2 }; // one Q4_K block a row, 2 rows: 288 bytes
const example_bias_dims = [_]u64{64}; // two Q8_0 blocks: 68 bytes

test "the example file parses into arrays of exactly the header's counts" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    try std.testing.expectEqual(@as(u64, 3), @as(u64, file.entries.len)); // the header's count
    try std.testing.expectEqual(@as(u64, 2), @as(u64, file.tensors.len)); // and the other one
    try std.testing.expectEqual(alignment_default, file.alignment); // declared nowhere: default
    try std.testing.expectEqual(example_data_start, file.data_start);

    // Every entry, in file order, with its value in the variant its type id names.
    try std.testing.expectEqualStrings("general.architecture", file.entries[0].key);
    try std.testing.expectEqualStrings("qwen4exp", file.entries[0].value.string);
    try std.testing.expectEqualStrings("qwen4exp.block_count", file.entries[1].key);
    try std.testing.expectEqual(@as(u32, 48), file.entries[1].value.uint32);
    try std.testing.expectEqualStrings("tokenizer.ggml.tokens", file.entries[2].key);
    const tokens: Array = file.entries[2].value.array; // raw elements, prefixes and all
    try std.testing.expectEqual(ValueType.string, tokens.element_type);
    try std.testing.expectEqual(@as(u64, 3), tokens.count);

    // Every tensor info, in file order too.
    try std.testing.expectEqualStrings("blk.weight", file.tensors[0].name);
    try std.testing.expectEqual(TensorType.q4_k, file.tensors[0].tensor_type);
    try std.testing.expectEqual(@as(u64, 0), file.tensors[0].offset);
    try std.testing.expectEqualStrings("blk.bias", file.tensors[1].name);
    try std.testing.expectEqual(TensorType.q8_0, file.tensors[1].tensor_type);
    try std.testing.expectEqual(@as(u64, 288), file.tensors[1].offset);

    // Nothing is copied: the keys and names are views into the caller's bytes.
    const base: u64 = @intFromPtr(bytes.ptr);
    try std.testing.expectEqual(base + 32, @intFromPtr(file.entries[0].key.ptr));
    try std.testing.expectEqual(base + 80, @intFromPtr(file.entries[1].key.ptr));
    try std.testing.expectEqual(base, @intFromPtr(file.bytes.ptr)); // `File` borrows, never owns.
}

// The fixture whose header counts disagree the **other** way: one `u32` entry "n" and three Q8_0
// tensors of 32 elements each. Every other file built here declares at least as many entries as
// tensors, so only this one pins that each array is sized by its own count. Units: bytes.
const many_entry_bytes: u64 = 8 + 1 + 4 + 4; // prefix, "n", type id, u32 value: 17
const many_info_bytes: u64 = 8 + 2 + 4 + 8 + 4 + 8; // prefix, "t0", 1 dim, type, offset: 34
const many_infos_end: u64 = 24 + many_entry_bytes + 3 * many_info_bytes; // 143
const many_data_bytes: u64 = 64 + 34; // the last tensor ends on the file's last byte: 98
const many_names = [_][]const u8{ "t0", "t1", "t2" };
const many_offsets = [_]u64{ 0, 32, 64 }; // three multiples of alignment_default
const many_dims = [_]u64{32}; // one Q8_0 block: 32 elements, 34 bytes

test "the two arrays are sized by their own header counts, whichever count is larger" {
    comptime {
        assert(many_infos_end % 32 == 15); // 17 bytes of padding, so the data starts at 160
        assert(many_offsets[2] + 34 == many_data_bytes); // last tensor, last byte of the file
        assert(many_names.len == many_offsets.len); // one name and one offset per tensor
    }
    var data: [many_data_bytes]u8 = undefined;
    for (0..many_data_bytes) |index| data[index] = @truncate(index + 1);
    var buffer: [many_infos_end + 32 + many_data_bytes]u8 = @splat(0xa5);

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(&buffer, 3, 1);
    try builder.add_u32("n", 7); // 1 entry, 3 tensors: the smaller count is the metadata one
    for (many_names, many_offsets) |name, offset| {
        try builder.add_tensor(name, &many_dims, .q8_0, offset);
    }
    assert(builder.position == many_infos_end); // Paired: the byte map derived above
    const bytes: []const u8 = try builder.finish(alignment_default, &data);

    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    // Each array holds its own header count: sized by the smaller of the two counts, the tensor
    // array here would be one long and two infos would never be read.
    try std.testing.expectEqual(@as(u64, 1), @as(u64, file.entries.len));
    try std.testing.expectEqual(@as(u64, 3), @as(u64, file.tensors.len));
    try std.testing.expectEqualStrings("n", file.entries[0].key);
    try std.testing.expectEqual(@as(u32, 7), file.entries[0].value.uint32);

    // The data start, by the residue rule rather than by `data_start`.
    const remainder: u64 = many_infos_end % @as(u64, alignment_default);
    const padding: u64 = if (remainder == 0) 0 else @as(u64, alignment_default) - remainder;
    try std.testing.expectEqual(many_infos_end + padding, file.data_start);

    // Three tensors, three disjoint byte ranges, each exactly what the builder wrote there.
    const base: u64 = @intFromPtr(bytes.ptr);
    for (many_names, many_offsets) |name, offset| {
        const info: TensorInfo = find_tensor(&file, name) orelse
            return error.TestUnexpectedResult; // this file holds one tensor under each name
        try std.testing.expectEqual(offset, info.offset);
        try std.testing.expectEqual(@as(u64, 34), try gguf_tensor_info.byte_count(&info));
        const written: []const u8 = try tensor_data(&file, &info);
        try std.testing.expectEqual(@as(u64, 34), @as(u64, written.len));
        try std.testing.expectEqualSlices(u8, data[offset .. offset + 34], written);
        try std.testing.expectEqual(base + file.data_start + offset, @intFromPtr(written.ptr));
    }
    // The third tensor's last byte is the file's last byte: the bound is past the end, not at it.
    try std.testing.expectEqual(@as(u8, 98), bytes[bytes.len - 1]); // data[97] = 98
}

test "find_metadata finds every key by exact name and null for every near miss" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    const architecture: Value = find_metadata(&file, "general.architecture") orelse
        return error.TestUnexpectedResult; // the example file has this key
    try std.testing.expectEqualStrings("qwen4exp", architecture.string);
    const count: Value = find_metadata(&file, "qwen4exp.block_count") orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 48), count.uint32);
    const tokens: Value = find_metadata(&file, "tokenizer.ggml.tokens") orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 30), @as(u64, tokens.array.bytes.len)); // raw elements

    // Near misses: one letter off, wrong case, a prefix, a trailing space, and a name that
    // belongs to a tensor rather than to an entry. None of them is in the file.
    for ([_][]const u8{
        "",
        "general",
        "general.architectures",
        "General.architecture",
        "tokenizer.ggml.token",
        "qwen4exp.block_count ",
        "blk.weight",
        key_general_alignment, // absent here, and the file still parsed at the default
    }) |key| {
        try std.testing.expectEqual(null, find_metadata(&file, key));
    }
}

test "find_tensor finds every tensor by exact name and null for every near miss" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    const weight: TensorInfo = find_tensor(&file, "blk.weight") orelse
        return error.TestUnexpectedResult; // the example file has this tensor
    try std.testing.expectEqualStrings("blk.weight", weight.name);
    try std.testing.expectEqual(TensorType.q4_k, weight.tensor_type);
    try std.testing.expectEqual(@as(u64, 0), weight.offset);
    try std.testing.expectEqual(@as(u64, 256), weight.dimensions[0]); // the row dimension
    const bias: TensorInfo = find_tensor(&file, "blk.bias") orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(TensorType.q8_0, bias.tensor_type);
    try std.testing.expectEqual(@as(u64, 288), bias.offset);
    try std.testing.expectEqual(@as(u64, 64), bias.dimensions[0]);

    // The returned copy's name is still a view into `bytes`, at the offset the file puts it at.
    const base: u64 = @intFromPtr(bytes.ptr);
    try std.testing.expectEqual(base + example_weight_name, @intFromPtr(weight.name.ptr));

    for ([_][]const u8{
        "",
        "blk",
        "blk.weightx",
        "blk.bia",
        "BLK.WEIGHT", // wrong case
        "general.architecture", // an entry's key, not a tensor's name
    }) |name| {
        try std.testing.expectEqual(null, find_tensor(&file, name));
    }
}

test "tensor_data returns exactly the bytes the builder wrote" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    const weight: TensorInfo = find_tensor(&file, "blk.weight") orelse
        return error.TestUnexpectedResult;
    const bias: TensorInfo = find_tensor(&file, "blk.bias") orelse
        return error.TestUnexpectedResult;
    const weight_bytes: []const u8 = try tensor_data(&file, &weight);
    const bias_bytes: []const u8 = try tensor_data(&file, &bias);

    // The weight's 288 bytes and the 68 after them, byte for byte as the builder wrote them.
    try std.testing.expectEqualSlices(u8, data[0..288], weight_bytes);
    try std.testing.expectEqualSlices(u8, data[288..], bias_bytes);
    try std.testing.expectEqual(@as(u64, 288), @as(u64, weight_bytes.len));
    try std.testing.expectEqual(@as(u64, 68), @as(u64, bias_bytes.len));

    // No copy, and at the offset the data section says: weight at `data_start` + 0, bias 288 on.
    const base: u64 = @intFromPtr(bytes.ptr);
    try std.testing.expectEqual(base + example_data_start, @intFromPtr(weight_bytes.ptr));
    try std.testing.expectEqual(@intFromPtr(weight_bytes.ptr) + 288, @intFromPtr(bias_bytes.ptr));
    try std.testing.expectEqual(@as(u8, 33), bias_bytes[0]); // data[288] = 289 truncated
    try std.testing.expectEqual(@as(u8, 100), bias_bytes[67]); // data[355] = 356 truncated
}

test "tensor_data re-checks a File assembled by hand whose data section is empty or missing" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    const bias: TensorInfo = find_tensor(&file, "blk.bias") orelse
        return error.TestUnexpectedResult; // the fixture holds it: 68 bytes at offset 288

    // Capacity zero: the bytes stop exactly where the data section begins. A tensor of zero
    // elements at offset 0 is inside that section, with `offset == capacity == 0`, which is the
    // one place `>` and `>=` on those two guards answer differently: `>=` refuses it.
    var empty: File = file; // assembled by hand, exactly as the file's doc comment allows
    empty.bytes = bytes[0..example_data_start]; // every header and no data section at all
    const zero: TensorInfo = .{
        .name = "zero",
        .dimensions = .{ 0, 1, 1, 1 },
        .dimension_count = 1,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectEqual(@as(u64, 288), empty.bytes.len); // the fixture's map
    try std.testing.expectEqual(@as(u64, 0), try gguf_tensor_info.byte_count(&zero));
    const slice: []const u8 = try tensor_data(&empty, &zero); // on the boundary: accepted
    try std.testing.expectEqual(@as(u64, 0), slice.len); // and it holds no bytes

    // One header byte gone: `data_start` (288) now points past the end (287), so `capacity`
    // would be `length - data_start`, a negative `u64`, if the guard that refuses this were not
    // there. The answer is the out-of-bounds error, and it comes before any subtraction.
    var broken: File = file;
    broken.bytes = bytes[0 .. example_data_start - 1]; // one byte short of the padding
    try std.testing.expectError(error.TensorOutOfBounds, tensor_data(&broken, &bias));
}

// The one-entry, one-tensor file the alignment tests build: `general.alignment` as a `u32` entry
// (8 + 17 + 4 + 4 = 33 bytes, so its value sits at 53) and one tensor "t" of 256 IQ4_NL elements
// (8 + 1 + 4 + 8 + 4 + 8 = 33 bytes). Units: bytes.
const aligned_infos_end: u64 = 24 + 33 + 33; // 90, where the tensor infos stop
const aligned_value_field: u64 = 53; // the alignment entry's value, four bytes wide
const aligned_tensor_bytes: u64 = 8 * 18; // 256 IQ4_NL elements: eight blocks of 18 bytes
const aligned_dims = [_]u64{256}; // the one tensor's dimensions, for every alignment test

/// Test helper: that file, declaring `declared` as its alignment, with the tensor at data-section
/// offset `offset`, padded to `declared` and followed by `data`. Offset 0 is aligned for every
/// alignment, so a test that only disagrees about the alignment never trips the misalignment
/// guard and always reports the alignment itself.
fn aligned_file(
    buffer: []u8,
    declared: u32,
    offset: u64,
    data: []const u8,
) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) >= offset + aligned_tensor_bytes); // Precondition: the tensor fits
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 1);
    try builder.add_u32(key_general_alignment, declared);
    try builder.add_tensor("t", &aligned_dims, .iq4_nl, offset);
    assert(builder.position == aligned_infos_end); // Paired: the offset the patched field is at.
    const bytes: []const u8 = try builder.finish(declared, data);
    assert(@as(u64, bytes.len) >= aligned_infos_end + @as(u64, data.len)); // padding, then data
    return bytes;
}

test "a file cut at any length is Truncated before the infos, TensorOutOfBounds after" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);

    // Every length below the file's own. Up to the end of the last tensor info some field is
    // simply not there, so the cursor's own error is what a reader sees; from that point on every
    // header is intact and what is missing is tensor bytes.
    for (0..example_file_bytes) |length| {
        const attempt = parse(std.testing.allocator, bytes[0..length]);
        if (length < example_infos_end) {
            try std.testing.expectError(error.Truncated, attempt); // a field is missing
        } else {
            // 273..287 cuts the padding, so the data section never starts at all; 288..643 cuts
            // tensor bytes. Both are TensorOutOfBounds, and neither is Truncated.
            try std.testing.expectError(error.TensorOutOfBounds, attempt);
        }
    }

    // The boundary is past the end, not at it: only the whole file parses, and its data section
    // is the whole 356 bytes.
    var whole: File = try parse(std.testing.allocator, bytes);
    defer deinit(&whole, std.testing.allocator);
    try std.testing.expectEqual(example_data_start, whole.data_start);
    const data_len: u64 = @as(u64, bytes.len) - example_data_start;
    try std.testing.expectEqual(example_data_bytes, data_len);
}

test "a tensor offset past the data section is TensorOutOfBounds, before any subtraction" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);

    // blk.bias' offset field, rewritten. 1_048_576 is a multiple of 32, so the parse's own
    // misalignment guard still accepts the info and only the data bound can refuse it; and it is
    // alone far past the 356 bytes this file has of data. The bound has to be put on the offset
    // before the offset is subtracted, or the comparison underflows and this crashes.
    const far_offset: u64 = 1_048_576;
    assert(far_offset % @as(u64, alignment_default) == 0); // aligned: not MisalignedTensor
    assert(far_offset > example_data_bytes); // alone over the whole data section
    const field: *[8]u8 = buffer[example_offset_field .. example_offset_field + 8];
    std.mem.writeInt(u64, field, far_offset, .little);
    assert(field[0] == 0); // Paired: the patch landed at the start ...
    assert(field[7] == 0); // ... and at the end of the eight-byte field.
    assert(field[2] == 16); // 1_048_576 is 0x100000: written little-endian, the 16 is the third.

    try std.testing.expectError(error.TensorOutOfBounds, parse(std.testing.allocator, bytes));

    // The same file with the **first** tensor's offset patched instead, at 225..233: every tensor
    // is checked, not just the ones whose info happens to be last in the array.
    var other: [example_file_bytes]u8 = @splat(0xa5);
    const first_bytes: []const u8 = try build_example_file(&other, &data);
    const head: u64 = example_weight_offset_field; // 225, the first info's last field
    const first_field: *[8]u8 = other[head .. head + 8];
    std.mem.writeInt(u64, first_field, far_offset, .little);
    assert(first_field[2] == 16); // Paired: this patch landed too.
    const cut_first = parse(std.testing.allocator, first_bytes);
    try std.testing.expectError(error.TensorOutOfBounds, cut_first);
}

test "general.alignment = 64 moves the data section and re-governs the offsets" {
    comptime {
        assert(aligned_infos_end % 64 == 26); // 38 bytes of padding, so the start is 128
    }
    var data: [aligned_tensor_bytes]u8 = undefined;
    for (0..aligned_tensor_bytes) |index| data[index] = @truncate(index + 7);
    var buffer: [aligned_infos_end + 64 + aligned_tensor_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try aligned_file(&buffer, 64, 0, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);

    try std.testing.expectEqual(@as(u32, 64), file.alignment); // the declared value, not 32
    try std.testing.expectEqual(@as(u64, 128), file.data_start); // 90 rounded up to 64, not to 32
    const tensor: TensorInfo = find_tensor(&file, "t") orelse
        return error.TestUnexpectedResult; // this file has one tensor, named "t"
    try std.testing.expectEqual(aligned_tensor_bytes, try gguf_tensor_info.byte_count(&tensor));
    const written: []const u8 = try tensor_data(&file, &tensor);
    try std.testing.expectEqualSlices(u8, &data, written);

    // The declared alignment governs the infos, not the default 32: an offset of 32 is aligned
    // for 32 and refused for 64, which is only true if the declared value reached `parse`.
    var wide: [32 + aligned_tensor_bytes]u8 = undefined;
    for (0..wide.len) |index| wide[index] = @truncate(index + 7);
    var strict: [aligned_infos_end + 64 + wide.len]u8 = @splat(0xa5);
    const cut: []const u8 = try aligned_file(&strict, 64, 32, &wide);
    try std.testing.expectError(error.MisalignedTensor, parse(std.testing.allocator, cut));
}

test "every power-of-two alignment up to alignment_max parses at its own data start" {
    var data: [aligned_tensor_bytes]u8 = undefined;
    for (0..aligned_tensor_bytes) |index| data[index] = @truncate(index + 7);
    comptime {
        // Diagnostic: the loop below would also fail on a bad ceiling, because `read_alignment`
        // refuses what is not a power of two or is over the ceiling. What pins the ceiling's own
        // value is the refused literals in the negative-space test; an assert here of the ceiling
        // against its own literal would restate that definition and could never fire. Being a
        // power of two is what makes every alignment the loop walks an accepted one.
        assert(std.math.isPowerOfTwo(alignment_max));
    }
    var buffer: [aligned_infos_end + alignment_max + aligned_tensor_bytes]u8 = @splat(0xa5);
    for ([_]u32{ 1, 2, 4, 32, 64, 128, 256, 512, 1_024, 2_048, alignment_max }) |declared| {
        const bytes: []const u8 = try aligned_file(&buffer, declared, 0, &data);
        var file: File = try parse(std.testing.allocator, bytes);
        defer deinit(&file, std.testing.allocator);

        // The expected start, derived by the residue rule rather than by `data_start`, so padding
        // to the *next* multiple when already on one would be caught (alignments 1, 2 and 4 are
        // exactly the cases that are already on a multiple of the alignment).
        const remainder: u64 = aligned_infos_end % @as(u64, declared);
        const padding: u64 = if (remainder == 0) 0 else @as(u64, declared) - remainder;
        try std.testing.expectEqual(declared, file.alignment);
        try std.testing.expectEqual(aligned_infos_end + padding, file.data_start);
        const tensor: TensorInfo = find_tensor(&file, "t") orelse
            return error.TestUnexpectedResult;
        const written: []const u8 = try tensor_data(&file, &tensor);
        try std.testing.expectEqualSlices(u8, &data, written);
    }
}

test "a declared alignment that is zero, odd, or over alignment_max is InvalidAlignment" {
    var data: [aligned_tensor_bytes]u8 = undefined;
    for (0..aligned_tensor_bytes) |index| data[index] = @truncate(index + 7);
    // Zero would divide an offset by nothing; 3, 6 and 48 are even but not powers of two; 4095 is
    // the largest odd value under the ceiling and 4097 the smallest over it; maxInt(u32) is the
    // shape of a corrupted field.
    for ([_]u32{ 0, 3, 6, 48, 4_095, 4_097, 8_192, 65_536, std.math.maxInt(u32) }) |bad| {
        assert(bad == 0 or bad > alignment_max or !std.math.isPowerOfTwo(bad)); // negative space
        var buffer: [aligned_infos_end + aligned_tensor_bytes]u8 = @splat(0xa5); // 90 + 144 = 234
        const bytes: []const u8 = try aligned_file(&buffer, 1, 0, &data);
        const field: *[4]u8 = buffer[aligned_value_field .. aligned_value_field + 4];
        std.mem.writeInt(u32, field, bad, .little);
        assert(field[0] == @as(u8, @truncate(bad))); // Paired: the patch landed.
        // The tensor's offset is 0, aligned for every one of these values, so only the alignment
        // rule can refuse this file, whatever the tensor info says.
        try std.testing.expectError(error.InvalidAlignment, parse(std.testing.allocator, bytes));
    }
}

test "the alignment entry is refused before the first tensor info is parsed" {
    const offset: u64 = 16; // aligned for 1 and for 16, misaligned for 3, 6, 32 and 4095
    var data: [offset + aligned_tensor_bytes]u8 = undefined;
    for (0..data.len) |index| data[index] = @truncate(index + 7);
    var buffer: [aligned_infos_end + offset + aligned_tensor_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try aligned_file(&buffer, 1, offset, &data);

    // The file as built parses, because the alignment it declares divides the offset it holds.
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 1), file.alignment);
    try std.testing.expectEqual(offset, file.tensors[0].offset);

    // The same file with a refused alignment: the answer is InvalidAlignment and never
    // MisalignedTensor, which is what an implementation that parsed the infos first, with the
    // default alignment in hand, would report for this offset. A zero alignment would divide the
    // offset by zero in that order, and panic here instead of returning.
    for ([_]u32{ 0, 3, 6, 4_095 }) |bad| {
        const field: *[4]u8 = buffer[aligned_value_field .. aligned_value_field + 4];
        std.mem.writeInt(u32, field, bad, .little);
        assert(field[0] == @as(u8, @truncate(bad))); // Paired: the patch landed.
        try std.testing.expectError(error.InvalidAlignment, parse(std.testing.allocator, bytes));
    }

    // An alignment that is accepted does reach the infos: 32 refuses this very offset.
    std.mem.writeInt(u32, buffer[aligned_value_field .. aligned_value_field + 4], 32, .little);
    try std.testing.expectError(error.MisalignedTensor, parse(std.testing.allocator, bytes));
}

test "a general.alignment entry of the wrong type is InvalidAlignment, whatever its value" {
    var data: [aligned_tensor_bytes]u8 = undefined;
    for (0..aligned_tensor_bytes) |index| data[index] = @truncate(index + 7);
    var buffer: [aligned_infos_end + 64 + aligned_tensor_bytes]u8 = @splat(0xa5);

    // A `string` entry under that key, whose text is a legal alignment. There is no number here
    // to fall back to, and no default to apply: the entry's type is the corruption.
    var strings: gguf_builder.Builder = try gguf_builder.Builder.init(&buffer, 1, 1);
    try strings.add_string(key_general_alignment, "64");
    try strings.add_tensor("t", &aligned_dims, .iq4_nl, 0);
    const string_file: []const u8 = try strings.finish(1, &data);
    const refused_string = parse(std.testing.allocator, string_file);
    try std.testing.expectError(error.InvalidAlignment, refused_string);

    // A `string array` under the same key: refused for its type before its count is walked, and
    // the tensor info that follows it is never reached either way.
    var arrays: gguf_builder.Builder = try gguf_builder.Builder.init(&buffer, 1, 1);
    try arrays.add_string_array(key_general_alignment, &example_tokens);
    try arrays.add_tensor("t", &aligned_dims, .iq4_nl, 0);
    const array_file: []const u8 = try arrays.finish(1, &data);
    const refused_array = parse(std.testing.allocator, array_file);
    try std.testing.expectError(error.InvalidAlignment, refused_array);
}

test "duplicate keys: the first entry wins, for lookups and for the alignment" {
    // Two `general.alignment` entries (64 then 32), two "d" entries (1 then 2), and two tensors
    // both named "t". Both 64 and 32 round the infos' end to the same data start, which is why
    // the alignment itself, and not `data_start`, is what shows which entry won.
    const dup_data_start: u64 = 192; // the infos' end (190) rounded up: the same for 64 and 32
    const second_offset: u64 = dup_data_start; // its bytes run exactly to the end of the file
    const dup_infos_end: u64 = 24 + 33 + 33 + 17 + 17 + 33 + 33; // header, 4 entries, 2 infos
    comptime {
        assert(dup_infos_end == 190); // the infos end here, so the data starts past 190
        assert(dup_infos_end % 64 == 62); // 2 bytes of padding for the winner's alignment
        assert(dup_infos_end % 32 == 30); // and 2 for the loser's, so `data_start` proves nothing
    }
    var data: [second_offset + aligned_tensor_bytes]u8 = undefined;
    for (0..data.len) |index| data[index] = @truncate(index + 7);
    var buffer: [dup_data_start + data.len]u8 = @splat(0xa5);
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(&buffer, 2, 4);
    try builder.add_u32(key_general_alignment, 64);
    try builder.add_u32(key_general_alignment, 32);
    try builder.add_u32("d", 1);
    try builder.add_u32("d", 2);
    try builder.add_tensor("t", &aligned_dims, .iq4_nl, 0);
    try builder.add_tensor("t", &aligned_dims, .iq4_nl, second_offset);
    const bytes: []const u8 = try builder.finish(64, &data);

    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 4), @as(u64, file.entries.len)); // both copies kept
    try std.testing.expectEqual(@as(u64, 2), @as(u64, file.tensors.len));
    try std.testing.expectEqual(@as(u32, 64), file.alignment); // the first entry's value
    try std.testing.expectEqual(dup_data_start, file.data_start);

    const first: Value = find_metadata(&file, "d") orelse
        return error.TestUnexpectedResult; // the key is in the file twice
    try std.testing.expectEqual(@as(u32, 1), first.uint32); // not 2
    const alignment: Value = find_metadata(&file, key_general_alignment) orelse
        return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 64), alignment.uint32); // not 32
    const t: TensorInfo = find_tensor(&file, "t") orelse
        return error.TestUnexpectedResult; // the name is in the file twice
    try std.testing.expectEqual(@as(u64, 0), t.offset); // not second_offset

    const first_bytes: []const u8 = try tensor_data(&file, &t);
    try std.testing.expectEqualSlices(u8, data[0..aligned_tensor_bytes], first_bytes);
    const later: TensorInfo = file.tensors[1]; // both copies stay in the array
    try std.testing.expectEqual(second_offset, later.offset);
    const later_bytes: []const u8 = try tensor_data(&file, &later);
    try std.testing.expectEqualSlices(u8, data[second_offset..], later_bytes);
}

test "tensor_data re-checks the bounds of a hand-built info" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    var file: File = try parse(std.testing.allocator, bytes);
    defer deinit(&file, std.testing.allocator);
    const bias: TensorInfo = find_tensor(&file, "blk.bias") orelse
        return error.TestUnexpectedResult;
    const capacity: u64 = example_data_bytes - 288; // what is left after the bias' offset

    // `File` is a plain struct and `find_tensor` copies, so a caller can hold an info this parse
    // never checked. An offset 1 MiB into a 356-byte data section is still 32-aligned, so the
    // parse's own misalignment rule would have accepted it and only this bound refuses it.
    var far: TensorInfo = bias;
    far.offset = 1_048_576;
    assert(far.offset % @as(u64, file.alignment) == 0); // aligned: the bound is the only reason
    assert(far.offset > capacity); // past the end on its own, before any size is considered
    try std.testing.expectError(error.TensorOutOfBounds, tensor_data(&file, &far));

    // The same info with the size grown instead: 2048 Q8_0 elements are 2176 bytes, and 288 of
    // the 356 data bytes are already behind the bias' own offset.
    var big: TensorInfo = bias;
    big.dimensions[0] = 2_048;
    big.dimension_count = 1;
    assert(2_048 * 34 > capacity); // 64 blocks of 34 bytes, alone over what is left
    try std.testing.expectError(error.TensorOutOfBounds, tensor_data(&file, &big));

    // A third clone, grown past what this offset has left of it but **not** past the buffer: 96
    // Q8_0 elements are three blocks, 102 bytes, over the 68 bytes after the bias' offset and
    // well inside the 356 the data section holds. A bound measured from the buffer's length
    // instead of from what is left after `data_start` accepts this one and then slices past the
    // end, so only a case of this shape pins where the capacity is counted from.
    var fits_buffer: TensorInfo = bias;
    fits_buffer.dimensions[0] = 96;
    fits_buffer.dimension_count = 1;
    const fits_size: u64 = try gguf_tensor_info.byte_count(&fits_buffer);
    assert(fits_size == 102); // three whole Q8_0 blocks of 34 bytes
    assert(fits_size > capacity); // does not fit what is left after this offset ...
    assert(fits_size <= example_data_bytes); // ... but does fit the section as a whole
    try std.testing.expectError(error.TensorOutOfBounds, tensor_data(&file, &fits_buffer));

    // The info this parse did produce is unaffected by the two clones beside it.
    const written: []const u8 = try tensor_data(&file, &bias);
    try std.testing.expectEqualSlices(u8, data[288..], written);
    try std.testing.expectEqual(@as(u64, 68), @as(u64, written.len));
}

test "deinit frees both arrays and makes every lookup find nothing" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    // `std.testing.allocator` is the memory check here: it fails the test if either array is
    // still allocated, and aborts on a double free.
    var file: File = try parse(std.testing.allocator, bytes);
    try std.testing.expect(find_metadata(&file, "general.architecture") != null);
    try std.testing.expect(find_tensor(&file, "blk.bias") != null);

    deinit(&file, std.testing.allocator);

    // Every key and name the same lookups found a moment ago is now absent, because the arrays
    // are zero long rather than because the entries changed.
    try std.testing.expectEqual(@as(u64, 0), @as(u64, file.entries.len));
    try std.testing.expectEqual(@as(u64, 0), @as(u64, file.tensors.len));
    try std.testing.expectEqual(null, find_metadata(&file, "general.architecture"));
    try std.testing.expectEqual(null, find_metadata(&file, "qwen4exp.block_count"));
    try std.testing.expectEqual(null, find_tensor(&file, "blk.bias"));
    try std.testing.expectEqual(null, find_tensor(&file, "blk.weight"));
}

/// Test helper: `parse` with the allocator its caller hands it, so each of its two array
/// allocations can be failed in turn. The arrays of a parse that succeeded are released here by
/// `deinit`; those of a parse that failed are released by the parse itself, on the way out.
fn parse_with_allocator(allocator: std.mem.Allocator, bytes: []const u8) Error!void {
    var file: File = try parse(allocator, bytes);
    deinit(&file, allocator);
}

test "each array allocation failing is OutOfMemory and frees what the parse already holds" {
    // The example file: 3 entries and 2 tensors, both counts non-zero. Allocation 0 is the
    // metadata array and allocation 1 the tensor array's, so at the second failure the entries
    // array is already allocated and already holds three parsed entries; the `errdefer` beside it
    // is the only thing that releases them, and a parse without it returns OutOfMemory holding
    // 3 entries' worth of bytes that no one can free.
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    write_pattern(&data);
    const bytes: []const u8 = try build_example_file(&buffer, &data);
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        parse_with_allocator,
        .{bytes},
    );
}
