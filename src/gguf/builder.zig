//! A GGUF **writer**: it builds a complete small GGUF file inside a caller-provided buffer, with
//! no allocation, so the parsers of this directory can be round-tripped against bytes this
//! repository produced itself rather than against bytes hand-copied from a spec. Tests are its
//! only caller; nothing in the runtime imports it, and the runtime reads files through
//! `file.zig`.
//!
//! `Builder` is the mirror of `cursor.zig`'s `Cursor`, written backwards: the same field widths,
//! the same little-endian byte order, and the same all-or-nothing rule. A write lands whole and
//! moves `position`, or returns `error.BufferFull` and changes nothing at all — which is what
//! makes a buffer "one byte short" fail the same way at every length below the file size.
//!
//! The counts handed to `init` are a promise, and `finish` asserts it was kept; a mismatch is a
//! bug in the calling test rather than an operating error, so it is asserted, never returned. The
//! same goes for the ordering rules (every entry before every tensor info) and the dimension
//! range. Values themselves are never validated here: the parsers do that, and this file refuses
//! only what a parser would refuse outright (`string_length_max`, the two count maxima, the 1..4
//! dimension count), so whatever it builds always parses back.

const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const gguf_header = @import("header.zig");
const gguf_metadata = @import("metadata.zig");
const gguf_tensor_info = @import("tensor_info.zig");
const gguf_tensor_type = @import("tensor_type.zig");

const Cursor = gguf_cursor.Cursor;
const ValueType = gguf_metadata.ValueType;
const TensorType = gguf_tensor_type.TensorType;

/// The only way a builder call fails: the caller's buffer ran out.
pub const Error = error{BufferFull};

/// Bytes of zero padding copied at a time. Units: bytes.
const zeros_chunk_bytes: u64 = 32;

comptime {
    // The four fields `init` writes (u32, u32, u64, u64) are exactly the header `header.parse`
    // reads: this file's field widths against that file's size.
    const fields: u64 = @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64) + @sizeOf(u64);
    assert(fields == gguf_header.header_size_bytes);
    // `put_zeros` advances by a whole chunk each round, so an empty chunk would spin forever.
    assert(zeros_chunk_bytes > 0);
}

/// A GGUF file under construction inside the caller's buffer. There is no `deinit` and no
/// allocation: the buffer belongs to the caller, and `finish` returns the prefix of it the file
/// actually occupies.
pub const Builder = struct {
    buffer: []u8,
    position: u64,
    tensor_count: u64,
    metadata_count: u64,
    tensors_written: u64,
    metadata_written: u64,

    /// The one place that touches the buffer. `bytes` is copied whole at `position`, or nothing
    /// happens at all: the fit is checked before the memcpy, and the comparison is between the
    /// bytes left and the bytes asked for, never `position + len`, so no addition here overflows.
    fn put(self: *Builder, bytes: []const u8) Error!void {
        const length: u64 = @intCast(self.buffer.len);
        assert(self.position <= length); // The invariant, before the check.
        const left: u64 = length - self.position;
        if (@as(u64, bytes.len) > left) return error.BufferFull; // Nothing copied yet to undo.
        const end: u64 = self.position + @as(u64, bytes.len);
        @memcpy(self.buffer[self.position..end], bytes);
        self.position = end;
        assert(self.position <= length); // The invariant, after moving. Paired with the check.
    }

    /// One little-endian integer of width `T`. The mirror of `Cursor.read_int`.
    fn put_int(self: *Builder, comptime T: type, value: T) Error!void {
        comptime {
            assert(@typeInfo(T) == .int); // Sized integers only; nothing else is written here.
        }
        var raw: [@sizeOf(T)]u8 = undefined; // `writeInt` wants a fixed array, not a slice.
        std.mem.writeInt(T, &raw, value, .little);
        // The layout itself: the value's low byte is the first byte in the file. This is what
        // aborts, with a clear message, if the byte order is ever flipped.
        assert(raw[0] == @as(u8, @truncate(value)));
        try self.put(&raw);
    }

    /// One GGUF string: a `u64` length, then the bytes. The mirror of `Cursor.read_string`.
    fn put_string(self: *Builder, value: []const u8) Error!void {
        // The writer refuses what the reader refuses, so no built file ever fails on a length the
        // cursor would reject. Paired with the two writes below: prefix first, then the payload.
        assert(@as(u64, value.len) <= gguf_cursor.string_length_max);
        try self.put_int(u64, @intCast(value.len));
        try self.put(value);
    }

    /// An entry's key and type id: the head shared by the three metadata adders, and where the
    /// two layout orderings are enforced. Those asserts are programmer errors (a test that asks
    /// for an impossible file), so they abort rather than return.
    fn put_entry_head(self: *Builder, key: []const u8, value_type: ValueType) Error!void {
        assert(self.tensors_written == 0); // No entry may follow a tensor info.
        assert(self.metadata_written < self.metadata_count); // The header's count bounds entries.
        try self.put_string(key);
        try self.put_int(u32, @backingInt(value_type));
        self.metadata_written += 1;
    }

    /// A builder for a file declaring these counts, writing the 24-byte header at `buffer[0]`.
    /// A builder only builds files this repository's own parsers accept, which is why the two
    /// counts go through the header's own maxima.
    pub fn init(buffer: []u8, tensor_count: u64, metadata_count: u64) Error!Builder {
        assert(tensor_count <= gguf_header.tensor_count_max); // Precondition: a buildable count.
        assert(metadata_count <= gguf_header.metadata_count_max); // Paired: the other count.

        var self: Builder = .{
            .buffer = buffer,
            .position = 0,
            .tensor_count = tensor_count,
            .metadata_count = metadata_count,
            .tensors_written = 0,
            .metadata_written = 0,
        };
        try self.put_int(u32, gguf_header.magic_gguf);
        try self.put_int(u32, gguf_header.version_supported);
        try self.put_int(u64, tensor_count);
        try self.put_int(u64, metadata_count);
        // Postcondition: four fields of 4, 4, 8 and 8 bytes and nothing else, so a reader lands
        // exactly on the first metadata entry. The shape `header.parse` asserts for itself.
        assert(self.position == gguf_header.header_size_bytes);
        return self;
    }

    /// A metadata entry whose value is a `u32`.
    pub fn add_u32(self: *Builder, key: []const u8, value: u32) Error!void {
        try self.put_entry_head(key, .uint32);
        try self.put_int(u32, value);
    }

    /// A metadata entry whose value is a string.
    pub fn add_string(self: *Builder, key: []const u8, value: []const u8) Error!void {
        try self.put_entry_head(key, .string);
        try self.put_string(value);
    }

    /// A metadata entry whose value is one of the eight GGUF integer types. `T` picks the type
    /// id; the bytes go out as the **unsigned type of the same width**, because `put_int` asserts
    /// on `@truncate` and Zig 0.17 rejects a signed operand there. Bits identical either way.
    pub fn add_int(self: *Builder, key: []const u8, comptime T: type, value: T) Error!void {
        const field: struct { value_type: ValueType, bits: type } = switch (T) {
            u8 => .{ .value_type = .uint8, .bits = u8 },
            i8 => .{ .value_type = .int8, .bits = u8 },
            u16 => .{ .value_type = .uint16, .bits = u16 },
            i16 => .{ .value_type = .int16, .bits = u16 },
            u32 => .{ .value_type = .uint32, .bits = u32 },
            i32 => .{ .value_type = .int32, .bits = u32 },
            u64 => .{ .value_type = .uint64, .bits = u64 },
            i64 => .{ .value_type = .int64, .bits = u64 },
            else => @compileError("add_int writes GGUF integers, not " ++ @typeName(T)),
        };
        // Both facts are properties of the type `T` picked the switch above, so the compiler
        // settles them: `@bitCast` below takes only equal-width operands, and no value can bring a
        // width the type id does not name.
        comptime {
            assert(@sizeOf(field.bits) == @sizeOf(T)); // Same width: the bitcast keeps the bits.
            assert(@typeInfo(field.bits).int.signedness == .unsigned); // What `put_int` truncates.
        }
        try self.put_entry_head(key, field.value_type);
        try self.put_int(field.bits, @bitCast(value)); // Signedness only; the bits are the value.
    }

    /// A metadata entry whose value is a bool: one byte, 0 or 1. Any other byte is what
    /// `metadata.parse_value` calls `InvalidBool`, so only these two are written.
    pub fn add_bool(self: *Builder, key: []const u8, value: bool) Error!void {
        try self.put_entry_head(key, .bool);
        try self.put_int(u8, @intFromBool(value)); // exactly 0 or 1, never a wider byte
    }

    /// A metadata entry whose value is a float32: the four bits of `value`, little-endian.
    pub fn add_f32(self: *Builder, key: []const u8, value: f32) Error!void {
        try self.put_entry_head(key, .float32);
        try self.put_int(u32, @bitCast(value)); // bit pattern, so 0.0 and -0.0 stay distinct
    }

    /// A metadata entry whose value is a float64: the eight bits of `value`, little-endian.
    pub fn add_f64(self: *Builder, key: []const u8, value: f64) Error!void {
        try self.put_entry_head(key, .float64);
        try self.put_int(u64, @bitCast(value)); // the same rule, one width up
    }

    /// A metadata entry whose value is an array of fixed-width integers: the entry head, then the
    /// array's own twelve-byte head (element type id, then element count), then every element at
    /// its own width. The mirror of `metadata.zig`'s `parse_array`, which reads that head and then
    /// skips `count * width` bytes without decoding them. `T` picks the type id from the same table
    /// `add_int` uses, and the count written is `elements.len`, so a call cannot state a count its
    /// bytes contradict. As in `add_string_array` below, there is deliberately no `array_count_max`
    /// check: a caller runs out of buffer long before 1 << 24 elements fit.
    pub fn add_int_array(
        self: *Builder,
        key: []const u8,
        comptime T: type,
        elements: []const T,
    ) Error!void {
        const field: struct { value_type: ValueType, bits: type } = switch (T) {
            u8 => .{ .value_type = .uint8, .bits = u8 },
            i8 => .{ .value_type = .int8, .bits = u8 },
            u16 => .{ .value_type = .uint16, .bits = u16 },
            i16 => .{ .value_type = .int16, .bits = u16 },
            u32 => .{ .value_type = .uint32, .bits = u32 },
            i32 => .{ .value_type = .int32, .bits = u32 },
            u64 => .{ .value_type = .uint64, .bits = u64 },
            i64 => .{ .value_type = .int64, .bits = u64 },
            else => @compileError("add_int_array writes integer arrays, not " ++ @typeName(T)),
        };
        // Same width as `add_int`: the bitcast below cannot change the element's size. The switch
        // above picks both types from `T`, so the compiler checks this and no element can bring a
        // width the type id does not name.
        comptime {
            assert(@sizeOf(field.bits) == @sizeOf(T));
        }
        const element_id: u32 = @backingInt(field.value_type);
        try self.put_entry_head(key, .array);
        const head: u64 = self.position; // where the array's own head starts
        try self.put_int(u32, element_id);
        try self.put_int(u64, @intCast(elements.len));
        var element_bytes: u64 = 0;
        for (elements) |element| {
            // signedness only; the bits written are the element's own
            try self.put_int(field.bits, @bitCast(element));
            element_bytes += @sizeOf(T); // each element carries its own width and no prefix
        }
        // Both postconditions sit on bytes just written: the element id's low byte is the head
        // byte, so an id written after the count would land elsewhere, and the cursor sits at
        // twelve bytes past the array's head plus one width per element.
        assert(self.buffer[head] == @as(u8, @truncate(element_id)));
        assert(self.position == head + 12 + element_bytes);
    }

    /// A metadata entry whose value is an array of strings: the entry head, then the array's own
    /// twelve-byte head (element type id, then count), then every element. The array of integers
    /// is `add_int_array` above; this one takes `[]const []const u8` and refuses every other
    /// element type when it is compiled. There is deliberately no `array_count_max` check: a
    /// caller runs out of buffer long before 1 << 24 elements fit.
    pub fn add_string_array(
        self: *Builder,
        key: []const u8,
        values: []const []const u8,
    ) Error!void {
        try self.put_entry_head(key, .array);
        const head: u64 = self.position; // where the array's own head starts
        const element_id: u32 = @backingInt(ValueType.string);
        try self.put_int(u32, element_id);
        try self.put_int(u64, @intCast(values.len));
        var element_bytes: u64 = 0;
        for (values) |value| {
            try self.put_string(value);
            element_bytes += 8 + @as(u64, value.len); // each element carries its own prefix
        }
        // Both postconditions sit on bytes just written: the element id's low byte is the head
        // byte, so an id written after the count would land elsewhere, and the cursor sits at
        // twelve bytes past its head plus the elements that were asked for.
        assert(self.buffer[head] == @as(u8, @truncate(element_id)));
        assert(self.position == head + 12 + element_bytes);
    }

    /// One tensor info: its name, its dimensions in order, its tensor type id and its offset.
    /// Offsets are written **as given**: the caller lays the file out, and padding each tensor to
    /// the alignment is the caller's job, not the writer's.
    pub fn add_tensor(
        self: *Builder,
        name: []const u8,
        dimensions: []const u64,
        tensor_type: TensorType,
        offset: u64,
    ) Error!void {
        // The 1..4 range `tensor_info.parse` refuses outside, so what is built here parses back.
        assert(dimensions.len >= 1);
        assert(dimensions.len <= gguf_tensor_info.dimension_count_max);
        assert(self.metadata_written == self.metadata_count); // Every entry precedes every info.
        const before: u64 = self.position;
        const count: u64 = @intCast(dimensions.len);

        try self.put_string(name);
        try self.put_int(u32, @intCast(count));
        for (dimensions) |dimension| try self.put_int(u64, dimension);
        try self.put_int(u32, @backingInt(tensor_type));
        try self.put_int(u64, offset);
        self.tensors_written += 1;

        // The same size `tensor_info.parse` derives when it reads this info back.
        const info_size: u64 = 8 + @as(u64, name.len) + 4 + count * 8 + 4 + 8;
        assert(self.position == before + info_size);
    }

    /// Pads to `alignment`, appends `data`, and returns the whole file: the prefix of the buffer
    /// it occupies, never the whole buffer. The two count asserts are the caller's promise that
    /// `init` was told the truth; they abort, because a lying caller is a test bug.
    pub fn finish(self: *Builder, alignment: u32, data: []const u8) Error![]const u8 {
        assert(self.metadata_written == self.metadata_count); // Precondition: the promise held.
        assert(self.tensors_written == self.tensor_count); // Paired: for the tensors too.
        const infos_end: u64 = self.position;
        // The reader's own rounding rule, so writer and reader cannot disagree on the boundary.
        // `data_start` asserts `alignment > 0`, which is `finish`'s own precondition.
        const data_start: u64 = gguf_tensor_info.data_start(infos_end, alignment);
        try self.put_zeros(data_start - infos_end); // always fewer than `alignment` bytes
        try self.put(data);
        assert(data_start % @as(u64, alignment) == 0); // Postcondition: a multiple ...
        assert(self.position == data_start + @as(u64, data.len)); // ... and the nearest one.
        return self.buffer[0..self.position];
    }

    /// `count` zero bytes: the padding between the last tensor info and the data section. Written
    /// out rather than skipped, so a built file is the same bytes every run and a test can check
    /// them. Chunked because the zero array on the stack has to stay fixed-size.
    fn put_zeros(self: *Builder, count: u64) Error!void {
        const before: u64 = self.position;
        const zeros: [zeros_chunk_bytes]u8 = @splat(0);
        var done: u64 = 0;
        while (done < count) : (done += zeros_chunk_bytes) {
            const step: u64 = @min(zeros_chunk_bytes, count - done); // the last round is partial
            try self.put(zeros[0..step]);
            assert(self.position == before + done + step); // each chunk lands where it should
        }
        assert(self.position == before + count); // Postcondition: padding, never more.
    }
};

const example_tensor_count: u64 = 2; // the example file's header counts
const example_metadata_count: u64 = 3;
const example_alignment: u32 = 32; // the default of docs/GGUF.md
const example_tokens = [_][]const u8{ "a", "bb", "ccc" };
const example_weight_dims = [_]u64{ 256, 2 }; // one Q4_K block a row, 2 rows
const example_bias_dims = [_]u64{64}; // two Q8_0 blocks
const example_bias_offset: u64 = 288; // 144 * 2, a multiple of 32
const example_data_bytes: u64 = 288 + 68; // the two tensors' own bytes

/// 24 header + 159 metadata (48 + 36 + 75) + 90 tensor infos (50 + 40)
/// + 15 padding up to 288 + 356 data. Units: bytes.
const example_file_bytes: u64 = 24 + 159 + 90 + 15 + 356; // 644

fn example_data(buffer: []u8) void {
    assert(buffer.len == example_data_bytes); // Precondition: exactly the data section.
    for (0..example_data_bytes) |index| buffer[index] = @truncate(index + 1);
    assert(buffer[0] == 1); // Paired: the pattern starts at 1 ...
    // ... and ends at 356, which is 100 once truncated to u8.
    assert(buffer[example_data_bytes - 1] == @as(u8, @truncate(example_data_bytes)));
}

/// The example file into `buffer`. Every call that does not fit returns error.BufferFull, so
/// this one helper builds both the complete file and every truncated one.
fn build_example(buffer: []u8, alignment: u32, data: []const u8) Error![]const u8 {
    var builder: Builder = try Builder.init(buffer, example_tensor_count, example_metadata_count);
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_u32("qwen4exp.block_count", 48);
    try builder.add_string_array("tokenizer.ggml.tokens", &example_tokens);
    try builder.add_tensor("blk.weight", &example_weight_dims, .q4_k, 0);
    try builder.add_tensor("blk.bias", &example_bias_dims, .q8_0, example_bias_offset);
    return builder.finish(alignment, data);
}

test "the example file round-trips through the header, metadata and tensor info parsers" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5); // padding over it must show up as zero
    var data: [example_data_bytes]u8 = undefined;
    example_data(&data);

    // An exact fit must succeed: the buffer is sized to the built file, not a byte larger.
    const file: []const u8 = try build_example(&buffer, example_alignment, &data);
    try std.testing.expectEqual(example_file_bytes, @as(u64, file.len));

    var cursor: Cursor = .{ .bytes = file, .position = 0 };
    const header = try gguf_header.parse(&cursor);
    try std.testing.expectEqual(gguf_header.version_supported, header.version);
    try std.testing.expectEqual(example_tensor_count, header.tensor_count);
    try std.testing.expectEqual(example_metadata_count, header.metadata_count);
    try std.testing.expectEqual(gguf_header.header_size_bytes, cursor.position);

    const architecture = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("general.architecture", architecture.key);
    try std.testing.expectEqualStrings("qwen4exp", architecture.value.string);

    const block_count = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("qwen4exp.block_count", block_count.key);
    try std.testing.expectEqual(@as(u32, 48), block_count.value.uint32);

    const tokens_entry = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("tokenizer.ggml.tokens", tokens_entry.key);
    const tokens = tokens_entry.value.array;
    try std.testing.expectEqual(ValueType.string, tokens.element_type);
    try std.testing.expectEqual(@as(u64, 3), tokens.count);
    // The elements stay raw, prefixes included: 9 + 10 + 11 bytes.
    try std.testing.expectEqual(@as(u64, 30), tokens.bytes.len);

    var element_cursor: Cursor = .{ .bytes = tokens.bytes, .position = 0 };
    for (example_tokens) |token| {
        try std.testing.expectEqualStrings(token, try element_cursor.read_string());
    }
    // The walk stops at the end of the three elements, which is where the next entry starts.
    try std.testing.expectEqual(@as(u64, 30), element_cursor.position);

    const weight = try gguf_tensor_info.parse(&cursor, example_alignment);
    try std.testing.expectEqualStrings("blk.weight", weight.name);
    try std.testing.expectEqual(@as(u8, 2), weight.dimension_count);
    try std.testing.expectEqual(@as(u64, 256), weight.dimensions[0]);
    try std.testing.expectEqual(@as(u64, 2), weight.dimensions[1]);
    try std.testing.expectEqual(@as(u64, 1), weight.dimensions[2]); // the spare slot's contract
    try std.testing.expectEqual(TensorType.q4_k, weight.tensor_type);
    try std.testing.expectEqual(@as(u64, 0), weight.offset);
    // Two rows of 256 elements: two Q4_K blocks of 144 bytes.
    try std.testing.expectEqual(@as(u64, 288), try gguf_tensor_info.byte_count(&weight));

    const bias = try gguf_tensor_info.parse(&cursor, example_alignment);
    try std.testing.expectEqualStrings("blk.bias", bias.name);
    try std.testing.expectEqual(@as(u8, 1), bias.dimension_count);
    try std.testing.expectEqual(@as(u64, 64), bias.dimensions[0]);
    try std.testing.expectEqual(TensorType.q8_0, bias.tensor_type);
    try std.testing.expectEqual(example_bias_offset, bias.offset);
    try std.testing.expectEqual(@as(u64, 68), try gguf_tensor_info.byte_count(&bias));

    // 24 + 159 + 90: nothing extra sits between the metadata and the tensor infos, or between the
    // tensor infos and the padding.
    try std.testing.expectEqual(@as(u64, 273), cursor.position);

    // The data start, by the residue rule rather than by `data_start`, so padding to the *next*
    // multiple when already on one would be caught.
    const infos_end: u64 = 273;
    const remainder: u64 = infos_end % example_alignment;
    const padding: u64 = if (remainder == 0) 0 else @as(u64, example_alignment) - remainder;
    const expected_start: u64 = infos_end + padding;
    try std.testing.expectEqual(@as(u64, 288), expected_start);
    try std.testing.expectEqual(@as(u64, 0), expected_start % example_alignment);
    // On the returned length: the data section starts at that multiple and fills the rest.
    try std.testing.expectEqual(example_data_bytes, @as(u64, file.len) - expected_start);
    try std.testing.expectEqual(@as(u8, 0), buffer[273]); // the padding was written, not skipped
    try std.testing.expectEqual(@as(u8, 0), buffer[287]); // and it reaches right up to 288
    try std.testing.expectEqualSlices(u8, &data, file[288..]);
    try std.testing.expectEqual(@as(u8, 33), file[288 + example_bias_offset]); // data[288], bias
    try std.testing.expectEqual(@as(u8, 100), file[file.len - 1]); // the file's final byte
}

test "every field is written little-endian at the offsets docs/GGUF.md gives" {
    var buffer: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    example_data(&data);
    const file: []const u8 = try build_example(&buffer, example_alignment, &data);

    // Raw bytes, not decoded values: the layout is what the parsers are built against. Header
    // 0-23, entries at 24, 72, 108, infos at 183, 233, padding 273-287, data from 288.
    try std.testing.expectEqualStrings("GGUF", file[0..4]);
    try std.testing.expectEqual(@as(u8, 3), file[4]); // version 3, low byte first
    try std.testing.expectEqual(@as(u8, 0), file[7]); // the version's high bytes are zero
    try std.testing.expectEqual(@as(u8, 2), file[8]); // tensor_count, low byte at 8
    try std.testing.expectEqual(@as(u8, 0), file[15]);
    try std.testing.expectEqual(@as(u8, 3), file[16]); // metadata_count, low byte at 16

    try std.testing.expectEqual(@as(u8, 20), file[24]); // key length, low byte first
    try std.testing.expectEqual(@as(u8, 'g'), file[32]); // the key follows its eight-byte prefix
    try std.testing.expectEqual(@as(u8, 8), file[52]); // the string type id
    try std.testing.expectEqual(@as(u8, 0), file[55]); // its high bytes are zero
    try std.testing.expectEqual(@as(u8, 8), file[56]); // the value's length
    try std.testing.expectEqual(@as(u8, 'q'), file[64]); // and the value's payload

    try std.testing.expectEqual(@as(u8, 20), file[72]); // entry 1's key length
    try std.testing.expectEqual(@as(u8, 4), file[100]); // the uint32 type id
    try std.testing.expectEqual(@as(u8, 48), file[104]); // the value, low byte at 104
    try std.testing.expectEqual(@as(u8, 0), file[107]);

    try std.testing.expectEqual(@as(u8, 21), file[108]); // entry 2's key length
    try std.testing.expectEqual(@as(u8, 9), file[137]); // the array type id
    try std.testing.expectEqual(@as(u8, 8), file[141]); // the array's element id comes first ...
    try std.testing.expectEqual(@as(u8, 3), file[145]); // ... and its count follows it
    try std.testing.expectEqual(@as(u8, 1), file[153]); // element 0's length
    try std.testing.expectEqual(@as(u8, 'a'), file[161]); // element 0's payload
    try std.testing.expectEqual(@as(u8, 2), file[162]); // element 1's length follows its payload
    try std.testing.expectEqual(@as(u8, 'c'), file[182]); // element 2's last byte

    try std.testing.expectEqual(@as(u8, 10), file[183]); // info 0's name length
    try std.testing.expectEqual(@as(u8, 2), file[201]); // dimension count, as a u32
    try std.testing.expectEqual(@as(u8, 0), file[205]); // the first dimension is 256: a zero low
    try std.testing.expectEqual(@as(u8, 1), file[206]); // byte and a one next to it. Endianness.
    try std.testing.expectEqual(@as(u8, 2), file[213]); // the second dimension, low byte first
    try std.testing.expectEqual(@as(u8, 12), file[221]); // the Q4_K type id
    try std.testing.expectEqual(@as(u8, 8), file[233]); // info 1's name length
    try std.testing.expectEqual(@as(u8, 8), file[261]); // the Q8_0 type id
    try std.testing.expectEqual(@as(u8, 32), file[265]); // offset 288 = 0x120, low byte first
    try std.testing.expectEqual(@as(u8, 1), file[266]);
    try std.testing.expectEqual(@as(u8, 0), file[273]); // the padding is zero at both ends ...
    try std.testing.expectEqual(@as(u8, 0), file[287]); // ... and the data starts at 288
}

test "the data section starts at the nearest multiple of the alignment" {
    const data = [_]u8{ 0xde, 0xad, 0xbe, 0xef };
    for ([_]u32{ 1, 2, 4, 8, 16, 32, 64, 4_096 }) |alignment| {
        var buffer: [4_100]u8 = @splat(0xa5);
        var builder: Builder = try Builder.init(&buffer, 1, 1);
        try builder.add_u32("general.alignment", alignment);
        // Offset 0 is aligned for every alignment, so `tensor_info.parse`'s own misalignment
        // guard never fires and the only alignment question here is the data section's.
        try builder.add_tensor("t", &[_]u64{256}, .q4_k, 0);
        const file: []const u8 = try builder.finish(alignment, &data);

        var cursor: Cursor = .{ .bytes = file, .position = 0 };
        _ = try gguf_header.parse(&cursor);
        const entry = try gguf_metadata.parse_entry(&cursor);
        try std.testing.expectEqual(alignment, entry.value.uint32);
        const info = try gguf_tensor_info.parse(&cursor, alignment);
        try std.testing.expectEqual(@as(u64, 0), info.offset);
        try std.testing.expectEqual(@as(u64, 90), cursor.position); // 24 + 33 + 33, any alignment

        // The expected start, by the residue rule, not by `data_start`. 90 is even, so alignments
        // 1 and 2 exercise *zero* padding; 4_096 exercises 4_006 bytes of it, which
        // is many `zeros_chunk_bytes` rounds.
        const infos_end: u64 = 90;
        const remainder: u64 = infos_end % alignment;
        const padding: u64 = if (remainder == 0) 0 else @as(u64, alignment) - remainder;
        const expected_start: u64 = infos_end + padding;
        try std.testing.expectEqual(@as(u64, 0), expected_start % alignment);
        try std.testing.expectEqual(expected_start + @as(u64, data.len), @as(u64, file.len));
        try std.testing.expectEqual(padding, @as(u64, file.len) - @as(u64, data.len) - infos_end);
        try std.testing.expectEqualSlices(u8, &data, file[expected_start..]);
        // A hole punched by only moving the cursor would leave the fill pattern here.
        if (padding > 0) try std.testing.expectEqual(@as(u8, 0), buffer[infos_end]);
    }
}

test "a buffer one byte shorter than the file is error.BufferFull, at every length below it" {
    var full: [example_file_bytes]u8 = @splat(0xa5);
    var data: [example_data_bytes]u8 = undefined;
    example_data(&data);
    const file: []const u8 = try build_example(&full, example_alignment, &data);
    try std.testing.expectEqual(@as(u64, 644), @as(u64, file.len)); // the exact fit works

    for (0..example_file_bytes) |length| {
        var short: [example_file_bytes]u8 = @splat(0xa5);
        const view: []u8 = short[0..length];
        // Every length is refused: the header, an entry mid-way, an info, the padding, and the
        // last data byte.
        const build = build_example(view, example_alignment, &data);
        try std.testing.expectError(error.BufferFull, build);
        // The byte just past the caller's view still holds the fill pattern: the fit was checked
        // before the copy, so a refused write copied nothing anywhere.
        try std.testing.expectEqual(@as(u8, 0xa5), short[length]);
    }
}

test "a refused write leaves the write cursor exactly where it was" {
    var buffer: [48]u8 = @splat(0xa5);
    var builder: Builder = try Builder.init(&buffer, 0, 1);
    try std.testing.expectEqual(@as(u64, 24), builder.position);

    // Each individual write is whole: the key's head fits (24 + 8 + 3 + 4 = 39) and so does the
    // value's length prefix (39 + 8 = 47), but the 12-byte payload does not (47 + 12 = 59 > 48).
    try std.testing.expectError(error.BufferFull, builder.add_string("key", "0123456789ab"));
    try std.testing.expectEqual(@as(u64, 47), builder.position); // nothing after 47 was consumed
    try std.testing.expectEqual(@as(u8, 0xa5), buffer[47]); // the refused write copied nothing
    try std.testing.expectEqual(@as(u8, 3), buffer[24]); // the writes that did fit are real
    try std.testing.expectEqual(@as(u8, 'k'), buffer[32]);
    try std.testing.expectEqual(@as(u8, 12), buffer[39]); // the string type id follows the key
    // `finish` is deliberately not called: its count asserts would abort the process.
}

test "an empty string array takes twelve bytes and parses back as zero elements" {
    const no_tokens: [0][]const u8 = .{};
    const no_data: [0]u8 = .{};
    var buffer: [64]u8 = @splat(0xa5);
    var builder: Builder = try Builder.init(&buffer, 0, 1);
    try builder.add_string_array("tokens", &no_tokens);
    const file: []const u8 = try builder.finish(1, &no_data);
    try std.testing.expectEqual(@as(u64, 54), @as(u64, file.len)); // 24 + (8+6+4) + 12

    var cursor: Cursor = .{ .bytes = file, .position = 0 };
    _ = try gguf_header.parse(&cursor);
    const entry = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqual(ValueType.string, entry.value.array.element_type);
    try std.testing.expectEqual(@as(u64, 0), entry.value.array.count);
    try std.testing.expectEqual(@as(u64, 0), entry.value.array.bytes.len);
    try std.testing.expectEqual(@as(u64, 54), cursor.position); // the head was still consumed
}

test "add_int_array writes an int32 array the parsers read back with its type and count" {
    var buffer: [512]u8 = undefined;
    var builder: Builder = try Builder.init(&buffer, 0, 1);
    // the real shard's `qwen4exp.rope.dimension_sections`
    const sections = [_]i32{ 11, 11, 10, 0 };
    try builder.add_int_array("qwen4exp.rope.dimension_sections", i32, &sections);
    const file: []const u8 = try builder.finish(example_alignment, &.{});
    var cursor: Cursor = .{ .bytes = file, .position = gguf_header.header_size_bytes };
    const entry = try gguf_metadata.parse_entry(&cursor);
    try std.testing.expectEqualStrings("qwen4exp.rope.dimension_sections", entry.key);
    const array = entry.value.array; // the entry the parser read back
    try std.testing.expectEqual(@as(u64, 4), array.count);
    try std.testing.expectEqual(ValueType.int32, array.element_type);
    try std.testing.expectEqual(@as(u64, 16), array.bytes.len); // four elements at four bytes
    var elements: Cursor = .{ .bytes = array.bytes, .position = 0 };
    for (sections) |section| try std.testing.expectEqual(section, try elements.read_i32());
    // The head is the sixteen bytes between the key and the elements: the entry's own type id,
    // then the array's 4-byte element id and its 8-byte count. The key is 32 bytes, so the
    // entry's type id sits right after it.
    const head_at: u64 = gguf_header.header_size_bytes + 8 + 32;
    try std.testing.expectEqual(@as(u8, 9), file[head_at]); // the entry holds an array ...
    try std.testing.expectEqual(@as(u8, 5), file[head_at + 4]); // ... of int32s ...
    try std.testing.expectEqual(@as(u8, 4), file[head_at + 8]); // ... four of them ...
    try std.testing.expectEqual(@as(u8, 11), file[head_at + 16]); // ... and the first is 11
    try std.testing.expectEqual(@as(u64, 96), @as(u64, file.len)); // 24 + 8 + 32 + 4 + 12 + 16
}

test "add_int_array writes one uint64 element, and an empty array is an array of count zero" {
    var buffer: [512]u8 = undefined;
    var builder: Builder = try Builder.init(&buffer, 0, 2);
    const one = [_]u64{23_703_573_157_769}; // the real shard's first `ple.layer_multipliers`
    try builder.add_int_array("m", u64, &one);
    try builder.add_int_array("e", u64, &.{});
    const file: []const u8 = try builder.finish(example_alignment, &.{});
    var cursor: Cursor = .{ .bytes = file, .position = gguf_header.header_size_bytes };
    const filled = (try gguf_metadata.parse_entry(&cursor)).value.array;
    const empty = (try gguf_metadata.parse_entry(&cursor)).value.array;
    try std.testing.expectEqual(@as(u64, 1), filled.count);
    try std.testing.expectEqual(@as(u64, 8), filled.bytes.len); // one element, at its own width
    try std.testing.expectEqual(ValueType.uint64, filled.element_type);
    try std.testing.expectEqual(
        @as(u64, 23_703_573_157_769),
        std.mem.readInt(u64, filled.bytes[0..8], .little),
    );
    try std.testing.expectEqual(@as(u64, 0), empty.count); // the writer writes what it is handed;
    try std.testing.expectEqual(@as(u64, 0), empty.bytes.len); // the reader decides what it means
}

test "add_int_array lands in a buffer of its exact size, and a byte less is BufferFull" {
    // 24 header + 8 + 1 key + 4 type id + 12 array head + 2 x 4 elements = 57 bytes.
    var full: [57]u8 = undefined;
    var tight: [56]u8 = @splat(0xa5);
    const elements = [_]i32{ 1, -2 };
    var builder: Builder = try Builder.init(&full, 0, 1);
    try builder.add_int_array("k", i32, &elements);
    try std.testing.expectEqual(@as(u64, 57), builder.position); // the whole entry, no slack
    var short_builder: Builder = try Builder.init(&tight, 0, 1);
    const short = short_builder.add_int_array("k", i32, &elements);
    try std.testing.expectError(Error.BufferFull, short);
    // 24 + 8 + 1 + 4 of entry head, 12 of array head, and the first element: the second one's four
    // bytes are the refused write, and nothing after 53 was consumed.
    try std.testing.expectEqual(@as(u64, 53), short_builder.position);
    try std.testing.expectEqual(@as(u8, 0xa5), tight[53]); // the refused write copied nothing
    try std.testing.expectEqual(@as(u8, 1), tight[49]); // the element that fit is little-endian
}

test "a file with no entries and no tensors is a header, padding and the data" {
    const data = [_]u8{ 'w', 'e', 'i', 'g', 'h', 't' };
    var buffer: [64]u8 = @splat(0xa5);
    var builder: Builder = try Builder.init(&buffer, 0, 0); // both counts zero is legal
    const file: []const u8 = try builder.finish(32, &data);
    try std.testing.expectEqual(@as(u64, 38), @as(u64, file.len)); // 32 + 6
    try std.testing.expectEqual(@as(u8, 0), buffer[24]); // the eight padding bytes are written
    try std.testing.expectEqual(@as(u8, 0), buffer[31]); // and stop exactly at the boundary
    try std.testing.expectEqualSlices(u8, &data, file[32..]);

    var cursor: Cursor = .{ .bytes = file, .position = 0 };
    const header = try gguf_header.parse(&cursor);
    try std.testing.expectEqual(@as(u64, 0), header.tensor_count);
    try std.testing.expectEqual(@as(u64, 0), header.metadata_count);
    try std.testing.expectEqual(gguf_header.header_size_bytes, cursor.position);
}

test "the header of a too-small buffer is refused before anything is written" {
    var short: [23]u8 = @splat(0xa5); // room for three of the four header fields
    try std.testing.expectError(error.BufferFull, Builder.init(&short, 1, 1));
    try std.testing.expectEqual(@as(u8, 0xa5), short[16]); // the field that did not fit unwritten
    try std.testing.expectEqual(@as(u8, 'G'), short[0]); // the fields that did fit are real

    var tiny: [1]u8 = @splat(0xa5);
    try std.testing.expectError(error.BufferFull, Builder.init(&tiny, 1, 1));
    try std.testing.expectEqual(@as(u8, 0xa5), tiny[0]); // even the magic was refused

    var empty: [0]u8 = .{};
    try std.testing.expectError(error.BufferFull, Builder.init(&empty, 1, 1));
}
