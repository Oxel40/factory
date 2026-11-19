//! One GGUF metadata entry: a string key and a typed value (`docs/GGUF.md`, "Metadata value
//! types"). `gguf_file.parse` loops this over the header's `metadata_count`, which is already
//! bounded.
//!
//! The value types are the 13 ids of that table, and their names are exactly the variant names of
//! `Value`, so the tag of a parsed value is the type id that was read. That correspondence is
//! checked at comptime, because `parse_value`'s switch and `type_from_id`'s switch are two
//! separate tables over the same ids.
//!
//! An array's elements are never decoded here: `Array.bytes` is the raw slice, so the tokenizer's
//! 248,320-entry and 247,587-entry string arrays cost twelve bytes of parsing and no copy. Only
//! the twelve-byte header and the walk to the array's end touch those elements.
//!
//! `parse_entry` is all-or-nothing, like the cursor it reads through and like `header.parse`: on
//! every error, including the errors of the value parsers, `cursor.position` is exactly where
//! `parse_entry` found it.

const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const Cursor = gguf_cursor.Cursor;

/// Every way `parse_entry` can fail: the cursor's failures (`Truncated`, `InvalidBool`,
/// `StringTooLong`) plus the metadata ones. Corrupt input is an error, never an assertion.
pub const Error = gguf_cursor.Error || error{
    InvalidValueType,
    NestedArray,
    ArrayTooLong,
};

/// The 13 metadata value types, tagged with the ids of `docs/GGUF.md`. The tag type is `u32`
/// because that is the width the id is stored as in the file.
pub const ValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool = 7,
    string = 8,
    /// Element type and count, then the elements. Never an element type of another array:
    /// `parse_array` refuses it, so nothing here recurses.
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

/// The largest value of the `u32` type id field that means anything. Ids above it are corrupt.
pub const value_type_id_max: u32 = 12;

/// Most elements one array may declare. Units: elements. The model's largest array holds 248,320
/// tokens (`docs/GGUF.md`); this limit is 67 times larger, and it is what bounds the string walk.
pub const array_count_max: u64 = 1 << 24; // 16777216

/// Widest fixed-size array element. Units: bytes. Bounds the `count × width` multiplication.
const element_size_bytes_max: u64 = 8;

/// Shortest entry that can parse: an empty key, a type id, and a one-byte value. Units: bytes.
const entry_size_min_bytes: u64 = 8 + 4 + 1;

/// Length of an array's own header: element type id plus element count. Units: bytes.
const array_header_size_bytes: u64 = 4 + 8;

comptime {
    // The ids are the table in `docs/GGUF.md`, not an accident of declaration order.
    assert(@backingInt(ValueType.uint8) == 0);
    assert(@backingInt(ValueType.string) == 8);
    assert(@backingInt(ValueType.array) == 9);
    assert(@backingInt(ValueType.float64) == 12);
    assert(@backingInt(ValueType.float64) == value_type_id_max);
    assert(@typeInfo(ValueType).@"enum".field_names.len == value_type_id_max + 1);
    // Every type id has a `Value` variant of the same name, which is what makes
    // `activeTag(value) == value_type` meaningful in `parse_value`.
    for (@typeInfo(ValueType).@"enum".field_names) |name| {
        assert(@hasField(Value, name));
    }
    // The limits cover the real model, and the multiplication they guard cannot overflow.
    assert(array_count_max > 248_320);
    assert(array_count_max * element_size_bytes_max < std.math.maxInt(u64));
}

/// An array value whose elements were **not** decoded: `bytes` is the raw slice of the elements,
/// `count` of them, each of `element_type`. A caller that wants the elements decodes them
/// itself, one at a time, from a cursor over `bytes`.
pub const Array = struct {
    element_type: ValueType,
    count: u64,
    bytes: []const u8,
};

/// A metadata value: one variant per type id, named exactly as that id's name in `ValueType`.
pub const Value = union(ValueType) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    uint64: u64,
    int64: i64,
    float64: f64,
};

/// One metadata entry as the file holds it: a key, then a type id, then that type's value. Both
/// `key` and any string/array bytes are slices of the cursor's buffer: nothing is copied.
pub const Entry = struct {
    key: []const u8,
    value: Value,
};

/// One metadata entry at `cursor.position`.
pub fn parse_entry(cursor: *Cursor) Error!Entry {
    const before: u64 = cursor.position;
    // One mechanism makes the entry all-or-nothing, for the cursor's errors and these ones alike:
    // a failed entry leaves nothing consumed, so the caller may retry or report at this offset.
    errdefer {
        assert(cursor.position >= before); // The cursor moves forward only.
        cursor.position = before;
    }

    const key = try cursor.read_string();
    const type_id: u32 = try cursor.read_u32();
    const value_type: ValueType = try type_from_id(type_id);
    const value: Value = try parse_value(cursor, value_type);

    // Postcondition: an entry is key prefix + key + type id + value, so it cannot be shorter than
    // an empty key with a one-byte value. Paired with the cursor's own invariant.
    assert(cursor.position >= before + entry_size_min_bytes);
    assert(cursor.position <= cursor.bytes.len);
    return .{ .key = key, .value = value };
}

/// The value type with this id, from the table in `docs/GGUF.md`. The switch is over the ids
/// rather than a `@enumFromInt` because an out-of-range tag read that way is undefined behaviour
/// in Zig 0.17 (there is no checked int-to-enum conversion in its `std.meta`); a corrupt id must
/// be an error.
fn type_from_id(id: u32) Error!ValueType {
    const value_type: ValueType = switch (id) {
        0 => .uint8,
        1 => .int8,
        2 => .uint16,
        3 => .int16,
        4 => .uint32,
        5 => .int32,
        6 => .float32,
        7 => .bool,
        8 => .string,
        9 => .array,
        10 => .uint64,
        11 => .int64,
        12 => .float64,
        else => return error.InvalidValueType,
    };
    // Paired: the enum re-encodes to the id that was read, so the switch matches its tags.
    assert(@backingInt(value_type) == id);
    assert(@backingInt(value_type) <= value_type_id_max); // Postcondition: inside the table.
    return value_type;
}

/// The value of an entry, read according to the type id that came before it. Every scalar goes
/// through the cursor's own reader, so bounds and byte order are decided in exactly one place.
fn parse_value(cursor: *Cursor, value_type: ValueType) Error!Value {
    const before: u64 = cursor.position;
    const value: Value = switch (value_type) {
        .uint8 => .{ .uint8 = try cursor.read_u8() },
        .int8 => .{ .int8 = try cursor.read_i8() },
        .uint16 => .{ .uint16 = try cursor.read_u16() },
        .int16 => .{ .int16 = try cursor.read_i16() },
        .uint32 => .{ .uint32 = try cursor.read_u32() },
        .int32 => .{ .int32 = try cursor.read_i32() },
        .float32 => .{ .float32 = try cursor.read_f32() },
        .bool => .{ .bool = try cursor.read_bool() },
        .string => .{ .string = try cursor.read_string() },
        .array => .{ .array = try parse_array(cursor) },
        .uint64 => .{ .uint64 = try cursor.read_u64() },
        .int64 => .{ .int64 = try cursor.read_i64() },
        .float64 => .{ .float64 = try cursor.read_f64() },
    };
    // Postconditions: the union's tag is the id that was read (never the neighbouring variant),
    // and every type consumes at least one byte, so the cursor moved.
    assert(std.meta.activeTag(value) == value_type);
    assert(cursor.position > before);
    return value;
}

/// An array value: its element type and count are read, then the cursor is moved to the array's
/// end without decoding anything. Fixed-size elements are one `skip` of `count × width`; string
/// elements are walked one prefix at a time, which is the only loop in this file and is bounded
/// by `array_count_max`.
fn parse_array(cursor: *Cursor) Error!Array {
    const element_type: ValueType = try type_from_id(try cursor.read_u32());
    // The model never nests arrays (`docs/GGUF.md`), and nesting would mean recursion here, so an
    // array element type is refused before its count is even looked at.
    if (element_type == .array) return error.NestedArray;

    const count: u64 = try cursor.read_u64();
    // Checked before any multiplication and before the walk below, so no arithmetic here can
    // overflow and no loop can run away on a hostile count.
    if (count > array_count_max) return error.ArrayTooLong;

    // Bytes per element, from the same table as `parse_value`; 0 means "variable length", which
    // only the string case reaches, because the array case returned just above.
    const width: u64 = switch (element_type) {
        .uint8, .int8, .bool => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string, .array => 0,
    };

    const first: u64 = cursor.position; // The elements start right after the count.
    if (width != 0) {
        // `count <= array_count_max` was checked above, so this product cannot overflow.
        try cursor.skip(count * width);
    } else {
        assert(element_type == .string); // Precondition: the only variable-length element type.
        // Walking costs one bounds check per element and copies nothing; each length is still
        // capped by the cursor's `string_length_max`.
        for (0..count) |_| _ = try cursor.read_string();
    }

    const bytes: []const u8 = cursor.bytes[first..cursor.position];
    const array: Array = .{ .element_type = element_type, .count = count, .bytes = bytes };
    assert(array.count <= array_count_max); // Postcondition: what a caller may loop over.
    assert(array.bytes.len == cursor.position - first); // `bytes` covers exactly the elements.
    assert(@intFromPtr(array.bytes.ptr) == @intFromPtr(cursor.bytes.ptr) + first); // No copy.
    if (width != 0) assert(array.bytes.len == count * width); // Paired with the skip.
    return array;
}

/// Test helper: one entry's key and type id, little-endian, at `target[0]`. Returns the number of
/// bytes written, which is where that entry's value bytes start.
fn write_entry_head(target: []u8, key: []const u8, type_id: u32) u64 {
    assert(target.len >= key.len + 12); // Precondition: room for prefix, key and type id.
    var id_bytes: [4]u8 = undefined; // `writeInt` wants a fixed-width array, not a slice.
    std.mem.writeInt(u32, &id_bytes, type_id, .little);
    std.mem.writeInt(u64, target[0..8], key.len, .little);
    @memcpy(target[8 .. 8 + key.len], key);
    @memcpy(target[8 + key.len .. 12 + key.len], &id_bytes);
    assert(target[8] == key[0]); // Paired: the key body starts right after its eight-byte prefix.
    assert(target[8 + key.len] == @as(u8, @truncate(type_id))); // the type id follows the key.
    return @intCast(12 + key.len);
}

/// Test helper: one GGUF string (a `u64` length, then the bytes) at `target[0]`. Returns the
/// number of bytes written.
fn write_string(target: []u8, value: []const u8) u64 {
    assert(value.len > 0); // The tests only write non-empty strings; see `write_string_len`.
    assert(target.len >= value.len + 8); // Precondition: room for the prefix and the payload.
    std.mem.writeInt(u64, target[0..8], value.len, .little);
    @memcpy(target[8 .. 8 + value.len], value);
    assert(target[8] == value[0]); // Paired: the payload follows the eight-byte prefix.
    return @intCast(8 + value.len);
}

/// Test helper: one GGUF string with a caller-chosen length prefix and no payload, for the
/// hostile-length cases. Returns the 8 bytes written.
fn write_string_len(target: []u8, length: u64) u64 {
    assert(target.len >= 8); // Precondition: the prefix alone is eight bytes.
    std.mem.writeInt(u64, target[0..8], length, .little);
    assert(target[0] == @as(u8, @truncate(length))); // Paired: the low byte of the length is 0.
    return 8;
}

/// Test helper: an array's own header, its element type id then its count. Always 12 bytes.
fn write_array_head(target: []u8, element_id: u32, count: u64) void {
    assert(target.len >= 12); // Precondition: element id plus count, the array's whole header.
    std.mem.writeInt(u32, target[0..4], element_id, .little);
    std.mem.writeInt(u64, target[4..12], count, .little);
    assert(target[0] == @as(u8, @truncate(element_id))); // Paired: the id's low byte comes first.
    assert(target[4] == @as(u8, @truncate(count))); // And the count's low byte follows it.
}

test "one entry of every scalar type parses to its variant and consumes its own width" {
    // Eleven entries, ids in the order of `docs/GGUF.md`. Each is the eight-byte length of the
    // key "k", the key, the little-endian `u32` type id, and the value bytes.
    const bytes = [_]u8{
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x00, 0x00, 0x00, 0x00, // id  0
        0x2a, // uint8 42
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x01, 0x00, 0x00, 0x00, // id  1
        0xff, // int8 -1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x02, 0x00, 0x00, 0x00, // id  2
        0x01, 0x02, // uint16 513
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x03, 0x00, 0x00, 0x00, // id  3
        0xff, 0xff, // int16 -1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x04, 0x00, 0x00, 0x00, // id  4
        0x00, 0x00, 0x00, 0x80, // uint32 2_147_483_648
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x05, 0x00, 0x00, 0x00, // id  5
        0x00, 0x00, 0x00, 0x80, // int32 -2_147_483_648
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x06, 0x00, 0x00, 0x00, // id  6
        0x00, 0x00, 0xc0, 0x3f, // float32 1.5
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x07, 0x00, 0x00, 0x00, // id  7
        0x01, // bool true
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x0a, 0x00, 0x00, 0x00, // id 10
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // uint64 0x0807_0605_0403_0201
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x0b, 0x00, 0x00, 0x00, // id 11
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, // int64 -1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 'k', 0x0c, 0x00, 0x00, 0x00, // id 12
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x40, // float64 2.5
        0x2a, // the first byte past the last entry, which no parse may consume
    };
    comptime {
        // Eleven entries of 13 fixed bytes each plus the value widths, then one trailing byte.
        assert(bytes.len == 13 * 11 + (1 + 1 + 2 + 2 + 4 + 4 + 4 + 1 + 8 + 8 + 8) + 1);
        assert(bytes.len == 187);
    }

    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };

    const uint8_entry = try parse_entry(&cursor); // Field access checks the variant tag too.
    try std.testing.expectEqualStrings("k", uint8_entry.key);
    try std.testing.expectEqual(@as(u8, 42), uint8_entry.value.uint8);
    try std.testing.expectEqual(@as(u64, 14), cursor.position);
    try std.testing.expectEqual(@as(i8, -1), (try parse_entry(&cursor)).value.int8);
    try std.testing.expectEqual(@as(u64, 28), cursor.position);
    try std.testing.expectEqual(@as(u16, 513), (try parse_entry(&cursor)).value.uint16);
    try std.testing.expectEqual(@as(u64, 43), cursor.position);
    try std.testing.expectEqual(@as(i16, -1), (try parse_entry(&cursor)).value.int16);
    try std.testing.expectEqual(@as(u64, 58), cursor.position);
    try std.testing.expectEqual(@as(u32, 2_147_483_648), (try parse_entry(&cursor)).value.uint32);
    try std.testing.expectEqual(@as(u64, 75), cursor.position);
    try std.testing.expectEqual(@as(i32, -2_147_483_648), (try parse_entry(&cursor)).value.int32);
    try std.testing.expectEqual(@as(u64, 92), cursor.position);
    try std.testing.expectEqual(@as(f32, 1.5), (try parse_entry(&cursor)).value.float32);
    try std.testing.expectEqual(@as(u64, 109), cursor.position);
    try std.testing.expectEqual(true, (try parse_entry(&cursor)).value.bool);
    try std.testing.expectEqual(@as(u64, 123), cursor.position);
    try std.testing.expectEqual(
        @as(u64, 0x0807_0605_0403_0201),
        (try parse_entry(&cursor)).value.uint64,
    );
    try std.testing.expectEqual(@as(u64, 144), cursor.position);
    try std.testing.expectEqual(@as(i64, -1), (try parse_entry(&cursor)).value.int64);
    try std.testing.expectEqual(@as(u64, 165), cursor.position);
    try std.testing.expectEqual(@as(f64, 2.5), (try parse_entry(&cursor)).value.float64);
    // The last entry ends exactly where the trailing byte starts: nothing over-read.
    try std.testing.expectEqual(@as(u64, 186), cursor.position);
    try std.testing.expectEqual(@as(u8, 0x2a), bytes[186]);
}

test "a string entry returns key and value as slices of the caller's buffer" {
    var buffer: [48]u8 = undefined; // 8 + 20 key, 4 type id, 8 + 8 value.
    const head: u64 = write_entry_head(&buffer, "general.architecture", 8); // type id 8 (string)
    _ = write_string(buffer[head..], "qwen4exp");
    assert(head == 32); // The helper wrote 12 + 20 bytes: prefix, key, type id.

    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    const entry = try parse_entry(&cursor);
    try std.testing.expectEqualStrings("general.architecture", entry.key);
    try std.testing.expectEqualStrings("qwen4exp", entry.value.string);
    // No copy: both slices point into the caller's buffer, at the offsets the file puts them at.
    try std.testing.expectEqual(@intFromPtr(&buffer) + 8, @intFromPtr(entry.key.ptr));
    // The value's payload follows its own eight-byte length prefix at offset 32.
    try std.testing.expectEqual(@intFromPtr(&buffer) + 40, @intFromPtr(entry.value.string.ptr));
    try std.testing.expectEqual(@as(u64, 48), cursor.position);
}

test "an array of uint32 gives its count and the exact bytes of its elements" {
    // The elements, as the file holds them: three little-endian `u32`s, 12 bytes.
    const element_bytes = [_]u8{
        0x2d, 0x2c, 0x2b, 0x2a, // 0x2a2b_2c2d
        0x01, 0x00, 0x00, 0x00, // 1
        0xff, 0xff, 0xff, 0xff, // 4_294_967_295
    };
    var buffer: [40]u8 = undefined; // 8 + 4 key, 4 type id, 4 + 8 array header, 12 elements.
    const head: u64 = write_entry_head(&buffer, "dims", 9); // type id 9 (array)
    write_array_head(buffer[head..], 4, 3); // element type id 4 (uint32), three elements
    @memcpy(buffer[28..40], &element_bytes);
    assert(head == 16); // 12 for key "dims" plus its type id, then the 12-byte array header.

    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    const entry = try parse_entry(&cursor);
    const array = entry.value.array;
    try std.testing.expectEqualStrings("dims", entry.key);
    try std.testing.expectEqual(ValueType.uint32, array.element_type);
    try std.testing.expectEqual(@as(u64, 3), array.count);
    // `bytes` is exactly the elements: no header, no padding, nothing decoded.
    try std.testing.expectEqualSlices(u8, &element_bytes, array.bytes);
    try std.testing.expectEqual(@intFromPtr(&buffer) + 28, @intFromPtr(array.bytes.ptr));
    // An array costs twelve bytes of parsing and a skip: the cursor stops at the buffer's end.
    try std.testing.expectEqual(@as(u64, 40), cursor.position);
}

test "an array of strings covers every element's prefix and bytes" {
    var buffer: [60]u8 = undefined; // 18 entry head, 12 array header, 9 + 10 + 11 elements.
    const head: u64 = write_entry_head(&buffer, "tokens", 9); // key "tokens" is six bytes
    write_array_head(buffer[head..], 8, 3); // element type id 8 (string), three elements
    _ = write_string(buffer[30..], "a");
    _ = write_string(buffer[39..], "bb");
    _ = write_string(buffer[49..], "ccc");
    assert(head == 18); // 12 + 6 for the key, then the array header runs to offset 30.

    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    const entry = try parse_entry(&cursor);
    const array = entry.value.array;
    try std.testing.expectEqual(ValueType.string, array.element_type);
    try std.testing.expectEqual(@as(u64, 3), array.count);
    // The walk stops after exactly three strings: 9 + 10 + 11 bytes, prefixes included.
    try std.testing.expectEqual(@as(u64, 30), array.bytes.len);
    try std.testing.expectEqual(@intFromPtr(&buffer) + 30, @intFromPtr(array.bytes.ptr));
    try std.testing.expectEqual(@as(u8, 'a'), array.bytes[8]); // payload of element 0
    try std.testing.expectEqual(@as(u8, 2), array.bytes[9]); // length prefix of element 1
    try std.testing.expectEqual(@as(u8, 'c'), array.bytes[29]); // payload of element 2, last byte
    try std.testing.expectEqual(@as(u64, 60), cursor.position);
}

test "an empty array parses and takes no element bytes" {
    var buffer: [25]u8 = undefined; // 13 entry head, 12 array header, zero elements.
    const head: u64 = write_entry_head(&buffer, "e", 9);
    write_array_head(buffer[head..], 4, 0); // element type uint32, count 0
    assert(head == 13);

    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    const entry = try parse_entry(&cursor);
    try std.testing.expectEqual(ValueType.uint32, entry.value.array.element_type);
    try std.testing.expectEqual(@as(u64, 0), entry.value.array.count);
    try std.testing.expectEqual(@as(u64, 0), entry.value.array.bytes.len); // none, no bytes
    try std.testing.expectEqual(@as(u64, 25), cursor.position); // only the headers were consumed
}

test "an unknown value type id is rejected and consumes nothing" {
    for ([_]u32{ 13, 99, 1000, std.math.maxInt(u32) }) |id| {
        assert(id > value_type_id_max); // Negative space: no such type exists in docs/GGUF.md.
        var buffer: [32]u8 = undefined;
        _ = write_entry_head(&buffer, "k", id);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        try std.testing.expectError(error.InvalidValueType, parse_entry(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // The failed entry is undone.
    }
}

test "an unknown array element type is rejected and consumes nothing" {
    // Same table, read a second time: an array's element id is a type id too, and 13 is not one.
    for ([_]u32{ 13, 14, std.math.maxInt(u32) }) |element_id| {
        assert(element_id > value_type_id_max);
        var buffer: [32]u8 = undefined;
        const head: u64 = write_entry_head(&buffer, "k", 9);
        write_array_head(buffer[head..], element_id, 1);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        try std.testing.expectError(error.InvalidValueType, parse_entry(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
}

test "a nested array is rejected and consumes nothing" {
    var buffer: [32]u8 = undefined;
    const head: u64 = write_entry_head(&buffer, "k", 9); // an array entry,
    write_array_head(buffer[head..], 9, 1); // whose element type is an array: NestedArray
    assert(head == 13);

    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    try std.testing.expectError(error.NestedArray, parse_entry(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // Nesting is refused before the count is looked at, so a nested array is refused whatever its
    // count says: this one claims more elements than the limit allows, and says so never.
    write_array_head(buffer[head..], 9, array_count_max + 1);
    cursor.position = 0;
    try std.testing.expectError(error.NestedArray, parse_entry(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // An entry further into the buffer rewinds to where the parse started, not to the start of
    // the buffer: the six pad bytes stay unconsumed.
    var padded: [40]u8 = undefined;
    @memcpy(padded[6 .. 6 + 25], buffer[0..25]); // 13 entry head + 12 array header
    var shifted: Cursor = .{ .bytes = &padded, .position = 6 };
    try std.testing.expectError(error.NestedArray, parse_entry(&shifted));
    try std.testing.expectEqual(@as(u64, 6), shifted.position);
}

test "a nested array is refused before its element count is read" {
    var buffer: [32]u8 = undefined;
    const head: u64 = write_entry_head(&buffer, "k", 9); // an array entry,
    write_array_head(buffer[head..], 9, 1); // whose element type is an array: NestedArray
    assert(head == 13); // 13 bytes of entry head, so the array header starts at 13

    // Only the element type id is there: the 13-byte entry head plus the 4-byte element id, and
    // the 8-byte count is missing. An implementation that read the count first would run out of
    // bytes here and answer `Truncated`; `NestedArray` is the answer that says the count was
    // never looked at. And it consumes nothing, guard or no guard.
    var cut: Cursor = .{ .bytes = buffer[0 .. head + 4], .position = 0 };
    try std.testing.expectError(error.NestedArray, parse_entry(&cut));
    try std.testing.expectEqual(@as(u64, 0), cut.position);

    // The same cut buffer with a *flat* element type: there the count is what is missing, so the
    // answer is `Truncated`. Without this case a buffer that answered `Truncated` for every
    // short array would pass the case above for the wrong reason.
    write_array_head(buffer[head..], 4, 1); // uint32 elements: the count follows the id
    var flat: Cursor = .{ .bytes = buffer[0 .. head + 4], .position = 0 };
    try std.testing.expectError(error.Truncated, parse_entry(&flat));
    try std.testing.expectEqual(@as(u64, 0), flat.position);
}

test "an array count over array_count_max is rejected before any walking" {
    for ([_]u64{ array_count_max + 1, 1 << 40, std.math.maxInt(u64) }) |count| {
        assert(count > array_count_max);
        var buffer: [25]u8 = undefined; // the headers only: no elements exist at all
        const head: u64 = write_entry_head(&buffer, "k", 9);
        write_array_head(buffer[head..], 4, count);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        // Without the limit this reads to the end of the buffer, and on a buffer big enough it
        // would walk billions of elements: the count is refused as itself, before any of that.
        try std.testing.expectError(error.ArrayTooLong, parse_entry(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
}

test "an array of exactly array_count_max uint8 elements parses" {
    const head: u64 = 13; // key "k" and the array type id
    const elements: u64 = head + 12; // plus the array header, where the elements start
    const total: u64 = elements + array_count_max; // uint8 elements are one byte each
    const buffer = try std.testing.allocator.alloc(u8, total);
    defer std.testing.allocator.free(buffer);
    _ = write_entry_head(buffer[0..head], "k", 9);
    write_array_head(buffer[head..elements], 0, array_count_max); // element type uint8
    @memset(buffer[elements..], 0xab);

    var cursor: Cursor = .{ .bytes = buffer, .position = 0 };
    const entry = try parse_entry(&cursor);
    try std.testing.expectEqual(array_count_max, entry.value.array.count); // the limit is allowed
    try std.testing.expectEqual(array_count_max, entry.value.array.bytes.len); // all of it, raw
    try std.testing.expectEqual(@as(u8, 0xab), entry.value.array.bytes[0]);
    try std.testing.expectEqual(total, cursor.position);

    // One byte short of the same count is truncation, never ArrayTooLong: the limit is inclusive.
    var short: Cursor = .{ .bytes = buffer[0 .. total - 1], .position = 0 };
    try std.testing.expectError(error.Truncated, parse_entry(&short));
    try std.testing.expectEqual(@as(u64, 0), short.position);
}

test "truncation inside an array of strings rewinds to the start of the entry" {
    var buffer: [60]u8 = undefined; // as in the string-array test above
    const head: u64 = write_entry_head(&buffer, "tokens", 9);
    write_array_head(buffer[head..], 8, 3);
    _ = write_string(buffer[30..], "a");
    _ = write_string(buffer[39..], "bb");
    _ = write_string(buffer[49..], "ccc");

    // 18-21 element type, 22-29 count, 30-38 element 0, 39-48 element 1, 49-59 element 2.
    for ([_]u64{ 18, 21, 22, 29, 30, 37, 38, 46, 48, 56, 59 }) |length| {
        assert(length < buffer.len);
        var cursor: Cursor = .{ .bytes = buffer[0..length], .position = 0 };
        try std.testing.expectError(error.Truncated, parse_entry(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // no half-parsed entry
    }

    // The same for a fixed-size array: 44 bytes needed, four u32 elements.
    var fixed: [44]u8 = undefined;
    const fixed_head: u64 = write_entry_head(&fixed, "dims", 9);
    write_array_head(fixed[fixed_head..], 4, 4);
    @memset(fixed[28..], 0x5c);
    for ([_]u64{ 27, 39, 43 }) |length| {
        assert(length < fixed.len);
        var cursor: Cursor = .{ .bytes = fixed[0..length], .position = 0 };
        try std.testing.expectError(error.Truncated, parse_entry(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }

    // An entry that starts at an offset rewinds to that offset, so a caller that stops at the
    // first bad entry can carry on reading from where it was.
    // Six pad bytes, then the string-array entry minus its last byte: from offset 6 the cursor
    // sees 59 bytes where the entry needs 60.
    var padded: [65]u8 = @splat(0);
    @memcpy(padded[6..65], buffer[0..59]);
    var shifted: Cursor = .{ .bytes = &padded, .position = 6 };
    try std.testing.expectError(error.Truncated, parse_entry(&shifted));
    try std.testing.expectEqual(@as(u64, 6), shifted.position);
}

test "an invalid bool and an over-long string element are rejected and consume nothing" {
    var boolean: [14]u8 = undefined; // 13-byte entry head plus a one-byte bool value
    _ = write_entry_head(&boolean, "k", 7); // type id 7 (bool)
    boolean[13] = 2; // not 0 and not 1: the cursor's own rule, reported through the entry
    var cursor: Cursor = .{ .bytes = &boolean, .position = 0 };
    try std.testing.expectError(error.InvalidBool, parse_entry(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // A string element longer than the cursor's limit is refused as the limit, not as truncation.
    var over: [33]u8 = undefined; // 25-byte entry head plus one hostile length prefix
    const head: u64 = write_entry_head(&over, "k", 9);
    write_array_head(over[head..], 8, 2); // two string elements
    _ = write_string_len(over[25..], gguf_cursor.string_length_max + 1);
    var string_cursor: Cursor = .{ .bytes = &over, .position = 0 };
    try std.testing.expectError(error.StringTooLong, parse_entry(&string_cursor));
    try std.testing.expectEqual(@as(u64, 0), string_cursor.position);
}

test "an array of every fixed element type takes exactly count times its width" {
    const Case = struct { id: u32, width: u64 }; // `width` in bytes, from `docs/GGUF.md`
    // The 11 fixed-size types; ids 8 (string) and 9 (array) are walked, not skipped.
    const cases = [_]Case{
        .{ .id = 0, .width = 1 }, // uint8
        .{ .id = 1, .width = 1 }, // int8
        .{ .id = 2, .width = 2 }, // uint16
        .{ .id = 3, .width = 2 }, // int16
        .{ .id = 4, .width = 4 }, // uint32
        .{ .id = 5, .width = 4 }, // int32
        .{ .id = 6, .width = 4 }, // float32
        .{ .id = 7, .width = 1 }, // bool: one byte each, and element values are not validated
        .{ .id = 10, .width = 8 }, // uint64
        .{ .id = 11, .width = 8 }, // int64
        .{ .id = 12, .width = 8 }, // float64
    };
    const count: u64 = 3;
    for (cases) |case| {
        var buffer: [64]u8 = @splat(0xff); // 13 entry head, 12 array header, 24 elements max
        const head: u64 = write_entry_head(&buffer, "k", 9);
        write_array_head(buffer[head..], case.id, count);
        const end: u64 = 25 + count * case.width; // where this array's bytes stop
        assert(end <= buffer.len); // Precondition: the buffer holds the whole entry.

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        const entry = try parse_entry(&cursor);
        try std.testing.expectEqual(count, entry.value.array.count);
        // The elements are 0xff on purpose: not a valid bool, and not a zero of any width, so an
        // implementation that validated element *values* would refuse this fixture instead of
        // agreeing with it. The two writes above cover the head and the array header only.
        try std.testing.expectEqual(@as(u8, 0xff), buffer[end - 1]); // the last element's byte
        // The raw slice is `count × width` bytes, and the cursor stops right after the elements:
        // a wrong width would either leave bytes behind or run past this entry.
        try std.testing.expectEqual(count * case.width, entry.value.array.bytes.len);
        try std.testing.expectEqual(end, cursor.position);
    }
}
