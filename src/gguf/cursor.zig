//! A bounds-checked, little-endian byte cursor: the only way this runtime reads GGUF bytes.
//!
//! Every GGUF parser from here on reads through `Cursor`. A read either succeeds and advances
//! `position`, or returns an error and leaves `position` exactly where it was. That rule is what
//! lets a parser fail halfway through a record without unwinding state, and it holds for every
//! error, not only `error.Truncated`.
//!
//! Byte order is little-endian everywhere, matching the GGUF specification, so no host endianness
//! assumption is made: integers go through `std.mem.readInt(.., .little)` and floats are read as
//! the same-width integer and `@bitCast`.

const std = @import("std");
const assert = std.debug.assert;

/// Every way a read through a `Cursor` can fail. Corrupt input is an error, never an assertion.
pub const Error = error{ Truncated, InvalidBool, StringTooLong };

/// Longest string `read_string` accepts. Units: bytes. The limit on the one unbounded field.
pub const string_length_max: u64 = 1 << 20; // 1048576

comptime {
    // `read_string` sums 8 + length; this bound makes that sum impossible to overflow.
    assert(string_length_max < std.math.maxInt(u64) - 8);
}

/// A forward-only read cursor over an immutable buffer: a whole GGUF file, or one region of one.
/// There is no `init`; callers write `Cursor{ .bytes = bytes, .position = 0 }`.
pub const Cursor = struct {
    bytes: []const u8,
    position: u64,

    /// Total readable length, widened to the cursor's integer width. Units: bytes.
    fn limit(self: *const Cursor) u64 {
        return @intCast(self.bytes.len);
    }

    /// Bytes still to read. Computed as `length - position`, never as `position + count` compared
    /// against `length`, so no u64 addition here can overflow.
    fn available(self: *const Cursor) u64 {
        const length: u64 = self.limit();
        assert(self.position <= length); // The invariant: the cursor never runs past its buffer.
        const left: u64 = length - self.position;
        assert(left <= length); // Paired: removing bytes from the end cannot enlarge it.
        return left;
    }

    /// The `count` bytes at `position`, without advancing. This is the only bounds check a read
    /// needs, and because it never advances, a failed check has nothing to undo.
    fn view(self: *const Cursor, count: u64) Error![]const u8 {
        assert(self.position <= self.limit()); // The invariant, before the check.
        // Short input is an error, and nothing has advanced yet to undo.
        if (count > self.available()) return error.Truncated;
        const slice = self.bytes[self.position .. self.position + count];
        assert(slice.len == count); // Postcondition: exactly what was asked for.
        assert(self.position + count <= self.limit()); // Paired with the check above.
        return slice;
    }

    /// Moves the cursor forward. The caller has already bounded `count`, usually by `view`.
    fn advance(self: *Cursor, count: u64) void {
        assert(count <= self.available()); // Precondition: the bytes are there to move over.
        self.position += count;
        assert(self.position <= self.limit()); // The invariant, after moving.
    }

    /// One little-endian integer of width `T`. Shared by the eight integer readers so that the
    /// bounds check, the advance and the decode happen in exactly one place.
    fn read_int(self: *Cursor, comptime T: type) Error!T {
        comptime {
            assert(@typeInfo(T) == .int); // Sized integers only; floats go in via @bitCast.
        }
        const raw = try self.view(@sizeOf(T));
        assert(raw.len == @sizeOf(T)); // A read consumes its whole width, or it failed.
        self.advance(@sizeOf(T));
        return std.mem.readInt(T, raw[0..@sizeOf(T)], .little);
    }

    pub fn read_u8(self: *Cursor) Error!u8 {
        return self.read_int(u8);
    }

    pub fn read_u16(self: *Cursor) Error!u16 {
        return self.read_int(u16);
    }

    pub fn read_u32(self: *Cursor) Error!u32 {
        return self.read_int(u32);
    }

    pub fn read_u64(self: *Cursor) Error!u64 {
        return self.read_int(u64);
    }

    pub fn read_i8(self: *Cursor) Error!i8 {
        return self.read_int(i8);
    }

    pub fn read_i16(self: *Cursor) Error!i16 {
        return self.read_int(i16);
    }

    pub fn read_i32(self: *Cursor) Error!i32 {
        return self.read_int(i32);
    }

    pub fn read_i64(self: *Cursor) Error!i64 {
        return self.read_int(i64);
    }

    pub fn read_f32(self: *Cursor) Error!f32 {
        return @bitCast(try self.read_int(u32));
    }

    pub fn read_f64(self: *Cursor) Error!f64 {
        return @bitCast(try self.read_int(u64));
    }

    /// One GGUF boolean byte. Validated before advancing, so both error paths leave the cursor
    /// intact without any cleanup step.
    pub fn read_bool(self: *Cursor) Error!bool {
        const before: u64 = self.position;
        const raw = try self.view(1);
        assert(raw.len == 1); // A boolean is one byte, whatever its value.
        const byte: u8 = raw[0];
        if (byte > 1) return error.InvalidBool; // Nothing has advanced, so the cursor is intact.
        self.advance(1);
        assert(self.position == before + 1); // Paired with `before`: exactly one byte consumed.
        return byte == 1;
    }

    /// A `u64` length prefix followed by that many bytes, returned as a slice into `bytes`.
    /// The length is rejected before it is ever added to, so a hostile length cannot overflow.
    pub fn read_string(self: *Cursor) Error![]const u8 {
        const before: u64 = self.position;
        const head = try self.view(8);
        assert(head.len == 8); // The length prefix is eight bytes, whatever the string is.
        const length: u64 = std.mem.readInt(u64, head[0..8], .little);
        if (length > string_length_max) return error.StringTooLong; // Checked before adding.
        const total: u64 = 8 + length; // Safe: length <= string_length_max, asserted at comptime.
        if (total > self.available()) return error.Truncated; // Still nothing advanced to undo.
        self.advance(total);
        const value = self.bytes[before + 8 .. before + total];
        assert(value.len == length); // Postcondition: exactly `length` bytes, no copy.
        assert(value.ptr == head.ptr + 8); // The body follows its prefix, in the caller's buffer.
        assert(self.position == before + total);
        return value;
    }

    /// Moves past `count` bytes without reading them. Refuses to run past the end.
    pub fn skip(self: *Cursor, count: u64) Error!void {
        const before: u64 = self.position;
        const left: u64 = self.available();
        if (count > left) return error.Truncated; // Short buffer: `position` stays put.
        self.advance(count);
        assert(self.position == before + count); // Postcondition: exactly `count` bytes skipped.
        assert(self.available() == left - count); // Paired: what is left after the skip.
    }
};

test "mixed reads advance through known offsets" {
    const bytes = [_]u8{
        0x2a, // 0  read_u8
        0x01, 0x02, // 1  read_u16
        0x01, 0x00, 0x00, 0x80, // 3  read_u32
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // 7  read_u64
        0xff, // 15 read_i8
        0xff, 0xff, // 16 read_i16
        0x00, 0x00, 0x00, 0x80, // 18 read_i32
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, // 22 read_i64
        0x00, 0x00, 0xc0, 0x3f, // 30 read_f32
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x40, // 34 read_f64
        0x01, // 42 read_bool
        0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 43 string length prefix
        'h', 'e', 'l', 'l', 'o', // 51 string payload
        0x00, // 56 read_bool
    };
    comptime {
        assert(bytes.len == 57); // A typo in the table fails at compile time, not in the test.
    }

    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };

    try std.testing.expectEqual(@as(u8, 42), try cursor.read_u8());
    try std.testing.expectEqual(@as(u64, 1), cursor.position);
    try std.testing.expectEqual(@as(u16, 0x0201), try cursor.read_u16());
    try std.testing.expectEqual(@as(u64, 3), cursor.position);
    try std.testing.expectEqual(@as(u32, 0x8000_0001), try cursor.read_u32());
    try std.testing.expectEqual(@as(u64, 7), cursor.position);
    try std.testing.expectEqual(@as(u64, 0x0807_0605_0403_0201), try cursor.read_u64());
    try std.testing.expectEqual(@as(u64, 15), cursor.position);
    try std.testing.expectEqual(@as(i8, -1), try cursor.read_i8());
    try std.testing.expectEqual(@as(u64, 16), cursor.position);
    try std.testing.expectEqual(@as(i16, -1), try cursor.read_i16());
    try std.testing.expectEqual(@as(u64, 18), cursor.position);
    try std.testing.expectEqual(@as(i32, -2_147_483_648), try cursor.read_i32());
    try std.testing.expectEqual(@as(u64, 22), cursor.position);
    try std.testing.expectEqual(@as(i64, -1), try cursor.read_i64());
    try std.testing.expectEqual(@as(u64, 30), cursor.position);
    try std.testing.expectEqual(@as(f32, 1.5), try cursor.read_f32());
    try std.testing.expectEqual(@as(u64, 34), cursor.position);
    try std.testing.expectEqual(@as(f64, 2.5), try cursor.read_f64());
    try std.testing.expectEqual(@as(u64, 42), cursor.position);
    try std.testing.expectEqual(true, try cursor.read_bool());
    try std.testing.expectEqual(@as(u64, 43), cursor.position);
    try std.testing.expectEqualStrings("hello", try cursor.read_string());
    try std.testing.expectEqual(@as(u64, 56), cursor.position);
    try std.testing.expectEqual(false, try cursor.read_bool());
    try std.testing.expectEqual(@as(u64, 57), cursor.position);
}

test "multi-byte reads are little-endian" {
    const bytes = [_]u8{ 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf1 };
    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };

    try std.testing.expectEqual(@as(u16, 0x3412), try cursor.read_u16());
    cursor.position = 0; // Same bytes, re-read at the same offset, to isolate each width.
    try std.testing.expectEqual(@as(u32, 0x7856_3412), try cursor.read_u32());
    cursor.position = 0;
    try std.testing.expectEqual(@as(u64, 0xf1de_bc9a_7856_3412), try cursor.read_u64());

    const signed = [_]u8{ 0xff, 0x80, 0xff, 0xff, 0xff, 0x80 };
    var signed_cursor: Cursor = .{ .bytes = &signed, .position = 0 };
    try std.testing.expectEqual(@as(i16, -32_513), try signed_cursor.read_i16());
    try std.testing.expectEqual(@as(i32, -2_130_706_433), try signed_cursor.read_i32());
}

test "every width truncates one byte early and leaves position unchanged" {
    var buffer: [8]u8 = undefined;
    for (&buffer, 0..) |*byte, index| byte.* = @truncate(index + 1);

    var empty: Cursor = .{ .bytes = buffer[0..0], .position = 0 };
    try std.testing.expectError(error.Truncated, empty.read_u8());
    try std.testing.expectError(error.Truncated, empty.read_i8());
    try std.testing.expectError(error.Truncated, empty.read_bool());
    try std.testing.expectError(error.Truncated, empty.skip(1));
    try std.testing.expectEqual(@as(u64, 0), empty.position);

    var one_byte: Cursor = .{ .bytes = buffer[0..1], .position = 0 };
    try std.testing.expectError(error.Truncated, one_byte.read_u16());
    try std.testing.expectError(error.Truncated, one_byte.read_i16());
    try std.testing.expectError(error.Truncated, one_byte.skip(2));
    try std.testing.expectEqual(@as(u64, 0), one_byte.position);

    var three_bytes: Cursor = .{ .bytes = buffer[0..3], .position = 0 };
    try std.testing.expectError(error.Truncated, three_bytes.read_u32());
    try std.testing.expectError(error.Truncated, three_bytes.read_i32());
    try std.testing.expectError(error.Truncated, three_bytes.read_f32());
    try std.testing.expectEqual(@as(u64, 0), three_bytes.position);

    var seven_bytes: Cursor = .{ .bytes = buffer[0..7], .position = 0 };
    try std.testing.expectError(error.Truncated, seven_bytes.read_u64());
    try std.testing.expectError(error.Truncated, seven_bytes.read_i64());
    try std.testing.expectError(error.Truncated, seven_bytes.read_f64());
    try std.testing.expectError(error.Truncated, seven_bytes.read_string());
    try std.testing.expectEqual(@as(u64, 0), seven_bytes.position);

    var mid_buffer: Cursor = .{ .bytes = &buffer, .position = 3 };
    try std.testing.expectError(error.Truncated, mid_buffer.read_u64());
    try std.testing.expectEqual(@as(u64, 3), mid_buffer.position); // Truncation mid-buffer too.
}

test "read_bool accepts 0 and 1" {
    const bytes = [_]u8{ 0, 1 };
    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };

    try std.testing.expectEqual(false, try cursor.read_bool());
    try std.testing.expectEqual(@as(u64, 1), cursor.position);
    try std.testing.expectEqual(true, try cursor.read_bool());
    try std.testing.expectEqual(@as(u64, 2), cursor.position);

    try std.testing.expectError(error.Truncated, cursor.read_bool());
    try std.testing.expectEqual(@as(u64, 2), cursor.position);
}

test "read_bool rejects every other byte" {
    for ([_]u8{ 2, 3, 127, 128, 255 }) |byte| {
        const bytes = [_]u8{ byte, 0x2a };
        var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };
        try std.testing.expectError(error.InvalidBool, cursor.read_bool());
        // The position rule holds beyond error.Truncated: a rejected value consumes nothing.
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
}

test "empty string" {
    const bytes: [8]u8 = @splat(0); // A zero length is a valid, empty string.
    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };

    const value = try cursor.read_string();
    try std.testing.expectEqual(@as(u64, 0), value.len);
    try std.testing.expectEqual(@as(u64, 8), cursor.position); // Only the prefix was consumed.
}

test "string of exactly string_length_max is returned without copying" {
    const buffer = try std.testing.allocator.alloc(u8, 8 + string_length_max);
    defer std.testing.allocator.free(buffer);
    std.mem.writeInt(u64, buffer[0..8], string_length_max, .little);
    @memset(buffer[8..], 0xab);

    var cursor: Cursor = .{ .bytes = buffer, .position = 0 };
    const value = try cursor.read_string();
    try std.testing.expectEqual(string_length_max, value.len); // The limit itself is accepted.
    try std.testing.expectEqual(@as(u8, 0xab), value[0]);
    try std.testing.expectEqual(@as(u8, 0xab), value[value.len - 1]);
    try std.testing.expectEqual(@as(u64, 8 + string_length_max), cursor.position);
    // No copy: the returned slice points into the caller's buffer, just past its prefix.
    try std.testing.expectEqual(@intFromPtr(buffer.ptr) + 8, @intFromPtr(value.ptr));
}

test "string longer than string_length_max is rejected before any advance" {
    var buffer: [16]u8 = @splat(0);
    std.mem.writeInt(u64, buffer[0..8], string_length_max + 1, .little);
    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };

    try std.testing.expectError(error.StringTooLong, cursor.read_string());
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // A hostile length must be rejected as itself, not wrapped into a small read by an overflow.
    std.mem.writeInt(u64, buffer[0..8], std.math.maxInt(u64), .little);
    try std.testing.expectError(error.StringTooLong, cursor.read_string());
    try std.testing.expectEqual(@as(u64, 0), cursor.position);
}

test "string truncated in its payload leaves position at the start of the read" {
    var buffer: [12]u8 = @splat(0); // Room for the prefix plus four payload bytes.
    std.mem.writeInt(u64, buffer[0..8], 10, .little);
    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };

    try std.testing.expectError(error.Truncated, cursor.read_string());
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // The retry only works because the failed read advanced nothing.
    std.mem.writeInt(u64, buffer[0..8], 4, .little);
    const value = try cursor.read_string();
    try std.testing.expectEqual(@as(u64, 4), value.len);
    try std.testing.expectEqual(@as(u64, 12), cursor.position);
}

test "skip advances and refuses to run past the end" {
    const bytes: [8]u8 = @splat(1);
    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };

    try cursor.skip(0); // Skipping nothing is allowed and changes nothing.
    try std.testing.expectEqual(@as(u64, 0), cursor.position);
    try cursor.skip(3);
    try std.testing.expectEqual(@as(u64, 3), cursor.position);
    try cursor.skip(5); // Exactly to the end is allowed.
    try std.testing.expectEqual(@as(u64, 8), cursor.position);
    try std.testing.expectError(error.Truncated, cursor.skip(1));
    try std.testing.expectEqual(@as(u64, 8), cursor.position);

    cursor.position = 4;
    try std.testing.expectError(error.Truncated, cursor.skip(5));
    try std.testing.expectEqual(@as(u64, 4), cursor.position);
}
