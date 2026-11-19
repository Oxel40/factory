//! The fixed 24-byte GGUF header: the first thing every GGUF reader parses (`docs/GGUF.md`,
//! "Layout").
//!
//! The header holds nothing but a version and two counts, and those two counts are the only
//! thing that bounds the loops in T-003 (metadata entries) and T-005 (tensor infos). That is why
//! both are checked here against named maxima instead of being trusted: a corrupt count must
//! stop the parse before it becomes an unbounded loop.
//!
//! `parse` is all-or-nothing, like the cursor it reads through: on every error, its own
//! validation errors included, `cursor.position` is exactly where `parse` found it.

const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const Cursor = gguf_cursor.Cursor;

/// Every way `parse` can fail: the cursor's failures (notably `error.Truncated`) plus the
/// header's own. Corrupt input is an error, never an assertion.
pub const Error = gguf_cursor.Error || error{
    InvalidMagic,
    UnsupportedVersion,
    TooManyTensors,
    TooManyMetadata,
};

/// The four bytes "GGUF" as a little-endian `u32`, the value `docs/GGUF.md` states.
pub const magic_gguf: u32 = 0x46554747;

/// The only GGUF version this runtime reads. Version 1 and 2 files are refused outright.
pub const version_supported: u32 = 3;

/// Length of the fixed header. Units: bytes.
pub const header_size_bytes: u64 = 4 + 4 + 8 + 8;

/// Most tensors one shard may declare. Our model has 1,223 in shard 1 and 1 in shard 2.
pub const tensor_count_max: u64 = 4096;

/// Most metadata entries one shard may declare. Our model has 67 in shard 1 and 3 in shard 2.
pub const metadata_count_max: u64 = 1024;

comptime {
    // The constant really is the bytes "GGUF" read little-endian, not a mistyped number.
    assert(magic_gguf == std.mem.readInt(u32, "GGUF"[0..4], .little));
    // The size is the sum of the fields `parse` reads: magic, version, two u64 counts.
    assert(header_size_bytes == 4 + 4 + 8 + 8);
    // The limits have to cover the model this runtime is built for (docs/GGUF.md).
    assert(tensor_count_max > 1223);
    assert(metadata_count_max > 67);
}

/// A parsed and validated header. `version` is always `version_supported`; the two counts are
/// always within their maxima, which is what lets callers loop over them safely.
pub const Header = struct {
    version: u32,
    tensor_count: u64,
    metadata_count: u64,
};

/// Reads the 24-byte header at `cursor.position` and validates it. The fields are checked in the
/// order the file holds them, so the reported error is the first broken field, not an arbitrary
/// one.
pub fn parse(cursor: *Cursor) Error!Header {
    const before: u64 = cursor.position;
    // One mechanism makes the whole parse all-or-nothing, for the cursor's errors and ours alike:
    // nothing a failed parse read is left consumed, so a caller may reuse the cursor unchanged.
    errdefer {
        assert(cursor.position >= before); // The cursor moves forward only.
        cursor.position = before;
    }

    const magic = try cursor.read_u32();
    const version = try cursor.read_u32();
    const tensor_count = try cursor.read_u64();
    const metadata_count = try cursor.read_u64();
    assert(cursor.position == before + header_size_bytes); // Four fields, no more and no less.

    // Negative space: a header that is not ours is an error, and `errdefer` rewinds the cursor.
    if (magic != magic_gguf) return error.InvalidMagic;
    if (version != version_supported) return error.UnsupportedVersion;
    if (tensor_count > tensor_count_max) return error.TooManyTensors;
    if (metadata_count > metadata_count_max) return error.TooManyMetadata;

    const header: Header = .{
        .version = version,
        .tensor_count = tensor_count,
        .metadata_count = metadata_count,
    };
    // Positive space: what leaves this function is inside the bounds callers loop over.
    assert(header.version == version_supported);
    assert(header.tensor_count <= tensor_count_max);
    assert(header.metadata_count <= metadata_count_max);
    return header;
}

/// Test helper: the `header_size_bytes` header bytes for these field values, little-endian.
fn write_header(
    target: []u8,
    magic: u32,
    version: u32,
    tensor_count: u64,
    metadata_count: u64,
) void {
    assert(target.len >= header_size_bytes); // Precondition: room for a whole header.
    std.mem.writeInt(u32, target[0..4], magic, .little);
    std.mem.writeInt(u32, target[4..8], version, .little);
    std.mem.writeInt(u64, target[8..16], tensor_count, .little);
    std.mem.writeInt(u64, target[16..24], metadata_count, .little);
    // Paired: the field at offset 0 decodes back to what was just encoded.
    assert(std.mem.readInt(u32, target[0..4], .little) == magic);
}

test "valid header, built byte by byte, parses and consumes exactly 24 bytes" {
    const bytes = [_]u8{
        'G', 'G', 'U', 'F', // magic, the four bytes "GGUF"
        0x03, 0x00, 0x00, 0x00, // version 3
        0xc7, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // tensor_count 1223, shard 1
        0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // metadata_count 67, shard 1
        0x2a, // the first byte past the header, which this parse must not consume
    };
    comptime {
        assert(bytes.len == header_size_bytes + 1); // The literal is one header plus one byte.
    }

    var cursor: Cursor = .{ .bytes = &bytes, .position = 0 };
    const header = try parse(&cursor);

    try std.testing.expectEqual(version_supported, header.version);
    try std.testing.expectEqual(@as(u64, 1223), header.tensor_count);
    try std.testing.expectEqual(@as(u64, 67), header.metadata_count);
    // A header read consumes its own length and no more, whatever the counts say.
    try std.testing.expectEqual(header_size_bytes, cursor.position);
}

test "counts exactly at their maxima parse, and zero counts parse too" {
    var buffer: [header_size_bytes]u8 = undefined;

    // The maximum itself is legal: the limits are "over a limit", not "at".
    write_header(&buffer, magic_gguf, version_supported, tensor_count_max, metadata_count_max);
    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    const at_max = try parse(&cursor);
    try std.testing.expectEqual(tensor_count_max, at_max.tensor_count);
    try std.testing.expectEqual(metadata_count_max, at_max.metadata_count);
    try std.testing.expectEqual(header_size_bytes, cursor.position);

    // There is no lower bound: an empty shard is a header like any other.
    write_header(&buffer, magic_gguf, version_supported, 0, 0);
    cursor.position = 0;
    const at_zero = try parse(&cursor);
    try std.testing.expectEqual(@as(u64, 0), at_zero.tensor_count);
    try std.testing.expectEqual(@as(u64, 0), at_zero.metadata_count);
    try std.testing.expectEqual(header_size_bytes, cursor.position);
}

test "wrong magic is rejected and consumes nothing" {
    // 0x47475546 is "GGUF" written big-endian, the byte order a GGUF v1 file used; the other
    // two are our magic with one byte altered, so a near miss is still refused.
    for ([_]u32{ 0x0000_0000, 0x4747_5546, 0x4655_4746, 0x4655_4754 }) |magic| {
        assert(magic != magic_gguf); // Negative space: none of these is our magic.
        var buffer: [header_size_bytes]u8 = undefined;
        write_header(&buffer, magic, version_supported, 1223, 67);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        try std.testing.expectError(error.InvalidMagic, parse(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // The failed read is undone.
    }
}

test "version 2 and every other version are rejected" {
    for ([_]u32{ 0, 1, 2, 4, 255, std.math.maxInt(u32) }) |version| {
        assert(version != version_supported);
        var buffer: [header_size_bytes]u8 = undefined;
        write_header(&buffer, magic_gguf, version, 1223, 67);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        try std.testing.expectError(error.UnsupportedVersion, parse(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
}

test "tensor_count one over its maximum is rejected" {
    for ([_]u64{ tensor_count_max + 1, 1_000_000, std.math.maxInt(u64) }) |tensor_count| {
        assert(tensor_count > tensor_count_max);
        var buffer: [header_size_bytes]u8 = undefined;
        write_header(&buffer, magic_gguf, version_supported, tensor_count, 67);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        try std.testing.expectError(error.TooManyTensors, parse(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
    // maxInt(u64) is the overflow negative too: a hostile count is refused as itself, never
    // wrapped into a small one by arithmetic.
}

test "metadata_count one over its maximum is rejected" {
    for ([_]u64{ metadata_count_max + 1, 100_000, std.math.maxInt(u64) }) |metadata_count| {
        assert(metadata_count > metadata_count_max);
        var buffer: [header_size_bytes]u8 = undefined;
        // tensor_count sits exactly at its own maximum, so only the second count can fail.
        write_header(&buffer, magic_gguf, version_supported, tensor_count_max, metadata_count);

        var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
        try std.testing.expectError(error.TooManyMetadata, parse(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
}

test "the two count limits are the literals 4096 and 1024" {
    // The two maxima as literal numbers, not as the constants. A `limit` mutant moves a constant
    // (`pub const tensor_count_max: u64 = 4096` becoming 4097) and every test that reads the
    // constant follows it; only a literal number pins where the limit sits. The pair of numbers
    // also pins *which* limit belongs to which field: 4096 tensors with 1024 KV pairs is the
    // widest legal header, and those two numbers with the fields exchanged are not. Both limits
    // are arithmetic on `maxInt(u32)`: tensors at 4_294_967_296 / 1_048_576 = 4096, metadata at
    // 4_294_967_296 / 4_194_304 = 1024.
    const tensors_at_max: u64 = 4096; // 4_294_967_296 / 1_048_576
    const metadata_at_max: u64 = 1024; // 4_294_967_296 / 4_194_304

    var buffer: [header_size_bytes]u8 = undefined;
    write_header(&buffer, magic_gguf, version_supported, tensors_at_max, metadata_at_max);
    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    const at_max = try parse(&cursor);
    try std.testing.expectEqual(@as(u64, 4096), at_max.tensor_count);
    try std.testing.expectEqual(@as(u64, 1024), at_max.metadata_count);

    // One past each maximum, the other count still sitting at its own.
    const tensors_one_past: u64 = 4097;
    const metadata_one_past: u64 = 1025;

    write_header(&buffer, magic_gguf, version_supported, tensors_one_past, metadata_at_max);
    cursor.position = 0;
    try std.testing.expectError(error.TooManyTensors, parse(&cursor));

    write_header(&buffer, magic_gguf, version_supported, tensors_at_max, metadata_one_past);
    cursor.position = 0;
    try std.testing.expectError(error.TooManyMetadata, parse(&cursor));

    // The wrong-operand pair. The same two numbers with the fields exchanged are legal (the
    // parse above takes 4096 tensors with 1024 KV pairs), while 1024 tensors with 4096 KV pairs
    // is refused as `TooManyMetadata`. A parse that compared the tensor count against
    // `metadata_count_max`, or the KV count against `tensor_count_max`, refuses the legal pair
    // and reads this one.
    const tensors_at_metadata_max: u64 = 1024;
    const metadata_at_tensor_max: u64 = 4096;

    write_header(
        &buffer,
        magic_gguf,
        version_supported,
        tensors_at_metadata_max,
        metadata_at_tensor_max,
    );
    cursor.position = 0;
    try std.testing.expectError(error.TooManyMetadata, parse(&cursor));
}

test "the first broken field is the one reported" {
    var buffer: [header_size_bytes]u8 = undefined;

    // Everything wrong at once: the magic is the first field, so the magic is what is reported.
    write_header(&buffer, 0x0000_0000, 0, tensor_count_max + 1, metadata_count_max + 1);
    var cursor: Cursor = .{ .bytes = &buffer, .position = 0 };
    try std.testing.expectError(error.InvalidMagic, parse(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // The magic is valid now and everything after it is broken: version is the next field, so
    // version is the one named.
    write_header(&buffer, magic_gguf, 2, tensor_count_max + 1, metadata_count_max + 1);
    cursor.position = 0;
    try std.testing.expectError(error.UnsupportedVersion, parse(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // Both counts are over: tensor_count comes first in the file, so it is the one named.
    const over_tensors: u64 = tensor_count_max + 1;
    const over_metadata: u64 = metadata_count_max + 1;
    write_header(&buffer, magic_gguf, version_supported, over_tensors, over_metadata);
    cursor.position = 0;
    try std.testing.expectError(error.TooManyTensors, parse(&cursor));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);
}

test "header truncated inside each field is rejected and consumes nothing" {
    var buffer: [header_size_bytes]u8 = undefined;
    write_header(&buffer, magic_gguf, version_supported, 1223, 67);

    // 0-3 cut the magic, 4-7 the version, 8-15 tensor_count, 16-23 metadata_count.
    for ([_]u64{ 0, 1, 3, 4, 7, 8, 15, 16, 23 }) |length| {
        assert(length < header_size_bytes);
        var cursor: Cursor = .{ .bytes = buffer[0..length], .position = 0 };
        try std.testing.expectError(error.Truncated, parse(&cursor));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }

    // A header that does not start at offset 0 rewinds to where the parse started, not to 0.
    var padded: [header_size_bytes + 6]u8 = undefined;
    write_header(padded[6..], magic_gguf, version_supported, 1223, 67);
    var cursor: Cursor = .{ .bytes = &padded, .position = 6 };
    const header = try parse(&cursor);
    try std.testing.expectEqual(@as(u64, 1223), header.tensor_count);
    try std.testing.expectEqual(@as(u64, 6) + header_size_bytes, cursor.position);

    // One byte short of metadata_count: the cursor goes back to 6, the parse's own start.
    var short: Cursor = .{ .bytes = padded[0 .. padded.len - 1], .position = 6 };
    try std.testing.expectError(error.Truncated, parse(&short));
    try std.testing.expectEqual(@as(u64, 6), short.position);
}
