//! Fuzzing of the GGUF reader: what happens to each parser when the bytes it reads are not
//! something a person wrote. Five `std.testing.fuzz` tests drive the five entry points of this
//! area — the cursor's reads, `header.parse`, `metadata.parse_entry`, `tensor_info.parse` and
//! `gguf_file.parse` — with arbitrary bytes, and each asserts what must hold for *every* input:
//! the entry point answers with a value or an error and never panics, and a `Cursor` never ends
//! up past the end of the bytes it reads.
//!
//! The corpus is one valid GGUF file, written at compile time by this area's own writer
//! (`builder.zig`), sliced three ways so that every entry point has an entry shaped for *it*: the
//! whole file for `header.parse` and `gguf_file.parse`, the file from `header_size_bytes` on for
//! `metadata.parse_entry` (a stream of metadata entries, whose first key length is 20), and the
//! file from the first tensor info on for `tensor_info.parse`. The cursor reads the whole file
//! and that entry stream, whose first bytes are a `u64` string length it can answer.
//!
//! `std.testing.Smith` does not replay a corpus entry as verbatim bytes: it takes a little-endian
//! `u32` length from the entry's first four bytes and the payload from what follows, so every
//! entry here carries that prefix (`SmithEntry`), and an entry that was the raw file alone would
//! hand the parsers the file minus its magic. Each fuzz test then requires its own counter to
//! have moved (`cursor_string_hits` and friends): a corpus every input rejects replays green
//! while asserting nothing but the error paths. `zig build fuzz --fuzz=N` generates N inputs per
//! test on top of the corpus; that step needs `.use_llvm = true` in `build.zig`, because the
//! inputs only reach the parsers when the binary carries coverage counters.
//!
//! A finding here is a bug in a parser, never in this file: an input that panics says a bounds
//! check is missing or sits after the read it should guard, and the fix goes into the parser.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("builder.zig");
const gguf_cursor = @import("cursor.zig");
const gguf_file = @import("file.zig");
const gguf_header = @import("header.zig");
const gguf_metadata = @import("metadata.zig");
const gguf_tensor_info = @import("tensor_info.zig");

const Cursor = gguf_cursor.Cursor;
const Smith = std.testing.Smith;

/// A whole GGUF file, with how many of its bytes are the file, and where its first tensor info
/// starts. `bytes` is an array and not a slice because a container-scope `const` may not hold a
/// slice of the compile-time buffer that wrote it. Units: bytes.
const Seed = struct {
    bytes: [1024]u8 = undefined, // Room for the file below.
    len: u64 = 0, // The file itself: the length the writer returned.
    infos_start: u64 = 0, // The byte the first tensor info starts at.
};

/// Test helper: one valid GGUF file into `into`, written by this area's own writer: the three
/// metadata entries and the two tensors of `docs/GGUF.md`'s example, the same file that
/// `builder.zig` and `file.zig` build in their tests. Every `catch` here is a compile error
/// because the seed is written while the program is compiled: a seed the writer refuses is a
/// build failure, not a test failure.
fn write_seed(into: *Seed) void {
    const tokens = [_][]const u8{ "a", "bb", "ccc" };
    const weight_dimensions = [_]u64{ 256, 2 }; // one Q4_K block a row, 2 rows: 288 bytes
    const bias_dimensions = [_]u64{64}; // two Q8_0 blocks: 68 bytes
    // The data section the two tensors occupy, byte `i` holding `i + 1` truncated to `u8`.
    var data: [288 + 68]u8 = undefined;
    for (0..data.len) |index| data[index] = @truncate(index + 1);

    var builder: gguf_builder.Builder = gguf_builder.Builder.init(&into.bytes, 2, 3) catch
        @compileError("the seed file does not fit Seed.bytes");
    builder.add_string("general.architecture", "qwen4exp") catch
        @compileError("the seed's architecture entry does not fit");
    builder.add_u32("qwen4exp.block_count", 48) catch
        @compileError("the seed's block count entry does not fit");
    builder.add_string_array("tokenizer.ggml.tokens", &tokens) catch
        @compileError("the seed's token array does not fit");
    into.infos_start = builder.position; // the writer's own offset, where the infos begin
    builder.add_tensor("blk.weight", &weight_dimensions, .q4_k, 0) catch
        @compileError("the seed's first tensor info does not fit");
    builder.add_tensor("blk.bias", &bias_dimensions, .q8_0, 288) catch
        @compileError("the seed's second tensor info does not fit");
    const file: []const u8 = builder.finish(gguf_file.alignment_default, &data) catch
        @compileError("the seed's data section does not fit");
    into.len = @as(u64, file.len); // the writer's length, never a length counted by hand
}

/// The corpus seed: the file `write_seed` writes, built while the program is compiled.
const seed: Seed = build_seed: {
    var built: Seed = .{};
    write_seed(&built);
    break :build_seed built;
};

/// The longest input one fuzz test sees: four times the seed file, so a generated input can hold
/// it, cut it and repeat it. Units: bytes.
const input_bytes_max: u64 = 4 * seed.len;

/// One corpus entry in the shape `std.testing.Smith` reads one: a little-endian `u32` payload
/// length, then that many payload bytes (`sliceWeightedWithHash` in `std/testing/Smith.zig` takes
/// the length from the first four bytes and skips that many bytes of the entry to get to whatever
/// follows them). An entry that is a bare file would be read as a file missing its first four
/// bytes. Units: bytes.
const SmithEntry = struct {
    bytes: [4 + seed.bytes.len]u8 = undefined, // The prefix, then the payload.
    len: u64 = 0, // Prefix and payload together: the entry a fuzz test is handed.
};

/// Test helper: `payload` into `into`, behind the four-byte little-endian length Smith reads
/// first, and `into.len` set to the whole entry, prefix included. `payload` is a slice of the
/// seed file, and `SmithEntry.bytes` has room for a whole one plus the prefix.
fn write_smith_entry(into: *SmithEntry, payload: []const u8) void {
    const total: u64 = 4 + @as(u64, payload.len); // prefix plus payload
    std.mem.writeInt(u32, into.bytes[0..4], @intCast(payload.len), .little);
    @memcpy(into.bytes[4..total], payload);
    into.len = total;
}

/// The whole seed file, for `header.parse` and `gguf_file.parse`.
const corpus_file: SmithEntry = build_file: {
    var entry: SmithEntry = .{};
    write_smith_entry(&entry, seed.bytes[0..seed.len]);
    break :build_file entry;
};

/// The seed from its first metadata entry on: a metadata-entry stream, for `metadata.parse_entry`
/// and for the cursor's `read_string`, which answers at offset 0 of it.
const corpus_metadata: SmithEntry = build_metadata: {
    var entry: SmithEntry = .{};
    write_smith_entry(&entry, seed.bytes[gguf_header.header_size_bytes..seed.len]);
    break :build_metadata entry;
};

/// The seed from its first tensor info on: a tensor-info stream, for `tensor_info.parse`.
const corpus_tensor_info: SmithEntry = build_tensor_info: {
    var entry: SmithEntry = .{};
    write_smith_entry(&entry, seed.bytes[seed.infos_start..seed.len]);
    break :build_tensor_info entry;
};

/// The three entries, as `std.testing.fuzz` wants them: prefix included. Units: bytes.
const file_input: []const u8 = corpus_file.bytes[0..corpus_file.len];
const metadata_input: []const u8 = corpus_metadata.bytes[0..corpus_metadata.len];
const tensor_info_input: []const u8 = corpus_tensor_info.bytes[0..corpus_tensor_info.len];

/// Corpus anchors: how many inputs of each fuzz test reached the value path of the unit it drives
/// — the cursor's `read_string`, and each parser's success path. `std.testing.fuzz` replays the
/// corpus under `zig build test` and, under `zig build fuzz`, runs the corpus before the
/// generated inputs, so a counter that is still zero afterwards says the corpus never reached
/// that unit and the test has only ever exercised refusals. Container scope because the count is
/// what survives from one input to the next; each test asserts its own total after its `fuzz`.
var cursor_string_hits: u64 = 0;
var header_parse_hits: u64 = 0;
var metadata_entry_hits: u64 = 0;
var tensor_info_parse_hits: u64 = 0;
var file_parse_hits: u64 = 0;

comptime {
    // The corpus is not empty, so the replay under `zig build test` really parses a file.
    assert(seed.len > 0);
    // One input is long enough to hold a whole header, so the header test's positive space is
    // reachable at all.
    assert(input_bytes_max > gguf_header.header_size_bytes);
    // `sliceWithHash` bounds the length it will fill by a `u32`.
    assert(input_bytes_max < std.math.maxInt(u32));
    // Each entry really holds the unit its test parses, at the byte that unit reads first: the
    // file entry starts with the magic, the metadata entry with the first entry's key length, and
    // the tensor-info entry with the first info's name length. A slice one byte off, or a length
    // prefix of the wrong width, is caught here rather than by a green run that parsed nothing.
    assert(std.mem.eql(u8, corpus_file.bytes[4..8], "GGUF"));
    const entry_key_len: u64 = std.mem.readInt(u64, corpus_metadata.bytes[4..12], .little);
    const info_name_len: u64 = std.mem.readInt(u64, corpus_tensor_info.bytes[4..12], .little);
    assert(entry_key_len == 20); // the first entry's key, "general.architecture"
    assert(info_name_len == 10); // the first tensor info's name, "blk.weight"
}

/// One read of `Cursor`, as the fuzzer chooses it: every reader of `cursor.zig` plus `skip`, the
/// one whose length comes from the input rather than from the buffer.
const Operation = enum {
    u8,
    u16,
    u32,
    u64,
    i8,
    i16,
    i32,
    i64,
    f32,
    f64,
    boolean,
    string,
    skip,
};

/// Test helper: whether one read answered with a value rather than with an error. The parameter
/// is `anytype` because each reader has its own payload type, and a payload of one type cannot be
/// discarded into a declared `anyerror!void`.
fn answered(result: anytype) bool {
    if (result) |_| { // the payload itself is the parser's business, not this test's
        return true; // a value answered: the read consumed its width
    } else |_| {
        return false; // an error answered: the read consumed nothing
    }
}

/// Test helper: the cursor's rule, checked after every read of the cursor test. A read that
/// answered with a value consumed exactly `width` bytes; a read that answered with an error
/// consumed nothing at all, wherever in a read it failed; and either way `position` moved forward
/// and never past the end of `bytes`. `before + width` is formed only on the value path, where
/// the guard that let the read through already put those bytes inside `bytes`.
fn check_advance(
    cursor: *const Cursor,
    bytes: []const u8,
    before: u64,
    width: u64,
    value: bool,
) void {
    assert(cursor.position >= before); // forward only, whichever way the read answered
    assert(cursor.position <= @as(u64, bytes.len)); // the invariant, on every input
    if (value) {
        assert(cursor.position == before + width); // a value costs exactly its width
    } else {
        assert(cursor.position == before); // an error costs nothing
    }
}

/// Test helper: a parse that answered with an error left `position` exactly where it was. Every
/// parser of this area rewinds the cursor on its way out, so a refused record consumes nothing
/// and the caller may report it at that same offset.
fn check_refused(cursor: *const Cursor, before: u64) void {
    assert(cursor.position == before);
}

/// Test helper: `read_string` at the cursor's current position, and the two things it promises
/// when it answers: the cursor ends at `before + 8 + length`, and the bytes it returns are the
/// input's own rather than a copy.
fn check_string(cursor: *Cursor, bytes: []const u8, before: u64) void {
    const result = cursor.read_string();
    if (result) |value| {
        cursor_string_hits += 1; // the corpus reached a string the cursor could answer
        const width: u64 = 8 + @as(u64, value.len); // prefix and payload, together
        assert(cursor.position == before + width); // every byte of it consumed, no more
        assert(value.ptr == bytes[before + 8 ..].ptr); // borrowed from the caller's buffer
    } else |_| {
        check_refused(cursor, before); // a refused string consumed nothing
    }
}

/// Test helper: one read of `operation`, run at the cursor's current position.
fn read_one(cursor: *Cursor, smith: *Smith, bytes: []const u8, operation: Operation) void {
    const before: u64 = cursor.position;
    switch (operation) {
        .u8 => check_advance(cursor, bytes, before, 1, answered(cursor.read_u8())),
        .u16 => check_advance(cursor, bytes, before, 2, answered(cursor.read_u16())),
        .u32 => check_advance(cursor, bytes, before, 4, answered(cursor.read_u32())),
        .u64 => check_advance(cursor, bytes, before, 8, answered(cursor.read_u64())),
        .i8 => check_advance(cursor, bytes, before, 1, answered(cursor.read_i8())),
        .i16 => check_advance(cursor, bytes, before, 2, answered(cursor.read_i16())),
        .i32 => check_advance(cursor, bytes, before, 4, answered(cursor.read_i32())),
        .i64 => check_advance(cursor, bytes, before, 8, answered(cursor.read_i64())),
        .f32 => check_advance(cursor, bytes, before, 4, answered(cursor.read_f32())),
        .f64 => check_advance(cursor, bytes, before, 8, answered(cursor.read_f64())),
        .boolean => check_advance(cursor, bytes, before, 1, answered(cursor.read_bool())),
        .string => check_string(cursor, bytes, before),
        .skip => {
            // A length straight from the input, so a skip lands over, at and under the end of
            // the buffer rather than only inside it.
            const count: u64 = smith.valueWithHash(u64, 0);
            check_advance(cursor, bytes, before, count, answered(cursor.skip(count)));
        },
    }
}

/// Test helper: one input for the cursor: arbitrary bytes, then a walk of reads, one per byte of
/// the largest input. A read that fails does not advance the cursor, so a walk tied to the length
/// of the input is bounded without a limit of its own. Every input starts with one read of each
/// operation at offset 0, before the fuzzer's own sequence: a corpus replay's drawn operations
/// come out of the entry's bytes and are chosen to cover nothing, so this sweep is what pins each
/// arm of `read_one` to the corpus, and it runs each arm at offset 0, where every corpus entry
/// holds content this file knows.
fn fuzz_cursor(context: void, smith: *Smith) !void {
    _ = context;
    var buffer: [input_bytes_max]u8 = undefined;
    const length: u32 = smith.sliceWithHash(&buffer, 0);
    const bytes: []const u8 = buffer[0..length];
    var cursor: Cursor = .{ .bytes = bytes, .position = 0 };
    for (std.enums.values(Operation)) |operation| {
        cursor.position = 0; // the offset every corpus entry is known at
        read_one(&cursor, smith, bytes, operation);
    }
    for (0..input_bytes_max) |_| {
        const operation: Operation = smith.valueWithHash(Operation, 1);
        read_one(&cursor, smith, bytes, operation);
        assert(cursor.position <= @as(u64, bytes.len)); // the invariant, after every round
    }
}

/// Test helper: one input for `header.parse`: arbitrary bytes, read as a header from offset 0.
fn fuzz_header(context: void, smith: *Smith) !void {
    _ = context;
    var buffer: [input_bytes_max]u8 = undefined;
    const length: u32 = smith.sliceWithHash(&buffer, 0);
    const bytes: []const u8 = buffer[0..length];
    var cursor: Cursor = .{ .bytes = bytes, .position = 0 };
    const before: u64 = cursor.position;
    const result = gguf_header.parse(&cursor);
    if (result) |header| {
        header_parse_hits += 1; // the corpus reached a header this parser accepted
        assert(header.version == gguf_header.version_supported); // only one version parses
        assert(header.tensor_count <= gguf_header.tensor_count_max); // bounded before looping
        assert(header.metadata_count <= gguf_header.metadata_count_max); // and the other count
        assert(cursor.position == before + gguf_header.header_size_bytes); // no more, no less
    } else |_| {
        check_refused(&cursor, before); // the refused header consumed nothing
    }
}

/// Test helper: one input for `metadata.parse_entry`: arbitrary bytes, read as one entry from
/// offset 0.
fn fuzz_metadata(context: void, smith: *Smith) !void {
    _ = context;
    var buffer: [input_bytes_max]u8 = undefined;
    const length: u32 = smith.sliceWithHash(&buffer, 0);
    const bytes: []const u8 = buffer[0..length];
    var cursor: Cursor = .{ .bytes = bytes, .position = 0 };
    const before: u64 = cursor.position;
    const result = gguf_metadata.parse_entry(&cursor);
    if (result) |entry| {
        metadata_entry_hits += 1; // the corpus reached an entry this parser accepted
        assert(entry.key.len <= gguf_cursor.string_length_max); // the cursor's own bound
        assert(entry.key.ptr == bytes[before + 8 ..].ptr); // borrowed, never copied
        // A key prefix, a key, a type id and a value: 13 bytes is the shortest entry that can
        // parse at all, an empty key holding a one-byte value (`uint8`, `int8` or `bool`).
        assert(cursor.position >= before + 13);
    } else |_| {
        check_refused(&cursor, before); // the refused entry consumed nothing
    }
}

/// Test helper: one input for `tensor_info.parse`: arbitrary bytes, read as one tensor info from
/// offset 0, at the alignment `gguf_file.parse` hands it.
fn fuzz_tensor_info(context: void, smith: *Smith) !void {
    _ = context;
    var buffer: [input_bytes_max]u8 = undefined;
    const length: u32 = smith.sliceWithHash(&buffer, 0);
    const bytes: []const u8 = buffer[0..length];
    var cursor: Cursor = .{ .bytes = bytes, .position = 0 };
    const before: u64 = cursor.position;
    const result = gguf_tensor_info.parse(&cursor, gguf_file.alignment_default);
    if (result) |info| {
        tensor_info_parse_hits += 1; // the corpus reached an info this parser accepted
        assert(info.dimension_count >= 1); // `dimensions[0]` exists for a caller to multiply
        assert(info.dimension_count <= gguf_tensor_info.dimension_count_max); // and no slot is
        for (info.dimensions) |dimension| assert(dimension >= 1); // unreachable without a zero
        assert(info.offset % gguf_file.alignment_default == 0); // aligned as the file claims
        // name prefix + name + count + dimensions + type id + offset, exactly once each. The
        // count is widened before the multiply so `u64` does the arithmetic, not `u8`.
        const width: u64 = 8 + @as(u64, info.name.len) + 4 +
            @as(u64, info.dimension_count) * 8 + 4 + 8;
        assert(cursor.position == before + width);
        assert(cursor.position <= @as(u64, bytes.len)); // and still inside the input
    } else |_| {
        check_refused(&cursor, before); // the refused info consumed nothing
    }
}

/// Test helper: one input for `gguf_file.parse`: arbitrary bytes, read as a whole file. An error
/// is an acceptable answer, and `std.testing.allocator` fails the test if an input that parsed
/// leaks the two arrays the parse allocates — the corpus file parses, so it pays for them.
fn fuzz_file(context: void, smith: *Smith) !void {
    _ = context;
    var buffer: [input_bytes_max]u8 = undefined;
    const length: u32 = smith.sliceWithHash(&buffer, 0);
    const bytes: []const u8 = buffer[0..length];
    var file: gguf_file.File = gguf_file.parse(std.testing.allocator, bytes) catch return;
    defer gguf_file.deinit(&file, std.testing.allocator);
    file_parse_hits += 1; // the corpus reached a file this parser accepted

    assert(@as(u64, file.bytes.len) == @as(u64, bytes.len)); // the caller's buffer, not a copy
    assert(file.entries.len <= gguf_header.metadata_count_max); // the header's own counts
    assert(file.tensors.len <= gguf_header.tensor_count_max); // sized the arrays
    assert(file.alignment >= 1); // a divisor the parse refused to make zero
    assert(file.alignment <= gguf_file.alignment_max); // and the ceiling it refused to pass
    assert(file.data_start <= @as(u64, bytes.len)); // the data section starts inside the file
    for (file.entries) |entry| assert(entry.key.len <= gguf_cursor.string_length_max);
    for (file.tensors) |info| {
        // `check_data` walked these very infos during the parse, so this read is total for a
        // parsed file: an error here means the check and the reader disagree about one tensor.
        const data: []const u8 = gguf_file.tensor_data(&file, &info) catch unreachable;
        assert(data.len >= 1); // every parsed tensor holds at least one whole block
    }
}

test "fuzz the cursor's reads on arbitrary bytes" {
    // The whole file and the entry stream: the cursor reads both as a run of reads, and the
    // stream's first 8 bytes are a string length it answers.
    try std.testing.fuzz({}, fuzz_cursor, .{ .corpus = &.{ file_input, metadata_input } });
    try std.testing.expect(cursor_string_hits > 0); // the corpus held a string it answered
}

test "fuzz header.parse on arbitrary bytes" {
    try std.testing.fuzz({}, fuzz_header, .{ .corpus = &.{file_input} });
    try std.testing.expect(header_parse_hits > 0); // the corpus parsed as a header
}

test "fuzz metadata.parse_entry on arbitrary bytes" {
    try std.testing.fuzz({}, fuzz_metadata, .{ .corpus = &.{metadata_input} });
    try std.testing.expect(metadata_entry_hits > 0); // the corpus parsed as an entry
}

test "fuzz tensor_info.parse on arbitrary bytes" {
    try std.testing.fuzz({}, fuzz_tensor_info, .{ .corpus = &.{tensor_info_input} });
    try std.testing.expect(tensor_info_parse_hits > 0); // the corpus parsed as a tensor info
}

test "fuzz gguf file.parse on arbitrary bytes" {
    try std.testing.fuzz({}, fuzz_file, .{ .corpus = &.{file_input} });
    try std.testing.expect(file_parse_hits > 0); // the corpus parsed as a whole file
}
