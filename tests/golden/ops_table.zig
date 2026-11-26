//! The golden op set of `tests/golden/ops/` in one table: one row per op file, holding the name
//! the generated README gives that file, the case kind its cases declare (null for a file of the
//! case framing, whose header names a tensor format instead), the file's bytes and the length they
//! were measured at. A new golden op is a row here and a name in `tests/golden/gen/run.sh`'s
//! `ops_gen` list -- a row in `build.zig`'s `golden_modules` once the op has a test file of its
//! own -- and no edit to `ops_test.zig` or `sample.zig`: that test file walks this table for the
//! lengths, the byte budget and the README needles, and `sample.zig` reads from it every case
//! kind a reader asks a file for. A row moves this file's own two pins, the byte total and the
//! sentence that states it, and the generated README's sentence with them. Four of the rows are
//! embedded a second time, by `compare.zig` for the three it keeps as one group and by
//! `hc_mix_test.zig` for its own, because the tests that concatenate those bytes with `++` need
//! the array `@embedFile` gives and not the slice this table holds. `total_sentence` is the byte
//! total as the generated README states it, built from these lengths; `run.sh` sums the same
//! files with `wc -c`, and the test that looks for the sentence ties the two sums together.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectStringEqual = std.testing.expectEqualStrings;

/// One golden op file. `file` is its name inside `tests/golden/ops/` and the name the generated
/// README gives it; `op_id` is the case kind its header declares, or null when the file is of the
/// case framing, whose first header field is a ggml type id and prices its sections; `bytes` are
/// the file's bytes as embedded, and `file_bytes` the length they were measured at.
pub const Entry = struct {
    file: []const u8,
    op_id: ?u32,
    bytes: []const u8,
    file_bytes: u64, // units: bytes, measured from the generated file
};

/// The bytes of `tests/golden/ops/<name>`, embedded relative to this file.
fn embed(comptime name: []const u8) []const u8 {
    return @embedFile("ops/" ++ name);
}

/// The set, in the order `tests/golden/gen/run.sh`'s `ops_gen` list builds the generators: the
/// three files of the case framing first, then the six of the second framing, then the one file of
/// the third, whose case kind is the number above the six.
pub const entries = blk: {
    const spec = [_]struct { file: []const u8, op_id: ?u32, file_bytes: u64 }{
        .{ .file = "rms_norm.bin", .op_id = null, .file_bytes = 30_736 },
        .{ .file = "matvec.bin", .op_id = null, .file_bytes = 229_840 },
        .{ .file = "swiglu.bin", .op_id = null, .file_bytes = 7_696 },
        .{ .file = "mrope.bin", .op_id = 0, .file_bytes = 213_152 },
        .{ .file = "router.bin", .op_id = 1, .file_bytes = 4_288 },
        .{ .file = "conv1d.bin", .op_id = 2, .file_bytes = 9_248 },
        .{ .file = "gdn_step.bin", .op_id = 3, .file_bytes = 1_589_376 },
        .{ .file = "dense_attn.bin", .op_id = 4, .file_bytes = 307_380 },
        .{ .file = "hc_mix.bin", .op_id = 5, .file_bytes = 445_528 },
        .{ .file = "ple_rows.bin", .op_id = 6, .file_bytes = 2_440 },
    };
    var table: [spec.len]Entry = undefined;
    for (&table, spec) |*entry, one| {
        entry.* = .{
            .file = one.file,
            .op_id = one.op_id,
            .bytes = embed(one.file),
            .file_bytes = one.file_bytes,
        };
    }
    break :blk table;
};

/// The row the lookups answer with when no row of `entries` names the file they were given: no
/// name, no case kind, no bytes, and a stated length equal to the length of those bytes.
const no_row: Entry = .{ .file = "", .op_id = null, .bytes = &.{}, .file_bytes = 0 };

/// The case kind `op_id_of` answers with for a file the table has no row for. Units: none. No case
/// header holds it: the kinds the set declares run up from 0, and this is above every one of them,
/// so a reader handed it reads no case of any file -- `sample.read_op_case` compares the first
/// field of a header with the id the caller names and answers `UnknownOp` when the two differ.
pub const op_id_absent: u32 = std.math.maxInt(u32);

/// The row of the golden file named `name`, or `no_row` when the table holds no such row. The
/// sentinel keeps every lookup total, so the tests below pin what a name outside the set gives
/// instead of the build failing on it.
pub fn entry_of(comptime name: []const u8) Entry {
    for (entries) |item| if (std.mem.eql(u8, item.file, name)) return item;
    return no_row;
}

/// The case kind the table records for `name`: the value every case of that file declares in the
/// first field of its header. `op_id_absent` for a file of the case framing, which declares no case
/// kind, and for a name the table has no row for.
pub fn op_id_of(comptime name: []const u8) u32 {
    return entry_of(name).op_id orelse op_id_absent;
}

/// The bytes of the golden file named `name`, as embedded by this table; empty for a name the table
/// has no row for.
pub fn bytes_of(comptime name: []const u8) []const u8 {
    return entry_of(name).bytes;
}

/// Bytes over every file of the table together. Units: bytes. Summed from the embedded lengths,
/// which the tests pin to the lengths each row records, so it is the number `run.sh` arrives at
/// when it sums the sizes of the files it has just written.
pub const total_bytes: u64 = sum: {
    var total: u64 = 0;
    for (entries) |item| total += item.bytes.len;
    break :sum total;
};

/// The sentence the generated README records for that total, spelled with the plain decimal digits
/// `run.sh` prints, and with the file count of this table. One owner for the number on the Zig
/// side: the tests that check the README look for this sentence.
pub const total_sentence = std.fmt.comptimePrint(
    "The {d} .bin files this run writes cost {d} bytes in all.",
    .{ entries.len, total_bytes },
);

test "the table holds each file once, at its own length and case kind, and sums them" {
    // The seven kinds the set declares are each asked for by name, three of them by
    // `sample.zig` and the rest by name in `tests/golden/ops_test.zig`, so every spelling
    // agrees.
    // are asked for the same way. So a reader that names a file with no row here gets the sentinel
    // pinned below rather than a build failure. The three files of the case framing declare
    // no kind at all, and their lengths are stated a second time in the table `compare.zig` keeps.
    try expectEqual(@as(u32, 0), op_id_of("mrope.bin"));
    try expectEqual(@as(u32, 5), op_id_of("hc_mix.bin"));
    try expectEqual(@as(u32, 6), op_id_of("ple_rows.bin"));
    try expectEqual(@as(u32, op_id_absent), op_id_of("rms_norm.bin"));
    try expectEqual(@as(u64, 30_736), bytes_of("rms_norm.bin").len);
    try expectEqual(@as(u64, 445_528), bytes_of("hc_mix.bin").len);
    try expectEqual(@as(u64, 2_440), bytes_of("ple_rows.bin").len);
    // What a name outside the set gives: the empty row, and a case kind no header can hold. The
    // empty row stays self-consistent, its stated length being the length of its bytes.
    try expectStringEqual("", entry_of("no_such_op.bin").file);
    try expectEqual(@as(u32, op_id_absent), op_id_of("no_such_op.bin"));
    try expect(bytes_of("no_such_op.bin").len == 0); // the absent row holds no bytes
    try expectEqual(@as(u64, no_row.bytes.len), no_row.file_bytes);
    // The table is the whole set: the byte total is the sum of the rows, and the sentence the
    // generated document carries states that sum for that count of files.
    try expectEqual(@as(u64, 2_839_684), total_bytes);
    try expectStringEqual(
        "The 10 .bin files this run writes cost 2839684 bytes in all.",
        total_sentence,
    );
    for (entries, 0..) |one, index| {
        assert(one.bytes.len == one.file_bytes); // the row and its embedded file agree
        assert(one.bytes.len > 0); // an empty file would hold no op at all
        for (entries[index + 1 ..]) |other| {
            try expect(!std.mem.eql(u8, one.file, other.file)); // a name picks one row
            try expect(one.file_bytes != other.file_bytes); // and so does its length
            if (one.op_id != null and other.op_id != null) {
                // Two rows sharing a case kind would let a reader that asks for one file accept
                // the bytes of the other.
                try expect(one.op_id.? != other.op_id.?);
            }
        }
    }
}
