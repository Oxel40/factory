//! The capture writers the `forward` tests share: the capture directory with its
//! digest list, and the single files (residual, stage, routing, node index) the refusals
//! under test read. The digest list is written here, checksum and all, because the refusals
//! are that list's.

const std = @import("std");
const assert = std.debug.assert;

const model_forward = @import("../model/forward.zig");
const model_reference = @import("../model/reference.zig");

const report_module = @import("report.zig"); // the checkpoint records and the line each one prints

const Writer = std.Io.Writer;
const write_report = report_module.write_report;

/// Test helper: a captured directory in `tmp` -- `hc_init.bin` holding `row` repeated `streams`
/// times, a `tokens.txt` holding `token`, and the digest list over those two files, written as
/// `sha256sum` writes it. Each row hashes the bytes this helper really writes, so a test that asks
/// for a refusal asks about the file's content, not about a digest that stopped matching.
pub fn write_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    row: []const f32,
    streams: u64,
    token: u64,
) !void {
    var values: [16]f32 = @splat(0); // the widest capture a test below builds: 4 values, 4 streams
    const width: u64 = @as(u64, row.len) * streams;
    assert(width <= values.len); // Precondition: the fixture's own buffer holds the capture
    assert(@as(u64, row.len) > 0); // an empty row leaves the streams nothing to compare
    assert(streams >= 1); // a capture of no streams holds no values for the report to read

    var stream: u64 = 0;
    while (stream < streams) : (stream += 1) {
        @memcpy(values[@intCast(stream * row.len)..][0..@intCast(row.len)], row);
    }

    var bytes: [16 * 4]u8 = undefined;
    const file_bytes: []u8 = bytes[0..@intCast(width * 4)];
    for (values[0..@intCast(width)], 0..) |value, at| {
        std.mem.writeInt(u32, file_bytes[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }

    var token_buffer: [32]u8 = undefined;
    const token_text: []const u8 = std.fmt.bufPrint(&token_buffer, "{d}\n", .{token}) catch
        unreachable; // 20 digits and a newline fit the buffer above

    var residual_digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(file_bytes, &residual_digest, .{});
    var token_digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(token_text, &token_digest, .{});
    var list_buffer: [512]u8 = undefined;
    const list: []const u8 = std.fmt.bufPrint(
        &list_buffer,
        "{x}  ./{s}\n{x}  ./{s}\n",
        .{
            residual_digest,
            model_reference.residual_first_name,
            token_digest,
            model_reference.token_list_name,
        },
    ) catch unreachable; // two rows of 88 bytes each, and the buffer above is 512

    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.residual_first_name,
        .data = file_bytes,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.checksum_list_name,
        .data = list,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.token_list_name,
        .data = token_text,
    });
}

/// Test helper: the report into a captured list, the way `run` hands it to standard output.
pub fn capture(alloc: std.mem.Allocator, captured: *std.ArrayList(u8)) !Writer {
    // A writer over an `ArrayList` fills the capacity it is handed and reports a short write as
    // `WriteFailed`, so the list gets room for more than the longest report before the first write.
    assert(captured.items.len == 0); // a fresh capture, or the bytes below are not the whole report
    try captured.ensureTotalCapacity(alloc, 4096);
    assert(captured.capacity >= 4096); // room past the longest report the writer can produce
    return Writer.fromArrayList(captured);
}

// One route line per block, after `input` and before that block's line: the ids the block's
// gating kept, `x`-joined, and their count after ` x `.
/// The whole text of the smallest report: an input line, one route line, one layer line, a logits
/// line.
pub const report_lines: []const u8 =
    "input max_abs 0e0 rel_l2 0e0\nffn 0 route 9 x 1 match\nlayer 0 missing\nlogits missing\n";

/// The line `write_report` writes for a capture it refuses: the command's name, the file, the tag.
pub const refusal_text: []const u8 = "forward: hc_init.bin: ChecksumMismatch\n";

/// Test helper: `values` as the little-endian f32 bytes a residual file holds, into `out`.
fn residual_file_bytes(values: []const f32, out: []u8) []const u8 {
    assert(@as(u64, out.len) == @as(u64, values.len) * 4); // Precondition: four bytes per value
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, out[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    return out;
}

/// Test helper: the capture's residual after block `block`, written as the reference names it.
pub fn write_layer_residual(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    block: u64,
    values: []const f32,
) !void {
    var name_buffer: [model_reference.residual_name_bytes_max]u8 = undefined;
    var bytes: [16 * 4]u8 = undefined; // the widest residual a test below writes: 16 values
    const width: u64 = @as(u64, values.len) * 4; // four bytes per value
    assert(width <= bytes.len); // the comment above prices the widest table below
    assert(values.len >= 1); // an empty residual would write a file that compares nothing
    const file_bytes: []const u8 = residual_file_bytes(values, bytes[0..width]);
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.Reference.residual_name(&name_buffer, block),
        .data = file_bytes,
    });
}

/// Test helper: one capture file named `name`, holding `values` as f32 little-endian. Used for the
/// PLE stage files, whose names the reference builds rather than the caller.
pub fn write_stage_file(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    name: []const u8,
    values: []const f32,
) !void {
    var bytes: [16 * 4]u8 = undefined; // the widest stage row a test below writes: 16 values
    assert(values.len * 4 <= bytes.len); // the buffer above is the widest table below
    assert(values.len >= 1); // an empty file would compare nothing
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, bytes[at * 4 ..][0..4], @bitCast(value), .little);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = bytes[0 .. values.len * 4] });
}

/// Test helper: the experts block `block`'s gate kept, as `ffn_moe_topk-<block>.bin`: one signed
/// 32-bit id per expert, little-endian, in the order the gate wrote them.
pub fn write_routing(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    block: u64,
    ids: []const u32,
) !void {
    var name_buffer: [model_reference.routing_name_bytes_max]u8 = undefined;
    var bytes: [4 * 3]u8 = undefined; // the widest route a test below writes: three experts
    const width: u64 = @as(u64, ids.len) * 4; // four bytes per id
    assert(width <= bytes.len); // the comment above prices the widest route below
    assert(ids.len >= 1); // an empty route would write a file that compares nothing
    for (ids, 0..) |expert, at| {
        std.mem.writeInt(
            i32,
            bytes[@intCast(at * 4)..][0..4],
            @bitCast(expert), // the id's bit pattern, so a test can write one no expert has
            .little,
        );
    }
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.Reference.routing_name(&name_buffer, block),
        .data = bytes[0..width],
    });
}

/// Test helper: the digest list over `names`, each row hashed from the bytes the capture directory
/// already holds, replacing the list `write_capture` wrote. The files are read back rather than
/// re-encoded, so a digest always describes the bytes on disk.
pub fn write_digest_list(io: std.Io, tmp: *std.testing.TmpDir, names: []const []const u8) !void {
    // A row is 64 hex digits, two spaces, the name and a newline; the longest name these tests
    // write is `ple_query_normed-1.bin` at 22, so 100 bytes per row is a row and no half-row.
    var list_buffer: [100 * 17]u8 = undefined;
    assert(names.len <= 17); // the buffer above is priced for seventeen rows
    var end: u64 = 0;
    for (names) |name| {
        // The widest residual the command reads at all, in bytes: no capture file these tests
        // write is wider, so this read never truncates one.
        const read_limit: u64 = @sizeOf(f32) * model_forward.residual_elements_max;
        const bytes: []u8 = try tmp.dir.readFileAlloc(
            io,
            name,
            std.testing.allocator,
            .limited(read_limit),
        );
        defer std.testing.allocator.free(bytes);
        var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        const row: []const u8 = std.fmt.bufPrint(
            list_buffer[@intCast(end)..],
            "{x}  ./{s}\n",
            .{ digest, name },
        ) catch unreachable; // the buffer above is priced for one row per name
        end += @intCast(row.len);
    }
    assert(end <= list_buffer.len); // every row the names built fit one buffer
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.checksum_list_name,
        .data = list_buffer[0..@intCast(end)],
    });
}

/// Test helper: one row of a capture's `nodes/index.tsv`: the file the row names and how many f32
/// values that file holds -- the width the walk compares a buffer against.
pub const Node_row = struct {
    name: []const u8,
    elements: u64, // units: f32 values the node's file holds
};

/// The widest node file a test writes, and the most rows a test writes: the buffers below are
/// priced for this many of each, and the walk reads a node file of any width the index prices.
const node_rows_max: u64 = 16;
const node_elements_max: u64 = 8;

/// Test helper: the `nodes/` directory of a capture that recorded the tensors its graph computed:
/// one row of `nodes/index.tsv` per row of `rows`, in that order, each node a file of its own
/// `elements` f32 values, and `nodes/SHA256SUMS` holding the digest of each of those files under
/// its bare name. The values of one node file are a run of its own, so two nodes of the same width
/// hold different bytes and a walk that compared a node with another node's buffer meets values the
/// file under its own name does not hold. A capture with no nodes recorded gets no directory.
pub fn write_node_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    rows: []const Node_row,
) !void {
    assert(rows.len > 0); // a test that names no node writes no node directory
    assert(rows.len <= node_rows_max); // the buffers below are priced for this many rows
    var widest: u64 = 0; // units: f32 values of the widest node file written below
    for (rows) |row| widest = @max(widest, row.elements);
    assert(widest <= node_elements_max); // and for a file this wide
    try tmp.dir.createDirPath(io, model_reference.node_dir_name);

    var index_buffer: [node_rows_max * 64]u8 = undefined; // one index row per name
    var sums_buffer: [node_rows_max * 128]u8 = undefined; // one digest row per name
    var index_end: u64 = 0;
    var sums_end: u64 = 0;
    for (rows, 0..) |row, at| {
        var values: [node_elements_max]f32 = undefined;
        var bytes: [node_elements_max * 4]u8 = undefined;
        const file_bytes: []const u8 = bytes[0..@intCast(row.elements * 4)]; // four bytes a value
        for (values[0..@intCast(row.elements)], 0..) |*value, value_at| {
            // A run of its own, and different for every row: a node compared with another node's
            // buffer meets values no capture file holds.
            value.* = @floatFromInt(at * node_elements_max + value_at + 1);
            std.mem.writeInt(
                u32,
                bytes[@intCast(value_at * 4)..][0..4],
                @bitCast(value.*),
                .little,
            );
        }
        const index_row: []const u8 = std.fmt.bufPrint(
            index_buffer[@intCast(index_end)..],
            "{s}\tf32\t{d}\t1\t1\t1\n",
            .{ row.name, row.elements },
        ) catch unreachable; // a name of this length and four small extents
        index_end += @intCast(index_row.len);

        var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(file_bytes, &digest, .{});
        const sum_row: []const u8 = std.fmt.bufPrint(
            sums_buffer[@intCast(sums_end)..],
            "{x}  ./{s}\n",
            .{ digest, row.name },
        ) catch unreachable; // the buffer above is priced for one row per name
        sums_end += @intCast(sum_row.len);

        var path: [64]u8 = undefined;
        const sub_path: []const u8 = std.fmt.bufPrint(
            &path,
            "{s}/{s}",
            .{ model_reference.node_dir_name, row.name },
        ) catch unreachable; // the node names below are shorter than the buffer
        try tmp.dir.writeFile(io, .{ .sub_path = sub_path, .data = file_bytes });
    }
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.node_index_name,
        .data = index_buffer[0..@intCast(index_end)],
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.node_checksum_list_name,
        .data = sums_buffer[0..@intCast(sums_end)],
    });
}

/// Test helper: `capture` and one line of the report through the allocator that the test below
/// fails one allocation at a time.
fn capture_with_allocator(allocator: std.mem.Allocator) !void {
    var captured: std.ArrayList(u8) = .empty;
    var writer: Writer = try capture(allocator, &captured);
    try writer.print("{s}", .{report_lines});
    try writer.flush();
    var printed: std.ArrayList(u8) = Writer.toArrayList(&writer);
    defer printed.deinit(allocator);
    try std.testing.expectEqualStrings(report_lines, printed.items);
}

test "every allocation of the capture writer failing is reported, and none of it leaks" {
    // The list's one reserve is the only allocation `capture` makes, so the checker fails that one
    // and no other, and the captured list must leave the allocator empty on every way out.
    try std.testing.checkAllAllocationFailures(std.testing.allocator, capture_with_allocator, .{});
}
