//! `app forward --check DIR`: run the model as far as this build can, and compare what it produced
//! with the reference of `fitness/holistic/m3/README.md`, one line per checkpoint. The command
//! names the reference directory and no model, so `model_path` says which model the report is
//! about -- the same shard `fitness/holistic/m3/capture.sh` ran the reference on. Position 0 only:
//! one token, no state, and the residual before block 0.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_config = @import("../model/config.zig");
const model_forward = @import("../model/forward.zig");
const model_reference = @import("../model/reference.zig");
const model_testing = @import("../model/testing.zig"); // test-only: the config fixture
const model_weights = @import("../model/weights.zig");
const ops_compare = @import("../ops/compare.zig");

const Config = model_config.Config;
const ModelFiles = gguf_model.ModelFiles;
const Writer = std.Io.Writer;

/// The first shard of the model the reference was captured on. The command line names the reference
/// directory and no model, so this is where the report's model comes from, and it is the path
/// `fitness/holistic/m3/capture.sh` runs the reference on.
pub const model_path: []const u8 = "/home/erik/Documents/gits/Strata-data/models/IQ3_S/" ++
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";

/// The three checkpoint names the report prints. `layer` is the only one printed with a number.
const checkpoint_input: []const u8 = "input";
const checkpoint_layer: []const u8 = "layer";
const checkpoint_logits: []const u8 = "logits";

/// The command's two arguments after its name: the reference directory, and in the last slot the
/// flag that asks for one JSON object per line instead of the text line.
pub const Request = struct {
    reference: []const u8,
    json: bool,
};

/// One checkpoint's line, in whichever shape was asked for: both numbers when a comparison ran,
/// `missing` when the step that would produce this residual does not exist in this build. `block`
/// is the block number of a `layer` line and null for the two checkpoints that have none.
fn print_checkpoint(
    out: *Writer,
    json: bool,
    name: []const u8,
    block: ?u64,
    diff: ?ops_compare.Diff,
) !void {
    const carries_block: bool = std.mem.eql(u8, name, checkpoint_layer);
    assert((block != null) == carries_block); // only a layer line carries a block number
    assert(diff == null or diff.?.max_abs >= 0); // a printed distance is never negative
    if (json) {
        try out.print("{{\"checkpoint\":\"{s}\"", .{name});
        if (block != null) try out.print(",\"layer\":{d}", .{block.?});
        if (diff != null) {
            const numbers = diff.?;
            const form = ",\"max_abs\":{e},\"rel_l2\":{e}}}\n";
            try out.print(form, .{ numbers.max_abs, numbers.rel_l2 });
        } else {
            try out.print(",\"missing\":true}}\n", .{});
        }
        return;
    }
    if (block != null) {
        try out.print("{s} {d} ", .{ name, block.? });
    } else {
        try out.print("{s} ", .{name});
    }
    if (diff != null) {
        try out.print("max_abs {e} rel_l2 {e}\n", .{ diff.?.max_abs, diff.?.rel_l2 });
    } else {
        try out.writeAll("missing\n"); // the step is not here, so the numbers have no subject
    }
}

/// The whole report: the input checkpoint compared against the residual the capture holds before
/// block 0, then one line per block of the model, then the logits line. The block lines and the
/// logits line say `missing` -- no step of this build writes the residual the next checkpoint
/// reads -- and the input line is the one with numbers, unless the comparison refuses.
fn write_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    out: *Writer,
    json: bool,
    blocks: u64,
    given: []const f32,
    expected: []f32,
    refused: *Writer,
) !void {
    assert(given.len == expected.len); // both sides hold one wide residual, of one width
    reference.residual(io, gpa, model_reference.residual_first_name, expected) catch |err| {
        // The error tag says which check failed; the reader's trace says which file of the capture
        // it failed on. The name goes to the refusal writer, never the report: a broken capture
        // must not mix a half line in with the checkpoint lines.
        refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err }) catch return err;
        // Flushed here, before the error leaves: the caller prints nothing else, so a refusal line
        // still in the buffer at that point is a line the terminal never sees.
        refused.flush() catch return err;
        return err;
    };
    const input: ops_compare.Diff = try ops_compare.compare(expected, given);
    try print_checkpoint(out, json, checkpoint_input, null, input);

    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        try print_checkpoint(out, json, checkpoint_layer, block, null);
    }
    assert(block == blocks); // Postcondition: the walk ran one line for every block of the model
    try print_checkpoint(out, json, checkpoint_logits, null, null);
    // Printed here, and flushed here: a line still in the buffer when the command exits is lost.
    try out.flush();
}

/// `app forward --check DIR`: the report on standard output and the refusal line on standard
/// error, over the model `model_path`.
pub fn check(io: std.Io, gpa: std.mem.Allocator, request: Request) !void {
    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    var refused_buffer: [256]u8 = undefined; // one refusal line: a name and an error tag
    var stderr_file: std.Io.File.Writer = .init(.stderr(), io, &refused_buffer);
    try check_model(io, gpa, request, model_path, &stdout.interface, &stderr_file.interface);
}

/// The command with its model path and its two sinks named, so a test can hand it a capture and a
/// shard of its own. The digest list and the shards it opens are freed on every path out, the
/// refusal paths included; a reference that is not the capture -- a file of the wrong size, or
/// bytes that hash to something else -- refuses before anything prints.
fn check_model(
    io: std.Io,
    gpa: std.mem.Allocator,
    request: Request,
    model: []const u8,
    out: *Writer,
    refused: *Writer,
) !void {
    var dir: std.Io.Dir = try std.Io.Dir.cwd().openDir(io, request.reference, .{});
    defer dir.close(io);
    var reference: model_reference.Reference = try model_reference.open(io, gpa, dir);
    defer reference.deinit(gpa); // the digest list is the one allocation the reader holds
    const token: u64 = try reference.first_token(io, gpa);

    var files: ModelFiles = try gguf_model.open(io, gpa, model);
    defer gguf_model.close(&files, io);
    assert(files.shard_count >= 1); // a model that opened has its first shard in slot 0
    const config: Config = try model_config.from_metadata(&files.files[0]);

    var binder: model_weights.Binder = model_weights.Binder.init(&files, &config);
    const bound: model_weights.Model = try binder.bind_model();
    const embedding_width: u64 = bound.token_embd.info.dimensions[0];
    // the binder priced the embedding on the config, so the row it reads is the row of `hc_init`
    assert(embedding_width == config.embedding_length);

    const streams: u64 = @intCast(config.hyper_connection_count);
    const row: u64 = @intCast(config.embedding_length);
    const width: u64 = try model_forward.residual_width(row, streams);
    // 64 KiB each, on the stack: the widest residual either side can reach.
    var given_buffer: [model_forward.residual_elements_max]f32 = undefined;
    var expected_buffer: [model_forward.residual_elements_max]f32 = undefined;
    const given: []f32 = given_buffer[0..@intCast(width)];
    const expected: []f32 = expected_buffer[0..@intCast(width)];
    try model_forward.init_wide_residual(bound.token_embd, token, streams, given);

    // `write_report` flushes what it prints, and names the capture file it refused:
    // a buffered writer keeps its bytes in the process, and the command's exit does not.
    try write_report(
        io,
        gpa,
        &reference,
        out,
        request.json,
        @intCast(config.block_count),
        given,
        expected,
        refused,
    );
}

/// Test helper: a captured directory in `tmp` -- `hc_init.bin` holding `row` repeated `streams`
/// times, a `tokens.txt` holding `token`, and the digest list over those two files, written as
/// `sha256sum` writes it. Each row hashes the bytes this helper really writes, so a test that asks
/// for a refusal asks about the file's content, not about a digest that stopped matching.
fn write_capture(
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
fn capture(captured: *std.ArrayList(u8)) !Writer {
    // A writer over an `ArrayList` fills the capacity it is handed and reports a short write as
    // `WriteFailed`, so the list gets room for more than the longest report before the first write.
    assert(captured.items.len == 0); // a fresh capture, or the bytes below are not the whole report
    try captured.ensureTotalCapacity(std.testing.allocator, 4096);
    return Writer.fromArrayList(captured);
}

/// The whole text of the smallest report: an input line, one layer line, a logits line.
const report_lines: []const u8 = "input max_abs 0e0 rel_l2 0e0\nlayer 0 missing\nlogits missing\n";

/// The line `write_report` writes for a capture it refuses: the command's name, the file, the tag.
const refusal_text: []const u8 = "forward: hc_init.bin: ChecksumMismatch\n";

test "the report of a two-block model: input, two layers, logits" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

    var dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    defer dir.close(io);
    const alloc = std.testing.allocator;
    var reference: model_reference.Reference = try model_reference.open(io, alloc, dir);
    defer reference.deinit(alloc);

    // The same residual the capture holds, so the input line is a match of nothing against nothing.
    var expected: [16]f32 = @splat(0);
    const width: u64 = 16;
    const expected_row: []f32 = expected[0..@intCast(width)];
    try reference.residual(io, alloc, model_reference.residual_first_name, expected_row);

    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try write_report(io, alloc, &reference, &out, false, 2, expected_row, expected_row, &refused);
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator); // the capture buffer the writer grew
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    const written: []const u8 = list.items;
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\nlayer 0 missing\nlayer 1 missing\nlogits missing\n",
        written,
    );
}

test "the same report as one JSON object per line" {
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // A capture of four copies of 0, 0, 1, 0: its L2 norm is exactly 2, so one value off by 1
    // prints a relative error of exactly 0.5 and a largest difference of exactly 1.
    try write_capture(io, &tmp, &[_]f32{ 0, 0, 1, 0 }, 4, 7);

    var dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    defer dir.close(io);
    const alloc = std.testing.allocator;
    var reference: model_reference.Reference = try model_reference.open(io, alloc, dir);
    defer reference.deinit(alloc);

    var expected: [16]f32 = @splat(0);
    try reference.residual(io, alloc, model_reference.residual_first_name, &expected);
    var given: [16]f32 = expected;
    given[15] = 1; // the last stream's third value, written 0 by the capture: off by exactly 1

    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try write_report(io, alloc, &reference, &out, true, 2, &given, &expected, &refused);
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator); // the capture buffer the writer grew
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    const written: []const u8 = list.items;
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"input\",\"max_abs\":1e0,\"rel_l2\":5e-1}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":0,\"missing\":true}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":1,\"missing\":true}\n" ++
            "{\"checkpoint\":\"logits\",\"missing\":true}\n",
        written,
    );
}

test "a capture file of the wrong size names the file it refused, and prints no report line" {
    // The reference written by the fixture above, then truncated by one value: the reader answers
    // `SizeMismatch` and its trace holds the name. The report line is what the task asks for -- an
    // error tag alone does not say which file of the capture broke.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);
    const short_bytes: [12]u8 = undefined; // 12 bytes where the 4x4 capture wrote 16
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.residual_first_name,
        .data = &short_bytes,
    });

    var dir: std.Io.Dir = try tmp.dir.openDir(io, ".", .{});
    defer dir.close(io);
    const alloc = std.testing.allocator;
    var reference: model_reference.Reference = try model_reference.open(io, alloc, dir);
    defer reference.deinit(alloc);

    var given: [16]f32 = @splat(0);
    var expected: [16]f32 = @splat(0);
    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try std.testing.expectError(
        error.SizeMismatch,
        write_report(io, alloc, &reference, &out, false, 2, &given, &expected, &refused),
    );
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator);
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "forward: hc_init.bin: SizeMismatch\n",
        refused_list.items,
    );
    try std.testing.expectEqualStrings("", list.items); // nothing printed for a broken capture
}

test "the report reaches a file, and a match writes nothing to the error channel" {
    // The captured-list tests above hold the bytes in memory, which makes `out.flush()` a no-op: a
    // report that never left the buffer would pass them. Here the writer is a real file, so the
    // bytes read back are the bytes the command would print.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // holds the capture
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

    var out: std.testing.TmpDir = std.testing.tmpDir(.{}); // holds the report
    defer out.cleanup();
    var refused_dir: std.testing.TmpDir = std.testing.tmpDir(.{}); // holds any refusal
    defer refused_dir.cleanup();

    // The reference borrows the capture's directory, and `deinit` does not close it: the test does.
    var capture_dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer capture_dir.close(std.testing.io);
    var reference: model_reference.Reference = try model_reference.open(
        std.testing.io,
        std.testing.allocator,
        capture_dir,
    );
    defer reference.deinit(std.testing.allocator);
    var given: [16]f32 = @splat(0);
    var expected: [16]f32 = @splat(0);
    try reference.residual(
        std.testing.io,
        std.testing.allocator,
        model_reference.residual_first_name,
        &given,
    );
    @memcpy(&expected, &given); // the capture against itself: the input line is a match

    var out_file: std.Io.File = try out.dir.createFile(std.testing.io, "report", .{});
    defer out_file.close(std.testing.io);
    var refused_file: std.Io.File = try refused_dir.dir.createFile(std.testing.io, "refused", .{});
    defer refused_file.close(std.testing.io);
    var out_buffer: [512]u8 = undefined;
    var refused_buffer: [512]u8 = undefined;
    var out_writer: std.Io.File.Writer = .init(out_file, std.testing.io, &out_buffer);
    var refused_writer: std.Io.File.Writer = .init(refused_file, std.testing.io, &refused_buffer);
    try write_report(
        std.testing.io,
        std.testing.allocator,
        &reference,
        &out_writer.interface,
        false,
        1,
        &given,
        &expected,
        &refused_writer.interface,
    );

    const written: []u8 = try out.dir.readFileAlloc(
        std.testing.io,
        "report",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);
    try std.testing.expectEqualStrings(report_lines, written); // the flush reached the file

    const refused_written: []u8 = try refused_dir.dir.readFileAlloc(
        std.testing.io,
        "refused",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(refused_written);
    try std.testing.expectEqual(@as(u64, 0), @as(u64, refused_written.len)); // nothing refused
}

test "a capture edited after it was opened is refused by name, after no report line" {
    // One byte of `hc_init.bin` changes after `open` read the digest list, so the file no longer
    // hashes to the row that names it: the first checkpoint of the report is where the reader meets
    // it. The report goes to a file, so a half-line left in the buffer is visible in the bytes.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

    // The reference borrows the capture's directory, and `deinit` does not close it: the test does.
    var capture_dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer capture_dir.close(std.testing.io);
    var reference: model_reference.Reference = try model_reference.open(
        std.testing.io,
        std.testing.allocator,
        capture_dir,
    );
    defer reference.deinit(std.testing.allocator);
    var given: [16]f32 = @splat(0);
    var expected: [16]f32 = @splat(0);
    try reference.residual(
        std.testing.io,
        std.testing.allocator,
        model_reference.residual_first_name,
        &given,
    );
    @memcpy(&expected, &given);

    // The same length, one value different: a size change would be refused for its size instead.
    const edit: [16]f32 = .{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5 };
    var edited: [16 * 4]u8 = undefined;
    for (edit, 0..) |value, at| {
        std.mem.writeInt(u32, edited[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = model_reference.residual_first_name,
        .data = &edited,
    });

    var out: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer out.cleanup();
    var out_file: std.Io.File = try out.dir.createFile(std.testing.io, "report", .{});
    defer out_file.close(std.testing.io);
    var out_buffer: [512]u8 = undefined;
    var out_writer: std.Io.File.Writer = .init(out_file, std.testing.io, &out_buffer);
    var refused_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer refused_dir.cleanup();
    var refused_file: std.Io.File = try refused_dir.dir.createFile(std.testing.io, "refused", .{});
    defer refused_file.close(std.testing.io);
    var refused_buffer: [64]u8 = undefined;
    var refused_writer: std.Io.File.Writer = .init(refused_file, std.testing.io, &refused_buffer);
    try std.testing.expectError(
        model_reference.Error.ChecksumMismatch,
        write_report(
            std.testing.io,
            std.testing.allocator,
            &reference,
            &out_writer.interface,
            false,
            1,
            &given,
            &expected,
            &refused_writer.interface,
        ),
    );

    const written: []u8 = try out.dir.readFileAlloc(
        std.testing.io,
        "report",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);
    try std.testing.expectEqual(@as(u64, 0), @as(u64, written.len)); // the report stops here
    const refused_written: []u8 = try refused_dir.dir.readFileAlloc(
        std.testing.io,
        "refused",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(refused_written);
    // The name of the refused file, one line, and nothing else: the tag alone would not say which
    // of the capture's files the command is talking about.
    try std.testing.expectEqualStrings(refusal_text, refused_written);
    const refused_name: []const u8 = reference.trace.name_of();
    try std.testing.expectEqualStrings(model_reference.residual_first_name, refused_name);
}

test "the command frees the digest list and the shard when the model holds no embedding row" {
    // The command's own front half, end to end: the capture opened and read, the shard opened and
    // parsed, and the binder asked for `token_embd.weight` -- a file the fixture holds no tensor
    // of. Nothing prints on that path, and both owners of what it allocated, the digest list and
    // the shard's parsed tables, are freed on the way out: `std.testing.allocator` fails the test
    // for a `defer` that does not run.
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{}); // the capture, and the shard
    defer captured_dir.cleanup();
    try write_capture(std.testing.io, &captured_dir, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

    var fixture_buffer: [model_testing.fixture_buffer_bytes]u8 = undefined;
    const image: []const u8 = try model_testing.build_fixture(&fixture_buffer, .{});
    try captured_dir.dir.writeFile(std.testing.io, .{
        .sub_path = gguf_testing.fixture_shard_name,
        .data = image,
    });

    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = gguf_testing.tmp_path(
        &shard_buffer,
        &captured_dir,
        gguf_testing.fixture_shard_name,
    );
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const reference_path: []const u8 = std.fmt.bufPrint(
        &reference_buffer,
        "{s}/{s}",
        .{ gguf_testing.tmp_subdirectory, captured_dir.sub_path },
    ) catch unreachable; // two of the four buffers `tmp_path` already fits above

    var sink_dir: std.testing.TmpDir = std.testing.tmpDir(.{}); // the two writers' files
    defer sink_dir.cleanup();
    var report_file: std.Io.File = try sink_dir.dir.createFile(std.testing.io, "report", .{});
    defer report_file.close(std.testing.io);
    var refused_file: std.Io.File = try sink_dir.dir.createFile(std.testing.io, "refused", .{});
    defer refused_file.close(std.testing.io);
    var report_buffer: [512]u8 = undefined;
    var refused_buffer: [512]u8 = undefined;
    var report_writer: std.Io.File.Writer = .init(report_file, std.testing.io, &report_buffer);
    var refused_writer: std.Io.File.Writer = .init(refused_file, std.testing.io, &refused_buffer);

    try std.testing.expectError(
        model_weights.Error.MissingTensor,
        check_model(std.testing.io, std.testing.allocator, .{
            .reference = reference_path,
            .json = false,
        }, shard, &report_writer.interface, &refused_writer.interface),
    );

    const written: []u8 = try sink_dir.dir.readFileAlloc(
        std.testing.io,
        "report",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);
    // no checkpoint line for a model that did not bind
    try std.testing.expectEqualStrings("", written);

    const refused_written: []u8 = try sink_dir.dir.readFileAlloc(
        std.testing.io,
        "refused",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(refused_written);
    try std.testing.expectEqualStrings("", refused_written);
}

/// Test helper: the report of the fixture above, with the allocator under test and both writers
/// thrown away. What is under test is what the reader allocates and whether it frees it again.
fn write_report_with_allocator(allocator: std.mem.Allocator, tmp: *std.testing.TmpDir) !void {
    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    var reference: model_reference.Reference = try model_reference.open(
        std.testing.io,
        allocator,
        dir,
    );
    defer reference.deinit(allocator);
    const token: u64 = try reference.first_token(std.testing.io, allocator);
    try std.testing.expectEqual(@as(u64, 7), token); // the one token this capture's list holds
    var given: [16]f32 = @splat(0);
    var expected: [16]f32 = @splat(0);
    try reference.residual(std.testing.io, allocator, model_reference.residual_first_name, &given);
    try reference.residual(
        std.testing.io,
        allocator,
        model_reference.residual_first_name,
        &expected,
    );
    // The capture read twice against itself, so every checkpoint of the report is a match, and the
    // fixture's own bytes decoded: four streams of the row 1 2 3 4, in stream order.
    try std.testing.expectEqualSlices(f32, &given, &expected);
    const streams_of_1_2_3_4: [16]f32 = .{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    try std.testing.expectEqualSlices(f32, &streams_of_1_2_3_4, &given);

    var sink_buffer: [64]u8 = undefined;
    var report: Writer.Discarding = Writer.Discarding.init(&sink_buffer);
    var refused_buffer: [64]u8 = undefined;
    var refused: Writer.Discarding = Writer.Discarding.init(&refused_buffer);
    try write_report(
        std.testing.io,
        allocator,
        &reference,
        &report.writer,
        false,
        1,
        &given,
        &expected,
        &refused.writer,
    );
}

test "every allocation of the command's read is reported, and none of them leaks" {
    // The checker fails one allocation at a time through `open`, `first_token`, the two residual
    // reads and the comparison's work: a refusal that escaped without freeing, or an error
    // swallowed on the way out, fails here rather than showing up as a leak in the shipped command.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        write_report_with_allocator,
        .{&tmp},
    );
}
