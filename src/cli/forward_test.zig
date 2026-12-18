//! The tests of `forward.zig` and `report.zig`: the report's lines, the capture fixtures they read,
//! and a whole synthetic model image that `check_model` walks end to end. The model file every test
//! of the walk builds comes from `model/image_writer.zig`; the capture files are written
//! here, digest list and all, because the refusals under test are that list's.

const std = @import("std");
const assert = std.debug.assert;

const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_config = @import("../model/config.zig");
const model_delta_net = @import("../model/delta_net.zig");
const model_forward = @import("../model/forward.zig");
const model_image = @import("../model/image_writer.zig"); // test-only: the whole-image writer
const model_reference = @import("../model/reference.zig");
const model_testing = @import("../model/testing.zig"); // test-only: the fixture's metadata entries
const model_weights = @import("../model/weights.zig");
const ops_compare = @import("../ops/compare.zig");

const forward_module = @import("forward.zig"); // the command every test below runs
const report_module = @import("report.zig"); // the checkpoint records and the line each one prints

const Checkpoint = report_module.Checkpoint;
const Mixer_run = forward_module.Mixer_run;
const Ple_run = forward_module.Ple_run;
const Route_verdict = report_module.Route_verdict;
const Stage = report_module.Stage;
const Writer = std.Io.Writer;
const check_model = forward_module.check_model;
const keeps_same_experts = report_module.keeps_same_experts;
const mixer_run = forward_module.mixer_run;
const ple_run = forward_module.ple_run;
const print_tokens_model = forward_module.print_tokens_model;
const reference_token = forward_module.reference_token;
const top_count = forward_module.top_count;
const print_route = report_module.print_route;
const read_residual = report_module.read_residual;
const runs_mixer = forward_module.runs_mixer;
const write_report = report_module.write_report;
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
    assert(captured.capacity >= 4096); // room past the longest report the writer can produce
    return Writer.fromArrayList(captured);
}

/// The whole text of the smallest report: an input line, one route line, one layer line, a logits
/// line.
// One route line per block, after `input` and before that block's line: the ids the block's
// gating kept, `x`-joined, and their count after ` x `.
const report_lines: []const u8 =
    "input max_abs 0e0 rel_l2 0e0\nffn 0 route 9 x 1 match\nlayer 0 missing\nlogits missing\n";

/// The line `write_report` writes for a capture it refuses: the command's name, the file, the tag.
const refusal_text: []const u8 = "forward: hc_init.bin: ChecksumMismatch\n";

/// Test helper: one checkpoint of the fixture report: `diff` for the block's own line, and a route
/// of `ids` beside the capture's `expected`, under the verdict the test names.
fn fixture_checkpoint(
    block: u64,
    diff: ?ops_compare.Diff,
    ids: []const u32,
    expected: []const u32,
    verdict: Route_verdict,
) Checkpoint {
    assert(ids.len <= 3 and expected.len <= 3); // one list's room in the fixture's routing file
    assert(verdict == .missing or ids.len == expected.len); // the fixture compares equal counts
    return .{
        .diff = diff,
        .route = .{ .block = block, .ids = ids, .expected = expected, .verdict = verdict },
    };
}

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
    try write_report(
        io,
        alloc,
        &reference,
        &out,
        false,
        &[_]Checkpoint{
            fixture_checkpoint(0, null, &[_]u32{ 9, 5 }, &[_]u32{ 9, 5 }, .match),
            fixture_checkpoint(1, null, &[_]u32{ 100, 42 }, &[_]u32{ 7, 8 }, .differ),
        },
        &[_]Stage{}, // no PLE stage of its own in this fixture
        // Two rows of a node index: one this build has a buffer for, one it has none for.
        &[_]model_reference.Node{
            .{ .name = "0001-hc_norm-0.bin", .elements = 8 },
            .{ .name = "0003-ple_gate-1.bin", .elements = 128 },
        },
        &[_]?ops_compare.Diff{
            .{ .max_abs = 1, .rel_l2 = 0.5 }, // the first row's two numbers, in the order printed
            null, // the second names a tensor this build computes nowhere
        },
        expected_row,
        expected_row,
        null, // this fixture of the report holds no logits row
        &refused,
    );
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator); // the capture buffer the writer grew
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    const written: []const u8 = list.items;
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 9x5 x 2 match\n" ++ // the first block's ids match the capture's
            "ffn 1 route 100x42 x 2 differ\n" ++ // the second's are not the ones it recorded
            "layer 0 missing\nlayer 1 missing\n" ++
            "node 0001-hc_norm-0.bin max_abs 1e0 rel_l2 5e-1\n" ++ // the row it compares
            "node 0003-ple_gate-1.bin missing\n" ++ // the row it has no buffer for
            "logits missing\n",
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
    try write_report(
        io,
        alloc,
        &reference,
        &out,
        true,
        &[_]Checkpoint{
            fixture_checkpoint(0, null, &[_]u32{ 9, 5 }, &[_]u32{ 9, 5 }, .match),
            fixture_checkpoint(1, null, &[_]u32{ 100, 42 }, &[_]u32{ 7, 8 }, .differ),
        },
        &[_]Stage{}, // no PLE stage of its own in this fixture
        // Two rows of a node index: one this build has a buffer for, one it has none for.
        &[_]model_reference.Node{
            .{ .name = "0001-hc_norm-0.bin", .elements = 8 },
            .{ .name = "0003-ple_gate-1.bin", .elements = 128 },
        },
        &[_]?ops_compare.Diff{
            .{ .max_abs = 2, .rel_l2 = 0.25 }, // the first row's two numbers, in the order printed
            null, // the second names a tensor this build computes nowhere
        },
        &given,
        &expected,
        null, // this fixture of the report holds no logits row
        &refused,
    );
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator); // the capture buffer the writer grew
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    const written: []const u8 = list.items;
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"input\",\"max_abs\":1e0,\"rel_l2\":5e-1}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":0,\"ids\":[9,5],\"count\":2," ++
            "\"expected\":[9,5],\"verdict\":\"match\"}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":1,\"ids\":[100,42],\"count\":2," ++
            "\"expected\":[7,8],\"verdict\":\"differ\"}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":0,\"missing\":true}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":1,\"missing\":true}\n" ++
            "{\"checkpoint\":\"node\",\"node\":\"0001-hc_norm-0.bin\",\"elements\":8," ++
            "\"max_abs\":2e0,\"rel_l2\":2.5e-1}\n" ++
            "{\"checkpoint\":\"node\",\"node\":\"0003-ple_gate-1.bin\",\"elements\":128," ++
            "\"missing\":true}\n" ++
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
        write_report(
            io,
            alloc,
            &reference,
            &out,
            false,
            &[_]Checkpoint{fixture_checkpoint(0, null, &[_]u32{9}, &[_]u32{9}, .match)},
            &[_]Stage{}, // no PLE stage of its own in this fixture
            &[_]model_reference.Node{}, // no node index of its own in this fixture
            &[_]?ops_compare.Diff{},
            &given,
            &expected,
            null, // this fixture of the report holds no logits row
            &refused,
        ),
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
        &[_]Checkpoint{fixture_checkpoint(0, null, &[_]u32{9}, &[_]u32{9}, .match)},
        &[_]Stage{}, // no PLE stage of its own in this fixture
        &[_]model_reference.Node{}, // no node index of its own in this fixture
        &[_]?ops_compare.Diff{},
        &given,
        &expected,
        null, // this fixture of the report holds no logits row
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
            &[_]Checkpoint{fixture_checkpoint(0, null, &[_]u32{9}, &[_]u32{9}, .match)},
            &[_]Stage{}, // no PLE stage of its own in this fixture
            &[_]model_reference.Node{}, // no node index of its own in this fixture
            &[_]?ops_compare.Diff{},
            &given,
            &expected,
            null, // this fixture of the report holds no logits row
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
    // The two residual reads a block's line makes, failed one at a time here as well.
    var captured: [4]f32 = @splat(0);
    var after_0: [4]f32 = .{ 0, 0, 3, 4 }; // block 0 leaves stream 0 zeroed and the rest of the row
    var after_1: [4]f32 = .{ 0, 0, 3, 4 }; // and the capture holds twice that for block 1
    const diffs: [2]ops_compare.Diff = try fixture_layer_diffs(
        std.testing.io,
        allocator,
        &reference,
        .{ &after_0, &after_1 },
        &captured,
        &refused.writer,
    );
    try write_report(
        std.testing.io,
        allocator,
        &reference,
        &report.writer,
        false,
        &[_]Checkpoint{
            fixture_checkpoint(0, diffs[0], &[_]u32{ 9, 5 }, &[_]u32{ 9, 5 }, .match),
            fixture_checkpoint(1, diffs[1], &[_]u32{ 100, 42 }, &[_]u32{ 7, 8 }, .differ),
        },
        &[_]Stage{}, // no PLE stage of its own in this fixture
        &[_]model_reference.Node{}, // no node index of its own in this fixture
        &[_]?ops_compare.Diff{},
        &given,
        &expected,
        null, // this fixture of the report holds no logits row
        &refused.writer,
    );
}

/// Test helper: the two per-block residual reads the walk makes -- `l_last-0.bin` and
/// `l_last-1.bin` -- each read into `captured` and compared with the residual the caller says its
/// block left. The reads are what a block's line allocates; `after` names the residuals the walk
/// carried to each comparison, and the fixture's capture holds the other side of both.
fn fixture_layer_diffs(
    io: std.Io,
    allocator: std.mem.Allocator,
    reference: *model_reference.Reference,
    after: [2][]const f32,
    captured: []f32,
    refused: *Writer,
) ![2]ops_compare.Diff {
    assert(captured.len == 4); // one wide residual of four values, the fixture's own width
    var name_buffer: [model_reference.residual_name_bytes_max]u8 = undefined;
    var diffs: [2]ops_compare.Diff = undefined;
    for (after, 0..) |left, block| {
        try read_residual(
            io,
            allocator,
            reference,
            model_reference.Reference.residual_name(&name_buffer, block),
            captured,
            refused,
        );
        diffs[block] = try ops_compare.compare(captured, left);
    }
    assert(diffs[0].max_abs == 0); // block 0's line has nothing to report
    assert(diffs[1].max_abs == 4); // and block 1's capture was written twice the residual
    return diffs;
}

test "every allocation of the command's read is reported, and none of them leaks" {
    // The checker fails one allocation at a time through `open`, `first_token`, the residual reads,
    // the mixer run and the comparison's work: a refusal that escaped without freeing, or an error
    // swallowed on the way out, fails here rather than showing up as a leak in the shipped command.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);
    try write_layer_residual(std.testing.io, &tmp, 0, &[_]f32{ 0, 0, 3, 4 });
    try write_layer_residual(std.testing.io, &tmp, 1, &[_]f32{ 0, 0, 6, 8 });
    try write_digest_list(std.testing.io, &tmp, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
    });
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        write_report_with_allocator,
        .{&tmp},
    );
}

/// Test helper: `values` as the little-endian f32 bytes a residual file holds, into `out`.
fn residual_file_bytes(values: []const f32, out: []u8) []const u8 {
    assert(@as(u64, out.len) == @as(u64, values.len) * 4); // Precondition: four bytes per value
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, out[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    return out;
}

/// Test helper: the capture's residual after block `block`, written as the reference names it.
fn write_layer_residual(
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

/// Test helper: the experts block `block`'s gate kept, as `ffn_moe_topk-<block>.bin`: one signed
/// 32-bit id per expert, little-endian, in the order the gate wrote them.
/// Test helper: one capture file named `name`, holding `values` as f32 little-endian. Used for the
/// PLE stage files, whose names the reference builds rather than the caller.
fn write_stage_file(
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

fn write_routing(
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
fn write_digest_list(io: std.Io, tmp: *std.testing.TmpDir, names: []const []const u8) !void {
    // A row is 64 hex digits, two spaces, the name and a newline; the longest name these tests
    // write is `ple_query_normed-1.bin` at 22, so 100 bytes per row is a row and no half-row.
    var list_buffer: [100 * 16]u8 = undefined;
    assert(names.len <= 16); // the buffer above is priced for sixteen rows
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

/// Test helper: the `nodes/` directory of a capture that recorded the tensors its graph computed:
/// one row of `nodes/index.tsv` per name of `names`, in that order, each node a file of `elements`
/// f32 values, and `nodes/SHA256SUMS` holding the digest of each of those files under its bare
/// name. A capture that recorded no nodes gets no directory at all.
fn write_node_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    names: []const []const u8,
    elements: u64,
) !void {
    assert(names.len > 0); // a test that names no node writes no node directory
    assert(names.len <= 8 and elements <= 8); // the buffers below are priced for eight of each
    try tmp.dir.createDirPath(io, model_reference.node_dir_name);

    var values: [8]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var bytes: [8 * 4]u8 = undefined;
    const file_bytes: []const u8 = bytes[0..@intCast(elements * 4)]; // four bytes per value
    for (values[0..@intCast(elements)], 0..) |value, at| {
        std.mem.writeInt(u32, bytes[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }

    var index_buffer: [100 * 8]u8 = undefined; // one index row per name
    var sums_buffer: [100 * 8]u8 = undefined; // one digest row per name
    var index_end: u64 = 0;
    var sums_end: u64 = 0;
    for (names) |name| {
        const index_row: []const u8 = std.fmt.bufPrint(
            index_buffer[@intCast(index_end)..],
            "{s}\tf32\t{d}\t1\t1\t1\n",
            .{ name, elements },
        ) catch unreachable; // a name of this length and four small extents
        index_end += @intCast(index_row.len);

        var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(file_bytes, &digest, .{});
        const sum_row: []const u8 = std.fmt.bufPrint(
            sums_buffer[@intCast(sums_end)..],
            "{x}  ./{s}\n",
            .{ digest, name },
        ) catch unreachable; // the buffer above is priced for one row per name
        sums_end += @intCast(sum_row.len);

        var path: [64]u8 = undefined;
        const sub_path: []const u8 = std.fmt.bufPrint(
            &path,
            "{s}/{s}",
            .{ model_reference.node_dir_name, name },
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

/// The counts of the mixer these fixtures build come from `model/image_writer.zig`: the same counts
/// `cli/forward.zig`'s own allocation test runs a mixer over.
const tiny_derived = model_image.tiny_mixer;

const tiny_shape: model_delta_net.Shape = model_delta_net.shape(&tiny_derived);

const fixture_epsilon: f32 = 1.0e-6; // the value the reference model records for both of its norms

comptime {
    // The 19 parts `parts_of` prices for this shape, summed by hand: 6+6+12+6+2+1+1+1+1+2+2+2+
    // 2+2+1+1+4+2+2.
    assert(tiny_shape.total_elements == 56);
}

/// Test helper: the little-endian bytes of an f32 tensor's data section.
fn tensor_bytes(comptime values: []const f32) [values.len * 4]u8 {
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |value, at| {
        const first = at * 4;
        std.mem.writeInt(u32, bytes[first..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

/// Test helper: an f32 tensor of `columns` elements per row and `rows` rows, over `bytes`, kept
/// alive by the caller for as long as the tensor is read.
fn tensor_of(name: []const u8, columns: u64, rows: u64, bytes: []const u8) gguf_model.Tensor {
    assert(@as(u64, bytes.len) == columns * rows * 4); // the bytes hold the whole tensor
    return .{
        .info = .{
            .name = name,
            .dimensions = .{ columns, rows, 1, 1 },
            .dimension_count = 2,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = bytes,
    };
}

// The nine tables of the fixture mixer. Each row of each projection picks coefficients of the input
// row `1, 2`, so a projection answers the integers written into its rows: `qkv`'s six channels
// answer `1, 2, 3, 2, 4, 5`, all distinct, which is how a test tells the channels apart.
const qkv_weights: [12]f32 = .{ 1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2 };
const gate_weights: [4]f32 = .{ 1, 0, 0, 1 };
const conv_weights: [12]f32 = @splat(1); // every tap weighs one: the channel's columns are summed
const dt_bias_weights: [1]f32 = .{1};
const alpha_weights: [2]f32 = .{ 3, 4 };
const beta_weights: [2]f32 = .{ 1, 1 };
const a_weights: [1]f32 = .{2};
const norm_weights: [2]f32 = .{ 1, 1 };
const out_closed: [4]f32 = @splat(0);
const out_open: [4]f32 = .{ 1, 0, 0, 1 };

const qkv_bytes = tensor_bytes(&qkv_weights);
const gate_bytes = tensor_bytes(&gate_weights);
const conv_bytes = tensor_bytes(&conv_weights);
const dt_bias_bytes = tensor_bytes(&dt_bias_weights);
const alpha_bytes = tensor_bytes(&alpha_weights);
const beta_bytes = tensor_bytes(&beta_weights);
const a_bytes = tensor_bytes(&a_weights);
const norm_bytes = tensor_bytes(&norm_weights);
const closed_bytes = tensor_bytes(&out_closed);
const open_bytes = tensor_bytes(&out_open);

/// Test helper: the fixture mixer, with `out` as its output projection.
fn fixture_mixer(out: []const u8) model_weights.Delta_net {
    const mixer: model_weights.Delta_net = .{
        .qkv = tensor_of("blk.0.attn_qkv.weight", 2, 6, &qkv_bytes),
        .gate = tensor_of("blk.0.attn_gate.weight", 2, 2, &gate_bytes),
        .conv = tensor_of("blk.0.conv1d.weight", 2, 6, &conv_bytes),
        .dt_bias = tensor_of("blk.0.dt_bias", 1, 1, &dt_bias_bytes),
        .alpha = tensor_of("blk.0.alpha.weight", 2, 1, &alpha_bytes),
        .beta = tensor_of("blk.0.beta.weight", 2, 1, &beta_bytes),
        .a = tensor_of("blk.0.ssm_a", 1, 1, &a_bytes),
        .norm = tensor_of("blk.0.norm.weight", 2, 1, &norm_bytes),
        .out = tensor_of("blk.0.out.weight", 2, 2, out),
    };
    // The nine tensors are the shape `tiny_derived` prices: `qkv`'s rows are its convolution
    // channels, and `out` reads a row of `v` and writes it back into the stream.
    assert(mixer.qkv.info.dimensions[1] == tiny_derived.conv_columns);
    assert(mixer.out.info.dimensions[0] == tiny_derived.value_dim);
    return mixer;
}

/// One whose output projection is the identity, so whatever the gated norm leaves reaches the
/// residual.
const open_mixer: model_weights.Delta_net = fixture_mixer(&open_bytes);

test "a block's line carries its numbers, and a block this build skips says missing" {
    // The two diffs are built here, from two hand-picked residuals, so the numbers on the lines are
    // derived by hand: block 0's two sides are equal, and block 1's capture holds twice the row the
    // mixer left, which is a widest difference of 4 and a difference norm half the capture's own.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 1, 7);

    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    const alloc = std.testing.allocator;
    var reference: model_reference.Reference = try model_reference.open(std.testing.io, alloc, dir);
    defer reference.deinit(alloc);

    const diffs: [2]ops_compare.Diff = .{
        try ops_compare.compare(&[_]f32{ 0, 0, 3, 4 }, &[_]f32{ 0, 0, 3, 4 }),
        try ops_compare.compare(&[_]f32{ 0, 0, 6, 8 }, &[_]f32{ 0, 0, 3, 4 }),
    };
    var given: [4]f32 = .{ 1, 2, 3, 4 }; // the same residual the capture holds before block 0
    var expected_row: [4]f32 = @splat(0);

    var captured: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_captured);
    try write_report(
        std.testing.io,
        alloc,
        &reference,
        &out,
        false,
        &[_]Checkpoint{
            fixture_checkpoint(0, diffs[0], &[_]u32{ 9, 5 }, &[_]u32{ 9, 5 }, .match),
            fixture_checkpoint(1, diffs[1], &[_]u32{ 100, 42 }, &[_]u32{ 42, 100 }, .reordered),
        },
        &[_]Stage{}, // no PLE stage of its own in this fixture
        &[_]model_reference.Node{}, // no node index of its own in this fixture
        &[_]?ops_compare.Diff{},
        &given,
        &expected_row,
        null, // this fixture of the report holds no logits row
        &refused,
    );
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator);
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 9x5 x 2 match\n" ++
            "ffn 1 route 100x42 x 2 reordered\n" ++ // the route line comes before the block's line
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 4e0 rel_l2 5e-1\n" ++
            "logits missing\n",
        list.items,
    );
    try std.testing.expectEqualStrings("", refused_list.items);

    // The same two records as JSON: the numbers reach the same fields the text line prints.
    var json_captured: std.ArrayList(u8) = .empty;
    var json: Writer = try capture(&json_captured);
    try write_report(
        std.testing.io,
        alloc,
        &reference,
        &json,
        true,
        &[_]Checkpoint{
            fixture_checkpoint(0, diffs[0], &[_]u32{ 9, 5 }, &[_]u32{ 9, 5 }, .match),
            fixture_checkpoint(1, diffs[1], &[_]u32{ 100, 42 }, &[_]u32{ 42, 100 }, .reordered),
        },
        &[_]Stage{}, // no PLE stage of its own in this fixture
        &[_]model_reference.Node{}, // no node index of its own in this fixture
        &[_]?ops_compare.Diff{},
        &given,
        &expected_row,
        null, // this fixture of the report holds no logits row
        &refused,
    );
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"input\",\"max_abs\":0e0,\"rel_l2\":0e0}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":0,\"ids\":[9,5],\"count\":2," ++
            "\"expected\":[9,5],\"verdict\":\"match\"}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":1,\"ids\":[100,42],\"count\":2," ++
            "\"expected\":[42,100],\"verdict\":\"reordered\"}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":0,\"max_abs\":0e0,\"rel_l2\":0e0}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":1,\"max_abs\":4e0,\"rel_l2\":5e-1}\n" ++
            "{\"checkpoint\":\"logits\",\"missing\":true}\n",
        json_list.items,
    );
}

test "a route line names the block, every id in the gating's order, their count and the verdict" {
    // Three ids, so the join between them is pinned at both separators, and the count printed is
    // the length of the list the gating handed over, not a number the caller chose.
    var plain_capture: std.ArrayList(u8) = .empty;
    var plain: Writer = try capture(&plain_capture);
    try print_route(&plain, false, .{
        .block = 0,
        .ids = &[_]u32{ 9, 5, 100 },
        .expected = &[_]u32{ 9, 5, 100 },
        .verdict = .match,
    });
    var plain_list: std.ArrayList(u8) = Writer.toArrayList(&plain);
    defer plain_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("ffn 0 route 9x5x100 x 3 match\n", plain_list.items);

    var json_capture: std.ArrayList(u8) = .empty;
    var json: Writer = try capture(&json_capture);
    try print_route(&json, true, .{
        .block = 12,
        .ids = &[_]u32{ 9, 5, 100 },
        .expected = &[_]u32{ 100, 5, 9 },
        .verdict = .reordered,
    });
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"ffn\",\"layer\":12,\"ids\":[9,5,100],\"count\":3," ++
            "\"expected\":[100,5,9],\"verdict\":\"reordered\"}\n",
        json_list.items,
    );
}

test "a block whose gating kept no expert prints an empty route and a count of zero" {
    // `validate` refuses `expert_used_count` only above `expert_count`, so a model may keep none,
    // and its line still carries the block and the count.
    var plain_capture: std.ArrayList(u8) = .empty;
    var plain: Writer = try capture(&plain_capture);
    try print_route(&plain, false, .{
        .block = 3,
        .ids = &.{},
        .expected = &.{},
        .verdict = .match,
    });
    var plain_list: std.ArrayList(u8) = Writer.toArrayList(&plain);
    defer plain_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("ffn 3 route  x 0 match\n", plain_list.items);

    var json_capture: std.ArrayList(u8) = .empty;
    var json: Writer = try capture(&json_capture);
    try print_route(&json, true, .{
        .block = 3,
        .ids = &.{},
        .expected = &.{},
        .verdict = .match,
    });
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"ffn\",\"layer\":3,\"ids\":[],\"count\":0," ++
            "\"expected\":[],\"verdict\":\"match\"}\n",
        json_list.items,
    );
}

test "a route no comparison ran prints no expected ids and no match either way" {
    // The block this build ran no FFN over, or the capture that recorded no routing for it: the
    // verdict word is `missing`, the expected list is empty, and the JSON's `verdict` is `null`.
    var plain_capture: std.ArrayList(u8) = .empty;
    var plain: Writer = try capture(&plain_capture);
    try print_route(&plain, false, .{
        .block = 7,
        .ids = &[_]u32{4},
        .expected = &.{},
        .verdict = .missing,
    });
    var plain_list: std.ArrayList(u8) = Writer.toArrayList(&plain);
    defer plain_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("ffn 7 route 4 x 1 missing\n", plain_list.items);

    var json_capture: std.ArrayList(u8) = .empty;
    var json: Writer = try capture(&json_capture);
    try print_route(&json, true, .{
        .block = 7,
        .ids = &[_]u32{4},
        .expected = &.{},
        .verdict = .missing,
    });
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"ffn\",\"layer\":7,\"ids\":[4],\"count\":1," ++
            "\"expected\":[],\"verdict\":null}\n",
        json_list.items,
    );
}

test "the ids of the experts a gate kept, against the ids the capture recorded" {
    // Each list names the experts of one gating in the order it wrote them, so the verdict below
    // the ordered comparison asks only whether the two sides kept the same experts at all.
    try std.testing.expect(keeps_same_experts(&.{ 0, 1 }, &.{ 1, 0 })); // another order, one set
    try std.testing.expect(keeps_same_experts(&.{ 0, 1 }, &.{ 0, 1 })); // that order, one set
    try std.testing.expect(keeps_same_experts(&[_]u32{}, &[_]u32{})); // neither side keeps one
    try std.testing.expect(!keeps_same_experts(&.{ 0, 1 }, &.{ 0, 2 })); // one kept, one not
    try std.testing.expect(!keeps_same_experts(&.{ 0, 1 }, &.{0})); // another count of experts
    try std.testing.expect(!keeps_same_experts(&.{ 0, 1 }, &.{ 1, 1 })); // one id twice, one absent
    try std.testing.expect(!keeps_same_experts(&.{0}, &.{ 0, 1 })); // fewer kept here than there
}

test "no mixer runs over an attention block, and the run is the shape's own total" {
    try std.testing.expect(runs_mixer(.delta_net));
    try std.testing.expect(!runs_mixer(.attention));

    const alloc = std.testing.allocator;
    const run: Mixer_run = try mixer_run(alloc, &tiny_derived, fixture_epsilon);
    defer alloc.free(run.memory);
    try std.testing.expectEqual(@as(u64, 56), run.memory.len); // the sum the comptime assert prices
    try std.testing.expectEqual(@as(u64, run.buffers.out.len), 2); // one row of the residual, out
    try std.testing.expectEqual(@as(u64, run.buffers.conv_state.len), 6); // 6 channels, one column
    try std.testing.expectEqual(@as(u64, run.buffers.ssm_state.len), 4); // one state matrix
}

// --- A whole model image: two blocks, walked end to end by `check_model` ----------------------

/// The image's rows, its name builder and its zero-row builder are `model/image_writer.zig`'s: this
/// fixture supplies the tensor table, the metadata table and the router logits, and that file's
/// `image_file` writes the bytes.
const Image_row = model_image.Image_row;
const image_name = model_image.image_name;
const image_zeros = model_image.image_zeros;
const zero_row = model_image.zero_row;

/// The token embedding: 8 rows of 2, row `k` holding `(k + 1) / 8` and `(k + 1) / 4` -- a distinct
/// pair per row, in exact binary fractions, so the token 7 the capture names reads the row `{1, 2}`
/// and no other row answers it.
const image_embd_values: [16]f32 = blk: {
    var values: [16]f32 = undefined;
    for (0..8) |row| {
        values[row * 2] = @as(f32, @floatFromInt(row + 1)) / 8.0;
        values[row * 2 + 1] = @as(f32, @floatFromInt(row + 1)) / 4.0;
    }
    break :blk values;
};
const image_embd_bytes: [64]u8 = tensor_bytes(&image_embd_values);

/// Test helper: the model-level tensors: the embedding, and the three output hyper-connection
/// tensors. `output.weight` is absent on purpose: the file declares no output vocabulary of its
/// own, so the binder ties it to the embedding, which is what the reference model does too.
const image_model_rows: [4]Image_row = .{
    .{
        .name = "token_embd.weight",
        .dims = .{ 2, 8, 1, 1 },
        .bytes = &image_embd_bytes,
    },
    zero_row("output_hc_norm.weight", 8, 1),
    zero_row("output_hc_down.weight", 8, 1),
    zero_row("output_hc_up.weight", 1, 8),
};

/// Test helper: the eight tensors of block `layer`'s two hyper-connection mixes: attention and FFN,
/// each a norm, a low-rank down projection, an up projection and an injection.
fn image_mix_rows(comptime layer: []const u8) [8]Image_row {
    return .{
        zero_row(image_name(layer, "hc_attn_norm.weight"), 8, 1),
        zero_row(image_name(layer, "hc_attn_down.weight"), 8, 1),
        zero_row(image_name(layer, "hc_attn_up.weight"), 1, 8),
        zero_row(image_name(layer, "hc_attn_inject.weight"), 8, 4),
        zero_row(image_name(layer, "hc_ffn_norm.weight"), 8, 1),
        zero_row(image_name(layer, "hc_ffn_down.weight"), 8, 1),
        zero_row(image_name(layer, "hc_ffn_up.weight"), 1, 8),
        zero_row(image_name(layer, "hc_ffn_inject.weight"), 8, 4),
    };
}

/// Test helper: the eight tensors of block `layer`'s mixture-of-experts FFN: the router and its
/// bias, the routed experts' gate, up and down, and the shared expert's three.
fn image_ffn_rows(comptime layer: []const u8, comptime logits: [3]f32) [8]Image_row {
    const router: [6]f32 = .{ logits[0], 0, logits[1], 0, logits[2], 0 }; // 3 rows of 2
    const image_expert_count: u64 = 3; // the `qwen4exp.expert_count` the metadata table writes
    const image_expert_ff: u64 = 2; // and the `qwen4exp.expert_feed_forward_length` it writes
    assert(router.len == image_expert_count * 2); // one router row of two values per expert
    const gate_stack: Image_row = .{
        .name = image_name(layer, "ffn_gate_exps.weight"),
        .dims = .{ 2, 2, 3, 1 }, // `expert_ff` rows of `n_embd` values, one plane per expert
        .bytes = &image_zeros(12),
    };
    // the stack's own dimensions, against the counts the metadata table writes
    assert(gate_stack.dims[1] == image_expert_ff and gate_stack.dims[2] == image_expert_count);
    return .{
        .{
            .name = image_name(layer, "ffn_gate_inp.weight"),
            .dims = .{ 2, 3, 1, 1 },
            .bytes = &tensor_bytes(&router),
        },
        zero_row(image_name(layer, "ffn_gate_inp_shexp.weight"), 2, 1),
        gate_stack,
        .{
            .name = image_name(layer, "ffn_up_exps.weight"),
            .dims = .{ 2, 2, 3, 1 },
            .bytes = &image_zeros(12),
        },
        .{
            .name = image_name(layer, "ffn_down_exps.weight"),
            .dims = .{ 2, 2, 3, 1 },
            .bytes = &image_zeros(12),
        },
        zero_row(image_name(layer, "ffn_gate_shexp.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_up_shexp.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_down_shexp.weight"), 1, 2),
    };
}

/// Test helper: the ten tensors of block `layer`'s full-attention mixer: `q` and its gate, `k`,
/// `v`, the output projection, the two head norms, and the indexer's two projections and two
/// norms. This build binds them and runs no mixer over them.
fn image_attention_rows(comptime layer: []const u8) [10]Image_row {
    return .{
        zero_row(image_name(layer, "attn_q.weight"), 2, 2),
        zero_row(image_name(layer, "attn_k.weight"), 2, 1),
        zero_row(image_name(layer, "attn_v.weight"), 2, 1),
        zero_row(image_name(layer, "attn_output.weight"), 1, 2),
        zero_row(image_name(layer, "attn_q_norm.weight"), 1, 1),
        zero_row(image_name(layer, "attn_k_norm.weight"), 1, 1),
        zero_row(image_name(layer, "indexer.q_proj.weight"), 2, 1),
        zero_row(image_name(layer, "indexer.k_proj.weight"), 2, 1),
        zero_row(image_name(layer, "indexer.q_norm.weight"), 1, 1),
        zero_row(image_name(layer, "indexer.k_norm.weight"), 1, 1),
    };
}

/// Test helper: block `layer`'s nine DeltaNet tensors, over the fixture mixer's bytes with the
/// identity output projection, so what the gated norm leaves reaches the residual.
fn image_delta_rows(comptime layer: []const u8) [9]Image_row {
    const rows: [9]Image_row = .{
        .{
            .name = image_name(layer, "attn_qkv.weight"),
            .dims = .{ 2, 6, 1, 1 },
            .bytes = &qkv_bytes,
        },
        .{
            .name = image_name(layer, "attn_gate.weight"),
            .dims = .{ 2, 2, 1, 1 },
            .bytes = &gate_bytes,
        },
        .{
            .name = image_name(layer, "ssm_conv1d.weight"),
            .dims = .{ 2, 6, 1, 1 },
            .bytes = &conv_bytes,
        },
        .{
            .name = image_name(layer, "ssm_dt.bias"),
            .dims = .{ 1, 1, 1, 1 },
            .bytes = &dt_bias_bytes,
        },
        .{
            .name = image_name(layer, "ssm_alpha.weight"),
            .dims = .{ 2, 1, 1, 1 },
            .bytes = &alpha_bytes,
        },
        .{
            .name = image_name(layer, "ssm_beta.weight"),
            .dims = .{ 2, 1, 1, 1 },
            .bytes = &beta_bytes,
        },
        .{ .name = image_name(layer, "ssm_a"), .dims = .{ 1, 1, 1, 1 }, .bytes = &a_bytes },
        .{
            .name = image_name(layer, "ssm_norm.weight"),
            .dims = .{ 2, 1, 1, 1 },
            .bytes = &norm_bytes,
        },
        .{
            .name = image_name(layer, "ssm_out.weight"),
            .dims = .{ 2, 2, 1, 1 },
            .bytes = &open_bytes,
        },
    };
    // The nine tensors are the shapes `tiny_derived` prices: `qkv`'s rows are the convolution's
    // channels, and `out` reads a row of `value_dim`.
    assert(rows[0].dims[1] == tiny_derived.conv_columns);
    assert(rows[2].dims[1] == tiny_derived.conv_columns);
    assert(rows[8].dims[0] == tiny_derived.value_dim);
    return rows;
}

/// Test helper: the eight mix tensors of block `layer`, with both of that block's norms weighing
/// every element of the wide row by one. The row the mixer reads and the row the router read are
/// then not all zeros: the block leaves a state behind for the next one, and its gate keeps the
/// experts its own router rows single out.
fn image_mix_rows_normed(comptime layer: []const u8) [8]Image_row {
    var rows: [8]Image_row = image_mix_rows(layer);
    assert(rows[0].dims[0] == 8 and rows[4].dims[0] == 8); // both norms, wide as `hc_dim`
    rows[0].bytes = &norm_ones_bytes; // `hc_attn_norm.weight`, the first of the eight
    rows[4].bytes = &norm_ones_bytes; // `hc_ffn_norm.weight`, the fifth
    return rows;
}

/// The wide row's norm weight: one value per element of the image's `hc_dim` of 8.
const norm_ones_bytes: [8 * 4]u8 = tensor_bytes(&@as([8]f32, @splat(1.0)));

/// The image's tensor table, in the order the data section holds it: the model's own tensors, then
/// block 0 (the DeltaNet mixer), then block 1 (full attention). `image_block_one_row` is where a
/// table stops short of block 1, which is a file with no weights for that block.
const image_rows = image_model_rows ++
    image_mix_rows("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows("0") ++
    image_mix_rows("1") ++ image_ffn_rows("1", block_one_logits) ++ image_attention_rows("1");
const image_block_one_row: u64 = image_model_rows.len + image_mix_rows("0").len +
    image_ffn_rows("0", block_zero_logits).len + image_delta_rows("0").len;

/// A second table, walked by its own test below: three blocks with `full_attention_interval` 3, the
/// count `validate` insists divides `block_count`, so the first two blocks bind the recurrent mixer
/// and the third binds full attention, and each of those two norms the wide row into both of its
/// mixes. Two blocks that each run a whole layer is where the walk hands one block's ids and
/// expected ids a window of their own, and the attention block after them is where a route line and
/// a layer line carry nothing at all.
const image_rows_two_delta = image_model_rows ++
    image_mix_rows_normed("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows("0") ++
    image_mix_rows_normed("1") ++ image_ffn_rows("1", block_one_logits) ++ image_delta_rows("1") ++
    image_mix_rows("2") ++ image_ffn_rows("2", block_one_logits) ++ image_attention_rows("2");

/// The image's router rows, three rows of two per block: the row of expert `e` holds `logits[e]`
/// and a zero, so over a mean row whose first value is `v` the three logits are the elements of
/// these rows times `v`. Where the mix left `v` at zero every logit ties and the gate keeps the
/// lower expert indices first; where the mix normed its row `v` is above zero, and the one logit
/// above zero singles its expert out first. Each walk test below pins the pair its block's own gate
/// kept: `0x1` over the un-normed image, `1x0` and `2x0` over the normed one.
const block_zero_logits: [3]f32 = .{ 0, 1, 0 }; // the middle expert leads once the row is normed
const block_one_logits: [3]f32 = .{ 0, 0, 1 }; // and the last one, once that row is normed

/// Test helper: bytes the widest of the two images above holds in its data section. Units: bytes.
const image_data_bytes_max: u64 = @max(
    model_image.image_data_bytes(&image_rows, gguf_file.alignment_default),
    model_image.image_data_bytes(&image_rows_two_delta, gguf_file.alignment_default),
);
/// Test helper: the capacity, in bytes, of the buffer the first of the two images above is written
/// into: its metadata, its infos, the padding before its data section and the section itself.
const image_file_bytes_max: u64 = 8132;

/// Test helper: bytes of the buffer the two-recurrent-block image is written into. Units: bytes.
const image_two_delta_file_bytes_max: u64 = 11268;

/// Test helper: the wide residual each recurrent block of that image leaves, and the experts each
/// block's gate kept. The capture's `ffn_moe_topk-N.bin` holds the ids, so each of the two route
/// lines prints the word `match`. Its `l_last-0.bin` holds block 0's residual, so that block's
/// layer line prints a distance of zero; its `l_last-1.bin` holds `two_delta_captured_1` below, so
/// block 1's line measures a distance instead. The residuals are hex float literals because they
/// are the bits this fixture's layer leaves, and those lines compare them element for element.
const two_delta_after_0: [8]f32 = .{
    0x1.7de25ep0, 0x1.5e77fp1, 0x1.7de25ep0, 0x1.5e77fp1,
    0x1.7de25ep0, 0x1.5e77fp1, 0x1.7de25ep0, 0x1.5e77fp1,
};
const two_delta_after_1: [8]f32 = .{
    0x1.fb17b2p0, 0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
    0x1.fb17b2p0, 0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
};
/// Test helper: the residual block 1's capture records: `two_delta_after_1` with its first value
/// above what this build leaves. One value of the eight moved, so the two operands of that one
/// compare have different norms, and the `rel_l2` the block's line prints names the capture as the
/// side it divides by.
const two_delta_captured_1: [8]f32 = .{
    0x1.8p1,      0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
    0x1.fb17b2p0, 0x1.bd52bap1, 0x1.fb17b2p0, 0x1.bd52bap1,
};
const two_delta_ids_0: [2]u32 = .{ 1, 0 };
const two_delta_ids_1: [2]u32 = .{ 2, 0 };

comptime {
    // What makes that walk measure the windows at all: the second block moved the residual again,
    // and its gate kept a different pair, so reading one block's window at another block's offset
    // meets a capture that does not hold it.
    assert(two_delta_after_0[0] != two_delta_after_1[0]);
    assert(two_delta_after_1[0] != two_delta_captured_1[0]); // block 1's capture disagrees by one
    assert(two_delta_after_0[1] != two_delta_after_1[1]);
    assert(!std.mem.eql(u32, &two_delta_ids_0, &two_delta_ids_1));
}

/// Test helper: the metadata the image declares: the architecture, the 26 `qwen4exp.*` counts
/// `model/config.zig` reads, and one entry more, which `from_metadata` asserts a file holds. The
/// PLE gate is absent, which is what leaves the model with no PLE block to bind. The counts are
/// the ones the table above holds dimensions for: an embedding of 2 over 4 streams of a low rank
/// of 1, one key head and one value head of one element each, one DeltaNet mixer of 6 channels
/// and 2 taps over a state of 2 by 2, and three experts of two values each, `kept` of them kept.
/// `interval` is `full_attention_interval`, the count that decides which blocks bind a
/// full-attention mixer: every `interval`-th block, counting from one. `count` is `block_count`,
/// which `validate` insists the interval divides. `kept` is `expert_used_count`, the number of the
/// three experts one block's gate keeps; `validate` refuses a count only above `expert_count`, so a
/// model may keep none.
const image_scalar_specs = [_]model_testing.Spec{
    .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
    .{ .key = "general.name", .value = .{ .string = "tiny" } },
    .{ .key = "qwen4exp.block_count", .value = .{ .int32 = 0 } }, // the count the walk varies
    .{ .key = "qwen4exp.context_length", .value = .{ .int32 = 32 } },
    .{ .key = "qwen4exp.embedding_length", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.attention.head_count", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.key_length", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.value_length", .value = .{ .int32 = 1 } },
    .{
        .key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .value = .{ .float32 = fixture_epsilon },
    },
    .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.rope.freq_base", .value = .{ .float32 = 10000.0 } },
    .{ .key = "qwen4exp.expert_count", .value = .{ .int32 = 3 } },
    .{ .key = "qwen4exp.expert_used_count", .value = .{ .int32 = 0 } }, // the count the walk varies
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.full_attention_interval", .value = .{ .int32 = 0 } }, // and this one
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.ssm.state_size", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.ssm.group_count", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.ssm.inner_size", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .int32 = 4 } },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .int32 = 1 } },
};

/// Test helper: the one array-valued entry of the image's metadata.
const image_array_specs = [_]model_testing.Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &[_]i32{ 1, 1, 0, 0 } },
    },
};

/// Test helper: the scalar metadata entries with the three counts the walk tests vary filled in.
fn image_specs(count: i32, interval: i32, kept: i32) [image_scalar_specs.len]model_testing.Spec {
    var specs: [image_scalar_specs.len]model_testing.Spec = image_scalar_specs;
    var varied: u64 = 0; // units: of the three varying counts, the rows the table holds
    for (&specs) |*spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.block_count")) {
            spec.value = .{ .int32 = count };
            varied += 1;
        } else if (std.mem.eql(u8, spec.key, "qwen4exp.expert_used_count")) {
            spec.value = .{ .int32 = kept };
            varied += 1;
        } else if (std.mem.eql(u8, spec.key, "qwen4exp.full_attention_interval")) {
            spec.value = .{ .int32 = interval };
            varied += 1;
        }
    }
    assert(varied == 3); // each varying count is one row of the table, named once
    assert(image_scalar_specs.len + image_array_specs.len == 28); // units: entries in the metadata
    return specs;
}

/// Test helper: the image file: `rows` as its tensor table, each row at its own aligned offset in
/// the data section, over the metadata above. The answer views `buffer`, which the caller keeps
/// alive.
fn image_file(
    buffer: []u8,
    rows: []const Image_row,
    count: i32,
    interval: i32,
    kept: i32,
) ![]const u8 {
    var section: [image_data_bytes_max]u8 = undefined; // the section, assembled before it is placed
    const specs: [image_scalar_specs.len]model_testing.Spec = image_specs(count, interval, kept);
    return model_image.image_file(buffer, &section, .{
        .entries = &specs,
        .arrays = &image_array_specs,
        .tensors = rows,
        .alignment_bytes = gguf_file.alignment_default,
    });
}

/// Test helper: the two paths `check_model` opens a capture at: the shard inside the capture
/// directory, and that directory itself, named from the temporary root the parser is given.
const image_paths = struct {
    shard: []const u8,
    reference: []const u8,
    image_bytes: u64, // units: bytes of the image written as the shard
};

/// Test helper: the image built from `rows`, written as the capture's shard, and the two paths
/// above. The answers view `buffer`, which the caller keeps alive.
fn write_image_capture(
    io: std.Io,
    captured: *std.testing.TmpDir,
    buffer: []u8,
    shard_buffer: []u8,
    reference_buffer: []u8,
    rows: []const Image_row,
    count: i32,
    interval: i32,
    kept: i32,
) !image_paths {
    const image: []const u8 = try image_file(buffer, rows, count, interval, kept);
    try captured.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    return .{
        .shard = gguf_testing.tmp_path(shard_buffer, captured, gguf_testing.fixture_shard_name),
        .image_bytes = image.len,
        .reference = std.fmt.bufPrint(
            reference_buffer,
            "{s}/{s}",
            .{ gguf_testing.tmp_subdirectory, captured.sub_path },
        ) catch unreachable, // two path parts, which `tmp_path`'s buffers already fit
    };
}

/// Test helper: the whole command over the image above, and the `nodes/` directory of `node_names`
/// when the test wants a capture that recorded the tensors its graph computed.
/// Test helper: the whole command over the image above, with a capture whose `l_last-0.bin` holds
/// the residual block 0 leaves and whose `ffn_moe_topk-0.bin` holds `recorded` as the experts block
/// 0's gate kept -- or, when `recorded` is null, no routing file at all, which is a capture that
/// recorded no route for a block this build runs a layer over. `kept` is the image's
/// `expert_used_count`. The capture directory and the file buffers live here, and the walk is over
/// before the helper returns.
fn walk_image_capture(
    io: std.Io,
    alloc: std.mem.Allocator,
    printed: *Writer,
    refused: *Writer,
    recorded: ?[]const u32,
    kept: i32,
    node_names: ?[]const []const u8,
) !void {
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();

    // The capture: the wide residual before block 0, the residual block 0 leaves, and the experts
    // its gate kept.
    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try write_capture(io, &captured_dir, &row, streams, 7);

    // The wide residual block 0's layer leaves: every stream still holding the embedding row. All
    // eight of the block's hyper-connection tensors are zero rows, so its normalised row `xn` is
    // zero, the mean of the streams it gates is zero, and both of the block's answers -- the mixer
    // over a zero row and the feed forward over a zero row -- are zero rows too, which the combine
    // adds to each stream. The residual the layer started from is the embedding row in all four
    // streams, so the residual it hands the next block is that same one.
    const after: [8]f32 = .{ 1, 2, 1, 2, 1, 2, 1, 2 }; // 4 streams of the row 1 2
    try write_layer_residual(io, &captured_dir, 0, &after);
    var names: [4][]const u8 = .{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "ffn_moe_topk-0.bin",
    };
    var listed: u64 = 3; // units: capture files written, before any routing file
    if (recorded) |ids| { // the capture's own record of the experts this block's gate kept
        try write_routing(io, &captured_dir, 0, ids);
        listed += 1;
    }
    if (node_names) |nodes| try write_node_capture(io, &captured_dir, nodes, 2);
    try write_digest_list(io, &captured_dir, names[0..listed]);

    var file_buffer: [image_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: image_paths = try write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &image_rows,
        2,
        2,
        kept,
    );

    try check_model(
        io,
        alloc,
        .{ .reference = paths.reference, .json = false },
        paths.shard,
        printed,
        refused,
    );
}

/// Test helper: the whole command over the two-recurrent-block table, with a capture holding the
/// wide residual each block's layer leaves and the experts each block's gate kept. The capture
/// directory and the file buffers live here, and the walk is over before the helper returns.
fn walk_two_delta_capture(
    io: std.Io,
    alloc: std.mem.Allocator,
    printed: *Writer,
    refused: *Writer,
) !void {
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();

    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try write_capture(io, &captured_dir, &row, streams, 7);
    try write_layer_residual(io, &captured_dir, 0, &two_delta_after_0);
    try write_layer_residual(io, &captured_dir, 1, &two_delta_captured_1);
    try write_routing(io, &captured_dir, 0, &two_delta_ids_0);
    try write_routing(io, &captured_dir, 1, &two_delta_ids_1);
    try write_digest_list(io, &captured_dir, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
        "ffn_moe_topk-0.bin",
        "ffn_moe_topk-1.bin",
    });

    var file_buffer: [image_two_delta_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: image_paths = try write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &image_rows_two_delta,
        3,
        3,
        2,
    );
    // Pinned to the fixture: the image this table builds is exactly as long as the buffer it was
    // built into, so that constant is the table's size and not slack above it.
    assert(paths.image_bytes == image_two_delta_file_bytes_max);

    try check_model(
        io,
        alloc,
        .{ .reference = paths.reference, .json = false },
        paths.shard,
        printed,
        refused,
    );
}

test "two recurrent blocks walk, and each block's own ids meet its own capture" {
    // Block 1 is recurrent too here (`full_attention_interval` 3 over three blocks), and both
    // blocks norm the wide row into both of their mixes, so the walk runs a whole layer over each
    // of them and each block's gate answers on a row of its own. The capture holds both lists of
    // experts, so both route lines carry the word `match`. Block 0's residual is the one its
    // capture records, so its layer line prints a distance of zero; block 1's capture is one value
    // off what its layer left, so that line prints a distance of its own. The attention block after
    // them answers `missing` twice.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_two_delta_capture(io, alloc, &out, &refused);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 1x0 x 2 match\n" ++ // block 0's gate, and the capture's are the same pair
            "ffn 1 route 2x0 x 2 match\n" ++ // block 1's own gate kept a different pair
            "ffn 2 route  x 0 missing\n" ++ // no FFN ran for the block this build skips
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1\n" ++
            // block 1's capture record is one value off what its layer left, and that distance is
            // the norm over the capture's own eight values
            "layer 2 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a block this build runs a layer over, with no routing in the capture, says missing" {
    // The digest list of the two-block image's capture leaves `ffn_moe_topk-0.bin` out altogether:
    // the gate still kept its two experts, and there is nothing to compare them with, so the line
    // names the ids and their count and answers `missing` instead of a verdict.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_image_capture(io, alloc, &out, &refused, null, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 missing\n" ++ // the ids stand; no capture file names them
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "the command walks two blocks: the mixer prints numbers, the attention block says missing" {
    // The image above is a whole qwen4exp model two blocks deep, and its metadata declares
    // `block_count` 2 with `full_attention_interval` 2, so block 0 runs the DeltaNet mixer and
    // block 1 binds a full-attention mixer this build runs nowhere. The report therefore prints one
    // layer line per block: block 0 with the numbers of a layer the command really walked, block 1
    // saying `missing`. Every block's route line comes before all of those, and block 1's says
    // `missing` too: no FFN ran for it, so nothing was compared. The loop bound is what this test
    // walks to: a bound that reached a third block would bind `blk.2.*`, which the file does not
    // hold, and the call below would answer `MissingTensor`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    // The capture records the same experts the gate keeps: the three router rows all answer zero
    // over the zero row the FFN reads, so the gate keeps the two lowest indices, in that order.
    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 1 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 match\n" ++ // the gate's ids, and the capture's are the same
            "ffn 1 route  x 0 missing\n" ++ // no FFN ran for the block this build skips
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a route the capture recorded in another order says reordered" {
    // The same image and the same walk, with the capture's routing file holding the two experts the
    // other way round: the ids are the same set, so only the order the gate wrote them in tells the
    // two sides apart, and the line says `reordered` rather than `match` or `differ`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 0 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 reordered\n" ++
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a route the capture recorded for other experts says differ" {
    // The same walk with `ffn_moe_topk-0.bin` holding experts 0 and 2 where the gate kept 0 and 1:
    // the two lists hold the same count of experts and one expert apiece that the other lacks, so
    // the count alone does not answer it and the line says `differ`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 2 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 differ\n" ++
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a route the capture recorded with one expert twice says differ" {
    // `ffn_moe_topk-0.bin` holds expert 1 in both slots where the gate kept 0 and 1. The reader
    // refuses only a negative id, so a recorded list may hold one expert twice and hold no room
    // for the expert the gate kept: the line says `differ`, because it is the gate's ids that have
    // to stand in the capture's list, never the other way round.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 1 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 differ\n" ++ // 0 is missing from the capture's two slots
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a block whose gate keeps no expert runs its layer and reads no routing file" {
    // The same two-block image with `expert_used_count` 0: the gate has no ids of its own, so the
    // command asks the capture for no routing file and its route line carries no ids and no
    // verdict. The layer ran all the same -- its line carries the numbers of the residual it left,
    // not `missing` -- and the walk answers without refusing.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_image_capture(io, alloc, &out, &refused, null, 0, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route  x 0 missing\n" ++ // an empty route, and nothing to compare it with
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++ // the layer ran, so its numbers stand
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a routing id the capture stores as negative stops the command, naming the file" {
    // The same image and walk, with `ffn_moe_topk-0.bin` holding `-1` for block 0's first expert.
    // No expert has that id, so the reader refuses the file, the report prints no line at all, and
    // the command answers the error below -- where a capture whose ids merely disagree with the
    // gate's, the test above, still prints a report and says `differ`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try std.testing.expectError(
        model_reference.Error.BadRoutingId,
        walk_image_capture(io, alloc, &out, &refused, &[_]u32{ std.math.maxInt(u32), 1 }, 2, null),
    );

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings("", printed.items); // the report never started
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings(
        "forward: ffn_moe_topk-0.bin: BadRoutingId\n",
        refused_written.items,
    );
}

test "a model whose file stops short of a block frees the walk's list of checkpoints" {
    // The same image with block 1's rows left out of its tensor table: block 0 steps, its diff is
    // appended, and binding block 1 answers `MissingTensor`. The list allocated for the walk has
    // one entry in it by then, so the `errdefer` that frees it is what this test spends its
    // allocator on: `std.testing.allocator` fails the test for a list that is never freed.
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();
    try write_capture(io, &captured_dir, &[_]f32{ 1, 2 }, 4, 7);
    try write_layer_residual(io, &captured_dir, 0, &[_]f32{ 1, 2, 1, 2, 1, 2, 1, 2 });
    try write_digest_list(io, &captured_dir, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
    });

    var file_buffer: [image_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: image_paths = try write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        image_rows[0..image_block_one_row],
        2,
        2,
        2,
    );

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try std.testing.expectError(
        model_weights.Error.MissingTensor,
        check_model(
            io,
            alloc,
            .{ .reference = paths.reference, .json = false },
            paths.shard,
            &out,
            &refused,
        ),
    );
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", printed.items); // the report starts after the walk ends
    try std.testing.expectEqualStrings("", refused_written.items); // and it refuses without a line
}

test "the image declares the config numbers that price its tensors" {
    // Four of them price nothing this build binds, so nothing else in the tree says what they are:
    // the context length, the rope layout and the indexer's top-k. They are written down here
    // because the tensors above are priced from the metadata that holds them.
    const alloc = std.testing.allocator;
    var buffer: [image_file_bytes_max]u8 = undefined;
    const image: []const u8 = try image_file(&buffer, &image_rows, 2, 2, 2);
    const image_bytes: u64 = @intCast(image.len);
    try std.testing.expectEqual(@as(u64, image_file_bytes_max), image_bytes); // the buffer is exact
    var parsed: gguf_file.File = try gguf_file.parse(alloc, image);
    defer gguf_file.deinit(&parsed, alloc);
    const config: model_config.Config = try model_config.from_metadata(&parsed);
    try std.testing.expectEqual(@as(u32, 32), config.context_length);
    try std.testing.expectEqual(@as(u32, 2), config.rope_dimension_count);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 1, 1, 0, 0 }, &config.rope_dimension_sections);
    try std.testing.expectEqual(@as(u32, 1), config.indexer_top_k);
}

/// Test helper: the whole command over the two-block image, with its allocator named, so
/// `checkAllAllocationFailures` can fail one allocation at a time. The sinks discard: what this
/// pins is that the run of f32 values, the parsed shard, the digest list and the walk's list of
/// checkpoints are all freed whichever allocation refuses.
fn check_with_allocator(allocator: std.mem.Allocator, paths: *const image_paths) !void {
    var report_buffer: [512]u8 = undefined;
    var report: Writer.Discarding = Writer.Discarding.init(&report_buffer);
    var refused_buffer: [128]u8 = undefined;
    var refused: Writer.Discarding = Writer.Discarding.init(&refused_buffer);
    try check_model(
        std.testing.io,
        allocator,
        .{ .reference = paths.reference, .json = false },
        paths.shard,
        &report.writer,
        &refused.writer,
    );
    // The capture holds a model that binds, so the walk answers without refusing: the report holds
    // at least the bytes of `report_lines`, and the refusal sink holds nothing.
    assert(report.fullCount() >= report_lines.len);
    assert(refused.fullCount() == 0);
}

test "the command's walk frees everything it allocated when one of those allocations fails" {
    // The walk over a model that binds: `open`, the token list, the parsed shard, the run of f32
    // values the mixer steps over, each residual read and the list of checkpoints. `mixer_run`
    // hands its run to the caller only after the carve succeeds, so a refusal between the two is a
    // path with an owner only the `errdefer` above it.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2 }, 4, 7);
    try write_layer_residual(std.testing.io, &tmp, 0, &[_]f32{ 0, 0, 1, 2, 1, 2, 1, 2 });
    try write_digest_list(std.testing.io, &tmp, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
    });

    var file_buffer: [image_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: image_paths = try write_image_capture(
        std.testing.io,
        &tmp,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &image_rows,
        2,
        2,
        2,
    );
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        check_with_allocator,
        .{&paths},
    );
}

/// Test helper: the PLE group of a config that declares one head of one n-gram order. Of the whole
/// `Config`, `model_ple.shape` reads this head count -- it prices one gathered row of `ple_dim`
/// values per head -- and the n-gram size, the columns of conv history between two taps.
/// `model_image.tiny_ple` holds the widths those rows go between.
const ple_one_head: model_config.Config = blk: {
    var config: model_config.Config = std.mem.zeroes(model_config.Config);
    config.ple.head_count = 1; // units: heads the run prices a gathered row for
    config.ple.ngram_size = 2; // units: ids in the window, and the dilation of the conv
    break :blk config;
};

/// Test helper: `ple_run` with the allocator its caller hands it, so the test below can fail its
/// one allocation in turn. The run of values the stage carves is freed on the way out.
fn ple_run_with_allocator(allocator: std.mem.Allocator) !void {
    const derived: model_weights.Derived = model_image.tiny_ple;
    const stage: Ple_run = try ple_run(allocator, &ple_one_head, &derived);
    allocator.free(stage.memory);
}

test "every allocation of a PLE run failing is reported, and none of them leaks" {
    // The stage's run is the one allocation `ple_run` makes, so the checker fails that one and no
    // other, and the freed run must leave the testing allocator empty on every way out.
    try std.testing.checkAllAllocationFailures(std.testing.allocator, ple_run_with_allocator, .{});
}

// --- A walk of a model that injects PLE at one of its blocks ----------------------------------

/// Test helper: the counts that ask for a PLE block, and the counts `read_ple` reads with them: the
/// gate names block 1, over one n-gram order of one head, a convolution of three taps, and a
/// per-layer embedding as wide as the model's own embedding. The two multipliers, the EOS id and
/// the token the capture names are the ones `src/model/ple_test.zig` hashes a row index from by
/// hand, and the head's modulus is the row count of the table below.
const image_ple_scalar_specs = [_]model_testing.Spec{
    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .int32 = 2 } },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .int32 = 1 } },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .int32 = 3 } },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .int32 = 100 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .int32 = 2 } },
};

/// Test helper: the array entries of that group: the gate of the one block, the multiplier of each
/// of the two n-gram orders, and the one head's offset and modulus in the table below.
const image_ple_array_specs = [_]model_testing.Array_spec{
    .{ .key = "qwen4exp.ple.layers", .elements = .{ .int32_array = &[_]i32{1} } },
    .{ .key = "qwen4exp.ple.layer_multipliers", .elements = .{ .uint64_array = &[_]u64{ 3, 5 } } },
    .{ .key = "qwen4exp.ple.head_offsets", .elements = .{ .uint64_array = &[_]u64{0} } },
    .{ .key = "qwen4exp.ple.head_vocab_sizes", .elements = .{ .uint64_array = &[_]u64{3} } },
};

/// The per-layer embedding the one head gathers from: three rows of the image's two values, only
/// row 1 of which weighs anything. Token 7 with nothing in front of it hashes `(7 *% 3) ^ (100 *%
/// 5)`, which is 481, and the head takes `481 % 3 + 0` -- row 1, the row of 4 and 8.
const ple_table_values: [6]f32 = .{ 0, 0, 4, 8, 0, 0 };
const ple_table_bytes: [ple_table_values.len * 4]u8 = tensor_bytes(&ple_table_values);

/// The value projection, two rows of two: it doubles each value of the gathered row.
const ple_value_bytes: [4 * 4]u8 = tensor_bytes(&[_]f32{ 2, 0, 0, 2 });

/// Test helper: block `layer`'s six PLE tensors. The key projection is all zeros under norm weights
/// of one, so every stream's score is zero and its gate exactly one half; the value projection
/// doubles the gathered row, so the half gate hands each stream that row whole; and every conv tap
/// is zero, which after `silu` adds nothing to it.
fn image_ple_rows(comptime layer: []const u8) [6]Image_row {
    return .{
        .{
            .name = image_name(layer, "ple_key.weight"),
            .dims = .{ 2, 8, 1, 1 }, // `n_embd` values by `hc_dim` rows
            .bytes = &image_zeros(16),
        },
        .{
            .name = image_name(layer, "ple_value.weight"),
            .dims = .{ 2, 2, 1, 1 }, // `n_embd` values by `n_embd` rows
            .bytes = &ple_value_bytes,
        },
        .{
            .name = image_name(layer, "ple_norm_key.weight"),
            .dims = .{ 8, 1, 1, 1 }, // one weight per element of the wide row
            .bytes = &norm_ones_bytes,
        },
        .{
            .name = image_name(layer, "ple_norm_query.weight"),
            .dims = .{ 8, 1, 1, 1 },
            .bytes = &norm_ones_bytes,
        },
        .{
            .name = image_name(layer, "ple_norm_conv.weight"),
            .dims = .{ 8, 1, 1, 1 },
            .bytes = &norm_ones_bytes,
        },
        .{
            .name = image_name(layer, "ple_conv1d.weight"),
            .dims = .{ 3, 8, 1, 1 }, // `ple_conv_kernel` taps per element of the wide row
            .bytes = &image_zeros(24),
        },
    };
}

/// A third table, walked by the test below: the two-recurrent-block image, its PLE table, and a PLE
/// mix at block 1. That block's own eight mix tensors are the zero rows of `image_mix_rows`, so its
/// mixer and its feed forward each answer a zero row and the injection is the only thing that moves
/// the wide row on its way through block 1. Block 0 is the normed one, unchanged.
const image_rows_ple = image_model_rows ++ [_]Image_row{.{
    .name = "per_layer_token_embd.weight",
    .dims = .{ 2, 3, 1, 1 }, // `ple_dim` values in each of the `ple_rows_min` rows
    .bytes = &ple_table_bytes,
}} ++
    image_mix_rows_normed("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows("0") ++
    image_mix_rows("1") ++ image_ffn_rows("1", block_one_logits) ++ image_delta_rows("1") ++
    image_ple_rows("1") ++
    image_mix_rows("2") ++ image_ffn_rows("2", block_one_logits) ++ image_attention_rows("2");

/// Test helper: the wide row block 1's layer leaves in that walk: the row block 0 left, which the
/// two tables share, with the gathered row added to each of the four streams. The value projection
/// doubles the row and each stream's gate is one half, so what each stream gains is exactly 4 and
/// 8; the convolution of a history of nothing adds nothing.
const ple_after_1: [8]f32 = .{
    0x1.5f7898p2, 0x1.579dfcp3, 0x1.5f7898p2, 0x1.579dfcp3,
    0x1.5f7898p2, 0x1.579dfcp3, 0x1.5f7898p2, 0x1.579dfcp3,
};

/// The experts block 1's gate kept in that walk: its mix rows are zeros, so all three of its router
/// rows answer zero, and a tie keeps the two lowest expert indices, in that order.
const ple_ids_1: [2]u32 = .{ 0, 1 };

/// Test helper: the row length of each PLE stage file the walk below writes, in
/// `model_reference.ple_stage_names` order, from the counts that image declares: `n_embd` 2 and
/// `hyper_connection_count` 4 make a wide row of 8; `ple_ngram_size` 2 with
/// `ple_heads_per_ngram` 1 is one head, and `embedding_length_per_layer_input` 2 makes its gather 2
/// values wide; one gate per stream.
const ple_stage_lengths: [model_reference.ple_stage_count]u64 = .{ 2, 8, 2, 8, 8, 4, 8, 8, 8, 8 };

comptime {
    assert(ple_stage_lengths[0] == 1 * 2); // one head of two gathered table values
    assert(ple_stage_lengths[1] == 2 * 4); // the wide row: `n_embd` times the streams
    assert(ple_stage_lengths[2] == 2); // one value row, shared by every stream
    assert(ple_stage_lengths[5] == 4); // one gate per stream
}

/// Test helper: the values every PLE stage file of the walk below holds, cut to that stage's own
/// length. Distinct per index, so a file read at the wrong offset or for the wrong stage answers
/// other numbers.
const ple_stage_fixture: [8]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };

comptime {
    // What makes that walk measure the injection at all: the row block 1 leaves is the row block 0
    // left, moved by the pair the stage adds, and it is not the row a block with no stage to step
    // would leave. Each stream carries the same pair, as the graph's broadcast leaves it.
    assert(ple_after_1[0] == two_delta_after_0[0] + 4.0);
    assert(ple_after_1[1] == two_delta_after_0[1] + 8.0);
    assert(ple_after_1[0] != two_delta_after_0[0]);
    assert(ple_after_1[1] != two_delta_after_0[1]);
    assert(ple_after_1[2] == ple_after_1[0]);
}

/// Test helper: bytes the PLE image above holds in its data section. Units: bytes.
const image_ple_data_bytes_max: u64 = model_image.image_data_bytes(
    &image_rows_ple,
    gguf_file.alignment_default,
);

/// Test helper: the capacity, in bytes, of the buffer that image is written into: its metadata, its
/// infos, the padding before its data section and the section itself.
const image_ple_file_bytes_max: u64 = 12_580;

/// Test helper: the capture directory of the PLE walk below: the wide row each of the image's two
/// recurrent blocks leaves, the experts each block's gate kept, and one file per PLE stage of block
/// 1. Every stage file holds a row of distinct values no stage of this image answers: the ten stage
/// lines then carry the distance to those rows, and a line that reads the wrong stage, the wrong
/// window or the wrong name carries different numbers. With `stages_in_the_digest_list` false, the
/// ten stage files sit in the directory while the digest list leaves them off: the command then has
/// no checksum for the file it wants, which is the answer a capture that recorded the block but no
/// stage of it gives.
fn write_ple_capture(
    io: std.Io,
    dir: *std.testing.TmpDir,
    stages_in_the_digest_list: bool,
) !void {
    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try write_capture(io, dir, &row, streams, 7);
    try write_layer_residual(io, dir, 0, &two_delta_after_0);
    try write_layer_residual(io, dir, 1, &ple_after_1);
    try write_routing(io, dir, 0, &two_delta_ids_0);
    try write_routing(io, dir, 1, &ple_ids_1);
    // One name per stage, built by the reference's own name builder and kept in one run of bytes
    // that outlives the digest list written from them.
    const fixed_names: u64 = 6; // the capture files this walk already wrote
    var names: [fixed_names + model_reference.ple_stage_count][]const u8 = undefined;
    names[0] = model_reference.residual_first_name;
    names[1] = model_reference.token_list_name;
    names[2] = "l_last-0.bin";
    names[3] = "l_last-1.bin";
    names[4] = "ffn_moe_topk-0.bin";
    names[5] = "ffn_moe_topk-1.bin";
    var name_store: [
        (fixed_names + model_reference.ple_stage_count) *
            model_reference.ple_stage_name_bytes_max
    ]u8 = undefined;
    for (0..model_reference.ple_stage_count) |index| {
        var name_buffer: [model_reference.ple_stage_name_bytes_max]u8 = undefined;
        const name: []const u8 = model_reference.Reference.ple_stage_name(&name_buffer, 1, index);
        const at: u64 = (fixed_names + index) * model_reference.ple_stage_name_bytes_max;
        @memcpy(name_store[at..][0..name.len], name);
        names[fixed_names + index] = name_store[at..][0..name.len];
        const stage_row: []const f32 = ple_stage_fixture[0..ple_stage_lengths[index]];
        try write_stage_file(io, dir, name, stage_row);
    }
    if (stages_in_the_digest_list) {
        try write_digest_list(io, dir, &names);
    } else {
        try write_digest_list(io, dir, names[0..fixed_names]);
    }
}

/// Test helper: the whole command over the PLE image, with a capture holding the wide row each of
/// its two recurrent blocks leaves and the experts each block's gate kept. The capture directory
/// and the file buffers live here, and the walk is over before the helper returns.
fn walk_ple_capture(
    io: std.Io,
    alloc: std.mem.Allocator,
    printed: *Writer,
    refused: *Writer,
    stages_in_the_digest_list: bool,
    as_json: bool,
) !void {
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();
    try write_ple_capture(io, &captured_dir, stages_in_the_digest_list);

    var file_buffer: [image_ple_file_bytes_max]u8 = undefined;
    var section: [image_ple_data_bytes_max]u8 = undefined; // the section, assembled then placed
    const specs: [image_scalar_specs.len + image_ple_scalar_specs.len]model_testing.Spec =
        image_specs(3, 3, 2) ++ image_ple_scalar_specs;
    const arrays: [image_array_specs.len + image_ple_array_specs.len]model_testing.Array_spec =
        image_array_specs ++ image_ple_array_specs;
    const image: []const u8 = try model_image.image_file(&file_buffer, &section, .{
        .entries = &specs,
        .arrays = &arrays,
        .tensors = &image_rows_ple,
        .alignment_bytes = gguf_file.alignment_default,
    });
    // Pinned to the fixture: the image this table builds is exactly as long as the buffer it was
    // built into, so that constant is the table's size and not slack above it.
    assert(image.len == image_ple_file_bytes_max);

    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    try captured_dir.dir.writeFile(io, .{
        .sub_path = gguf_testing.fixture_shard_name,
        .data = image,
    });
    const shard: []const u8 = gguf_testing.tmp_path(
        &shard_buffer,
        &captured_dir,
        gguf_testing.fixture_shard_name,
    );
    const reference: []const u8 = std.fmt.bufPrint(
        &reference_buffer,
        "{s}/{s}",
        .{ gguf_testing.tmp_subdirectory, captured_dir.sub_path },
    ) catch unreachable; // two path parts, which `tmp_path`'s buffers already fit

    const request: forward_module.Request = .{ .reference = reference, .json = as_json };
    try check_model(io, alloc, request, shard, printed, refused);
}

test "the walk gathers the token's PLE rows and injects them" {
    // Block 1 is the one block of this image that declares a PLE mix, so the walk hashes the
    // capture's one token into the table rows once and hands the stage to that block and to no
    // other: block 0 carries no mix, and block 2 binds a mixer this build runs nowhere. The capture
    // holds the row block 1's layer leaves, which is block 0's row with the gathered row added to
    // every stream, so that block's layer line prints a distance of zero -- and a stage that
    // gathered nothing, or injected nowhere, would leave a row the capture does not hold.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_ple_capture(io, alloc, &out, &refused, true, false);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        ple_report_head ++
            // One line per stage file, each the distance from that file's row to the buffer the
            // stage holds under that name: the numbers are the fixture's, and every stage's pair
            // differs from its neighbours', so a line that reads another stage answers others.
            "ple_embd max_abs 6e0 rel_l2 3e0\n" ++
            "ple_key-1 max_abs 8e0 rel_l2 1e0\n" ++
            "ple_value-1 max_abs 1.4e1 rel_l2 7e0\n" ++
            "ple_key_normed-1 max_abs 8e0 rel_l2 1e0\n" ++
            "ple_query_normed-1 max_abs 6.758136987686157e0 rel_l2 8.304102265836562e-1\n" ++
            "ple_gate-1 max_abs 3.5e0 rel_l2 8.366600265340756e-1\n" ++
            "ple_gated_value-1 max_abs 6e0 rel_l2 6.103679378930738e-1\n" ++
            "ple_conv_in-1 max_abs 6.73508894443512e0 rel_l2 8.318564779491534e-1\n" ++
            "ple_conv_out-1 max_abs 8e0 rel_l2 1e0\n" ++
            "ple_out-1 max_abs 8.738035202026367e0 rel_l2 9.40904056885718e-1\n" ++
            ple_report_tail,
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "a capture with the injecting block and no stage of it names every stage missing" {
    // The same walk, with the ten stage files in the directory and off the digest list: none of
    // them has a checksum, so every stage line says so instead of printing numbers, and the walk
    // still runs to the end of the report.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try walk_ple_capture(io, alloc, &out, &refused, false, false);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        ple_report_head ++
            "ple_embd missing\n" ++ // no checksum for the stage file, so no numbers to print
            "ple_key-1 missing\n" ++
            "ple_value-1 missing\n" ++
            "ple_key_normed-1 missing\n" ++
            "ple_query_normed-1 missing\n" ++
            "ple_gate-1 missing\n" ++
            "ple_gated_value-1 missing\n" ++
            "ple_conv_in-1 missing\n" ++
            "ple_conv_out-1 missing\n" ++
            "ple_out-1 missing\n" ++
            ple_report_tail,
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "the walk reports the same PLE stages in JSON, with its numbers and without them" {
    // The `--json` form of the two walks above: one record per stage, naming the stage and its
    // block, and answering either the fixture's two distances or `missing`. Deleting either print
    // in `print_stage` leaves a record that is not one of these texts.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var with_list: std.ArrayList(u8) = .empty;
    var with: Writer = try capture(&with_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);
    try walk_ple_capture(io, alloc, &with, &refused, true, true);
    var with_json: std.ArrayList(u8) = Writer.toArrayList(&with);
    defer with_json.deinit(alloc);
    for (ple_stage_json_records) |record| {
        // The record appears in the report the walk printed.
        try std.testing.expect(std.mem.indexOf(u8, with_json.items, record) != null);
    }

    var without_list: std.ArrayList(u8) = .empty;
    var without: Writer = try capture(&without_list);
    try walk_ple_capture(io, alloc, &without, &refused, false, true);
    var without_json: std.ArrayList(u8) = Writer.toArrayList(&without);
    defer without_json.deinit(alloc);
    for (ple_stage_json_missing_records) |record| {
        try std.testing.expect(std.mem.indexOf(u8, without_json.items, record) != null);
    }

    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

/// Test helper: the JSON record of each PLE stage of the walk fixture, in the order the report
/// prints them, with the distances to the fixture's own rows.
const ple_stage_json_records: [model_reference.ple_stage_count][]const u8 = .{
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_embd\",\"block\":1,\"max_abs\":6e0,\"rel_l2\":3e0}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_key-1\",\"block\":1,\"max_abs\":8e0,\"rel_l2\":1e0}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_value-1\",\"block\":1," ++
        "\"max_abs\":1.4e1,\"rel_l2\":7e0}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_key_normed-1\",\"block\":1," ++
        "\"max_abs\":8e0,\"rel_l2\":1e0}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_query_normed-1\",\"block\":1," ++
        "\"max_abs\":6.758136987686157e0,\"rel_l2\":8.304102265836562e-1}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_gate-1\",\"block\":1," ++
        "\"max_abs\":3.5e0,\"rel_l2\":8.366600265340756e-1}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_gated_value-1\",\"block\":1," ++
        "\"max_abs\":6e0,\"rel_l2\":6.103679378930738e-1}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_conv_in-1\",\"block\":1," ++
        "\"max_abs\":6.73508894443512e0,\"rel_l2\":8.318564779491534e-1}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_conv_out-1\",\"block\":1," ++
        "\"max_abs\":8e0,\"rel_l2\":1e0}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_out-1\",\"block\":1," ++
        "\"max_abs\":8.738035202026367e0,\"rel_l2\":9.40904056885718e-1}",
};

/// Test helper: the same ten records when the capture holds no checksum for the stage file.
const ple_stage_json_missing_records: [model_reference.ple_stage_count][]const u8 = .{
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_embd\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_key-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_value-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_key_normed-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_query_normed-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_gate-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_gated_value-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_conv_in-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_conv_out-1\",\"block\":1,\"missing\":true}",
    "{\"checkpoint\":\"ple\",\"stage\":\"ple_out-1\",\"block\":1,\"missing\":true}",
};

/// Test helper: the report lines the PLE walk prints ahead of its ten stage lines, and the one it
/// prints after them. Both walks print them unchanged.
const ple_report_head: []const u8 =
    "input max_abs 0e0 rel_l2 0e0\n" ++
    "ffn 0 route 1x0 x 2 match\n" ++ // block 0 normed its row, and kept its own pair
    "ffn 1 route 0x1 x 2 match\n" ++ // block 1's zero row ties every expert
    "ffn 2 route  x 0 missing\n" ++ // no FFN ran for the block this build skips
    "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
    "layer 1 max_abs 0e0 rel_l2 0e0\n" ++ // the injected row, equal to the capture's
    "layer 2 missing\n";

/// Test helper: the last line of the report, after the stage lines.
const ple_report_tail: []const u8 = "logits missing\n";

test "a capture that recorded nodes prints one line per row of its index, in that order" {
    // The index of this capture names three nodes out of block order, and this build keeps no
    // buffer for any of their stems: the report answers one `missing` line each, in the order the
    // index lists them and nowhere else. The walk holds one comparison slot per index row from
    // before its first block to after its last, so the list the walk allocates leaves with it.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    const node_names: [3][]const u8 = .{
        "0089-ffn_moe_weights-1.bin", // the line order is the index's, not the walk's
        "0003-hc_perm-0.bin",
        "0085-ffn_moe_probs-0.bin",
    };
    try walk_image_capture(io, alloc, &out, &refused, null, 2, &node_names);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 missing\n" ++ // the ids stand; no capture file names them
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "node 0089-ffn_moe_weights-1.bin missing\n" ++
            "node 0003-hc_perm-0.bin missing\n" ++
            "node 0085-ffn_moe_probs-0.bin missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

/// Test helper: the capture of the tests above with the two node lists written as `index_body` and
/// `node_sums_body`, and no node file: a test that asks what the command prints for a node capture
/// the reader stops at. `top` replaces the digest list `write_capture` wrote, when it is not null.
fn write_refusal_capture(
    io: std.Io,
    tmp: *std.testing.TmpDir,
    index_body: ?[]const u8,
    node_sums_body: ?[]const u8,
    top: ?[]const u8,
    listed: u64,
) !void {
    assert((index_body == null) == (node_sums_body == null)); // a node capture is written in pair
    assert(listed >= 1); // a capture lists its first checkpoint, which `open` asks the list for
    try write_capture(io, tmp, &[_]f32{ 1, 2 }, 4, 7);
    if (top) |list| {
        try tmp.dir.writeFile(io, .{
            .sub_path = model_reference.checksum_list_name,
            .data = list,
        });
    } else {
        // The two capture files, or the first of them alone: a list that omits one is a capture
        // whose file the reader has no row for.
        const names: [2][]const u8 = .{
            model_reference.residual_first_name,
            model_reference.token_list_name,
        };
        assert(listed <= names.len); // the capture holds two files before any node
        try write_digest_list(io, tmp, names[0..@intCast(listed)]);
    }
    if (index_body) |index| {
        try tmp.dir.createDirPath(io, model_reference.node_dir_name);
        try tmp.dir.writeFile(io, .{ .sub_path = model_reference.node_index_name, .data = index });
        try tmp.dir.writeFile(io, .{
            .sub_path = model_reference.node_checksum_list_name,
            .data = node_sums_body.?,
        });
    }
}

/// Test helper: the capture directory named as a path from the process's own directory, which is
/// where `check_model` opens it.
fn capture_path(buffer: []u8, tmp: *const std.testing.TmpDir) []const u8 {
    const written: []const u8 = std.fmt.bufPrint(
        buffer,
        "{s}/{s}",
        .{ gguf_testing.tmp_subdirectory, tmp.sub_path },
    ) catch unreachable; // the two parts a temporary directory names
    assert(@as(u64, written.len) > gguf_testing.tmp_subdirectory.len); // a path that names a case
    assert(std.mem.startsWith(u8, written, gguf_testing.tmp_subdirectory)); // joined, not absolute
    return written;
}

test "a capture the reader stops at prints the file it stopped at, and no report line" {
    // Six captures the reader stops at before a model is opened: a digest list that spells no row,
    // one that names a path, one at its byte bound, a list that omits a capture file, a
    // `nodes/SHA256SUMS` at its byte bound, and a `nodes/index.tsv` that holds no row. Each line
    // names the file the reader stopped at -- an error tag alone sends a human hunting through a
    // capture of a hundred and six node files.
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var over: [32768]u8 = @splat('x'); // units: bytes, at the digest list's bound, never searched
    const index_row: []const u8 = "0000-hc_norm-0.bin\tf32\t4\t1\t1\t1\n";
    const node_row: []const u8 =
        "0000000000000000000000000000000000000000000000000000000000000000  ./0000-hc_norm-0.bin\n";
    const path_row: []const u8 =
        "0000000000000000000000000000000000000000000000000000000000000000  ./sub/index.tsv\n";
    const cases: [6]struct {
        index: ?[]const u8,
        node_sums: ?[]const u8,
        top: ?[]const u8,
        listed: u64,
        tag: model_reference.Error,
        line: []const u8,
    } = .{
        .{
            .index = null,
            .node_sums = null,
            .top = "x\n",
            .listed = 2,
            .tag = error.BadChecksumList,
            .line = "forward: hc_init.bin: BadChecksumList\n", // the row the list was asked for
        },
        .{
            .index = index_row,
            .node_sums = &over,
            .top = null,
            .listed = 2,
            .tag = error.SizeMismatch,
            .line = "forward: nodes/SHA256SUMS: SizeMismatch\n",
        },
        .{
            .index = "",
            .node_sums = "",
            .top = null,
            .listed = 2,
            .tag = error.BadIndexList,
            .line = "forward: nodes/index.tsv: BadIndexList\n",
        },
        .{
            .index = index_row,
            .node_sums = node_row,
            .top = null,
            .listed = 1, // the list names the residual and not the token list
            .tag = error.MissingChecksum,
            .line = "forward: tokens.txt: MissingChecksum\n",
        },
        .{
            .index = null,
            .node_sums = null,
            .top = &over, // the top-level list, at its own byte bound
            .listed = 2,
            .tag = error.SizeMismatch,
            .line = "forward: SHA256SUMS: SizeMismatch\n",
        },
        .{
            .index = null,
            .node_sums = null,
            .top = path_row, // a row of the flat list that names a path
            .listed = 2,
            .tag = error.BadChecksumList,
            .line = "forward: hc_init.bin: BadChecksumList\n",
        },
    };
    for (cases) |case| {
        var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
        defer captured_dir.cleanup();
        try write_refusal_capture(
            io,
            &captured_dir,
            case.index,
            case.node_sums,
            case.top,
            case.listed,
        );
        var path_buffer: [64]u8 = undefined;
        const reference: []const u8 = capture_path(&path_buffer, &captured_dir);

        var printed_list: std.ArrayList(u8) = .empty;
        var printed: Writer = try capture(&printed_list);
        var refused_list: std.ArrayList(u8) = .empty;
        var refused: Writer = try capture(&refused_list);
        try std.testing.expectError(
            case.tag,
            check_model(
                io,
                alloc,
                .{ .reference = reference, .json = false },
                gguf_testing.fixture_shard_name,
                &printed,
                &refused,
            ),
        );

        var written: std.ArrayList(u8) = Writer.toArrayList(&printed);
        defer written.deinit(alloc);
        try std.testing.expectEqualStrings("", written.items); // the report never started
        var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
        defer refused_written.deinit(alloc);
        try std.testing.expectEqualStrings(case.line, refused_written.items); // named, before exit
    }
}

test "the refusal of a node capture reaches a real file, not only the writer's buffer" {
    // The captured-list tests above hold the bytes in memory, which makes `flush` a no-op: a
    // refusal that never left the buffer would pass them and the command would print nothing. Here
    // the error channel is a file, so the bytes read back are the bytes the command would print.
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{}); // the capture
    defer captured_dir.cleanup();
    try write_refusal_capture(io, &captured_dir, "", "", null, 2);
    var path_buffer: [64]u8 = undefined;
    const reference: []const u8 = capture_path(&path_buffer, &captured_dir);

    var out_dir: std.testing.TmpDir = std.testing.tmpDir(.{}); // holds the report: nothing
    defer out_dir.cleanup();
    var refused_dir: std.testing.TmpDir = std.testing.tmpDir(.{}); // holds the refusal
    defer refused_dir.cleanup();
    var out_file: std.Io.File = try out_dir.dir.createFile(io, "report", .{});
    defer out_file.close(io);
    var refused_file: std.Io.File = try refused_dir.dir.createFile(io, "refused", .{});
    defer refused_file.close(io);
    var out_buffer: [512]u8 = undefined;
    var refused_buffer: [512]u8 = undefined;
    var out_writer: std.Io.File.Writer = .init(out_file, io, &out_buffer);
    var refused_writer: std.Io.File.Writer = .init(refused_file, io, &refused_buffer);
    try std.testing.expectError(
        error.BadIndexList,
        check_model(
            io,
            alloc,
            .{ .reference = reference, .json = false },
            gguf_testing.fixture_shard_name,
            &out_writer.interface,
            &refused_writer.interface,
        ),
    );

    const printed: []u8 = try out_dir.dir.readFileAlloc(io, "report", alloc, .limited(4096));
    defer alloc.free(printed);
    try std.testing.expectEqual(@as(u64, 0), @as(u64, printed.len)); // the report never started
    const refused_written: []u8 = try refused_dir.dir.readFileAlloc(
        io,
        "refused",
        alloc,
        .limited(4096),
    );
    defer alloc.free(refused_written);
    try std.testing.expectEqualStrings(
        "forward: nodes/index.tsv: BadIndexList\n",
        refused_written,
    ); // the flush reached the file
}

// --- The head's own answer: `app forward` with no capture to compare, and the capture that has --

/// Test helper: the vocabulary of the run fixture: `token_embd.weight` over 762 rows of two values,
/// one row more than the token id `cli/forward.zig` names -- the row the walk starts from has to
/// exist -- and far above the number of ranks the command prints, which is what makes the print
/// loop's bound and the rank count's minimum visible. Row `k` holds the pair of
/// `image_embd_values`: exact binary fractions, so every row of the projection answers a different
/// value.
const run_vocab_rows: u64 = 762;

comptime {
    assert(run_vocab_rows > reference_token); // the token the command names has a row here
    assert(run_vocab_rows > top_count + 1); // and the head projects rows past the ranks it prints
}

const run_embd_values: [run_vocab_rows * 2]f32 = blk: {
    var values: [run_vocab_rows * 2]f32 = undefined;
    for (0..run_vocab_rows) |row| {
        values[row * 2] = @as(f32, @floatFromInt(row + 1)) / 8.0;
        values[row * 2 + 1] = @as(f32, @floatFromInt(row + 1)) / 4.0;
    }
    break :blk values;
};
const run_embd_bytes: [run_vocab_rows * 2 * 4]u8 = blk: {
    @setEvalBranchQuota(20_000); // one write per value of the embedding table, at comptime
    break :blk tensor_bytes(&run_embd_values);
};

/// Test helper: the three output hyper-connection tensors with their rows filled in -- norm weights
/// of one, a down row that reads the wide row's first value, and an up column that hands each
/// stream a different multiple of it. The three of `image_model_rows` are zero rows, which leaves
/// the head's row at zero and every logit equal to every other; these three make the row the head
/// projects depend on the residual the walk left.
const run_down_values: [8]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
const run_up_values: [8]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
const run_down_bytes: [8 * 4]u8 = tensor_bytes(&run_down_values);
const run_up_bytes: [8 * 4]u8 = tensor_bytes(&run_up_values);

const run_model_rows: [4]Image_row = .{
    .{
        .name = "token_embd.weight",
        .dims = .{ 2, run_vocab_rows, 1, 1 },
        .bytes = &run_embd_bytes,
    },
    .{ .name = "output_hc_norm.weight", .dims = .{ 8, 1, 1, 1 }, .bytes = &norm_ones_bytes },
    .{ .name = "output_hc_down.weight", .dims = .{ 8, 1, 1, 1 }, .bytes = &run_down_bytes },
    .{ .name = "output_hc_up.weight", .dims = .{ 1, 8, 1, 1 }, .bytes = &run_up_bytes },
};

/// The run image: the model rows above, and then the three blocks of the two-recurrent-block table,
/// which is where the walk leaves a residual that its two recurrent blocks moved.
const image_rows_run = run_model_rows ++ image_rows_two_delta[image_model_rows.len..];

/// Test helper: bytes the run image's data section holds. Units: bytes. The section is the
/// embedding table, wider than the two images `image_file` builds, so it needs a scratch of its
/// own.
const image_run_data_bytes: u64 = model_image.image_data_bytes(
    image_rows_run,
    gguf_file.alignment_default,
);

/// Test helper: the capacity, in bytes, of the buffer the run image is written into.
const image_run_file_bytes_max: u64 = 17316;

/// Test helper: the run image.
fn run_image_file(buffer: []u8) ![]const u8 {
    var section: [image_run_data_bytes]u8 = undefined;
    const specs: [image_scalar_specs.len]model_testing.Spec = image_specs(3, 3, 2);
    const image: []const u8 = try model_image.image_file(buffer, &section, .{
        .entries = &specs,
        .arrays = &image_array_specs,
        .tensors = image_rows_run,
        .alignment_bytes = gguf_file.alignment_default,
    });
    // Pinned to the fixture: the image is exactly as long as the buffer it was built into, so the
    // constant above is the table's size and not slack above it.
    assert(image.len == image_run_file_bytes_max);
    return image;
}

/// Test helper: the run image as a shard in a capture directory of its own, and the path
/// `print_tokens_model` opens it at.
fn write_run_shard(
    io: std.Io,
    dir: *std.testing.TmpDir,
    buffer: []u8,
    path_buffer: []u8,
) ![]const u8 {
    const image: []const u8 = try run_image_file(buffer);
    try dir.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    return gguf_testing.tmp_path(path_buffer, dir, gguf_testing.fixture_shard_name);
}

/// The run image with a PLE mix at block 1: the model rows above, and then the PLE table, the block
/// rows and the PLE tensors of `image_rows_ple`. Block 1 is the one block that declares a PLE mix,
/// and its own eight mix tensors are the zero rows of `image_mix_rows`, so that block's mixer and
/// its feed forward each answer a zero row and the injection is the only thing that moves the wide
/// row on its way through block 1: skip the stage and the head mixes another row, so these are not
/// the rows the command prints.
const image_rows_run_ple = run_model_rows ++ image_rows_ple[image_model_rows.len..];

/// Test helper: bytes that image's data section holds. Units: bytes.
const image_run_ple_data_bytes: u64 = model_image.image_data_bytes(
    image_rows_run_ple,
    gguf_file.alignment_default,
);

/// Test helper: the capacity, in bytes, of the buffer that image is written into.
const image_run_ple_file_bytes_max: u64 = 18_628;

/// Test helper: the run image with PLE: the metadata and the PLE tensor rows of
/// `walk_ple_capture`, over the model rows of `run_image_file`.
fn run_ple_image_file(buffer: []u8) ![]const u8 {
    var section: [image_run_ple_data_bytes]u8 = undefined;
    const specs: [image_scalar_specs.len + image_ple_scalar_specs.len]model_testing.Spec =
        image_specs(3, 3, 2) ++ image_ple_scalar_specs;
    const arrays: [image_array_specs.len + image_ple_array_specs.len]model_testing.Array_spec =
        image_array_specs ++ image_ple_array_specs;
    const image: []const u8 = try model_image.image_file(buffer, &section, .{
        .entries = &specs,
        .arrays = &arrays,
        .tensors = image_rows_run_ple,
        .alignment_bytes = gguf_file.alignment_default,
    });
    // Pinned to the fixture: the image is exactly as long as the buffer it was built into.
    assert(image.len == image_run_ple_file_bytes_max);
    return image;
}

/// Test helper: the head's answer over the run image, into the writer the caller hands in, with the
/// allocator named so a test can fail the walk's allocations in turn.
fn run_head(allocator: std.mem.Allocator, shard: []const u8, out: *Writer) !void {
    try print_tokens_model(std.testing.io, allocator, .{ .json = false }, shard, out);
}

test "the head's answer for the token the command names reaches a file, biggest rank first" {
    // No capture to compare, so the command answers with the head's own rows: the token the
    // reference names is row 760 of the fixture's 762-row vocabulary, the walk over two recurrent
    // blocks leaves the residual the head mixes, and the ten ranks the command prints are the ten
    // largest of the 762 logits it projects. Each rank is a row of `token_embd.weight` of its own,
    // each with a value of its own.
    const io = std.testing.io;
    var captured: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured.cleanup();
    var file_buffer: [image_run_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try write_run_shard(io, &captured, &file_buffer, &path_buffer);

    var sink: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer sink.cleanup();
    var sink_file: std.Io.File = try sink.dir.createFile(io, "tokens", .{});
    defer sink_file.close(io);
    var sink_buffer: [4096]u8 = undefined;
    var writer: std.Io.File.Writer = .init(sink_file, io, &sink_buffer);
    try run_head(std.testing.allocator, shard, &writer.interface);

    const written: []u8 = try sink.dir.readFileAlloc(
        io,
        "tokens",
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);
    try std.testing.expectEqualStrings(
        "token 761 logit 1.8079922e2\n" ++
            "token 760 logit 1.8056195e2\n" ++
            "token 759 logit 1.8032468e2\n" ++
            "token 758 logit 1.8008742e2\n" ++
            "token 757 logit 1.7985016e2\n" ++
            "token 756 logit 1.7961287e2\n" ++
            "token 755 logit 1.7937561e2\n" ++
            "token 754 logit 1.7913834e2\n" ++
            "token 753 logit 1.7890108e2\n" ++
            "token 752 logit 1.786638e2\n",
        written,
    ); // the rows reached the file, which is what the flush above is for
}

test "the same rows as one JSON object per rank, with no report record at all" {
    // `--json` on the head's own answer: the ranks carry the vocabulary id and the logit under the
    // keys `report.zig` names, and there is no `checkpoint` line in front of them -- the head has
    // no capture to measure.
    const io = std.testing.io;
    var captured: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured.cleanup();
    var file_buffer: [image_run_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try write_run_shard(io, &captured, &file_buffer, &path_buffer);

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    try print_tokens_model(io, std.testing.allocator, .{ .json = true }, shard, &out);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"rank\":0,\"token\":761,\"logit\":1.8079922e2}\n" ++
            "{\"rank\":1,\"token\":760,\"logit\":1.8056195e2}\n" ++
            "{\"rank\":2,\"token\":759,\"logit\":1.8032468e2}\n" ++
            "{\"rank\":3,\"token\":758,\"logit\":1.8008742e2}\n" ++
            "{\"rank\":4,\"token\":757,\"logit\":1.7985016e2}\n" ++
            "{\"rank\":5,\"token\":756,\"logit\":1.7961287e2}\n" ++
            "{\"rank\":6,\"token\":755,\"logit\":1.7937561e2}\n" ++
            "{\"rank\":7,\"token\":754,\"logit\":1.7913834e2}\n" ++
            "{\"rank\":8,\"token\":753,\"logit\":1.7890108e2}\n" ++
            "{\"rank\":9,\"token\":752,\"logit\":1.786638e2}\n",
        printed.items,
    );
}

/// Test helper: the head's answer with the allocator named, so `checkAllAllocationFailures` can
/// fail one allocation at a time. The sink discards: what this pins is that the row of values the
/// head projects, the parsed shard and the walk's list of checkpoints are all freed whichever
/// allocation refuses.
fn run_head_with_allocator(allocator: std.mem.Allocator, shard: []const u8) !void {
    var out_buffer: [1024]u8 = undefined;
    var out: Writer.Discarding = Writer.Discarding.init(&out_buffer);
    try run_head(allocator, shard, &out.writer);
    // The image holds a model that binds, so the head answers: ten ranks of at least the shortest
    // row the command can print.
    assert(out.fullCount() >= top_count * "token 1 logit 1e0\n".len);
}

test "the head's answer frees everything it allocated when one of those allocations fails" {
    const io = std.testing.io;
    var captured: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured.cleanup();
    var file_buffer: [image_run_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try write_run_shard(io, &captured, &file_buffer, &path_buffer);
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        run_head_with_allocator,
        .{shard},
    );
}

test "the head's answer carries the PLE injection of the block that declares one" {
    // The same command over an image whose block 1 declares a PLE mix: the walk runs the PLE stage
    // in front of that block's layer, and the table's row the token the command names hashes to is
    // the one of 4 and 8. Block 1's own eight mix tensors are zero rows, so its mixer and its feed
    // forward each answer a zero row, and that injection is the only thing that moves the wide row
    // through the block -- skip the stage and the head mixes the row the run fixture above leaves,
    // whose ten ranks are the 1.786638e2 to 1.8079922e2 printed there.
    const io = std.testing.io;
    var captured: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured.cleanup();
    var file_buffer: [image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const image: []const u8 = try run_ple_image_file(&file_buffer);
    try captured.dir.writeFile(
        io,
        .{ .sub_path = gguf_testing.fixture_shard_name, .data = image },
    );
    const shard: []const u8 = gguf_testing.tmp_path(
        &path_buffer,
        &captured,
        gguf_testing.fixture_shard_name,
    );

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    try print_tokens_model(io, std.testing.allocator, .{ .json = false }, shard, &out);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "token 761 logit 1.8076785e2\n" ++
            "token 760 logit 1.8053062e2\n" ++
            "token 759 logit 1.802934e2\n" ++
            "token 758 logit 1.8005618e2\n" ++
            "token 757 logit 1.7981895e2\n" ++
            "token 756 logit 1.7958173e2\n" ++
            "token 755 logit 1.7934448e2\n" ++
            "token 754 logit 1.7910725e2\n" ++
            "token 753 logit 1.7887003e2\n" ++
            "token 752 logit 1.7863281e2\n",
        printed.items,
    );
}

/// Test helper: the two-recurrent-block walk with a capture that also holds the head's own row, so
/// the report's last line measures it. `expected_row` is written as `result_output.bin`, eight
/// values, one per vocabulary row of the image: the head's tensors are zero rows in this table, so
/// the product's row is eight zeros and the two fixtures below differ only in where their own
/// largest value sits.
fn walk_logits_capture(
    io: std.Io,
    alloc: std.mem.Allocator,
    printed: *Writer,
    refused: *Writer,
    json: bool,
    expected_row: []const f32,
) !void {
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();

    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try write_capture(io, &captured_dir, &row, streams, 7);
    try write_layer_residual(io, &captured_dir, 0, &two_delta_after_0);
    try write_layer_residual(io, &captured_dir, 1, &two_delta_after_1);
    try write_routing(io, &captured_dir, 0, &two_delta_ids_0);
    try write_routing(io, &captured_dir, 1, &two_delta_ids_1);
    try write_stage_file(io, &captured_dir, "result_output.bin", expected_row);
    try write_digest_list(io, &captured_dir, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
        "ffn_moe_topk-0.bin",
        "ffn_moe_topk-1.bin",
        "result_output.bin",
    });

    var file_buffer: [image_two_delta_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: image_paths = try write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &image_rows_two_delta,
        3,
        3,
        2,
    );

    try check_model(
        io,
        alloc,
        .{ .reference = paths.reference, .json = json },
        paths.shard,
        printed,
        refused,
    );
}

/// The capture's row, and its largest value at the end of the row: the head's row is eight zeros,
/// so the two top ids meet for this fixture and not for the one below.
const logits_row_high_first: [8]f32 = .{ 8, 7, 6, 5, 4, 3, 2, 1 };
/// The same eight values in the other order: the capture's largest is the last row of the
/// vocabulary and the head's is the first, so the two top ids part.
const logits_row_low_first: [8]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };

test "a capture that recorded the head's row measures it, and a match is the top ids alike" {
    // The capture holds `result_output.bin`: eight values, one per vocabulary row of the image. The
    // head's tensors of this table are zero rows, so the product's row is eight zeros and its
    // largest sits at row 0; the capture's largest sits at row 0 too, so the two top ids meet and
    // the verdict is `match`. The two distances are over the capture's own values: every logit of
    // the product is 0, so the largest distance is the capture's largest value, and the distance of
    // the row to itself is 1.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);
    try walk_logits_capture(io, alloc, &out, &refused, false, &logits_row_high_first);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 1x0 x 2 match\n" ++
            "ffn 1 route 2x0 x 2 match\n" ++
            "ffn 2 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 2 missing\n" ++
            "logits max_abs 8e0 rel_l2 1e0 kl 1.0418098099382345e0 top1 0 reference_top1 0 match\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "the same walk, with the capture's largest logit at the other end of the row, says differ" {
    // The eight values of the line above, in the other order: the capture's largest is now the last
    // row of the vocabulary, the product's is still the first, and the two top ids part. The two
    // distances stand where they were -- the same eight values either way.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);
    try walk_logits_capture(io, alloc, &out, &refused, false, &logits_row_low_first);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    const prefix: []const u8 = "logits max_abs 8e0 rel_l2 1e0 kl ";
    const suffix: []const u8 = " top1 0 reference_top1 7 differ\n";
    const head = std.mem.indexOf(u8, printed.items, prefix);
    assert(head != null); // Paired: the line this fixture is about
    const tail = std.mem.indexOf(u8, printed.items[head.?..], suffix);
    assert(tail != null); // the two ids, and the word for their parting
    // And the line ends the report: the head's measurement is the last thing the walk prints.
    try std.testing.expectEqual(printed.items.len, head.? + tail.? + suffix.len);
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "the same logits line as one JSON record, with the verdict under its own key" {
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);
    try walk_logits_capture(io, alloc, &out, &refused, true, &logits_row_high_first);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    const record: []const u8 =
        "{\"checkpoint\":\"logits\",\"max_abs\":8e0,\"rel_l2\":1e0," ++
        "\"kl\":1.0418098099382345e0,\"top1\":0,\"reference_top1\":0,\"verdict\":\"match\"}\n";
    const found = std.mem.indexOf(u8, printed.items, record) != null;
    assert(found); // the head's own record, keys and all
    const other: []const u8 = "\"verdict\":\"differ\"";
    assert(std.mem.indexOf(u8, printed.items, other) == null); // and not the other verdict

    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "the JSON record of a head whose top id is not the capture's" {
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);
    try walk_logits_capture(io, alloc, &out, &refused, true, &logits_row_low_first);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    const tail: []const u8 = ",\"top1\":0,\"reference_top1\":7,\"verdict\":\"differ\"}\n";
    const found = std.mem.indexOf(u8, printed.items, tail) != null;
    assert(found); // the two ids and the word for their parting

    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}
