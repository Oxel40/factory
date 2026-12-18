//! The tests of `forward.zig` and `report.zig` that need no model image: the report's
//! lines, the capture files they read and refuse, and the mixer and PLE runs' allocations.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_config = @import("../model/config.zig");
const model_image = @import("../model/image_writer.zig"); // test-only: the whole-image writer
const model_reference = @import("../model/reference.zig");
const model_session = @import("../model/session.zig"); // test-only: the runs a walk steps on
const model_testing = @import("../model/testing.zig"); // test-only: the fixture's metadata entries
const model_weights = @import("../model/weights.zig");
const ops_compare = @import("../ops/compare.zig");

const forward_module = @import("forward.zig"); // the command every test below runs
const report_module = @import("report.zig"); // the checkpoint records and the line each one prints
const fixture = @import("forward_fixture.zig");
const img = @import("forward_image.zig");

const Checkpoint = report_module.Checkpoint;
const Mixer_run = model_session.Mixer_run;
const Ple_run = model_session.Ple_run;
const Route_verdict = report_module.Route_verdict;
const Stage = report_module.Stage;
const Writer = std.Io.Writer;
const check_model = forward_module.check_model;
const keeps_same_experts = report_module.keeps_same_experts;
const mixer_run = model_session.mixer_run;
const ple_run = model_session.ple_run;
const print_route = report_module.print_route;
const read_residual = report_module.read_residual;
const runs_mixer = forward_module.runs_mixer;
const write_report = report_module.write_report;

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
    try fixture.write_capture(io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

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
    var out: Writer = try fixture.capture(std.testing.allocator, &captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_captured);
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
    try fixture.write_capture(io, &tmp, &[_]f32{ 0, 0, 1, 0 }, 4, 7);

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
    var out: Writer = try fixture.capture(std.testing.allocator, &captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_captured);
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
    try fixture.write_capture(io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);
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
    var out: Writer = try fixture.capture(std.testing.allocator, &captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_captured);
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
    try fixture.write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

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
    try std.testing.expectEqualStrings(fixture.report_lines, written); // the flush reached the file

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
    try fixture.write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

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
    try std.testing.expectEqualStrings(fixture.refusal_text, refused_written);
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
    try fixture.write_capture(std.testing.io, &captured_dir, &[_]f32{ 1, 2, 3, 4 }, 4, 7);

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
    try fixture.write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 4, 7);
    try fixture.write_layer_residual(std.testing.io, &tmp, 0, &[_]f32{ 0, 0, 3, 4 });
    try fixture.write_layer_residual(std.testing.io, &tmp, 1, &[_]f32{ 0, 0, 6, 8 });
    try fixture.write_digest_list(std.testing.io, &tmp, &[_][]const u8{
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

test "a block's line carries its numbers, and a block this build skips says missing" {
    // The two diffs are built here, from two hand-picked residuals, so the numbers on the lines are
    // derived by hand: block 0's two sides are equal, and block 1's capture holds twice the row the
    // mixer left, which is a widest difference of 4 and a difference norm half the capture's own.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 1, 7);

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
    var out: Writer = try fixture.capture(std.testing.allocator, &captured);
    var refused_captured: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_captured);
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
    var json: Writer = try fixture.capture(std.testing.allocator, &json_captured);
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
    var plain: Writer = try fixture.capture(std.testing.allocator, &plain_capture);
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
    var json: Writer = try fixture.capture(std.testing.allocator, &json_capture);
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
    var plain: Writer = try fixture.capture(std.testing.allocator, &plain_capture);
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
    var json: Writer = try fixture.capture(std.testing.allocator, &json_capture);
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
    var plain: Writer = try fixture.capture(std.testing.allocator, &plain_capture);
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
    var json: Writer = try fixture.capture(std.testing.allocator, &json_capture);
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
    const run: Mixer_run = try mixer_run(alloc, &img.tiny_derived, img.fixture_epsilon);
    defer alloc.free(run.memory);
    try std.testing.expectEqual(@as(u64, 56), run.memory.len); // the sum the comptime assert prices
    try std.testing.expectEqual(@as(u64, run.buffers.out.len), 2); // one row of the residual, out
    try std.testing.expectEqual(@as(u64, run.buffers.conv_state.len), 6); // 6 channels, one column
    try std.testing.expectEqual(@as(u64, run.buffers.ssm_state.len), 4); // one state matrix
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
