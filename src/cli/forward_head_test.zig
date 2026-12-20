//! The head's own answer: `print_tokens_model` over the run image with no capture to
//! compare, and the capture that holds the head's row and measures it.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_reference = @import("../model/reference.zig");

const forward_module = @import("forward.zig"); // the command every test below runs
const fixture = @import("forward_fixture.zig");
const img = @import("forward_image.zig");

const Writer = std.Io.Writer;
const check_model = forward_module.check_model;
const print_tokens_model = forward_module.print_tokens_model;
const top_count = forward_module.top_count;

// --- The head's own answer: `app forward` with no capture to compare, and the capture that has --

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
    var file_buffer: [img.image_run_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try img.write_run_shard(io, &captured, &file_buffer, &path_buffer);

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
    var file_buffer: [img.image_run_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try img.write_run_shard(io, &captured, &file_buffer, &path_buffer);

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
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
    var file_buffer: [img.image_run_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const shard: []const u8 = try img.write_run_shard(io, &captured, &file_buffer, &path_buffer);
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
    var file_buffer: [img.image_run_ple_file_bytes_max]u8 = undefined;
    var path_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const image: []const u8 = try img.run_ple_image_file(&file_buffer);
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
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
    try fixture.write_capture(io, &captured_dir, &row, streams, 7);
    try fixture.write_layer_residual(io, &captured_dir, 0, &img.two_delta_after_0);
    try fixture.write_layer_residual(io, &captured_dir, 1, &img.two_delta_after_1);
    // Block 2 is the image's attention block, and the walk steps it too: its hyper-connection
    // tensors are zero rows, so it answers with a zero row. The capture holds the embedding row for
    // its residual, a record its layer's own row is not.
    try fixture.write_layer_residual(io, &captured_dir, 2, &[_]f32{ 1, 2, 1, 2, 1, 2, 1, 2 });
    try fixture.write_routing(io, &captured_dir, 0, &img.two_delta_ids_0);
    try fixture.write_routing(io, &captured_dir, 1, &img.two_delta_ids_1);
    try fixture.write_stage_file(io, &captured_dir, "result_output.bin", expected_row);
    try fixture.write_digest_list(io, &captured_dir, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
        "l_last-2.bin",
        "ffn_moe_topk-0.bin",
        "ffn_moe_topk-1.bin",
        "result_output.bin",
    });

    var file_buffer: [img.image_two_delta_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: img.image_paths = try img.write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &img.image_rows_two_delta,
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);
    try walk_logits_capture(io, alloc, &out, &refused, false, &logits_row_high_first);
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 1x0 x 2 match\n" ++
            "ffn 1 route 2x0 x 2 match\n" ++
            "ffn 2 route 0x1 x 2 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 2 max_abs 1.4790871143341064e0 rel_l2 7.936909716364732e-1\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);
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
