//! The tests that walk the model image end to end through `check_model`: the report rows a
//! walk leaves, the capture reader's refusals, and the allocation failures of the walk.

const std = @import("std");
const assert = std.debug.assert;

const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_config = @import("../model/config.zig");
const model_reference = @import("../model/reference.zig");
const model_weights = @import("../model/weights.zig");

const forward_module = @import("forward.zig"); // the command every test below runs
const fixture = @import("forward_fixture.zig");
const img = @import("forward_image.zig");

const Writer = std.Io.Writer;
const check_model = forward_module.check_model;
const mixer_run = forward_module.mixer_run;

/// Test helper: the whole command over the image above, plus a `nodes/` capture of one file per row
/// of `node_rows` when the test wants one that recorded the tensors its graph computed.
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
    node_rows: ?[]const fixture.Node_row,
) !void {
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();

    // The capture: the wide residual before block 0, the residual block 0 leaves, and the experts
    // its gate kept.
    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try fixture.write_capture(io, &captured_dir, &row, streams, 7);

    // The wide residual block 0's layer leaves: every stream still holding the embedding row. All
    // eight of the block's hyper-connection tensors are zero rows, so its normalised row `xn` is
    // zero, the mean of the streams it gates is zero, and both of the block's answers -- the mixer
    // over a zero row and the feed forward over a zero row -- are zero rows too, which the combine
    // adds to each stream. The residual the layer started from is the embedding row in all four
    // streams, so the residual it hands the next block is that same one.
    const after: [8]f32 = .{ 1, 2, 1, 2, 1, 2, 1, 2 }; // 4 streams of the row 1 2
    try fixture.write_layer_residual(io, &captured_dir, 0, &after);
    // Block 1 is an attention block, and its layer runs too: its hyper-connection tensors are zero
    // rows, so the row its mixer reads is zero, its attention answer is a zero row, and the
    // residual it hands the next block is the one it started from.
    try fixture.write_layer_residual(io, &captured_dir, 1, &after);
    var names: [5][]const u8 = .{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
        "ffn_moe_topk-0.bin",
    };
    var listed: u64 = 4; // units: capture files written, before any routing file
    if (recorded) |ids| { // the capture's own record of the experts this block's gate kept
        try fixture.write_routing(io, &captured_dir, 0, ids);
        listed += 1;
    }
    if (node_rows) |nodes| try fixture.write_node_capture(io, &captured_dir, nodes);
    try fixture.write_digest_list(io, &captured_dir, names[0..listed]);

    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: img.image_paths = try img.write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &img.image_rows,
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
    try fixture.write_capture(io, &captured_dir, &row, streams, 7);
    try fixture.write_layer_residual(io, &captured_dir, 0, &img.two_delta_after_0);
    try fixture.write_layer_residual(io, &captured_dir, 1, &img.two_delta_captured_1);
    try fixture.write_routing(io, &captured_dir, 0, &img.two_delta_ids_0);
    try fixture.write_routing(io, &captured_dir, 1, &img.two_delta_ids_1);
    // Block 2 is the attention block this walk now runs. Its hyper-connection tensors are zero
    // rows, so it answers with a zero row and its own gate keeps the two lowest experts. The
    // capture holds the embedding row for its residual, a record its layer's own row is not.
    try fixture.write_layer_residual(io, &captured_dir, 2, &[_]f32{ 1, 2, 1, 2, 1, 2, 1, 2 });
    try fixture.write_routing(io, &captured_dir, 2, &[_]u32{ 0, 1 });
    try fixture.write_digest_list(io, &captured_dir, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
        "l_last-2.bin",
        "ffn_moe_topk-0.bin",
        "ffn_moe_topk-2.bin",
        "ffn_moe_topk-1.bin",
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
    // Pinned to the fixture: the image this table builds is exactly as long as the buffer it was
    // built into, so that constant is the table's size and not slack above it.
    assert(paths.image_bytes == img.image_two_delta_file_bytes_max);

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
    // them steps too: its route line matches the pair its own gate kept, and its layer line prints
    // a distance, because the capture records the embedding row for it rather than the row that
    // block's layer leaves.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    try walk_two_delta_capture(io, alloc, &out, &refused);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 1x0 x 2 match\n" ++ // block 0's gate, and the capture's are the same pair
            "ffn 1 route 2x0 x 2 match\n" ++ // block 1's own gate kept a different pair
            "ffn 2 route 0x1 x 2 match\n" ++ // block 2 ran its gate, and the capture holds the pair
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1\n" ++
            // block 1's capture record is one value off what its layer left, and that distance is
            // the norm over the capture's own eight values
            "layer 2 max_abs 1.4790871143341064e0 rel_l2 7.936909716364732e-1\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    try walk_image_capture(io, alloc, &out, &refused, null, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 missing\n" ++ // the ids stand; no capture file names them
            "ffn 1 route 0x1 x 2 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
}

test "the command walks two blocks: both layers print numbers, the attention route says missing" {
    // The image above is a whole qwen4exp model two blocks deep, and its metadata declares
    // `block_count` 2 with `full_attention_interval` 2, so block 0 runs the DeltaNet mixer and
    // block 1 the full-attention mixer, and the walk steps both. The report therefore prints one
    // layer line per block, each with the numbers of a layer the command really walked: the helper
    // above records the residual each block's own layer leaves, so both distances print zero.
    // Every block's route line comes before all of those, and block 1's says `missing`: the
    // helper's digest list holds no `ffn_moe_topk-1.bin`, so that gate's ids have nothing to be
    // compared with. The loop bound is what this test walks to: a bound that reached a third block
    // would bind `blk.2.*`, which the file does not hold, and the call below would answer
    // `MissingTensor`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    // The capture records the same experts the gate keeps: the three router rows all answer zero
    // over the zero row the FFN reads, so the gate keeps the two lowest indices, in that order.
    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 1 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 match\n" ++ // the gate's ids, and the capture's are the same
            "ffn 1 route 0x1 x 2 missing\n" ++ // the attention block ran its gate; none recorded it
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 0 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 reordered\n" ++
            "ffn 1 route 0x1 x 2 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 2 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 differ\n" ++
            "ffn 1 route 0x1 x 2 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 1 }, 2, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 differ\n" ++ // 0 is missing from the capture's two slots
            "ffn 1 route 0x1 x 2 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    try walk_image_capture(io, alloc, &out, &refused, null, 0, null);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route  x 0 missing\n" ++ // an empty route, and nothing to compare it with
            "ffn 1 route  x 0 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++ // the layer ran, so its numbers stand
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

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

test "a model with more blocks than the capture records is refused, naming both counts" {
    // The same image with block 1's rows left out of its tensor table and its capture holding
    // `l_last-0.bin` and no `l_last-1.bin`: the file declares two blocks and the capture's digest
    // list records layer lines for one, so the walk refuses the pair before it steps anything, and
    // the refusal line names both counts. Both sinks are files, so the bytes read back are the
    // bytes the command would print: a refusal left in a writer's buffer would read as nothing.
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();
    try fixture.write_capture(io, &captured_dir, &[_]f32{ 1, 2 }, 4, 7);
    try fixture.write_layer_residual(io, &captured_dir, 0, &[_]f32{ 1, 2, 1, 2, 1, 2, 1, 2 });
    try fixture.write_digest_list(io, &captured_dir, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
    });

    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: img.image_paths = try img.write_image_capture(
        io,
        &captured_dir,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        img.image_rows[0..img.image_block_one_row],
        2,
        2,
        2,
    );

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
        forward_module.Error.BlockCountMismatch,
        check_model(
            io,
            alloc,
            .{ .reference = paths.reference, .json = false },
            paths.shard,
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
        "forward: model 2 blocks, capture 1\n",
        refused_written, // the refusal names the model's count and the capture's
    );
}

test "the image declares the config numbers that price its tensors" {
    // Four of them price nothing this build binds, so nothing else in the tree says what they are:
    // the context length, the rope layout and the indexer's top-k. They are written down here
    // because the tensors above are priced from the metadata that holds them.
    const alloc = std.testing.allocator;
    var buffer: [img.image_file_bytes_max]u8 = undefined;
    const image: []const u8 = try img.image_file(&buffer, &img.image_rows, 2, 2, 2);
    const image_bytes: u64 = @intCast(image.len);
    // The buffer is exact.
    try std.testing.expectEqual(@as(u64, img.image_file_bytes_max), image_bytes);
    var parsed: gguf_file.File = try gguf_file.parse(alloc, image);
    defer gguf_file.deinit(&parsed, alloc);
    const config: model_config.Config = try model_config.from_metadata(&parsed);
    try std.testing.expectEqual(@as(u32, 32), config.context_length);
    try std.testing.expectEqual(@as(u32, 2), config.rope_dimension_count);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 1, 0, 0, 0 }, &config.rope_dimension_sections);
    try std.testing.expectEqual(@as(u32, 1), config.indexer_top_k);
}

/// Test helper: the whole command over the two-block image, with its allocator named, so
/// `checkAllAllocationFailures` can fail one allocation at a time. The sinks discard: what this
/// pins is that the run of f32 values, the parsed shard, the digest list and the walk's list of
/// checkpoints are all freed whichever allocation refuses.
fn check_with_allocator(allocator: std.mem.Allocator, paths: *const img.image_paths) !void {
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
    assert(report.fullCount() >= fixture.report_lines.len);
    assert(refused.fullCount() == 0);
}

test "the command's walk frees everything it allocated when one of those allocations fails" {
    // The walk over a model that binds: `open`, the token list, the parsed shard, the run of f32
    // values the mixer steps over, each residual read and the list of checkpoints. `mixer_run`
    // hands its run to the caller only after the carve succeeds, so a refusal between the two is a
    // path with an owner only the `errdefer` above it.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2 }, 4, 7);
    try fixture.write_layer_residual(std.testing.io, &tmp, 0, &[_]f32{ 0, 0, 1, 2, 1, 2, 1, 2 });
    try fixture.write_layer_residual(std.testing.io, &tmp, 1, &[_]f32{ 0, 0, 1, 2, 1, 2, 1, 2 });
    try fixture.write_digest_list(std.testing.io, &tmp, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
    });

    var file_buffer: [img.image_file_bytes_max]u8 = undefined;
    var shard_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    var reference_buffer: [gguf_model.path_bytes_max]u8 = undefined;
    const paths: img.image_paths = try img.write_image_capture(
        std.testing.io,
        &tmp,
        &file_buffer,
        &shard_buffer,
        &reference_buffer,
        &img.image_rows,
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

test "a capture that recorded nodes prints one line per row of its index, in that order" {
    // The index of this capture names three nodes out of block order, and this build keeps no
    // buffer for any of their stems: the report answers one `missing` line each, in the order the
    // index lists them and nowhere else. The walk holds one comparison slot per index row from
    // before its first block to after its last, so the list the walk allocates leaves with it.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    const node_rows: [3]fixture.Node_row = .{
        .{ .name = "0089-ffn_moe_weights-1.bin", .elements = 2 }, // index order, not walk order
        .{ .name = "0003-hc_perm-0.bin", .elements = 2 },
        .{ .name = "0085-ffn_moe_probs-0.bin", .elements = 2 },
    };
    try walk_image_capture(io, alloc, &out, &refused, null, 2, &node_rows);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 missing\n" ++ // the ids stand; no capture file names them
            "ffn 1 route 0x1 x 2 missing\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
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

test "every node the capture names for the recurrent block meets the buffer of its own name" {
    // The index names the sixteen tensors the recurrent mixer wrote for block 0, each at the width
    // that block's own buffer holds. Sixteen lines therefore carry numbers: a walk that filled one
    // of the sixteen views from another buffer meets a node file whose values are that row's own,
    // and a walk that left one of them unfilled answers `missing` for that row alone. The widths
    // are the mixer's: the convolution's 6 channels, its two key rows and its `v` row of 2, one
    // value per value head, and the one state matrix of 2 by 2.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

    const node_rows: [16]fixture.Node_row = .{
        .{ .name = "0004-linear_attn_qkv_mixed-0.bin", .elements = 6 },
        .{ .name = "0006-conv_output_silu-0.bin", .elements = 6 },
        .{ .name = "0007-q_conv-0.bin", .elements = 2 },
        .{ .name = "0008-q_conv_predelta-0.bin", .elements = 2 },
        .{ .name = "0009-k_conv-0.bin", .elements = 2 },
        .{ .name = "0010-k_conv_predelta-0.bin", .elements = 2 },
        .{ .name = "0011-v_conv_predelta-0.bin", .elements = 2 },
        .{ .name = "0012-alpha-0.bin", .elements = 1 },
        .{ .name = "0014-gate-0.bin", .elements = 1 },
        .{ .name = "0015-beta-0.bin", .elements = 1 },
        .{ .name = "0016-beta_sigmoid-0.bin", .elements = 1 },
        .{ .name = "0018-new_state-0.bin", .elements = 4 },
        .{ .name = "0019-attn_output-0.bin", .elements = 2 },
        .{ .name = "0021-z-0.bin", .elements = 2 },
        .{ .name = "0022-final_output-0.bin", .elements = 2 },
        .{ .name = "0023-linear_attn_out-0.bin", .elements = 2 },
    };
    // The capture records the same experts the gate keeps, so no route line answers `missing`.
    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 1 }, 2, &node_rows);

    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 0x1 x 2 match\n" ++ // the capture records the two experts the gate keeps
            "ffn 1 route 0x1 x 2 missing\n" ++ // block 1 is an attention block, it names no expert
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 max_abs 0e0 rel_l2 0e0\n" ++
            "node 0004-linear_attn_qkv_mixed-0.bin max_abs 6e0 rel_l2 1e0\n" ++
            "node 0006-conv_output_silu-0.bin max_abs 1.4e1 rel_l2 1e0\n" ++
            "node 0007-q_conv-0.bin max_abs 1.8e1 rel_l2 1e0\n" ++
            "node 0008-q_conv_predelta-0.bin max_abs 2.6e1 rel_l2 1e0\n" ++
            "node 0009-k_conv-0.bin max_abs 3.4e1 rel_l2 1e0\n" ++
            "node 0010-k_conv_predelta-0.bin max_abs 4.2e1 rel_l2 1e0\n" ++
            "node 0011-v_conv_predelta-0.bin max_abs 5e1 rel_l2 1e0\n" ++
            "node 0012-alpha-0.bin max_abs 5.7e1 rel_l2 1e0\n" ++
            "node 0014-gate-0.bin max_abs 6.237347674369812e1 rel_l2 9.59591949903048e-1\n" ++
            "node 0015-beta-0.bin max_abs 7.3e1 rel_l2 1e0\n" ++
            "node 0016-beta_sigmoid-0.bin max_abs 8.05e1 rel_l2 9.938271604938271e-1\n" ++
            "node 0018-new_state-0.bin max_abs 9.2e1 rel_l2 1e0\n" ++
            "node 0019-attn_output-0.bin max_abs 9.8e1 rel_l2 1e0\n" ++
            "node 0021-z-0.bin max_abs 1.06e2 rel_l2 1e0\n" ++
            "node 0022-final_output-0.bin max_abs 1.14e2 rel_l2 1e0\n" ++
            "node 0023-linear_attn_out-0.bin max_abs 1.22e2 rel_l2 1e0\n" ++
            "logits missing\n", // the capture holds no output row
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);

    // The relation every line above shows: each of the sixteen names met a buffer of its own width,
    // and none of them answered `missing`.
    var compared: u64 = 0; // units: node lines that carry numbers rather than `missing`
    var lines = std.mem.splitScalar(u8, printed.items, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "node ") and !std.mem.endsWith(u8, line, "missing")) {
            compared += 1;
        }
    }
    assert(compared == node_rows.len); // the walk filled a buffer for every name the index gave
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
    try fixture.write_capture(io, tmp, &[_]f32{ 1, 2 }, 4, 7);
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
        try fixture.write_digest_list(io, tmp, names[0..@intCast(listed)]);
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
        var printed: Writer = try fixture.capture(std.testing.allocator, &printed_list);
        var refused_list: std.ArrayList(u8) = .empty;
        var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);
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
