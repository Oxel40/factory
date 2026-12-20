//! The walk of the model image that injects PLE at one of its blocks: the report's PLE
//! stage rows, in text and in JSON.

const std = @import("std");
const assert = std.debug.assert;

const gguf_file = @import("../gguf/file.zig"); // test-only: the fixtures parse a whole file
const gguf_model = @import("../gguf/model_files.zig");
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_image = @import("../model/image_writer.zig"); // test-only: the whole-image writer
const model_reference = @import("../model/reference.zig");
const model_testing = @import("../model/testing.zig"); // test-only: the fixture's metadata entries

const forward_module = @import("forward.zig"); // the command every test below runs
const fixture = @import("forward_fixture.zig");
const img = @import("forward_image.zig");

const Writer = std.Io.Writer;
const check_model = forward_module.check_model;

// --- A walk of a model that injects PLE at one of its blocks ----------------------------------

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
    assert(ple_after_1[0] == img.two_delta_after_0[0] + 4.0);
    assert(ple_after_1[1] == img.two_delta_after_0[1] + 8.0);
    assert(ple_after_1[0] != img.two_delta_after_0[0]);
    assert(ple_after_1[1] != img.two_delta_after_0[1]);
    assert(ple_after_1[2] == ple_after_1[0]);
}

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
    try fixture.write_capture(io, dir, &row, streams, 7);
    try fixture.write_layer_residual(io, dir, 0, &img.two_delta_after_0);
    try fixture.write_layer_residual(io, dir, 1, &ple_after_1);
    // Block 2 is the image's attention block, and the walk steps it too: it answers with a zero
    // row, and the capture holds the embedding row for its residual, a record that is not its own.
    try fixture.write_layer_residual(io, dir, 2, &[_]f32{ 1, 2, 1, 2, 1, 2, 1, 2 });
    try fixture.write_routing(io, dir, 0, &img.two_delta_ids_0);
    try fixture.write_routing(io, dir, 1, &ple_ids_1);
    // One name per stage, built by the reference's own name builder and kept in one run of bytes
    // that outlives the digest list written from them.
    const fixed_names: u64 = 7; // the capture files this walk already wrote
    var names: [fixed_names + model_reference.ple_stage_count][]const u8 = undefined;
    names[0] = model_reference.residual_first_name;
    names[1] = model_reference.token_list_name;
    names[2] = "l_last-0.bin";
    names[3] = "l_last-1.bin";
    names[4] = "l_last-2.bin";
    names[5] = "ffn_moe_topk-0.bin";
    names[6] = "ffn_moe_topk-1.bin";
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
        try fixture.write_stage_file(io, dir, name, stage_row);
    }
    if (stages_in_the_digest_list) {
        try fixture.write_digest_list(io, dir, &names);
    } else {
        try fixture.write_digest_list(io, dir, names[0..fixed_names]);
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

    var file_buffer: [img.image_ple_file_bytes_max]u8 = undefined;
    var section: [img.image_ple_data_bytes_max]u8 = undefined; // the section, assembled then placed
    const specs: [img.image_scalar_specs.len + img.image_ple_scalar_specs.len]model_testing.Spec =
        img.image_specs(3, 3, 2) ++ img.image_ple_scalar_specs;
    const arrays_len = img.image_array_specs.len + img.image_ple_array_specs.len;
    const arrays: [arrays_len]model_testing.Array_spec =
        img.image_array_specs ++ img.image_ple_array_specs;
    const image: []const u8 = try model_image.image_file(&file_buffer, &section, .{
        .entries = &specs,
        .arrays = &arrays,
        .tensors = &img.image_rows_ple,
        .alignment_bytes = gguf_file.alignment_default,
    });
    // Pinned to the fixture: the image this table builds is exactly as long as the buffer it was
    // built into, so that constant is the table's size and not slack above it.
    assert(image.len == img.image_ple_file_bytes_max);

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
    // other: block 0 carries no mix, and block 2 binds the attention mixer and carries no PLE mix
    // of its own. The capture
    // holds the row block 1's layer leaves, which is block 0's row with the gathered row added to
    // every stream, so that block's layer line prints a distance of zero -- and a stage that
    // gathered nothing, or injected nowhere, would leave a row the capture does not hold.
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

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
    var out: Writer = try fixture.capture(std.testing.allocator, &out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);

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
    var with: Writer = try fixture.capture(std.testing.allocator, &with_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try fixture.capture(std.testing.allocator, &refused_list);
    try walk_ple_capture(io, alloc, &with, &refused, true, true);
    var with_json: std.ArrayList(u8) = Writer.toArrayList(&with);
    defer with_json.deinit(alloc);
    for (ple_stage_json_records) |record| {
        // The record appears in the report the walk printed.
        try std.testing.expect(std.mem.indexOf(u8, with_json.items, record) != null);
    }

    var without_list: std.ArrayList(u8) = .empty;
    var without: Writer = try fixture.capture(std.testing.allocator, &without_list);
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
    "ffn 2 route 0x1 x 2 missing\n" ++ // the attention block ran its gate; none recorded it
    "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
    "layer 1 max_abs 0e0 rel_l2 0e0\n" ++ // the injected row, equal to the capture's
    "layer 2 max_abs 8.738035202026367e0 rel_l2 4.3938353774320325e0\n";

/// Test helper: the last line of the report, after the stage lines.
const ple_report_tail: []const u8 = "logits missing\n";
