//! `app forward --check DIR`: run the model as far as this build can, and compare what it produced
//! with the reference of `fitness/holistic/m3/README.md`, one line per checkpoint. The command
//! names the reference directory and no model, so `model_path` says which model the report is
//! about -- the same shard `fitness/holistic/m3/capture.sh` ran the reference on. Position 0 only:
//! one token, no state, and the residual before block 0.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("../gguf/builder.zig"); // test-only: the image fixture's writer
const gguf_file = @import("../gguf/file.zig"); // test-only: that fixture's alignment and parser
const gguf_model = @import("../gguf/model_files.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the same rounding rule
const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
const model_config = @import("../model/config.zig");
const model_delta_net = @import("../model/delta_net.zig");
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
/// block 0, then one line per block of the model, then the logits line. A block line carries the
/// numbers `layer_diff` measured over its mixer, and says `missing` for a block this build runs no
/// mixer over. The logits line says `missing`: the output norm, the hyper-connection combine that
/// picks the last stream and the output projection are tasks after this one.
fn write_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    out: *Writer,
    json: bool,
    diffs: []const ?ops_compare.Diff,
    given: []const f32,
    expected: []f32,
    refused: *Writer,
) !void {
    assert(diffs.len <= 48); // the capture's record: 48 blocks, one layer line each
    assert(given.len == expected.len); // both sides hold one wide residual, of one width
    try read_residual(io, gpa, reference, model_reference.residual_first_name, expected, refused);
    const input: ops_compare.Diff = try ops_compare.compare(expected, given);
    try print_checkpoint(out, json, checkpoint_input, null, input);

    // Each diff was measured in `check_model`, where the model's weights are bound; a null is a
    // block this build runs no mixer over.
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < diffs.len) : (block += 1) {
        try print_checkpoint(out, json, checkpoint_layer, block, diffs[block]);
    }
    assert(block == diffs.len); // Postcondition: the walk ran one line for every block of the model
    try print_checkpoint(out, json, checkpoint_logits, null, null);
    // Printed here, and flushed here: a line still in the buffer when the command exits is lost.
    try out.flush();
}

/// The residual the capture holds under `name`, decoded into `out`.
///
/// The error tag says which check failed; the reader's trace says which file of the capture it
/// failed on. The name goes to the refusal writer, never the report: a broken capture must not mix
/// a half line in with the checkpoint lines.
fn read_residual(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    name: []const u8,
    out: []f32,
    refused: *Writer,
) !void {
    assert(out.len > 0); // a wide residual holds at least one stream of one value
    reference.residual(io, gpa, name, out) catch |err| {
        refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err }) catch return err;
        // Flushed here, before the error leaves: the caller prints nothing else, so a refusal line
        // still in the buffer at that point is a line the terminal never sees.
        refused.flush() catch return err;
        return err;
    };
}

/// The blocks this build runs a mixer over: the recurrent ones. A full-attention block's mixer is
/// not implemented in this build, and its line keeps saying `missing`.
fn runs_mixer(kind: model_config.Layer_kind) bool {
    return kind == .delta_net;
}

/// What one block's step needs: the counts `delta_net.shape` priced from the binder's `Derived`,
/// the views carved out of one caller-owned run of f32 values, and the epsilon the reference graph
/// hands both of the mixer's norms.
const Mixer_run = struct {
    shape: model_delta_net.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_delta_net.Buffers,
    epsilon: f32,
};

/// The run of f32 values one block's step writes, allocated and carved. `total_elements` is the
/// shape's own sum of the parts, so `from_slice` takes it; the caller frees `memory`.
fn mixer_run(
    gpa: std.mem.Allocator,
    derived: *const model_weights.Derived,
    epsilon: f32,
) !Mixer_run {
    const shape: model_delta_net.Shape = model_delta_net.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    return .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_delta_net.Buffers.from_slice(memory, &shape),
        .epsilon = epsilon,
    };
}

/// One block's checkpoint as numbers: the mixer's answer over stream 0 of `residual`, and that
/// residual compared with the capture's residual after the block. Null when `mixer` is null, which
/// is the line that prints `missing`.
///
/// The state starts at zero for every block: the capture is one token at position 0, and the graph
/// that captured it built each block's convolution history and state matrices from zeros, so no
/// block here has a predecessor to carry. `residual` comes back with stream 0 holding this block's
/// answer, which is the row the next block's mixer reads. `captured` is scratch: it holds the
/// residual read out of the capture, which is `compare`'s first operand, the side `rel_l2`
/// divides by.
fn layer_diff(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    mixer: ?*const model_weights.Delta_net,
    run: *Mixer_run,
    residual: []f32,
    captured: []f32,
    refused: *Writer,
) !?ops_compare.Diff {
    const tensors: *const model_weights.Delta_net = mixer orelse return null;
    assert(captured.len == residual.len); // the comparison lines up one element of each operand
    const row: u64 = run.shape.embd; // the stream the mixer reads, and writes
    model_delta_net.zero_state(&run.buffers);
    try model_delta_net.step(
        &run.buffers,
        &run.shape,
        tensors,
        residual[0..row],
        run.epsilon,
    );
    @memcpy(residual[0..row], run.buffers.out);
    var name_buffer: [model_reference.residual_name_bytes_max]u8 = undefined;
    try read_residual(
        io,
        gpa,
        reference,
        model_reference.Reference.residual_name(&name_buffer, block),
        captured,
        refused,
    );
    return try ops_compare.compare(captured, residual);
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
/// bytes that hash to something else -- refuses before anything prints. The recurrent blocks'
/// mixers run here, one after the other over the residual; the two hyper-connection mixes, the
/// mixture-of-experts FFN and the output norm run nowhere in this build, so a block's line compares
/// those mixers' answer against a residual the reference reached through all of them.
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
    // 64 KiB each, on the stack: the widest residual either side can reach. `residual` is the one
    // the blocks step over, `given` stays the residual the input line compares, and `captured` is
    // the scratch each checkpoint read decodes into, which `write_report` re-reads as `hc_init`.
    var given_buffer: [model_forward.residual_elements_max]f32 = undefined;
    var captured_buffer: [model_forward.residual_elements_max]f32 = undefined;
    var residual_buffer: [model_forward.residual_elements_max]f32 = undefined;
    const given: []f32 = given_buffer[0..@intCast(width)];
    const captured: []f32 = captured_buffer[0..@intCast(width)];
    const residual: []f32 = residual_buffer[0..@intCast(width)];
    try model_forward.init_wide_residual(bound.token_embd, token, streams, given);
    @memcpy(residual, given); // block 0 steps over the row the input line compares

    // One run of f32 values, re-used by every block: the mixer's buffers are the shape's own total.
    const derived: model_weights.Derived = try binder.derived();
    var run: Mixer_run = try mixer_run(gpa, &derived, config.layer_norm_rms_epsilon);
    defer gpa.free(run.memory);
    assert(run.shape.embd == row); // the stream the mixer reads is one stream of the wide residual

    var diffs: std.ArrayList(?ops_compare.Diff) = try block_diffs(
        io,
        gpa,
        &reference,
        &binder,
        @intCast(config.block_count),
        &run,
        residual,
        captured,
        refused,
    );
    defer diffs.deinit(gpa);

    // `write_report` flushes what it prints, and names the capture file it refused:
    // a buffered writer keeps its bytes in the process, and the command's exit does not.
    try write_report(io, gpa, &reference, out, request.json, diffs.items, given, captured, refused);
}

/// One entry per block of the model: the comparison of what this build's mixer left in `residual`
/// with the capture's residual after that block, or `null` for a block whose mixer runs nowhere in
/// this build. The blocks step in order, each over what the one before it left.
fn block_diffs(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    binder: *model_weights.Binder,
    blocks: u64,
    run: *Mixer_run,
    residual: []f32,
    captured: []f32,
    refused: *Writer,
) !std.ArrayList(?ops_compare.Diff) {
    var diffs: std.ArrayList(?ops_compare.Diff) = .empty;
    errdefer diffs.deinit(gpa);
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        const layer: model_weights.Layer = try binder.bind_layer(@intCast(block));
        const mixer: ?*const model_weights.Delta_net =
            if (runs_mixer(layer.kind)) &layer.mixer.delta_net else null;
        const diff: ?ops_compare.Diff = try layer_diff(
            io,
            gpa,
            reference,
            block,
            mixer,
            run,
            residual,
            captured,
            refused,
        );
        try diffs.append(gpa, diff);
    }
    assert(diffs.items.len == blocks); // one entry per block, in the order the blocks step
    return diffs;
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
    try write_report(
        io,
        alloc,
        &reference,
        &out,
        false,
        &[_]?ops_compare.Diff{ null, null },
        expected_row,
        expected_row,
        &refused,
    );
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
    try write_report(
        io,
        alloc,
        &reference,
        &out,
        true,
        &[_]?ops_compare.Diff{ null, null },
        &given,
        &expected,
        &refused,
    );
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
        write_report(
            io,
            alloc,
            &reference,
            &out,
            false,
            &[_]?ops_compare.Diff{ null, null },
            &given,
            &expected,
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
        &[_]?ops_compare.Diff{null},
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
            &[_]?ops_compare.Diff{null},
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
    // The run of f32 values the blocks step over, and two blocks' checkpoints read: the two
    // allocations a block's line needs, failed one at a time here as well.
    var run: Mixer_run = try mixer_run(allocator, &tiny_derived, fixture_epsilon);
    defer allocator.free(run.memory);
    var residual: [4]f32 = .{ 1, 2, 3, 4 };
    var layer_captured: [4]f32 = @splat(0);
    var diffs: [2]?ops_compare.Diff = try fixture_layer_diffs(
        std.testing.io,
        allocator,
        &reference,
        &run,
        &residual,
        &layer_captured,
        &refused.writer,
    );
    try write_report(
        std.testing.io,
        allocator,
        &reference,
        &report.writer,
        false,
        &diffs,
        &given,
        &expected,
        &refused.writer,
    );
}

/// Test helper: the two fixture blocks stepped in order, block 0 with the mixer that answers zero
/// and block 1 with the mixer that answers its gated norm, over the run the caller owns.
fn fixture_layer_diffs(
    io: std.Io,
    allocator: std.mem.Allocator,
    reference: *model_reference.Reference,
    run: *Mixer_run,
    residual: []f32,
    captured: []f32,
    refused: *Writer,
) ![2]?ops_compare.Diff {
    const first: ?ops_compare.Diff = try layer_diff(
        io,
        allocator,
        reference,
        0,
        &closed_mixer,
        run,
        residual,
        captured,
        refused,
    );
    const second: ?ops_compare.Diff = try layer_diff(
        io,
        allocator,
        reference,
        1,
        &open_mixer,
        run,
        residual,
        captured,
        refused,
    );
    return .{ first, second };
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
    const file_bytes: []const u8 = residual_file_bytes(values, bytes[0..width]);
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.Reference.residual_name(&name_buffer, block),
        .data = file_bytes,
    });
}

/// Test helper: the digest list over `names`, each row hashed from the bytes the capture directory
/// already holds, replacing the list `write_capture` wrote. The files are read back rather than
/// re-encoded, so a digest always describes the bytes on disk.
fn write_digest_list(io: std.Io, tmp: *std.testing.TmpDir, names: []const []const u8) !void {
    var list_buffer: [88 * 4]u8 = undefined; // a row is 69 bytes plus the name; four rows fit
    assert(names.len <= 4); // the buffer above is priced for four rows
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
    try tmp.dir.writeFile(io, .{
        .sub_path = model_reference.checksum_list_name,
        .data = list_buffer[0..@intCast(end)],
    });
}

/// Test helper: the counts of the mixer the fixtures below build, as `Binder.derived` would price
/// them: an embedding of 2, one key vector of 2, one state matrix of 2 by 2, one value head, and a
/// convolution of 6 channels of 2 taps.
const tiny_derived: model_weights.Derived = blk: {
    var d: model_weights.Derived = std.mem.zeroes(model_weights.Derived);
    d.n_embd = 2;
    d.conv_columns = 6;
    d.value_dim = 2;
    d.state_size = 2;
    d.time_step_rank = 1;
    d.conv_kernel = 2;
    break :blk d;
};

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

/// One whose output projection weighs nothing, so the mixer answers zero for any input and the
/// residual after it is hand-derivable.
const closed_mixer: model_weights.Delta_net = fixture_mixer(&closed_bytes);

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

    var diffs: [2]?ops_compare.Diff = .{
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
        &diffs,
        &given,
        &expected_row,
        &refused,
    );
    var list: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer list.deinit(std.testing.allocator);
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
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
        &diffs,
        &given,
        &expected_row,
        &refused,
    );
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"input\",\"max_abs\":0e0,\"rel_l2\":0e0}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":0,\"max_abs\":0e0,\"rel_l2\":0e0}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":1,\"max_abs\":4e0,\"rel_l2\":5e-1}\n" ++
            "{\"checkpoint\":\"logits\",\"missing\":true}\n",
        json_list.items,
    );
}

test "each block steps over stream 0 of the residual, from a state of zeros" {
    // The closed mixer leaves a row of zeros, so the residual after block 0 is stream 0 zeroed and
    // the other stream untouched, which is what its capture file holds: the line says nothing. The
    // open mixer reads that row of zeros and answers zero too, and its capture holds twice that
    // residual, so its line carries the 4 and the 5e-1 of a difference the test wrote by hand.
    //
    // A step that carried block 0's convolution history or state matrices into block 1 would answer
    // with something other than zeros there, and the second line would stop carrying those numbers:
    // the capture is one token at position 0, and the graph that captured it started every block
    // from zeros.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 1, 760);
    try write_layer_residual(std.testing.io, &tmp, 0, &[_]f32{ 0, 0, 3, 4 });
    try write_layer_residual(std.testing.io, &tmp, 1, &[_]f32{ 0, 0, 6, 8 });
    try write_digest_list(std.testing.io, &tmp, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
        "l_last-1.bin",
    });

    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    const alloc = std.testing.allocator;
    var reference: model_reference.Reference = try model_reference.open(std.testing.io, alloc, dir);
    defer reference.deinit(alloc);

    var run: Mixer_run = try mixer_run(alloc, &tiny_derived, fixture_epsilon);
    defer alloc.free(run.memory);

    var residual: [4]f32 = .{ 1, 2, 3, 4 }; // stream 0 is the row the mixer reads and writes
    var captured: [4]f32 = @splat(0);
    var refusal_buffer: [128]u8 = undefined;
    var refused: Writer = .fixed(&refusal_buffer);

    const first: ?ops_compare.Diff = try layer_diff(
        std.testing.io,
        alloc,
        &reference,
        0,
        &closed_mixer,
        &run,
        &residual,
        &captured,
        &refused,
    );
    try std.testing.expectEqual(@as(f64, 0), first.?.max_abs);
    try std.testing.expectEqual(@as(f64, 0), first.?.rel_l2);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0, 0, 3, 4 }, &residual);

    const second: ?ops_compare.Diff = try layer_diff(
        std.testing.io,
        alloc,
        &reference,
        1,
        &open_mixer,
        &run,
        &residual,
        &captured,
        &refused,
    );
    try std.testing.expectEqual(@as(f64, 4), second.?.max_abs);
    try std.testing.expectEqual(@as(f64, 0.5), second.?.rel_l2);
    try std.testing.expect(refused.end == 0); // every checkpoint file was in the capture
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

/// Test helper: one tensor of the model image below: the name `model/weights.zig` looks up, the
/// four dimensions `gguf/tensor_info.zig` stores, and the bytes of its data section. Every tensor
/// of the image is `f32`.
const Image_row = struct { name: []const u8, dims: [4]u64, bytes: []const u8 };

/// Test helper: `blk.<layer>.<leaf>`, the name `model/weights.zig`'s `name_of` builds for a block.
/// `layer` is written as digits, because that is how the name holds them.
fn image_name(comptime layer: []const u8, comptime leaf: []const u8) []const u8 {
    return "blk." ++ layer ++ "." ++ leaf;
}

/// Test helper: the bytes of an `f32` tensor of `values` elements that weighs nothing. The rows of
/// a block this build binds but runs no mixer over are all of these.
fn image_zeros(comptime values: u64) [values * 4]u8 {
    return @splat(0);
}

/// Test helper: a row of `columns` by `rows` `f32` values, every one zero.
fn zero_row(comptime name: []const u8, comptime columns: u64, comptime rows: u64) Image_row {
    assert(columns >= 1 and rows >= 1); // a stored dimension holds at least one element
    return .{
        .name = name,
        .dims = .{ columns, rows, 1, 1 },
        .bytes = &image_zeros(columns * rows),
    };
}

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
fn image_ffn_rows(comptime layer: []const u8) [8]Image_row {
    return .{
        zero_row(image_name(layer, "ffn_gate_inp.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_gate_inp_shexp.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_gate_exps.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_up_exps.weight"), 2, 1),
        zero_row(image_name(layer, "ffn_down_exps.weight"), 1, 2),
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

/// Test helper: block 0's nine DeltaNet tensors, over the fixture mixer's bytes with the identity
/// output projection, so what the gated norm leaves reaches the residual.
const image_delta_rows: [9]Image_row = .{
    .{ .name = image_name("0", "attn_qkv.weight"), .dims = .{ 2, 6, 1, 1 }, .bytes = &qkv_bytes },
    .{ .name = image_name("0", "attn_gate.weight"), .dims = .{ 2, 2, 1, 1 }, .bytes = &gate_bytes },
    .{
        .name = image_name("0", "ssm_conv1d.weight"),
        .dims = .{ 2, 6, 1, 1 },
        .bytes = &conv_bytes,
    },
    .{ .name = image_name("0", "ssm_dt.bias"), .dims = .{ 1, 1, 1, 1 }, .bytes = &dt_bias_bytes },
    .{
        .name = image_name("0", "ssm_alpha.weight"),
        .dims = .{ 2, 1, 1, 1 },
        .bytes = &alpha_bytes,
    },
    .{ .name = image_name("0", "ssm_beta.weight"), .dims = .{ 2, 1, 1, 1 }, .bytes = &beta_bytes },
    .{ .name = image_name("0", "ssm_a"), .dims = .{ 1, 1, 1, 1 }, .bytes = &a_bytes },
    .{ .name = image_name("0", "ssm_norm.weight"), .dims = .{ 2, 1, 1, 1 }, .bytes = &norm_bytes },
    .{ .name = image_name("0", "ssm_out.weight"), .dims = .{ 2, 2, 1, 1 }, .bytes = &open_bytes },
};

/// The image's tensor table, in the order the data section holds it: the model's own tensors, then
/// block 0 (the DeltaNet mixer), then block 1 (full attention). `image_block_one_row` is where a
/// table stops short of block 1, which is a file with no weights for that block.
const image_rows = image_model_rows ++
    image_mix_rows("0") ++ image_ffn_rows("0") ++ image_delta_rows ++
    image_mix_rows("1") ++ image_ffn_rows("1") ++ image_attention_rows("1");
const image_block_one_row: u64 = image_model_rows.len + image_mix_rows("0").len +
    image_ffn_rows("0").len + image_delta_rows.len;

/// Test helper: the offset a tensor starts at when the data section has used `used` bytes: the next
/// multiple of the alignment the file declares. The rule `gguf/tensor_info.zig`'s `data_start`
/// prices a file's data section with. Units: bytes.
fn image_data_start(used: u64) u64 {
    return gguf_tensor_info.data_start(used, gguf_file.alignment_default);
}

/// Test helper: bytes the widest image's data section holds, walked the way `image_file` walks it.
/// Units: bytes.
const image_data_bytes_max: u64 = blk: {
    var used: u64 = 0; // units: bytes of the section the walk has placed
    for (image_rows) |row| used = image_data_start(used) + @as(u64, row.bytes.len);
    break :blk used;
};
/// Test helper: bytes of the buffer the image is written into: its metadata, its infos, the padding
/// before its data section and the section itself. It is the widest image's own length, so the test
/// that writes that image finds a buffer one byte off the run.
const image_file_bytes_max: u64 = 7940;

/// Test helper: the metadata the image declares: the architecture, the 26 `qwen4exp.*` counts
/// `model/config.zig` reads, and one entry more, which `from_metadata` asserts a file holds. The
/// PLE gate is absent, which is what leaves the model with no PLE block to bind. The counts are
/// the ones the table above holds dimensions for: an embedding of 2 over 4 streams of a low rank
/// of 1, one key head and one value head of one element each, one DeltaNet mixer of 6 channels
/// and 2 taps over a state of 2 by 2, and one expert of one value each.
fn add_image_metadata(builder: *gguf_builder.Builder) !void {
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_string("general.name", "tiny");
    try builder.add_int("qwen4exp.block_count", i32, 2);
    try builder.add_int("qwen4exp.context_length", i32, 32);
    try builder.add_int("qwen4exp.embedding_length", i32, 2);
    try builder.add_int("qwen4exp.attention.head_count", i32, 1);
    try builder.add_int("qwen4exp.attention.head_count_kv", i32, 1);
    try builder.add_int("qwen4exp.attention.key_length", i32, 1);
    try builder.add_int("qwen4exp.attention.value_length", i32, 1);
    try builder.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", fixture_epsilon);
    try builder.add_int("qwen4exp.rope.dimension_count", i32, 2);
    try builder.add_int_array("qwen4exp.rope.dimension_sections", i32, &[_]i32{ 1, 1, 0, 0 });
    try builder.add_f32("qwen4exp.rope.freq_base", 10000.0);
    try builder.add_int("qwen4exp.expert_count", i32, 1);
    try builder.add_int("qwen4exp.expert_used_count", i32, 1);
    try builder.add_int("qwen4exp.expert_feed_forward_length", i32, 1);
    try builder.add_int("qwen4exp.expert_shared_feed_forward_length", i32, 1);
    try builder.add_int("qwen4exp.full_attention_interval", i32, 2);
    try builder.add_int("qwen4exp.ssm.conv_kernel", i32, 2);
    try builder.add_int("qwen4exp.ssm.state_size", i32, 2);
    try builder.add_int("qwen4exp.ssm.group_count", i32, 1);
    try builder.add_int("qwen4exp.ssm.time_step_rank", i32, 1);
    try builder.add_int("qwen4exp.ssm.inner_size", i32, 2);
    try builder.add_int("qwen4exp.hyper_connection.count", i32, 4);
    try builder.add_int("qwen4exp.hyper_connection.low_rank", i32, 1);
    try builder.add_int("qwen4exp.attention.indexer.head_count", i32, 1);
    try builder.add_int("qwen4exp.attention.indexer.key_length", i32, 1);
    try builder.add_int("qwen4exp.attention.indexer.top_k", i32, 1);
}

/// Test helper: the metadata entries `add_image_metadata` writes. Units: entries.
const image_metadata_count: u64 = 28;

/// Test helper: the image file: `rows` as its tensor table, each row at its own aligned offset in
/// the data section, over the metadata above. The answer views `buffer`, which the caller keeps
/// alive.
fn image_file(buffer: []u8, rows: []const Image_row) ![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(
        buffer,
        rows.len,
        image_metadata_count,
    );
    try add_image_metadata(&builder);

    var used: u64 = 0; // units: bytes of the data section the walk has placed
    for (rows) |row| {
        assert(@as(u64, row.bytes.len) == row.dims[0] * row.dims[1] * 4); // the bytes hold the row
        used = image_data_start(used) + @as(u64, row.bytes.len); // the offsets price the section
    }
    const section_bytes: u64 = used; // what the data section of this table weighs
    used = 0;
    for (rows) |row| {
        const start: u64 = image_data_start(used);
        try builder.add_tensor(row.name, &row.dims, .f32, start);
        used = start + @as(u64, row.bytes.len);
    }

    // The section's gaps hold zeros: the offsets say where each row starts, and no reader looks
    // between one row's end and the next row's aligned start.
    var data: [image_data_bytes_max]u8 = @splat(0);
    assert(section_bytes <= image_data_bytes_max); // the widest table these fixtures build fits
    used = 0;
    for (rows) |row| {
        const start: u64 = image_data_start(used);
        @memcpy(data[start..][0..row.bytes.len], row.bytes);
        used = start + @as(u64, row.bytes.len);
    }
    return builder.finish(gguf_file.alignment_default, data[0..used]);
}

/// Test helper: the two paths `check_model` opens a capture at: the shard inside the capture
/// directory, and that directory itself, named from the temporary root the parser is given.
const image_paths = struct {
    shard: []const u8,
    reference: []const u8,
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
) !image_paths {
    const image: []const u8 = try image_file(buffer, rows);
    try captured.dir.writeFile(io, .{ .sub_path = gguf_testing.fixture_shard_name, .data = image });
    return .{
        .shard = gguf_testing.tmp_path(shard_buffer, captured, gguf_testing.fixture_shard_name),
        .reference = std.fmt.bufPrint(
            reference_buffer,
            "{s}/{s}",
            .{ gguf_testing.tmp_subdirectory, captured.sub_path },
        ) catch unreachable, // two path parts, which `tmp_path`'s buffers already fit
    };
}

test "the command walks two blocks: the mixer prints numbers, the attention block says missing" {
    // The image above is a whole qwen4exp model two blocks deep, and its metadata declares
    // `block_count` 2 with `full_attention_interval` 2, so block 0 runs the DeltaNet mixer and
    // block 1 binds a full-attention mixer this build runs nowhere. The report therefore prints one
    // line per block: block 0 with the numbers of a step the command really took, block 1 saying
    // `missing`. The loop bound is what this test walks to: a bound that reached a third block
    // would bind `blk.2.*`, which the file does not hold, and the call below would answer
    // `MissingTensor`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();

    // The capture: the wide residual before block 0, and the residual block 0 leaves.
    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try write_capture(io, &captured_dir, &row, streams, 7);

    // Block 0 leaves stream 0 holding its mixer's answer over that row, and the other three streams
    // holding the row itself: the step writes one stream and reads one. The answer is the model
    // area's step over the nine tensors this file holds, so the line below carries the zeros of two
    // equal residuals -- and any block that stepped over a residual it had not loaded from the
    // embedding, or over what its predecessor left, answers something else and stops carrying them.
    var run: Mixer_run = try mixer_run(alloc, &tiny_derived, fixture_epsilon);
    defer alloc.free(run.memory);
    model_delta_net.zero_state(&run.buffers);
    try model_delta_net.step(&run.buffers, &run.shape, &open_mixer, &row, fixture_epsilon);
    var after: [8]f32 = undefined; // 4 streams of 2 values
    @memcpy(after[0..2], run.buffers.out);
    var stream: u64 = 1; // units: streams of the residual the step left untouched
    while (stream < streams) : (stream += 1) {
        @memcpy(after[@intCast(stream * 2)..][0..2], &row);
    }
    try write_layer_residual(io, &captured_dir, 0, &after);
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
        &image_rows,
    );

    var out_list: std.ArrayList(u8) = .empty;
    var out: Writer = try capture(&out_list);
    var refused_list: std.ArrayList(u8) = .empty;
    var refused: Writer = try capture(&refused_list);

    try check_model(
        io,
        alloc,
        .{ .reference = paths.reference, .json = false },
        paths.shard,
        &out,
        &refused,
    );
    var printed: std.ArrayList(u8) = Writer.toArrayList(&out);
    defer printed.deinit(alloc);
    try std.testing.expectEqualStrings(
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "layer 0 max_abs 0e0 rel_l2 0e0\n" ++
            "layer 1 missing\n" ++
            "logits missing\n",
        printed.items,
    );
    var refused_written: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_written.deinit(alloc);
    try std.testing.expectEqualStrings("", refused_written.items);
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
    const image: []const u8 = try image_file(&buffer, &image_rows);
    const image_bytes: u64 = @intCast(image.len);
    try std.testing.expectEqual(@as(u64, image_file_bytes_max), image_bytes); // the buffer is exact
    var parsed: gguf_file.File = try gguf_file.parse(alloc, image);
    defer gguf_file.deinit(&parsed, alloc);
    const config: Config = try model_config.from_metadata(&parsed);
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
    // at least the three lines of the smallest walk below, and the refusal sink holds nothing.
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
    );
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        check_with_allocator,
        .{&paths},
    );
}
