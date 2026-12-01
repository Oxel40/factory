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
const model_ffn = @import("../model/ffn.zig");
const model_block = @import("../model/block.zig");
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

/// The four checkpoint names the report prints. `layer` and `ffn` are the two printed with a
/// number; the `ffn` line names the experts that block's router picked.
const checkpoint_input: []const u8 = "input";
const checkpoint_layer: []const u8 = "layer";
const checkpoint_ffn: []const u8 = "ffn";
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

/// One block's route: the ids of the experts this build's router picked for it, joined by `x` and
/// followed by their count, and the JSON line's `ids` list with its `count`. One line per block. A
/// config that keeps no expert — `expert_used_count` of zero, which `validate` accepts — names no
/// ids and counts none.
fn print_route(out: *Writer, json: bool, block: u64, ids: []const u32) !void {
    const kept: u64 = @intCast(ids.len); // units: experts this block's gating kept
    if (json) {
        const head = "{{\"checkpoint\":\"{s}\",\"layer\":{d},\"ids\":[";
        try out.print(head, .{ checkpoint_ffn, block });
        for (ids, 0..) |expert, at| {
            if (at != 0) try out.print(",", .{}); // between two ids, never before the first
            try out.print("{d}", .{expert});
        }
        try out.print("],\"count\":{d}}}\n", .{kept});
        return;
    }
    try out.print("{s} {d} route ", .{ checkpoint_ffn, block }); // the ids follow the word `route`
    for (ids, 0..) |expert, at| {
        if (at != 0) try out.print("x", .{}); // between two ids, never before the first
        try out.print("{d}", .{expert});
    }
    try out.print(" x {d}\n", .{kept}); // and the count of them, after ` x `
}

/// The whole report: the input checkpoint compared against the residual the capture holds before
/// block 0, then one route line and one line per block of the model, then the logits line. A block
/// line carries the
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
    routes: []const u32,
    used: u64,
    given: []const f32,
    expected: []f32,
    refused: *Writer,
) !void {
    assert(diffs.len <= 48); // the capture's record: 48 blocks, one layer line each
    assert(given.len == expected.len); // both sides hold one wide residual, of one width
    try read_residual(io, gpa, reference, model_reference.residual_first_name, expected, refused);
    const input: ops_compare.Diff = try ops_compare.compare(expected, given);
    try print_checkpoint(out, json, checkpoint_input, null, input);

    // One route line per block, before the block's own line: the ids the FFN of that block reads
    // its expert rows for, `used` of them per block, in the order the walk routed them.
    assert(routes.len == diffs.len * used); // one id list per layer line
    var routed: u64 = 0; // units: blocks whose route line printed
    while (routed < diffs.len) : (routed += 1) {
        try print_route(out, json, routed, routes[routed * used ..][0..used]);
    }
    assert(routed == diffs.len); // Postcondition: one route line for every block of the model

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
    const run: Mixer_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_delta_net.Buffers.from_slice(memory, &shape),
        .epsilon = epsilon,
    };
    assert(run.buffers.out.len == shape.embd); // the answer view is one row of the wide residual
    assert(run.buffers.qkv.len == shape.conv_columns); // and the projection view is the whole qkv
    return run;
}

/// What one block's two hyper-connection mixes and two combines need: the counts
/// `model_block.shape` priced from the binder's `Derived`, and the views carved out of one
/// caller-owned run of f32 values. The run is re-used by every block, as the mixer's is.
const Block_run = struct {
    shape: model_block.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_block.Buffers,
};

/// The run of f32 values one block's mixes write, allocated and carved. `total_elements` is the
/// shape's own sum of the parts, so `from_slice` takes it; the caller frees `memory`.
fn block_run_new(gpa: std.mem.Allocator, derived: *const model_weights.Derived) !Block_run {
    const shape: model_block.Shape = model_block.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const run: Block_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_block.Buffers.from_slice(memory, &shape),
    };
    assert(run.buffers.attn_stream.len == shape.embd); // the row the block's mixer reads
    assert(run.buffers.inject.len == shape.streams); // and one injection value per stream
    return run;
}

/// What one block's FFN gating needs: the counts `model_ffn.shape` priced from the binder's
/// `Derived` and the config's expert counts, the views carved out of one caller-owned run of f32
/// values, and the flat list of expert ids the walk collects, `used` of them per block. The run is
/// re-used by every block, as the mixer's is; only the id list grows across the walk.
const Ffn_run = struct {
    shape: model_ffn.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_ffn.Buffers,
    routes: []u32, // one id per expert of every block: `blocks * shape.used` of them

    fn deinit(self: *Ffn_run, gpa: std.mem.Allocator) void {
        gpa.free(self.memory);
        gpa.free(self.routes);
    }
};

/// The run of f32 values one block's FFN gating writes, allocated and carved, with the id list the
/// whole walk needs. `total_elements` is the shape's own sum of the parts, so `from_slice` takes
/// it; the caller frees both runs through `Ffn_run.deinit`.
fn ffn_run(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
    blocks: u64,
) !Ffn_run {
    const shape: model_ffn.Shape = model_ffn.shape(config, derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const slots: u64 = blocks * shape.used; // one id list per block of the model
    const routes: []u32 = try gpa.alloc(u32, @intCast(slots)); // zero wide when none are kept
    errdefer gpa.free(routes);
    const run: Ffn_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_ffn.Buffers.from_slice(memory, &shape),
        .routes = routes,
    };
    assert(run.buffers.logits.len == shape.expert_count); // one logit per expert of the model
    assert(run.buffers.out.len == shape.embd); // one answer row, the width the mixer's row has
    return run;
}

/// The three wide residuals of the walk, carved out of one run of f32 values: `given` is what the
/// token embedding writes and the input line compares, `residual` is the copy the blocks step
/// over, and `captured` is the scratch each checkpoint read decodes into.
const Residuals = struct {
    memory: []f32, // three runs of `width` values, carved in the order of the fields
    width: u64,
    given: []f32,
    residual: []f32,
    captured: []f32,
};

/// Everything one walk of the model allocates and re-uses for every block: the three wide
/// residuals, the mixer's run of f32 scratch, and the FFN gate's run with the id list of every
/// block. The three are freed together, in the order they were taken.
const Runs = struct {
    residuals: Residuals,
    mixer: Mixer_run,
    block: Block_run,
    ffn: Ffn_run,

    fn deinit(self: *Runs, gpa: std.mem.Allocator) void {
        self.ffn.deinit(gpa);
        gpa.free(self.block.memory);
        gpa.free(self.mixer.memory);
        gpa.free(self.residuals.memory);
    }
};

/// The three runs above, each handed over only after its own allocation and its own carve succeed,
/// so a failure part-way through frees what came before it and leaves nothing half-owned.
fn walk_runs(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
    row: u64,
    streams: u64,
    blocks: u64,
) !Runs {
    const residuals: Residuals = try residual_run(gpa, row, streams);
    errdefer gpa.free(residuals.memory);
    const mixer: Mixer_run = try mixer_run(gpa, derived, config.layer_norm_rms_epsilon);
    errdefer gpa.free(mixer.memory); // the mixer's run is the caller's only once this returns
    var ffn: Ffn_run = try ffn_run(gpa, config, derived, blocks);
    errdefer ffn.deinit(gpa); // and so are the gate's run and its id list, together
    const block: Block_run = try block_run_new(gpa, derived);
    errdefer gpa.free(block.memory); // and the two mixes' scratch, which holds no list
    assert(mixer.shape.embd == row); // the mixer reads one stream of the wide residual
    assert(ffn.shape.embd == row); // the router reads that same stream, the mixer's own row
    assert(block.shape.hc_dim == row * streams); // the block steps over every stream at once
    assert(ffn.routes.len == blocks * ffn.shape.used); // one id list per block, `used` ids in each
    return .{ .residuals = residuals, .mixer = mixer, .block = block, .ffn = ffn };
}

/// The three residuals, at the width `model_forward.residual_width` prices for a stream of `row`
/// values over `streams` of them. Each view is one third of the run, so a `width` that does not
/// divide evenly into it is refused here rather than overlapping two of them.
fn residual_run(gpa: std.mem.Allocator, row: u64, streams: u64) !Residuals {
    const width: u64 = try model_forward.residual_width(row, streams);
    const total: u64 = width * 3; // three residuals, each `width` values wide
    assert(total >= width); // the three lengths are priced, not added into a wrap
    assert(width >= row); // each view is wide enough for the row a block's mixer reads
    const memory: []f32 = try gpa.alloc(f32, @intCast(total));
    errdefer gpa.free(memory); // no view of the run is the caller's until this returns
    const run: Residuals = .{
        .memory = memory,
        .width = width,
        .given = memory[0..width],
        .residual = memory[width .. 2 * width],
        .captured = memory[2 * width ..][0..width],
    };
    // three views of one allocation, in order: each starts where the one before it ends
    assert(run.residual.ptr == run.given.ptr + width);
    assert(run.captured.ptr == run.residual.ptr + width);
    return run;
}

/// One block's checkpoint as numbers: the whole block -- the attention mix, the mixer, its combine,
/// the FFN mix, the FFN, and its combine -- stepped over the wide residual, and that residual
/// compared with the capture's residual after the block. Null when the block's mixer is one this
/// build runs nowhere, which is the line that prints `missing`. `ids` comes back with the experts
/// this block's FFN kept, which is the row of *this* block: the gate reads the FFN mix's answer
/// inside the block, the only FFN input this build can produce.
///
/// The state starts at zero for every block: the capture is one token at position 0, and the graph
/// that captured it built each block's convolution history and state matrices from zeros, so no
/// block here has a predecessor to carry. `residual` comes back holding the block's wide answer,
/// which is what the next block steps over. `captured` is scratch: it holds the residual read out
/// of the capture, which is `compare`'s first operand, the side `rel_l2` divides by.
fn layer_diff(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    layer: *const model_weights.Layer,
    run: *Mixer_run,
    block_run: *Block_run,
    ffn: *Ffn_run,
    ids: []u32,
    residual: []f32,
    captured: []f32,
    refused: *Writer,
) !?ops_compare.Diff {
    if (!runs_mixer(layer.kind)) return null; // no mixer of ours runs over an attention block
    assert(captured.len == residual.len); // the comparison lines up one element of each operand
    assert(@as(u64, residual.len) == block_run.shape.hc_dim); // the wide residual, every stream
    assert(ids.len == ffn.shape.used); // and one id per expert this block's gating keeps
    model_delta_net.zero_state(&run.buffers);
    try model_block.step(
        &block_run.buffers,
        &block_run.shape,
        layer,
        &run.buffers,
        &run.shape,
        &ffn.buffers,
        &ffn.shape,
        residual,
        ids,
        run.epsilon,
    );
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
/// mixers run here, one after the other over the residual, and so does each block's FFN gate,
/// whose ids the report prints and nothing else reads: the FFN's answer, the two hyper-connection
/// mixes and the output norm reach nothing the report compares, so a block's line compares those
/// mixers' answer against the residual the reference's block left, its own mixes and FFN included.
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
    const row: u64 = @intCast(config.embedding_length);
    const streams: u64 = @intCast(config.hyper_connection_count);
    const blocks: u64 = @intCast(config.block_count); // the blocks the walk steps, one line each
    // the binder priced the embedding on the config, so the row it reads is the row of `hc_init`
    assert(bound.token_embd.info.dimensions[0] == row);

    const derived: model_weights.Derived = try binder.derived();
    var runs: Runs = try walk_runs(gpa, &config, &derived, row, streams, blocks);
    defer runs.deinit(gpa);
    try model_forward.init_wide_residual(bound.token_embd, token, streams, runs.residuals.given);
    @memcpy(runs.residuals.residual, runs.residuals.given); // block 0 reads the input line's row

    var walk: Walk = try block_diffs(
        io,
        gpa,
        &reference,
        &binder,
        blocks,
        &runs.mixer,
        &runs.block,
        &runs.ffn,
        runs.residuals.residual,
        runs.residuals.captured,
        refused,
    );
    defer walk.diffs.deinit(gpa);
    defer walk.routes.deinit(gpa);

    // `write_report` flushes what it prints, and names the capture file it refused:
    // a buffered writer keeps its bytes in the process, and the command's exit does not.
    try write_report(
        io,
        gpa,
        &reference,
        out,
        request.json,
        walk.diffs.items,
        walk.routes.items,
        runs.ffn.shape.used,
        runs.residuals.given,
        runs.residuals.captured,
        refused,
    );
}

/// The two lists one walk of the model leaves behind: `diffs` holds one entry per block -- the
/// comparison of what this build's mixer left in `residual` with the capture's residual after that
/// block, or `null` for a block whose mixer runs nowhere in this build -- and `routes` holds the
/// expert ids of the same blocks, `used` of them per block in the same order.
const Walk = struct {
    diffs: std.ArrayList(?ops_compare.Diff),
    routes: std.ArrayList(u32),
};

/// The walk of the blocks, in order, each over what the one before it left. A block this build
/// steps routes its FFN inside that step, over the row the FFN mix left; a block it skips routes
/// over the boundary stream, the only row it has, and its line says `missing`. The ids go to
/// `ffn.routes`, `used` of them per block, and the diffs to the returned list, so the report reads
/// the two lists of one walk side by side.
fn block_diffs(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    binder: *model_weights.Binder,
    blocks: u64,
    run: *Mixer_run,
    block_run: *Block_run,
    ffn: *Ffn_run,
    residual: []f32,
    captured: []f32,
    refused: *Writer,
) !Walk {
    var walk: Walk = .{ .diffs = .empty, .routes = .empty };
    errdefer walk.diffs.deinit(gpa);
    errdefer walk.routes.deinit(gpa);
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        const layer: model_weights.Layer = try binder.bind_layer(@intCast(block));
        // The capture holds one residual per block boundary -- `hc_init.bin` before block 0, and
        // `l_last-N.bin` after block N -- and no residual from inside a block. A block this build
        // steps needs none: its gate reads the mix's answer row inside the step. A block it skips
        // has no answer row, so its gate reads the boundary stream the walk carried this far.
        const picked: []u32 = ffn.routes[block * ffn.shape.used ..][0..ffn.shape.used];
        assert(picked.ptr == ffn.routes.ptr + block * ffn.shape.used); // block N's ids, at N*used
        if (!runs_mixer(layer.kind)) {
            try model_ffn.route(
                &ffn.buffers,
                &ffn.shape,
                &layer.ffn,
                residual[0..ffn.shape.embd],
                picked,
            );
        }
        const diff: ?ops_compare.Diff = try layer_diff(
            io,
            gpa,
            reference,
            block,
            &layer,
            run,
            block_run,
            ffn,
            picked,
            residual,
            captured,
            refused,
        );
        try walk.diffs.append(gpa, diff);
        try walk.routes.appendSlice(gpa, picked);
    }
    assert(walk.diffs.items.len == blocks); // one entry per block, in the order the blocks step
    assert(walk.routes.items.len == blocks * ffn.shape.used); // and one id list per block
    return walk;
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

/// The whole text of the smallest report: an input line, one route line, one layer line, a logits
/// line.
// One route line per block, after `input` and before that block's line: the ids the block's
// gating kept, `x`-joined, and their count after ` x `.
const report_lines: []const u8 =
    "input max_abs 0e0 rel_l2 0e0\nffn 0 route 9 x 1\nlayer 0 missing\nlogits missing\n";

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
        &[_]u32{ 9, 5, 100, 42 },
        2,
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
        "input max_abs 0e0 rel_l2 0e0\n" ++
            "ffn 0 route 9x5 x 2\n" ++ // the first block's two ids, in the order it picked them
            "ffn 1 route 100x42 x 2\n" ++ // and the second block's, which differ from the first's
            "layer 0 missing\nlayer 1 missing\nlogits missing\n",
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
        &[_]u32{ 9, 5, 100, 42 },
        2,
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
            "{\"checkpoint\":\"ffn\",\"layer\":0,\"ids\":[9,5],\"count\":2}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":1,\"ids\":[100,42],\"count\":2}\n" ++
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
            &[_]u32{ 9, 5, 100, 42 },
            2,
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
        &[_]u32{9},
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
            &[_]?ops_compare.Diff{null},
            &[_]u32{9},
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
    // The run of f32 values the blocks step over, and two blocks' checkpoints read: the two
    // allocations a block's line needs, failed one at a time here as well.
    var run: Mixer_run = try mixer_run(allocator, &tiny_derived, fixture_epsilon);
    defer allocator.free(run.memory);
    var block_run: Block_run = try block_run_new(allocator, &tiny_block_derived);
    defer allocator.free(block_run.memory);
    var gate: Ffn_run = try ffn_run(allocator, &tiny_block_config, &tiny_block_derived, 2);
    defer gate.deinit(allocator);
    var residual: [4]f32 = .{ 1, 2, 3, 4 };
    var layer_captured: [4]f32 = @splat(0);
    var diffs: [2]?ops_compare.Diff = try fixture_layer_diffs(
        std.testing.io,
        allocator,
        &reference,
        &run,
        &block_run,
        &gate,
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
        &[_]u32{ 9, 5, 100, 42 },
        2,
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
    block_run: *Block_run,
    ffn: *Ffn_run,
    residual: []f32,
    captured: []f32,
    refused: *Writer,
) ![2]?ops_compare.Diff {
    var ids: [2]u32 = .{ 9, 9 }; // a pair no router of this fixture can answer
    const first: ?ops_compare.Diff = try layer_diff(
        io,
        allocator,
        reference,
        0,
        &closed_layer,
        run,
        block_run,
        ffn,
        &ids,
        residual,
        captured,
        refused,
    );
    const second: ?ops_compare.Diff = try layer_diff(
        io,
        allocator,
        reference,
        1,
        &open_layer,
        run,
        block_run,
        ffn,
        &ids,
        residual,
        captured,
        refused,
    );
    assert(first != null); // the closed mixer's block runs, so its line carries numbers
    assert(second != null); // and so does the open mixer's
    assert(ids[0] == 0 and ids[1] == 1); // both blocks routed the fixture's tie in index order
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
    assert(values.len >= 1); // an empty residual would write a file that compares nothing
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

/// Test helper: the counts of one whole block: the mixer's `tiny_derived` widened to two streams of
/// the same row, a mix bottleneck of one value, and three experts of which the gating keeps two.
const tiny_block_derived: model_weights.Derived = blk: {
    var d: model_weights.Derived = std.mem.zeroes(model_weights.Derived);
    d.n_embd = 2;
    d.conv_columns = 6;
    d.value_dim = 2;
    d.state_size = 2;
    d.time_step_rank = 1;
    d.conv_kernel = 2;
    d.hc = 2;
    d.hc_dim = 4;
    d.hc_lr = 1;
    d.expert_count = 3;
    d.ff_expert = 2;
    d.ff_shared = 2;
    break :blk d;
};

/// Test helper: the config numbers the FFN of the fixture block is priced with.
const tiny_block_config: Config = blk: {
    var c: Config = std.mem.zeroes(Config);
    c.expert_used_count = 2; // the tie over the fixture's router keeps the first two ids
    break :blk c;
};

const tiny_block_shape: model_block.Shape = model_block.shape(&tiny_block_derived);

// The four tables of one fixture mix. `down` weighs every stream element by one, and `up` answers
// minus 1024 per bottleneck value, so each gate saturates to zero and the mix's answer row is
// exactly zero for any residual: `sigmoid` of a large negative argument answers zero, and the gate
// of a mix is `up` times a positive `silu`. `norm` and `inject` hold nothing, which folds to a
// gamma of one and an injection weight of `2 * sigmoid(0)`, one.
const mix_norm_weights: [4]f32 = @splat(1);
const mix_down_weights: [4]f32 = @splat(1);
const mix_up_weights: [4]f32 = @splat(-1024);
const mix_inject_weights: [8]f32 = @splat(0);

const mix_norm_bytes = tensor_bytes(&mix_norm_weights);
const mix_down_bytes = tensor_bytes(&mix_down_weights);
const mix_up_bytes = tensor_bytes(&mix_up_weights);
const mix_inject_bytes = tensor_bytes(&mix_inject_weights);

/// Test helper: one fixture mix at the widths `tiny_block_derived` prices. The caller spells out
/// the four tensor names and hands over this mix's gate and injection tables; the norm and the
/// down table are the ones above.
fn fixture_hc_mix(
    norm: []const u8,
    down: []const u8,
    up: []const u8,
    inject: []const u8,
    up_bytes: []const u8,
    inject_bytes: []const u8,
) model_weights.Hc_mix {
    assert(tiny_block_derived.hc_dim == 4); // the widths the four tensors below are written at
    assert(tiny_block_derived.hc_lr == 1 and tiny_block_derived.hc == 2);
    return .{
        .norm = tensor_of(norm, 4, 1, &mix_norm_bytes),
        .down = tensor_of(down, 4, 1, &mix_down_bytes),
        .up = tensor_of(up, 1, 4, up_bytes),
        .inject = tensor_of(inject, 4, 2, inject_bytes),
    };
}

/// Test helper: the empty tables of the fixture FFN, one per shape its tensors are built at: 48
/// bytes for each expert stack of 3 planes of 2 by 2, 16 for a 2 by 2 projection and 8 for the
/// shared expert's 1-row gate bias. They live at file scope because a bound tensor's `data` views
/// these bytes, and a local array of the function that built the tensor is gone by the time the
/// block steps over it.
const ffn_zero_stack_bytes: [48]u8 = @splat(0);
const ffn_zero_square_bytes: [16]u8 = @splat(0);
const ffn_zero_bias_bytes: [8]u8 = @splat(0);

/// Test helper: the 2-by-2 identity, a projection that answers its input row unchanged.
const identity_values: [4]f32 = .{ 1, 0, 0, 1 };
const identity_bytes: [16]u8 = tensor_bytes(&identity_values);

/// Test helper: a stacked tensor of `planes` experts, `per_expert` rows of `per_expert[0]` values.
fn tensor_stack(
    name: []const u8,
    columns: u64,
    rows: u64,
    planes: u64,
    bytes: []const u8,
) gguf_model.Tensor {
    assert(@as(u64, bytes.len) == columns * rows * planes * 4); // the bytes hold every plane
    return .{
        .info = .{
            .name = name,
            .dimensions = .{ columns, rows, planes, 1 },
            .dimension_count = 3,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// Test helper: the three rows of the fixture router: expert 0 reads the row's first value, expert
/// 1 its second, and expert 2 their sum. Over the row of zeros the saturating fixture mixes leave,
/// every logit ties at zero and the gating keeps the first two ids; over a row of two positive
/// values expert 2 has the largest logit of the three.
const ffn_router_weights: [6]f32 = .{ 1, 0, 0, 1, 1, 1 };
const ffn_router_bytes: [24]u8 = tensor_bytes(&ffn_router_weights);

/// Test helper: the FFN of the fixture block: expert stacks and shared expert that carry nothing,
/// and a router whose three rows read the first value, the second and their sum out of the row the
/// FFN is handed.
fn fixture_ffn() model_weights.Ffn {
    return .{
        .router = tensor_of("blk.0.ffn_gate_inp.weight", 2, 3, &ffn_router_bytes),
        .gate_bias = tensor_of("blk.0.ffn_gate_inp_shexp.weight", 2, 1, &ffn_zero_bias_bytes),
        .gate_exps = tensor_stack("blk.0.ffn_gate_exps.weight", 2, 2, 3, &ffn_zero_stack_bytes),
        .up_exps = tensor_stack("blk.0.ffn_up_exps.weight", 2, 2, 3, &ffn_zero_stack_bytes),
        .down_exps = tensor_stack("blk.0.ffn_down_exps.weight", 2, 2, 3, &ffn_zero_stack_bytes),
        .gate_shexp = tensor_of("blk.0.ffn_gate_shexp.weight", 2, 2, &ffn_zero_square_bytes),
        .up_shexp = tensor_of("blk.0.ffn_up_shexp.weight", 2, 2, &ffn_zero_square_bytes),
        .down_shexp = tensor_of("blk.0.ffn_down_shexp.weight", 2, 2, &ffn_zero_square_bytes),
    };
}

/// Test helper: the FFN of the live fixture block: the shared expert's three 2-by-2 projections are
/// the identity and the routed experts carry nothing, so whatever the FFN mix left reaches the
/// block's second combine.
fn fixture_ffn_live() model_weights.Ffn {
    const ffn: model_weights.Ffn = fixture_ffn();
    return .{
        .router = ffn.router,
        .gate_bias = ffn.gate_bias,
        .gate_exps = ffn.gate_exps,
        .up_exps = ffn.up_exps,
        .down_exps = ffn.down_exps,
        .gate_shexp = tensor_of("blk.0.ffn_gate_shexp.weight", 2, 2, &identity_bytes),
        .up_shexp = tensor_of("blk.0.ffn_up_shexp.weight", 2, 2, &identity_bytes),
        .down_shexp = tensor_of("blk.0.ffn_down_shexp.weight", 2, 2, &identity_bytes),
    };
}

/// Test helper: the whole fixture block, with `mixer` as its mixer. Its two mixes gate to nothing,
/// so the residual reaches the mixer and the FFN as it was handed to the block.
fn fixture_layer(index: u32, mixer: model_weights.Delta_net) model_weights.Layer {
    return .{
        .index = index,
        .kind = .delta_net,
        .hc_attn = fixture_hc_mix(
            "blk.0.hc_attn_norm.weight",
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_up.weight",
            "blk.0.hc_attn_inject.weight",
            &mix_up_bytes,
            &mix_inject_bytes,
        ),
        .hc_ffn = fixture_hc_mix(
            "blk.0.hc_ffn_norm.weight",
            "blk.0.hc_ffn_down.weight",
            "blk.0.hc_ffn_up.weight",
            "blk.0.hc_ffn_inject.weight",
            &mix_up_bytes,
            &mix_inject_bytes,
        ),
        .mixer = .{ .delta_net = mixer },
        .ffn = fixture_ffn(),
        .ple = null,
    };
}

// The same mix tables with an unsaturating up projection: each gate answers the bottleneck value
// itself, so every stage of the mix reaches the row the stage after it reads.
const live_up_weights: [4]f32 = @splat(1);
const live_up_bytes = tensor_bytes(&live_up_weights);

// The two injections of the live block, two rows of four -- one row per stream -- different in the
// two mixes, one the reverse of the other: each combine scales its own stage's answer by
// `2 * sigmoid` of its own injection, so an injection read from the other mix, or never written,
// scales that answer by the other table's weights or by the `2 * sigmoid(0)` of an unwritten one.
const attn_inject_weights: [8]f32 = .{ 1, 2, 3, 4, 4, 3, 2, 1 };
const ffn_inject_weights: [8]f32 = .{ 4, 3, 2, 1, 1, 2, 3, 4 };
const attn_inject_bytes = tensor_bytes(&attn_inject_weights);
const ffn_inject_bytes = tensor_bytes(&ffn_inject_weights);

/// Test helper: the fixture block, live on both mixes and passing its FFN's input through the
/// shared expert, so both mixes and both answers reach the residual.
fn live_layer(mixer: model_weights.Delta_net) model_weights.Layer {
    return .{
        .index = 0,
        .kind = .delta_net,
        .hc_attn = fixture_hc_mix(
            "blk.0.hc_attn_norm.weight",
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_up.weight",
            "blk.0.hc_attn_inject.weight",
            &live_up_bytes,
            &attn_inject_bytes,
        ),
        .hc_ffn = fixture_hc_mix(
            "blk.0.hc_ffn_norm.weight",
            "blk.0.hc_ffn_down.weight",
            "blk.0.hc_ffn_up.weight",
            "blk.0.hc_ffn_inject.weight",
            &live_up_bytes,
            &ffn_inject_bytes,
        ),
        .mixer = .{ .delta_net = mixer },
        .ffn = fixture_ffn_live(),
        .ple = null,
    };
}

const closed_layer: model_weights.Layer = fixture_layer(0, closed_mixer);
const open_layer: model_weights.Layer = fixture_layer(1, open_mixer);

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
        &[_]u32{ 9, 5, 100, 42 },
        2,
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
            "ffn 0 route 9x5 x 2\n" ++
            "ffn 1 route 100x42 x 2\n" ++ // one route line per block, before the block's own line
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
        &[_]u32{ 9, 5, 100, 42 },
        2,
        &given,
        &expected_row,
        &refused,
    );
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"input\",\"max_abs\":0e0,\"rel_l2\":0e0}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":0,\"ids\":[9,5],\"count\":2}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":1,\"ids\":[100,42],\"count\":2}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":0,\"max_abs\":0e0,\"rel_l2\":0e0}\n" ++
            "{\"checkpoint\":\"layer\",\"layer\":1,\"max_abs\":4e0,\"rel_l2\":5e-1}\n" ++
            "{\"checkpoint\":\"logits\",\"missing\":true}\n",
        json_list.items,
    );
}

test "a route line names the block, every id in the gating's order, and their count" {
    // Three ids, so the join between them is pinned at both separators, and the count printed is
    // the length of the list the gating handed over, not a number the caller chose.
    var plain_capture: std.ArrayList(u8) = .empty;
    var plain: Writer = try capture(&plain_capture);
    try print_route(&plain, false, 0, &[_]u32{ 9, 5, 100 });
    var plain_list: std.ArrayList(u8) = Writer.toArrayList(&plain);
    defer plain_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("ffn 0 route 9x5x100 x 3\n", plain_list.items);

    var json_capture: std.ArrayList(u8) = .empty;
    var json: Writer = try capture(&json_capture);
    try print_route(&json, true, 12, &[_]u32{ 9, 5, 100 });
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"ffn\",\"layer\":12,\"ids\":[9,5,100],\"count\":3}\n",
        json_list.items,
    );
}

test "a block whose gating kept no expert prints an empty route and a count of zero" {
    // `validate` refuses `expert_used_count` only above `expert_count`, so a model may keep none,
    // and its line still carries the block and the count.
    var plain_capture: std.ArrayList(u8) = .empty;
    var plain: Writer = try capture(&plain_capture);
    try print_route(&plain, false, 3, &.{});
    var plain_list: std.ArrayList(u8) = Writer.toArrayList(&plain);
    defer plain_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("ffn 3 route  x 0\n", plain_list.items);

    var json_capture: std.ArrayList(u8) = .empty;
    var json: Writer = try capture(&json_capture);
    try print_route(&json, true, 3, &.{});
    var json_list: std.ArrayList(u8) = Writer.toArrayList(&json);
    defer json_list.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(
        "{\"checkpoint\":\"ffn\",\"layer\":3,\"ids\":[],\"count\":0}\n",
        json_list.items,
    );
}

test "a block that mixes nothing and answers nothing leaves every stream as it was" {
    // The two mixes of each fixture block saturate their gates to zero, so the row the mixer and
    // the FFN read is a row of zeros, and both answer zeros: the block adds nothing to any stream.
    // The residual after block 0 is therefore the row it was handed, repeated over its streams,
    // which is exactly what its capture file holds, so the line says nothing. The open mixer reads
    // the same row of zeros and answers zero too, and its capture holds twice that residual: a
    // widest difference of 4, and a difference norm half the capture's own.
    //
    // A step that carried block 0's convolution history or state matrices into block 1, or that
    // wrote one stream from another's row, would leave a residual these two captures do not hold.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 2, 760);
    try write_layer_residual(std.testing.io, &tmp, 0, &[_]f32{ 1, 2, 3, 4 });
    try write_layer_residual(std.testing.io, &tmp, 1, &[_]f32{ 2, 4, 6, 8 });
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
    var block_run: Block_run = try block_run_new(alloc, &tiny_block_derived);
    defer alloc.free(block_run.memory);
    var gate: Ffn_run = try ffn_run(alloc, &tiny_block_config, &tiny_block_derived, 2);
    defer gate.deinit(alloc);
    assert(tiny_block_shape.hc_dim == 4); // the four values of the residual below, two streams of 2

    var residual: [4]f32 = .{ 1, 2, 3, 4 }; // the wide residual the block steps over in place
    var captured: [4]f32 = @splat(0);
    var ids: [2]u32 = .{ 9, 9 }; // a pair no router of this fixture can answer
    var refusal_buffer: [128]u8 = undefined;
    var refused: Writer = .fixed(&refusal_buffer);

    const first: ?ops_compare.Diff = try layer_diff(
        std.testing.io,
        alloc,
        &reference,
        0,
        &closed_layer,
        &run,
        &block_run,
        &gate,
        &ids,
        &residual,
        &captured,
        &refused,
    );
    try std.testing.expectEqual(@as(f64, 0), first.?.max_abs);
    try std.testing.expectEqual(@as(f64, 0), first.?.rel_l2);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &residual);
    try std.testing.expectEqual(@as(u32, 0), ids[0]); // the block's own FFN routed the tie
    try std.testing.expectEqual(@as(u32, 1), ids[1]);

    const second: ?ops_compare.Diff = try layer_diff(
        std.testing.io,
        alloc,
        &reference,
        1,
        &open_layer,
        &run,
        &block_run,
        &gate,
        &ids,
        &residual,
        &captured,
        &refused,
    );
    try std.testing.expectEqual(@as(f64, 4), second.?.max_abs);
    try std.testing.expectEqual(@as(f64, 0.5), second.?.rel_l2);
    try std.testing.expect(refused.end == 0); // every checkpoint file was in the capture
}

test "every stage of a mix reaches the residual the block leaves" {
    // Both mixes of this block are live. Their down tables weigh every value of the normed streams
    // by one, so the bottleneck answers their sum; their up tables weigh the bottleneck by one in
    // every row, so each of the four gate values answers the bottleneck itself; and the two
    // injections hold different tables, one the reverse of the other. So the row the mixer reads is
    // the RMS-normed streams, each weighted by `sigmoid` of its gate value and averaged over the
    // streams; what the mixer answers comes back to every stream scaled by the attention mix's own
    // injection; and the second mix reads that residual and hands the FFN a row whose shared
    // expert's answer the second combine adds back. The capture below holds the four values this
    // build answers for the wide residual 1 2 3 4, and every stage the block runs holds one of them
    // -- the norm's gamma, the bottleneck, its activation, the gate, the gated mean, the injection,
    // the mixer's answer, the second mix, the FFN's answer and both combines. Drop the injection,
    // the second mix or the second combine and the residual stops matching these bits.
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_capture(std.testing.io, &tmp, &[_]f32{ 1, 2, 3, 4 }, 2, 760);
    const left: [4]f32 = .{
        @bitCast(@as(u32, 0x40_15_DA_DC)),
        @bitCast(@as(u32, 0x40_8D_0C_D5)),
        @bitCast(@as(u32, 0x40_8A_D0_1D)),
        @bitCast(@as(u32, 0x40_CC_E8_A4)),
    };
    try write_layer_residual(std.testing.io, &tmp, 0, &left);
    try write_digest_list(std.testing.io, &tmp, &[_][]const u8{
        model_reference.residual_first_name,
        model_reference.token_list_name,
        "l_last-0.bin",
    });

    var dir: std.Io.Dir = try tmp.dir.openDir(std.testing.io, ".", .{});
    defer dir.close(std.testing.io);
    const alloc = std.testing.allocator;
    var reference: model_reference.Reference = try model_reference.open(std.testing.io, alloc, dir);
    defer reference.deinit(alloc);

    var run: Mixer_run = try mixer_run(alloc, &tiny_derived, fixture_epsilon);
    defer alloc.free(run.memory);
    var block_run: Block_run = try block_run_new(alloc, &tiny_block_derived);
    defer alloc.free(block_run.memory);
    var gate: Ffn_run = try ffn_run(alloc, &tiny_block_config, &tiny_block_derived, 2);
    defer gate.deinit(alloc);

    var residual: [4]f32 = .{ 1, 2, 3, 4 };
    var captured: [4]f32 = @splat(0);
    var ids: [2]u32 = .{ 9, 9 };
    var refusal_buffer: [128]u8 = undefined;
    var refused: Writer = .fixed(&refusal_buffer);
    const live: model_weights.Layer = live_layer(open_mixer);

    const diff: ?ops_compare.Diff = try layer_diff(
        std.testing.io,
        alloc,
        &reference,
        0,
        &live,
        &run,
        &block_run,
        &gate,
        &ids,
        &residual,
        &captured,
        &refused,
    );
    // The row the FFN mix handed the gating holds two positive values, the second the larger, so of
    // the fixture router's three rows -- the first value, the second and their sum -- the sum's
    // expert has the largest logit of the three and the second value the next largest.
    try std.testing.expectEqual(@as(u32, 2), ids[0]);
    try std.testing.expectEqual(@as(u32, 1), ids[1]);
    try std.testing.expectEqual(@as(f64, 0), diff.?.max_abs);
    try std.testing.expectEqual(@as(f64, 0), diff.?.rel_l2);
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

/// Test helper: a row of `columns` by `rows` `f32` values, every one `value`.
fn filled_row(
    comptime name: []const u8,
    comptime columns: u64,
    comptime rows: u64,
    value: f32,
) Image_row {
    assert(columns >= 1 and rows >= 1); // a stored dimension holds at least one element
    var values: [columns * rows]f32 = @splat(value);
    return .{
        .name = name,
        .dims = .{ columns, rows, 1, 1 },
        .bytes = &tensor_bytes(&values),
    };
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
/// each a norm, a low-rank down projection, an up projection and an injection. The down projection
/// weighs every stream element by one and the up projection answers minus 1024 per bottleneck
/// value, so each gate of the mix saturates to zero and both mixes answer a row of zeros: the
/// image's blocks add nothing to any stream, and its residual reaches every checkpoint unchanged.
fn image_mix_rows(comptime layer: []const u8) [8]Image_row {
    return .{
        zero_row(image_name(layer, "hc_attn_norm.weight"), 8, 1),
        filled_row(image_name(layer, "hc_attn_down.weight"), 8, 1, 1),
        filled_row(image_name(layer, "hc_attn_up.weight"), 1, 8, -1024),
        zero_row(image_name(layer, "hc_attn_inject.weight"), 8, 4),
        zero_row(image_name(layer, "hc_ffn_norm.weight"), 8, 1),
        filled_row(image_name(layer, "hc_ffn_down.weight"), 8, 1, 1),
        filled_row(image_name(layer, "hc_ffn_up.weight"), 1, 8, -1024),
        zero_row(image_name(layer, "hc_ffn_inject.weight"), 8, 4),
    };
}

/// Test helper: the eight tensors of block `layer`'s mixture-of-experts FFN: the router and its
/// bias, the routed experts' gate, up and down, and the shared expert's three.
fn image_ffn_rows(comptime layer: []const u8, comptime logits: [3]f32) [8]Image_row {
    const router: [6]f32 = .{ logits[0], 0, logits[1], 0, logits[2], 0 }; // 3 rows of 2
    const image_expert_count: u64 = 3; // the `qwen4exp.expert_count` `add_image_metadata` writes
    const image_expert_ff: u64 = 2; // and the `qwen4exp.expert_feed_forward_length` it writes
    assert(router.len == image_expert_count * 2); // one router row of two values per expert
    const gate_stack: Image_row = .{
        .name = image_name(layer, "ffn_gate_exps.weight"),
        .dims = .{ 2, 2, 3, 1 }, // `expert_ff` rows of `n_embd` values, one plane per expert
        .bytes = &image_zeros(12),
    };
    // the stack's own dimensions, against the counts `add_image_metadata` writes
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
    image_mix_rows("0") ++ image_ffn_rows("0", block_zero_logits) ++ image_delta_rows ++
    image_mix_rows("1") ++ image_ffn_rows("1", block_one_logits) ++ image_attention_rows("1");
const image_block_one_row: u64 = image_model_rows.len + image_mix_rows("0").len +
    image_ffn_rows("0", block_zero_logits).len + image_delta_rows.len;

/// The image's router rows, three rows of two per block: the row of expert `e` holds `logits[e]`
/// and a zero, so over a stream whose first value is `v` the three logits are the elements of these
/// rows times `v`. Block 0 routes over the row the token embedding writes and keeps expert 1, then
/// expert 0, the lower of the two that tie at nothing; block 1 routes over what block 0's mixer
/// left in stream 0, and two of its gate rows tie for first, so the gate keeps them in index order.
/// The route lines these produce are pinned by the walk test below.
const block_zero_logits: [3]f32 = .{ 0, 1, 0 }; // logits 0, v, 0: the ids kept are 1 then 0
const block_one_logits: [3]f32 = .{ 1, 0, 1 }; // logits v, 0, v: a tie for first, ids 0 then 2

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
const image_file_bytes_max: u64 = 8132;

/// Test helper: the metadata the image declares: the architecture, the 26 `qwen4exp.*` counts
/// `model/config.zig` reads, and one entry more, which `from_metadata` asserts a file holds. The
/// PLE gate is absent, which is what leaves the model with no PLE block to bind. The counts are
/// the ones the table above holds dimensions for: an embedding of 2 over 4 streams of a low rank
/// of 1, one key head and one value head of one element each, one DeltaNet mixer of 6 channels
/// and 2 taps over a state of 2 by 2, and three experts of two values each, two of them kept.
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
    try builder.add_int("qwen4exp.expert_count", i32, 3);
    try builder.add_int("qwen4exp.expert_used_count", i32, 2);
    try builder.add_int("qwen4exp.expert_feed_forward_length", i32, 2);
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
        // The bytes hold the whole tensor: the expert stacks of the FFN carry a third dimension.
        const elements: u64 = row.dims[0] * row.dims[1] * row.dims[2];
        assert(@as(u64, row.bytes.len) == elements * 4); // f32, so four bytes per element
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
    // layer line per block: block 0 with the numbers of a step the command really took, block 1
    // saying `missing`. Every block's route line comes before all of those. The loop bound is what
    // this test walks to: a bound that reached a third block would bind `blk.2.*`, which the file
    // does not hold, and the call below would answer `MissingTensor`.
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    var captured_dir: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer captured_dir.cleanup();

    // The capture: the wide residual before block 0, and the residual block 0 leaves.
    const streams: u64 = 4; // the model's hyper-connection count, which the image declares
    const row: [2]f32 = .{ 1, 2 }; // `token_embd.weight`'s row 7, the token the capture names
    try write_capture(io, &captured_dir, &row, streams, 7);

    // Block 0's two mixes gate to nothing, so its mixer and its FFN each read a row of zeros and
    // each answer zeros, and its two combines add zeros to every stream: the residual after the
    // block is the residual before it, `row` repeated over the four streams. The line the report
    // prints for that block is therefore the zeros of two equal residuals -- and a block that mixed
    // a stream into its answer, or wrote one stream from another's row, answers something else and
    // stops carrying them.
    var after: [8]f32 = undefined; // 4 streams of 2 values
    var stream: u64 = 0; // units: streams of the residual the step left untouched
    while (stream < streams) : (stream += 1) {
        @memcpy(after[@intCast(stream * 2)..][0..2], &row);
    }
    assert(stream == streams); // postcondition: every stream was written from the row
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
            "ffn 0 route 0x1 x 2\n" ++ // block 0's gate reads its mix's row of zeros: all tie
            "ffn 1 route 0x2 x 2\n" ++ // the two blocks keep different experts, in order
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
    );
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        check_with_allocator,
        .{&paths},
    );
}
