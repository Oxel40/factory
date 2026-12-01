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
const model_forward = @import("../model/forward.zig");
const model_layer = @import("../model/layer.zig");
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

/// Whether a block's route could be compared at all, and how the two sides came out when it could.
const Route_verdict = enum(u2) {
    /// This build ran no FFN for the block, the capture recorded no routing for it, or this
    /// block's gate keeps no expert, so no routing of its own is read.
    missing,
    /// The two id lists are equal, element for element and in the same order.
    match,
    /// The two id lists hold the same experts, written in another order.
    reordered,
    /// The two id lists hold other experts.
    differ,
};

/// One block's route: the ids this build's gating kept, the ids the capture recorded for the same
/// block, and how the two compare. Both lists are empty when no comparison ran.
const Route = struct {
    block: u64,
    ids: []const u32,
    expected: []const u32,
    verdict: Route_verdict,
};

/// One block's route: its ids joined by `x` and followed by their count and the verdict word, and
/// the JSON line's `ids` and `expected` lists with their count and their `verdict`. A block with no
/// comparison of the two answers `missing` and a `verdict` of `null`.
fn print_route(out: *Writer, json: bool, route: Route) !void {
    assert(route.verdict == .missing or route.ids.len == route.expected.len); // a comparison is
    // between two lists of one count
    assert(route.verdict != .missing or route.expected.len == 0); // none ran, so nothing printed
    const kept: u64 = @intCast(route.ids.len); // units: experts this block's gating kept
    if (json) {
        const head = "{{\"checkpoint\":\"{s}\",\"layer\":{d},\"ids\":[";
        try out.print(head, .{ checkpoint_ffn, route.block });
        try print_ids(out, ",", route.ids);
        try out.print("],\"count\":{d},\"expected\":[", .{kept});
        try print_ids(out, ",", route.expected);
        const verdict: []const u8 = switch (route.verdict) {
            .missing => "null", // no comparison ran, so the line says neither way
            .match => "\"match\"",
            .reordered => "\"reordered\"", // the same experts, another order
            .differ => "\"differ\"",
        };
        try out.print("],\"verdict\":{s}}}\n", .{verdict});
        return;
    }
    try out.print("{s} {d} route ", .{ checkpoint_ffn, route.block }); // the ids follow `route`
    try print_ids(out, "x", route.ids);
    const word: []const u8 = switch (route.verdict) {
        .missing => "missing",
        .match => "match",
        .reordered => "reordered",
        .differ => "differ",
    };
    try out.print(" x {d} {s}\n", .{ kept, word }); // count, then the verdict
}

/// The ids of one route in order, joined by `sep`: never before the first or after the last, and
/// nothing at all when the list is empty.
fn print_ids(out: *Writer, comptime sep: []const u8, ids: []const u32) !void {
    for (ids, 0..) |expert, at| {
        if (at != 0) try out.print("{s}", .{sep});
        try out.print("{d}", .{expert});
    }
}

/// The whole report: the input checkpoint compared against the residual the capture holds before
/// block 0, then one route line per block of the model, then one layer line per block, then the
/// logits line. A layer line carries the numbers of what this build's whole layer left in the wide
/// residual, and says `missing` for a block this build runs no mixer over; a route line carries
/// the ids that block's gating kept, the ones the capture recorded, and the word for how the two
/// came out -- `match`, `reordered` or `differ`, or `missing` when either side has no ids. The
/// logits line says `missing`: the output norm, the hyper-connection combine that picks the last
/// stream and the output projection are tasks after this one.
fn write_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    out: *Writer,
    json: bool,
    checkpoints: []const Checkpoint,
    given: []const f32,
    expected: []f32,
    refused: *Writer,
) !void {
    assert(checkpoints.len <= 48); // the capture's record: 48 blocks, one layer line each
    assert(given.len == expected.len); // both sides hold one wide residual, of one width
    try read_residual(io, gpa, reference, model_reference.residual_first_name, expected, refused);
    const input: ops_compare.Diff = try ops_compare.compare(expected, given);
    try print_checkpoint(out, json, checkpoint_input, null, input);

    // One route line per block, before all of the layer lines: the experts that block's gating kept
    // for the row this build's second mix handed it, in the order that gate kept them.
    var routed: u64 = 0; // units: blocks whose route line printed
    for (checkpoints) |checkpoint| {
        try print_route(out, json, checkpoint.route);
        routed += 1;
    }
    assert(routed == checkpoints.len); // Postcondition: one route line for every block of the model

    // Each diff was measured in `check_model`, where the model's weights are bound; a null is a
    // block this build runs no mixer over.
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < checkpoints.len) : (block += 1) {
        const diff: ?ops_compare.Diff = checkpoints[block].diff;
        try print_checkpoint(out, json, checkpoint_layer, block, diff);
    }
    assert(block == checkpoints.len); // Postcondition: the walk ran one line for every block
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

/// What one block's FFN gating needs: the counts `model_ffn.shape` priced from the binder's
/// `Derived` and the config's expert counts, and the views carved from one run of f32 values the
/// caller owns. The run is re-used by every block, as the mixer's is.
const Ffn_run = struct {
    shape: model_ffn.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_ffn.Buffers,
};

/// The run of f32 values one block's FFN gating writes, allocated and carved. `total_elements` is
/// the shape's own sum of the parts, so `from_slice` takes it; the caller frees it.
fn ffn_run(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
) !Ffn_run {
    const shape: model_ffn.Shape = model_ffn.shape(config, derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const run: Ffn_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_ffn.Buffers.from_slice(memory, &shape),
    };
    assert(run.buffers.logits.len == shape.expert_count); // one logit per expert of the model
    assert(run.buffers.out.len == shape.embd); // one answer row, the width the mixer's row has
    return run;
}

/// What one block's whole layer needs: the counts `model_layer.shape` priced from the binder's
/// `Derived`, the views it carves out of one caller-owned run of f32 values, the two blocks the
/// layer runs between its two mixes, and the two id lists of that block's route. The two blocks'
/// runs are the walk's, re-used by every block as the mixer's and the FFN's are, and this run
/// borrows them: they outlive it, and it is freed first.
const Layer_run = struct {
    shape: model_layer.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_layer.Buffers,
    epsilon: f32, // the value the reference graph hands both of a mix's norms
    ids: []u32, // this block's gate kept these: `used` of them per block, in its order
    expected: []u32, // the ones the capture recorded for each block, the same count per block

    fn deinit(self: *Layer_run, gpa: std.mem.Allocator) void {
        assert(self.ids.len == self.expected.len); // the two windows `layer_run` allocated together
        gpa.free(self.memory);
        gpa.free(self.ids);
        gpa.free(self.expected);
    }
};

/// The run of f32 values one whole layer writes, allocated and carved, with the two id lists the
/// walk compares -- `used` of each per block, the count the FFN's own gate keeps, so the report
/// of the last block still reads the ids of the first. The caller frees all three through
/// `Layer_run.deinit`.
fn layer_run(
    gpa: std.mem.Allocator,
    derived: *const model_weights.Derived,
    used: u64,
    blocks: u64,
    epsilon: f32,
) !Layer_run {
    const shape: model_layer.Shape = model_layer.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const slots: u64 = blocks * used; // one id list per block of the model
    const ids: []u32 = try gpa.alloc(u32, @intCast(slots)); // zero wide when none are kept
    errdefer gpa.free(ids);
    const expected: []u32 = try gpa.alloc(u32, @intCast(slots));
    errdefer gpa.free(expected);
    const run: Layer_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_layer.Buffers.from_slice(memory, &shape),
        .epsilon = epsilon,
        .ids = ids,
        .expected = expected,
    };
    assert(run.buffers.mixed.len == derived.n_embd); // one row feeds both of the layer's blocks
    assert(run.buffers.inject.len == shape.streams); // one combine weight per stream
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
/// residuals, the layer's run of f32 scratch with the two id lists of every route, the mixer's run,
/// and the FFN gate's run. They are freed together, in the reverse of the order they were taken.
const Runs = struct {
    residuals: Residuals,
    layer: Layer_run,
    mixer: Mixer_run,
    ffn: Ffn_run,

    /// The two blocks one layer runs between its mixes, pointed at the runs of this struct. The
    /// struct they come from outlives every step the walk takes with them, so the pointers stay the
    /// buffers of the runs that own them.
    fn blocks(self: *Runs) model_layer.Blocks {
        assert(self.layer.shape.hc_dim == self.residuals.width); // the layer steps this residual
        assert(self.ffn.shape.embd == self.mixer.shape.embd); // both blocks read one row of it
        return .{
            .mixer = &self.mixer.buffers,
            .mixer_shape = &self.mixer.shape,
            .ffn = &self.ffn.buffers,
            .ffn_shape = &self.ffn.shape,
        };
    }

    fn deinit(self: *Runs, gpa: std.mem.Allocator) void {
        assert(self.residuals.memory.len == 3 * self.residuals.width); // three views of one run
        self.layer.deinit(gpa);
        gpa.free(self.ffn.memory);
        gpa.free(self.mixer.memory);
        gpa.free(self.residuals.memory);
    }
};

/// The four runs above, each handed over only after its own allocation and its own carve succeed,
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
    const ffn: Ffn_run = try ffn_run(gpa, config, derived);
    errdefer gpa.free(ffn.memory); // and so is the gate's run
    const layer: Layer_run = try layer_run(
        gpa,
        derived,
        ffn.shape.used,
        blocks,
        config.layer_norm_rms_epsilon,
    );
    errdefer layer.deinit(gpa); // and the layer's run with its two id lists
    assert(mixer.shape.embd == row); // the mixer reads one stream of the wide residual
    assert(ffn.shape.embd == row); // the router reads that same stream, the mixer's own row
    assert(layer.shape.hc_dim == residuals.width); // the layer steps over the whole wide residual
    assert(layer.ids.len == blocks * ffn.shape.used); // `used` route ids in each block's list
    return .{ .residuals = residuals, .layer = layer, .mixer = mixer, .ffn = ffn };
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

/// The experts the capture recorded for block `block`, decoded into `expected`, and whether it
/// recorded any: false when its digest list holds no row for that routing file, true when the ids
/// are in `expected`. Every other refusal -- a file of another size, bytes that hash to something
/// else, an id that names no expert -- is written to `refused` and returned.
fn read_route(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    expected: []u32,
    refused: *Writer,
) !bool {
    assert(expected.len > 0); // the window is the count the block's own gate keeps
    var name_buffer: [model_reference.routing_name_bytes_max]u8 = undefined;
    const name: []const u8 = model_reference.Reference.routing_name(&name_buffer, block);
    reference.routing(io, gpa, name, expected) catch |err| {
        if (err == model_reference.Error.MissingChecksum) {
            return false; // this capture records no routing for this block
        }
        refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err }) catch return err;
        // Flushed here, before the error leaves: a refusal line still in the buffer at that point
        // is a line the terminal never sees.
        refused.flush() catch return err;
        return err;
    };
    return true;
}

/// Whether `ids` and `expected` name the same experts in another order. This build's gating keeps
/// an expert at most once, so an id it kept that the capture's list does not hold is an expert the
/// two sides disagree on keeping, not one written in another slot.
fn keeps_same_experts(ids: []const u32, expected: []const u32) bool {
    if (ids.len != expected.len) return false; // a different number of experts kept
    for (ids) |id| {
        if (std.mem.findScalar(u32, expected, id) == null) return false; // kept here, not there
    }
    return true;
}

/// The two checkpoints one block leaves: `diff` compares the wide residual this build's whole layer
/// left with the capture's residual after the block, and is null when the block runs no mixer here;
/// `route` carries the experts that block's gate kept and the ones the capture recorded, with the
/// verdict the two came out under.
const Checkpoint = struct {
    diff: ?ops_compare.Diff,
    route: Route,
};

/// One block's two checkpoints: its whole layer over the wide residual `wide` -- mix, mixer,
/// combine, mix, feed forward, combine -- and that residual compared with the capture's residual
/// after the block; then the experts its second mix's row routed to, compared with the routing the
/// capture recorded for the block. A block this build runs no mixer over answers neither, and its
/// two lines say `missing`.
///
/// The state starts at zero for every block: the capture is one token at position 0, and the graph
/// that captured it built each block's convolution history and state matrices from zeros, so no
/// block here has a predecessor to carry. `wide` comes back with the residual the layer left, every
/// stream of it, which is what the next block's mixes read. `captured` is scratch: it holds the
/// residual read out of the capture, which is `compare`'s first operand, the side `rel_l2`
/// divides by.
fn block_checkpoint(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    layer: *const model_weights.Layer,
    run: *Layer_run,
    blocks: *const model_layer.Blocks,
    wide: []f32,
    captured: []f32,
    refused: *Writer,
) !Checkpoint {
    assert(captured.len == wide.len); // the comparison lines up one element of each operand
    assert(@as(u64, wide.len) == run.shape.hc_dim); // and that is the whole wide row a mix reads
    const used: u64 = blocks.ffn_shape.used; // units: experts one block's gate keeps
    if (!runs_mixer(layer.kind)) {
        return .{
            .diff = null,
            .route = .{ .block = block, .ids = &.{}, .expected = &.{}, .verdict = .missing },
        };
    }
    const ids: []u32 = run.ids[block * used ..][0..used]; // this block's list, at its own offset
    const expected: []u32 = run.expected[block * used ..][0..used];
    assert(ids.ptr == run.ids.ptr + block * used); // block N's ids, where N says they are
    assert(expected.ptr == run.expected.ptr + block * used); // and the capture's beside them

    model_delta_net.zero_state(blocks.mixer);
    try model_layer.step(&run.buffers, &run.shape, layer, blocks, wide, ids, run.epsilon);

    var name_buffer: [model_reference.residual_name_bytes_max]u8 = undefined;
    try read_residual(
        io,
        gpa,
        reference,
        model_reference.Reference.residual_name(&name_buffer, block),
        captured,
        refused,
    );
    const diff: ops_compare.Diff = try ops_compare.compare(captured, wide);

    // A gate that keeps no expert has no ids of its own, and the read below decodes a file of one
    // id per slot it keeps.
    var recorded: bool = false; // the capture's record of the experts this block's gate kept
    if (used != 0) recorded = try read_route(io, gpa, reference, block, expected, refused);
    const verdict: Route_verdict = if (!recorded)
        .missing // the capture holds no routing to compare this gate's ids with
    else if (std.mem.eql(u32, ids, expected))
        .match
    else if (keeps_same_experts(ids, expected))
        .reordered // one order against the other's, over the same experts
    else
        .differ;
    assert(verdict != .match or std.mem.eql(u32, ids, expected)); // `match` claims the order too
    assert(ids.len == expected.len); // two `used`-long windows of two `blocks * used` lists
    assert(used != 0 or verdict == .missing); // a gate keeping nothing compares nothing
    return .{
        .diff = diff,
        .route = .{
            .block = block,
            .ids = ids,
            .expected = if (recorded) expected else &.{},
            .verdict = verdict,
        },
    };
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
/// bytes that hash to something else -- refuses before anything prints. Each block's whole layer
/// runs here, one after the other over the wide residual: the two hyper-connection mixes, the
/// recurrent mixer, the feed-forward network and the two combines that add each block's answer back
/// into every stream. The block's line compares that residual with the capture's, and its route
/// line compares the experts the second mix's row routed to with the ids the capture recorded.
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

    var walk_blocks: model_layer.Blocks = runs.blocks(); // the layer's two blocks, from the runs
    var walk: Walk = try block_diffs(
        io,
        gpa,
        &reference,
        &binder,
        blocks,
        &runs.layer,
        &walk_blocks,
        runs.residuals.residual,
        runs.residuals.captured,
        refused,
    );
    defer walk.checkpoints.deinit(gpa);

    // `write_report` flushes what it prints, and names the capture file it refused:
    // a buffered writer keeps its bytes in the process, and the command's exit does not.
    try write_report(
        io,
        gpa,
        &reference,
        out,
        request.json,
        walk.checkpoints.items,
        runs.residuals.given,
        runs.residuals.captured,
        refused,
    );
}

/// What one walk leaves behind: one entry per block, in the order the blocks stepped, each holding
/// the comparison of what this build's whole layer left in the wide residual with the capture's
/// residual after that block -- null for a block whose mixer runs nowhere here -- and its route.
const Walk = struct {
    checkpoints: std.ArrayList(Checkpoint),
};

/// The walk of the blocks, in order, each over the wide residual the one before it left. Each block
/// routes over the row its own second mix produced, inside its own layer, so the ids the report
/// prints are the ones that gate was given. The checkpoints go to the returned list, in the order
/// the blocks stepped.
fn block_diffs(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    binder: *model_weights.Binder,
    blocks: u64,
    run: *Layer_run,
    layer_blocks: *const model_layer.Blocks,
    wide: []f32,
    captured: []f32,
    refused: *Writer,
) !Walk {
    assert(wide.len == captured.len); // both sides of a layer line are one wide residual
    var walk: Walk = .{ .checkpoints = .empty };
    errdefer walk.checkpoints.deinit(gpa);
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        const layer: model_weights.Layer = try binder.bind_layer(@intCast(block));
        const checkpoint: Checkpoint = try block_checkpoint(
            io,
            gpa,
            reference,
            block,
            &layer,
            run,
            layer_blocks,
            wide,
            captured,
            refused,
        );
        try walk.checkpoints.append(gpa, checkpoint);
    }
    assert(walk.checkpoints.items.len == blocks); // one entry per block, in the order they step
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
            "ffn 0 route 9x5 x 2 match\n" ++ // the first block's ids match the capture's
            "ffn 1 route 100x42 x 2 differ\n" ++ // the second's are not the ones it recorded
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
        &[_]Checkpoint{
            fixture_checkpoint(0, null, &[_]u32{ 9, 5 }, &[_]u32{ 9, 5 }, .match),
            fixture_checkpoint(1, null, &[_]u32{ 100, 42 }, &[_]u32{ 7, 8 }, .differ),
        },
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
            "{\"checkpoint\":\"ffn\",\"layer\":0,\"ids\":[9,5],\"count\":2," ++
            "\"expected\":[9,5],\"verdict\":\"match\"}\n" ++
            "{\"checkpoint\":\"ffn\",\"layer\":1,\"ids\":[100,42],\"count\":2," ++
            "\"expected\":[7,8],\"verdict\":\"differ\"}\n" ++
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
            &[_]Checkpoint{fixture_checkpoint(0, null, &[_]u32{9}, &[_]u32{9}, .match)},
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
        &[_]Checkpoint{fixture_checkpoint(0, null, &[_]u32{9}, &[_]u32{9}, .match)},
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
            &[_]Checkpoint{fixture_checkpoint(0, null, &[_]u32{9}, &[_]u32{9}, .match)},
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
        &given,
        &expected,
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
    var list_buffer: [88 * 7]u8 = undefined; // a row is 69 bytes plus the name; seven rows fit
    assert(names.len <= 7); // the buffer above is priced for seven rows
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
        &given,
        &expected_row,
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

/// Test helper: the offset a tensor starts at when the data section has used `used` bytes: the next
/// multiple of the alignment the file declares. The rule `gguf/tensor_info.zig`'s `data_start`
/// prices a file's data section with. Units: bytes.
fn image_data_start(used: u64) u64 {
    return gguf_tensor_info.data_start(used, gguf_file.alignment_default);
}

/// Test helper: bytes the data section of a tensor table holds: every row placed after the aligned
/// end of the one before it. Units: bytes.
fn image_data_bytes(rows: []const Image_row) u64 {
    @setEvalBranchQuota(20000); // the comptime walk over the widest table's rows
    assert(rows.len > 0); // a table of no tensors places no section at all
    var used: u64 = 0; // units: bytes of the section the walk has placed
    for (rows) |row| used = image_data_start(used) + @as(u64, row.bytes.len);
    assert(used >= @as(u64, rows.len) * 4); // every row of the table weighs at least one value
    return used;
}

/// Test helper: bytes the widest of the two images above holds in its data section. Units: bytes.
const image_data_bytes_max: u64 = @max(
    image_data_bytes(&image_rows),
    image_data_bytes(&image_rows_two_delta),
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
fn add_image_metadata(builder: *gguf_builder.Builder, count: i32, interval: i32, kept: i32) !void {
    try builder.add_string("general.architecture", "qwen4exp");
    try builder.add_string("general.name", "tiny");
    try builder.add_int("qwen4exp.block_count", i32, count);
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
    try builder.add_int("qwen4exp.expert_used_count", i32, kept);
    try builder.add_int("qwen4exp.expert_feed_forward_length", i32, 2);
    try builder.add_int("qwen4exp.expert_shared_feed_forward_length", i32, 1);
    try builder.add_int("qwen4exp.full_attention_interval", i32, interval);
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
fn image_file(
    buffer: []u8,
    rows: []const Image_row,
    count: i32,
    interval: i32,
    kept: i32,
) ![]const u8 {
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(
        buffer,
        rows.len,
        image_metadata_count,
    );
    try add_image_metadata(&builder, count, interval, kept);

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

    try walk_image_capture(io, alloc, &out, &refused, null, 2);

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
    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 1 }, 2);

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

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 0 }, 2);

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

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 0, 2 }, 2);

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

    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 1 }, 2);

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

    try walk_image_capture(io, alloc, &out, &refused, null, 0);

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
        walk_image_capture(io, alloc, &out, &refused, &[_]u32{ std.math.maxInt(u32), 1 }, 2),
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
