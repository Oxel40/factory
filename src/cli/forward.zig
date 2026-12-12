//! `app forward --check DIR`: run the model as far as this build can, and compare what it produced
//! with the reference of `fitness/holistic/m3/README.md`, one line per checkpoint. The command
//! names the reference directory and no model, so `model_path` says which model the report is
//! about -- the same shard `fitness/holistic/m3/capture.sh` ran the reference on. Position 0 only:
//! one token, no state, and the residual before block 0.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const model_config = @import("../model/config.zig");
const model_delta_net = @import("../model/delta_net.zig");
const model_ffn = @import("../model/ffn.zig");
const model_forward = @import("../model/forward.zig");
const model_layer = @import("../model/layer.zig");
const model_ple = @import("../model/ple.zig");
const model_reference = @import("../model/reference.zig");
const model_testing = @import("../model/testing.zig"); // test-only: the tiny mixer's counts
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
const checkpoint_ple: []const u8 = "ple";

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
pub const Route_verdict = enum(u2) {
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
pub fn print_route(out: *Writer, json: bool, route: Route) !void {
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

/// One PLE stage's line: the capture's own name for the file without its extension, and the two
/// numbers when the capture holds that file. `missing` says it does not.
fn print_stage(out: *Writer, json: bool, stage: Stage) !void {
    assert(stage.stage < model_reference.ple_stage_count); // a stage the capture names
    var name_buffer: [model_reference.ple_stage_name_bytes_max]u8 = undefined;
    const file: []const u8 = model_reference.Reference.ple_stage_name(
        &name_buffer,
        stage.block,
        stage.stage,
    );
    const stem: []const u8 = file[0 .. file.len - ".bin".len]; // the name the report prints
    if (json) {
        const head = "{{\"checkpoint\":\"{s}\",\"stage\":\"{s}\",\"block\":{d}";
        try out.print(head, .{ checkpoint_ple, stem, stage.block });
        if (stage.diff) |numbers| {
            const form = ",\"max_abs\":{e},\"rel_l2\":{e}}}\n";
            try out.print(form, .{ numbers.max_abs, numbers.rel_l2 });
        } else {
            try out.print(",\"missing\":true}}\n", .{});
        }
        return;
    }
    try out.print("{s} ", .{stem});
    if (stage.diff) |numbers| {
        try out.print("max_abs {e} rel_l2 {e}\n", .{ numbers.max_abs, numbers.rel_l2 });
    } else {
        try out.writeAll("missing\n"); // no file of the capture, so the numbers have no subject
    }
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
pub fn write_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    out: *Writer,
    json: bool,
    checkpoints: []const Checkpoint,
    stages: []const Stage,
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
    // One line per PLE stage, in the order the graph computes them, for the blocks that inject one.
    for (stages) |stage| try print_stage(out, json, stage);
    try print_checkpoint(out, json, checkpoint_logits, null, null);
    // Printed here, and flushed here: a line still in the buffer when the command exits is lost.
    try out.flush();
}

/// The residual the capture holds under `name`, decoded into `out`.
///
/// The error tag says which check failed; the reader's trace says which file of the capture it
/// failed on. The name goes to the refusal writer, never the report: a broken capture must not mix
/// a half line in with the checkpoint lines.
pub fn read_residual(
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
pub fn runs_mixer(kind: model_config.Layer_kind) bool {
    return kind == .delta_net;
}

/// What one block's step needs: the counts `delta_net.shape` priced from the binder's `Derived`,
/// the views carved out of one caller-owned run of f32 values, and the epsilon the reference graph
/// hands both of the mixer's norms.
pub const Mixer_run = struct {
    shape: model_delta_net.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_delta_net.Buffers,
    epsilon: f32,
};

/// The run of f32 values one block's step writes, allocated and carved. `total_elements` is the
/// shape's own sum of the parts, so `from_slice` takes it; the caller frees `memory`.
pub fn mixer_run(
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

/// What one PLE stage needs: the counts `model_ple.shape` priced from the binder's `Derived` and
/// the config's PLE group, and the views it carves out of one caller-owned run of f32 values. Only
/// a model that declares PLE heads has one, and the walk re-uses it for every block that injects.
pub const Ple_run = struct {
    run: model_ple.Run,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
};

/// The run of f32 values one block's PLE injection writes, allocated and carved. Its two
/// projections multiply the gathered embedding rows, so the head count the config declares prices
/// the run alongside the widths the binder priced.
pub fn ple_run(
    gpa: std.mem.Allocator,
    config: *const Config,
    derived: *const model_weights.Derived,
) !Ple_run {
    const shape: model_ple.Shape = model_ple.shape(derived, config);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    const run: Ple_run = .{
        .run = .{
            .shape = shape,
            .buffers = try model_ple.Buffers.from_slice(memory, &shape),
        },
        .memory = memory,
    };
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
/// the FFN gate's run, and the PLE stage's run for a model that declares PLE heads. They are freed
/// together, in the reverse of the order they were taken.
const Runs = struct {
    residuals: Residuals,
    layer: Layer_run,
    mixer: Mixer_run,
    ffn: Ffn_run,
    ple: ?Ple_run, // null when the config declares no PLE head, which is no stage to step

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
        if (self.ple) |stage| gpa.free(stage.memory); // the stage's run, when the model has one
        self.layer.deinit(gpa);
        gpa.free(self.ffn.memory);
        gpa.free(self.mixer.memory);
        gpa.free(self.residuals.memory);
    }
};

/// The runs above, each handed over only after its own allocation and its own carve succeed, so a
/// failure part-way through frees what came before it and leaves nothing half-owned. None of them
/// is the PLE stage's run: `check_model` takes that one after this returns, and `Runs.deinit`
/// frees it with the rest.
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
    return .{ .residuals = residuals, .layer = layer, .mixer = mixer, .ffn = ffn, .ple = null };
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
pub fn keeps_same_experts(ids: []const u32, expected: []const u32) bool {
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
pub const Checkpoint = struct {
    diff: ?ops_compare.Diff,
    route: Route,
};

/// One PLE stage of one block: the index of its name in `model_reference.ple_stage_names`, and the
/// distance to the capture's file for it. A null distance is a stage the capture holds no file for.
pub const Stage = struct {
    block: u64,
    stage: u64, // units: index into `model_reference.ple_stage_names`
    diff: ?ops_compare.Diff,
};

/// One block's two checkpoints: its whole layer over the wide residual `wide` -- the PLE injection
/// where the block has one, then mix, mixer, combine, mix, feed forward, combine -- and that
/// residual compared with the capture's residual after the block; then the experts its second mix's
/// row routed to, compared with the routing the capture recorded for the block. A block this build
/// runs no mixer over answers neither, and its two lines say `missing`.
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
    ple: ?*model_ple.Run,
    wide: []f32,
    captured: []f32,
    stages: *std.ArrayList(Stage),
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
    try model_layer.step(&run.buffers, &run.shape, layer, blocks, ple, wide, ids, run.epsilon);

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

    // The injection's own stages, one line per file of the capture, measured the same way.
    // `captured` is free here: the residual above read what it came for, and no stage row is
    // wider than the wide residual it held.
    if (ple != null) {
        var distances: [model_reference.ple_stage_count]?ops_compare.Diff = undefined;
        try ple_stage_diffs(io, gpa, reference, block, ple.?, captured, &distances, refused);
        for (distances, 0..) |distance, index| {
            try stages.append(gpa, .{ .block = block, .stage = index, .diff = distance });
        }
        assert(stages.items.len % model_reference.ple_stage_count == 0); // one entry per stage
    }

    const route: Route = try route_checkpoint(io, gpa, reference, block, ids, expected, refused);
    return .{ .diff = diff, .route = route };
}

/// The routing checkpoint of one block: the experts this build's gate kept (`ids`) against the
/// routing the capture recorded for that block (`expected`). A gate that keeps no expert, and a
/// capture whose digest list holds no row for that block's routing file, both answer `missing` with
/// two empty lists, so the report prints no ids for either.
fn route_checkpoint(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    ids: []const u32,
    expected: []u32,
    refused: *Writer,
) !Route {
    // A gate that keeps no expert has no ids of its own, and the read below decodes a file of one
    // id per slot it keeps.
    var recorded: bool = false; // the capture's record of the experts this block's gate kept
    if (ids.len != 0) recorded = try read_route(io, gpa, reference, block, expected, refused);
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
    assert(ids.len != 0 or verdict == .missing); // a gate keeping nothing compares nothing
    return .{
        .block = block,
        .ids = ids,
        .expected = if (recorded) expected else &.{},
        .verdict = verdict,
    };
}

/// Each PLE stage of `run`, measured against the capture's file for that stage of `block`. The
/// capture holds the ten files for the block that injects and none for the others; a stage whose
/// file is absent answers null, which prints as `missing` and counts as no comparison.
fn ple_stage_diffs(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    run: *const model_ple.Run,
    captured: []f32,
    out: []?ops_compare.Diff,
    refused: *Writer,
) !void {
    assert(out.len == model_reference.ple_stage_count); // one distance per name the capture holds
    const b: *const model_ple.Buffers = &run.buffers;
    // The stage's own buffers, in `ple_stage_names` order: the gathered rows, the two projections,
    // the two normalized rows the score reads, the gate, the gated value, the row the convolution
    // reads, its answer, and the wide row the injection hands to the mix.
    const sides: [model_reference.ple_stage_count][]const f32 = .{
        b.emb,
        b.key,
        b.value,
        b.normed_key,
        b.query,
        b.gate,
        b.gated,
        b.normed,
        b.conv,
        b.out,
    };
    var name_buffer: [model_reference.ple_stage_name_bytes_max]u8 = undefined;
    for (sides, 0..) |side, index| {
        assert(captured.len >= side.len); // the walk's scratch holds the widest stage row
        const file: []const u8 = model_reference.Reference.ple_stage_name(
            &name_buffer,
            block,
            index,
        );
        const expected: []f32 = captured[0..side.len]; // exactly the file's own count of values
        reference.residual(io, gpa, file, expected) catch |err| {
            if (err == model_reference.Error.MissingChecksum) {
                out[index] = null; // this capture records no stage of this block
                continue;
            }
            const name: []const u8 = reference.trace.name_of();
            refused.print("forward: {s}: {t}\n", .{ name, err }) catch return err;
            refused.flush() catch return err;
            return err;
        };
        out[index] = try ops_compare.compare(expected, side);
    }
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
/// runs here, one after the other over the wide residual: the PLE injection where the block has
/// one, the two hyper-connection mixes, the recurrent mixer, the feed-forward network and the two
/// combines that add each block's answer back into every stream. The block's line compares that
/// residual with the capture's, and its route line compares the experts the second mix's row routed
/// to with the ids the capture recorded.
pub fn check_model(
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
    defer runs.deinit(gpa); // the PLE stage's run joins this list just below, and leaves with it
    if (derived.ple_dim != 0) runs.ple = try ple_run(gpa, &config, &derived);
    try model_forward.init_wide_residual(bound.token_embd, token, streams, runs.residuals.given);
    @memcpy(runs.residuals.residual, runs.residuals.given); // block 0 reads the input line's row

    // The PLE rows of the one token the capture holds, hashed from that id and gathered into the
    // stage's own buffer for the injecting block; no PLE head means no stage and no gather.
    if (runs.ple) |*stage| try gather_ple(&config, &bound, token, &stage.run.buffers);
    const ple_stage: ?*model_ple.Run = if (runs.ple) |*stage| &stage.run else null;

    var walk_blocks: model_layer.Blocks = runs.blocks(); // the layer's two blocks, from the runs
    var walk: Walk = try block_diffs(
        io,
        gpa,
        &reference,
        &binder,
        blocks,
        &runs.layer,
        &walk_blocks,
        ple_stage,
        runs.residuals.residual,
        runs.residuals.captured,
        refused,
    );
    defer walk.deinit(gpa); // the checkpoint lines and the stage lines the walk recorded

    // `write_report` flushes what it prints, and names the capture file it refused:
    // a buffered writer keeps its bytes in the process, and the command's exit does not.
    try write_report(
        io,
        gpa,
        &reference,
        out,
        request.json,
        walk.checkpoints.items,
        walk.stages.items,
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
    stages: std.ArrayList(Stage), // the PLE stages of the block that injects one

    fn deinit(self: *Walk, gpa: std.mem.Allocator) void {
        self.checkpoints.deinit(gpa);
        self.stages.deinit(gpa);
    }
};

/// The PLE table rows the token's n-gram hashes select, gathered into the stage's buffer: the row
/// list is `llm_graph_input_ple::set_input` of `src/models/qwen4exp.cpp` and the gather is
/// `build_inp_ple` of that file. That fills a whole batch at once; this walk takes one token.
fn gather_ple(
    config: *const model_config.Config,
    bound: *const model_weights.Model,
    token: u64,
    buffers: *model_ple.Buffers,
) !void {
    var rows: [model_config.ple_head_count_max]u32 = undefined; // the cap `validate` bounds by
    const heads: []u32 = rows[0..config.ple.head_count]; // one row per head, and no more
    try model_ple.row_indices(config, token, heads);
    try model_ple.gather(bound.per_layer_token_embd.?, heads, buffers.emb);
}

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
    ple: ?*model_ple.Run,
    wide: []f32,
    captured: []f32,
    refused: *Writer,
) !Walk {
    assert(wide.len == captured.len); // both sides of a layer line are one wide residual
    var walk: Walk = .{ .checkpoints = .empty, .stages = .empty };
    errdefer walk.deinit(gpa);
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        const layer: model_weights.Layer = try binder.bind_layer(@intCast(block));
        // Only a block whose weights carry a PLE mix is handed the stage: the binder binds one
        // exactly where `injects_ple` says the block injects, and `layer.step` refuses a stage at a
        // block that injects nowhere, or a mix with no stage to write it in.
        const block_ple: ?*model_ple.Run = if (layer.ple != null) ple else null;
        const checkpoint: Checkpoint = try block_checkpoint(
            io,
            gpa,
            reference,
            block,
            &layer,
            run,
            layer_blocks,
            block_ple,
            wide,
            captured,
            &walk.stages,
            refused,
        );
        try walk.checkpoints.append(gpa, checkpoint);
    }
    assert(walk.checkpoints.items.len == blocks); // one entry per block, in the order they step
    return walk;
}

/// The norm epsilon the fixture model of the test below declares: the value the reference model
/// records for both of its norms.
const fixture_epsilon: f32 = 1.0e-6;

/// Test helper: `mixer_run` with the allocator its caller hands it, so
/// `std.testing.checkAllAllocationFailures` can fail the run's allocation in turn. The run is
/// freed on every way out, so a leak shows as the checker's leak count.
fn mixer_run_with_allocator(
    allocator: std.mem.Allocator,
    derived: *const model_weights.Derived,
    epsilon: f32,
) !void {
    const run: Mixer_run = try mixer_run(allocator, derived, epsilon);
    assert(run.memory.len > 0); // the shape prices a non-empty run, so there is one to fail
    allocator.free(run.memory);
}

test "every allocation of a mixer run failing is reported, and none of them leaks" {
    // `mixer_run` allocates the run of f32 values once, frees it with `errdefer` on the way out and
    // hands it to the caller otherwise: the checker fails that one allocation in turn, so a
    // swallowed `error.OutOfMemory` answers as a run that was never written and a missing
    // `errdefer` as leaked bytes the checker still holds.
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        mixer_run_with_allocator,
        .{ &model_testing.tiny_mixer, fixture_epsilon },
    );
}
