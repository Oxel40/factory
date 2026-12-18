//! `app forward --check DIR`: run the model as far as this build can, and compare what it produced
//! with the reference of `fitness/holistic/m3/README.md`, one line per checkpoint. The comparison
//! and the printing are `cli/report.zig`; this file is the walk. The command names the reference
//! directory and no model, so `model_path` says which model the report is about -- the same shard
//! `fitness/holistic/m3/capture.sh` ran the reference on. Position 0 only: one token, no state. The
//! walk ends at the output head: the final hyper-connection mix, which is also the output norm, and
//! the projection to one logit per vocabulary row. `app forward` with no `--check` prints that
//! head's top tokens and their logits and compares nothing.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const model_config = @import("../model/config.zig");
const model_delta_net = @import("../model/delta_net.zig");
const model_ffn = @import("../model/ffn.zig");
const model_forward = @import("../model/forward.zig");
const model_image = @import("../model/image_writer.zig"); // test-only: the tiny mixer's counts
const model_layer = @import("../model/layer.zig");
const model_output_head = @import("../model/output_head.zig");
const model_ple = @import("../model/ple.zig");
const model_reference = @import("../model/reference.zig");
const model_weights = @import("../model/weights.zig");
const ops_compare = @import("../ops/compare.zig");
const report = @import("report.zig");

const Config = model_config.Config;
const ModelFiles = gguf_model.ModelFiles;
const Writer = std.Io.Writer;

/// The first shard of the model the reference was captured on. The command line names the reference
/// directory and no model, so this is where the report's model comes from, and it is the path
/// `fitness/holistic/m3/capture.sh` runs the reference on.
pub const model_path: []const u8 = "/home/erik/Documents/gits/Strata/data/models/IQ3_S/" ++
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";

/// The token the capture's `hc_init.bin` is the embedding of, and the token `app forward` prints
/// the head's answer for: the M3 reference's own `tokens.txt` holds this id and no other.
pub const reference_token: u64 = 760;

/// How many logits `app forward` prints: the ranks of the head's largest values. Units: rows.
pub const top_count: u64 = 10;

/// The command's two arguments after its name: the reference directory, and in the last slot the
/// flag that asks for one JSON object per line instead of the text line.
pub const Request = struct {
    reference: []const u8,
    json: bool,
};

/// What `app forward` with no `--check` takes: the same JSON flag and no directory.
pub const Tokens_request = struct {
    json: bool,
};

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
    history: model_ple.History = .{}, // the tokens walked so far, this sequence's own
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

/// What the output head needs: the counts `model/output_head.zig` prices from the binder's
/// `Derived`, the views it carves out of one caller-owned run of f32 values, the logit row the
/// projection writes, the capture's row read beside it, the ranks the command prints, and the
/// scratch for one projection's quantized input row. The caller frees all of it through `deinit`.
const Head_run = struct {
    shape: model_output_head.Shape,
    memory: []f32, // the run `Buffers.from_slice` carved, and the caller's to free
    buffers: model_output_head.Buffers,
    logits: []f32, // one logit per row of the model's output tensor
    expected: []f32, // and the same width read out of the capture, `compare`'s first operand
    ids: []u32, // the vocabulary ids of the `top_count` largest logits, biggest first
    values: []f32, // and those logits
    scratch: []u8, // one input row of the output tensor's own quantized format
    ranks: u64, // how many of the row's logits the command prints: `top_count`, or the row's own
    epsilon: f32, // the value the reference graph hands the head's norm

    fn deinit(self: *Head_run, gpa: std.mem.Allocator) void {
        gpa.free(self.memory);
        gpa.free(self.logits);
        gpa.free(self.expected);
        gpa.free(self.ids);
        gpa.free(self.values);
        gpa.free(self.scratch);
    }
};

/// The run of f32 values one head pass writes, allocated and carved, with the two logit rows of the
/// comparison and the ranks the command prints. `total_elements` is the shape's own sum of the
/// parts, so `from_slice` takes it.
fn head_run(
    gpa: std.mem.Allocator,
    derived: *const model_weights.Derived,
    bound: *const model_weights.Model,
    epsilon: f32,
) !Head_run {
    const shape: model_output_head.Shape = model_output_head.shape(derived);
    const memory: []f32 = try gpa.alloc(f32, @intCast(shape.total_elements));
    errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it
    // One logit per row of the output tensor: its second dimension is the vocabulary the config
    // counts, whether the checkpoint stores `output.weight` or ties it to the embedding.
    const rows: u64 = bound.output.info.dimensions[1];
    assert(rows >= 1); // a model projects at least one logit
    const ranks: u64 = @min(top_count, rows); // the ranks to print, of the row the model has
    const logits: []f32 = try gpa.alloc(f32, @intCast(rows));
    errdefer gpa.free(logits);
    const expected: []f32 = try gpa.alloc(f32, @intCast(rows));
    errdefer gpa.free(expected);
    const ids: []u32 = try gpa.alloc(u32, @intCast(ranks));
    errdefer gpa.free(ids);
    const values: []f32 = try gpa.alloc(f32, @intCast(ranks));
    errdefer gpa.free(values);
    const scratch: []u8 = try gpa.alloc(
        u8,
        @intCast(model_output_head.project_scratch_elements(bound.output) * 4),
    );
    errdefer gpa.free(scratch);
    const run: Head_run = .{
        .shape = shape,
        .memory = memory,
        .buffers = try model_output_head.Buffers.from_slice(memory, &shape),
        .logits = logits,
        .expected = expected,
        .ids = ids,
        .values = values,
        .scratch = scratch,
        .ranks = ranks,
        .epsilon = epsilon,
    };
    // The row the projection reads is the head's one stream, and its width is the number of columns
    // the output tensor's rows are that wide -- the embedding length the config declares.
    assert(run.buffers.mixed.len == bound.output.info.dimensions[0]);
    assert(run.logits.len == rows and run.expected.len == rows);
    return run;
}

/// The head over the wide residual `wide`: the final hyper-connection mix, which is also the output
/// norm, and the projection of the row it leaves to one logit per vocabulary row. `logits` comes
/// back with that row and `ids` and `values` with its `top_count` largest values.
fn head_pass(
    bound: *const model_weights.Model,
    run: *Head_run,
    wide: []f32,
) !void {
    assert(wide.len == run.shape.hc_dim); // the head mixes the whole wide residual, every stream
    try model_output_head.mix(
        &run.buffers,
        &run.shape,
        bound.hc_head_norm,
        bound.hc_head_down,
        bound.hc_head_up,
        wide,
        run.epsilon,
    );
    try model_output_head.project(run.logits, bound.output, run.buffers.mixed, run.scratch);
    model_output_head.top_tokens(run.logits, run.ranks, run.ids, run.values);
}

/// The logits line: the head run over the residual the last block left, and the capture's own
/// `result_output.bin` read beside it. A capture whose digest list names no logits file answers
/// null, which the report prints as `missing` like every other checkpoint it does not record; each
/// other refusal of the read prints the name it stopped at and returns.
fn logits_checkpoint(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    bound: *const model_weights.Model,
    run: *Head_run,
    wide: []f32,
    refused: *Writer,
) !?report.Logits {
    try head_pass(bound, run, wide);
    reference.residual(io, gpa, model_reference.logits_name, run.expected) catch |err| {
        if (err == model_reference.Error.MissingChecksum) return null; // no logits in this capture
        print_refusal(refused, reference, err) catch return err;
        return err;
    };
    const diff: ops_compare.Diff = try ops_compare.compare(run.expected, run.logits);
    const kl: f64 = try ops_compare.softmax_kl(run.expected, run.logits);
    var expected_ids: [1]u32 = undefined; // the capture's top rank, the one `top1` is compared with
    var expected_values: [1]f32 = undefined;
    model_output_head.top_tokens(run.expected, 1, expected_ids[0..], expected_values[0..]);
    return .{
        .diff = diff,
        .kl = kl,
        .top1 = run.ids[0],
        .expected_top1 = expected_ids[0],
    };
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
/// the FFN gate's run, the head's run with its two logit rows, and the PLE stage's run for a model
/// that declares PLE heads. They are freed together, in the reverse of the order they were taken.
const Runs = struct {
    residuals: Residuals,
    layer: Layer_run,
    mixer: Mixer_run,
    ffn: Ffn_run,
    head: Head_run, // the walk ends by mixing and projecting this residual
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
        self.head.deinit(gpa); // the head's run with its two logit rows and its three rank lists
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
    bound: *const model_weights.Model,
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
    var head: Head_run = try head_run(gpa, derived, bound, config.layer_norm_rms_epsilon);
    errdefer head.deinit(gpa); // and the head's run with its two logit rows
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
    assert(head.shape.hc_dim == residuals.width); // and the head mixes that same wide residual
    return .{
        .residuals = residuals,
        .layer = layer,
        .mixer = mixer,
        .ffn = ffn,
        .head = head,
        .ple = null,
    };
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

/// One block's own window of a walk's route-id list: `used` ids per block, laid out end to end in
/// block order. The assert is the stride: block N's window starts N times `used` ids into the list,
/// and not one id per block.
fn route_window(ids: []u32, block: u64, used: u64) []u32 {
    const window: []u32 = ids[block * used ..][0..used];
    assert(window.ptr == ids.ptr + block * used); // units: ids, from the list's first id
    return window;
}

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
    stages: *std.ArrayList(report.Stage),
    nodes: *std.ArrayList(?ops_compare.Diff),
    refused: *Writer,
) !report.Checkpoint {
    assert(captured.len == wide.len); // the comparison lines up one element of each operand
    assert(@as(u64, wide.len) == run.shape.hc_dim); // and that is the whole wide row a mix reads
    const used: u64 = blocks.ffn_shape.used; // units: experts one block's gate keeps
    if (!runs_mixer(layer.kind)) return report.missing_checkpoint(block);
    const ids: []u32 = route_window(run.ids, block, used); // this block's list, at its own offset
    const expected: []u32 = route_window(run.expected, block, used); // the capture's own list

    model_delta_net.zero_state(blocks.mixer);
    try model_layer.step(&run.buffers, &run.shape, layer, blocks, ple, wide, ids, run.epsilon);

    var name_buffer: [model_reference.residual_name_bytes_max]u8 = undefined;
    try report.read_residual(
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
        try report.ple_stage_diffs(io, gpa, reference, block, ple.?, captured, &distances, refused);
        for (distances, 0..) |distance, index| {
            try stages.append(gpa, .{ .block = block, .stage = index, .diff = distance });
        }
        assert(stages.items.len % model_reference.ple_stage_count == 0); // one entry per stage
    }

    // Every node of the capture's index that names this block, against the buffers this step left.
    const views: Views = block_views(run, blocks, ple, wide);
    try record_nodes(io, gpa, reference, block, &views, nodes.items, refused);

    const route = try report.route_checkpoint(io, gpa, reference, block, ids, expected, refused);
    return .{ .diff = diff, .route = route };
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

/// `app forward`: the top-token rows on standard output, over the model `model_path`.
pub fn print_tokens(io: std.Io, gpa: std.mem.Allocator, request: Tokens_request) !void {
    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    try print_tokens_model(io, gpa, request, model_path, &stdout.interface);
}

/// `app forward`: the model's own answer for `reference_token` -- the walk of the blocks, the head
/// over what the last one left, and the `top_count` largest logits of the projection with the
/// vocabulary id of each, biggest first, one row per rank. No capture is opened and nothing is
/// compared: this is the row the logits line of `app forward --check` measures.
pub fn print_tokens_model(
    io: std.Io,
    gpa: std.mem.Allocator,
    request: Tokens_request,
    model: []const u8,
    out: *Writer,
) !void {
    var files: ModelFiles = try gguf_model.open(io, gpa, model);
    defer gguf_model.close(&files, io);
    assert(files.shard_count >= 1); // a model that opened has its first shard in slot 0
    const config: Config = try model_config.from_metadata(&files.files[0]);

    var binder: model_weights.Binder = model_weights.Binder.init(&files, &config);
    const bound: model_weights.Model = try binder.bind_model();
    const row: u64 = @intCast(config.embedding_length);
    const streams: u64 = @intCast(config.hyper_connection_count);
    const blocks: u64 = @intCast(config.block_count);
    const derived: model_weights.Derived = try binder.derived();

    var runs: Runs = try walk_runs(gpa, &config, &derived, &bound, row, streams, blocks);
    defer runs.deinit(gpa); // the PLE stage's run joins this list just below, and leaves with it
    if (derived.ple_dim != 0) runs.ple = try ple_run(gpa, &config, &derived);
    try model_forward.init_wide_residual(
        bound.token_embd,
        reference_token,
        streams,
        runs.residuals.given,
    );
    @memcpy(runs.residuals.residual, runs.residuals.given); // block 0 reads the input line's row
    if (runs.ple) |*stage|
        try gather_ple(&config, &bound, reference_token, &stage.history, &stage.run.buffers);
    const ple_stage: ?*model_ple.Run = if (runs.ple) |*stage| &stage.run else null;

    // The blocks in the order the model declares them, each over the residual the one before it
    // left. A block this build runs no mixer over is stepped nowhere: its two mixes and its mixer
    // are the whole of what is missing from the walk, exactly as the `--check` report says.
    var walk_blocks: model_layer.Blocks = runs.blocks();
    const used: u64 = runs.ffn.shape.used; // experts one block's gate keeps, and one id list each
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        const layer: model_weights.Layer = try binder.bind_layer(@intCast(block));
        if (!runs_mixer(layer.kind)) continue; // no mixer here to step this block with
        const block_ple: ?*model_ple.Run = if (layer.ple != null) ple_stage else null;
        const ids: []u32 = route_window(runs.layer.ids, block, used); // this block's own window
        model_delta_net.zero_state(&runs.mixer.buffers); // the capture is one token at position 0
        try model_layer.step(
            &runs.layer.buffers,
            &runs.layer.shape,
            &layer,
            &walk_blocks,
            block_ple,
            runs.residuals.residual,
            ids,
            runs.layer.epsilon,
        );
    }

    try head_pass(&bound, &runs.head, runs.residuals.residual);
    var rank: u64 = 0; // units: ranks of the head's row, biggest first
    while (rank < runs.head.ranks) : (rank += 1) {
        if (request.json) {
            const row_json = "{{\"rank\":{d},\"token\":{d},\"logit\":{e}}}\n";
            try out.print(row_json, .{ rank, runs.head.ids[rank], runs.head.values[rank] });
        } else {
            const row_text = "token {d} logit {e}\n";
            try out.print(row_text, .{ runs.head.ids[rank], runs.head.values[rank] });
        }
    }
    try out.flush(); // the rows are the command's whole answer, so they leave before the exit does
}

/// The line the command prints for a capture file the reader refused: the name it stopped at and
/// the error tag, flushed -- a process that exits on the error prints nothing still in the buffer.
fn print_refusal(
    refused: *Writer,
    reference: *const model_reference.Reference,
    err: anyerror,
) !void {
    try refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err });
    try refused.flush();
}

/// The command with its model path and its two sinks named, so a test can hand it a capture and a
/// shard of its own. The digest list and the shards it opens are freed on every path out, the
/// refusal paths included; a reference that is not the capture -- a file of the wrong size, or
/// bytes that hash to something else -- refuses before anything prints. Each block's whole layer
/// runs in `block_checkpoint`, one after the other over the wide residual: the PLE injection where
/// the block has one, the two hyper-connection mixes, the recurrent mixer, the feed-forward network
/// and the two combines that add each block's answer back into every stream. The block's line
/// compares that residual with the capture's, and its route line compares the experts the second
/// mix's row routed to with the ids the capture recorded.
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
    // The reference is the caller's, so a refusal below can print the file the reader stopped at:
    // an error tag carries no payload, and `forward: ChecksumMismatch` says nothing to recapture.
    var reference: model_reference.Reference = .{ .dir = dir, .sums = undefined };
    model_reference.open_into(io, gpa, dir, &reference) catch |err| {
        print_refusal(refused, &reference, err) catch return err;
        return err;
    };
    defer reference.deinit(gpa); // the digest list is the one allocation the reader holds
    const token: u64 = reference.first_token(io, gpa) catch |err| {
        print_refusal(refused, &reference, err) catch return err; // the token list, named too
        return err;
    };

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
    var runs: Runs = try walk_runs(gpa, &config, &derived, &bound, row, streams, blocks);
    defer runs.deinit(gpa); // the PLE stage's run joins this list just below, and leaves with it
    if (derived.ple_dim != 0) runs.ple = try ple_run(gpa, &config, &derived);
    try model_forward.init_wide_residual(bound.token_embd, token, streams, runs.residuals.given);
    @memcpy(runs.residuals.residual, runs.residuals.given); // block 0 reads the input line's row

    // The PLE rows of the one token the capture holds, hashed from that id and gathered into the
    // stage's own buffer for the injecting block; no PLE head means no stage and no gather.
    if (runs.ple) |*stage|
        try gather_ple(&config, &bound, token, &stage.history, &stage.run.buffers);
    const ple_stage: ?*model_ple.Run = if (runs.ple) |*stage| &stage.run else null;

    try walk_and_report(
        io,
        gpa,
        &reference,
        &binder,
        &bound,
        blocks,
        &runs,
        ple_stage,
        request.json,
        out,
        refused,
    );
}

/// The walk of the blocks, and the report of what they left: every block stepped in the order the
/// capture names them, each over the wide residual the block before it left, and then one line per
/// checkpoint. The two lists the walk recorded are freed on the way out, the refusal path included.
fn walk_and_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    binder: *model_weights.Binder,
    bound: *const model_weights.Model,
    blocks: u64,
    runs: *Runs,
    ple_stage: ?*model_ple.Run,
    json: bool,
    out: *Writer,
    refused: *Writer,
) !void {
    assert(runs.residuals.residual.len == runs.residuals.captured.len);
    // the two sides of every layer line, one wide residual each
    var walk_blocks: model_layer.Blocks = runs.blocks(); // the layer's two blocks
    var walk: Walk = try block_diffs(
        io,
        gpa,
        reference,
        binder,
        blocks,
        &runs.layer,
        &walk_blocks,
        ple_stage,
        runs.residuals.residual,
        runs.residuals.captured,
        refused,
    );
    defer walk.deinit(gpa); // the checkpoint lines and the stage lines the walk recorded
    assert(@as(u64, walk.checkpoints.items.len) == blocks); // one checkpoint line per block

    // The head over what the last block left: the walk's residual is the wide row the final mix
    // reads, and the capture's logits row is compared with the head's answer.
    const logits: ?report.Logits = try logits_checkpoint(
        io,
        gpa,
        reference,
        bound,
        &runs.head,
        runs.residuals.residual,
        refused,
    );

    // `write_report` flushes what it prints, and names the capture file it refused:
    // a buffered writer keeps its bytes in the process, and the command's exit does not.
    try report.write_report(
        io,
        gpa,
        reference,
        out,
        json,
        walk.checkpoints.items,
        walk.stages.items,
        reference.nodes,
        walk.nodes.items,
        runs.residuals.given,
        runs.residuals.captured,
        logits,
        refused,
    );
}

/// What one walk leaves behind: one entry per block, in the order the blocks stepped, each holding
/// the comparison of what this build's whole layer left in the wide residual with the capture's
/// residual after that block -- null for a block whose mixer runs nowhere here -- and its route.
const Walk = struct {
    checkpoints: std.ArrayList(report.Checkpoint),
    stages: std.ArrayList(report.Stage), // the PLE stages of the block that injects one
    nodes: std.ArrayList(?ops_compare.Diff), // one per row of `nodes/index.tsv`, in that order

    fn deinit(self: *Walk, gpa: std.mem.Allocator) void {
        self.checkpoints.deinit(gpa);
        self.stages.deinit(gpa);
        self.nodes.deinit(gpa);
    }
};

/// The PLE table rows the token's n-gram hashes select, gathered into the stage's buffer: the row
/// list is `llm_graph_input_ple::set_input` of `src/models/qwen4exp.cpp` and the gather is
/// build_inp_ple of that file. That fills a whole batch at once; this walk takes one token. The
/// stage's `history` holds the tokens this walk stepped before `token`, and `row_indices` steps it
/// past `token`: a token is never one of its own predecessors.
fn gather_ple(
    config: *const model_config.Config,
    bound: *const model_weights.Model,
    token: u64,
    history: *model_ple.History,
    buffers: *model_ple.Buffers,
) !void {
    var rows: [model_config.ple_head_count_max]u32 = undefined; // the cap `validate` bounds by
    const heads: []u32 = rows[0..config.ple.head_count]; // one row per head, and no more
    try model_ple.row_indices(config, token, history, heads);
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
    var walk: Walk = .{ .checkpoints = .empty, .stages = .empty, .nodes = .empty };
    errdefer walk.deinit(gpa);
    // One slot per row of the capture's node index, in that order: each starts empty, and the step
    // of the block a row names fills it when this build keeps a buffer for that node.
    for (reference.nodes) |_| try walk.nodes.append(gpa, null);
    assert(walk.nodes.items.len == reference.nodes.len); // one slot per row, and no row skipped
    var block: u64 = 0; // units: blocks of the model, from the first
    while (block < blocks) : (block += 1) {
        const layer: model_weights.Layer = try binder.bind_layer(@intCast(block));
        // Only a block whose weights carry a PLE mix is handed the stage: the binder binds one
        // exactly where `injects_ple` says the block injects, and `layer.step` refuses a stage at a
        // block that injects nowhere, or a mix with no stage to write it in.
        const block_ple: ?*model_ple.Run = if (layer.ple != null) ple else null;
        const checkpoint: report.Checkpoint = try block_checkpoint(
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
            &walk.nodes,
            refused,
        );
        try walk.checkpoints.append(gpa, checkpoint);
    }
    assert(walk.checkpoints.items.len == blocks); // one entry per block, in the order they step
    assert(walk.nodes.items.len == reference.nodes.len); // one node slot per row of the index
    return walk;
}

/// Which buffer of a block's walk answers one node of the capture's index. `node_slot` names it for
/// each stem the capture records; a node of no buffer of this build keeps its empty slot and prints
/// `missing`.
const Slot = enum {
    hc_norm_attn,
    hc_gate_attn,
    hc_mixed_attn,
    hc_inject_attn,
    hc_norm_ffn,
    hc_gate_ffn,
    hc_mixed_ffn,
    hc_inject_ffn,
    hc_combine,
    l_last,
    qkv,
    conv_silu,
    q_conv,
    q_predelta,
    k_conv,
    k_predelta,
    v_predelta,
    alpha,
    decay,
    beta,
    beta_sigmoid,
    new_state,
    attn_output,
    z,
    final_output,
    linear_attn_out,
    moe_logits,
    moe_weights_norm,
    moe_out,
    ffn_gate,
    ffn_up,
    ffn_swiglu,
    ffn_shexp,
    shexp_gate,
    shexp_gate_sigmoid,
    ffn_out,
    ple_gate,
    ple_gated_value,
    ple_conv_out,
};

/// One row of `nodes/index.tsv` read as a name: `NNNN-<stem>-<block>.bin` holds the sequence
/// number the graph numbered the tensor with, the graph's own name for it, and the block it was
/// computed in. The sequence number is what orders the list; the walk needs the other two.
const Node_name = struct {
    stem: []const u8,
    block: u64,
};

/// The stem and the block of a node name, or null when the name carries neither -- a row the walk
/// cannot place in a block prints `missing` and asks for nothing.
fn node_name(name: []const u8) ?Node_name {
    // The name's first dash ends the sequence number, its last begins the block number.
    const first: u64 = std.mem.indexOfScalar(u8, name, '-') orelse return null;
    const last: u64 = std.mem.lastIndexOfScalar(u8, name, '-') orelse return null;
    if (last <= first) return null; // no block number between the two dashes
    const tail: []const u8 = name[last + 1 ..]; // `NN` then the extension the capture writes
    const dot: u64 = std.mem.indexOfScalar(u8, tail, '.') orelse tail.len;
    const block: u64 = std.fmt.parseInt(u64, tail[0..dot], 10) catch return null;
    return .{ .stem = name[first + 1 .. last], .block = block };
}

/// How many times the index names this stem in this block before row `at`: a block's two
/// hyper-connection mixes each leave an `hc_norm`, an `hc_gate`, an `hc_mixed` and an `hc_inject`,
/// and the index lists them in the order the graph computed them, so the first of each is the mix
/// the mixer read and the second the mix the feed-forward network read.
fn node_occurrence(
    reference: *const model_reference.Reference,
    at: u64,
    name: *const Node_name,
) u64 {
    assert(at <= reference.nodes.len); // the row being asked about is a row of the index
    var earlier: u64 = 0; // units: rows above `at` naming the same stem in the same block
    for (reference.nodes[0..at]) |row| {
        const other: Node_name = node_name(row.name) orelse continue;
        if (other.block == name.block and std.mem.eql(u8, other.stem, name.stem)) earlier += 1;
    }
    return earlier;
}

/// The hyper-connection nodes of a block: `occurrence` 0 names the mix its mixer read and 1 the mix
/// its feed-forward network read. `hc_combine` is the wide row after the first combine, and
/// One row of a name-to-slot table: a stem of `nodes/index.tsv` and the `Views` field that holds
/// that tensor. A table scanned in one loop, not a chain of `eql` guards: the stem is data, and the
/// walk asks one question of it.
const Named_slot = struct { stem: []const u8, slot: Slot };

/// The slot of the first table row that names `stem`, and null when no row does -- a stem the index
/// names and this build keeps no buffer for prints `missing`.
fn slot_of(table: []const Named_slot, stem: []const u8) ?Slot {
    for (table) |entry| {
        if (std.mem.eql(u8, entry.stem, stem)) return entry.slot;
    }
    return null;
}

/// The hyper-connection nodes of a block, by which naming of the stem the index's row is: a block
/// names each of the first four stems twice, the first the mix its mixer read and the second the
/// mix its feed-forward network read. `hc_combine` is the wide row after the first combine and
/// `l_last` the row after the second: the capture names that one tensor only once.
const layer_attn_slots: [6]Named_slot = .{
    .{ .stem = "hc_norm", .slot = .hc_norm_attn },
    .{ .stem = "hc_gate", .slot = .hc_gate_attn },
    .{ .stem = "hc_mixed", .slot = .hc_mixed_attn },
    .{ .stem = "hc_inject", .slot = .hc_inject_attn },
    .{ .stem = "hc_combine", .slot = .hc_combine },
    .{ .stem = "l_last", .slot = .l_last },
};

/// The same six stems read at the second naming of each, and the two wide rows, which the capture
/// names once at either occurrence.
const layer_ffn_slots: [6]Named_slot = .{
    .{ .stem = "hc_norm", .slot = .hc_norm_ffn },
    .{ .stem = "hc_gate", .slot = .hc_gate_ffn },
    .{ .stem = "hc_mixed", .slot = .hc_mixed_ffn },
    .{ .stem = "hc_inject", .slot = .hc_inject_ffn },
    .{ .stem = "hc_combine", .slot = .hc_combine },
    .{ .stem = "l_last", .slot = .l_last },
};

/// The nodes of the recurrent mixer. `q_conv`, `k_conv` and `v_conv_predelta` are views of the one
/// convolved row, and `q_conv_predelta` and `k_conv_predelta` the same row after its L2 norm; the
/// graph names `v_conv` and `v_conv_predelta` the same tensor, so the index holds one of them.
const mixer_slots: [16]Named_slot = .{
    .{ .stem = "linear_attn_qkv_mixed", .slot = .qkv },
    .{ .stem = "conv_output_silu", .slot = .conv_silu },
    .{ .stem = "q_conv", .slot = .q_conv },
    .{ .stem = "q_conv_predelta", .slot = .q_predelta },
    .{ .stem = "k_conv", .slot = .k_conv },
    .{ .stem = "k_conv_predelta", .slot = .k_predelta },
    .{ .stem = "v_conv_predelta", .slot = .v_predelta },
    .{ .stem = "alpha", .slot = .alpha },
    .{ .stem = "gate", .slot = .decay },
    .{ .stem = "beta", .slot = .beta },
    .{ .stem = "beta_sigmoid", .slot = .beta_sigmoid },
    .{ .stem = "new_state", .slot = .new_state },
    .{ .stem = "attn_output", .slot = .attn_output },
    .{ .stem = "z", .slot = .z },
    .{ .stem = "final_output", .slot = .final_output },
    .{ .stem = "linear_attn_out", .slot = .linear_attn_out },
};

/// The nodes of the feed-forward network: the rows its gating, its experts and their sum wrote.
const ffn_slots: [10]Named_slot = .{
    .{ .stem = "ffn_moe_logits", .slot = .moe_logits },
    .{ .stem = "ffn_moe_weights_norm", .slot = .moe_weights_norm },
    .{ .stem = "ffn_moe_out", .slot = .moe_out },
    .{ .stem = "ffn_gate", .slot = .ffn_gate },
    .{ .stem = "ffn_up", .slot = .ffn_up },
    .{ .stem = "ffn_swiglu", .slot = .ffn_swiglu },
    .{ .stem = "ffn_shexp", .slot = .ffn_shexp },
    .{ .stem = "shared_expert_gate", .slot = .shexp_gate },
    .{ .stem = "shared_expert_gate_sigmoid", .slot = .shexp_gate_sigmoid },
    .{ .stem = "ffn_out", .slot = .ffn_out },
};

/// The nodes of a block's PLE injection: the three rows of the stage this block read.
const ple_slots: [3]Named_slot = .{
    .{ .stem = "ple_gate", .slot = .ple_gate },
    .{ .stem = "ple_gated_value", .slot = .ple_gated_value },
    .{ .stem = "ple_conv_out", .slot = .ple_conv_out },
};

/// The walk's slot for a node of the index: the hyper-connection table of the naming this row is,
/// then the mixer, the feed-forward network and the PLE.
fn node_slot(stem: []const u8, occurrence: u64) ?Slot {
    const attn: bool = occurrence == 0; // the first of the two mixes this stem was named at
    const layer: []const Named_slot = if (attn) &layer_attn_slots else &layer_ffn_slots;
    return slot_of(layer, stem) orelse slot_of(&mixer_slots, stem) orelse
        slot_of(&ffn_slots, stem) orelse slot_of(&ple_slots, stem);
}

/// The buffers of one block's walk that a node name can point at: one field per `Slot`, so a slot
/// with no field of the same name does not compile. A null keeps no buffer for that name.
const Views = struct {
    hc_norm_attn: ?[]const f32,
    hc_gate_attn: ?[]const f32,
    hc_mixed_attn: ?[]const f32,
    hc_inject_attn: ?[]const f32,
    hc_norm_ffn: ?[]const f32,
    hc_gate_ffn: ?[]const f32,
    hc_mixed_ffn: ?[]const f32,
    hc_inject_ffn: ?[]const f32,
    hc_combine: ?[]const f32,
    l_last: ?[]const f32,
    qkv: ?[]const f32,
    conv_silu: ?[]const f32,
    q_conv: ?[]const f32,
    q_predelta: ?[]const f32,
    k_conv: ?[]const f32,
    k_predelta: ?[]const f32,
    v_predelta: ?[]const f32,
    alpha: ?[]const f32,
    decay: ?[]const f32,
    beta: ?[]const f32,
    beta_sigmoid: ?[]const f32,
    new_state: ?[]const f32,
    attn_output: ?[]const f32,
    z: ?[]const f32,
    final_output: ?[]const f32,
    linear_attn_out: ?[]const f32,
    moe_logits: ?[]const f32,
    moe_weights_norm: ?[]const f32,
    moe_out: ?[]const f32,
    ffn_gate: ?[]const f32,
    ffn_up: ?[]const f32,
    ffn_swiglu: ?[]const f32,
    ffn_shexp: ?[]const f32,
    shexp_gate: ?[]const f32,
    shexp_gate_sigmoid: ?[]const f32,
    ffn_out: ?[]const f32,
    ple_gate: ?[]const f32,
    ple_gated_value: ?[]const f32,
    ple_conv_out: ?[]const f32,
};

/// The buffer of this block's walk behind each slot. The views of the mixer and the feed-forward
/// network are the runs the layer stepped with, and hold this block's answers; the layer's `attn_*`
/// views hold its first mix, which its second mix overwrote in the live views.
fn block_views(
    run: *const Layer_run,
    blocks: *const model_layer.Blocks,
    ple: ?*model_ple.Run,
    wide: []const f32,
) Views {
    const l: *const model_layer.Buffers = &run.buffers;
    const m: *const model_delta_net.Buffers = blocks.mixer;
    const f: *const model_ffn.Buffers = blocks.ffn;
    const ms: *const model_delta_net.Shape = blocks.mixer_shape;
    // The convolved row split the way the reference's mixer build views it: q, then k, then v.
    const two_key_rows: u64 = 2 * ms.key_dim; // units: channels of the q and k rows
    assert(two_key_rows <= m.conv_out.len); // the row holds both key rows and v's after them
    assert(@as(u64, l.attn_combined.len) == @as(u64, wide.len)); // the saved combine, the residual
    assert(l.attn_xn.len == l.attn_gate.len); // the saved norm and gate are one width
    assert(l.attn_inject.len == l.inject.len); // and the saved injection is as wide as the live one
    assert(@as(u64, f.moe_out.len) == @as(u64, f.out.len)); // the saved sum is the whole routed row
    assert(m.conv_out[two_key_rows..].len == ms.value_dim); // and v's row is the mixer's own width
    // A block that injects nothing has no stage, and the three nodes of one print `missing`.
    const stage: ?*model_ple.Buffers = if (ple) |run_ple| &run_ple.buffers else null;
    return .{
        .hc_norm_attn = l.attn_xn,
        .hc_gate_attn = l.attn_gate,
        .hc_mixed_attn = l.attn_mixed,
        .hc_inject_attn = l.attn_inject,
        .hc_norm_ffn = l.xn,
        .hc_gate_ffn = l.gate,
        .hc_mixed_ffn = l.mixed,
        .hc_inject_ffn = l.inject,
        .hc_combine = l.attn_combined,
        .l_last = wide,
        .qkv = m.qkv,
        .conv_silu = m.conv_out,
        .q_conv = m.conv_out[0..ms.key_dim],
        .q_predelta = m.q,
        .k_conv = m.conv_out[ms.key_dim..two_key_rows],
        .k_predelta = m.k,
        .v_predelta = m.conv_out[two_key_rows..],
        .alpha = m.alpha,
        .decay = m.decay,
        .beta = m.beta,
        .beta_sigmoid = m.strength,
        .new_state = m.ssm_state,
        .attn_output = m.attn,
        .z = m.z,
        .final_output = m.normed,
        .linear_attn_out = m.out,
        .moe_logits = f.logits,
        .moe_weights_norm = f.weights,
        .moe_out = f.moe_out,
        .ffn_gate = f.shared_gate_out,
        .ffn_up = f.shared_up,
        .ffn_swiglu = f.shared_act,
        .ffn_shexp = f.down,
        .shexp_gate = f.shared_logit,
        .shexp_gate_sigmoid = f.shared_gate,
        .ffn_out = f.out,
        .ple_gate = if (stage) |buf| buf.gate else null,
        .ple_gated_value = if (stage) |buf| buf.gated else null,
        .ple_conv_out = if (stage) |buf| buf.conv else null,
    };
}

/// The buffer behind one slot: `@field` under the slot's own name, which is how the enum above and
/// the struct above cannot drift apart.
fn view_of(views: *const Views, slot: Slot) ?[]const f32 {
    return switch (slot) {
        inline else => |which| @field(views, @tagName(which)),
    };
}

/// The nodes of the capture's index that name `block`, each compared with this block's buffer and
/// recorded at its row's slot. A node this build keeps no buffer for, and one whose buffer holds
/// another count of values than the file does, keep the empty slot they started with, which prints
/// `missing`. The file's bytes are checked against `nodes/SHA256SUMS` by `node_values`: bytes that
/// hash to something else stop the walk, naming the file, exactly as an edited residual file does.
fn record_nodes(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    block: u64,
    views: *const Views,
    diffs: []?ops_compare.Diff,
    refused: *Writer,
) !void {
    assert(diffs.len == reference.nodes.len); // one slot per row of the capture's index
    for (reference.nodes, 0..) |node, at| {
        const name: Node_name = node_name(node.name) orelse continue; // no block to place it in
        if (name.block != block) continue; // another block's node, recorded on its own step
        const slot: Slot = node_slot(
            name.stem,
            node_occurrence(reference, at, &name),
        ) orelse continue; // this build computes no tensor of that name
        const view: []const f32 = view_of(views, slot) orelse continue; // keeps no buffer for it
        if (view.len != node.elements) continue; // the buffer holds another count than the file
        // The widest node file is wider than the walk's residual scratch, so its own row is
        // allocated here and freed before the next row is read.
        const scratch: []f32 = try gpa.alloc(f32, @intCast(node.elements));
        defer gpa.free(scratch);
        assert(scratch.len == view.len); // the row read is exactly as wide as the buffer
        reference.node_values(io, gpa, &node, scratch) catch |err| {
            refused.print("forward: {s}: {t}\n", .{ reference.trace.name_of(), err }) catch {
                return err;
            };
            // Flushed here, before the error leaves: a refusal line still in the buffer at that
            // point is a line the terminal never sees.
            refused.flush() catch return err;
            return err;
        };
        diffs[at] = try ops_compare.compare(scratch, view);
    }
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
        .{ &model_image.tiny_mixer, fixture_epsilon },
    );
}

test "a node name of the index says its block, and the index's order says which mix named it" {
    // Five names of the shape the capture's index writes, in the order it lists them: block 0's two
    // `hc_norm` rows are the mix its mixer read and the mix its feed-forward network read.
    var rows: [5]model_reference.Node = .{
        .{ .name = "0000-hc_norm-0.bin", .elements = 10240 },
        .{ .name = "0004-linear_attn_qkv_mixed-0.bin", .elements = 10240 },
        .{ .name = "0026-hc_norm-0.bin", .elements = 10240 },
        .{ .name = "0054-ple_conv_out-1.bin", .elements = 2560 },
        .{ .name = "0100-hc_norm-12.bin", .elements = 1 }, // a block number of two digits
    };
    var reference: model_reference.Reference = .{
        .dir = std.Io.Dir.cwd(),
        .sums = &.{},
        .nodes = &rows,
    };
    const first: Node_name = node_name(rows[0].name) orelse return error.UnparsedNodeName;
    const second: Node_name = node_name(rows[1].name) orelse return error.UnparsedNodeName;
    const again: Node_name = node_name(rows[2].name) orelse return error.UnparsedNodeName;
    const other: Node_name = node_name(rows[3].name) orelse return error.UnparsedNodeName;
    assert(std.mem.eql(u8, first.stem, "hc_norm")); // the graph's own name, between the two dashes
    assert(first.block == 0); // the block number, between the last dash and the dot
    assert(second.block == 0 and other.block == 1);
    const two_digit: Node_name = node_name(rows[4].name) orelse return error.UnparsedNodeName;
    assert(two_digit.block == 12); // the digits are read as decimal, not in another radix
    assert(node_occurrence(&reference, 0, &first) == 0); // nothing above the first row
    assert(node_occurrence(&reference, 2, &again) == 1); // the row 0000 named this stem first
    assert(node_occurrence(&reference, 1, &second) == 0); // a stem named once in its block
    assert(node_occurrence(&reference, 3, &other) == 0); // a name of another block counts nothing
    assert(node_occurrence(&reference, rows.len, &again) == 2); // past the list: all rows count
    // A name whose two dashes are the same one places in no block, and so does one whose block
    // number is not a number.
    assert(node_name("0000-hc_norm.bin") == null); // one dash: no block number after it
    assert(node_name("hc_norm-0.bin") == null); // one dash: no sequence number before it
    assert(node_name("0000-hc_norm-x.bin") == null); // a block number that is not a number
}

test "each stem the capture's index names answers with the buffer that holds it" {
    // One row per stem of `nodes/index.tsv` that this build keeps a buffer for, with the number of
    // times that stem was named in its block before the row being asked about.
    const Answer = struct { stem: []const u8, occurrence: u64, slot: ?Slot };
    const answers: [41]Answer = .{
        // The four stems of both mixes answer by which time the index named them; a third naming
        // would be answered as the second, which is where the walk's second mix writes.
        .{ .stem = "hc_norm", .occurrence = 0, .slot = .hc_norm_attn },
        .{ .stem = "hc_norm", .occurrence = 1, .slot = .hc_norm_ffn },
        .{ .stem = "hc_norm", .occurrence = 2, .slot = .hc_norm_ffn },
        .{ .stem = "hc_gate", .occurrence = 0, .slot = .hc_gate_attn },
        .{ .stem = "hc_gate", .occurrence = 1, .slot = .hc_gate_ffn },
        .{ .stem = "hc_mixed", .occurrence = 0, .slot = .hc_mixed_attn },
        .{ .stem = "hc_mixed", .occurrence = 1, .slot = .hc_mixed_ffn },
        .{ .stem = "hc_mixed", .occurrence = 2, .slot = .hc_mixed_ffn },
        .{ .stem = "hc_inject", .occurrence = 0, .slot = .hc_inject_attn },
        .{ .stem = "hc_inject", .occurrence = 1, .slot = .hc_inject_ffn },
        .{ .stem = "hc_combine", .occurrence = 0, .slot = .hc_combine },
        .{ .stem = "l_last", .occurrence = 0, .slot = .l_last },
        .{ .stem = "linear_attn_qkv_mixed", .occurrence = 0, .slot = .qkv },
        .{ .stem = "conv_output_silu", .occurrence = 0, .slot = .conv_silu },
        .{ .stem = "q_conv", .occurrence = 0, .slot = .q_conv },
        .{ .stem = "q_conv_predelta", .occurrence = 0, .slot = .q_predelta },
        .{ .stem = "k_conv", .occurrence = 0, .slot = .k_conv },
        .{ .stem = "k_conv_predelta", .occurrence = 0, .slot = .k_predelta },
        .{ .stem = "v_conv_predelta", .occurrence = 0, .slot = .v_predelta },
        .{ .stem = "alpha", .occurrence = 0, .slot = .alpha },
        .{ .stem = "gate", .occurrence = 0, .slot = .decay },
        .{ .stem = "beta", .occurrence = 0, .slot = .beta },
        .{ .stem = "beta_sigmoid", .occurrence = 0, .slot = .beta_sigmoid },
        .{ .stem = "new_state", .occurrence = 0, .slot = .new_state },
        .{ .stem = "attn_output", .occurrence = 0, .slot = .attn_output },
        .{ .stem = "z", .occurrence = 0, .slot = .z },
        .{ .stem = "final_output", .occurrence = 0, .slot = .final_output },
        .{ .stem = "linear_attn_out", .occurrence = 0, .slot = .linear_attn_out },
        .{ .stem = "ffn_moe_logits", .occurrence = 0, .slot = .moe_logits },
        .{ .stem = "ffn_moe_weights_norm", .occurrence = 0, .slot = .moe_weights_norm },
        .{ .stem = "ffn_moe_out", .occurrence = 0, .slot = .moe_out },
        .{ .stem = "ffn_gate", .occurrence = 0, .slot = .ffn_gate },
        .{ .stem = "ffn_up", .occurrence = 0, .slot = .ffn_up },
        .{ .stem = "ffn_swiglu", .occurrence = 0, .slot = .ffn_swiglu },
        .{ .stem = "ffn_shexp", .occurrence = 0, .slot = .ffn_shexp },
        .{ .stem = "shared_expert_gate", .occurrence = 0, .slot = .shexp_gate },
        .{ .stem = "shared_expert_gate_sigmoid", .occurrence = 0, .slot = .shexp_gate_sigmoid },
        .{ .stem = "ffn_out", .occurrence = 0, .slot = .ffn_out },
        .{ .stem = "ple_gate", .occurrence = 0, .slot = .ple_gate },
        .{ .stem = "ple_gated_value", .occurrence = 0, .slot = .ple_gated_value },
        .{ .stem = "ple_conv_out", .occurrence = 0, .slot = .ple_conv_out },
    };
    for (answers) |answer| {
        const got: ?Slot = node_slot(answer.stem, answer.occurrence);
        if (got != answer.slot) {
            std.debug.print(
                "node {s} named {d} time(s) before this row: answered {any}, want {any}\n",
                .{ answer.stem, answer.occurrence, got, answer.slot },
            );
            return error.UnexpectedNodeSlot;
        }
    }
    // Stems the index names and this build keeps no buffer for: they print `missing` and ask for
    // nothing. A stem named twice is still no buffer at either occurrence.
    for ([_][]const u8{
        "conv_state_at",
        "ffn_moe_weighted",
        "ffn_moe_gate",
        "state_predelta",
        "no_such_stem",
    }) |stem| {
        assert(node_slot(stem, 0) == null);
        assert(node_slot(stem, 1) == null);
    }
}

test "a node is compared with its own block's buffer, not with one that does not match it" {
    // Four rows of a node index of the shape `nodes/index.tsv` writes, and the one node file of
    // `nodes/` that the walk reaches: the first row names this block and a buffer of its own count,
    // and the three behind it each fail a check of that loop -- another block, another count, and a
    // file the digest list does not record.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, model_reference.node_dir_name);

    const file_row: [4]f32 = .{ 1, 2, 3, 4 };
    var file_bytes: [4 * 4]u8 = undefined;
    for (file_row, 0..) |value, at| {
        std.mem.writeInt(u32, file_bytes[@intCast(at * 4)..][0..4], @bitCast(value), .little);
    }
    assert(@as(u64, file_bytes.len) == file_row.len * 4); // a node file holds one f32 per element
    try tmp.dir.writeFile(io, .{ .sub_path = "nodes/0055-hc_norm-1.bin", .data = &file_bytes });

    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&file_bytes, &digest, .{});
    var sums: [512]u8 = undefined;
    const sums_text: []const u8 = std.fmt.bufPrint(
        &sums,
        "{x}  ./{s}\n",
        .{ digest, "0055-hc_norm-1.bin" }, // the list of `nodes/` records the bare name
    ) catch unreachable; // a name of this length and one row fit the buffer above

    var rows: [4]model_reference.Node = .{
        .{ .name = "0055-hc_norm-1.bin", .elements = 4 }, // this block, and a buffer of 4 values
        .{ .name = "0000-hc_norm-0.bin", .elements = 4 }, // another block's node
        .{ .name = "0056-hc_gate-1.bin", .elements = 5 }, // its file holds another count
        .{ .name = "0057-hc_mixed-1.bin", .elements = 4 }, // the digest list holds no row for it
    };
    var reference: model_reference.Reference = .{
        .dir = tmp.dir,
        .sums = &.{},
        .node_sums = sums[0..sums_text.len],
        .nodes = &rows,
    };

    var norm_view: [4]f32 = .{ 1, 2, 3, 5 }; // one value off the file's, so the diff is a number
    var gate_view: [4]f32 = @splat(0);
    var mixed_view: [4]f32 = @splat(0);
    var views: Views = std.mem.zeroes(Views);
    views.hc_norm_attn = &norm_view;
    views.hc_gate_attn = &gate_view;
    views.hc_mixed_attn = &mixed_view;

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 512); // room past the longest refusal
    var refused: Writer = Writer.fromArrayList(&captured);
    var diffs: [4]?ops_compare.Diff = .{ null, null, null, null };
    var stopped: bool = false;
    record_nodes(io, std.testing.allocator, &reference, 1, &views, &diffs, &refused) catch |err| {
        stopped = true; // the row the digest list does not record stops the walk
        if (err != error.MissingChecksum) return error.WrongStopReason;
    };
    if (!stopped) return error.TheWalkDidNotStop;
    var refused_list: std.ArrayList(u8) = Writer.toArrayList(&refused);
    defer refused_list.deinit(std.testing.allocator); // the refusal line the walk printed
    try std.testing.expectEqualStrings(
        "forward: 0057-hc_mixed-1.bin: MissingChecksum\n",
        refused_list.items,
    );
    const compared: ops_compare.Diff = diffs[0] orelse return error.ThisBlocksNodeNotCompared;
    try std.testing.expectEqual(@as(f64, 1), compared.max_abs); // the value the buffer got wrong
    // The file's row {1, 2, 3, 4} is the denominator: squares summing to 30, one element off by 1.
    try std.testing.expectEqual(@as(f64, 1) / @sqrt(@as(f64, 30)), compared.rel_l2);
    if (diffs[1] != null) return error.AnotherBlocksNodeCompared; // its own step records that one
    if (diffs[2] != null) return error.AnotherCountCompared; // that file holds another count
}
