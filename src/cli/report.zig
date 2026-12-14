//! The checkpoint report of `app forward --check DIR`: one line per checkpoint, in text or as one
//! JSON object per line. A checkpoint is what one step of the walk left behind, compared with
//! the file the capture holds for it; `cli/forward.zig` walks the model and hands what it finds
//! to `write_report`.

const std = @import("std");
const assert = std.debug.assert;

const model_ple = @import("../model/ple.zig");
const model_reference = @import("../model/reference.zig");
const ops_compare = @import("../ops/compare.zig");

const Writer = std.Io.Writer;

/// The six names the report's checkpoint lines start with: `input`, `layer`, `ffn`, `ple`, `node`
/// and `logits`.
const checkpoint_input: []const u8 = "input";
const checkpoint_layer: []const u8 = "layer";
const checkpoint_ffn: []const u8 = "ffn";
const checkpoint_logits: []const u8 = "logits";
const checkpoint_ple: []const u8 = "ple";
const checkpoint_node: []const u8 = "node";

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

/// One node of the capture's index: the file's own name, and the two numbers when this build keeps
/// a buffer of that node's element count to compare, `missing` when it keeps none.
fn print_node(
    out: *Writer,
    json: bool,
    node: *const model_reference.Node,
    diff: ?ops_compare.Diff,
) !void {
    assert(diff == null or diff.?.max_abs >= 0); // a printed distance is never negative
    assert(node.name.len != 0); // an index row names something, or `open` refused the list
    assert(node.elements != 0); // and it counts at least one value
    if (json) {
        const head = "{{\"checkpoint\":\"{s}\",\"node\":\"{s}\",\"elements\":{d}";
        try out.print(head, .{ checkpoint_node, node.name, node.elements });
        if (diff) |numbers| {
            const form = ",\"max_abs\":{e},\"rel_l2\":{e}}}\n";
            try out.print(form, .{ numbers.max_abs, numbers.rel_l2 });
        } else {
            try out.print(",\"missing\":true}}\n", .{});
        }
        return;
    }
    try out.print("{s} {s} ", .{ checkpoint_node, node.name }); // the capture's own file name
    if (diff) |numbers| {
        try out.print("max_abs {e} rel_l2 {e}\n", .{ numbers.max_abs, numbers.rel_l2 });
    } else {
        try out.writeAll("missing\n"); // this build computes no such tensor, so nothing compares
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

/// The logits of the whole pass, measured against the logits the capture holds: the two distances
/// of `ops/compare.zig`, the Kullback-Leibler divergence of the two softmaxes, and the token id
/// each side puts first. `top1` is the product's and `expected_top1` the capture's.
pub const Logits = struct {
    diff: ops_compare.Diff,
    kl: f64, // units: nats, the divergence of the capture's softmax over the product's
    top1: u32, // the vocabulary id of the largest logit this build answered
    expected_top1: u32, // and the one the capture's row answers
};

/// The logits line: the two distances, the divergence, the two top ids and the word for how they
/// came out. A null says the capture holds no logits file, which prints `missing` like any other
/// checkpoint the capture does not record.
fn print_logits(out: *Writer, json: bool, logits: ?Logits) !void {
    if (logits == null) {
        if (json) {
            try out.print("{{\"checkpoint\":\"{s}\",\"missing\":true}}\n", .{checkpoint_logits});
        } else {
            try out.print("{s} missing\n", .{checkpoint_logits});
        }
        return;
    }
    const numbers: Logits = logits.?;
    assert(numbers.kl >= 0); // a divergence is never negative
    assert(numbers.diff.max_abs >= 0); // and neither is a distance
    const agrees: bool = numbers.top1 == numbers.expected_top1; // M3's done-criterion
    if (json) {
        const head = "{{\"checkpoint\":\"{s}\",\"max_abs\":{e},\"rel_l2\":{e},\"kl\":{e}";
        try out.print(head, .{
            checkpoint_logits,
            numbers.diff.max_abs,
            numbers.diff.rel_l2,
            numbers.kl,
        });
        const tail = ",\"top1\":{d},\"reference_top1\":{d},\"verdict\":\"{s}\"}}";
        const verdict: []const u8 = if (agrees) "match" else "differ"; // M3's one-token answer
        try out.print(tail, .{ numbers.top1, numbers.expected_top1, verdict });
        try out.writeAll("\n");
        return;
    }
    const head = "{s} max_abs {e} rel_l2 {e} kl {e} top1 {d} reference_top1 {d} ";
    try out.print(head, .{
        checkpoint_logits,
        numbers.diff.max_abs,
        numbers.diff.rel_l2,
        numbers.kl,
        numbers.top1,
        numbers.expected_top1,
    });
    try out.writeAll(if (agrees) "match\n" else "differ\n");
}

/// The whole report: the input checkpoint compared against the residual the capture holds before
/// block 0, then one route line per block of the model, then one layer line per block, then the
/// logits line. A layer line carries the numbers of what this build's whole layer left in the wide
/// residual, and says `missing` for a block this build runs no mixer over; a route line carries
/// the ids that block's gating kept, the ones the capture recorded, and the word for how the two
/// came out -- `match`, `reordered` or `differ`, or `missing` when either side has no ids. The
/// logits line carries the head's answer against the capture's `result_output.bin`: the two
/// distances, the divergence of the two softmaxes, and the two top token ids with the word for how
/// they came out; it says `missing` when the capture records no logits file.
pub fn write_report(
    io: std.Io,
    gpa: std.mem.Allocator,
    reference: *model_reference.Reference,
    out: *Writer,
    json: bool,
    checkpoints: []const Checkpoint,
    stages: []const Stage,
    nodes: []const model_reference.Node,
    node_diffs: []const ?ops_compare.Diff,
    given: []const f32,
    expected: []f32,
    logits: ?Logits,
    refused: *Writer,
) !void {
    assert(checkpoints.len <= 48); // the capture's record: 48 blocks, one layer line each
    assert(given.len == expected.len); // both sides hold one wide residual, of one width
    assert(node_diffs.len == nodes.len); // one node line per row of the capture's index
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
    // One line per node of `nodes/index.tsv`, in that file's own order: the sequence number the
    // graph computed the tensor at is the front of its name, so the lines come out in that order.
    for (nodes, node_diffs) |node, distance| try print_node(out, json, &node, distance);
    try print_logits(out, json, logits);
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

/// The checkpoint a block answers when this build runs no mixer over it: no distance to the
/// capture, and a route with no ids on either side. Its two lines say `missing`.
pub fn missing_checkpoint(block: u64) Checkpoint {
    return .{
        .diff = null,
        .route = .{ .block = block, .ids = &.{}, .expected = &.{}, .verdict = .missing },
    };
}

/// The routing checkpoint of one block: the experts this build's gate kept (`ids`) against the
/// routing the capture recorded for that block (`expected`). A gate that keeps no expert, and a
/// capture whose digest list holds no row for that block's routing file, both answer `missing` with
/// two empty lists, so the report prints no ids for either.
pub fn route_checkpoint(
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
pub fn ple_stage_diffs(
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
