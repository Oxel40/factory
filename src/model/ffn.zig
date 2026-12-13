//! The mixture-of-experts feed-forward network of one token, over the ops of M2.
//!
//! Ported from `build_layer_ffn` of `src/models/qwen4exp.cpp` and the `build_moe_ffn` of
//! `src/llama-graph.cpp` it calls, in the order that graph runs the stages: the router's logits,
//! the gating that keeps `expert_used_count` of `expert_count` experts and divides their weights
//! by their own sum, one expert's gate and up rows, their `swiglu`, that expert's down rows, and
//! its answer added to the running sum scaled by its weight. Then the shared expert -- its own
//! three projections, scaled by the sigmoid of one more router projection -- is added to that sum.
//! `qwen4exp` gives the gating no bias (`exp_probs_b` is null), weights the experts after their
//! FFN and not before it (`weight_before_ffn` is the Llama 4 branch), and softmax gating.
//!
//! Only the selected experts' rows are read: expert `e` owns the `expert_feed_forward_length`
//! gate and up rows the stack holds from row `e * expert_feed_forward_length`, and the `n_embd`
//! down rows from row `e * n_embd`, so the bytes of the experts this token does not visit are
//! never dequantized. The norm and the hyper-connections around this network, which decide which
//! residual stream it reads and writes, belong to the block.

const std = @import("std");
const assert = std.debug.assert;

const model_config = @import("config.zig");
const weights = @import("weights.zig");
const ops_matvec = @import("../ops/matvec.zig");
const ops_route = @import("../ops/router.zig");
const ops_swiglu = @import("../ops/swiglu.zig");
const ops_gates = @import("../ops/delta_net_gates.zig");

const Tensor = @import("../gguf/model_files.zig").Tensor;

/// The counts one FFN run is carved for. Every field is an element count.
pub const Shape = struct {
    embd: u64,
    expert_count: u64,
    used: u64,
    expert_ff: u64,
    shared_ff: u64,
    /// The widest weight row any projection of this FFN reads.
    row_elements: u64,
    /// The length of the buffer `Buffers.from_slice` carves.
    total_elements: u64,
};

/// The FFN's counts from the config and the `Derived` that priced its tensors. `expert_used_count`
/// has no `Derived` field: it is the count of experts kept, not a tensor dimension.
pub fn shape(config: *const model_config.Config, derived: *const weights.Derived) Shape {
    assert(derived.expert_count >= 1); // `validate` refuses a model with no expert to route to
    assert(config.expert_used_count <= derived.expert_count); // `validate`'s `TooManyExperts`
    var s: Shape = .{
        .embd = derived.n_embd,
        .expert_count = derived.expert_count,
        .used = config.expert_used_count,
        .expert_ff = derived.ff_expert,
        .shared_ff = derived.ff_shared,
        // A projection's row is as wide as its input: the token for the gate and router reads, an
        // expert's feed-forward for its down rows, the shared width for the shared down rows.
        .row_elements = @max(@max(derived.n_embd, derived.ff_expert), derived.ff_shared),
        .total_elements = 0,
    };
    for (parts_of(&s)) |part| {
        s.total_elements += part;
        assert(s.total_elements >= part); // the running sum never wrapped
    }
    return s;
}

/// A failed carve: the run does not hold exactly the parts the shape prices.
pub const Error = error{
    NoMemory,
    BufferLengthMismatch,
};

/// The scratch of one FFN run: views into the caller's one buffer, each part as wide as `Shape`
/// prices it, no two views overlapping. `down` holds one expert's `embd` answers, and once the
/// routed sum is complete the shared expert's as well.
pub const Buffers = struct {
    logits: []f32, // one logit per expert, the router projection's answer
    probs: []f32, // `ops.route`'s scratch, spent by the time it returns
    weights: []f32, // one normalized weight per kept expert, in `ids` order
    gate: []f32,
    up: []f32,
    act: []f32, // `swiglu` of the two above, one expert's feed-forward width
    down: []f32, // one expert's `embd` answers, then the shared expert's
    shared_logit: []f32, // the scalar the shared expert's gate comes from
    shared_gate: []f32, // its sigmoid
    shared_gate_out: []f32,
    shared_up: []f32,
    shared_act: []f32,
    input_row: []f32, // scratch for one matvec's quantized input row, four bytes an element
    out: []f32, // the FFN's `embd` answers
    moe_out: []f32, // `out` before the shared expert was added: `ffn_moe_out` of the capture

    /// Carve these buffers out of `memory`, in the order the fields are declared. The result
    /// borrows `memory`, which the caller owns and keeps alive for as long as the views are read.
    pub fn from_slice(memory: []f32, s: *const Shape) Error!Buffers {
        if (memory.len == 0) return Error.NoMemory; // an empty run, before any count is read
        const parts: [part_count]u64 = parts_of(s);
        var total: u64 = 0; // units: f32 elements the parts price
        for (parts) |part| total += part;
        assert(total == s.total_elements); // `shape` and `parts_of` price one layout
        if (@as(u64, memory.len) != total) return Error.BufferLengthMismatch;

        var cursor: Cursor = .{ .memory = memory };
        const b: Buffers = .{
            .logits = cursor.take(s.expert_count),
            .probs = cursor.take(s.expert_count),
            .weights = cursor.take(s.used),
            .gate = cursor.take(s.expert_ff),
            .up = cursor.take(s.expert_ff),
            .act = cursor.take(s.expert_ff),
            .down = cursor.take(s.embd),
            .shared_logit = cursor.take(1),
            .shared_gate = cursor.take(1),
            .shared_gate_out = cursor.take(s.shared_ff),
            .shared_up = cursor.take(s.shared_ff),
            .shared_act = cursor.take(s.shared_ff),
            .input_row = cursor.take(s.row_elements),
            .out = cursor.take(s.embd),
            .moe_out = cursor.take(s.embd),
        };
        assert(cursor.at == @as(u64, memory.len)); // postcondition: the carve used the whole run
        assert(@as(u64, b.moe_out.len) == s.embd); // the saved sum is one value per stream
        const lengths: [4]u64 = .{
            @intCast(b.logits.len),
            @intCast(b.out.len),
            @intCast(b.moe_out.len),
            @intCast(b.input_row.len),
        };
        for (lengths) |len| {
            assert(len > 0); // postcondition: no view came out empty
        }
        return b;
    }
};

/// How many views one carve makes, and the width of each in field order. `shape` and `from_slice`
/// read this in the same order, so `total_elements` is the length of the run they both price.
fn parts_of(s: *const Shape) [part_count]u64 {
    return .{
        s.expert_count, s.expert_count, s.used, // logits, probabilities, kept weights
        s.expert_ff, s.expert_ff, s.expert_ff, // one expert's gate, up, activation
        s.embd, // one expert's answer, and the shared expert's
        1, 1, // the shared gate's logit and its sigmoid
        s.shared_ff, s.shared_ff, s.shared_ff, // the shared expert's gate, up, activation
        s.row_elements, // one matvec's quantized input row
        s.embd, // the FFN's answer
        s.embd, // the routed sum before the shared expert was added
    };
}

const part_count: u64 = 15;

/// The cursor `from_slice` hands the run out with; the pattern of `delta_net.zig`.
const Cursor = struct {
    memory: []f32,
    at: u64 = 0, // units: f32 elements handed out so far

    fn take(self: *Cursor, count: u64) []f32 {
        const view: []f32 = self.memory[self.at .. self.at + count];
        self.at += count;
        return view;
    }
};

/// Which experts this token goes to, and the weight each is summed with: the router's logits, then
/// the gating of `ops.route`. `ids` and `b.weights` come back filled in the same order, and
/// `b.probs` comes back spent.
pub fn route(
    b: *Buffers,
    s: *const Shape,
    ffn: *const weights.Ffn,
    input: []const f32,
    ids: []u32,
) !void {
    assert(@as(u64, ids.len) == s.used); // the ids name exactly the experts the gating keeps
    assert(@as(u64, b.weights.len) == s.used); // and the weights view was carved for the same run
    assert(@as(u64, input.len) == s.embd); // one input value per column of the router's rows
    try project(b.logits, ffn.router, 0, input, b.input_row);
    ops_route.route(ids, b.weights, b.logits, b.probs);
}

/// One token through the FFN. The gating above, then every kept expert's rows through the three
/// projections, its answer summed in the order `build_moe_ffn` adds them -- the first expert
/// weighted into an empty sum, each later one added to it -- and finally the shared expert scaled
/// by its gate and added. `out` answers `embd` values; nothing else of the caller's is written.
pub fn step(
    b: *Buffers,
    s: *const Shape,
    ffn: *const weights.Ffn,
    input: []const f32,
    ids: []u32,
) !void {
    try route(b, s, ffn, input, ids);
    var summed_experts: u64 = 0; // units: experts whose answer reached the sum
    if (s.used == 0) {
        // No expert is kept, so no expert answers to weight into the sum: what follows adds the
        // shared expert to a sum of zeros.
        @memset(b.out, 0);
    } else {
        try one_expert(b, s, ffn, ids[0], input);
        for (b.out, b.down) |*sum, answer| sum.* = b.weights[0] * answer;
        summed_experts += 1;
        for (1..s.used) |slot| {
            try one_expert(b, s, ffn, ids[slot], input);
            for (b.out, b.down) |*sum, answer| sum.* += b.weights[slot] * answer;
            summed_experts += 1;
        }
    }
    assert(summed_experts == s.used); // every kept expert, and no other, reached the sum
    assert(@as(u64, b.moe_out.len) == @as(u64, b.out.len)); // the saved row is the whole sum
    @memcpy(b.moe_out, b.out); // the sum the routed experts left, before the shared one is added
    try shared_expert(b, s, ffn, input);
    for (b.out, b.down) |*sum, answer| sum.* += b.shared_gate[0] * answer;
    assert(@as(u64, b.out.len) == s.embd); // postcondition: the answer is one value per stream
}

/// One expert's FFN: its gate and up rows, their `swiglu`, and its down rows. The answers land in
/// `down`, which the caller sums. `expert` is the expert's own number and not the slot it was
/// picked in: the stacks hold `expert_ff` gate and up rows and `embd` down rows per expert, in
/// expert order, so a picked expert is read at its own offset and nowhere else.
fn one_expert(
    b: *Buffers,
    s: *const Shape,
    ffn: *const weights.Ffn,
    expert: u64,
    input: []const f32,
) !void {
    assert(expert < s.expert_count); // an id above the stack's count reads past its last row
    const gate_rows_first: u64 = expert * s.expert_ff;
    const down_rows_first: u64 = expert * s.embd;
    try project(b.gate, ffn.gate_exps, gate_rows_first, input, b.input_row);
    try project(b.up, ffn.up_exps, gate_rows_first, input, b.input_row);
    ops_swiglu.swiglu(b.act, b.gate, b.up);
    try project(b.down, ffn.down_exps, down_rows_first, b.act, b.input_row);
    assert(@as(u64, b.act.len) == s.expert_ff); // the activation is as wide as the expert's rows
}

/// The shared expert of `build_layer_ffn`: one projection gives the scalar its output is scaled by
/// -- `ggml_mul_mat` of `ffn_gate_inp_shexp.weight` over `ggml_sigmoid` -- and four more give the
/// expert itself. Its answer lands in `down`, its gate in `shared_gate`.
fn shared_expert(b: *Buffers, s: *const Shape, ffn: *const weights.Ffn, input: []const f32) !void {
    try project(b.shared_logit, ffn.gate_bias, 0, input, b.input_row);
    ops_gates.beta_gate(b.shared_gate, b.shared_logit);
    try project(b.shared_gate_out, ffn.gate_shexp, 0, input, b.input_row);
    try project(b.shared_up, ffn.up_shexp, 0, input, b.input_row);
    ops_swiglu.swiglu(b.shared_act, b.shared_gate_out, b.shared_up);
    try project(b.down, ffn.down_shexp, 0, b.shared_act, b.input_row);
    assert(@as(u64, b.shared_act.len) == s.shared_ff); // as wide as the shared expert's rows
    assert(@as(u64, b.shared_gate.len) == 1); // one gate scales the whole shared answer
}

/// One projection of the FFN: the `out.len` rows of `tensor` from `first_row`, each the dot of one
/// row with `x`. Every projection this file runs answers as many rows as its tensor's second
/// dimension, which is the relation the asserts here name. `row` is the scratch `matvec` quantizes
/// `x` into: one row of the input, at least four bytes an element.
fn project(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, row: []f32) !void {
    assert(tensor.info.dimensions[0] == @as(u64, x.len)); // precondition: one input per row element
    assert(@as(u64, row.len) >= tensor.info.dimensions[0]); // precondition: the scratch holds a row
    try ops_matvec.matvec(out, tensor, first_row, x, std.mem.sliceAsBytes(row));
    assert(tensor.info.dimensions[1] == @as(u64, out.len)); // the projection answered every row
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A value no projection answers, so a slot the code left alone cannot match by luck.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// The small model every test below runs: 2 embedding values, 4 experts, 3 elements in one
/// expert's feed-forward, 2 in the shared one. The four `used` counts share these tensors.
const small: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 2;
    d.expert_count = 4;
    d.ff_expert = 3;
    d.ff_shared = 2;
    break :blk d;
};

/// Test helper: a config that keeps `used` of the four experts.
fn config_used(comptime used: u32) model_config.Config {
    var c = std.mem.zeroes(model_config.Config);
    c.expert_count = 4;
    c.expert_used_count = used;
    c.expert_feed_forward_length = 3;
    c.expert_shared_feed_forward_length = 2;
    assert(used <= c.expert_count); // `validate`'s `TooManyExperts` side stays out of the fixtures
    return c;
}

const keep_three: model_config.Config = config_used(3);
const keep_two: model_config.Config = config_used(2);
const keep_four: model_config.Config = config_used(4);
const keep_zero: model_config.Config = config_used(0);

const three: Shape = shape(&keep_three, &small);
const two: Shape = shape(&keep_two, &small);
const four: Shape = shape(&keep_four, &small);
const zero: Shape = shape(&keep_zero, &small);

/// Test helper: the little-endian f32 bytes of `values`, the `data` of an f32 tensor.
fn tensor_bytes(comptime values: []const f32) [values.len * 4]u8 {
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |value, at| {
        std.mem.writeInt(u32, bytes[at * 4 ..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

/// Test helper: the router tensor of `logits`, one row per expert, each row selecting that
/// expert's logit out of the token `1, 2` written below.
fn router_bytes(comptime logits: [4]f32) [8 * 4]u8 {
    return tensor_bytes(&[8]f32{ logits[0], 0, logits[1], 0, logits[2], 0, logits[3], 0 });
}

/// Test helper: the gate stack of the four experts, every gate row of expert `e` answering
/// `expert_gate[e]` when projected from the token `1, 2`. Every one of those values is at least
/// 104, and `swiglu` answers its gate exactly there, so expert `e`'s activation is
/// `expert_gate[e]` and its answer at element 0 is that value too.
fn gate_stack_bytes(comptime expert_gate: [4]f32) [24 * 4]u8 {
    const values: [24]f32 = comptime blk: { // 12 rows of 2, expert `e` at rows 3e through 3e+2
        var stack: [24]f32 = undefined;
        for (0..4) |expert| {
            for (0..3) |row| {
                stack[(expert * 3 + row) * 2] = expert_gate[expert];
                stack[(expert * 3 + row) * 2 + 1] = 0;
            }
        }
        break :blk stack;
    };
    assert(values.len == small.expert_count * small.ff_expert * 2); // one row per expert element
    return tensor_bytes(&values);
}

/// Test helper: the one row of `ffn_gate_inp_shexp.weight`, projected to the shared gate's logit.
fn bias_bytes(comptime row: [2]f32) [2 * 4]u8 {
    return tensor_bytes(&row);
}

/// Test helper: a `Tensor` of `dims` with f32 values over `bytes`, which the caller keeps alive.
fn tensor_of(
    name: []const u8,
    comptime dims: [4]u64,
    comptime depth: u8,
    bytes: []const u8,
) Tensor {
    var elements: u64 = 1;
    for (dims) |dimension| elements *= dimension;
    assert(@as(u64, bytes.len) == elements * 4); // the bytes hold the whole tensor
    return .{
        .info = .{
            .name = name,
            .dimensions = dims,
            .dimension_count = depth,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// The five tables every test shares: the up rows answer 1 at element 0 and 0 at element 1 of any
/// projection, the down rows pass the activation through to output element 0 and answer 0 at
/// element 1, and the shared expert answers 104 at element 0 and 0 at element 1.
const Fixture = struct {
    router: [8 * 4]u8 = undefined,
    gate_bias: [2 * 4]u8 = undefined,
    gate_exps: [24 * 4]u8 = undefined,
    up_exps: [24 * 4]u8 = tensor_bytes(&up_rows),
    down_exps: [24 * 4]u8 = tensor_bytes(&down_rows),
    gate_shexp: [4 * 4]u8 = tensor_bytes(&shared_gate_rows),
    up_shexp: [4 * 4]u8 = tensor_bytes(&shared_up_rows),
    down_shexp: [4 * 4]u8 = tensor_bytes(&shared_down_rows),

    /// The eight tensors `bind_ffn` binds, over the tables above and the three the test names.
    fn ffn(
        self: *Fixture,
        comptime logits: [4]f32,
        comptime expert_gate: [4]f32,
        comptime gate_bias_row: [2]f32,
    ) weights.Ffn {
        self.router = router_bytes(logits);
        self.gate_exps = gate_stack_bytes(expert_gate);
        self.gate_bias = bias_bytes(gate_bias_row);
        const bound: weights.Ffn = .{
            .router = tensor_of("ffn_gate_inp.weight", .{ 2, 4, 1, 1 }, 2, &self.router),
            .gate_bias = tensor_of(
                "ffn_gate_inp_shexp.weight",
                .{ 2, 1, 1, 1 },
                2,
                &self.gate_bias,
            ),
            .gate_exps = tensor_of("ffn_gate_exps.weight", .{ 2, 3, 4, 1 }, 3, &self.gate_exps),
            .up_exps = tensor_of("ffn_up_exps.weight", .{ 2, 3, 4, 1 }, 3, &self.up_exps),
            .down_exps = tensor_of("ffn_down_exps.weight", .{ 3, 2, 4, 1 }, 3, &self.down_exps),
            .gate_shexp = tensor_of("ffn_gate_shexp.weight", .{ 2, 2, 1, 1 }, 2, &self.gate_shexp),
            .up_shexp = tensor_of("ffn_up_shexp.weight", .{ 2, 2, 1, 1 }, 2, &self.up_shexp),
            .down_shexp = tensor_of("ffn_down_shexp.weight", .{ 2, 2, 1, 1 }, 2, &self.down_shexp),
        };
        // The tables are the run `small` prices: one router row per expert, and a stack of
        // `ff_expert` rows for each of the `expert_count` experts.
        assert(bound.router.info.dimensions[1] == small.expert_count);
        assert(bound.gate_exps.info.dimensions[2] == small.expert_count);
        assert(bound.down_exps.info.dimensions[0] == small.ff_expert);
        return bound;
    }
};

const up_rows = [_]f32{
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
};
/// Expert `e` owns down rows `2e` and `2e+1` of 3 elements each: the first passes the activation's
/// element 0 to output element 0, the second answers 0 at output element 1.
const down_rows = [_]f32{
    1, 0, 0, 0, 0, 0, // expert 0
    1, 0, 0, 0, 0, 0, // expert 1
    1, 0, 0, 0, 0, 0, // expert 2
    1, 0, 0, 0, 0, 0, // expert 3
};
/// The shared expert's gate rows: projected from `1, 2`, element 0 answers 104 and element 1 108,
/// both above the point where `silu` answers its gate exactly.
const shared_gate_rows = [_]f32{ 104, 0, 108, 0 };
const shared_up_rows = [_]f32{ 1, 0, 1, 0 };
const shared_down_rows = [_]f32{ 1, 0, 0, 0 };

/// The one token every test below feeds the FFN.
const token: [2]f32 = .{ 1, 2 };

/// Test helper: the gate row that opens the shared gate to exactly 1, and the one that closes it
/// to exactly 0. Projected from `token`, they answer the logits named beside them.
const gate_open: [2]f32 = .{ 1000, 0 }; // logit 1000
const gate_closed: [2]f32 = .{ -1000, 0 }; // logit -1000
const gate_half: [2]f32 = .{ 0, 0 }; // logit 0

comptime {
    // The counts the fixtures above are written against, and the run each `used` prices.
    assert(three.embd == 2 and three.expert_count == 4 and three.used == 3);
    assert(three.expert_ff == 3 and three.shared_ff == 2);
    assert(three.row_elements == 3); // the widest row read: an expert's down rows, 3 wide
    assert(three.total_elements == 37);
    assert(two.total_elements == 36 and four.total_elements == 38 and zero.total_elements == 34);
    // The offsets `one_expert` prices, for the stacks of the tables above.
    assert(3 * three.expert_ff == 9); // expert 3, the last, starts at gate row 9 of 12
    assert(3 * three.embd == 6); // and at down row 6 of 8
}

test "the counts of the small model come from the config and the derived widths" {
    // `used` is the config's count and nothing else prices it: the run a model keeps 4 experts of
    // 512 in is 4 elements longer than the one that keeps none.
    try std.testing.expectEqual(@as(u64, 512), shape(&real_config, &real_derived).expert_count);
    try std.testing.expectEqual(@as(u64, 10), shape(&real_config, &real_derived).used);
    try std.testing.expectEqual(@as(u64, 4), shape(&keep_four, &small).used);
    try std.testing.expectEqual(@as(u64, 0), shape(&keep_zero, &small).used);
    try std.testing.expectEqual(@as(u64, 3), shape(&keep_three, &small).row_elements);
    // The model the CLI runs: 512 experts of 640 elements, and a run of the whole set of views.
    const real = shape(&real_config, &real_derived);
    try std.testing.expectEqual(@as(u64, 640), real.expert_ff);
    // The widest row read is a gate row: as wide as the token it is projected from.
    try std.testing.expectEqual(@as(u64, 2560), real.row_elements);
    try std.testing.expectEqual(@as(u64, 15_116), real.total_elements);
}

const real_config: model_config.Config = blk: {
    var c = std.mem.zeroes(model_config.Config);
    c.expert_count = 512;
    c.expert_used_count = 10;
    c.expert_feed_forward_length = 640;
    c.expert_shared_feed_forward_length = 640;
    c.embedding_length = 2560;
    break :blk c;
};

const real_derived: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 2560;
    d.expert_count = 512;
    d.ff_expert = 640;
    d.ff_shared = 640;
    break :blk d;
};

test "the experts a token routes to, and the weights that scale them" {
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 1, 4, 3, 7 }, .{ 104, 208, 312, 416 }, gate_half);
    var memory: [three.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &three);
    var ids: [three.used]u32 = undefined;

    try route(&b, &three, &ffn, &token, &ids);
    // The ids name experts, not slots: 7, 4 and 3 are the three largest of 1, 4, 3, 7.
    try std.testing.expectEqualSlices(u32, &[_]u32{ 3, 1, 2 }, &ids);
    try std.testing.expect(b.weights[0] > b.weights[1]); // descending, as the argsort puts them
    try std.testing.expect(b.weights[1] > b.weights[2]);
    try std.testing.expect(b.weights[2] > 0.0); // and every kept expert has a weight of its own
    // `route` spends the slot each pick came from, which is how it never picks one expert twice.
    try std.testing.expectEqual(-std.math.inf(f32), b.probs[3]);
    try std.testing.expect(b.probs[0] > 0.0); // expert 0 was never picked, and keeps its weight
}

test "only the chosen experts' rows are read from the stacks" {
    const chosen = run_answer(.{ 104, 208, 312, 416 });
    // Expert 0 is never chosen, so its rows are never dequantized: rewriting them cannot move the
    // answer. The run that rewrites a chosen expert's rows is the other side of that assert.
    const unchosen_rewritten = run_answer(.{ 999, 208, 312, 416 });
    try std.testing.expectEqual(chosen, unchosen_rewritten);
    const chosen_rewritten = run_answer(.{ 104, 999, 312, 416 });
    try std.testing.expect(chosen != chosen_rewritten);
}

/// Test helper: element 0 of the FFN's answer over the small model, logits `1, 4, 3, 7`.
fn run_answer(comptime expert_gate: [4]f32) f32 {
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 1, 4, 3, 7 }, expert_gate, gate_half);
    var memory: [three.total_elements]f32 = @splat(unwritten);
    var b: Buffers = Buffers.from_slice(&memory, &three) catch unreachable;
    var ids: [three.used]u32 = undefined;
    step(&b, &three, &ffn, &token, &ids) catch unreachable;
    assert(ids[0] < three.expert_count); // the step routed this token to an expert that exists
    assert(b.out.len == token.len); // and answered one value per value of the token
    return b.out[0];
}

test "an equal pair at the kept boundary picks the lower index, at both entry points" {
    // Experts 0 and 1 hold the same logit and the kept slots of this run end at that value, so the
    // pair is the tie and expert 2's zero probability is what fills the third slot.
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, -1000, -1000 }, .{ 104, 208, 312, 416 }, gate_half);
    var memory: [three.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &three);
    var ids: [three.used]u32 = undefined;
    try route(&b, &three, &ffn, &token, &ids);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 2 }, &ids);
    try std.testing.expectEqual(@as(f32, 0.5), b.weights[0]); // two experts of one probability
    try std.testing.expectEqual(@as(f32, 0.5), b.weights[1]);
    try std.testing.expectEqual(@as(f32, 0.0), b.weights[2]); // the third is kept for its zero

    try step(&b, &three, &ffn, &token, &ids);
    try std.testing.expectEqual(@as(f32, 208), b.out[0]); // 0.5*104 + 0.5*208, then half of 104
    try std.testing.expectEqual(@as(f32, 0), b.out[1]);

    // The pair tied, so which of the two holds which expert's rows cannot move the answer: both
    // are kept, both at the same weight.
    const swapped = run_answer_tied(.{ 208, 104, 312, 416 });
    try std.testing.expectEqual(b.out[0], swapped);
}

/// Test helper: element 0 of the FFN's answer over the tied logits, with gate rows `expert_gate`.
fn run_answer_tied(comptime expert_gate: [4]f32) f32 {
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, -1000, -1000 }, expert_gate, gate_half);
    var memory: [three.total_elements]f32 = @splat(unwritten);
    var b: Buffers = Buffers.from_slice(&memory, &three) catch unreachable;
    var ids: [three.used]u32 = undefined;
    step(&b, &three, &ffn, &token, &ids) catch unreachable;
    assert(ids[0] == 0 and ids[1] == 1); // the tie between logits 0 and 1 keeps the lower expert
    assert(b.out.len == token.len); // and the answer is one value per value of the token
    return b.out[0];
}

test "the shared expert is added scaled by the sigmoid of its own gate" {
    // The routed sum of this fixture is 0.5*104 + 0.5*208 = 156 and the shared expert answers 104
    // at element 0, so the gate row decides how much of that 104 lands in the answer.
    try std.testing.expectEqual(@as(f32, 208), shared_answer(gate_half)); // 156 + 0.5*104
    try std.testing.expectEqual(@as(f32, 260), shared_answer(gate_open)); // 156 + 104
    try std.testing.expectEqual(@as(f32, 156), shared_answer(gate_closed)); // the term drops
}

/// Test helper: element 0 of the FFN's answer over the two-expert run with gate row `gate_row`.
fn shared_answer(comptime gate_row: [2]f32) f32 {
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, -1000, -1000 }, .{ 104, 208, 312, 416 }, gate_row);
    var memory: [two.total_elements]f32 = @splat(unwritten);
    var b: Buffers = Buffers.from_slice(&memory, &two) catch unreachable;
    var ids: [two.used]u32 = undefined;
    step(&b, &two, &ffn, &token, &ids) catch unreachable;
    assert(ids[0] < two.expert_count); // the step routed this token to an expert that exists
    assert(b.out.len == token.len); // and answered one value per value of the token
    return b.out[0];
}

test "the routed experts' sum is saved before the shared expert is added to it" {
    // The `moe_out` row is what the capture's `ffn_moe_out` node holds: the sum of the kept experts
    // alone. With the shared gate open the answer on top of it is 156 + 104, so the two rows of
    // this run hold different numbers and one cannot stand in for the other.
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, -1000, -1000 }, .{ 104, 208, 312, 416 }, gate_open);
    var memory: [two.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &two);
    var ids: [two.used]u32 = undefined;
    try step(&b, &two, &ffn, &token, &ids);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 156, 0 }, b.moe_out); // two experts, half each
    try std.testing.expectEqualSlices(f32, &[_]f32{ 260, 0 }, b.out); // the shared row added once
}

test "the shared gate's exponential is the reference's expf, not the compiler's" {
    // The row's first value is the logit `sigmoid` is pinned at in `ops/delta_net_gates.zig`, and
    // the token `1, 2` projects this row to it unchanged. Put the compiler's `@exp` where
    // `beta_gate` is and the gate answers 0x3F00_0055 while `out` stays 0x4350_0022: the gate's
    // bits, not the answer's, are what tells the two exponentials apart.
    const pinned_logit: f32 = @bitCast(@as(u32, 0x37A8_C017));
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, -1000, -1000 }, .{ 104, 208, 312, 416 }, .{ pinned_logit, 0 });
    var memory: [two.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &two);
    var ids: [two.used]u32 = undefined;
    try step(&b, &two, &ffn, &token, &ids);
    try std.testing.expectEqual(@as(u32, 0x37A8_C017), @as(u32, @bitCast(b.shared_logit[0])));
    try std.testing.expectEqual(@as(u32, 0x3F00_0054), @as(u32, @bitCast(b.shared_gate[0])));
    const answer: u32 = @bitCast(b.out[0]);
    try std.testing.expectEqual(@as(u32, 0x4350_0022), answer); // 156 + 0x3F00_0054 * 104
}

test "the expert sum accumulates in f32 in the order the gating adds them" {
    // Four experts kept of four, all logits equal, so each weight is exactly one quarter of the
    // sum of four quarters. The products are 2^30 and three of 26: below half the spacing at
    // 2^30, so each add answers 2^30. The same three adds in f64 reach 1073741902, which narrows
    // to 0x4E80_0080.
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, 0, 0 }, .{ 4294967296, 104, 104, 104 }, gate_closed);
    var memory: [four.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &four);
    var ids: [four.used]u32 = undefined;
    try step(&b, &four, &ffn, &token, &ids);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 2, 3 }, &ids);
    for (b.weights) |weight| try std.testing.expectEqual(@as(f32, 0.25), weight);
    try std.testing.expectEqual(@as(u32, 0x4E80_0000), @as(u32, @bitCast(b.out[0])));
    try std.testing.expectEqual(@as(f32, 0), b.out[1]);
}

test "no expert kept answers the shared expert alone" {
    var f: Fixture = .{};
    const ffn = f.ffn(.{ 0, 0, -1000, -1000 }, .{ 104, 208, 312, 416 }, gate_open);
    var memory: [zero.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &zero);
    var ids: [zero.used]u32 = undefined;
    try step(&b, &zero, &ffn, &token, &ids);
    try std.testing.expectEqual(@as(f32, 104), b.out[0]); // the shared expert, gate one
    try std.testing.expectEqual(@as(f32, 0), b.out[1]);
}

test "a row the tensor does not hold is refused, and the answer is left unwritten" {
    var f: Fixture = .{};
    const full = f.ffn(.{ 1, 4, 3, 7 }, .{ 104, 208, 312, 416 }, gate_half);

    // `route`'s own projection: the router holds 3 rows where its header says 4.
    var short_router = full;
    short_router.router.data = f.router[0..24]; // 3 rows of 8 bytes
    var memory: [three.total_elements]f32 = @splat(unwritten);
    var b: Buffers = try Buffers.from_slice(&memory, &three);
    var ids: [three.used]u32 = undefined;
    try std.testing.expectError(
        error.RowOutOfRange,
        route(&b, &three, &short_router, &token, &ids),
    );
    const never_written: u32 = @bitCast(unwritten);
    const untouched: u32 = @bitCast(b.weights[0]);
    try std.testing.expectEqual(never_written, untouched); // the gating never ran

    // `step`'s expert projection: the gate stack holds 5 rows where its header says 12, and the
    // first expert this token goes to starts at gate row 9.
    var short_gate = full;
    short_gate.gate_exps.data = f.gate_exps[0..40]; // 5 rows of 8 bytes
    var other: [three.total_elements]f32 = @splat(unwritten);
    var b2: Buffers = try Buffers.from_slice(&other, &three);
    var ids2: [three.used]u32 = undefined;
    try std.testing.expectError(
        error.RowOutOfRange,
        step(&b2, &three, &short_gate, &token, &ids2),
    );
    for (b2.out) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, @bitCast(unwritten)), bits);
    }
    try std.testing.expectEqual(@as(u32, 3), ids2[0]); // the gating ran, and named the expert
}

test "the carve wants a run of exactly the length the shape prices" {
    var exact: [three.total_elements]f32 = @splat(0);
    const b: Buffers = try Buffers.from_slice(&exact, &three);
    try std.testing.expectEqual(three.expert_count, @as(u64, b.logits.len));
    try std.testing.expectEqual(three.used, @as(u64, b.weights.len));
    try std.testing.expectEqual(three.embd, @as(u64, b.out.len));
    try std.testing.expectEqual(three.shared_ff, @as(u64, b.shared_act.len));

    var short_run: [three.total_elements - 1]f32 = @splat(0);
    try std.testing.expectError(error.BufferLengthMismatch, Buffers.from_slice(&short_run, &three));
    var long_run: [three.total_elements + 1]f32 = @splat(0);
    try std.testing.expectError(error.BufferLengthMismatch, Buffers.from_slice(&long_run, &three));

    // The empty run is the other side of the length guard: it reaches no part of the carve at all.
    const empty: [0]f32 = .{};
    try std.testing.expectError(error.NoMemory, Buffers.from_slice(&empty, &three));
}
