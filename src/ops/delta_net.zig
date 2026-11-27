//! The recurrent step of the DeltaNet linear attention: one token of the gated delta rule, the
//! graph `build_delta_net_autoregressive` builds node for node at
//! `src/models/delta-net-base.cpp:289-371` -- the same graph `tests/golden/gen/gdn_step.c` ran to
//! record `tests/golden/ops/gdn_step.bin`. One value head holds a `head_size` by `head_size` block
//! of state; a step decays that block by `exp(g)`, prices the correction `d` the new value needs
//! against its own key vector, adds the rank-one update `k * d` back into the block, and reads the
//! output `o` off the block after it. The block is the state the next token reads, so the step
//! writes it in place and allocates nothing: no tensor of the recorded graph survives the call,
//! and no cell of the block is written twice.
//!
//! The fold of the key heads is the model's own tiling, `src/models/qwen4exp.cpp:960-964`: value
//! head `h` reads key head `h % key_heads`, where `key_heads` is the number of `head_size`-element
//! vectors the caller's `q` holds. It is derived from that operand rather than handed over as a
//! count, because the count the model reads out of `qwen4exp.ssm.group_count` names the same
//! number: `tests/golden/ops/README.md` records the mapping as "value head h of the file reads key
//! head h mod 2", and the generator checks the repeat against it element for element.
//!
//! The arithmetic is the recorded graph's, and it is not the obvious f32 form. Both sums are
//! `ggml_sum_rows` over a whole dimension, which accumulates in `ggml_float`, and `ggml_float` is
//! `double` (`ggml/src/ggml-cpu/vec.h:15`, `ggml_vec_sum_f32` at :1495-1505): a sum narrows to f32
//! once, at the end, so both sums here hold `f64`: f32 accumulators alone move 645 and 10 508 of
//! the 99 072 recorded values of the two cases, and those with an f32 `@exp` 645 and 20 918.
//! `exp(g)` is taken in f64 and narrowed once for the same reason: the graph's `ggml_exp`
//! (`delta-net-base.cpp:339`) is `expf`, and over the whole set of gates the generator can draw
//! (`g` is `-x/256` for `x` in `0..1023`) the f32 exponential Zig lowers `@exp` to differs from
//! that `expf` on 100 of the 1024 values, while the f64 `exp` narrowed to f32 agrees with it on
//! every one of them. A head's decay is therefore one f32 value, and every cell of its block is
//! multiplied by that same value, as the recorded `mul(s, exp(g))` (`:340`) multiplies its tensor.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// One token of the gated delta rule, over every value head at once, in place, no allocation.
///
/// `state` is the state before the step and, when the call returns, the state the next token
/// reads. It holds one `head_size` by `head_size` block per value head, head by head, the reshape
/// at `src/models/qwen4exp.cpp:916`, and a cell of a block sits at `row + column * head_size`:
/// `column` is the dimension the output reads (`o[column]`) and `row` the dimension both sums run
/// over -- the layout `tests/golden/gdn_step_test.zig` measured of the recorded bytes, and what
/// `ggml_sum_rows` (`ggml/src/ggml-cpu/ops.cpp:1483-1486`) reduces.
///
/// `q` and `k` hold `head_size` elements per key head, `v` holds `head_size` per value head, and
/// `g` and `beta` one gate each: the views at `src/models/qwen4exp.cpp:931,937,943` and the gate
/// reshapes at :885,:902, for one token. Value head `h` reads key head `h % (q.len / head_size)`,
/// the tiling of `src/models/qwen4exp.cpp:960-964`, which `tests/golden/ops/README.md` records for
/// the recorded case as `h mod 2`.
///
/// `out` receives one f32 per element of `v`, in the same head-major order, and every one of them
/// is read from the state after the update, never before it: in `delta-net-base.cpp`, `:365-366`
/// sums the block that `:359-361` wrote.
///
/// `head_size` is the model's `qwen4exp.ssm.state_size`; it arrives as an argument because this
/// area sits below `model`, so the metadata field that holds it is the caller's to read. It is
/// guarded rather than asserted because the division and the fold below take it, so a 0 has to be
/// answered before any length is derived from it, and `q.len` shorter than one vector is answered
/// for the same reason: the fold has no divisor then. The remaining lengths are asserted, as
/// `conv1d` asserts its own: they are the tensor shapes the caller read out of the file.
pub fn recurrent_step(
    out: []f32,
    state: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g: []const f32,
    beta: []const f32,
    head_size: u32,
) !void {
    if (head_size == 0) return error.HeadSizeInvalid; // the division below takes it
    const head_elements: u64 = @intCast(head_size); // one head's worth of elements
    const key_heads: u64 = @divTrunc(@as(u64, q.len), head_elements); // whole vectors of `q`
    if (key_heads == 0) return error.NoKeyValueHeads; // the fold below takes it
    const value_heads: u64 = g.len; // one gate pair per value head
    assert(@as(u64, q.len) % head_elements == 0); // `q` holds whole key vectors
    assert(@as(u64, k.len) == q.len); // one key vector of `k` per key head, as for `q`
    assert(@as(u64, beta.len) == value_heads); // one beta per gate
    assert(@as(u64, v.len) == value_heads * head_elements); // one value per element of a head
    assert(@as(u64, out.len) == v.len); // one output value per value
    assert(@as(u64, state.len) == @as(u64, v.len) * head_elements); // a block per value head
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_size))); // delta-net-base.cpp:319

    for (0..value_heads) |head| {
        const block: u64 = head_elements * head_elements; // one head's cells
        const state_base: u64 = head * block; // its block, and no other head's
        const key_base: u64 = (head % key_heads) * head_elements; // README's "h mod 2" fold
        const v_base: u64 = head * head_elements; // its `v`, and its place in `out`
        const decay: f32 = @floatCast(@exp(@as(f64, g[head]))); // :339, one f32 per head
        const b: f32 = beta[head]; // :350

        // One column at a time, because a column is the unit `d` prices: the decay, the update and
        // the output of a column read and write only that column's cells, so the two passes of the
        // recorded graph (`mul(s, exp(g))` at :340 and `add(s, kd)` of :358-361) fit into one pass
        // here, with no cell written before its `dot` was taken and no scratch cell.
        for (0..head_size) |column| {
            const column_elements: u64 = @intCast(column);
            const first: u64 = state_base + column_elements * head_elements; // the column's first
            var dot: f64 = 0; // sum_rows(mul(mul(s, exp(g)), k)) of :339-345
            for (0..head_size) |row| {
                const row_elements: u64 = @intCast(row);
                dot += @as(f64, state[first + row_elements] * decay * k[key_base + row_elements]);
            }
            const need: f32 = v[v_base + column_elements] - @as(f32, @floatCast(dot)); // :349
            const d: f32 = need * b; // :350
            var sum: f64 = 0; // sum_rows(mul(s, q)) of :365-366, over the block :361 wrote
            for (0..head_size) |row| {
                const row_elements: u64 = @intCast(row);
                const decayed: f32 = state[first + row_elements] * decay; // :340, the head's f32
                const updated: f32 = decayed + k[key_base + row_elements] * d; // :359, :361
                state[first + row_elements] = updated; // the state the next token reads
                sum += @as(f64, updated * (q[key_base + row_elements] * scale)); // :321, :366
            }
            out[v_base + column_elements] = @floatCast(sum); // the f64 sum narrows once, :366
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no sum of the fixtures below can produce: every value they hold is a small integer or a
/// product of one with `1/sqrt(2)`, so a slot still carrying this pattern (a quiet NaN) was never
/// written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the fixture every one-head case shares. `head_two` elements per head, so one
/// value head's block is two columns of two cells; `q_north` sends only row 0 of a column to `o`
/// and `k_east` sends only row 1 to the dot, so each of the four cells has its own effect.
const head_two: u32 = 2; // the fixture's `head_size`, in elements
const q_north: [2]f32 = .{ 1, 0 }; // scaled by `1/sqrt(2)` before it reaches `o`
const k_east: [2]f32 = .{ 0, 1 }; // the key vector the dot runs over
const v_pair: [2]f32 = .{ 5, -3 }; // the new value of each of the two columns
const beta_none: [1]f32 = .{0}; // one value head, and none of the update added
const gate_zero: [1]f32 = .{0}; // `exp(0)` is 1 exactly, so the decay moves nothing
const gate_minus_one: [1]f32 = .{-1}; // `exp(-1)` narrowed to one f32

test "beta of zero leaves the state decayed and adds nothing to it" {
    // The block is 1, 2, 3, 4: column 0 holds the cells 1 and 2, column 1 the cells 3 and 4. The
    // gate is -1, so the whole block is multiplied by `exp(-1)`, and `beta` of 0 adds nothing.
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &gate_minus_one,
        &beta_none,
        head_two,
    );
    // The decay of a head is one f32 value and every cell of its block is multiplied by that same
    // value: these four bit patterns are 1, 2, 3 and 4 times that value.
    try expectEqual(@as(u32, 0x3EBC_5AB2), @as(u32, @bitCast(state[0]))); // 1 * exp(-1)
    try expectEqual(@as(u32, 0x3F3C_5AB2), @as(u32, @bitCast(state[1]))); // 2 * exp(-1)
    try expectEqual(@as(u32, 0x3F8D_4406), @as(u32, @bitCast(state[2]))); // 3 * exp(-1)
    try expectEqual(@as(u32, 0x3FBC_5AB2), @as(u32, @bitCast(state[3]))); // 4 * exp(-1)
    try expect(@as(u32, 0x3F80_0000) != @as(u32, @bitCast(state[0]))); // it came with 1
    // `o` is the sum over the decayed block of the scaled `q`, and `q` is 1, 0, so only row 0 of
    // each column reaches it: the two columns' decayed first cells, at `1/sqrt(2)`.
    try expectEqual(@as(u32, 0x3E85_2FC4), @as(u32, @bitCast(out[0]))); // (1 * exp(-1)) * scale
    try expectEqual(@as(u32, 0x3F47_C7A7), @as(u32, @bitCast(out[1]))); // (3 * exp(-1)) * scale
}

test "g of zero with beta of zero leaves the state exactly as it came" {
    // The same block and the same operands with the gate at 0: `exp(0)` is 1 exactly, so the decay
    // moves nothing, and `beta` of 0 adds nothing. Every cell keeps its own bit pattern.
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &gate_zero,
        &beta_none,
        head_two,
    );
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(state[0]))); // 1, unchanged
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(state[1]))); // 2, unchanged
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(state[2]))); // 3, unchanged
    try expectEqual(@as(u32, 0x4080_0000), @as(u32, @bitCast(state[3]))); // 4, unchanged
    // An unchanged state is not a zero answer: `o` is still the sum over the block.
    try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(out[0]))); // 1 * (1/sqrt(2))
    try expectEqual(@as(u32, 0x4007_C3B6), @as(u32, @bitCast(out[1]))); // 3 * (1/sqrt(2))
}

test "a zero state and beta of zero answer zero and stay zero" {
    // A block of zeros with a gate of -2 and a beta of 0: the decay multiplies zeros and the
    // update adds none, so the state stays zero and `o`, read from the state after the update, is
    // zero as well.
    var state: [4]f32 = @splat(0);
    var out: [2]f32 = @splat(unwritten);
    const q_both: [2]f32 = .{ 1, -1 };
    const k_both: [2]f32 = .{ 1, -1 };
    const gate_minus_two: [1]f32 = .{-2};
    try recurrent_step(
        out[0..],
        state[0..],
        &q_both,
        &k_both,
        &v_pair,
        &gate_minus_two,
        &beta_none,
        head_two,
    );
    for (state) |cell| {
        // Zero, and positive zero at that: `-0.0` is a different bit pattern, and the sum of these
        // zeros has no reason to carry a sign.
        try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(cell)));
    }
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
}

test "value head h reads key head h mod key_heads" {
    // Four value heads of two by two, every block the same bytes, and two key heads in `q`: key
    // head 0 is the vector 1, 0 and key head 1 the vector 0, 1. The gates are 0 and the betas 0,
    // so the blocks are untouched and `o` says which key vector each head was dotted with.
    var state: [16]f32 = .{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    var out: [8]f32 = @splat(unwritten);
    const q_two_heads: [4]f32 = .{ 1, 0, 0, 1 };
    const k_all_rows: [4]f32 = .{ 1, 1, 1, 1 }; // every row of the dot, for both key heads
    const v_four: [8]f32 = .{ 5, 6, 5, 6, 7, 8, 7, 8 };
    const gates_four: [4]f32 = @splat(0);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_two_heads,
        &k_all_rows,
        &v_four,
        &gates_four,
        &gates_four,
        head_two,
    );
    // Heads 0 and 2 read key head 0, and heads 1 and 3 read key head 1, so each pair answers the
    // same thing bit for bit. A fold that divided instead of taking the remainder would pair head
    // 0 with head 1 and break the first of these.
    try expectEqual(@as(u32, @bitCast(out[0])), @as(u32, @bitCast(out[4]))); // head 0 and head 2
    try expectEqual(@as(u32, @bitCast(out[1])), @as(u32, @bitCast(out[5])));
    try expectEqual(@as(u32, @bitCast(out[2])), @as(u32, @bitCast(out[6]))); // head 1 and head 3
    try expectEqual(@as(u32, @bitCast(out[3])), @as(u32, @bitCast(out[7])));
    try expect(@as(u32, @bitCast(out[0])) != @as(u32, @bitCast(out[2]))); // the two key heads
    try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(out[0]))); // 1 * (1/sqrt(2))
    try expectEqual(@as(u32, 0x3FB5_04F3), @as(u32, @bitCast(out[2]))); // 2 * (1/sqrt(2))
    // The blocks were decayed by 1 and updated by none of `d`, so all sixteen cells are the bytes
    // they came with: which key head a value head reads never reaches the shape of the block.
    const came: [4]f32 = .{ 1, 2, 3, 4 };
    for (state, 0..) |cell, index| {
        try expectEqual(@as(u32, @bitCast(came[index % 4])), @as(u32, @bitCast(cell)));
    }
}

test "the update feeds the output, so o is read from the state after the step" {
    // Column 0 of the block is the rows 2 and 2, `k` is 1, 0 and `v` is 4, 0, so the dot prices 2
    // and `d` is (4 - 2) * 1 = 2: row 0 of that column gains `1 * 2` and row 1 nothing. The output
    // of the column is then the sum over the block the update wrote.
    var state: [4]f32 = .{ 2, 2, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    const q_row_zero: [2]f32 = .{ 1, 0 };
    const k_row_zero: [2]f32 = .{ 1, 0 };
    const v_four_zero: [2]f32 = .{ 4, 0 };
    const beta_full: [1]f32 = .{1};
    try recurrent_step(
        out[0..],
        state[0..],
        &q_row_zero,
        &k_row_zero,
        &v_four_zero,
        &gate_zero,
        &beta_full,
        head_two,
    );
    try expectEqual(@as(f32, 4), state[0]); // 2 + 1 * 2, the rank-one update's own cell
    try expectEqual(@as(f32, 2), state[1]); // 2 + 0 * 2, `k`'s zero row adds nothing
    try expectEqual(@as(f32, 0), state[2]); // column 1: `v` is 0 there, so `d` is 0
    // 4 * (1/sqrt(2)), the sum over the block after the update -- and not the 2 * (1/sqrt(2)) the
    // block would give before it, whose bit pattern is the one below.
    try expectEqual(@as(u32, 0x4035_04F3), @as(u32, @bitCast(out[0])));
    try expect(@as(u32, 0x3FB5_04F3) != @as(u32, @bitCast(out[0]))); // the pre-update sum
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // the untouched column
}

test "a head size of 0 and a q with no whole vector are refused, and 1 answers" {
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    const zero_gates: [1]f32 = .{0};
    const no_vectors: [0]f32 = .{}; // no key vector at all, for `q` or for `k`
    const one_element: [1]f32 = .{1}; // one element, one short of the fixture's whole vector
    try expectError(error.HeadSizeInvalid, recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &zero_gates,
        &beta_none,
        0,
    ));
    // The same call with no `q` at all: the head size is fine and the fold has no divisor, so the
    // other guard answers it.
    try expectError(error.NoKeyValueHeads, recurrent_step(
        out[0..],
        state[0..],
        &no_vectors,
        &no_vectors,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ));
    // Both at once answers the earlier guard's error, which is what pins their order.
    try expectError(error.HeadSizeInvalid, recurrent_step(
        out[0..],
        state[0..],
        &no_vectors,
        &no_vectors,
        &v_pair,
        &zero_gates,
        &beta_none,
        0,
    ));
    // One element short of a whole key vector is the same refusal, not a partial vector: at
    // `head_size` 2 a `q` of one element prices no key head.
    try expectError(error.NoKeyValueHeads, recurrent_step(
        out[0..],
        state[0..],
        &one_element,
        &one_element,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ));
    // A refusal writes nothing: `out` still holds the pattern no sum can produce.
    for (out) |value| {
        try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
    // The smallest legal shape, one element per head: the dot is 2 * 1, `d` is (5 - 2) * 0.5 = 1.5,
    // the cell becomes 2 * 1 + 1 * 1.5 = 3.5, and `o` is that cell at `1/sqrt(1)`, which is 1.
    var one_state: [1]f32 = .{2};
    var one_out: [1]f32 = @splat(unwritten);
    const one_value: [1]f32 = .{5};
    const half: [1]f32 = .{0.5};
    try recurrent_step(
        one_out[0..],
        one_state[0..],
        &one_element,
        &one_element,
        &one_value,
        &zero_gates,
        &half,
        1,
    );
    try expectEqual(@as(f32, 3.5), one_state[0]);
    try expectEqual(@as(f32, 3.5), one_out[0]);
    // An exhaustive switch: it compiles because `HeadSizeInvalid` and `NoKeyValueHeads` are the
    // only two members of the op's inferred error set, which is what the four refusals above and
    // this call agree on.
    recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ) catch |err| switch (err) {
        error.HeadSizeInvalid => {},
        error.NoKeyValueHeads => {},
    };
}
