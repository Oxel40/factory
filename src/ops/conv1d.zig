//! The causal conv1d of the DeltaNet recurrent path: one token through the depthwise conv that
//! `build_conv_state_at` wraps around `ggml_ssm_conv` (the state built at
//! `src/models/qwen4exp.cpp:1131-1183`, the node created by the call at :920). Every channel keeps
//! its own `taps - 1` columns of past tokens; a step lays the new token's column after them, dots
//! those `taps` values with that channel's kernel row, and leaves the state the next token reads:
//! the window's columns 1 to `taps - 1`, the token's own column last. The conv is depthwise -
//! channel `j` is dotted with kernel row `j` and with no other channel's values,
//! `s[i0 + i1*ncs] * c[i0 + i1*nc]` at `ggml/src/ggml-cpu/ops.cpp:9748` - so one call steps every
//! channel of one head at once, which is the shape of the two cases of
//! `tests/golden/ops/conv1d.bin`. No activation is applied here: the model reaches `ggml_silu`
//! three lines after the conv (`src/models/qwen4exp.cpp:923`), and that is a different op.
//!
//! The sum is `f32`, in tap order 0 to `taps - 1`, exactly as
//! `ggml_compute_forward_ssm_conv_f32` keeps it: `float sumf = 0.0f` at
//! `ggml/src/ggml-cpu/ops.cpp:9744`, one `sumf += s[...] * c[...]` per tap at :9748, and
//! `x[i1] = sumf` at :9750. The comment above that sum says why the kernel does not use
//! `ggml_vec_dot_f32`: "its sum is in double precision" (:9743). A wider accumulator is therefore
//! not the arithmetic of the goldens, and neither is the other tap order: both move the sum of the
//! third test's row by one ulp of 1e8, where this file's answer is that row's f32 sum in tap order.

const std = @import("std");
const assert = std.debug.assert;

/// The widest kernel this op accepts. Units: taps per channel. The model's value is 4,
/// `qwen4exp.ssm.conv_kernel`, which `tests/golden/ops/README.md` records and
/// `src/models/qwen4exp.cpp:33` reads into `ssm_d_conv`; it arrives as an argument because this
/// area sits below `model`, so the metadata field that holds it is the caller's to read. The guard
/// in `conv1d` runs before any length is derived from the width, so a metadata value of 4 000 000
/// 000 is refused rather than deciding how many columns one channel's state holds.
pub const kernel_taps_max: u32 = 16;

/// One token of the depthwise causal conv, over every channel at once, with no allocation.
///
/// `state` is the state before the step and, when the call returns, the state the next token
/// reads: `out.len` channels of `taps - 1` columns each, oldest column first, channel fastest, so
/// channel `j` holds its columns at `j * (taps - 1)` through `j * (taps - 1) + taps - 2`. On
/// return those columns are the window's columns 1 to `taps - 1`: every past column moved one slot
/// towards the past, and `token[j]` took the newest slot. That is the tail `ggml_view_3d` and
/// `ggml_cont` of `src/models/qwen4exp.cpp:1167-1179` copy for the next token.
///
/// `token` is the new token's value for every channel, `kernel` the kernel rows of the same
/// channels - `taps` taps per channel in tap order, channel fastest, the layout of
/// `blk.0.ssm_conv1d.weight`, whose ne[0] is the tap count - and `out` receives one f32 value per
/// channel: the dot of that channel's window (its `taps - 1` state columns, then its own token
/// value) with its kernel row. A channel reads nothing outside its own window and its own kernel
/// row, so the op is causal: no value written after this token reaches this output.
///
/// The four lengths have to agree, and they are asserted: one output per channel, one channel per
/// token value, `taps - 1` state columns and `taps` kernel taps per channel. A kernel width outside
/// `1 ... kernel_taps_max` is answered as `KernelWidthInvalid` instead of asserted, because `taps`
/// is a number the caller reads out of metadata: the guard comes first, before `taps - 1` is
/// taken, so a width of 0 cannot underflow it.
pub fn conv1d(
    out: []f32,
    state: []f32,
    token: []const f32,
    kernel: []const f32,
    taps: u32,
) !void {
    if (taps == 0 or taps > kernel_taps_max) return error.KernelWidthInvalid;
    const channels: u64 = @intCast(out.len); // one output value and one token value per channel
    const state_columns: u64 = taps - 1; // the columns one channel's state holds, 1 or more
    assert(@as(u64, token.len) == channels); // every channel of the token is a channel of `out`
    assert(@as(u64, state.len) == channels * state_columns); // `taps - 1` columns for each of them
    assert(@as(u64, kernel.len) == channels * taps); // and `taps` taps for each, that channel's row

    for (0..channels) |channel| {
        const state_base: u64 = channel * state_columns; // the channel's own state columns
        const tap_base: u64 = channel * @as(u64, taps); // and its own row of taps
        var sum: f32 = 0; // ggml's `float sumf = 0.0f` (ggml-cpu/ops.cpp:9744)
        for (0..state_columns) |column| {
            sum += state[state_base + column] * kernel[tap_base + column];
        }
        sum += token[channel] * kernel[tap_base + state_columns]; // the token is the newest tap
        out[channel] = sum; // the f32 sum in tap order (ggml-cpu/ops.cpp:9750)
        // The state the next token reads is the window's columns 1 to `taps - 1`: every column
        // moves one slot towards the past, so working upwards reads each one before the write that
        // replaces it, and the newest slot, which has no column after it, takes the token's value.
        for (0..state_columns) |column| {
            const next: f32 = if (column + 1 < state_columns)
                state[state_base + column + 1]
            else
                token[channel];
            state[state_base + column] = next;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no sum of the fixtures below can produce: every value they hold is a small integer or
/// 1e8, so a slot still carrying this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const taps_model: u32 = 4; // the model's `qwen4exp.ssm.conv_kernel`

test "the state after two steps holds the last three columns of that channel" {
    // One channel's history, oldest first: the state 1, 2, 3 then two tokens, 4 then 5. After the
    // two steps the state holds 3, 4, 5: the last three of 1, 2, 3, 4, 5, the oldest dropped and
    // every survivor one slot older. Channel 1 carries the reversed kernel row, so a channel that
    // read another channel's row would answer something else.
    const kernel: [8]f32 = .{ 1, 2, 4, 8, 8, 4, 2, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 4 }, &kernel, taps_model);
    // Each tap carries its own weight, so the four sources are named by their products:
    // 1*1 + 2*2 + 3*4 + 4*8 for channel 0, and 1*8 + 2*4 + 3*2 + 4*1 for channel 1.
    try std.testing.expectEqual(@as(f32, 49), out[0]);
    try std.testing.expectEqual(@as(f32, 26), out[1]);
    try std.testing.expectEqual(@as(f32, 2), state[0]); // 1 gone, 2 now the oldest column
    try std.testing.expectEqual(@as(f32, 4), state[2]); // the first token in the newest slot

    try conv1d(out[0..], state[0..], &.{ 5, 5 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 3), state[0]); // 2 left the window, 3 is the oldest now
    try std.testing.expectEqual(@as(f32, 4), state[1]);
    try std.testing.expectEqual(@as(f32, 5), state[2]); // the second token in the newest slot
    try std.testing.expectEqual(@as(f32, 3), state[3]); // channel 1 rolls the same way
    try std.testing.expectEqual(@as(f32, 5), state[5]);
    // And the answers move with the window: 2*1 + 3*2 + 4*4 + 5*8 for channel 0.
    try std.testing.expectEqual(@as(f32, 64), out[0]);
    try std.testing.expectEqual(@as(f32, 41), out[1]);
}

test "a one-hot kernel copies the matching column of the window" {
    // Channel 0 reads tap 0 and channel 1 tap 3, of a state 1, 2, 3 and tokens 4 and 7. A
    // channel's window is its state's three columns then its own token, so the two copies name the
    // tap order: tap 0 is the oldest state column and tap 3 the token's own column, and no other
    // value of the window reaches the output.
    const kernel: [8]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 7 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 1), out[0]); // tap 0, the oldest state column
    try std.testing.expectEqual(@as(f32, 7), out[1]); // tap 3, this channel's own token
    // The same step rolls the state even though the kernel ignored two of its columns: the roll is
    // not a side effect of the taps that were read.
    try std.testing.expectEqual(@as(f32, 2), state[0]); // channel 0's state after the roll
    try std.testing.expectEqual(@as(f32, 4), state[2]); // its newest column is its token
    try std.testing.expectEqual(@as(f32, 7), state[5]); // channel 1's is its own token, not 4
}

test "the sum is f32 in tap order, not wider and not reversed" {
    // 1e8 has an ulp of 8 there, so the f32 running total absorbs what it can: 1e8 + 10 is
    // 100000008, + 10 is 100000016 (2 of the 8 lost), + 10 is 100000024 (2 more lost). A wider
    // accumulator narrows once, at the end, to 100000032, and the reverse tap order adds the three
    // 10s first and reaches the same 100000032. Both are 8 from this op's answer.
    const kernel: [8]f32 = @splat(1);
    var state: [6]f32 = .{ 1.0e8, 10, 10, 1.0e8, 10, 10 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 10, 10 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC23), @as(u32, @bitCast(out[0]))); // 100000024
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC23), @as(u32, @bitCast(out[1])));
    const wider: f32 = @floatCast(1.0e8 + 10.0 + 10.0 + 10.0); // f64 all the way, one narrowing
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC24), @as(u32, @bitCast(wider))); // 100000032
    try std.testing.expectEqual(@as(f32, 8), wider - out[0]); // one ulp of 1e8 apart
}

test "a kernel width outside the named maximum is refused, at both sides" {
    var state: [3]f32 = .{ 1, 2, 3 }; // handed to a refusal, so it is never written
    const token: [1]f32 = .{4};
    var out: [1]f32 = @splat(unwritten);
    // The named maximum exactly: 16 taps means 15 state columns holding 1 to 15, and the token's
    // own column, all dotted with ones. 120 is 1 + ... + 15, and the token's value adds 4. Then 17
    // taps is refused, so the bound is the number this file names and not one above it.
    const wide_kernel: [16]f32 = @splat(1);
    var wide_state: [15]f32 = undefined;
    for (0..15) |column| wide_state[column] = @floatFromInt(column + 1);
    try conv1d(out[0..1], wide_state[0..], token[0..1], wide_kernel[0..16], 16);
    try std.testing.expectEqual(@as(f32, 124), out[0]);
    try std.testing.expectEqual(@as(f32, 2), wide_state[0]); // its oldest column left the window

    // One tap is legal: a channel then has no state column at all, and its output is its token
    // times that one tap. It is the low side of the same named width, so it has to answer.
    const one_tap: [1]f32 = .{3};
    var no_columns: [0]f32 = .{}; // a one-tap channel owns no state column at all
    try conv1d(out[0..1], no_columns[0..], token[0..1], one_tap[0..1], 1);
    try std.testing.expectEqual(@as(f32, 12), out[0]); // 4 times 3
    for ([_]u32{ 0, 17 }) |width| {
        try std.testing.expectError(
            error.KernelWidthInvalid,
            conv1d(out[0..1], state[0..3], token[0..1], one_tap[0..1], width),
        );
    }
    try std.testing.expectEqual(@as(f32, 12), out[0]); // a refusal writes no output
    // An exhaustive switch: it compiles because `KernelWidthInvalid` is the only member of the op's
    // inferred error set, which is what the refusals above and the calls above agree on.
    conv1d(out[0..1], state[0..3], token[0..1], &.{ 1, 2, 3, 4 }, 4) catch |err| switch (err) {
        error.KernelWidthInvalid => {},
    };
}

test "a step over no channels writes nothing around them" {
    var guard: [1]f32 = @splat(unwritten);
    var nothing: [0]f32 = .{}; // no channels, so no state, token or kernel values either
    try conv1d(guard[0..0], nothing[0..], nothing[0..], nothing[0..], taps_model);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(guard[0])));
    // Every channel is read against its own kernel row: channel 1 holds nothing but zeros, and its
    // output and its state stay zero while channel 0 keeps what its own row priced.
    const kernel: [8]f32 = .{ 1, 1, 1, 1, 5, 5, 5, 5 };
    var state: [6]f32 = .{ 1, 2, 3, 0, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 0 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 10), out[0]); // 1 + 2 + 3 + 4
    try std.testing.expectEqual(@as(f32, 0), out[1]); // its row is read, and it multiplies zeros
    try std.testing.expectEqual(@as(f32, 0), state[3]); // its state stays the zeros it came with
    try std.testing.expectEqual(@as(f32, 0), state[5]);
}
