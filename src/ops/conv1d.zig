//! The causal conv1d of the DeltaNet recurrent path: the depthwise conv ggml_ssm_conv runs over
//! the window build_conv_state_at of src/models/qwen4exp.cpp lays out. Each channel keeps its own
//! `taps - 1` columns of past tokens; a step lays the new token's column after them, dots those
//! `taps` with that channel's kernel row, and leaves the state the next token reads. No activation
//! here: the model applies ggml_silu after the conv, and that is another op.

const std = @import("std");
const assert = std.debug.assert;

/// The widest kernel this op accepts. Units: taps per channel. The model's value is 4,
/// `qwen4exp.ssm.conv_kernel`, and it arrives as an argument because this area sits below
/// `model`. The guard in `conv1d` runs before any length is derived from the width.
pub const kernel_taps_max: u32 = 16;

/// One token of the depthwise causal conv, over every channel at once, with no allocation. Ported
/// from ggml-cpu/ops.cpp, ggml_compute_forward_ssm_conv_f32; the state it leaves behind is the
/// tail build_conv_state_at of src/models/qwen4exp.cpp copies for the next token.
///
/// `state` holds `out.len` channels of `taps - 1` columns each, oldest first, channel fastest, so
/// channel `j` sits at `j * (taps - 1)` through `j * (taps - 1) + taps - 2`; on return those are
/// the window's columns 1 to `taps - 1`, with `token[j]` in the newest slot. `kernel` holds
/// `taps` taps per channel in tap order, channel fastest, and `out` gets the dot of the window
/// (its state columns, then its own token) with its own kernel row: nothing outside that pair,
/// so the op is causal. A width outside `1 ... kernel_taps_max` is an error
/// rather than an assert, because `taps` comes from metadata and the guard runs before the
/// subtraction of 1 that a width of 0 would underflow.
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
        var sum: f32 = 0; // f32 from the start, not a double accumulator
        for (0..state_columns) |column| {
            sum += state[state_base + column] * kernel[tap_base + column];
        }
        sum += token[channel] * kernel[tap_base + state_columns]; // the token is the newest tap
        out[channel] = sum; // the f32 sum, in tap order
        // Every column moves one slot towards the past, so working upwards reads each one before
        // the write that replaces it.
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
    // two steps the state holds 3, 4, 5. Channel 1 carries the reversed kernel row, so a channel
    // that read another channel's row would answer something else.
    const kernel: [8]f32 = .{ 1, 2, 4, 8, 8, 4, 2, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 4 }, &kernel, taps_model);
    // Each tap carries its own weight: 1*1 + 2*2 + 3*4 + 4*8 for channel 0, and
    // 1*8 + 2*4 + 3*2 + 4*1 for channel 1.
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
    try std.testing.expectEqual(@as(f32, 64), out[0]);
    try std.testing.expectEqual(@as(f32, 41), out[1]);
}

test "a one-hot kernel copies the matching column of the window" {
    // Channel 0 reads tap 0 and channel 1 tap 3, of a state 1, 2, 3 and tokens 4 and 7: tap 0 is
    // the oldest state column and tap 3 the token's own column.
    const kernel: [8]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 7 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 1), out[0]); // tap 0, the oldest state column
    try std.testing.expectEqual(@as(f32, 7), out[1]); // tap 3, this channel's own token
    // The same step rolls the state even though the kernel ignored two of its columns.
    try std.testing.expectEqual(@as(f32, 2), state[0]); // channel 0's state after the roll
    try std.testing.expectEqual(@as(f32, 4), state[2]); // its newest column is its token
    try std.testing.expectEqual(@as(f32, 7), state[5]); // channel 1's is its own token, not 4
}

test "the sum is f32 in tap order, not wider and not reversed" {
    // 1e8 has an ulp of 8 there: the f32 total loses 2 of each 10 and stops at 100000024.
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
    // The named maximum exactly: 16 taps means 15 state columns holding 1 to 15, whose sum of 120
    // takes the token's 4. Then 17 taps is refused, so the bound is the number this file names.
    const wide_kernel: [16]f32 = @splat(1);
    var wide_state: [15]f32 = undefined;
    for (0..15) |column| wide_state[column] = @floatFromInt(column + 1);
    try conv1d(out[0..1], wide_state[0..], token[0..1], wide_kernel[0..16], 16);
    try std.testing.expectEqual(@as(f32, 124), out[0]);
    try std.testing.expectEqual(@as(f32, 2), wide_state[0]); // its oldest column left the window

    // One tap is legal: no state column, and the output is the token times the tap.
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
    // An exhaustive switch: `KernelWidthInvalid` is the only member of the op's error set.
    conv1d(out[0..1], state[0..3], token[0..1], &.{ 1, 2, 3, 4 }, 4) catch |err| switch (err) {
        error.KernelWidthInvalid => {},
    };
}

test "a step over no channels writes nothing around them" {
    var guard: [1]f32 = @splat(unwritten);
    var nothing: [0]f32 = .{}; // no channels, so no state, token or kernel values either
    try conv1d(guard[0..0], nothing[0..], nothing[0..], nothing[0..], taps_model);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(guard[0])));
    // Channel 1 holds nothing but zeros: its output and its state stay zero.
    const kernel: [8]f32 = .{ 1, 1, 1, 1, 5, 5, 5, 5 };
    var state: [6]f32 = .{ 1, 2, 3, 0, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 0 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 10), out[0]); // 1 + 2 + 3 + 4
    try std.testing.expectEqual(@as(f32, 0), out[1]); // its row is read, and it multiplies zeros
    try std.testing.expectEqual(@as(f32, 0), state[3]); // its state stays the zeros it came with
    try std.testing.expectEqual(@as(f32, 0), state[5]);
}
