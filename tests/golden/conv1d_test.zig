//! The golden bytes of one head of the DeltaNet causal conv1d, `ops/conv1d.bin`.
//!
//! The window, the kernel rows and the output of `ggml_ssm_conv` with a kernel of 4 taps, for the
//! first 128 of the model's 10 240 conv channels, the kernel read from the model tensor
//! `blk.0.ssm_conv1d.weight`. A case's input section holds the state before and the new token
//! column, its output section what the conv wrote, and the state after is the window's last three
//! columns of every channel. The dot re-derived here is ggml's f32 loop
//! (ggml/src/ggml-cpu/ops.cpp:9741-9750), so a byte that moved in the generator moves
//! here too, and four of its tests hand the same two cases to `src/ops/conv1d.zig` and
//! compare its 128 outputs and the state it leaves with that record.
const std = @import("std");
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the unwritten-slot pattern an op output starts at
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
const assert = std.debug.assert;
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const conv1d_bin: []const u8 = ops_table.bytes_of("conv1d.bin");

/// The case kind of `tests/golden/ops/conv1d.bin`, read from the table of `ops_table.zig`;
/// `sample.zig` compares it with the header word it reads. Units: none.
const op_id_conv1d: u32 = ops_table.op_id_of("conv1d.bin");
const readme: []const u8 = @embedFile("ops/README.md");

const case_bytes: u64 = 4_624; // one case: 16 + 512 * 4 + 512 * 4 + 128 * 4
const window_bytes: u64 = 2_048; // 512 window values, channel fastest, oldest column first
const kernel_bytes: u64 = 2_048; // 512 kernel values: taps 0..3 of channels 0..127
const output_bytes: u64 = 512; // 128 output values, one per channel
const window_values: u64 = 512;
const channel_count: u64 = 128;
const taps: u64 = 4;
const state_columns: u64 = 3;
const state_values: u64 = 384; // state_columns columns of every one of 128 channels

comptime {
    assert(conv1d_bin.len == 9_248);
    assert(conv1d_bin.len == 2 * case_bytes); // the framing's two cases
    assert(case_bytes == sample.op_header_bytes + window_bytes + kernel_bytes + output_bytes);
    // Each case's three sections tile it, and the two cases tile the file: no gap, no overlap.
    assert(window_bytes == window_values * sample.f32_bytes_per_element);
    assert(kernel_bytes == window_values * sample.f32_bytes_per_element);
    assert(output_bytes == channel_count * sample.f32_bytes_per_element);
    assert(state_values == channel_count * state_columns); // the state the op is handed
    // The taps the op is handed are the ones the case's own counts price: 512 kernel values
    // over 128 channels is 4 per channel, the model's `ssm_d_conv`.
    assert(taps == sample.op_aux_count_max / channel_count);
}

/// Test helper: the little-endian `u32` bits of f32 word `index` of `bytes`.
fn word(bytes: []const u8, index: u64) u32 {
    assert((index + 1) * sample.f32_bytes_per_element <= bytes.len); // the word is in the section
    return std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
}

/// Test helper: the f32 that word holds.
fn value(bytes: []const u8, index: u64) f32 {
    return @bitCast(word(bytes, index));
}

/// Test helper: one section of case `number`, its length as the header prices it.
fn section(number: u64, offset: u64, length: u64) []const u8 {
    assert(number * case_bytes + offset + length <= conv1d_bin.len); // the range is in the file
    return conv1d_bin[number * case_bytes + offset ..][0..length];
}

/// Test helper: the four bytes of window element `element + offset` of case 1.
fn bytes_at(element: u64, offset: u64) []const u8 {
    const window: []const u8 = section(1, 16, window_bytes);
    const at = (element + offset) * sample.f32_bytes_per_element;
    assert(at + sample.f32_bytes_per_element <= window.len); // the element is in the section
    return window[at..][0..sample.f32_bytes_per_element];
}

/// Test helper: the words of `bytes` as f32 values, in the file's order.
fn fill(bytes: []const u8, out: []f32) void {
    assert(out.len * 4 == bytes.len); // the values are the bytes, nothing dropped
    for (0..out.len) |i| out[i] = value(bytes, i);
}

/// Test helper: ggml's f32 dot for the token in window `column` of one channel, summing taps 0..3
/// in tap order with `float sumf = 0.0f` (ggml/src/ggml-cpu/ops.cpp:9741-9750). The window is
/// `columns` columns wide and channel fastest, the kernel is `taps` values per channel.
fn conv_dot(
    window: []const f32,
    columns: u64,
    channel: u64,
    column: u64,
    kernel: []const f32,
) f32 {
    assert(column + 1 >= taps); // the conv reads back `taps` columns, so the window starts at 3
    assert((channel + 1) * columns <= window.len); // the channel's columns are in the window
    assert((channel + 1) * taps <= kernel.len); // the channel's taps are in the kernel
    var sum: f32 = 0;
    for (0..taps) |tap| {
        sum += window[channel * columns + (column + 1 - taps) + tap] * kernel[channel * taps + tap];
    }
    return sum;
}

/// Test helper: a case header of the second framing.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

/// Test helper: walk `bytes` to the end, refusing what the framing refuses.
fn drain(bytes: []const u8) !void {
    var walk = try sample.OpCases.init(bytes, op_id_conv1d);
    while (try walk.next()) |_| {}
}

/// Test helper: the split of a case's window that `src/ops/conv1d.zig` takes: channel `j`'s four
/// words at `4 * j .. 4 * j + 3` go to `state` as its three oldest columns, at `3 * j .. 3 * j + 2`
/// oldest first, and to `token[j]` as its newest.
fn split(window: []const f32, state: []f32, token: []f32) void {
    assert(window.len == window_values); // the record's window: four columns of 128 channels
    assert(@as(u64, state.len) == state_values); // three columns per channel, oldest first
    assert(@as(u64, token.len) == channel_count); // and one new token value per channel
    for (0..channel_count) |channel| {
        for (0..state_columns) |column| {
            state[channel * state_columns + column] = window[channel * taps + column];
        }
        token[channel] = window[channel * taps + state_columns]; // the new token is column 3
    }
}

/// Test helper: the word the output section of case `number` holds for `channel`.
fn recorded(number: u64, channel: u64) u32 {
    return word(section(number, 16 + window_bytes + kernel_bytes, output_bytes), channel);
}

/// An f32 that no sum of these cases can produce: every window, kernel and output value of both
/// cases is a small finite number, so a slot of an op's output still holding it was never written.
const unwritten = compare.unwritten;

const file_checksum: u64 = 13_650_197_201_117_584_110;
const window_checksum = [2]u64{ 16_782_419_956_829_631_402, 8_218_953_438_121_201_527 };
const kernel_checksum: u64 = 6_803_928_865_741_964_098;
const output_checksum = [2]u64{ 5_708_269_636_534_343_588, 9_263_239_116_064_635_126 };

test "the two conv cases are framed as their header says and sit where the byte map says" {
    var walk = try sample.OpCases.init(conv1d_bin, op_id_conv1d);
    for (0..2) |number| {
        const got = (try walk.next()) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(op_id_conv1d, got.op_id);
        try std.testing.expectEqual(@as(u32, 512), got.element_count);
        try std.testing.expectEqual(@as(u32, 512), got.aux_count);
        try std.testing.expectEqual(@as(u32, 128), got.output_count);
        try std.testing.expectEqual(window_bytes, got.input.len);
        try std.testing.expectEqual(kernel_bytes, got.aux.len);
        try std.testing.expectEqual(output_bytes, got.output.len);
        // The walk hands out the case whose bytes the byte map puts at this offset.
        try std.testing.expectEqual(section(number, 16, window_bytes).ptr, got.input.ptr);
        // Each step leaves exactly the cases that have not been read.
        const left: u64 = conv1d_bin.len - (number + 1) * case_bytes;
        try std.testing.expectEqual(left, walk.rest.len);
    }
    try std.testing.expectEqual(@as(?sample.OpCase, null), try walk.next());
    try std.testing.expectEqual(@as(u32, 2), sample.op_case_count);
}

test "the file's bytes are the ones its checksums record" {
    try std.testing.expectEqual(file_checksum, sample.checksum(conv1d_bin));
    for (0..2) |number| {
        const window: []const u8 = section(number, 16, window_bytes);
        const rows: []const u8 = section(number, 16 + window_bytes, kernel_bytes);
        const output: []const u8 = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        try std.testing.expectEqual(window_checksum[number], sample.checksum(window));
        try std.testing.expectEqual(kernel_checksum, sample.checksum(rows));
        try std.testing.expectEqual(output_checksum[number], sample.checksum(output));
    }
}

test "case 0 starts from a zero state and every channel's token is its window's last column" {
    var stateless: u64 = 0;
    var blank_token: u64 = 0;
    for (0..window_values) |i| {
        if (i % taps < state_columns) {
            if (word(section(0, 16, window_bytes), i) != 0) stateless += 1;
        } else if (word(section(0, 16, window_bytes), i) == 0) blank_token += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), stateless); // 384 state words, all zero bits
    try std.testing.expectEqual(@as(u64, 0), blank_token); // 128 drawn tokens, none zero
    // The window's first and last channel of each case: the state words, then the token word.
    const want = [4][4]u32{
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f6a331e }, // case 0, channel 0
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f3d82a8 }, // case 0, channel 127
        .{ 0xbec19669, 0x3f041f6c, 0xbf6ba2b2, 0xbf188d52 }, // case 1, channel 0
        .{ 0xbe59c68c, 0xbf4f5200, 0x3f74e1ad, 0x3ea9f9b7 }, // case 1, channel 127
    };
    for (want, 0..) |words, i| {
        const which: u64 = i / 2;
        const base: u64 = if (i % 2 == 0) 0 else window_values - taps;
        const window = section(which, 16, window_bytes);
        for (0..taps) |tap| try std.testing.expectEqual(words[tap], word(window, base + tap));
    }
}

test "both cases convolve the same kernel rows and they are the model's" {
    const first = section(0, 16 + window_bytes, kernel_bytes);
    const second = section(1, 16 + window_bytes, kernel_bytes);
    try std.testing.expectEqual(kernel_checksum, sample.checksum(first));
    try std.testing.expectEqual(kernel_checksum, sample.checksum(second));
    try std.testing.expectEqualSlices(u8, first, second); // the same 512 kernel values
    var zero: u64 = 0;
    var blank: u64 = 0;
    for (0..window_values) |i| {
        if (word(first, i) & 0x007f_ffff == 0) zero += 1;
        if (word(first, i) == 0) blank += 1;
    }
    // The kernel values are 16-bit shifts of the model's bf16 rows: five of the 512 words are
    // exact powers of two, so their 23 mantissa bits are zero and the other 507 are not. None of
    // the 512 words is a zero value: these channels of the model's kernel have no dead tap.
    try std.testing.expectEqual(@as(u64, 5), zero);
    try std.testing.expectEqual(@as(u64, 0), blank);
    const want = [2][4]u32{
        .{ 0x3b1a0000, 0xbb3c0000, 0xbd300000, 0xbc710000 },
        .{ 0xbc060000, 0xbca50000, 0xbd000000, 0x3ce00000 },
    };
    for (want, 0..) |w, i| {
        const base: u64 = if (i == 0) 0 else window_values - taps;
        for (0..taps) |tap| try std.testing.expectEqual(w[tap], word(first, base + tap));
    }
}

test "the recorded output is the f32 dot of the four window columns that end at the token" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel);
        const out = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        var forward: u64 = 0;
        var backward: u64 = 0;
        for (0..channel_count) |channel| {
            const got_bits: u32 = @bitCast(conv_dot(&window, taps, channel, 3, &kernel));
            if (word(out, channel) == got_bits) {
                forward += 1;
            }
            var reversed: f32 = 0;
            for (0..taps) |tap| {
                reversed += window[channel * taps + 3 - tap] * kernel[channel * taps + tap];
            }
            const back_bits: u32 = @bitCast(reversed);
            if (word(out, channel) == back_bits) backward += 1;
        }
        try std.testing.expectEqual(@as(u64, channel_count), forward); // oldest column first
        try std.testing.expectEqual(@as(u64, 0), backward); // the tap order moves every output
    }
}

test "the zero-state case multiplies its token by the kernel's last tap" {
    const window = section(0, 16, window_bytes);
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var last_tap: u64 = 0;
    var first_tap: u64 = 0;
    for (0..channel_count) |channel| {
        const token = value(window, channel * taps + 3);
        const last_bits: u32 = @bitCast(token * value(kernel, channel * taps + 3));
        if (word(out, channel) == last_bits) last_tap += 1;
        const first_bits: u32 = @bitCast(token * value(kernel, channel * taps));
        if (word(out, channel) == first_bits) first_tap += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), last_tap); // the token is column 3 of 0..3
    try std.testing.expectEqual(@as(u64, 0), first_tap); // the other taps multiply zero
}

test "changing a value after the current token leaves the recorded output unchanged" {
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out0 = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var window: [window_values]f32 = undefined;
    fill(section(0, 16, window_bytes), &window);
    var kernel_values: [window_values]f32 = undefined;
    fill(kernel, &kernel_values);
    // The same window with one more column per channel after the recorded token's column, filled
    // twice: with the drawn token of case 1, and with 1e30. `columns` is the stride, so channel j
    // reads 5 * j .. 5 * j + 4 and its recorded token stays at 5 * j + 3.
    const columns: u64 = taps + 1;
    var extended: [channel_count * 5]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..taps) |column| {
            extended[channel * columns + column] = window[channel * taps + column];
        }
    }
    var futures = [2][channel_count]f32{ undefined, undefined };
    for (0..channel_count) |channel| {
        futures[0][channel] = value(section(1, 16, window_bytes), channel * taps + 3);
        futures[1][channel] = 1.0e30;
    }
    for (futures) |future| {
        for (0..channel_count) |channel| extended[channel * columns + taps] = future[channel];
        var same: u64 = 0;
        var next_differs: u64 = 0;
        for (0..channel_count) |channel| {
            // The recorded token is column 3 of the wider window; the future column is 4.
            const held: u32 = @bitCast(conv_dot(&extended, columns, channel, 3, &kernel_values));
            const later: u32 = @bitCast(conv_dot(&extended, columns, channel, 4, &kernel_values));
            if (word(out0, channel) == held) same += 1;
            if (word(out0, channel) != later) next_differs += 1;
        }
        // The recorded output does not move, and the future column is read - by the next token.
        try std.testing.expectEqual(@as(u64, channel_count), same);
        try std.testing.expectEqual(@as(u64, channel_count), next_differs);
    }
    // A column at or before the token does move the output: case 1's state is not zero.
    var drawn: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &drawn);
    var kernel1: [window_values]f32 = undefined;
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel1);
    const out1 = section(1, 16 + window_bytes + kernel_bytes, output_bytes);
    var dropped: u64 = 0;
    var tokenless: u64 = 0;
    for (0..channel_count) |channel| {
        var sum: f32 = 0;
        for (1..taps) |tap| sum += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        const part_bits: u32 = @bitCast(sum);
        if (word(out1, channel) != part_bits) dropped += 1;
        var state: f32 = 0;
        for (0..state_columns) |tap| {
            state += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        }
        const state_bits: u32 = @bitCast(state);
        if (word(out1, channel) != state_bits) tokenless += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), dropped); // the oldest column counts
    try std.testing.expectEqual(@as(u64, channel_count), tokenless); // the token's column too
}

test "the state after is the window's last three columns and not its first three" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel);
    // Case 0 starts from the zero state, so its record says where the new token sits: columns 0, 1
    // and 2 hold that state and column 3 holds the token. The three columns that survive for the
    // next token are therefore the last three, and they end with the token.
    const zero_state = section(0, 16, window_bytes);
    var newest_last: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        const blank = word(zero_state, base) == 0 and word(zero_state, base + 1) == 0 and
            word(zero_state, base + 2) == 0;
        if (blank and word(zero_state, base + 3) != 0) newest_last += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), newest_last);
    // What the next token reads: the last three columns shifted down one slot, plus that token's
    // own value in the slot after them. Reading the first three columns instead moves every
    // channel's output, so the band the record keeps is not a choice nothing can tell apart.
    var tail_moves: u64 = 0;
    var tail_bytes: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        var next_from_tail: f32 = 0;
        var next_from_head: f32 = 0;
        for (0..state_columns) |column| {
            next_from_tail += window[base + 1 + column] * kernel[base + column];
            next_from_head += window[base + column] * kernel[base + column];
        }
        // The new token's term is the same in both readings, so only the state band differs.
        next_from_tail += 1.0 * kernel[base + 3];
        next_from_head += 1.0 * kernel[base + 3];
        const tail_bits: u32 = @bitCast(next_from_tail);
        const head_bits: u32 = @bitCast(next_from_head);
        if (tail_bits != head_bits) tail_moves += 1;
        // The tail is the bytes at elements 4 * j + 1 .. 4 * j + 3, and for every channel of the
        // case that drew its state they are not the bytes at 4 * j .. 4 * j + 2.
        if (!std.mem.eql(u8, bytes_at(base, 1), bytes_at(base, 0))) tail_bytes += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), tail_moves);
    try std.testing.expectEqual(@as(u64, channel_count), tail_bytes);
}

test "the op writes every output the two cases record, bit for bit" {
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel_values);
        split(&window, &state, &token);
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        // Every one of the 128 slots written: the record holds no word with the unwritten bits, so
        // a slot the op left alone would show up in the count below instead of matching by luck.
        var moved: u64 = 0;
        for (0..channel_count) |channel| {
            if (recorded(number, channel) != @as(u32, @bitCast(made[channel]))) moved += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), moved); // 128 channels, every bit equal
    }
}

test "the state the op leaves is every channel's window without its oldest column" {
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    var head_zero: u64 = 0; // case 0 only: its state came in as all-zero words
    var tail_is_token: u64 = 0;
    for (0..2) |number| {
        const window_here = section(number, 16, window_bytes);
        fill(window_here, &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel_values);
        split(&window, &state, &token);
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        // Channel j's three columns hold the words at 4 * j + 1, 4 * j + 2 and 4 * j + 3: each one
        // moved a slot towards the past, and the token took the newest slot.
        var kept: u64 = 0;
        for (0..channel_count) |channel| {
            for (0..state_columns) |column| {
                const left = @as(u32, @bitCast(state[channel * state_columns + column]));
                if (left == word(window_here, channel * taps + 1 + column)) kept += 1;
            }
        }
        try std.testing.expectEqual(@as(u64, state_values), kept); // 384 columns, all of them
        // Case 0 came from the zero state, so the same comparison says which end of the state the
        // token entered: its two oldest columns keep the zero bits they came with and its newest
        // holds the token's own word, which is never zero. A state left where it was, or shifted
        // the other way, fails here.
        if (number == 0) {
            for (0..channel_count) |channel| {
                const oldest = @as(u32, @bitCast(state[channel * state_columns]));
                const middle = @as(u32, @bitCast(state[channel * state_columns + 1]));
                const newest = @as(u32, @bitCast(state[channel * state_columns + 2]));
                if (oldest == 0 and middle == 0) head_zero += 1;
                if (newest == word(window_here, channel * taps + 3) and newest != 0) {
                    tail_is_token += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(u64, channel_count), head_zero);
    try std.testing.expectEqual(@as(u64, channel_count), tail_is_token);
}

test "a state read one column late answers nothing the record holds" {
    // The other reading of the same input section: channel j's state taken as columns 1 to 3, the
    // token's own column included and the oldest column dropped, and the token handed to the op as
    // it is. Every channel then answers a different sum.
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel_values);
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..state_columns) |column| {
            state[channel * state_columns + column] = window[channel * taps + 1 + column];
        }
        token[channel] = window[channel * taps + 3];
    }
    var made: [channel_count]f32 = @splat(unwritten);
    try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
    var agreed: u64 = 0;
    for (0..channel_count) |channel| {
        if (recorded(1, channel) == @as(u32, @bitCast(made[channel]))) agreed += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), agreed);
}

test "a kernel row read in the other tap order answers nothing the record holds" {
    // Both cases with every channel's four taps reversed: the window keeps its order, so the oldest
    // column is multiplied by what was tap 3 and the token by tap 0.
    var window: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        split(&window, &state, &token);
        const rows = section(number, 16 + window_bytes, kernel_bytes);
        for (0..window_values) |element| {
            const channel: u64 = element / taps;
            const tap: u64 = element % taps;
            kernel_values[channel * taps + tap] = value(rows, channel * taps + (taps - 1 - tap));
        }
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        var agreed: u64 = 0;
        for (0..channel_count) |channel| {
            if (recorded(number, channel) == @as(u32, @bitCast(made[channel]))) agreed += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), agreed);
    }
}

test "a case header shorter than its 16 bytes is refused" {
    for ([_]u64{ 1, 15 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
}

test "a case that names an op this framing does not define is refused" {
    // Through the single-case reader, whose `expected` parameter names the kind of the file.
    const foreign = case_header(sample.op_id_mrope, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&foreign, op_id_conv1d),
    );
    const outside = case_header(op_id_conv1d + 1, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&outside, op_id_conv1d),
    );
    // Through the walk, which names the kind in `init`. Each buffer here holds the whole 4 624
    // bytes its header prices, so the id guard answers and not the length guard that follows it.
    var room: [case_bytes]u8 = undefined;
    @memset(&room, 0x5c); // three sections; no guard reads their bytes
    room[0..16].* = foreign;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    room[0..16].* = outside;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    // The file's own id read with the other byte order is a foreign id too.
    var reversed: [case_bytes]u8 = undefined;
    @memcpy(reversed[0..16], conv1d_bin[0..16]);
    std.mem.writeInt(u32, reversed[0..4], 0x0200_0000, .little); // `2` written far-end first
    assert(conv1d_bin[0] == 2); // the id byte sits at the near end of the field
    assert(reversed[3] == 2); // and at the far end here, which reads as 0x0200_0000
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&reversed, op_id_conv1d),
    );
    try std.testing.expectError(error.UnknownOp, drain(&reversed));
    // The real file, walked as the other op this framing defines: it refuses at its first case.
    var other = try sample.OpCases.init(conv1d_bin, sample.op_id_mrope);
    try std.testing.expectError(error.UnknownOp, other.next());
}

test "the conv id is read as the little-endian number it is" {
    // The constant is the first word of the file, read little-endian as the reader reads it.
    try std.testing.expectEqual(op_id_conv1d, std.mem.readInt(u32, conv1d_bin[0..4], .little));
    const magic = [4]u8{ 0x02, 0x00, 0x00, 0x00 };
    try std.testing.expectEqualSlices(u8, &magic, conv1d_bin[0..4]);
    var head: [16]u8 = undefined;
    @memcpy(&head, conv1d_bin[0..16]);
    std.mem.writeInt(u32, head[0..4], 33_554_432, .little); // the same bytes read big-endian
    try std.testing.expectError(error.UnknownOp, sample.read_op_case(&head, op_id_conv1d));
}

test "a case with an empty section is refused" {
    const blanks = [3][3]u32{ .{ 0, 512, 128 }, .{ 512, 0, 128 }, .{ 512, 512, 0 } };
    for (blanks) |counts| {
        const head = case_header(op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            error.EmptyOpCase,
            sample.read_op_case(&head, op_id_conv1d),
        );
        try std.testing.expectError(error.EmptyOpCase, drain(&head));
    }
}

test "a count over its named maximum is refused before it sizes anything" {
    const over = [3][3]u32{ .{ 99_585, 512, 128 }, .{ 512, 513, 128 }, .{ 512, 512, 99_073 } };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, TooManyOpOutputValues };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.TooManyOpOutputValues,
    };
    for (over, 0..) |counts, i| {
        const head = case_header(op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "a header that trips two guards answers the guard that comes first" {
    const pairs = [3][4]u32{
        .{ op_id_conv1d, 99_585, 513, 128 },
        .{ op_id_conv1d, 512, 513, 99_073 },
        .{ op_id_conv1d, 99_585, 0, 128 },
    };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, EmptyOpCase };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.EmptyOpCase,
    };
    for (pairs, 0..) |fields, i| {
        const head = case_header(fields[0], fields[1], fields[2], fields[3]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "the aux limit prices 512 values and refuses the 513th" {
    var at_limit: [case_bytes]u8 = undefined;
    @memcpy(at_limit[0..16], &case_header(op_id_conv1d, 512, 512, 128));
    @memset(at_limit[16..], 0x5c); // three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&at_limit, op_id_conv1d);
    const got = (try walk.next()) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 2_048), got.aux.len); // 512 values priced before a slice
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    // The 513th value, in a 16-byte header: 2 052 bytes this buffer does not hold, so a limit guard
    // below the total length guard would answer `TruncatedOpCase`, and a limit of 513 reads it.
    const one_past = case_header(op_id_conv1d, 512, 513, 128);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        sample.read_op_case(&one_past, op_id_conv1d),
    );
}

test "a file cut inside a case is refused" {
    // A buffer shorter than the case its own header prices: both entry points refuse it.
    for ([_]u64{ 16, 20, 4_623 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
    // A whole case followed by a cut one: the single reader answers the case it has and hands back
    // the tail, so it is the walk that refuses the file.
    const got = try sample.read_op_case(conv1d_bin[0..6_000], op_id_conv1d);
    try std.testing.expectEqual(@as(u64, 6_000 - case_bytes), got.rest.len);
    try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..6_000]));
    var padded: [conv1d_bin.len + 1]u8 = undefined;
    @memcpy(padded[0..conv1d_bin.len], conv1d_bin);
    padded[conv1d_bin.len] = 0; // one byte no case claims, so the walk refuses it
    try std.testing.expectError(error.TruncatedOpCase, drain(&padded));
}

test "the file holds two cases and a third is refused, not walked" {
    var three: [3 * case_bytes]u8 = undefined;
    @memcpy(three[0..conv1d_bin.len], conv1d_bin);
    @memcpy(three[conv1d_bin.len..], section(0, 0, case_bytes));
    var walk = try sample.OpCases.init(&three, op_id_conv1d);
    var walked: u32 = 0;
    while (try walk.next()) |_| walked += 1;
    try std.testing.expectEqual(@as(u32, 3), walked); // `op_case_count_max` values, and it reads
    var doubled: [2 * conv1d_bin.len]u8 = undefined;
    @memcpy(doubled[0..conv1d_bin.len], conv1d_bin);
    @memcpy(doubled[conv1d_bin.len..], conv1d_bin);
    try std.testing.expectError(error.OpCaseCountTooLarge, drain(&doubled));
}

test "the README names the sources and every parameter the case is built from" {
    const needles = [_][]const u8{
        "conv1d.bin",                                                   "ggml_ssm_conv",
        "build_conv_state_at",                                          "blk.0.ssm_conv1d.weight",
        "qwen4exp.cpp:920",                                             "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",                                      "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",                                  "qwen4exp.ssm.inner_size",
        "src/models/qwen4exp.cpp:911",                                  "ggml/src/ggml.c:5666",
        "ggml/src/ggml-cpu/ops.cpp:9741-9750",                          "ggml_silu",
        // The case header this generator writes, as the file's bytes hold it: the first section
        // names the whole 4-column window, not one head's column.
        "element_count, aux_count, output_count} = {2, 512, 512, 128}",
    };
    // The rest of the paragraph's generated numbers: the three section counts the sentence above
    // goes on to state, the window's channel and column counts from the paragraph before it, the
    // state's own columns, and the per-case table row both cases are written with. Each is a
    // separate argument of a generator `printf`, so no tuple of counts ties it to the header.
    const numbers = [_][]const u8{
        "section holds the 512 values of the window ggml read",
        "the second the 512 kernel values of",
        "the third the 128 values ggml wrote",
        "four columns of `128` channels,",
        "the state's `3` columns",
        "| conv1d.bin | ssm_conv | `128` | `4` | `512` | `512` | `f32` |",
    };
    inline for (.{ needles, numbers }) |list| {
        for (list) |needle| {
            if (std.mem.indexOf(u8, readme, needle) == null) {
                std.debug.print("the README does not name {s}\n", .{needle});
                return error.TestUnexpectedResult;
            }
        }
    }
}
