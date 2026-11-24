//! The SwiGLU golden: the one f32 case of `tests/golden/ops/swiglu.bin`, its gate and up vectors
//! handed to `src/ops/swiglu.zig`, and its output section compared with what ggml wrote there -
//! not bit for bit, because the golden's `exp` is `ggml_v_expf` and this op takes `@exp`, but
//! within a bound on the ulp difference of every single element. The framing of that case is
//! pinned in `ops_test.zig`, and the case table and the helpers this file shares with another op
//! test file are in `compare.zig`, which also embeds the bytes, so nothing here opens a file or
//! reads the model.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers
const swiglu = @import("ops").swiglu; // `build.zig` points this at `src/ops.zig`

const files = compare.files; // this golden is the third file of the table
const swiglu_cases = compare.swiglu_cases;
const f32_values = compare.f32_values; // the helpers an op test file besides this one needs
const unwritten = compare.unwritten;

// The largest difference this op is allowed against its golden case, in f32 ulps per element. The
// golden's `exp` is `ggml_v_expf` of the ggml build `tests/golden/ops/README.md` records, and this
// op takes `@exp`, so the case cannot be pinned bit for bit the way the RMSNorm case is. Measured
// with `src/ops/swiglu.zig` on the one case of `swiglu.bin`: 12 of its 640 output values differ,
// the worst of them by 3 ulps at element 585, so the bound leaves one ulp of room and is not a
// bound this port happens to sit at.
const swiglu_ulp_max: u32 = 4;

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, which sorts -max below -1.0 below
/// -0.0, and the whole is read as `i32`, where the most negative float is the most negative key
/// and +max the most positive. The distance between two keys is the number of representable f32
/// values between them, one for -0.0 and +0.0.
fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`. Every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, which puts it over two
/// billion steps from any finite value: an output slot the op left unwritten is never inside the
/// bound.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one element's ulp difference sits inside the bound above. The bound is a
/// tolerance a ported `exp` could retire, so the predicate that applies it is what a test can put
/// on both sides of the bound.
fn within_ulp_bound(difference: u32) bool {
    return difference <= swiglu_ulp_max;
}

/// What one comparison of an op's output against a golden output section reports: the largest ulp
/// difference over its elements, the index of the element that reached it, and how many elements
/// differ at all.
const UlpReport = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `output` holds, element by element. When the worst is past the bound, that element's
/// index, its difference and both bit patterns are printed, which is how a porting
/// difference gets found rather than only counted.
fn worst_ulp_difference(made: []const f32, output: []const u8) UlpReport {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var report: UlpReport = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.worst_ulp > swiglu_ulp_max) {
        const at: u64 = @as(u64, report.worst_index) * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[@intCast(at)..][0..4], .little);
        std.debug.print("swiglu output[{d}] is {x:0>8}, {d} ulps from the golden {x:0>8}\n", .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
            golden_bits,
        });
    }
    return report;
}

test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them" {
    // Steps away from 1.0, whose bits are 0x3f80_0000 and whose ulp is 2^-23: the distance is a
    // count of representable values, so the value four steps up is 4 away and five steps up is 5.
    const one: f32 = 1.0;
    const one_up: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const one_up_four: f32 = @bitCast(@as(u32, 0x3f80_0004));
    const one_up_five: f32 = @bitCast(@as(u32, 0x3f80_0005));
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, one_up));
    try std.testing.expectEqual(@as(u32, 4), ulp_difference(one, one_up_four));
    try std.testing.expectEqual(@as(u32, 5), ulp_difference(one, one_up_five));
    // The sign of a zero costs one step, and one step of the sign bit is what the bound therefore
    // tolerates between -0.0 and +0.0; the two ends of the f32 range are 4 278 190 079 steps
    // apart, which is why an unwritten slot (a NaN) or a wrong exponent is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expectEqual(@as(u32, 2_147_483_648), ulp_difference(nan, 0.0));
    // The bound on both sides of itself: the largest difference the case is allowed is inside it,
    // and one ulp more is not. A bound constant moved by one ulp would let a worse port through,
    // and nothing else in this file reads the constant.
    assert(within_ulp_bound(4)); // four ulps is the bound itself, and it fits
    assert(!within_ulp_bound(5)); // and five is past it
}

test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound" {
    // `swiglu.bin`, the third of the three files: its one case names f32, so all three of its
    // sections cost 4 bytes per element, and the gate and up vectors are each as long as the
    // output row - the shape `swiglu` asserts of its three slices.
    const file = files[2];
    var gate: [sample.case_vector_elements_max]f32 = undefined;
    var up: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The gate vector is operand `a` and the up vector operand `b`, the order `swiglu.c` writes
        // the two halves in, and both are `one.vector_elements` long.
        const gate_start: u64 = position + sample.case_header_bytes;
        const up_start: u64 = gate_start + one.tensor_bytes;
        const output_start: u64 = up_start + one.vector_bytes;
        f32_values(file.bytes[gate_start..][0..one.tensor_bytes], gate[0..one.vector_elements]);
        f32_values(file.bytes[up_start..][0..one.vector_bytes], up[0..one.vector_elements]);
        swiglu(
            made[0..one.vector_elements],
            gate[0..one.vector_elements],
            up[0..one.vector_elements],
        );
        const report = worst_ulp_difference(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        );
        // Every element of the case, not an average over it: the worst element of the 640 sits 3
        // ulps from ggml's value, at element 585, and 12 of the 640 differ at all. Those two
        // numbers are what this port reaches with `@exp`; the bound of 4 is what the task pins.
        assert(within_ulp_bound(report.worst_ulp));
        try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
        try std.testing.expectEqual(@as(u32, 12), report.differing_elements);
        // The element the two comments above name, and the element whose index the failure print
        // of `worst_ulp_difference` reports. The pin says the report points at that element and
        // not at whichever element its scan last looked at.
        try std.testing.expectEqual(@as(u32, 585), report.worst_index);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    // Every SwiGLU case of the file ran: the walk stopped exactly where the table says the file
    // ends, and it handed out one case per table row.
    try std.testing.expectEqual(@as(u32, swiglu_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

test "the worst-ulp report names the first element of a tie at the worst difference" {
    // The one case of `swiglu.bin` has exactly one element 3 ulps from ggml's value, so its scan
    // order is invisible there: `>` and `>=` both answer 585. Here two elements sit 3 ulps out, the
    // first at index 0, and the report must name that one - the element the failure print of
    // `worst_ulp_difference` names, and the one a porting fix would go and look at.
    const unit: u32 = @bitCast(@as(f32, 1.0));
    const off: u32 = unit + 3; // 3 ulps from 1.0, the same sign and exponent
    var golden: [12]u8 = undefined;
    std.mem.writeInt(u32, golden[0..4], off, .little); // 1.0 is 3 ulps from it
    std.mem.writeInt(u32, golden[4..8], unit, .little); // and the value 3 ulps away is 3 from it
    std.mem.writeInt(u32, golden[8..12], unit, .little); // the third element agrees with the golden
    const made = [_]f32{ @bitCast(unit), @bitCast(off), @bitCast(unit) };
    const report = worst_ulp_difference(&made, &golden);
    try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
    try std.testing.expectEqual(@as(u32, 2), report.differing_elements);
    try std.testing.expectEqual(@as(u32, 0), report.worst_index);
}
