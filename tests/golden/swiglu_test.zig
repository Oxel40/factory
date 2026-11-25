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
const ulp_difference = compare.ulp_difference; // the ulp harness of the whole golden area
const worst_ulp_difference = compare.worst_ulp_difference;
const Report = compare.Report;

// The largest difference this op is allowed against its golden case, in f32 ulps per element. The
// golden's `exp` is `ggml_v_expf` of the ggml build `tests/golden/ops/README.md` records, and this
// op takes `@exp`, so the case cannot be pinned bit for bit the way the RMSNorm case is. Measured
// with `src/ops/swiglu.zig` on the one case of `swiglu.bin`: 12 of its 640 output values differ,
// the worst of them by 3 ulps at element 585, so the bound leaves one ulp of room and is not a
// bound this port happens to sit at.
const swiglu_ulp_max: u32 = 4;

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
    // The bound on both sides of itself, measured against the distance function the op test
    // actually judges itself by: four ulps is the bound itself and fits, five is past it. A bound
    // constant moved by one ulp would let a worse port through, and nothing else reads it.
    try std.testing.expect(ulp_difference(one, one_up_four) <= swiglu_ulp_max);
    try std.testing.expect(!(ulp_difference(one, one_up_five) <= swiglu_ulp_max));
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
        assert(report.worst_ulp <= swiglu_ulp_max); // inside the bound this file names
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
