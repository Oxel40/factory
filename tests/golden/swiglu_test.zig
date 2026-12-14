//! The SwiGLU golden: the one f32 case of `tests/golden/ops/swiglu.bin`, its gate and up vectors
//! handed to `src/ops/swiglu.zig`, and its output section compared with what ggml wrote there -
//! not bit for bit, because the golden's `exp` is `ggml_v_expf` and this op takes `@exp`, but
//! within a bound on the ulp difference of every single element. The framing of that case is
//! pinned in `ops_test.zig`, and the case table and the helpers this file shares with another op
//! test file are in `compare.zig`, which also embeds the bytes, so nothing here opens a file or
//! reads the model.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig");
const compare = @import("compare.zig");
const swiglu = @import("ops").swiglu; // `build.zig` points this at `src/ops.zig`

const files = compare.files;
const swiglu_cases = compare.swiglu_cases;
const f32_values = compare.f32_values;
const unwritten = compare.unwritten;
const ulp_difference = compare.ulp_difference;
const worst_ulp_difference = compare.worst_ulp_difference;
const Report = compare.Report;

// The largest difference this op is allowed against its golden case, in f32 ulps per element. The
// golden's `exp` is `ggml_v_expf` of the ggml build `tests/golden/ops/README.md` records, and this
// op takes `@exp`, so the case cannot be pinned bit for bit the way the RMSNorm case is.
const swiglu_ulp_max: u32 = 4;

test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them" {
    const one: f32 = 1.0;
    const one_up: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const one_up_four: f32 = @bitCast(@as(u32, 0x3f80_0004));
    const one_up_five: f32 = @bitCast(@as(u32, 0x3f80_0005));
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, one_up));
    try std.testing.expectEqual(@as(u32, 4), ulp_difference(one, one_up_four));
    try std.testing.expectEqual(@as(u32, 5), ulp_difference(one, one_up_five));
    try std.testing.expect(ulp_difference(one, one_up_four) <= swiglu_ulp_max);
    try std.testing.expect(!(ulp_difference(one, one_up_five) <= swiglu_ulp_max));
}

test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound" {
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
        const output_start: u64 = up_start + one.vector_bytes + one.vec_dot_bytes;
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
        assert(report.worst_ulp <= swiglu_ulp_max);
        try std.testing.expectEqual(@as(u32, 0), report.worst_ulp);
        try std.testing.expectEqual(@as(u32, 0), report.differing_elements);
        try std.testing.expectEqual(@as(u32, 0), report.worst_index); // no element has a worst
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.vec_dot_bytes + one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, swiglu_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
