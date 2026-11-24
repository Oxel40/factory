//! The RMSNorm golden: the one f32 case of `tests/golden/ops/rms_norm.bin`, its two operand
//! sections handed to `src/ops/rms_norm.zig`, and its output section compared bit for bit with
//! what ggml wrote there. The framing of that case - what its header declares and what each of
//! its sections costs - is pinned in `ops_test.zig`; the case table and the comparison helpers
//! this file calls are in `compare.zig`, so this file holds the comparison and nothing else. That
//! file embeds the bytes, so nothing here opens a file or reads the model.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers
const rms_norm = @import("ops").rms_norm; // `build.zig` points this at `src/ops.zig`

const ops_readme: []const u8 = @embedFile("ops/README.md"); // the record of the run that wrote it

const files = compare.files; // this golden is the first file of the table
const rms_norm_cases = compare.rms_norm_cases;
const f32_values = compare.f32_values; // the helpers an op test file besides this one needs
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

// The epsilon the RMSNorm golden was computed with: `README.md` records it as the f32 the model's
// metadata holds under `qwen4exp.attention.layer_norm_rms_epsilon`, written 9.99999997e-07, which
// is the f32 0x3586_37bd. An op case's header carries no epsilon of its own, so the op is handed
// the value `rms_norm.c` handed ggml, and the golden's output is what that value produced. The test
// below reads that recorded value back out of the README and compares bits, because nothing else
// in this file can say whether the constant moved.
const rms_norm_epsilon: f32 = 9.99999997e-07;

/// Test helper: the epsilon the generated record states for this case, as the f32 its decimal
/// spelling parses to. The record is `ops/README.md`, the stdout of the run that wrote
/// `ops/rms_norm.bin`; its one `Epsilon: ` line is under `## Model metadata and inputs`, the
/// section that lists what the run read out of the shard, and it holds the `%.9g` the generator
/// printed for the f32 the model's metadata carries.
fn recorded_epsilon() !f32 {
    const open: []const u8 = "Epsilon: `";
    const heading: []const u8 = "## Model metadata and inputs";
    assert(std.mem.count(u8, ops_readme, open) == 1); // one epsilon in the whole record
    const found = std.mem.indexOf(u8, ops_readme, open); // the one line, or null
    assert(found != null); // precondition: the record states an epsilon at all
    assert(std.mem.indexOf(u8, ops_readme[0..found.?], heading) != null); // stated in that section
    const value: []const u8 = ops_readme[found.? + open.len ..];
    const close = std.mem.indexOfScalar(u8, value, '`');
    assert(close != null); // the spelled value is closed by its own backquote
    return try std.fmt.parseFloat(f32, value[0..close.?]);
}

test "the epsilon handed to the op is the one the generated record states" {
    // The golden's output is insensitive to this parameter for this row - `epsilon / mean` is
    // around 3e-12 against values around a thousand, four variants of it measured in the plan - so
    // no comparison of the op's output with the output section can fail for a changed epsilon.
    // Bits, not values, so that a different f32 with the same shortest spelling is refused.
    const recorded: f32 = try recorded_epsilon();
    try std.testing.expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)));
}

test "the RMSNorm op reproduces the output of its golden case bit for bit" {
    // `rms_norm.bin`, the first of the three: its one case names f32, so `Cases.init` refuses the
    // file unless every case is f32, and its element count is inside the limit that makes the three
    // buffers below long enough for whatever the header declares.
    const file = files[0];
    var weight: [sample.case_vector_elements_max]f32 = undefined;
    var vector: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The weight vector is operand `a` and the vector being normalized operand
        // `b`, the order `rms_norm.c` writes them in. All three sections are f32, so
        // each costs 4 bytes per element.
        const weight_start: u64 = position + sample.case_header_bytes;
        const vector_start: u64 = weight_start + one.tensor_bytes;
        const output_start: u64 = vector_start + one.vector_bytes;
        f32_values(file.bytes[weight_start..][0..one.tensor_bytes], weight[0..one.vector_elements]);
        f32_values(file.bytes[vector_start..][0..one.vector_bytes], vector[0..one.vector_elements]);
        rms_norm(
            made[0..one.vector_elements],
            vector[0..one.vector_elements],
            weight[0..one.vector_elements],
            rms_norm_epsilon,
        );
        try std.testing.expectEqual(@as(u32, 0), count_differences(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        ));
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    // Every RMSNorm case of the file ran: the walk stopped exactly where the table says the file
    // ends, and it handed out one case per table row.
    try std.testing.expectEqual(@as(u32, rms_norm_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
