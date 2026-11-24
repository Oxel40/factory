//! The MoE router golden of `tests/golden/ops/router.bin`, read through the second op framing of
//! `tests/golden/sample.zig`. The file holds two cases of one gating: the expert logits of a token
//! drawn from the model's own router weight tensor, and a crafted ladder tied at the top-10
//! boundary. Each case records the 512 f32 logits, the 10 i32 expert ids `ggml_argsort_top_k`
//! puts first, and the 10 f32 weights `ggml_div` gave them.
//!
//! Nothing here computes the gating: every number below is a byte of the file, and the only
//! arithmetic is the check that the recorded output follows from the recorded logits. The bytes
//! come from `tests/golden/gen/run.sh`, and the README it writes names the two cases, the six
//! ggml calls, and which of the two tied experts this run kept.
const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig");

const router_bin = @embedFile("ops/router.bin");

/// Experts the router scores, and how many of them the gating keeps. Units: experts. The counts
/// the metadata gives (`qwen4exp.expert_count`, `qwen4exp.expert_used_count`) and the three counts
/// each case's header declares.
const expert_count: u32 = 512;
const experts_used: u64 = 10;
/// One case of the file: 16 bytes of header, 512 f32 logits, 10 i32 ids and 10 f32 weights, and
/// no padding, because that total is already a multiple of the framing's 16-byte alignment.
const case_bytes: u64 = 2_144;
/// Bytes of one `i32` of the expert id section. Units: bytes. The two f32 sections of the same
/// case are priced by `sample.zig`'s public `f32_bytes_per_element`; this width is the copy of the
/// `i32` width that module keeps private.
const id_bytes: u64 = 4;

/// The logit the crafted case ties: experts 9 and 10 both hold `7.75f`. Units: an f32 bit pattern,
/// so the equality of the two logits is checked as bytes and not as a decimal.
const tied_logit: u32 = 0x40F80000;
const tied_first: i32 = 9;
const tied_second: i32 = 10;
/// The crafted ladder, as `router_crafted_logits` builds it and as the README of the same run
/// describes it. Units: logits.
const ladder_top: f32 = 10; // expert 0
const ladder_step: f32 = 0.25; // experts 0 through 8 step down by this
const ladder_low: f32 = 7.5; // expert 11
const ladder_tail_step: f32 = 0.01; // experts 11 and above step down by this
const ladder_tied: f32 = 7.75; // experts 9 and 10 hold exactly this
const ladder_last_above: u64 = 8; // the last expert above the tied pair

/// One case of the file, as bytes and as values. The byte ranges are absolute in `router_bin`; the
/// sums are one per section of the case, each `sample.checksum` over that section alone, so a
/// byte that moved in one section names the section it moved in.
const Case = struct {
    input_from: u64,
    input_to: u64,
    aux_from: u64,
    aux_to: u64,
    output_from: u64,
    output_to: u64,
    input_sum: u64,
    aux_sum: u64,
    output_sum: u64,
    ids: [experts_used]i32,
    weights: [experts_used]f32,
};

/// The two cases, measured from the file `tests/golden/gen/run.sh` wrote.
const cases = [_]Case{
    .{
        .input_from = 16,
        .input_to = 2064,
        .aux_from = 2064,
        .aux_to = 2104,
        .output_from = 2104,
        .output_to = 2144,
        .input_sum = 0x76468C58F7AC6270,
        .aux_sum = 0x286456819F975C95,
        .output_sum = 0x0CC7B8298EBAE55F,
        .ids = .{ 322, 35, 176, 374, 140, 130, 500, 71, 280, 417 },
        .weights = .{
            0.16416111588478088, 0.14294739067554474, 0.12478740513324738, 0.11609368771314621,
            0.09227695316076279, 0.07879491150379181, 0.07467948645353317, 0.06981588900089264,
            0.06874515116214752, 0.06769797950983047,
        },
    },
    .{
        .input_from = 2160,
        .input_to = 4208,
        .aux_from = 4208,
        .aux_to = 4248,
        .output_from = 4248,
        .output_to = 4288,
        .input_sum = 0x896267345D9BCCCB,
        .aux_sum = 0x43633E3FF0F885B4,
        .output_sum = 0x0ED5267B8B10E2CE,
        .ids = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 },
        .weights = .{
            0.24098007380962372,  0.18767547607421875,  0.14616179466247559,  0.11383092403411865,
            0.0886516198515892,   0.06904194504022598,  0.053769923746585846, 0.04187605902552605,
            0.032613106071949005, 0.025399113073945045,
        },
    },
};

/// `sample.checksum` over the whole file: one number for every byte of it, header and padding
/// included, so a flipped byte anywhere moves something the tests compare.
const file_sum: u64 = 0x5ACD7D372FAF29F6;

/// The sums the README of the same run prints after each case, "Their weights sum to". Units:
/// none. They are the ten recorded weights added in the order the gating puts them, and the
/// README prints them to nine significant digits, so the comparison carries that rounding.
const readme_weight_sums = [_]f64{ 0.99999997, 1.00000004 };

/// The `at`th logit of an operand section, as the f32 whose little-endian bits the bytes hold.
fn logit_at(input: []const u8, at: u64) f32 {
    assert(at < expert_count);
    const from = at * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, input[from..][0..4], .little));
}

/// The `at`th expert id of a position section.
fn id_at(aux: []const u8, at: u64) i32 {
    assert(at < experts_used);
    return std.mem.readInt(i32, aux[at * id_bytes ..][0..4], .little);
}

/// The `at`th weight of an output section.
fn weight_at(output: []const u8, at: u64) f32 {
    assert(at < experts_used);
    const from = at * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, output[from..][0..4], .little));
}

/// The weight the gating's division gives the expert in `slot`, recomputed from the two input
/// sections: the softmax over the ten kept ids of `logits`, divided by the sum of those ten. Units:
/// none. The exponential is shifted by the highest kept logit, which leaves every quotient the
/// same and keeps the sum away from an overflow.
fn kept_weight(logits: []const u8, aux: []const u8, slot: u64) f32 {
    assert(slot < experts_used);
    var highest: f32 = logit_at(logits, @intCast(@max(id_at(aux, 0), 0)));
    for (0..experts_used) |at| {
        const value = logit_at(logits, @intCast(id_at(aux, at)));
        highest = @max(highest, value);
    }
    const shift: f64 = @as(f64, highest);
    var total: f64 = 0;
    for (0..experts_used) |at| {
        const value: f64 = @as(f64, logit_at(logits, @intCast(id_at(aux, at))));
        total += std.math.exp(value - shift);
    }
    assert(total > 0);
    const own: f64 = @as(f64, logit_at(logits, @intCast(id_at(aux, slot))));
    return @floatCast(std.math.exp(own - shift) / total);
}

/// The ten recorded weights of a case, added in the order the gating puts them, which is the order
/// the README adds them in. Units: none.
fn recorded_weight_sum(output: []const u8) f64 {
    assert(output.len == experts_used * sample.f32_bytes_per_element); // one f32 per kept expert
    var total: f64 = 0;
    for (0..experts_used) |at| {
        total += @as(f64, weight_at(output, at));
    }
    return total;
}

comptime {
    // The file is two cases of 2 144 bytes, and both declare the same three counts.
    assert(router_bin.len == 4_288);
    assert(cases.len == 2);
    assert(router_bin.len == cases.len * case_bytes);
    for (cases, 0..) |record, index| {
        const header = router_bin[index * case_bytes ..][0..sample.op_header_bytes];
        assert(std.mem.readInt(u32, header[0..4], .little) == sample.op_id_router);
        assert(std.mem.readInt(u32, header[4..8], .little) == expert_count);
        assert(std.mem.readInt(u32, header[8..12], .little) == experts_used);
        assert(std.mem.readInt(u32, header[12..16], .little) == experts_used);
        // The three sections of the case are back to back and priced by their counts.
        const logits_bytes: u64 = @as(u64, expert_count) * sample.f32_bytes_per_element;
        const weights_bytes: u64 = experts_used * sample.f32_bytes_per_element;
        assert(record.input_to - record.input_from == logits_bytes);
        assert(record.aux_to - record.aux_from == experts_used * id_bytes);
        assert(record.output_to - record.output_from == weights_bytes);
        assert(record.aux_from == record.input_to);
        assert(record.output_from == record.aux_to);
    }
    // The second case begins where the first ends, and the two tied logits are experts 9 and 10 of
    // the crafted ladder.
    assert(cases[1].input_from - sample.op_header_bytes == cases[0].output_to);
    assert(logit_at(router_bin[cases[1].input_from..cases[1].input_to], 9) == ladder_tied);
}

test "the file walks as two cases and each section is where the byte map says" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    var covered: u64 = 0;
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const at = @as(u64, @intFromPtr(got.input.ptr) - @intFromPtr(router_bin.ptr));
        assert(at == record.input_from); // the operand section is the file's own logits
        assert(@intFromPtr(got.aux.ptr) - @intFromPtr(router_bin.ptr) == record.aux_from);
        assert(@intFromPtr(got.output.ptr) - @intFromPtr(router_bin.ptr) == record.output_from);
        assert(got.input.len == record.input_to - record.input_from);
        assert(got.aux.len == record.aux_to - record.aux_from);
        assert(got.output.len == record.output_to - record.output_from);
        covered += sample.op_header_bytes + got.input.len + got.aux.len + got.output.len;
    }
    assert(covered == router_bin.len); // the two cases cover the file, padding and all
    assert(try walk.next() == null);
    assert(walk.rest.len == 0);
}

test "the two cases hold different logits and the same expert count, each finite" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    const first = try walk.next() orelse return error.TestUnexpectedResult;
    const second = try walk.next() orelse return error.TestUnexpectedResult;
    assert(!std.mem.eql(u8, first.input, second.input)); // model logits, then the crafted ladder
    assert(!std.mem.eql(u8, first.aux, second.aux)); // and two different sets of ids
    assert(first.input.len == @as(u64, expert_count) * sample.f32_bytes_per_element);
    for ([_]([]const u8){ first.input, second.input }) |input| {
        for (0..expert_count) |at| {
            assert(std.math.isFinite(logit_at(input, at))); // no NaN, no infinity: all_finite
        }
    }
    try std.testing.expectEqual(@as(u32, expert_count), first.element_count);
    try std.testing.expectEqual(@as(u32, expert_count), second.element_count);
    try std.testing.expectEqual(@as(u32, 10), first.aux_count);
    try std.testing.expectEqual(@as(u32, 10), second.aux_count);
    try std.testing.expectEqual(@as(u32, 10), first.output_count);
    try std.testing.expectEqual(@as(u32, 10), second.output_count);
}

/// The ten ids of a case, in the order the gating puts them.
fn ids_of(aux: []const u8) [experts_used]i32 {
    assert(aux.len == experts_used * id_bytes); // the section the header priced
    var ids: [experts_used]i32 = undefined;
    for (0..experts_used) |at| ids[@intCast(at)] = id_at(aux, at);
    return ids;
}

/// Whether `id` is one of `ids`. Units: none. Ten ids, so the scan is shorter than a table of 512.
fn is_kept(ids: [experts_used]i32, id: i32) bool {
    for (ids) |one| if (one == id) return true;
    return false;
}

/// A case header of the second framing: the four `u32` the framing writes, little-endian.
fn header_bytes(id: u32, elements: u32, aux: u32, output: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    assert(bytes.len == sample.op_header_bytes);
    assert(id == sample.op_id_mrope or id == sample.op_id_router); // one of the framing's two ids
    std.mem.writeInt(u32, bytes[0..4], id, .little);
    std.mem.writeInt(u32, bytes[4..8], elements, .little);
    std.mem.writeInt(u32, bytes[8..12], aux, .little);
    std.mem.writeInt(u32, bytes[12..16], output, .little);
    return bytes;
}

test "every kept id is an expert, kept once, and the id bytes are the table's ids" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const ids = ids_of(got.aux);
        for (ids) |id| {
            try std.testing.expect(id >= 0); // an expert number, never a negative index
            try std.testing.expect(id < @as(i32, @intCast(expert_count)));
            assert(is_kept(ids, id)); // each id of the section is one of the ten
        }
        for (0..experts_used) |first| {
            for (first + 1..experts_used) |second| assert(ids[first] != ids[second]); // kept once
        }
        for (0..experts_used) |at| {
            try std.testing.expectEqual(record.ids[@intCast(at)], id_at(got.aux, at));
        }
        assert(id_at(got.aux, 0) != id_at(got.aux, experts_used - 1)); // not ten of one expert
    }
}

test "the weight bytes are the table's weights, in the order the gating puts them" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        for (0..experts_used) |at| {
            const value = weight_at(got.output, at);
            try std.testing.expectEqual(record.weights[@intCast(at)], value);
            assert(value > 0); // a softmax probability over a positive sum
            assert(value <= 1);
            if (at + 1 < experts_used) {
                assert(value >= weight_at(got.output, at + 1)); // divided once, so the order stands
            }
        }
    }
}

test "the crafted case's logits are the ladder its README describes" {
    const input = router_bin[cases[1].input_from..cases[1].input_to];
    for (0..ladder_last_above + 1) |expert| {
        const step: f32 = @floatFromInt(expert);
        const want = ladder_top - step * ladder_step;
        try std.testing.expectApproxEqAbs(want, logit_at(input, expert), 1e-6);
    }
    assert(logit_bits(input, tied_first) == logit_bits(input, tied_second));
    assert(logit_bits(input, tied_first) == tied_logit);
    // The tie sits just past the top of the ladder: the pair at `ladder_last_above + 1` and
    // `+ 2` holds one bit pattern, and the next expert down the tail does not.
    assert(logit_bits(input, ladder_last_above + 1) == logit_bits(input, ladder_last_above + 2));
    assert(logit_bits(input, ladder_last_above + 2) != logit_bits(input, ladder_last_above + 3));
    for (ladder_tail_first..expert_count) |expert| {
        const back: f32 = @floatFromInt(expert - ladder_tail_first);
        const want = ladder_low - back * ladder_tail_step;
        try std.testing.expectApproxEqAbs(want, logit_at(input, expert), 1e-6);
    }
    // The tail keeps its values apart: experts 274 and 276 are two tail indices apart, so their
    // logits differ by 2 x `ladder_tail_step` = 0.02 and hold different bit patterns.
    assert(logit_bits(input, 274) != logit_bits(input, 276));
    assert(logit_at(input, 274) > logit_at(input, 276));
}

const ladder_tail_first: u64 = 11;

test "the crafted case's tie: one of the pair is kept, the other is dropped" {
    const input = router_bin[cases[1].input_from..cases[1].input_to];
    const ids = ids_of(router_bin[cases[1].aux_from..cases[1].aux_to]);
    assert(logit_bits(input, tied_first) == tied_logit);
    assert(logit_bits(input, tied_second) == tied_logit);
    var kept_pair: u32 = 0;
    for (ids) |id| kept_pair += @intFromBool(id == tied_first or id == tied_second);
    assert(kept_pair == 1); // the boundary falls inside the pair, and one of them is kept
    assert(ids[9] == tied_first); // this run's `std::sort` kept expert 9, as the README records
    assert(!is_kept(ids, tied_second));
    for (0..ladder_last_above + 1) |at| {
        try std.testing.expectEqual(@as(i32, @intCast(at)), ids[at]); // the ladder's own order
    }
}

test "the model case's ids are not the ladder's and its logits are not either" {
    const model_input = router_bin[cases[0].input_from..cases[0].input_to];
    const crafted_input = router_bin[cases[1].input_from..cases[1].input_to];
    const model_ids = ids_of(router_bin[cases[0].aux_from..cases[0].aux_to]);
    assert(logit_bits(model_input, 0) != logit_bits(crafted_input, 0));
    assert(model_ids[0] != 0); // the model's top expert is not expert 0
    var ascending: u32 = 0;
    for (0..experts_used - 1) |at| ascending += @intFromBool(model_ids[at] < model_ids[at + 1]);
    assert(ascending < experts_used - 1); // the crafted ids rise by expert; these do not
    assert(model_ids[0] > model_ids[1]); // and its top two are out of expert order
    assert(logit_bits(model_input, 322) != logit_bits(model_input, 35)); // its top two differ
    assert(logit_bits(model_input, 500) != logit_bits(model_input, 417)); // and so do its last two
}

test "each case's weights follow from that case's own logits and ids" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        for (0..experts_used) |at| {
            const made = kept_weight(got.input, got.aux, at);
            try std.testing.expectApproxEqAbs(weight_at(got.output, at), made, 1e-6);
            assert(std.math.isFinite(made)); // the shift kept the exponential off an overflow
            assert(record.ids[@intCast(at)] == id_at(got.aux, at)); // the table's id, in its slot
        }
    }
}

test "keeping the other tied expert of the crafted case would give the same last weight" {
    const crafted_start: u64 = cases[1].input_from - sample.op_header_bytes;
    const got = try sample.read_op_case(router_bin[crafted_start..], sample.op_id_router);
    var swapped: [experts_used * id_bytes]u8 = undefined;
    for (0..experts_used) |at| {
        const id: i32 = if (at == experts_used - 1) tied_second else @intCast(at);
        std.mem.writeInt(i32, swapped[at * id_bytes ..][0..4], id, .little);
    }
    assert(id_at(&swapped, 9) == tied_second);
    assert(id_at(got.case.aux, 9) == tied_first); // the file kept one, this input the other
    const kept_as_written = weight_at(got.case.output, 9);
    const swapped_weight = kept_weight(got.case.input, &swapped, 9);
    try std.testing.expectApproxEqAbs(kept_as_written, swapped_weight, 1e-6);
}

test "the sum of each case's weights is the sum its README prints" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    for (readme_weight_sums) |printed| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const total = recorded_weight_sum(got.output);
        try std.testing.expectApproxEqAbs(total, printed, 1e-7);
        assert(total > 0.999); // divided by their own sum, so the ten weights make one
        assert(total < 1.001);
    }
}

test "the kept experts are the ten highest logits of their own case" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    for (cases) |_| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const ids = ids_of(got.aux);
        const tenth = logit_at(got.input, @intCast(ids[experts_used - 1]));
        var above_the_tenth: u32 = 0;
        for (0..expert_count) |expert| {
            const id: i32 = @intCast(expert);
            if (is_kept(ids, id)) continue;
            above_the_tenth += @intFromBool(logit_at(got.input, expert) > tenth);
        }
        assert(above_the_tenth == 0); // nothing outside the ten outranks the tenth
        for (0..experts_used - 1) |at| {
            const before = logit_at(got.input, @intCast(ids[at]));
            const after = logit_at(got.input, @intCast(ids[at + 1]));
            assert(before >= after); // arrival order is logit order
        }
    }
}

test "a cut router file is refused before any section is sliced" {
    // A header that is not whole, a whole header with no section, and a case cut at each of the
    // three section boundaries: each cut answers before any section is sliced.
    for ([_]u64{ 8, 16, 200, 2064, 2104 }) |end| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(router_bin[0..end], sample.op_id_router),
        );
    }
    // A whole case without its last weight: the header prices 40 bytes of output, the buffer
    // holds 39, and the walk refuses instead of slicing past the end.
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.read_op_case(router_bin[0..2_143], sample.op_id_router),
    ); // the first case without its last weight
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.read_op_case(router_bin[2_144..3_000], sample.op_id_router),
    ); // the second case, cut inside its logits
    const whole = try sample.read_op_case(router_bin, sample.op_id_router);
    assert(whole.case.input.len == @as(u64, expert_count) * sample.f32_bytes_per_element);
    assert(whole.rest.len == case_bytes); // the walk stops at the second case's header
    // No bytes at all: the walk's own entry point refuses, so no walk hands out zero cases.
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.OpCases.init("", sample.op_id_router),
    );
}

test "a header that is not a router case is refused before its counts are measured" {
    const as_mrope = header_bytes(sample.op_id_mrope, expert_count, 10, 10);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&as_mrope, sample.op_id_router),
    );
    // The file itself, asked for by the rope id, its header only: had a count guard come first, the
    // 16-byte buffer would answer `TruncatedOpCase`, so `UnknownOp` pins the id guard above them.
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(router_bin[0..sample.op_header_bytes], sample.op_id_mrope),
    );
    // The same refusal through the walk, whose own entry point only refuses an empty buffer.
    var as_rope_file = try sample.OpCases.init(router_bin, sample.op_id_mrope);
    try std.testing.expectError(error.UnknownOp, as_rope_file.next());
    const as_router = header_bytes(sample.op_id_router, expert_count, 10, 10);
    // The same id field read with the other byte order: the router's `1` is the little-endian bytes
    // `01 00 00 00`, and a header holding `0x01000000` is those four bytes reversed. A reader that
    // read the id field big-endian would take this header for a router case, so it is refused too.
    var id_reversed: [16]u8 = as_router;
    std.mem.writeInt(u32, id_reversed[0..4], 0x0100_0000, .little);
    assert(as_router[0] == 1); // the file's id byte, at the near end of the field
    assert(id_reversed[3] == 1); // and at the far end here, which reads as `0x01000000`
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&id_reversed, sample.op_id_router),
    );
    var room: [2 * case_bytes]u8 = undefined;
    room[0..16].* = as_router;
    room[16..32].* = as_router;
    const got = try sample.read_op_case(&room, sample.op_id_router);
    assert(got.case.element_count == expert_count);
    assert(got.case.aux_count == 10);
    assert(got.case.output_count == 10);
    assert(got.rest.len == case_bytes); // the second header is a whole second case away
}

test "a router case with an empty section is refused" {
    // One input per term of the empty guard, the other two counts left at the file's real values
    // (512 logits, 10 ids, 10 weights), so an empty section is the only thing to refuse.
    const count_offsets = [_]u64{ 4, 8, 12 }; // element_count, aux_count, output_count
    for (count_offsets) |at| {
        var head: [16]u8 = undefined;
        @memcpy(&head, router_bin[0..sample.op_header_bytes]);
        // The file's own header is nonzero at each of the three offsets, so the header below is
        // empty in exactly one field and keeps the other two counts inside their named limits.
        assert(std.mem.readInt(u32, head[at..][0..4], .little) > 0);
        std.mem.writeInt(u32, head[at..][0..4], 0, .little);
        try std.testing.expectError(
            error.EmptyOpCase,
            sample.read_op_case(&head, sample.op_id_router),
        );
    }
}

test "a router header trips the guard that comes first when it trips two" {
    // Empty and over-large at once: the empty case is the one that is refused.
    const empty = header_bytes(sample.op_id_router, 0, 200, 200);
    try std.testing.expectError(
        error.EmptyOpCase,
        sample.read_op_case(&empty, sample.op_id_router),
    );
    // Over the element limit and over the aux limit at once: elements are priced first.
    const both_elements = header_bytes(sample.op_id_router, 24_577, 200, 200);
    try std.testing.expectError(
        error.TooManyOpElements,
        sample.read_op_case(&both_elements, sample.op_id_router),
    );
    // Over the aux limit and over the output limit at once: aux comes before output.
    const both_aux = header_bytes(sample.op_id_router, 512, 513, 24_577);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        sample.read_op_case(&both_aux, sample.op_id_router),
    );
    const over_output = header_bytes(sample.op_id_router, 512, 10, 24_577);
    try std.testing.expectError(
        error.TooManyOpOutputValues,
        sample.read_op_case(&over_output, sample.op_id_router),
    );
    // At the two count limits the counts pass and the case is priced, so what is left to refuse is
    // the buffer's length; and with the length in hand the sections come out at their bound.
    const elements_at_max = sample.op_element_count_max;
    const aux_at_max = sample.op_aux_count_max;
    const at_the_limits = header_bytes(sample.op_id_router, elements_at_max, aux_at_max, 10);
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.read_op_case(&at_the_limits, sample.op_id_router),
    );
    var room: [100_408]u8 = undefined;
    room[0..16].* = at_the_limits;
    const wide = try sample.read_op_case(&room, sample.op_id_router);
    // 24 576 f32 logits are 98 304 bytes and 512 aux values are 2 048 bytes.
    assert(wide.case.input.len == @as(u64, elements_at_max) * sample.f32_bytes_per_element);
    assert(wide.case.aux.len == @as(u64, aux_at_max) * id_bytes);
    assert(wide.rest.len == 100_408 - 16 - 98_304 - 2_048 - 40);
}

test "the file and each case's three sections carry the checksums they were measured from" {
    try std.testing.expectEqual(file_sum, sample.checksum(router_bin));
    for (cases) |record| {
        const input = router_bin[record.input_from..record.input_to];
        const aux = router_bin[record.aux_from..record.aux_to];
        const output = router_bin[record.output_from..record.output_to];
        try std.testing.expectEqual(record.input_sum, sample.checksum(input));
        try std.testing.expectEqual(record.aux_sum, sample.checksum(aux));
        try std.testing.expectEqual(record.output_sum, sample.checksum(output));
    }
    assert(cases[0].aux_sum != cases[1].aux_sum); // the two cases keep different experts
}

/// The `at`th logit of an operand section, as the raw `u32` bits the file holds, so that two
/// logits can be compared as the bytes they are and not as decimals that approximate each other.
fn logit_bits(input: []const u8, at: u64) u32 {
    assert(at < expert_count);
    const from = at * sample.f32_bytes_per_element;
    return std.mem.readInt(u32, input[from..][0..4], .little);
}

/// The README the same run of `tests/golden/gen/run.sh` wrote beside the file.
const router_readme = @embedFile("ops/README.md");

test "the README records the router's parameters and the calls that produced them" {
    // Each needle is a copy of a line the generator wrote, so a README that dropped a recorded
    // value, or the whole `scale:` or `expert_group_count:` line, fails here: the counts the file
    // is priced by and the two optional keys this model does not carry are the record itself.
    for ([_][]const u8{
        "## MoE router gating",
        "`router.bin`",
        "`512`, `qwen4exp.expert_count`",
        "`10`, `qwen4exp.expert_used_count`",
        "ggml_soft_max",
        "ggml_argsort_top_k",
        "ggml_get_rows",
        "ggml_sum_rows",
        "ggml_clamp",
        "ggml_div",
        "src/llama-graph.cpp:2043-2144",
        "6.10351562e-05",
        "expert_weights_scale is held by no metadata key",
        "expert_group_count: `0`",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, router_readme, needle) != null);
    }
    // The two cases the README describes are the two the file holds.
    var rows: u32 = 0;
    var rest: []const u8 = router_readme;
    while (std.mem.indexOf(u8, rest, "| router.bin | MoE router |")) |hit| {
        rows += 1;
        rest = rest[hit + 1 ..];
    }
    assert(rows == cases.len); // one table row per case of the file
}

test "the README's slot lines and tie paragraph name the experts the bytes hold" {
    for (cases) |record| {
        const aux = router_bin[record.aux_from..record.aux_to];
        for (0..experts_used) |at| {
            var printed: [48]u8 = undefined;
            const line = try std.fmt.bufPrint(&printed, "slot {d}: expert `{d}`,", .{
                at, id_at(aux, at),
            });
            assert(std.mem.indexOf(u8, router_readme, line) != null);
        }
    }
    // The paragraph about the tie says which of the pair this run kept; the id bytes say the same.
    assert(std.mem.indexOf(u8, router_readme, "experts `9` and `10` both hold the logit") != null);
    assert(std.mem.indexOf(u8, router_readme, "kept expert `9`") != null);
    assert(std.mem.indexOf(u8, router_readme, "dropped expert `10`") != null);
    assert(id_at(router_bin[cases[1].aux_from..cases[1].aux_to], 9) == tied_first);
}

test "a router file with a case after the last one is refused" {
    var twice: [2 * router_bin.len]u8 = undefined;
    @memcpy(twice[0..router_bin.len], router_bin);
    @memcpy(twice[router_bin.len..], router_bin);
    var walk = try sample.OpCases.init(&twice, sample.op_id_router);
    // The framing's own case limit is `op_case_count_max`, and it fires before the next header is
    // read, so the junk after the last allowed case answers the limit and not a short read.
    for (0..sample.op_case_count_max) |_| _ = try walk.next();
    try std.testing.expectError(error.OpCaseCountTooLarge, walk.next());
    // Two whole cases and one header more: the walk hands out the two and refuses the header.
    var extra: [2 * case_bytes + 16]u8 = undefined;
    @memcpy(extra[0..router_bin.len], router_bin);
    @memcpy(extra[router_bin.len..], router_bin[0..sample.op_header_bytes]);
    var short_walk = try sample.OpCases.init(&extra, sample.op_id_router);
    _ = try short_walk.next();
    _ = try short_walk.next();
    try std.testing.expectError(error.TruncatedOpCase, short_walk.next());
    assert(short_walk.rest.len == sample.op_header_bytes);
}
