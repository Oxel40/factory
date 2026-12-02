//! The golden CPU ops of `tests/golden/ops/`, one file per reference op of milestone M2, read
//! through the case framing of `sample.zig`: what each case declares, what its three sections
//! cost, and the byte ranges the generated file gives them. The op generators of
//! `tests/golden/gen/` build each case as a one-thread ggml graph and write ggml's answer, so
//! these tests pin the framing and the bytes rather than re-deriving the arithmetic. The bytes
//! come from `@embedFile` -- the table's and this file's -- so nothing here opens a file or
//! reads the model, and the case tables and comparison helpers those files share are in
//! `compare.zig`.
//!
//! `ops_table.zig` holds one row per op file of `tests/golden/ops/`: the file's name, the case
//! kind its cases declare, its bytes and the length they were measured at. The byte total and
//! the generated README's own count of the set are read from that table, so a new golden file is
//! a row there and no edit here.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader and the walk over a file
const compare = @import("compare.zig"); // the case tables and the helpers an op test file shares
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const rms_norm_bin = compare.rms_norm_bin;
const matvec_bin = compare.matvec_bin;
const swiglu_bin = compare.swiglu_bin;
const files = compare.files;
const rms_norm_cases = compare.rms_norm_cases;
const matvec_cases = compare.matvec_cases;
const swiglu_cases = compare.swiglu_cases;
const f32_at = compare.f32_at;

const ops_readme = @embedFile("ops/README.md");

/// Size budget of the op goldens. Units: bytes, over the files of `tests/golden/ops/`
/// together. The files of the set are the rows of `ops_table.zig`.
const op_file_bytes_max: u64 = 4_194_304; // four mebibytes, an exclusive bound

comptime {
    // The fixtures, not the reader: every file of the set is within the budget on its
    // own, which is the invariant the budget over the whole set is built on.
    for (ops_table.entries) |item| assert(item.bytes.len < op_file_bytes_max);
    // One table row per case of each file, and the matvec file is the one at the case limit.
    assert(rms_norm_cases.len == 1);
    assert(matvec_cases.len == sample.case_count_max);
    assert(swiglu_cases.len == 1);
    // The widest case the two limits allow prices its operand `a` without the size
    // table refusing it: 65 536 elements of q4_K is 256 whole blocks, 36 864 bytes.
    const widest_elements: u64 = sample.case_vector_elements_max * sample.case_row_count_max;
    assert((quant.row_bytes(.q4_k, widest_elements) catch 0) == 36_864);
}

/// Test helper: one case header as the generator writes it, five little-endian `u32` and nothing
/// else. Twenty bytes is enough for every guard that fires before a length is derived.
fn header(
    type_id: u32,
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    vec_dot_type_id: u32,
) [20]u8 {
    var bytes: [20]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], type_id, .little);
    std.mem.writeInt(u32, bytes[4..8], vector_elements, .little);
    std.mem.writeInt(u32, bytes[8..12], row_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_values, .little);
    std.mem.writeInt(u32, bytes[16..20], vec_dot_type_id, .little);
    return bytes;
}

/// Test helper: the first case of `bytes`, thrown away. The walk is the only public way into the
/// reader, so a refusal test hands `init` its buffer and asks the first `next` what it answers.
fn first_case(bytes: []const u8, expected: ?TensorType) !void {
    var walk = try sample.Cases.init(bytes, expected);
    _ = try walk.next();
}

/// Test helper: the whole walk of `bytes`, thrown away, so a limit test can ask what it answers.
fn drain(bytes: []const u8, expected: ?TensorType) !void {
    var walk = try sample.Cases.init(bytes, expected);
    while (try walk.next()) |_| {}
}

/// Test helper: whether `total` bytes of op goldens fit the budget above. Units: bytes.
fn fits_budget(total: u64) bool {
    return total < op_file_bytes_max;
}

/// Test helper: how many times `needle` occurs in `haystack`.
fn count(haystack: []const u8, needle: []const u8) u32 {
    assert(needle.len > 0); // an empty needle would count every position
    var found: u32 = 0;
    var rest: []const u8 = haystack;
    while (std.mem.indexOf(u8, rest, needle)) |hit| {
        found += 1;
        rest = rest[hit + needle.len ..];
    }
    return found;
}

test "every case is framed as its op and shaped as its header says" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var index: u32 = 0;
        var position: u64 = 0;
        while (try walk.next()) |got| {
            const want = file.cases[index];
            index += 1;
            try std.testing.expectEqual(want.kind, got.tensor_type);
            try std.testing.expectEqual(want.vector_elements, got.vector_elements);
            try std.testing.expectEqual(want.row_count, got.row_count);
            try std.testing.expectEqual(want.output_values, got.output_values);
            try std.testing.expectEqual(want.tensor_bytes, got.tensor_bytes);
            try std.testing.expectEqual(want.vec_dot_type_id, got.vec_dot_type_id);
            try std.testing.expectEqual(want.vec_dot_bytes, got.vec_dot_bytes);
            const consumed: u64 = sample.case_header_bytes + got.tensor_bytes + got.vector_bytes +
                got.vec_dot_bytes + got.output_bytes;
            try std.testing.expectEqual(want.range.first_byte, position);
            try std.testing.expectEqual(want.range.last_byte, position + consumed);
            const output_start: u64 = position + sample.case_header_bytes + got.tensor_bytes +
                got.vector_bytes + got.vec_dot_bytes;
            assert(output_start + got.output_bytes == want.range.last_byte);
            const vec_dot: []const u8 =
                file.bytes[output_start - got.vec_dot_bytes ..][0..got.vec_dot_bytes];
            try std.testing.expectEqual(want.vec_dot_checksum, sample.checksum(vec_dot));
            position += consumed;
        }
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
        try std.testing.expectEqual(index, walk.walked);
    }
}

test "the op files fit their budget and each holds what its name says" {
    const counts = [_]u32{ 1, 13, 1 };
    for (files, counts) |file, case_count| {
        try std.testing.expectEqual(file.file_bytes, file.bytes.len); // the table's own measure
        try std.testing.expectEqual(case_count, @as(u32, @intCast(file.cases.len)));
        assert(file.bytes.len > 0); // an empty file would hold no op at all
    }
    // The files of the second framing are not in the `files` table above.
    for (ops_table.entries) |item| {
        try std.testing.expectEqual(item.file_bytes, item.bytes.len); // the row's own measure
        assert(item.bytes.len > 0);
    }
    // The generated document records the count and byte total of the set its own
    // generators wrote, summed by `run.sh` from the files it has just written.
    try std.testing.expect(std.mem.indexOf(u8, ops_readme, ops_table.total_sentence) != null);
    assert(fits_budget(ops_table.total_bytes)); // the files of the set, against their budget
    // The budget on both sides of its own exclusive bound, four mebibytes.
    assert(fits_budget(4_194_303)); // one byte under four mebibytes fits
    assert(!fits_budget(4_194_304)); // and four whole mebibytes do not
    try std.testing.expectEqual(sample.case_count_max, counts[1]);
    const rms = &rms_norm_cases[0];
    try std.testing.expectEqual(
        sample.case_header_bytes + rms.tensor_bytes + rms.vector_elements * 4 + rms.vec_dot_bytes +
            rms.output_values * 4,
        rms.range.last_byte - rms.range.first_byte,
    );
}

test "a case that declares a type its file does not hold is refused" {
    // An F16 case where `rms_norm.bin` names F32, in a buffer of the header's 16 bytes.
    try std.testing.expectError(
        error.TypeMismatch,
        first_case(&header(1, 2_560, 1, 2_560, 1), .f32),
    );
    // Id 2 is q4_0, a ggml id outside the thirteen the product knows.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560, 2), .f32),
    );
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560, 2), null),
    );
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(0xFFFF_FFFF, 2_560, 1, 2_560, 0xFFFF_FFFF), null),
    );
    // The type check sits above the empty check: no elements and an F16 id still answers by type.
    try std.testing.expectError(error.TypeMismatch, first_case(&header(1, 0, 1, 0, 1), .f32));
    // A format the table knows in a file that names none: q8_0 is not a matvec case.
    var q8: [15_704]u8 = undefined;
    @memcpy(q8[0..20], &header(8, 2_560, 1, 1, 8));
    var walk = try sample.Cases.init(&q8, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 2_720); // 2 560 elements of q8_0: 80 blocks of 34 bytes
    assert(one.?.vec_dot_bytes == 2_720); // and its own vec_dot_type again
    assert(walk.rest.len == 0);
}

test "a case header field used as a section length is refused" {
    // The whole of `rms_norm.bin` with its output section one value longer.
    var rms: [40_980]u8 = undefined;
    @memcpy(&rms, rms_norm_bin);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // One value shorter, with every byte of the file still there: the case reads, and
    // the walk refuses the four bytes left over.
    std.mem.writeInt(u32, rms[12..16], 2_559, .little);
    var short = try sample.Cases.init(&rms, .f32);
    const one = try short.next();
    assert(one != null);
    assert(one.?.output_bytes == 2_559 * sample.f32_bytes_per_element);
    assert(short.rest.len == 4); // four bytes of a section the header no longer claims
    try std.testing.expectError(error.TruncatedCase, short.next());
    // One element wider, so all three sections grow.
    std.mem.writeInt(u32, rms[4..8], 2_561, .little);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // A q4_K case one whole q4_K block wider than the first matvec case.
    var wide_a: [36_348]u8 = undefined;
    @memcpy(&wide_a, matvec_bin[0..36_348]);
    @memcpy(wide_a[0..20], &header(12, 2_816, 16, 32, 12));
    try std.testing.expectError(error.TruncatedCase, first_case(&wide_a, null));
    // One row more than the RMSNorm case declares, in a buffer one byte short of it.
    var rows: [51_220]u8 = undefined;
    @memcpy(rows[0..20], &header(0, 2_560, 2, 2_560, 0));
    try std.testing.expectError(error.TruncatedCase, first_case(rows[0 .. 51_220 - 1], .f32));
    try first_case(&rows, .f32);
}

test "the tensor length comes from the size table applied to both counts" {
    // 2 555 elements x 16 rows is not a whole number of q4_K blocks.
    try std.testing.expectError(
        error.NotBlockAligned,
        first_case(&header(12, 2_555, 16, 32, 12), null),
    );
    // 128 elements x 2 rows is 256 elements, one whole q4_K block: the product of the
    // two counts is what is sized.
    var narrow: [1_428]u8 = undefined;
    @memcpy(narrow[0..20], &header(30, 128, 2, 32, 30));
    try std.testing.expectError(error.TruncatedCase, first_case(narrow[0 .. 1_428 - 1], null));
    var walk = try sample.Cases.init(&narrow, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 512); // 256 elements of bf16, priced by the table
    assert(one.?.vector_bytes == 512); // 128 elements, f32
    assert(one.?.output_bytes == 128); // 32 values, f32
    assert(walk.rest.len == 0); // the buffer is exactly that case
    // The same counts as a q4_K case, where 256 elements is 144 bytes rather than 512.
    var q4: [940]u8 = undefined;
    @memcpy(q4[0..20], &header(12, 128, 2, 32, 8));
    var q4_walk = try sample.Cases.init(&q4, null);
    const q4_case = try q4_walk.next();
    assert(q4_case != null);
    assert(q4_case.?.tensor_bytes == 144);
    assert(q4_walk.rest.len == 0);
}

test "a case header that is truncated or declares an empty section is refused" {
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. sample.case_header_bytes - 1], .f32),
    );
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, 2_560, 0), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 0, 2_560, 0), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 1, 0, 0), .f32));
    // No elements *and* seventeen rows: the empty guard sits above the limit guards.
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 17, 0, 0), .f32));
    // An empty field paired with an element count past its own bound: still an empty
    // case, because the empty guard sits above the element limit.
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const no_rows_past = header(0, past_elements, 0, 1, 0);
    const no_output_past = header(0, past_elements, 1, 0, 0);
    try std.testing.expectError(error.EmptyCase, first_case(&no_rows_past, .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&no_output_past, .f32));
    const past_output = sample.case_output_values_max + 1; // 4 097, one past the value bound
    try std.testing.expectError(
        error.EmptyCase,
        first_case(&header(0, 0, 1, past_output, 0), .f32),
    );
    try std.testing.expectError(error.TruncatedCase, sample.Cases.init("", .f32));
}

test "a declared element or row count over the limit is refused before it is priced" {
    const past_elements = sample.case_vector_elements_max + 1;
    const past_rows = sample.case_row_count_max + 1;
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, 1_000_000_000, 1, 1, 0), .f32),
    );
    // A billion rows with seventeen elements: the row limit answers.
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 17, 1_000_000_000, 1, 0), .f32),
    );
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, 1, 0), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 2_560, past_rows, 1, 0), .f32),
    );
    // Both counts past their bound: the element guard sits above the row guard.
    const both_past = header(0, past_elements, past_rows, 1, 0);
    try std.testing.expectError(error.TooManyElements, first_case(&both_past, .f32));
    // A case at each limit exactly is refused by nothing: `>` and not `>=` on both.
    var wide: [20 + 16_384 + 16_384 + 16_384 + 4]u8 = undefined;
    @memcpy(wide[0..20], &header(0, sample.case_vector_elements_max, 1, 1, 0));
    var walk = try sample.Cases.init(&wide, .f32);
    const at_max = try walk.next();
    assert(at_max != null);
    assert(at_max.?.tensor_bytes == 16_384);
    assert(at_max.?.vector_bytes == 16_384);
}

test "a declared output value count over the limit is refused before it is priced" {
    const past_output = sample.case_output_values_max + 1;
    // Sixteen bytes hold only the header, so the guard further down that requires the
    // whole case in hand would answer `TruncatedCase` if no limit refused first.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(&header(0, 1, 1, past_output, 0), .f32),
    );
    // The same header in a buffer long enough for the whole case it declares.
    var over: [16_420]u8 = undefined;
    @memcpy(over[0..20], &header(0, 1, 1, past_output, 0));
    try std.testing.expectError(error.TooManyOutputValues, first_case(&over, .f32));
    // One byte less trips the output limit and the whole-case guard at once: the
    // limit sits above the guard on `consumed > bytes.len`.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(over[0 .. 16_420 - 1], .f32),
    );
    // The bound exactly is refused by nothing: 4 096 values cost 16 384 bytes.
    var at: [16_416]u8 = undefined;
    @memcpy(at[0..20], &header(0, 1, 1, sample.case_output_values_max, 0));
    var walk = try sample.Cases.init(&at, .f32);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.output_bytes == 16_384); // 4 096 values at four bytes each
    assert(walk.rest.len == 0); // and the buffer is exactly that case
    // The two count guards sit above this one: past the element bound and past the
    // output bound answers `TooManyElements`; past the row bound, `TooManyRows`.
    const past_elements = sample.case_vector_elements_max + 1;
    const past_rows = sample.case_row_count_max + 1;
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, past_output, 0), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 1, past_rows, past_output, 0), .f32),
    );
}

test "more cases than the limit are refused, not walked to their end" {
    // `matvec.bin` plus its own first case again: 14 well-formed cases, 13 allowed.
    const six = matvec_bin ++ matvec_bin[0..36_348];
    assert(six.len == 779_192); // the 13 cases of the file plus its first case again
    try std.testing.expectError(error.CasesCountTooLarge, drain(six, null));
    try std.testing.expectError(error.CasesCountTooLarge, drain(matvec_bin ++ matvec_bin, null));
    // 13 cases are allowed: a guard that fired one case earlier would stop here.
    var walk = try sample.Cases.init(matvec_bin, null);
    var handed: u32 = 0;
    while (try walk.next()) |_| handed += 1;
    try std.testing.expectEqual(sample.case_count_max, handed);
}

test "the cases of a file cover it exactly, and a cut file is refused" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var covered: u64 = 0;
        var before: u64 = file.bytes.len;
        while (try walk.next()) |one| {
            const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.vec_dot_bytes + one.output_bytes;
            assert(consumed == before - walk.rest.len); // one case at a time, no overlap
            covered += consumed;
            before = walk.rest.len;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the cases cover the file
        try std.testing.expectEqual(file.bytes.len, covered); // and every byte of it is a case
    }
    // The last 128 bytes of `matvec.bin` are its f32 case's output section.
    var cut = try sample.Cases.init(matvec_bin[0 .. 742_844 - 128], null);
    var read: u32 = 0;
    while (read < sample.case_count_max) : (read += 1) {
        const one = cut.next() catch |err| {
            assert(err == error.TruncatedCase); // the thirteenth case is the one that is cut
            break;
        };
        assert(one != null);
    }
    try std.testing.expectEqual(@as(u32, 12), read); // twelve cases read before the refusal
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. 40_980 - 1], .f32),
    );
}

test "a case header that declares a vec_dot type its file does not hold is refused" {
    // Q4_0, id 2: a ggml type that is neither one of the 13 tensor types nor a `vec_dot_type` of
    // one, so the fifth header field prices nothing and the case is refused as itself.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(0, 128, 1, 128, 2), .f32),
    );
    // Q8_K is priced here, but only at whole 256-element blocks, and 128 elements is not one.
    try std.testing.expectError(
        error.NotBlockAligned,
        first_case(&header(0, 128, 1, 128, 15), .f32),
    );
    // A header of only the framing this file had before is short by the fifth field.
    const short = header(0, 128, 1, 128, 15);
    try std.testing.expectError(error.TruncatedCase, first_case(short[0..16], .f32));
    // The section that field prices is claimed like any other: the first case of `matvec.bin` costs
    // 36 348 bytes with its 2 920-byte Q8_K row, and 36 347 of the file is no case at all.
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(matvec_bin[0 .. 36_348 - 1], null),
    );
}

test "every output value of every case of the case framing is finite" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes + one.vec_dot_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            var index: u32 = 0;
            while (index < one.output_values) : (index += 1) {
                const value = f32_at(output, index * sample.f32_bytes_per_element);
                assert(!std.math.isNan(value)); // ggml wrote a number, not a NaN
                assert(!std.math.isInf(value)); // and a finite one, at that
            }
            position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.vec_dot_bytes + one.output_bytes;
        }
    }
}

test "the output sections of the op goldens are pinned bit for bit" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var index: u32 = 0;
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes + one.vec_dot_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            const want: u64 = file.cases[index].output_checksum;
            try std.testing.expectEqual(want, sample.checksum(output));
            index += 1;
            position = file.cases[index - 1].range.last_byte;
        }
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
    }
}

test "the op golden files are pinned bit for bit" {
    for (files) |file| {
        try std.testing.expectEqual(file.checksum, sample.checksum(file.bytes));
    }
    assert(sample.checksum(rms_norm_bin) != sample.checksum(swiglu_bin));
    assert(sample.checksum(swiglu_bin) != sample.checksum(matvec_bin));
}

test "the README names the tensors, the metadata and the ggml build the run recorded" {
    const named = [_][]const u8{
        "blk.0.hc_attn_norm.weight", // the RMSNorm weight
        "blk.0.attn_gate.weight", // the q4_K matvec rows
        "blk.0.attn_qkv.weight", // the q6_K matvec rows
        "blk.17.ffn_gate_exps.weight", // the iq3_s matvec rows
        "blk.0.ffn_up_shexp.weight", // the iq4_xs matvec rows
        "blk.0.ffn_gate_inp.weight", // the bf16 matvec rows
        "blk.0.ffn_down_shexp.weight", // the iq4_nl matvec rows
        "blk.0.ffn_gate_exps.weight", // the iq3_xxs matvec rows
        "blk.1.ffn_gate_exps.weight", // the iq2_s matvec rows
        "blk.1.ffn_down_exps.weight", // the q2_0 matvec rows
        "blk.4.ffn_up_shexp.weight", // the q5_K matvec rows
        "blk.47.ffn_down_shexp.weight", // the q8_0 matvec rows
        "blk.1.ple_conv1d.weight", // the f16 matvec rows
        "blk.0.ssm_conv1d.weight", // the f32 matvec rows
        // The fifth header field and the section it prices, from the framing table, the seed
        // paragraph that names the one vector the 13 matvec cases share, and every accuracy row:
        // one per format, each with the difference that format's case reports.
        "`vec_dot_type_id` | `u32` | the `vec_dot_type` of `ggml_get_type_traits_cpu(type_id)`, " ++
            "the type ggml quantizes operand b to before it dots a row of operand a with it |",
        "`vec_dot_bytes` is `ggml_row_size(vec_dot_type_id, vector_elements)`",
        "| vec_dot | `vec_dot_bytes` | operand b as `from_float` of that" ++
            " `vec_dot_type` writes it, the bytes ggml dots operand a with; an" ++
            " F32 case's `vec_dot_type` is F32, so its section is operand b again |",
        "`7` for the RMSNorm row, `8` for each of the 13",
        "matvec rows - all of them dotted with the same input vector - and `13` for the",
        "| matvec.bin | q4_K | `16` | `2560` | q8_K | `0.0426469` |",
        "| matvec.bin | q6_K | `16` | `2560` | q8_K | `0.118054` |",
        "| matvec.bin | iq3_s | `16` | `2560` | q8_K | `0.0740405` |",
        "| matvec.bin | iq4_xs | `16` | `2560` | q8_K | `0.121816` |",
        "| matvec.bin | bf16 | `16` | `2560` | bf16 | `0.00682631` |",
        "| matvec.bin | iq4_nl | `16` | `2560` | q8_0 | `0.0387928` |",
        "| matvec.bin | iq3_xxs | `16` | `2560` | q8_K | `0.0201616` |",
        "| matvec.bin | iq2_s | `16` | `2560` | q8_K | `2.8083` |",
        "| matvec.bin | q2_0 | `16` | `2560` | q8_0 | `0.153269` |",
        "| matvec.bin | q5_K | `16` | `2560` | q8_K | `0.0271635` |",
        "| matvec.bin | q8_0 | `16` | `2560` | q8_0 | `0.161054` |",
        "| matvec.bin | f16 | `16` | `2560` | f16 | `0.0154996` |",
        "| matvec.bin | f32 | `16` | `2560` | f32 | `3.85626e-06` |",
        "general.architecture", // the key that names the two widths
        "general.name", // the key that names the model
        "qwen4exp.embedding_length", // the width the matvec and RMSNorm cases declare
        "qwen4exp.expert_feed_forward_length", // the width the SwiGLU case declares
        "qwen4exp.attention.layer_norm_rms_epsilon", // the key the epsilon comes from
        "qwen4exp.rope.dimension_count", // the width of the rope rotation
        "qwen4exp.rope.dimension_sections", // the section widths of the position operand
        "qwen4exp.attention.head_count_kv", // the head count of the key case
        "qwen4exp.attention.key_length", // the elements per head of both rope cases
        "qwen4exp.context_length", // the original context the rope call is given
        "qwen4exp.rope.freq_base", // the base of the rope frequencies
        "GGML_ROPE_TYPE_IMROPE", // the rope type this architecture is given
        "ggml_rope_multi", // the op whose node made the rope bytes
        "qwen4exp.cpp:822", // the model's own call of that op
        "src/models/qwen4exp.cpp:824)", // the line that passes `n_rot` to it
        "ggml_v_expf` (ggml-cpu/vec.h:1278-1306)", // the overload that made these words
        "_mm_sub_ps(z, _mm_mul_ps(x, y))", // how its MADD128/NMADD128 expand with no `__FMA__`
        "another polynomial: `_mm512_scalef_ps` (:1190)", // the `__m512` pair scales
        "Hyper-connections", // the heading of that file's own README section
        "qwen4exp.ssm.conv_kernel", // the width the conv cases declare
        "0x4C6165644F664C65", // the seed of the input generator
        "Strata commit:", // which ggml made these bytes
    };
    for (named) |name| {
        try std.testing.expect(std.mem.indexOf(u8, ops_readme, name) != null);
    }
    for (ops_table.entries) |item| {
        try std.testing.expect(std.mem.indexOf(u8, ops_readme, item.file) != null);
    }
    // The order `run.sh` appends the ten programs' eleven stdouts in is a fact about
    // these bytes: the Cases rows, then the accuracy block, then the second framing.
    const swiglu_row = std.mem.indexOf(u8, ops_readme, "| swiglu.bin | swiglu |") orelse
        return error.TestUnexpectedResult; // the last row of the Cases table
    const accuracy = std.mem.indexOf(u8, ops_readme, "## Matvec accuracy") orelse
        return error.TestUnexpectedResult; // the block `matvec --accuracy` prints
    const rope_section = std.mem.indexOf(u8, ops_readme, "## mRoPE (the second op framing)") orelse
        return error.TestUnexpectedResult; // the first second-framing section
    const step_section = std.mem.indexOf(
        u8,
        ops_readme,
        "## DeltaNet recurrent step (the second framing's fourth case kind)",
    ) orelse return error.TestUnexpectedResult; // the fourth second-framing section
    const attn_section = std.mem.indexOf(
        u8,
        ops_readme,
        "## Dense attention (the second framing's fifth case kind)",
    ) orelse return error.TestUnexpectedResult; // the fifth second-framing section
    const hc_section = std.mem.indexOf(
        u8,
        ops_readme,
        "## Hyper-connections (the second framing's sixth case kind)",
    ) orelse return error.TestUnexpectedResult; // the sixth second-framing section
    assert(swiglu_row < accuracy and accuracy < rope_section); // the order the file reads
    // Each section follows the one the program before it appended.
    assert(rope_section < step_section and step_section < attn_section);
    assert(attn_section < hc_section);
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "unknown"));
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "not found"));
}
