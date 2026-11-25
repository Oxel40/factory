//! The golden CPU ops of `tests/golden/ops/`, one file per reference op of milestone M2, read
//! through the case framing of `sample.zig`: what each case declares, what its three sections
//! cost, and the byte ranges the generated file gives them. The nine op generators of
//! `tests/golden/gen/` build each case as a one-thread ggml graph and write ggml's answer, so
//! these tests pin the framing and the bytes
//! rather than re-deriving the arithmetic: one FNV-1a per file and one per output section say
//! which bytes ggml made, and a matvec case holds ggml's row beside the exact row so the two can
//! be told apart. The bytes come from `@embedFile`, so nothing here opens a file or reads the
//! model. The case tables and the comparison helpers those files share are in `compare.zig`, and
//! each op's own comparison tests are in `rms_norm_test.zig`, `swiglu_test.zig` and
//! `matvec_test.zig`, one file per op of `src/ops/`: each hands that op its case's operands and
//! counts the values that differ from ggml's - RMSNorm's bit for bit, matvec's bit for bit against
//! the exact half of its output section and within the bound its README records against ggml's
//! half, and SwiGLU's within a bound on the ulp difference per element, because Zig's `@exp` need
//! not round like the `ggml_v_expf` that made those bytes.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader and the walk over a file
const compare = @import("compare.zig"); // the case tables and the helpers an op test file shares

const rms_norm_bin = compare.rms_norm_bin; // the three golden files, embedded by `compare.zig`
const matvec_bin = compare.matvec_bin;
const swiglu_bin = compare.swiglu_bin;
const mrope_bin = @embedFile("ops/mrope.bin"); // the rope file, of the second case framing

/// The MoE router golden of `tests/golden/router_test.zig`, the fifth op file, also in the
/// second framing; it enters the byte budget below and nowhere else in this module.
const router_bin: []const u8 = @embedFile("ops/router.bin");

/// The DeltaNet causal conv1d golden of `tests/golden/conv1d_test.zig`, the sixth op file and the
/// third case kind of the second framing; it enters the byte budget below and nowhere else in this
/// module.
const conv1d_bin: []const u8 = @embedFile("ops/conv1d.bin");

/// The DeltaNet recurrent-step golden of `tests/golden/gdn_step_test.zig`, the seventh op file and
/// the fourth case kind of the second framing; it enters the byte budget below and nowhere else in
/// this module.
const gdn_step_bin: []const u8 = @embedFile("ops/gdn_step.bin");

/// The dense gated attention golden of `tests/golden/dense_attn_test.zig`, the eighth op file and
/// the fifth case kind of the second framing; it enters the byte budget below and nowhere else in
/// this module.
const dense_attn_bin: []const u8 = @embedFile("ops/dense_attn.bin");

/// The hyper-connection mix and combine golden of `tests/golden/hc_mix_test.zig`, the ninth op
/// file and the sixth case kind of the second framing; it enters the byte budget below and nowhere
/// else in this module.
const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin");
const files = compare.files; // one table row per case of each of them
const rms_norm_cases = compare.rms_norm_cases;
const matvec_cases = compare.matvec_cases;
const swiglu_cases = compare.swiglu_cases;
const f32_at = compare.f32_at; // the one helper this file and an op test file both call

const ops_readme = @embedFile("ops/README.md");

/// Size budget of the op goldens. Units: bytes, over the files of `tests/golden/ops/` together;
/// the thirteen quant files hold a budget of their own in `framing_test.zig`, and both are
/// exclusive. The three files of the case framing measure 268 272 bytes, the rope
/// file of the second framing adds 213 152, the router file 4 288, the conv file 9 248, the
/// recurrent-step file 1 589 376, the dense-attention file 307 380 and the hyper-connection file
/// 445 528, so a wider case or another format still fits.
const op_file_bytes_max: u64 = 4_194_304; // four mebibytes, an exclusive bound

comptime {
    // The fixtures, not the reader: a file that is not the one its table describes would make
    // every range and checksum below agree with the wrong bytes.
    assert(rms_norm_bin.len == 30_736);
    assert(matvec_bin.len == 229_840);
    assert(swiglu_bin.len == 7_696);
    // The rope file: the two cases of one attention layer, measured from the generated file.
    assert(mrope_bin.len == 213_152);
    assert(router_bin.len == 4_288);
    // The conv file: the two cases of one DeltaNet head, measured from the generated file.
    assert(conv1d_bin.len == 9_248);
    // The recurrent-step file: two cases of six value heads, measured from the generated file. It
    // is the file at the two count limits of the framing and the widest of the nine.
    assert(gdn_step_bin.len == 1_589_376);
    assert(gdn_step_bin.len < op_file_bytes_max);
    // The dense-attention file: three cases of 24 query heads, the second framing's fifth case
    // kind, measured from the generated file. It is the file at the framing's case-count limit.
    assert(dense_attn_bin.len == 307_380);
    // The hyper-connection file: the attn mix with its combine and the final mixer, the second
    // framing's sixth case kind, measured from the generated file.
    assert(hc_mix_bin.len == 445_528);
    // One table row per case of each file, and the matvec file is the one at the case limit.
    assert(rms_norm_cases.len == 1);
    assert(matvec_cases.len == sample.case_count_max);
    assert(swiglu_cases.len == 1);
    // The widest case the two limits allow prices its operand `a` without the size table
    // refusing it: 65 536 elements of q4_K is 256 whole blocks, 36 864 bytes. So a header at
    // either limit is refused by the limit alone, and not by a size table that cannot price
    // what it declares.
    const widest_elements: u64 = sample.case_vector_elements_max * sample.case_row_count_max;
    assert((quant.row_bytes(.q4_k, widest_elements) catch 0) == 36_864);
}

/// Test helper: one case header as the generator writes it, four little-endian `u32` and nothing
/// else. Sixteen bytes is enough for every guard that fires before a length is derived.
fn header(type_id: u32, vector_elements: u32, row_count: u32, output_values: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], type_id, .little);
    std.mem.writeInt(u32, bytes[4..8], vector_elements, .little);
    std.mem.writeInt(u32, bytes[8..12], row_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_values, .little);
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

/// Test helper: whether `total` bytes of op goldens fit the budget above. Units: bytes. The
/// budget is a limit over files a later task will grow, so the predicate that applies it is what
/// a test can put on both sides of the bound.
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
            // The four header fields, read back as the table has them.
            try std.testing.expectEqual(want.kind, got.tensor_type);
            try std.testing.expectEqual(want.vector_elements, got.vector_elements);
            try std.testing.expectEqual(want.row_count, got.row_count);
            try std.testing.expectEqual(want.output_values, got.output_values);
            // Operand `a` costs what the size table prices for that format, which is what the
            // generated file really spends on it: q4_K 23 040, q6_K 33 600, iq3_s 17 600, iq4_xs
            // 21 760 and bf16 81 920 bytes for the same 40 960 elements.
            try std.testing.expectEqual(want.tensor_bytes, got.tensor_bytes);
            const consumed: u64 = sample.case_header_bytes + got.tensor_bytes + got.vector_bytes +
                got.output_bytes;
            // The case sits where the measured byte map says it does, and is as long as that map
            // says it is, so the output section ends where the next case begins.
            try std.testing.expectEqual(want.first_byte, position);
            try std.testing.expectEqual(want.last_byte, position + consumed);
            const output_start: u64 = position + sample.case_header_bytes + got.tensor_bytes +
                got.vector_bytes;
            assert(output_start + got.output_bytes == want.last_byte);
            position += consumed;
        }
        // The walk handed out exactly the table's cases, and the file holds no case the table
        // lacks.
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
        try std.testing.expectEqual(index, walk.walked);
    }
}

test "the op files fit their budget and each holds what its name says" {
    // The case count of each file, read off the generated file, and the budget next to it.
    const counts = [_]u32{ 1, 5, 1 };
    var total: u64 = 0;
    for (files, counts) |file, case_count| {
        total += file.bytes.len;
        try std.testing.expectEqual(file.file_bytes, file.bytes.len); // the table's own measure
        try std.testing.expectEqual(case_count, @as(u32, @intCast(file.cases.len)));
        assert(file.bytes.len > 0); // an empty file would hold no op at all
    }
    // The rope file is not one of the `files` table, which is the case framing's own table; the
    // fourth, fifth, sixth, seventh, eighth and ninth files add 213 152 of rope bytes, 4 288 of
    // router bytes, 9 248 of conv bytes, 1 589 376 of recurrent-step bytes, 307 380 of
    // dense-attention bytes and 445 528 of hyper-connection bytes to the 268 272 of case framing,
    // 2 837 244 in all.
    total += mrope_bin.len;
    total += router_bin.len;
    total += conv1d_bin.len;
    total += gdn_step_bin.len;
    total += dense_attn_bin.len;
    total += hc_mix_bin.len;
    // The whole sum, not just that it fits: a file left out of the sum would move it, so the sum
    // covers every file of `tests/golden/ops/` the budget above is about.
    try std.testing.expectEqual(@as(u64, 2_837_244), total);
    // And the generated document records that same total for that same set, so a golden file added
    // to the directory without the README, or a README moved without the sum, fails here.
    try std.testing.expect(std.mem.indexOf(u8, ops_readme, "cost 2 837 244 bytes in all") != null);
    assert(fits_budget(total)); // the nine files together, against the budget that holds them
    // The budget on both sides of its own bound. 4 MiB is 4096 x 1024 = 4 194 304 bytes and the
    // budget is exclusive, so 4 194 303 bytes of goldens fit and 4 194 304 do not: a budget
    // constant moved by one byte would let through a golden set the limit of the task refuses,
    // and no other input here reads the constant.
    assert(fits_budget(4_194_303)); // one byte under four mebibytes fits
    assert(!fits_budget(4_194_304)); // and four whole mebibytes do not
    // One file per op: the RMSNorm and SwiGLU files hold one case each, and the matvec file as
    // many as the framing allows - a count read off the generated file, not off the limit above
    // it.
    try std.testing.expectEqual(sample.case_count_max, counts[1]);
    // `rms_norm.bin` is the file its single case implies: 16 + 10 240 + 10 240 + 10 240.
    const rms = &rms_norm_cases[0];
    try std.testing.expectEqual(
        sample.case_header_bytes + rms.tensor_bytes + rms.vector_elements * 4 +
            rms.output_values * 4,
        rms.last_byte - rms.first_byte,
    );
}

test "a case that declares a type its file does not hold is refused" {
    // An F16 case where `rms_norm.bin` names F32. Sixteen bytes hold only the header, so the
    // refusal can only come from the type check: no length is derived before it has passed.
    try std.testing.expectError(
        error.TypeMismatch,
        first_case(&header(1, 2_560, 1, 2_560), .f32),
    );
    // Id 2 is q4_0, a ggml id outside the thirteen the product knows: the table answers alike
    // in the file that names F32 and in the file that names none.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560), .f32),
    );
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560), null),
    );
    // An id beyond the ggml range the table covers at all.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(0xFFFF_FFFF, 2_560, 1, 2_560), null),
    );
    // The type check sits above the empty check: no elements and an F16 id still answers by type.
    try std.testing.expectError(error.TypeMismatch, first_case(&header(1, 0, 1, 0), .f32));
    // A format the table knows in a file that names none: q8_0 is not one of the matvec cases,
    // and still reads, because only the size table prices what it costs. 16 + 2 720 + 10 240 +
    // 4 is the whole buffer, so nothing is left to refuse this one.
    var q8: [12_980]u8 = undefined;
    @memcpy(q8[0..16], &header(8, 2_560, 1, 1));
    var walk = try sample.Cases.init(&q8, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 2_720); // 2 560 elements of q8_0: 80 blocks of 34 bytes
    assert(walk.rest.len == 0); // and the buffer is exactly that case
}

test "a case header field used as a section length is refused" {
    // The whole of `rms_norm.bin` with its output section one value longer than the file holds:
    // 16 + 10 240 + 10 240 + 10 244 is four bytes past the end of the file.
    var rms: [30_736]u8 = undefined;
    @memcpy(&rms, rms_norm_bin);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // One value shorter, with every byte of the file still there: the case reads, and the walk
    // refuses the four bytes left over. A guard that priced the section as "at most what is left"
    // would call this file covered.
    std.mem.writeInt(u32, rms[12..16], 2_559, .little);
    var short = try sample.Cases.init(&rms, .f32);
    const one = try short.next();
    assert(one != null);
    assert(one.?.output_bytes == 2_559 * sample.f32_bytes_per_element);
    assert(short.rest.len == 4); // four bytes of a section the header no longer claims
    try std.testing.expectError(error.TruncatedCase, short.next());
    // One element wider, so all three sections grow: 16 + 10 244 + 10 244 + 10 244 where the file
    // has 30 736 bytes.
    std.mem.writeInt(u32, rms[4..8], 2_561, .little);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // A q4_K case whose vector is one whole q4_K block wider, in a buffer the size of the 33 424
    // bytes the first matvec case really takes: 2 816 elements over 16 rows costs 25 344 bytes of
    // operand a, 2 304 more than the file gives that case — one more block a row, 16 rows.
    var wide_a: [33_424]u8 = undefined;
    @memcpy(&wide_a, matvec_bin[0..33_424]);
    @memcpy(wide_a[0..16], &header(12, 2_816, 16, 32));
    try std.testing.expectError(error.TruncatedCase, first_case(&wide_a, null));
    // One row more than the RMSNorm case declares, against a buffer one byte short of what that
    // case would then cost: 16 + 20 480 + 10 240 + 10 240 = 40 976 bytes. The same header in a
    // buffer of exactly 40 976 reads, which is what pins the bound at "it fits" and not below it.
    var rows: [40_976]u8 = undefined;
    @memcpy(rows[0..16], &header(0, 2_560, 2, 2_560));
    try std.testing.expectError(error.TruncatedCase, first_case(rows[0 .. 40_976 - 1], .f32));
    try first_case(&rows, .f32);
}

test "the tensor length comes from the size table applied to both counts" {
    // 2 555 elements x 16 rows is 40 880 elements, and a q4_K block is 256 elements: the count is
    // not a whole number of blocks, so the size table refuses it whatever the buffer holds, and a
    // 16-byte buffer leaves nothing else the reader could answer with.
    try std.testing.expectError(
        error.NotBlockAligned,
        first_case(&header(12, 2_555, 16, 32), null),
    );
    // 128 elements x 2 rows is 256 elements, one whole q4_K block: the product of the two
    // counts is what is sized, and it costs 512 bytes of operand a for bf16, 512 of operand b
    // and 128 of output.
    var narrow: [1_168]u8 = undefined;
    @memcpy(narrow[0..16], &header(30, 128, 2, 32));
    try std.testing.expectError(error.TruncatedCase, first_case(narrow[0 .. 1_168 - 1], null));
    var walk = try sample.Cases.init(&narrow, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 512); // 256 elements of bf16, priced by the table
    assert(one.?.vector_bytes == 512); // 128 elements, f32
    assert(one.?.output_bytes == 128); // 32 values, f32
    assert(walk.rest.len == 0); // the buffer is exactly that case
    // The same counts as a q4_K case, where 256 elements is 144 bytes rather than 512: the format
    // decides the price, not the element count alone. 16 + 144 + 512 + 128 is the whole buffer.
    var q4: [800]u8 = undefined;
    @memcpy(q4[0..16], &header(12, 128, 2, 32));
    var q4_walk = try sample.Cases.init(&q4, null);
    const q4_case = try q4_walk.next();
    assert(q4_case != null);
    assert(q4_case.?.tensor_bytes == 144);
    assert(q4_walk.rest.len == 0);
}

test "a case header that is truncated or declares an empty section is refused" {
    // Fifteen bytes of the first case of `rms_norm.bin`: one byte short of a header.
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. sample.case_header_bytes - 1], .f32),
    );
    // No vector elements, no rows, and no output values: each is a case with nothing to read.
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, 2_560), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 0, 2_560), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 1, 0), .f32));
    // No elements *and* seventeen rows: the empty answer comes first, because a limit guard above
    // the empty guard would call this header over-large rather than empty.
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 17, 0), .f32));
    // The other two empty fields each paired with an element count past its own bound: the
    // element limit is a limit guard too, and both headers are still empty cases, so the empty
    // guard sits above it and not between it and the row guard.
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const no_rows_past = header(0, past_elements, 0, 1); // past the element bound, no rows
    const no_output_past = header(0, past_elements, 1, 0); // and the same with no output values
    try std.testing.expectError(error.EmptyCase, first_case(&no_rows_past, .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&no_output_past, .f32));
    // No vector elements *and* an output count past its own bound: the empty guard sits above
    // the output limit too, so this header is an empty case and not an over-large one.
    const past_output = sample.case_output_values_max + 1; // 4 097, one past the value bound
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, past_output), .f32));
    // An empty file holds no case at all.
    try std.testing.expectError(error.TruncatedCase, sample.Cases.init("", .f32));
}

test "a declared element or row count over the limit is refused before it is priced" {
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const past_rows = sample.case_row_count_max + 1; // 17, one past the row bound
    // A billion vector elements of f32 is not a whole number of anything, so a guard that sized
    // the row first would answer `NotBlockAligned` or an overflow instead of the limit.
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, 1_000_000_000, 1, 1), .f32),
    );
    // A billion rows with seventeen elements: the row limit answers, and a guard that multiplied
    // the two counts before comparing either would answer something else for this header.
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 17, 1_000_000_000, 1), .f32),
    );
    // One element and one row over the limits, each with the other field legal.
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, 1), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 2_560, past_rows, 1), .f32),
    );
    // Both counts past their bound at once: the element guard sits above the row guard, so the
    // element limit is what answers here, and those two guards in the other order would say
    // `TooManyRows` for the same sixteen bytes.
    const both_past = header(0, past_elements, past_rows, 1);
    try std.testing.expectError(error.TooManyElements, first_case(&both_past, .f32));
    // A case at each limit exactly is refused by nothing, which is what pins `>` and not `>=` on
    // both bounds: 4 096 f32 elements cost 16 384 bytes of operand a and 16 384 of operand b.
    var wide: [16 + 16_384 + 16_384 + 4]u8 = undefined;
    @memcpy(wide[0..16], &header(0, sample.case_vector_elements_max, 1, 1));
    var walk = try sample.Cases.init(&wide, .f32);
    const at_max = try walk.next();
    assert(at_max != null);
    assert(at_max.?.tensor_bytes == 16_384);
    assert(at_max.?.vector_bytes == 16_384);
    // Sixteen rows is the row limit exactly, and the real matvec cases declare it, so a guard
    // that refused the limit itself would refuse `matvec.bin` too - the walk of that file is
    // the input that pins `>` and not `>=` on the row bound.
}

test "a declared output value count over the limit is refused before it is priced" {
    const past_output = sample.case_output_values_max + 1; // 4 097, one past the value bound
    // Sixteen bytes hold only the header. One f32 element in one row costs 4 bytes of operand
    // `a` and 4 of operand `b`, so the guard further down that requires the whole case to be in
    // hand would answer `TruncatedCase` for these bytes if no limit refused them first.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(&header(0, 1, 1, past_output), .f32),
    );
    // The same header in a buffer long enough for the whole case it declares: 16 + 4 + 4 +
    // 4 097 x 4 = 16 412 bytes. Nothing but the limit stands between this case and a read, so
    // the refusal is the bound itself and not a short buffer.
    var over: [16_412]u8 = undefined;
    @memcpy(over[0..16], &header(0, 1, 1, past_output));
    try std.testing.expectError(error.TooManyOutputValues, first_case(&over, .f32));
    // One byte less, so this header trips the output limit and the whole-case guard at once: the
    // limit sits above the guard on `consumed > bytes.len`, and those two guards in the other
    // order would answer `TruncatedCase` for the same bytes.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(over[0 .. 16_412 - 1], .f32),
    );
    // The bound exactly is refused by nothing: 4 096 values cost 4 096 x 4 = 16 384 bytes of
    // output, and the whole case costs 16 + 4 + 4 + 16 384 = 16 408 bytes. That is what pins
    // `>` on this bound and not `>=`.
    var at: [16_408]u8 = undefined;
    @memcpy(at[0..16], &header(0, 1, 1, sample.case_output_values_max));
    var walk = try sample.Cases.init(&at, .f32);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.output_bytes == 16_384); // 4 096 values at four bytes each
    assert(walk.rest.len == 0); // and the buffer is exactly that case
    // The two count guards sit above this one: a header past the element bound and past the
    // output bound answers `TooManyElements`, and one past the row bound and past the output
    // bound answers `TooManyRows`. Those limits in the other order answer
    // `TooManyOutputValues` for the same sixteen bytes.
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const past_rows = sample.case_row_count_max + 1; // 17, one past the row bound
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, past_output), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 1, past_rows, past_output), .f32),
    );
}

test "more cases than the limit are refused, not walked to their end" {
    // `matvec.bin` plus its own first case again: six well-formed cases that cover the buffer
    // exactly, where the limit allows five.
    const six = matvec_bin ++ matvec_bin[0..33_424];
    assert(six.len == 263_264); // five cases of the file plus its first case again
    try std.testing.expectError(error.CasesCountTooLarge, drain(six, null));
    // `matvec.bin` twice: ten cases, every one of them agreeing with its own sizes, so nothing
    // but the limit can stop this walk.
    try std.testing.expectError(error.CasesCountTooLarge, drain(matvec_bin ++ matvec_bin, null));
    // Five cases are allowed: a guard that fired one case earlier would stop here, and one that
    // fired only above the limit would walk a six-case file to its end.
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
                one.output_bytes;
            assert(consumed == before - walk.rest.len); // one case at a time, no overlap
            covered += consumed;
            before = walk.rest.len;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the cases cover the file
        try std.testing.expectEqual(file.bytes.len, covered); // and every byte of it is a case
    }
    // The last 128 bytes of `matvec.bin` are its bf16 case's output section: with them gone the
    // fifth case is cut, and only a walk that read four whole ones reaches the cut.
    var cut = try sample.Cases.init(matvec_bin[0..229_712], null);
    var read: u32 = 0;
    while (read < sample.case_count_max) : (read += 1) {
        const one = cut.next() catch |err| {
            assert(err == error.TruncatedCase); // the fifth case is the one that is cut
            break;
        };
        assert(one != null);
    }
    try std.testing.expectEqual(@as(u32, 4), read); // four cases read before the refusal
    // One byte gone from the end of `rms_norm.bin`: its single case no longer fits.
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. 30_736 - 1], .f32),
    );
}

test "every output value of every case of the case framing is finite" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            var index: u32 = 0;
            while (index < one.output_values) : (index += 1) {
                const value = f32_at(output, index * sample.f32_bytes_per_element);
                assert(!std.math.isNan(value)); // ggml wrote a number, not a NaN
                assert(!std.math.isInf(value)); // and a finite one, at that
            }
            position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.output_bytes;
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
                one.vector_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            const want: u64 = file.cases[index].output_checksum;
            try std.testing.expectEqual(want, sample.checksum(output));
            index += 1;
            position = file.cases[index - 1].last_byte;
        }
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
    }
}

test "the op golden files are pinned bit for bit" {
    for (files) |file| {
        try std.testing.expectEqual(file.checksum, sample.checksum(file.bytes));
    }
    // The three files hash apart, so a table that paired a file with another file's checksum
    // would be caught here and not only by the walk of the file it sits in.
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
        "mrope.bin", // the rope file the run wrote
        "conv1d.bin", // the conv file the run wrote
        "gdn_step.bin", // the recurrent-step file the run wrote
        "dense_attn.bin", // the dense-attention file the run wrote
        "hc_mix.bin", // the hyper-connection file the run wrote
        "Hyper-connections", // the heading of that file's own README section
        "qwen4exp.ssm.conv_kernel", // the width the conv cases declare
        "0x4C6165644F664C65", // the seed of the input generator
        "Strata commit:", // which ggml made these bytes
    };
    for (named) |name| {
        try std.testing.expect(std.mem.indexOf(u8, ops_readme, name) != null);
    }
    // The order `run.sh` appends the nine programs' ten stdouts in is a fact about these bytes:
    // the Cases rows the three case-framing programs print, then the metadata and accuracy block
    // the second matvec run prints, then the sections the six second-framing programs print. A
    // program moved along either of those loops, or that second matvec run moved among them, fails
    // one of the asserts below.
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
    // Each section follows the one the program before it appended: the hyper-connection section of
    // the last program in that loop comes after the dense-attention section.
    assert(rope_section < step_section and step_section < attn_section);
    assert(attn_section < hc_section);
    // The generator's own fallback for a name it could not read: its absence is what makes the
    // lines above a fact about this model rather than a placeholder the run left in.
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "unknown"));
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "not found"));
}
