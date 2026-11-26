//! The gated dense attention of `tests/golden/ops/dense_attn.bin`, the fifth case kind of the
//! second op framing: one query token of one dense layer of the qwen4exp model. Three cases, each
//! holding `Q` (24 heads x 256 elements after norm and rope), the output gate of the same shape,
//! `K` and `V` (2 KV heads x 256 elements x 7 recorded key rows), the four counts and the mask row
//! of that query token, and what the op writes: the gated attention core, one 256-value vector per
//! query head. The bytes come from `tests/golden/gen/dense_attn.c`, which builds the plain ggml
//! graph `llm_graph_context::build_attn_mha` takes when flash attention is off - `ggml_permute`,
//! `ggml_mul_mat(k, q)`, `ggml_soft_max_ext`, `ggml_mul_mat(v, kq)` - and gates the result with
//! `ggml_sigmoid` and `ggml_mul` as `qwen4exp.cpp:849-852` does, on one thread at the SSE2
//! baseline.
//!
//! Three things are checked here and nowhere else: the head mapping (query head `h` reads KV head
//! `h / 12`, which is what `ggml_mul_mat(k, q)` broadcasts and nothing in the file states), the
//! gate (applied element by element to the attention core, not to one of its operands), and the
//! whole op re-derived in f32 from the operands the file holds and compared per element against a
//! named ulp bound. The third case hides three of its seven keys behind `-inf`, and the first reads
//! one key of the seven it records, so an implementation that ignored the mask or the row count
//! could not pass both.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the ulp harness the golden op test files share
const attention = @import("ops").attention; // `build.zig` points this at `src/ops.zig`
const ulp_difference = compare.ulp_difference; // the three the shared harness holds
const worst_ulp_difference = compare.worst_ulp_difference;
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const attn_bin: []const u8 = ops_table.bytes_of("dense_attn.bin");
const ops_readme: []const u8 = @embedFile("ops/README.md");

/// The case kind this file is named for, the fifth of the second framing. Units: none. It is
/// `sample.op_id_dense_attn`, and the comptime block below pins this alias and the file's own first
/// header field each to `4`, so neither can move without the build failing.
const attn_op_id: u32 = sample.op_id_dense_attn;
/// Query heads the file records, `qwen4exp.attention.head_count`. Units: heads.
const head_count: u32 = 24;
/// KV heads the file records, `qwen4exp.attention.head_count_kv`. Units: heads.
const kv_head_count: u32 = 2;
/// Elements of one head, both `qwen4exp.attention.key_length` and `value_length`. Units: elements.
const head_elements: u32 = 256;
/// Query heads per KV head, the group size the graph's broadcast gives. Units: heads.
const ratio: u32 = head_count / kv_head_count; // 12
/// Key rows the file records, the longest case's context. Units: rows.
const rows: u32 = 7;
/// Count scalars of the aux section: head count, KV head count, `n_kv`, `query_pos`. Units: values.
const scalar_count: u32 = 4;
/// Values of the aux section: the four counts and one mask value per recorded key row. Units:
/// values.
const aux_values: u32 = scalar_count + rows; // 11
/// Values of `Q`: one head per query head. Units: values.
const q_values: u32 = head_count * head_elements; // 6 144
/// Values of the output gate, the same shape as `Q`. Units: values.
const gate_values: u32 = head_count * head_elements; // 6 144
/// Values of `K`, and the same of `V`: one head per KV head per recorded row. Units: values.
const kv_values: u32 = kv_head_count * rows * head_elements; // 3 584
/// Values of the input section: Q, the gate, K and V. Units: values.
const element_count: u32 = q_values + gate_values + 2 * kv_values; // 19 456
/// Values of the output section: the gated core, one vector per query head. Units: values.
const output_values: u32 = head_count * head_elements; // 6 144
/// Cases the file holds, exactly at `sample.op_case_count_max`: the widest walk the framing allows.
const case_count: u32 = 3;
/// Bytes of one case: the header and the three sections. Units: bytes.
const case_bytes: u64 = 16 + (element_count + aux_values + output_values) * 4; // 102 460
/// Input element offset of `Q`. Units: elements.
const q_at: u32 = 0;
/// Input element offset of the output gate. Units: elements.
const gate_at: u32 = q_values; // 6 144
/// Input element offset of `K`. Units: elements.
const k_at: u32 = q_values + gate_values; // 12 288
/// Input element offset of `V`. Units: elements.
const v_at: u32 = k_at + kv_values; // 15 872
/// Aux offset of `n_kv`, the rows a case reads. Units: values.
const n_kv_at: u32 = 2;
/// Aux offset of `query_pos`. Units: values.
const query_pos_at: u32 = 3;
/// Aux offset of the first mask value. Units: values.
const mask_at: u32 = scalar_count; // 4
/// The `kq_scale` of `qwen4exp.cpp:838`, `1.0f / sqrtf(256)`. Units: none. Exact in f32: 256 is a
/// power of two and its square root is 16.
const kq_scale: f32 = 0.0625;
/// Widest f32 difference the re-derived case may have from the recorded one. Units: ulps. It is the
/// worst the three cases measure, reached by case 2 at element 3 179 of its output, where the drawn
/// `Q` and `K` cancel inside a 256-term dot and a masked row leaves weights far below 1, so the
/// difference lands in the low bits of a small value; case 1's own worst is 3 760 ulps at element
/// 4 814 and case 0's is 3 ulps at element 240, where the one visible key leaves a softmax weight
/// of exactly 1.0 and only the dot order and the gate's exponential differ. The recompute test
/// prints each case's own worst and index, and the asserts after those lines pin this constant to
/// the largest of the three and each index to where it was measured.
const dense_attn_ulp_max: u32 = 3_985;
/// Widest f32 difference the gate step alone may add. Units: ulps. The core is re-derived first and
/// the `qwen4exp.cpp:849-852` sigmoid-and-multiply applied on top, so this is the worst the gate
/// test measures over case 1's 6 144 elements, at element 4 814; the gate test pins it to what it
/// measures, which is the same element the whole-case bound names for that case.
const dense_attn_gate_ulp_max: u32 = 3_760;
/// Worst distance from the recorded bytes of case 1 when every query head is re-derived from the
/// *other* KV head, as this file measures it; the head test keeps the two equal. Units: ulps. That
/// worst pair is a negative made value against a positive recorded one, so the count crosses zero
/// and includes the one step from -0.0 to +0.0. It is far outside `dense_attn_ulp_max`, which the
/// comptime block checks, so a bound grown wide enough to swallow a wrong mapping is a build error
/// and not a passing test.
const mirrored_worst_ulp: u32 = 2_179_754_183;
/// Element of case 1's output section where that mirrored re-derivation's worst sits; the head test
/// keeps it equal. Units: elements.
const mirrored_worst_index: u32 = 4_416;
/// Worst distance from the recorded bytes of case 1 when every value is gated by the sigmoid of the
/// gate of the next element of the same head, as this file measures it; the gate test keeps the two
/// equal. Units: ulps.
const shifted_gate_worst_ulp: u32 = 97_125_661;
/// Element of case 1's output section where that shifted-gate worst sits; the gate test keeps it
/// equal. Units: elements.
const shifted_gate_worst_index: u32 = 1_921;
/// Each case's own worst difference, and the element of its output section where that worst is
/// measured, in file order, as this file measures them. Units: ulps and elements. The recompute
/// test keeps both equal to what it measures, so a case that drifted from its own worst is caught
/// even when the maximum of the three stands still.
const case_worst_ulp = [_]u32{ 3, 3_760, 3_985 };
const case_worst_index = [_]u32{ 240, 4_814, 3_179 };
/// Output values each case reproduces bit for bit, and the count the recompute test prints
/// for it, in file order, as this file measures them. Units: values. The recompute test keeps
/// each equal to what it measures, so a golden byte that moves one value while leaving every
/// recorded worst ulp where it is fails a test and not only the printed line.
const case_exact_values = [_]u32{ 5_910, 3_653, 4_115 };
/// Output values of case 0 that move when a reader hands the op all seven recorded rows instead of
/// the one row the case declares, and the worst distance that answer has from the recorded output
/// section and the element it sits at, as this file measures them. The padding test keeps all three
/// equal to what it measures. Units: values, ulps and elements. The zeros of the padding rows enter
/// the row maximum and the sum of the exponentials, which is why 5 127 of the 6 144 values move.
const padded_differing_values: u32 = 5_127;
const padded_worst_ulp: u32 = 628_424_783;
const padded_worst_index: u32 = 6_010;
/// The worst difference the generator's own plain-f32 reference reports against ggml, as the
/// generated README records it. Units: ulps. The README test below makes the document keep naming
/// this number, which is how a regenerated file that moved the arithmetic is caught here rather
/// than in a review of the prose.
const readme_worst_ulp: u32 = 3984;

/// One case of the file, measured from the generated bytes.
const Case = struct {
    range: compare.CaseRange,
    n_kv: u32,
    query_pos: u32,
    hidden_rows: u32,
};

/// The three cases in file order: one key at position 0, seven keys at position 6, and seven keys
/// at position 3 with the last three hidden behind `-inf`.
const cases = [_]Case{
    .{
        .range = .{ .first_byte = 0, .last_byte = 102_460 },
        .n_kv = 1,
        .query_pos = 0,
        .hidden_rows = 0,
    },
    .{
        .range = .{ .first_byte = 102_460, .last_byte = 204_920 },
        .n_kv = 7,
        .query_pos = 6,
        .hidden_rows = 0,
    },
    .{
        .range = .{ .first_byte = 204_920, .last_byte = 307_380 },
        .n_kv = 7,
        .query_pos = 3,
        .hidden_rows = 3,
    },
};

comptime {
    // The fixture, not the reader: a file that is not the one this table describes would make every
    // range and offset below agree with the wrong bytes.
    assert(attn_bin.len == 307_380);
    assert(attn_op_id == 4); // the fifth kind, the number its own header field holds
    assert(std.mem.readInt(u32, attn_bin[0..4], .little) == 4); // the fifth kind, by its own header
    assert(cases.len == case_count);
    assert(cases.len == sample.op_case_count_max); // the widest walk the framing allows
    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
    assert(compare.cover_of(&cases, attn_bin.len) == .ok);
    assert(case_bytes * cases.len == attn_bin.len);
    assert(ratio == 12);
    assert(head_count == ratio * kv_head_count); // the broadcast is exact, with no remainder head
    // The byte map: each width and offset is the number the generated README records for that
    // operand, and each range ends where the next one begins.
    assert(q_values == 6_144); // Q at input element 0: 24 heads of 256 elements
    assert(gate_at == 6_144); // the output gate, the README's next offset
    assert(k_at == 12_288); // and K after it
    assert(v_at == 15_872); // and V after KV head 0's seven rows
    assert(kv_values == 3_584); // the gap those two offsets leave: 2 KV heads x 7 rows x 256
    assert(element_count == v_at + kv_values);
    assert(aux_values > scalar_count); // the mask row starts after the four counts
    assert(mask_at + rows == aux_values); // and runs to the end of the aux section
    assert(output_values == q_values); // one output vector per query head, and no more
    // One case prices out to the recorded byte range, and the three counts sit inside the limits
    // the walk enforces - the element count and the aux count by a wide margin, and the case count
    // exactly at its bound, which is what makes a fourth case a refusal and not a read.
    assert(case_bytes == 102_460);
    assert(element_count + 1 < sample.op_element_count_max); // one wider is still a legal header
    assert(aux_values + 1 < sample.op_aux_count_max);
    assert(output_values + 1 < sample.op_output_count_max);
    // The refusals below name each limit as a literal one above it, so a limit that moved is a
    // compile error here and not a header that quietly agrees with the moved guard.
    assert(99_585 == sample.op_element_count_max + 1);
    assert(513 == sample.op_aux_count_max + 1);
    assert(99_073 == sample.op_output_count_max + 1);
    // The widths the model's metadata gives, and the shapes the README records.
    assert(aux_values == 11); // four counts and one mask value per recorded row
    assert(output_values == 6_144); // the gated core, one vector per query head
    assert(mirrored_worst_ulp > dense_attn_ulp_max); // a wrong mapping stays outside the bound
    assert(shifted_gate_worst_ulp > dense_attn_gate_ulp_max); // and a shifted gate stays outside it
    assert(padded_worst_ulp > dense_attn_ulp_max); // and reading the padding stays outside it
    assert(readme_worst_ulp > 0); // the number the generated document names is a measurement
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
fn at(section: []const u8, index: u32) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
}

/// Test helper: the `index`th f32 of the `case_index`th case's input section.
fn input_at(case_index: u32, index: u32) f32 {
    assert(index < element_count); // the input section, not the aux section next to it
    return at(attn_bin[cases[case_index].range.first_byte + 16 ..], index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's aux section, the four counts first.
fn aux_at(case_index: u32, index: u32) f32 {
    assert(index < aux_values); // the aux section, not the output section next to it
    return at(attn_bin[cases[case_index].range.first_byte + 16 + element_count * 4 ..], index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's output section.
fn output_at(case_index: u32, index: u32) f32 {
    assert(index < output_values); // the output section, the last of the case
    const first = cases[case_index].range.first_byte + 16 + (element_count + aux_values) * 4;
    return at(attn_bin[first..], index);
}

/// Test helper: the `count` f32 values of the `case_index`th case's input section from `start`, as
/// the bytes the file holds. One call names one whole operand of the byte map.
fn input_part(case_index: u32, start: u32, count: u32) []const u8 {
    assert(start + count <= element_count); // inside the input section, not past its end
    const first = cases[case_index].range.first_byte + 16 + start * 4;
    return attn_bin[first .. first + count * 4];
}

/// Test helper: the aux section of the `case_index`th case, as the bytes the file holds.
fn aux_section(case_index: u32) []const u8 {
    const first = cases[case_index].range.first_byte + 16 + element_count * 4;
    assert(first + aux_values * 4 <= attn_bin.len); // the section lies inside the file
    return attn_bin[first .. first + aux_values * 4];
}

/// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
fn output_section(case_index: u32) []const u8 {
    const first = cases[case_index].range.first_byte + 16 + (element_count + aux_values) * 4;
    assert(first + output_values * 4 <= attn_bin.len); // the section lies inside the file
    return attn_bin[first .. first + output_values * 4];
}

/// Test helper: the `n_kv` a case declares, read from its own aux section. Units: rows.
fn case_n_kv(case_index: u32) u32 {
    const declared: f32 = aux_at(case_index, n_kv_at);
    assert(declared >= 1 and declared <= @as(f32, @floatFromInt(rows))); // a case reads whole rows
    const n: u32 = @intFromFloat(declared);
    assert(@as(f32, @floatFromInt(n)) == declared); // the count is held exactly
    return n;
}

/// Test helper: how many compared values were bit-identical: the number of values the caller
/// compared, less the count the shared report carries as different. `made` is the array it was
/// handed, and the assert fires for a caller that hands a report built from a longer section than
/// the one it asks about.
fn exact_values(report: compare.Report, made: []const f32) u32 {
    assert(report.differing_elements <= made.len); // the count came out of this very section
    return @intCast(made.len - report.differing_elements);
}

/// Test helper: the attention core of one query head of one case, before the gate, and the softmax
/// weights that produced it, re-derived in plain f32 from the operands the file holds. `kv_of` says
/// which recorded KV head the query head reads, which is the mapping under test; the arithmetic
/// follows the kernel: the in-order dot, then `* kq_scale`, then `+ slope * mask` with `slope` 1.0
/// (`ggml/src/ggml-cpu/ops.cpp:5647, :5655`), then the row maximum, the exponentials of the
/// differences, a `double` sum of the f32 exponentials, and the reciprocal folded into the weights
/// at the one `float` conversion of `:5682-5683`. `core` holds the 256 values and `weights` the
/// `rows` weights, those past the case's `n_kv` left at zero.
fn rederive_head(
    case_index: u32,
    head: u32,
    kv_of: u32,
    core: []f32,
    weights: []f32,
) void {
    assert(core.len == head_elements);
    assert(weights.len == rows);
    assert(head < head_count);
    assert(kv_of < kv_head_count);
    const n_kv = case_n_kv(case_index);
    const q_start = q_at + head * head_elements;
    const k_start = k_at + kv_of * rows * head_elements;
    const v_start = v_at + kv_of * rows * head_elements;
    var score: [rows]f32 = undefined;
    for (0..n_kv) |r| {
        const row: u32 = @intCast(r); // the readers of this file take a u32 element index
        var total: f32 = 0;
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            total += input_at(case_index, q_start + element) *
                input_at(case_index, k_start + row * head_elements + element);
        }
        score[row] = total * kq_scale + aux_at(case_index, mask_at + row);
    }
    for (n_kv..rows) |row| score[row] = std.math.inf(f32); // an impossible score for a row the
    // case never reads, so a maximum scan that reached one would fail the finite assert below
    var largest: f32 = -std.math.inf(f32);
    for (0..n_kv) |row| largest = @max(largest, score[row]);
    assert(std.math.isFinite(largest)); // a row with a visible key has a finite maximum
    var sum: f64 = 0;
    for (0..rows) |row| weights[row] = 0;
    for (0..n_kv) |row| {
        weights[row] = @exp(score[row] - largest);
        sum += @as(f64, weights[row]);
    }
    assert(sum > 0.0); // the row whose score is the maximum contributes 1.0, so the sum is never 0
    const reciprocal: f32 = @floatCast(1.0 / sum); // the one conversion of ops.cpp:5682-5683
    for (0..n_kv) |row| weights[row] *= reciprocal;
    for (0..head_elements) |e| {
        const element: u32 = @intCast(e); // the readers of this file take a u32 element index
        var total: f32 = 0;
        for (0..n_kv) |r| {
            const row: u32 = @intCast(r);
            total += weights[row] * input_at(case_index, v_start + row * head_elements + element);
        }
        core[element] = total;
    }
}

/// Test helper: the KV head of a query head, the mapping the graph is claimed to build.
fn kv_of_head(head: u32) u32 {
    assert(head < head_count);
    return head / ratio;
}

/// Test helper: the KV head mirrored across the group boundary, the wrong mapping the head test
/// re-derives with. Units: heads.
fn mirrored_head(head: u32) u32 {
    assert(head < head_count);
    return kv_head_count - 1 - kv_of_head(head);
}

/// Test helper: the whole op of one case, gated, re-derived in f32. `made` is written in the file's
/// own element order, head `h` at `h * 256`. The gate step is `qwen4exp.cpp:849-852`:
/// `out = core * (1 / (1 + expf(-gate)))`.
fn rederive_case(case_index: u32, kv_of: fn (u32) u32, made: []f32) void {
    assert(made.len == output_values);
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for (0..head_count) |h| {
        const head: u32 = @intCast(h); // the readers of this file take a u32 head index
        rederive_head(case_index, head, kv_of(head), &core, &weights);
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            const index = head * head_elements + element;
            const gate = input_at(case_index, gate_at + index);
            made[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
        }
    }
}

test "the dense attention file is three cases of the second framing's fifth kind" {
    var walk = try sample.OpCases.init(attn_bin, attn_op_id);
    var seen: u32 = 0;
    while (try walk.next()) |got| : (seen += 1) {
        try expectEqual(attn_op_id, got.op_id);
        try expectEqual(element_count, got.element_count);
        try expectEqual(aux_values, got.aux_count);
        try expectEqual(output_values, got.output_count);
        // The three sections tile the case, and the case tiles its slot in the file.
        try expectEqual(@as(u64, element_count) * 4, got.input_bytes);
        try expectEqual(@as(u64, aux_values) * 4, got.aux_bytes);
        try expectEqual(@as(u64, output_values) * 4, got.output_bytes);
        const sections = got.input_bytes + got.aux_bytes + got.output_bytes;
        try expectEqual(case_bytes - 16, sections);
        try expectEqualSlices(u8, input_part(seen, 0, element_count), got.input);
        try expectEqualSlices(u8, aux_section(seen), got.aux);
        const declared: f32 = @bitCast(
            std.mem.readInt(u32, got.aux[n_kv_at * 4 ..][0..4], .little),
        );
        try expectEqual(@as(f32, @floatFromInt(cases[seen].n_kv)), declared);
        try expectEqualSlices(u8, output_section(seen), got.output);
    }
    try expectEqual(case_count, seen);
    try expectEqual(@as(u64, 0), walk.rest.len); // the three cases cover the file exactly
}

/// Test helper: one case header of this framing. The counts are the file's own unless the caller
/// changes one, so each refusal below names the one count that moved.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

test "a header that is not this kind, that is empty, or that is past a limit is refused" {
    // The id comes first: a sixth kind of case is corrupt before any count of it is measured, and
    // the file itself is refused under the id it does not declare.
    const foreign = case_header(attn_op_id + 1, element_count, aux_values, output_values);
    try expectError(error.UnknownOp, sample.read_op_case(&foreign, attn_op_id));
    var other = try sample.OpCases.init(attn_bin, attn_op_id + 1);
    try expectError(error.UnknownOp, other.next());
    // An empty section is refused before the counts are priced: this header is empty *and* past the
    // element limit, and answers for being empty.
    const empty = case_header(attn_op_id, 0, 513, output_values);
    try expectError(error.EmptyOpCase, sample.read_op_case(&empty, attn_op_id));
    const no_aux = case_header(attn_op_id, element_count, 0, output_values);
    try expectError(error.EmptyOpCase, sample.read_op_case(&no_aux, attn_op_id));
    const no_output = case_header(attn_op_id, element_count, aux_values, 0);
    try expectError(error.EmptyOpCase, sample.read_op_case(&no_output, attn_op_id));
    // One above each limit, with the other two counts the file's own, so the bound itself is the
    // only thing that moved.
    const too_wide = case_header(attn_op_id, 99_585, aux_values, output_values);
    try expectError(error.TooManyOpElements, sample.read_op_case(&too_wide, attn_op_id));
    const too_many_aux = case_header(attn_op_id, element_count, 513, output_values);
    try expectError(error.TooManyOpAuxValues, sample.read_op_case(&too_many_aux, attn_op_id));
    const too_many_out = case_header(attn_op_id, element_count, aux_values, 99_073);
    try expectError(error.TooManyOpOutputValues, sample.read_op_case(&too_many_out, attn_op_id));
    // A header one element and one value wider than the file's own is still inside every limit, so
    // what refuses it is the buffer, not a count: 16 bytes hold no sections at all.
    const legal = case_header(attn_op_id, element_count + 1, aux_values + 1, output_values + 1);
    try expectError(error.TruncatedOpCase, sample.read_op_case(&legal, attn_op_id));
    // A file cut inside its last case is a short read, never a short case: the walk hands out the
    // two whole cases and refuses the third for want of its last byte.
    var cut = try sample.OpCases.init(attn_bin[0 .. attn_bin.len - 1], attn_op_id);
    for (0..2) |_| _ = try cut.next();
    try expectError(error.TruncatedOpCase, cut.next());
    try expectEqual(@as(u32, 2), cut.walked);
    // Three cases plus a fourth whole one: the walk hands out three and refuses the fourth by its
    // own count limit, before reading that header. Junk after the third reaches the same refusal.
    var four: [case_bytes * 4]u8 = undefined;
    @memcpy(four[0..attn_bin.len], attn_bin);
    @memcpy(four[attn_bin.len..][0..case_bytes], attn_bin[0..case_bytes]);
    var walk = try sample.OpCases.init(&four, attn_op_id);
    for (0..case_count) |_| _ = try walk.next();
    try expectError(error.OpCaseCountTooLarge, walk.next());
    try expectEqual(sample.op_case_count_max, walk.walked);
    var junk: [attn_bin.len + 1]u8 = undefined;
    @memcpy(junk[0..attn_bin.len], attn_bin);
    junk[attn_bin.len] = 0;
    var tail = try sample.OpCases.init(&junk, attn_op_id);
    for (0..case_count) |_| _ = try tail.next();
    try expectError(error.OpCaseCountTooLarge, tail.next());
    var foreign_walk = try sample.OpCases.init(&junk, attn_op_id + 1);
    try expectError(error.UnknownOp, foreign_walk.next());
}

test "the byte map puts Q, the gate, K and V at the offsets the README records" {
    try expectEqual(@as(u32, 0), q_at);
    try expectEqual(@as(u32, 6144), gate_at);
    try expectEqual(@as(u32, 12288), k_at);
    try expectEqual(@as(u32, 15872), v_at);
    try expectEqual(@as(u32, 19456), element_count);
    try expectEqual(@as(u32, 11), aux_values);
    try expectEqual(@as(u32, 6144), output_values);
    // Q of head 23 ends where the gate begins, the gate ends where K begins, and V of KV head 1 row
    // 6 ends where the input section does, so no offset below is off by a head or a row.
    try expectEqual(
        input_part(1, q_at, q_values).ptr + q_values * 4,
        input_part(1, gate_at, gate_values).ptr,
    );
    try expectEqual(
        input_part(1, gate_at, gate_values).ptr + gate_values * 4,
        input_part(1, k_at, kv_values).ptr,
    );
    try expectEqual(
        input_part(1, k_at, kv_values).ptr + kv_values * 4,
        input_part(1, v_at, kv_values).ptr,
    );
    try expectEqual(
        input_part(1, v_at, kv_values).ptr + kv_values * 4,
        input_part(1, 0, element_count).ptr + element_count * 4,
    );
    // One row of K is 256 values, and the file holds a KV head's rows contiguously: KV head 1
    // begins `rows` rows after KV head 0, which is the kv-head-major order the README records.
    try expectEqual(
        input_part(1, k_at + 1 * rows * head_elements, head_elements).ptr,
        input_part(1, k_at, head_elements).ptr + rows * head_elements * 4,
    );
    try expectEqual(@as(u64, 1024), input_part(1, k_at, head_elements).len);
    // The aux section sits between the input and output sections of every case, and the mask row
    // starts where the four counts end.
    try expectEqual(
        aux_section(1).ptr + aux_values * 4,
        output_section(1).ptr,
    );
}

test "each case declares the heads, the rows and the position it is run at" {
    for (cases, 0..) |record, i| {
        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
        try expectEqual(@as(f32, @floatFromInt(head_count)), aux_at(index, 0));
        try expectEqual(@as(f32, @floatFromInt(kv_head_count)), aux_at(index, 1));
        try expectEqual(@as(f32, @floatFromInt(record.n_kv)), aux_at(index, n_kv_at));
        try expectEqual(@as(f32, @floatFromInt(record.query_pos)), aux_at(index, query_pos_at));
        try expectEqual(record.n_kv, case_n_kv(index));
        // The mask of a case is one value per recorded row, whatever the case reads, and this file
        // hides rows rather than offsetting them: a visible row's mask value is exactly 0.
        var hidden: u32 = 0;
        for (0..rows) |row| {
            const mask = aux_at(index, @intCast(mask_at + row));
            if (mask == 0) continue;
            try expect(std.math.isInf(mask) and mask < 0);
            hidden += 1;
        }
        try expectEqual(record.hidden_rows, hidden);
        // Every recorded operand is finite, and so is everything the op wrote.
        for (0..kv_values) |element| {
            try expect(std.math.isFinite(input_at(index, @intCast(k_at + element))));
            try expect(std.math.isFinite(input_at(index, @intCast(v_at + element))));
        }
        for (0..output_values) |element| {
            try expect(std.math.isFinite(output_at(index, @intCast(element))));
        }
    }
}

test "the padding rows of the one-key case are zeros and the case names its own n_kv" {
    // Case 0 records seven rows and reads one, declaring that count itself. Rows 1..6 of both KV
    // heads are zeros, and row 0 of both is not, so the zeros are padding and not the operand.
    try expectEqual(@as(u32, 1), cases[0].n_kv);
    try expectEqual(@as(f32, 1), aux_at(0, n_kv_at));
    for (0..kv_head_count) |kv| {
        for (1..rows) |row| {
            const k_row = k_at + (kv * rows + row) * head_elements;
            const v_row = v_at + (kv * rows + row) * head_elements;
            for (0..head_elements) |element| {
                try expectEqual(@as(f32, 0), input_at(0, @intCast(k_row + element)));
                try expectEqual(@as(f32, 0), input_at(0, @intCast(v_row + element)));
            }
        }
        try expect(input_at(0, @intCast(k_at + kv * rows * head_elements)) != 0);
        try expect(input_at(0, @intCast(v_at + kv * rows * head_elements)) != 0);
    }
    // The seven-row cases draw every recorded row: the zeros belong to the one-key case alone, so a
    // reader cannot take the padding of one case for the shape of all three.
    for (1..case_count) |i| {
        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
        for (0..kv_head_count) |k| {
            const kv: u32 = @intCast(k);
            for (1..rows) |r| {
                const row: u32 = @intCast(r);
                try expect(input_at(index, k_at + (kv * rows + row) * head_elements) != 0);
            }
        }
    }
    try expectEqual(@as(u32, 7), case_n_kv(1));
    try expectEqual(@as(u32, 7), case_n_kv(2));
}

test "a mask of minus infinity removes its rows from the weights" {
    // Case 2 hides rows 4..6 of its seven. Recomputed, those weights are zero and the visible rows
    // keep a positive weight, and the visible weights are a softmax row that sums to 1.
    try expectEqual(@as(u32, 3), cases[2].hidden_rows);
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for ([_]u32{ 0, 7, 11, 12, 23 }) |head| {
        rederive_head(2, head, kv_of_head(head), &core, &weights);
        var sum: f32 = 0;
        for (0..4) |row| {
            try expect(weights[row] > 0); // a row under no mask keeps its weight
            sum += weights[row];
        }
        for (4..rows) |row| try expectEqual(@as(f32, 0), weights[row]);
        try expect(@abs(sum - 1) < 1e-6); // the reciprocal is of this row's sum, not another's
    }
    // The hidden rows hold drawn values, so a weight of zero is the mask's doing and not an empty
    // operand: each of rows 4..6 of both KV heads has a non-zero element.
    for (0..kv_head_count) |kv| for (4..rows) |row| {
        var drawn = false;
        const v_base: u32 = @intCast(v_at + (kv * rows + row) * head_elements);
        const k_base: u32 = @intCast(k_at + (kv * rows + row) * head_elements);
        for (0..head_elements) |element| {
            if (input_at(2, @intCast(v_base + element)) != 0) drawn = true;
            if (input_at(2, @intCast(k_base + element)) != 0) drawn = true;
        }
        try expect(drawn);
    };
    // The one-key case has one visible row, and so one weight of exactly 1.0: its softmax is exact.
    rederive_head(0, 0, kv_of_head(0), &core, &weights);
    try expectEqual(@as(f32, 1), weights[0]);
    for (1..rows) |row| try expectEqual(@as(f32, 0), weights[row]);
}

test "query head h reads kv head h/12, for every element of that head's output" {
    // The mapping the graph is claimed to build, checked against the recorded output of case 1, the
    // case that reads all seven rows of both KV heads: the declared group (`h / 12`) reproduces the
    // case, and the mirrored group reproduces almost nothing of it.
    var made: [output_values]f32 = undefined;
    var wrong: [output_values]f32 = undefined;
    rederive_case(1, kv_of_head, &made);
    const declared = worst_ulp_difference(&made, output_section(1));
    try expect(declared.worst_ulp <= dense_attn_ulp_max);
    rederive_case(1, mirrored_head, &wrong);
    const mirrored = worst_ulp_difference(&wrong, output_section(1));
    try expect(mirrored.differing_elements > 6000); // the heads that read the other KV head move
    try expectEqual(mirrored_worst_ulp, mirrored.worst_ulp); // pinned to this run's measurement
    try expectEqual(mirrored_worst_index, mirrored.worst_index); // and where that worst sits
    // The group boundary sits between heads 11 and 12, and each group is the whole 12 heads.
    try expectEqual(@as(u32, 0), kv_of_head(0));
    try expectEqual(@as(u32, 0), kv_of_head(11));
    try expectEqual(@as(u32, 1), kv_of_head(12));
    try expectEqual(@as(u32, 1), kv_of_head(23));
    // Head by head, every one of the 256 values of a head comes from that head's own KV head: an
    // output vector built half from one group and half from the other would fail here and pass the
    // whole-case loop above.
    var head_core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for (0..head_count) |h| {
        const head: u32 = @intCast(h); // the readers of this file take a u32 head index
        rederive_head(1, head, kv_of_head(head), &head_core, &weights);
        var inside: u32 = 0;
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            const index = head * head_elements + element;
            const gate = input_at(1, gate_at + index);
            const value = head_core[element] * (1.0 / (1.0 + @exp(-gate)));
            if (ulp_difference(value, output_at(1, index)) <= dense_attn_ulp_max) inside += 1;
        }
        try expectEqual(head_elements, inside);
    }
}

test "the gate is applied elementwise as sigmoid of the gate value" {
    // `qwen4exp.cpp:849-852`: the attention core times `1/(1 + expf(-gate))`, one gate value per
    // output value. The core is re-derived first and the gate step applied on top of it, so what is
    // measured here is the gate alone. `shifted` takes the gate of the next element of the same
    // head - a gate applied at the wrong offset, or held at one value across a head.
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    var gated: [output_values]f32 = undefined;
    var shifted: [output_values]f32 = undefined;
    var nonzero_core: u32 = 0;
    for (0..head_count) |h| {
        const head: u32 = @intCast(h); // the readers of this file take a u32 head index
        rederive_head(1, head, kv_of_head(head), &core, &weights);
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            const index = head * head_elements + element;
            if (core[element] != 0) nonzero_core += 1;
            const gate = input_at(1, gate_at + index);
            gated[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
            const neighbour = head * head_elements + (element + 1) % head_elements;
            const next = input_at(1, @intCast(gate_at + neighbour));
            shifted[index] = core[element] * (1.0 / (1.0 + @exp(-next)));
        }
    }
    const applied = worst_ulp_difference(&gated, output_section(1));
    try expectEqual(dense_attn_gate_ulp_max, applied.worst_ulp); // pinned to this run's measurement
    try expectEqual(case_worst_index[1], applied.worst_index); // the element the case test names
    const off = worst_ulp_difference(&shifted, output_section(1));
    try expectEqual(shifted_gate_worst_ulp, off.worst_ulp); // pinned to this run's measurement
    try expectEqual(shifted_gate_worst_index, off.worst_index); // and where that worst sits
    try expect(off.differing_elements > 6000);
    // The gate of this case is far from constant, and no core value is zero, so the quotient of the
    // recorded output and the re-derived core is a sigmoid for every value of the section.
    var gate_low: f32 = input_at(1, gate_at);
    var gate_high: f32 = input_at(1, gate_at);
    for (0..gate_values) |index| {
        gate_low = @min(gate_low, input_at(1, @intCast(gate_at + index)));
        gate_high = @max(gate_high, input_at(1, @intCast(gate_at + index)));
    }
    try expect(gate_high - gate_low > 1);
    try expectEqual(output_values, nonzero_core);
}

test "the whole case is recomputed within the recorded ulp difference" {
    var made: [output_values]f32 = undefined;
    var measured: [case_count]u32 = .{ 0, 0, 0 };
    for (0..case_count) |i| {
        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
        rederive_case(index, kv_of_head, &made);
        const report = worst_ulp_difference(&made, output_section(index));
        measured[index] = report.worst_ulp;
        const exact = exact_values(report, &made); // values that matched bit for bit
        std.debug.print(
            "dense attention case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
            .{ index, exact, output_values, report.worst_ulp, report.worst_index },
        );
        try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
        try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
        try expectEqual(case_exact_values[index], exact_values(report, &made)); // how many match
        try expect(report.worst_ulp <= dense_attn_ulp_max);
        try expect(report.differing_elements < output_values); // not every value drifts
    }
    // The bound is the worst of the three cases, and each case's own worst is named above: a
    // recompute that drifted one case further would move that case's number even if the maximum of
    // the three stood still.
    var largest: u32 = 0;
    for (measured) |worst| largest = @max(largest, worst);
    try expectEqual(dense_attn_ulp_max, largest);
    try expect(dense_attn_ulp_max >= 1); // a measured drift, not a bit-for-bit claim
}

test "the report names the first element of a tie for the worst distance" {
    // The report helper's own tie rule, pinned on a pair where two elements are each one ulp from
    // their recorded value: every ulp bound in this file is quoted at an element, and that element
    // is the first of the ones reaching the worst, not the last.
    const recorded = [_]u8{ 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x40 }; // 1.0f then 2.0f
    const made = [_]f32{ @bitCast(@as(u32, 0x3F7F_FFFF)), @bitCast(@as(u32, 0x4000_0001)) };
    const report = worst_ulp_difference(&made, &recorded);
    try expectEqual(@as(u32, 1), report.worst_ulp); // each value is one ulp off: a genuine tie
    try expectEqual(@as(u32, 0), exact_values(report, &made));
    try expectEqual(@as(u32, 2), report.differing_elements);
    try expectEqual(@as(u32, 0), report.worst_index); // the first of the two, not the second
}

test "the file's three cases disagree with each other" {
    for (0..case_count) |a| {
        for (a + 1..case_count) |b| {
            const parts = [_]struct { start: u32, count: u32 }{
                .{ .start = q_at, .count = q_values },
                .{ .start = gate_at, .count = gate_values },
                .{ .start = k_at, .count = kv_values },
                .{ .start = v_at, .count = kv_values },
            };
            for (parts) |part| {
                try expect(!std.mem.eql(
                    u8,
                    input_part(@intCast(a), part.start, part.count),
                    input_part(@intCast(b), part.start, part.count),
                )); // each operand of one case is drawn on a stream of its own
            }
            try expect(!std.mem.eql(u8, output_section(@intCast(a)), output_section(@intCast(b))));
        }
    }
}

/// Test helper: what no gated core of these cases can be: every recorded output value is a small
/// finite number, so a slot of `out` still carrying this pattern (a quiet NaN) was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the operands of the `case_index`th case, in the shape `src/ops/attention.zig` is
/// handed. `q` and `gate` are the whole sections; `k` and `v` hold only the `n_kv` rows the case
/// declares, in the order the op reads them, KV head `kv` at `kv * n_kv + row` -- which is not the
/// file's order, where every KV head holds all `rows` recorded rows. `mask` holds one value per row
/// the case reads. The return is that row count, read from the case's own aux section. Units: rows.
fn case_operands(case_index: u32, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) u32 {
    assert(q.len == q_values and gate.len == gate_values); // the two full sections of the case
    assert(k.len == kv_values and v.len == kv_values); // a buffer for every recorded row
    assert(mask.len == rows); // one mask value per recorded row, as the file holds them
    const n_kv = case_n_kv(case_index);
    assert(kv_head_count * n_kv * head_elements <= k.len); // the rows the op reads fit the buffer
    for (0..q_values) |column| q[column] = input_at(case_index, @intCast(q_at + column));
    for (0..gate_values) |column| gate[column] = input_at(case_index, @intCast(gate_at + column));
    for (0..kv_head_count) |kv| {
        for (0..n_kv) |row| {
            const from = (kv * rows + row) * head_elements; // the file's row of this KV head
            const to = (kv * n_kv + row) * head_elements; // and the op's row of that KV head
            for (0..head_elements) |element| {
                k[to + element] = input_at(case_index, @intCast(k_at + from + element));
                v[to + element] = input_at(case_index, @intCast(v_at + from + element));
            }
        }
    }
    for (0..n_kv) |row| mask[row] = aux_at(case_index, @intCast(mask_at + row));
    return n_kv;
}

/// Test helper: how many output values of `a` and `b` are not the same bits. Units: values.
fn bits_apart(a: []const f32, b: []const f32) u32 {
    assert(a.len == b.len); // two buffers of one shape, of the case's whole output
    assert(a.len % head_elements == 0); // whole head vectors, as every output section here is
    var apart: u32 = 0;
    for (a, b) |one, other| {
        if (@as(u32, @bitCast(one)) != @as(u32, @bitCast(other))) apart += 1;
    }
    return apart;
}

test "the area's attention answers each case at the worst that case measures" {
    // The op of `src/ops/attention.zig` on the recorded operands of all three cases: its output is
    // bit for bit the re-derivation this file already validates, so the ulp report it gets against
    // the recorded output section is the same one, at the same element, in both directions.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined; // the caller's scratch, wider than any case needs
    var out: [output_values]f32 = undefined;
    var made: [output_values]f32 = undefined;
    for (0..case_count) |i| {
        const index: u32 = @intCast(i); // the readers of this file take a u32 case index
        @memset(&out, unwritten); // a slot the op leaves unwritten stays a NaN no core value is
        const n_kv = case_operands(index, &q, &gate, &k, &v, &mask);
        const held = kv_head_count * n_kv * head_elements; // K and V values the case declares
        try attention(
            out[0..],
            q[0..],
            gate[0..],
            k[0..held],
            v[0..held],
            mask[0..n_kv],
            scores[0..rows],
            kq_scale,
            head_elements,
        );
        for (out) |value| try expect(std.math.isFinite(value)); // every output slot was written
        rederive_case(index, kv_of_head, &made); // the arithmetic this file already validates
        try expectEqual(@as(u32, 0), bits_apart(&out, &made)); // and the op agrees, bit for bit
        const report = worst_ulp_difference(&out, output_section(index));
        const exact = exact_values(report, &out); // values that matched bit for bit
        std.debug.print(
            "dense attention op case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
            .{ index, exact, output_values, report.worst_ulp, report.worst_index },
        );
        try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
        try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
        try expectEqual(case_exact_values[index], exact_values(report, &out)); // how many match
        try expect(report.worst_ulp <= dense_attn_ulp_max); // inside the bound the file names
    }
}

test "the op reads its group's KV head and nothing behind a mask of minus infinity" {
    // Case 1, the case that reads all seven rows of both KV heads: its two KV heads of operands
    // exchanged, so the op's own `h / 12` lands on the other group. That is the mirrored mapping
    // this file already measured, so its worst distance and the element it sits at are pinned to
    // those numbers, and both sit far outside the bound a right answer is inside.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined; // the caller's scratch, wider than any case needs
    var out: [output_values]f32 = undefined;
    var full: [output_values]f32 = undefined;
    var dropped: [output_values]f32 = undefined;
    var kept: [kv_values]f32 = undefined; // one KV head's worth, to exchange the two with
    const n_kv = case_operands(1, &q, &gate, &k, &v, &mask);
    const held = kv_head_count * n_kv * head_elements; // 3 584 values: this case reads every row
    try expectEqual(kv_values, held); // so the exchange below moves whole KV heads
    @memcpy(&kept, &k);
    for (0..head_elements) |column| {
        const element: u32 = @intCast(column); // the two cells below hold element counts
        for (0..n_kv) |r| {
            const row: u32 = @intCast(r);
            const zero: u32 = (0 * n_kv + row) * head_elements + element; // KV head 0's cell
            const one: u32 = (1 * n_kv + row) * head_elements + element; // and KV head 1's
            k[one] = kept[zero];
            k[zero] = kept[one];
        }
    }
    @memcpy(&kept, &v);
    for (0..head_elements) |column| {
        const element: u32 = @intCast(column); // the two cells below hold element counts
        for (0..n_kv) |r| {
            const row: u32 = @intCast(r);
            const zero: u32 = (0 * n_kv + row) * head_elements + element;
            const one: u32 = (1 * n_kv + row) * head_elements + element;
            v[one] = kept[zero];
            v[zero] = kept[one];
        }
    }
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    const swapped = worst_ulp_difference(&out, output_section(1));
    try expectEqual(mirrored_worst_ulp, swapped.worst_ulp); // the mirror this file measures
    try expectEqual(mirrored_worst_index, swapped.worst_index); // and where that worst sits
    try expect(swapped.differing_elements > 6_000); // over half the 6 144, so both groups move
    try expect(swapped.worst_ulp > dense_attn_ulp_max); // and it is outside the bound

    // Case 2 hides rows 4..6 of its seven. The same case with those rows left out of its operands
    // altogether -- four K rows, four V rows, four mask values -- answers the same bits as the
    // seven-row call: a hidden row carries no weight, and it moves neither the row maximum nor the
    // sum of the exponentials. Its V rows hold drawn values, so leaving them out changes operands.
    var k_short: [kv_values]f32 = undefined; // four rows of each of the two KV heads
    var v_short: [kv_values]f32 = undefined;
    var mask_short: [rows]f32 = undefined;
    const n_kv2 = case_operands(2, &q, &gate, &k, &v, &mask);
    try expectEqual(@as(u32, 7), n_kv2);
    var visible: u32 = 0; // the rows of case 2 that no mask hides
    for (0..n_kv2) |row| {
        if (mask[row] != 0) continue;
        for (0..kv_head_count) |kv| {
            const from = (kv * n_kv2 + row) * head_elements; // the row the case reads
            const to = (kv * 4 + visible) * head_elements; // and where the short operand holds it
            for (0..head_elements) |element| {
                k_short[to + element] = k[from + element];
                v_short[to + element] = v[from + element];
            }
        }
        mask_short[visible] = mask[row];
        visible += 1;
    }
    try expectEqual(@as(u32, 4), visible); // the file hides three of this case's seven
    for (0..kv_head_count) |kv| for (4..n_kv2) |row| {
        try expect(v[(kv * n_kv2 + row) * head_elements] != 0); // drawn values, not empty rows
    };
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv2],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    @memcpy(&full, &out); // the seven-row answer, the case as recorded
    try attention(
        dropped[0..],
        q[0..],
        gate[0..],
        k_short[0 .. kv_head_count * visible * head_elements],
        v_short[0 .. kv_head_count * visible * head_elements],
        mask_short[0..visible],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    try expectEqual(@as(u32, 0), bits_apart(&full, &dropped)); // the hidden rows moved no bit
    const hidden = worst_ulp_difference(&dropped, output_section(2));
    try expectEqual(case_worst_ulp[2], hidden.worst_ulp); // still this case's own measured worst
    try expectEqual(case_worst_index[2], hidden.worst_index); // at the element it sits at
}

test "the op reads the rows a case declares and not the padding the file records" {
    // Case 0 declares one key row and the file records seven, rows 1..6 of both KV heads all zeros.
    // Read as seven keys with that case's own mask row (seven zeros, nothing hidden), it answers
    // something else: the padding rows enter the row maximum and the sum, so the answer leaves the
    // bound the recorded case is inside. What selects the rows is the `n_kv` of the case's aux
    // section, and a reader that took the file's width for that count answers this instead.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined;
    var out: [output_values]f32 = undefined;
    const n_kv = case_operands(0, &q, &gate, &k, &v, &mask);
    try expectEqual(@as(u32, 1), n_kv); // the count the case declares for itself
    const held = kv_head_count * n_kv * head_elements; // 512 values: one row of each KV head
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    const declared = worst_ulp_difference(&out, output_section(0));
    try expectEqual(case_worst_ulp[0], declared.worst_ulp); // the declared count reproduces case 0
    try expectEqual(case_exact_values[0], exact_values(declared, &out)); // the count it measured
    for (0..rows) |row| mask[row] = 0; // the case's mask row has no hidden key to hold it back
    // The operands of a reader that takes the file's width for the case's count: with `rows` keys,
    // the file's own kv-head-major row order is already the order the op reads, so the seven
    // recorded rows -- rows 1..6 of both KV heads, the zeros this case pads with -- copy straight
    // into the buffers `case_operands` filled with the one row the case declares.
    for (0..kv_values) |element| {
        k[element] = input_at(0, @intCast(k_at + element));
        v[element] = input_at(0, @intCast(v_at + element));
    }
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..kv_values],
        v[0..kv_values],
        mask[0..rows],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    const padded = worst_ulp_difference(&out, output_section(0));
    try expectEqual(padded_differing_values, padded.differing_elements); // this measurement
    try expectEqual(padded_worst_ulp, padded.worst_ulp); // and to how far off it is
    try expectEqual(padded_worst_index, padded.worst_index); // and to where that worst sits
}

test "the README records the graph, the head map, the mask and the serve profile" {
    const needles = [_][]const u8{
        "## Dense attention (the second framing's fifth case kind)",
        "| dense_attn.bin |", // the per-case table row, the record of `n_kv` and `query_pos`
        "uint32_t op_id = 4",
        "`ggml_mul_mat(k, q)` at :2660",
        "ggml_prec_set_acc(kq, GGML_PREC_F32)` at :2665",
        "ggml_soft_max_ext(kq, kq_mask, kq_scale, hparams.f_max_alibi_bias)` at :2694",
        "`ggml_mul_mat(v, kq)` at",
        "ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849",
        "`ggml_mul(cur, gate_sigmoid)` at :852",
        "`ggml_flash_attn_ext` at :2632",
        "query head `h`",
        "reads KV head `h / 12`",
        "kv 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1",
        "`K` at 12288 and `V` at 15872",
        "the output gate at 6144",
        "then the `7` mask values at 4",
        "0.0, 0.0, 0.0, 0.0, -inf, -inf, -inf",
        "hides 3 of them",
        "rows 1..6 of",
        "`kq_scale` is `0.0625`",
        "`--kv int8` on the recorded command line",
        "LLAMA_FLASH_ATTN_TYPE_AUTO",
        "third_party/strata-llama/src/llama-context.cpp:3732-3738",
    };
    for (needles) |needle| try expect(std.mem.indexOf(u8, ops_readme, needle) != null);
    // The ulp bound the generated document names, spelled from the constant above so that a
    // regenerated file whose arithmetic moved fails here.
    var bound: [48]u8 = undefined;
    const measured = try std.fmt.bufPrint(&bound, "three cases is `{d}`", .{readme_worst_ulp});
    try expect(std.mem.indexOf(u8, ops_readme, measured) != null);
    try expect(std.mem.indexOf(u8, ops_readme, "three cases is `5000`") == null);
}
