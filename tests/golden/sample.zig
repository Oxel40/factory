//! The framing of the golden files, the reader every golden test shares. A sample of
//! `tests/golden/quant/` declares its format, its element count and the width of its block
//! section, and only the first two are taken at face value: the block section is priced by
//! `row_bytes` of `src/gguf/tensor_type.zig`. An op case of `tests/golden/ops/` declares five
//! counts and derives every section length from them. Every walk ends only when what it reads
//! covers the file exactly: a cut tail or trailing junk is a refusal rather than a short read.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_f16 = @embedFile("quant/f16.bin");

/// Bytes of one sample header: `u32 type_id`, `u32 element_count`, `u64 byte_count`.
pub const header_bytes: u64 = 16;
/// Bytes of one dequantized value. Units: bytes per element.
pub const f32_bytes_per_element: u64 = 4;
/// Most elements one sample may declare, the count every model sample holds. Units: elements.
pub const element_count_max: u32 = 4_096;
/// Samples each golden file takes from the model. Units: samples.
pub const model_sample_count: u32 = 2;
/// Most samples one golden file may hold, the model samples plus a synthetic one. Units: samples.
pub const sample_count_max: u32 = model_sample_count + 1;
/// Bytes of one whole sample of `q4_k.bin`; sizes the buffers the refusal tests corrupt.
const q4_k_sample_bytes: u64 = header_bytes + 2_304 + 4_096 * f32_bytes_per_element;
/// Bytes of one whole sample of `f16.bin`; sizes the buffers the byte-count tests corrupt.
const f16_sample_bytes: u64 = header_bytes + 8_192 + 4_096 * f32_bytes_per_element;

comptime {
    assert(header_bytes == @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64));
    // A model sample's element count is a whole number of blocks of each format these tests
    // read, so the size table prices one and meets no remainder.
    assert((quant.row_bytes(.q4_k, element_count_max) catch 0) == 2_304);
    assert((quant.row_bytes(.f16, element_count_max) catch 0) == 8_192);
    // The corrupt inputs below are whole `q4_k` samples: that file holds exactly two of them.
    assert(q4_k_sample_bytes * 2 == samples_q4_k.len);
    // Its first sample is a model sample of that width, so the F16 tests can copy one whole.
    assert(samples_f16.len > f16_sample_bytes);
}

const TensorType = quant.TensorType; // the 13 formats `from_u32` knows

/// One sample: its format, element count, the block cost its header states, and its two sections.
const Sample = struct {
    tensor_type: TensorType,
    element_count: u32,
    byte_count: u64, // what the header states, already checked against the size table
    block_bytes: []const u8, // both sections borrow the buffer the walk was handed
    value_bytes: []const u8,
};

const Progress = struct { sample: Sample, rest: []const u8 };

/// The sample at the front of `bytes`, and the bytes after it. `expected` is the format the file
/// is named for, so a sample that declares another type is corrupt, not a surprise.
fn read_sample(bytes: []const u8, expected: TensorType) !Progress {
    if (bytes.len < header_bytes) return error.TruncatedSample; // bounds the header read
    const type_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const byte_count = std.mem.readInt(u64, bytes[8..16], .little);
    const kind = try quant.from_u32(type_id); // refuses the ids outside the 13
    if (kind != expected) return error.TypeMismatch;
    if (element_count == 0) return error.EmptySample;
    if (element_count > element_count_max) return error.TooManyElements; // before any multiply
    // The width of a row comes from the size table, never from the file's own byte count, so a
    // count that is not a whole number of blocks is refused here as `NotBlockAligned`.
    const table_bytes: u64 = try quant.row_bytes(kind, element_count);
    if (byte_count != table_bytes) return error.ByteCountMismatch;
    const value_bytes: u64 = element_count * f32_bytes_per_element;
    // Neither term exceeds `element_count_max × 4` bytes, so the sum cannot wrap.
    if (byte_count + value_bytes > bytes.len - header_bytes) return error.TruncatedSample;
    const sample: Sample = .{
        .tensor_type = kind,
        .element_count = element_count,
        .byte_count = byte_count,
        .block_bytes = bytes[header_bytes..][0..byte_count],
        .value_bytes = bytes[header_bytes + byte_count ..][0..value_bytes],
    };
    // Every format in the table compresses: values are never narrower than their blocks.
    assert(sample.block_bytes.len <= sample.value_bytes.len);
    return .{ .sample = sample, .rest = bytes[header_bytes + byte_count + value_bytes ..] };
}

/// The samples of one golden file, in order: the walk ends only when they cover it exactly.
pub const Samples = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: TensorType,
    walked: u32, // samples handed out so far; never above `sample_count_max`

    /// Samples of `expected` and no other format. An empty file is a refusal, not an empty walk.
    pub fn init(all: []const u8, expected: TensorType) !Samples {
        if (all.len == 0) return error.TruncatedSample; // an empty file holds no sample
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next sample, or `null` once the file is covered; the limit fires before the next read.
    pub fn next(self: *Samples) !?Sample {
        if (self.rest.len == 0) return null; // the samples cover the file
        if (self.walked == sample_count_max) return error.SampleCountTooLarge; // bounds the walk
        const progress = try read_sample(self.rest, self.expected);
        // Every sample takes at least its header, so each call moves the walk forward.
        assert(progress.rest.len < self.rest.len);
        self.walked += 1;
        assert(self.walked <= sample_count_max); // Postcondition: the walk keeps its own limit.
        self.rest = progress.rest;
        return progress.sample;
    }
};

/// Test helper: every sample of a file, thrown away, for a refusal test's whole-buffer walk.
fn drain(all: []const u8, expected: TensorType) !void {
    var walk = try Samples.init(all, expected);
    while (try walk.next()) |_| {}
}

/// Bytes of one op case header: its five `u32` counts, from which the section lengths follow.
pub const case_header_bytes: u64 = 20;
/// Most elements one case may declare, for operand `b` and one row of operand `a`. Units: elements.
pub const case_vector_elements_max: u32 = element_count_max;
/// Most rows of operand `a` one case may declare. Units: rows. The matvec cases were generated
/// with 16 rows of one model tensor each, and that is the most any case declares.
pub const case_row_count_max: u32 = 16;
/// Most f32 values one op case's output section may hold. Units: values.
pub const case_output_values_max: u32 = case_vector_elements_max;
/// Most cases one op file may hold: `matvec.bin` holds one per format of the model, 13. Units:
/// cases.
pub const case_count_max: u32 = 13;
/// The ggml id of Q8_K, the `vec_dot_type` of the K and IQ formats. No tensor of the model is
/// stored that way, so `src/gguf/tensor_type.zig` refuses the id on purpose and `row_bytes` never
/// sees it; only a case's `vec_dot` section is.
pub const q8_k_type_id: u32 = 15;
/// One Q8_K block (`block_q8_K` of `ggml-common.h`): 256 int8 quants, their float delta and 16
/// int16 quant sums. Units: elements, bytes.
const q8_k_block_elements: u64 = 256;
const q8_k_block_bytes: u64 = 4 + 256 + 16 * 2;

/// Bytes of the `vec_dot` section of a case: the size table `row_bytes` for the 13 tensor types,
/// and the Q8_K row for ggml's own id. An id that names neither is refused by `from_u32`, and a
/// width that is not a whole number of blocks of its type by `NotBlockAligned`. Callers bound the
/// width against `case_vector_elements_max` first, so no multiply here can wrap.
pub fn vec_dot_row_bytes(type_id: u32, elements: u64) !u64 {
    if (type_id != q8_k_type_id) return quant.row_bytes(try quant.from_u32(type_id), elements);
    if (elements % q8_k_block_elements != 0) return error.NotBlockAligned;
    return @divExact(elements, q8_k_block_elements) * q8_k_block_bytes;
}

comptime {
    // The width every matvec case declares for operand b, priced by the table the reader uses:
    // 2 560 elements are 10 whole Q8_K blocks and 80 whole Q8_0 ones.
    assert((vec_dot_row_bytes(q8_k_type_id, 2_560) catch 0) == 2_920);
    assert((vec_dot_row_bytes(8, 2_560) catch 0) == 2_720);
    // Q4_0, id 2: a ggml type that is neither a tensor type of the 13 nor a `vec_dot_type` of
    // one, so it has no price here at all.
    assert((vec_dot_row_bytes(2, 2_560) catch 0) == 0);
}

/// One op case: what its header declares, and the four section lengths derived from it.
pub const Case = struct {
    tensor_type: TensorType,
    vec_dot_type_id: u32, // the type ggml quantizes operand b to; 15 is Q8_K, no tensor's type
    vector_elements: u32, // elements of operand b, and of one row of operand a
    row_count: u32, // rows of operand a
    output_values: u32, // f32 values ggml wrote
    tensor_bytes: u64, // operand a, the model's own block bytes
    vector_bytes: u64, // operand b, f32
    vec_dot_bytes: u64, // operand b again, quantized to `vec_dot_type`
    output_bytes: u64, // the op's result, f32
};

const CaseProgress = struct { case: Case, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. `expected` is the format the file is
/// named for, or `null` for a file that holds one case per format.
fn read_case(bytes: []const u8, expected: ?TensorType) !CaseProgress {
    if (bytes.len < case_header_bytes) return error.TruncatedCase; // bounds the header read
    const type_id = std.mem.readInt(u32, bytes[0..4], .little);
    const vector_elements = std.mem.readInt(u32, bytes[4..8], .little);
    const row_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_values = std.mem.readInt(u32, bytes[12..16], .little);
    const vec_dot_id = std.mem.readInt(u32, bytes[16..20], .little);
    const kind = try quant.from_u32(type_id); // refuses the ids outside the 13
    // A file that names one format refuses a case of any other; one that names none accepts all.
    const named: TensorType = expected orelse kind;
    if (kind != named) return error.TypeMismatch;
    // A case with nothing to read is refused before its counts are measured against the limits:
    // a header with no vector elements and 17 rows is an empty case, not an over-large one.
    if (vector_elements == 0 or row_count == 0 or output_values == 0) return error.EmptyCase;
    if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price
    if (row_count > case_row_count_max) return error.TooManyRows;
    if (output_values > case_output_values_max) return error.TooManyOutputValues;
    // The rows of operand `a` are priced by the size table, so a count that is not a whole
    // number of blocks of the declared format answers `NotBlockAligned` here.
    const row_elements: u64 = @as(u64, vector_elements) * row_count;
    const tensor_bytes: u64 = try quant.row_bytes(kind, row_elements);
    const vector_bytes: u64 = @as(u64, vector_elements) * f32_bytes_per_element;
    // The vec_dot section is priced by the same size table operand a is, plus ggml's Q8_K, so a
    // `vec_dot_type_id` outside both answers `UnsupportedTensorType` and a width that is not a
    // whole number of its blocks answers `NotBlockAligned`.
    const vec_dot_bytes: u64 = try vec_dot_row_bytes(vec_dot_id, vector_elements);
    const output_bytes: u64 = @as(u64, output_values) * f32_bytes_per_element;
    // No term of the sum comes from the file, and each is bounded by the limits above, so it
    // cannot wrap in `u64`. The whole case must be in hand before anything is sliced.
    const consumed: u64 =
        case_header_bytes + tensor_bytes + vector_bytes + vec_dot_bytes + output_bytes;
    if (consumed > bytes.len) return error.TruncatedCase;
    const case: Case = .{
        .tensor_type = kind,
        .vec_dot_type_id = vec_dot_id,
        .vector_elements = vector_elements,
        .row_count = row_count,
        .output_values = output_values,
        .tensor_bytes = tensor_bytes,
        .vector_bytes = vector_bytes,
        .vec_dot_bytes = vec_dot_bytes,
        .output_bytes = output_bytes,
    };
    return .{ .case = case, .rest = bytes[consumed..] };
}

/// The cases of one op file, in order: the walk ends only when they cover it exactly.
pub const Cases = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: ?TensorType, // the format the file names, or `null` for a file of several formats
    walked: u32, // cases handed out so far; never above `case_count_max`

    /// Cases of `expected`, or of each case's own format when it is null; an empty file refuses.
    pub fn init(all: []const u8, expected: ?TensorType) !Cases {
        if (all.len == 0) return error.TruncatedCase; // an empty file holds no case
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next case, or `null` once the file is covered; the limit fires before the next read.
    pub fn next(self: *Cases) !?Case {
        if (self.rest.len == 0) return null; // the cases cover the file
        if (self.walked == case_count_max) return error.CasesCountTooLarge; // bounds the walk
        const progress = try read_case(self.rest, self.expected);
        // Every case takes at least its header, so each call moves the walk forward.
        assert(progress.rest.len < self.rest.len);
        self.walked += 1;
        assert(self.walked <= case_count_max); // Postcondition: the walk keeps its own limit.
        self.rest = progress.rest;
        return progress.case;
    }
};

/// Bytes of one second-framing case header: its four `u32` counts, from which lengths follow.
pub const op_header_bytes: u64 = 16;
/// The case kind of `mrope.bin`, from `ops_table.zig`. Units: none. Its first field is an op id.
pub const op_id_mrope: u32 = ops_table.op_id_of("mrope.bin");
/// The case kind of `dense_attn.bin`, from `ops_table.zig`. Units: none.
pub const op_id_dense_attn: u32 = ops_table.op_id_of("dense_attn.bin");
/// The case kind of `hc_mix.bin`, from `ops_table.zig`. Units: none.
pub const op_id_hc_mix: u32 = ops_table.op_id_of("hc_mix.bin");
/// Most elements one case of this framing may declare for the operand the op reads. Units:
/// elements. The recurrent-step case of `gdn_step.bin` sits exactly at the bound: 99 584
/// elements and 398 336 bytes, and the guard fires before that count is widened.
pub const op_element_count_max: u32 = 99_584;
/// Most values one case of this framing may declare for its second operand. Units: values.
pub const op_aux_count_max: u32 = 512;
/// Bytes of one value of the second operand's section. Units: bytes. That section holds `int32_t`
/// values for the rope and router kinds -- ggml/src/ggml.c, ggml_rope_impl, insists its second
/// operand is an `i32` tensor -- and the f32 kernel rows of the conv kind; both are 4 wide.
const aux_bytes_per_value: u64 = 4;
/// Most f32 values one case of this framing may write. Units: values. At the bound the output
/// section costs 396 288 bytes, the recurrent step's own count and not an alias of the
/// constant above.
pub const op_output_count_max: u32 = 99_072;
/// Cases most files of this framing hold: the rope file's query and key. Units: cases.
pub const op_case_count: u32 = 2;
/// Most cases one file of this framing may hold, one above what the rope file holds. Units: cases.
pub const op_case_count_max: u32 = op_case_count + 1;

/// One case of the second framing: its four header counts, the derived lengths, and the sections.
pub const OpCase = struct {
    op_id: u32, // which op's inputs these are
    element_count: u32, // f32 values of the operand the op reads
    aux_count: u32, // i32 positions, or the f32 kernel rows of a conv case
    output_count: u32, // f32 values the op wrote
    input_bytes: u64,
    aux_bytes: u64,
    output_bytes: u64,
    input: []const u8,
    aux: []const u8,
    output: []const u8,
};

const OpCaseProgress = struct { case: OpCase, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. `expected` is the op id the file is
/// named for, so a case that declares another is corrupt.
pub fn read_op_case(bytes: []const u8, expected: u32) !OpCaseProgress {
    if (bytes.len < op_header_bytes) return error.TruncatedOpCase; // bounds the header read
    const op_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const aux_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_count = std.mem.readInt(u32, bytes[12..16], .little);
    // A file of this framing holds one case kind, so there is no table of known ids to look
    // the id up in: anything but the one the file is named for is a corrupt header.
    if (op_id != expected) return error.UnknownOp;
    // A case with an empty section is refused before its counts are measured against the limits:
    // a header with no positions and a huge element count is an empty case, not a big one.
    if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;
    if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price
    if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;
    if (output_count > op_output_count_max) return error.TooManyOpOutputValues;
    // Each count is at most its limit above, so no product wraps and the three sections sum to
    // at most 796 672 bytes. The whole case must be in hand before anything is sliced.
    const input_bytes: u64 = @as(u64, element_count) * f32_bytes_per_element;
    const aux_bytes: u64 = @as(u64, aux_count) * aux_bytes_per_value;
    const output_bytes: u64 = @as(u64, output_count) * f32_bytes_per_element;
    const consumed: u64 = op_header_bytes + input_bytes + aux_bytes + output_bytes;
    if (consumed > bytes.len) return error.TruncatedOpCase;
    const case: OpCase = .{
        .op_id = op_id,
        .element_count = element_count,
        .aux_count = aux_count,
        .output_count = output_count,
        .input_bytes = input_bytes,
        .aux_bytes = aux_bytes,
        .output_bytes = output_bytes,
        .input = bytes[op_header_bytes..][0..input_bytes],
        .aux = bytes[op_header_bytes + input_bytes ..][0..aux_bytes],
        .output = bytes[op_header_bytes + input_bytes + aux_bytes ..][0..output_bytes],
    };
    // The three sections tile the case: no gap and no overlap between them.
    assert(consumed == op_header_bytes + case.input.len + case.aux.len + case.output.len);
    return .{ .case = case, .rest = bytes[@intCast(consumed)..] };
}

/// The cases of a second-framing file, in order: the walk ends only when they cover it exactly.
pub const OpCases = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: u32, // the op id the file names
    walked: u32, // cases handed out so far; never above `op_case_count_max`

    /// Cases of `expected` and no other op; an empty file is a refusal, not an empty walk.
    pub fn init(all: []const u8, expected: u32) !OpCases {
        if (all.len == 0) return error.TruncatedOpCase; // an empty file holds no case
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next case, or `null` once the file is covered; the limit fires before the next read.
    pub fn next(self: *OpCases) !?OpCase {
        if (self.rest.len == 0) return null; // the cases cover the file
        if (self.walked == op_case_count_max) return error.OpCaseCountTooLarge; // bounds the walk
        const progress = try read_op_case(self.rest, self.expected);
        // Every case takes at least its header, so each call moves the walk forward.
        assert(progress.rest.len < self.rest.len);
        self.walked += 1;
        assert(self.walked <= op_case_count_max); // Postcondition: the walk keeps its own limit.
        self.rest = progress.rest;
        return progress.case;
    }
};

/// FNV-1a 64-bit start value, the hash of an empty input. Units: none.
const fnv_offset_basis: u64 = 14_695_981_039_346_656_037;
/// FNV-1a 64-bit prime, the multiplier of one round. Units: none.
const fnv_prime: u64 = 10_995_116_282_11;

/// FNV-1a over every byte of `bytes`, in order: it moves when any byte moves or two samples swap.
pub fn checksum(bytes: []const u8) u64 {
    assert(bytes.len > 0); // an empty range would pin nothing
    var hash: u64 = fnv_offset_basis;
    for (bytes) |byte| hash = (hash ^ byte) *% fnv_prime;
    return hash;
}

test "a sample that declares another format or an id outside the table is refused" {
    // A header and nothing else: the error can only come from the type check.
    var header: [header_bytes]u8 = undefined;
    @memcpy(&header, samples_q4_k[0..header_bytes]); // Q4_K, 4096 elements, 2304 block bytes
    try std.testing.expectError(error.TypeMismatch, read_sample(&header, .q5_k));
    std.mem.writeInt(u32, header[0..4], 2, .little); // Q4_0, a ggml type outside the 13
    try std.testing.expectError(error.UnsupportedTensorType, read_sample(&header, .q4_k));
    // Id 0 is F32, a golden format, so only the type check can refuse it.
    std.mem.writeInt(u32, header[0..4], 0, .little);
    std.mem.writeInt(u32, header[4..8], 0, .little);
    try std.testing.expectError(error.TypeMismatch, read_sample(&header, .q4_k));
    // The asked-for format with its real element count: only the length can refuse it.
    std.mem.writeInt(u32, header[0..4], 12, .little); // Q4_K, the format asked for
    std.mem.writeInt(u32, header[4..8], element_count_max, .little);
    try std.testing.expectError(error.TruncatedSample, read_sample(&header, .q4_k));
}

test "a byte count that disagrees with the element count is refused" {
    // One whole block section too high and one byte too low: both disagree with the size
    // table, which pins `!=` rather than a bound that would let the short one through.
    var q4_k: [q4_k_sample_bytes]u8 = undefined;
    @memcpy(&q4_k, samples_q4_k[0..q4_k_sample_bytes]);
    std.mem.writeInt(u64, q4_k[8..16], 2_304 + 144, .little); // one whole Q4_K block too many
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&q4_k, .q4_k));
    std.mem.writeInt(u64, q4_k[8..16], 2_304 - 1, .little); // equality, not "the bytes fit"
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&q4_k, .q4_k));
    std.mem.writeInt(u64, q4_k[8..16], 2_304, .little);
    std.mem.writeInt(u32, q4_k[4..8], 4_095, .little); // one short of sixteen whole blocks
    try std.testing.expectError(error.NotBlockAligned, read_sample(&q4_k, .q4_k));

    // A whole F16 sample priced as an F32 row of the same 4096 elements.
    var wide: [f16_sample_bytes]u8 = undefined;
    @memcpy(&wide, samples_f16[0..f16_sample_bytes]);
    const stored: u64 = std.mem.readInt(u64, wide[8..16], .little);
    try std.testing.expectEqual(@as(u64, 8_192), stored); // 4096 elements at two bytes each
    std.mem.writeInt(u64, wide[8..16], element_count_max * f32_bytes_per_element, .little);
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&wide, .f16));
    // One byte under the price of the same 4096 F16 elements with every byte present: a guard
    // reading `byte_count > table_bytes` would hand this header back as a whole sample.
    std.mem.writeInt(u64, wide[8..16], 8_192 - 1, .little);
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&wide, .f16));
}

test "an element count over the limit is refused before its size is trusted" {
    // The limit, not the size table, is what answers here: `maxInt(u32)` elements is not a whole
    // number of Q4_K blocks, so a guard that sized the row first would say `NotBlockAligned`.
    var header: [header_bytes]u8 = undefined;
    @memcpy(&header, samples_q4_k[0..header_bytes]);
    std.mem.writeInt(u32, header[4..8], std.math.maxInt(u32), .little);
    try std.testing.expectError(error.TooManyElements, read_sample(&header, .q4_k));

    // One element over the limit with the byte count that count really prices: a legal row.
    std.mem.writeInt(u32, header[0..4], 0, .little); // F32, whose block is one element
    std.mem.writeInt(u32, header[4..8], element_count_max + 1, .little);
    std.mem.writeInt(u64, header[8..16], 16_388, .little); // 4097 elements at four bytes each
    const priced: u64 = try quant.row_bytes(.f32, element_count_max + 1);
    try std.testing.expectEqual(@as(u64, 16_388), priced); // the guard below this one accepts it
    try std.testing.expectError(error.TooManyElements, read_sample(&header, .f32));
}

test "an empty sample is refused, whatever its header states" {
    var header: [header_bytes]u8 = undefined;
    std.mem.writeInt(u32, header[0..4], 12, .little); // Q4_K, the format asked for
    std.mem.writeInt(u32, header[4..8], 0, .little); // no elements
    std.mem.writeInt(u64, header[8..16], 0, .little); // and no bytes: zero elements is not a row
    try std.testing.expectError(error.EmptySample, read_sample(&header, .q4_k));
    // The same no elements declaring 8 block bytes: the empty answer has to come before the
    // price is taken, or this header answers `ByteCountMismatch`.
    std.mem.writeInt(u64, header[8..16], 8, .little);
    try std.testing.expectError(error.EmptySample, read_sample(&header, .q4_k));
}

test "truncation inside a sample is refused" {
    // A header plus eight bytes of blocks: the block section is cut, not the value section.
    const cut_blocks: []const u8 = samples_q4_k[0 .. header_bytes + 8];
    try std.testing.expectError(error.TruncatedSample, read_sample(cut_blocks, .q4_k));
    // One whole block section and a single value byte: the value section is cut instead.
    const cut_values: []const u8 = samples_q4_k[0 .. header_bytes + 2_304 + 1];
    try std.testing.expectError(error.TruncatedSample, read_sample(cut_values, .q4_k));
    // One whole sample and a header one byte short: the walk reads the next 15 of 16 bytes.
    const tail: []const u8 = samples_q4_k[0 .. q4_k_sample_bytes + header_bytes - 1];
    var junk = try Samples.init(tail, .q4_k);
    _ = try junk.next(); // the whole sample at the front
    try std.testing.expectError(error.TruncatedSample, junk.next());
    // The file stops inside its third sample; only a walk that read two reaches this one.
    const cut_file: []const u8 = samples_f16[0..49_239];
    var walk = try Samples.init(cut_file, .f16);
    _ = try walk.next(); // the first model sample, whole
    _ = try walk.next(); // and the second
    try std.testing.expectError(error.TruncatedSample, walk.next());
    // The header-length guard belongs to the read, not to `init`.
    var short = try Samples.init(samples_q4_k[0 .. header_bytes - 1], .q4_k);
    try std.testing.expectError(error.TruncatedSample, short.next());
}

test "a file with more samples than the limit is refused, not walked to its end" {
    // Three whole samples and a fourth header: the count answers before that header is read.
    var many: [3 * q4_k_sample_bytes + header_bytes]u8 = undefined;
    const one: []const u8 = samples_q4_k[0..q4_k_sample_bytes];
    for (0..3) |copy| @memcpy(many[copy * one.len ..][0..one.len], one);
    @memcpy(many[3 * one.len ..][0..header_bytes], samples_q4_k[0..header_bytes]);
    try std.testing.expectError(error.SampleCountTooLarge, drain(&many, .q4_k));
    // `f16.bin` twice: six well-formed samples where the limit allows three.
    const doubled_f16 = samples_f16 ++ samples_f16;
    try std.testing.expectError(error.SampleCountTooLarge, drain(doubled_f16, .f16));
    // `q4_k.bin` twice: four whole samples where the limit allows three, nothing after them.
    const doubled_q4_k = samples_q4_k ++ samples_q4_k;
    try std.testing.expectError(error.SampleCountTooLarge, drain(doubled_q4_k, .q4_k));
}

test "the walk covers a file exactly, and an empty file is refused" {
    const File = struct { bytes: []const u8, kind: TensorType, samples: u32 };
    // Each count is read off the generated file, not derived from the limit above it.
    const files = [_]File{
        .{ .bytes = samples_q4_k, .kind = .q4_k, .samples = 2 },
        .{ .bytes = samples_f16, .kind = .f16, .samples = 3 },
    };
    for (files) |file| {
        var walk = try Samples.init(file.bytes, file.kind);
        var before: u64 = file.bytes.len;
        var covered: u64 = 0;
        while (try walk.next()) |one| {
            const consumed: u64 = header_bytes + one.block_bytes.len + one.value_bytes.len;
            assert(consumed == before - walk.rest.len); // one sample at a time, no overlap
            covered += consumed;
            before = walk.rest.len;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the samples cover the file
        try std.testing.expectEqual(file.bytes.len, covered); // and every byte of it is a sample
        try std.testing.expectEqual(file.samples, walk.walked); // the walk counts its samples
    }
    try std.testing.expectError(error.TruncatedSample, Samples.init("", .q4_k));
}
