//! The framing of the golden files, the reader every golden test shares. One framing is a sample
//! of `tests/golden/quant/`: the 16-byte sample header, the guards that read it, and the walk over
//! a whole file. A sample declares its format, its element count and the width of its block
//! section, and only the first two are taken at face value: the block section is priced by
//! `row_bytes` of `src/gguf/tensor_type.zig`, and the file's own count only has to agree with that
//! price. The first framing for op files is a case of `tests/golden/ops/`: a 16-byte header of
//! four `u32` that declares a format, a vector width, a row count and an output length, and every
//! section length follows from those four, so an op file stores no length the reader has to trust
//! either. The second framing for op files covers the six case kinds of `tests/golden/ops/`: the
//! rope case of `mrope.bin`, the MoE router case of `router.bin`, the causal conv1d case of
//! `conv1d.bin`, the recurrent-step case of `gdn_step.bin`, the dense gated attention case of
//! `dense_attn.bin` and the hyper-connection case of `hc_mix.bin`. Its header declares the three
//! section counts of its own, because the length of
//! the second operand follows from no row of the first, and what the op writes follows from the op
//! rather than from a row count. Every walk ends only when what it reads
//! covers the file exactly, so a cut tail or trailing junk is a refusal rather than a short read.
//! The bytes come from `@embedFile`: nothing here opens a file.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at `src/quant.zig`

const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_f16 = @embedFile("quant/f16.bin");

/// Bytes of one sample header: `u32 type_id`, `u32 element_count`, `u64 byte_count`.
pub const header_bytes: u64 = 16;
/// Bytes of one dequantized value. Units: bytes per element.
pub const f32_bytes_per_element: u64 = 4;
/// Most elements one sample may declare. Units: elements. Every model sample holds this many, and
/// the limit is what keeps `element_count × 4` small before any multiply or slice happens.
pub const element_count_max: u32 = 4_096;
/// Samples each golden file takes from the model: the start of one tensor and the middle of the
/// largest one. Units: samples.
pub const model_sample_count: u32 = 2;
/// Most samples one golden file may hold, the model samples plus a synthetic one. Units: samples.
/// This is what bounds the walk of a file.
pub const sample_count_max: u32 = model_sample_count + 1;
/// Bytes of the first sample of `q4_k.bin`: 4096 elements is sixteen 256-element blocks of 144.
/// Sizes the buffers the refusal tests corrupt.
const q4_k_sample_bytes: u64 = header_bytes + 2_304 + 4_096 * f32_bytes_per_element;
/// Bytes of the first sample of `f16.bin`: 4096 elements, two stored bytes each, at four bytes of
/// value each. Sizes the buffers the byte-count tests corrupt.
const f16_sample_bytes: u64 = header_bytes + 8_192 + 4_096 * f32_bytes_per_element;

comptime {
    assert(header_bytes == @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64));
    // A model sample's element count is a whole number of blocks of each format these tests
    // read, so the size table prices one and meets no remainder; a count that was not aligned
    // would make every model sample of these files a refusal. The table's own answer is the
    // block-section length both corrupt-input buffers copy.
    assert((quant.row_bytes(.q4_k, element_count_max) catch 0) == 2_304);
    assert((quant.row_bytes(.f16, element_count_max) catch 0) == 8_192);
    // The corrupt inputs below are whole `q4_k` samples: that file holds exactly two of them.
    assert(q4_k_sample_bytes * 2 == samples_q4_k.len);
    // Its first sample is a model sample of that width, so the F16 tests can copy one whole.
    assert(samples_f16.len > f16_sample_bytes);
}

const TensorType = quant.TensorType; // the 13 formats `from_u32` knows

/// One sample: the format it declares, how many elements it holds, what its header states its
/// block section costs, and the two sections of its bytes. The blocks are the model's own bytes;
/// the values are what ggml made of them.
const Sample = struct {
    tensor_type: TensorType,
    element_count: u32,
    byte_count: u64, // what the header states, already checked against the size table
    block_bytes: []const u8, // both sections borrow the buffer the walk was handed
    value_bytes: []const u8,
};

const Progress = struct { sample: Sample, rest: []const u8 };

/// The sample at the front of `bytes`, and the bytes after it. `expected` is the format the file
/// is named for, so a sample that declares another type is corrupt, not a surprise. Every guard
/// below is the reason the slicing after it stays inside the buffer; each answers an error,
/// because a hand-assembled header is exactly what the refusal tests hand this function, and a
/// programmer's mistake is what the assertion at its end catches.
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
    // count that is not a whole number of blocks is refused here as `NotBlockAligned`. The
    // `TooManyElements` that `row_bytes` can answer is unreachable: the limit just above is far
    // smaller than `row_elements_max`.
    const table_bytes: u64 = try quant.row_bytes(kind, element_count);
    if (byte_count != table_bytes) return error.ByteCountMismatch;
    const value_bytes: u64 = element_count * f32_bytes_per_element;
    // Neither term exceeds `element_count_max × 4` bytes so the sum cannot wrap, and `bytes.len`
    // is at least `header_bytes` because of the guard at the top of this function.
    if (byte_count + value_bytes > bytes.len - header_bytes) return error.TruncatedSample;
    const sample: Sample = .{
        .tensor_type = kind,
        .element_count = element_count,
        .byte_count = byte_count,
        .block_bytes = bytes[header_bytes..][0..byte_count],
        .value_bytes = bytes[header_bytes + byte_count ..][0..value_bytes],
    };
    // Both sections are in hand, and every format in the table compresses: a sample's values are
    // never narrower than the blocks they came from (F32, at 4 bytes an element, is the tie).
    assert(sample.block_bytes.len <= sample.value_bytes.len);
    return .{ .sample = sample, .rest = bytes[header_bytes + byte_count + value_bytes ..] };
}

/// The samples of one golden file, in order: the walk ends only when the samples cover the file
/// exactly, so a cut tail or trailing junk is a refusal here and never a short read. Every slice
/// it hands out borrows `all`, which the caller owns for the whole walk.
pub const Samples = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: TensorType,
    walked: u32, // samples handed out so far; never above `sample_count_max`

    /// A file of samples of `expected` and no other format. An empty file holds no sample at all,
    /// which is a refusal, not an empty walk. A buffer shorter than one header starts a walk: the
    /// refusal comes from the read of the first sample, which is what keeps that refusal reachable
    /// for a buffer of any length.
    pub fn init(all: []const u8, expected: TensorType) !Samples {
        if (all.len == 0) return error.TruncatedSample; // an empty file holds no sample
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next sample, or `null` once the file is covered. The sample limit fires before the next
    /// header is read, so junk after the last whole sample answers `SampleCountTooLarge` and not
    /// the short read that walking off the end would give.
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

/// Test helper: every sample of a file, thrown away, so a refusal test can ask what the walk of a
/// whole buffer answers.
fn drain(all: []const u8, expected: TensorType) !void {
    var walk = try Samples.init(all, expected);
    while (try walk.next()) |_| {}
}

/// Bytes of one op case header: `u32 type_id`, `u32 vector_elements`, `u32 row_count` and
/// `u32 output_values`. The three section lengths follow from those four, which is why no op case
/// header carries a byte count for the reader to disagree with.
pub const case_header_bytes: u64 = 16;
/// Most elements one case may declare, for operand `b` and for one row of operand `a`.
/// Units: elements. It is the sample limit under another name, and it fires before any length is
/// derived: `case_vector_elements_max × case_row_count_max` is 65 536 elements, a count the size
/// table itself prices without refusing it.
pub const case_vector_elements_max: u32 = element_count_max;
/// Most rows of operand `a` one case may declare. Units: rows. The matvec cases were generated
/// with 16 rows of one model tensor each, and that is the most any case declares.
pub const case_row_count_max: u32 = 16;
/// Most f32 values one op case's output section may hold. Units: values. The widest output a
/// case of these files writes is one value per element of its input vector, which is what the
/// RMSNorm and the SwiGLU case declare, so this is the element limit under the output's own
/// name: at the bound the output section costs 4 096 x 4 = 16 384 bytes, and the count is
/// bounded before it is widened to `u64` and multiplied.
pub const case_output_values_max: u32 = case_vector_elements_max;
/// Most cases one op file may hold. Units: cases. `matvec.bin` holds one case for each of the
/// five formats its goldens start with — q4_K, q6_K, iq3_s, iq4_xs and bf16 — which is more than
/// the single-case files hold.
pub const case_count_max: u32 = 5;

/// One op case: what its header declares, and the three section lengths derived from that.
/// None of the three lengths comes from the file, and the walk slices by them.
pub const Case = struct {
    tensor_type: TensorType,
    vector_elements: u32, // elements of operand b, and of one row of operand a
    row_count: u32, // rows of operand a
    output_values: u32, // f32 values ggml wrote
    tensor_bytes: u64, // operand a, the model's own block bytes
    vector_bytes: u64, // operand b, f32
    output_bytes: u64, // the op's result, f32
};

const CaseProgress = struct { case: Case, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. `expected` is the format the file is
/// named for, or `null` for a file like `matvec.bin` that holds one case per format and so names
/// none. Every guard below is the reason the slicing after it stays inside the buffer, and each
/// answers an error a hand-assembled header can hand this function; the three limits are what keep
/// the derived lengths inside the integers that hold them before any of them is multiplied.
fn read_case(bytes: []const u8, expected: ?TensorType) !CaseProgress {
    if (bytes.len < case_header_bytes) return error.TruncatedCase; // bounds the header read
    const type_id = std.mem.readInt(u32, bytes[0..4], .little);
    const vector_elements = std.mem.readInt(u32, bytes[4..8], .little);
    const row_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_values = std.mem.readInt(u32, bytes[12..16], .little);
    const kind = try quant.from_u32(type_id); // refuses the ids outside the 13
    // A file that names one format refuses a case of any other; a file that names none accepts
    // every id the table knows, and only the size table prices what it then costs.
    const named: TensorType = expected orelse kind;
    if (kind != named) return error.TypeMismatch;
    // A case with nothing to read is refused before its counts are measured against the limits:
    // a header with no vector elements and 17 rows is an empty case, not an over-large one.
    if (vector_elements == 0 or row_count == 0 or output_values == 0) return error.EmptyCase;
    if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price
    if (row_count > case_row_count_max) return error.TooManyRows;
    if (output_values > case_output_values_max) return error.TooManyOutputValues;
    // Neither length is the file's: the rows of operand `a` are priced by the size table, so a
    // count that is not a whole number of blocks of the declared format answers
    // `NotBlockAligned` here. The `TooManyElements` that `row_bytes` can answer is unreachable:
    // the element and row limits above multiply to 65 536 elements, far under
    // `row_elements_max`.
    const row_elements: u64 = @as(u64, vector_elements) * row_count;
    const tensor_bytes: u64 = try quant.row_bytes(kind, row_elements);
    const vector_bytes: u64 = @as(u64, vector_elements) * f32_bytes_per_element;
    const output_bytes: u64 = @as(u64, output_values) * f32_bytes_per_element;
    // What the case costs altogether, header included: no term of the sum comes from the file, and
    // each is at most `case_row_count_max × case_vector_elements_max × 4` bytes, so the sum cannot
    // wrap in `u64`. The whole case has to be in hand before anything is sliced, which is why this
    // guard, not a bounds check on a slice, answers for a file cut inside a case.
    const consumed: u64 = case_header_bytes + tensor_bytes + vector_bytes + output_bytes;
    if (consumed > bytes.len) return error.TruncatedCase;
    const case: Case = .{
        .tensor_type = kind,
        .vector_elements = vector_elements,
        .row_count = row_count,
        .output_values = output_values,
        .tensor_bytes = tensor_bytes,
        .vector_bytes = vector_bytes,
        .output_bytes = output_bytes,
    };
    return .{ .case = case, .rest = bytes[consumed..] };
}

/// The cases of one op file, in order: the walk ends only when the cases cover the file exactly,
/// so a cut tail or trailing junk is a refusal and never a short read. Every slice it hands out
/// borrows `all`, which the caller owns for the whole walk.
pub const Cases = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: ?TensorType, // the format the file names, or `null` for a file of several formats
    walked: u32, // cases handed out so far; never above `case_count_max`

    /// A file of cases, either all of `expected` or, with `expected` null, of whatever format each
    /// case declares. An empty file holds no case at all, which is a refusal, not an empty walk. A
    /// buffer shorter than one header starts a walk: the refusal comes from reading the first case,
    /// which is what keeps that refusal reachable for a buffer of any length.
    pub fn init(all: []const u8, expected: ?TensorType) !Cases {
        if (all.len == 0) return error.TruncatedCase; // an empty file holds no case
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next case, or `null` once the file is covered. The case limit fires before the next
    /// header is read, so junk after the last whole case answers `CasesCountTooLarge` and not the
    /// short read that walking off the end would give.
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

/// Bytes of one case header of the second op framing: `u32 op_id`, `u32 element_count`, `u32
/// aux_count` and `u32 output_count`. As in the framing above, the three section lengths follow
/// from the four counts, so no case stores a byte count a reader could disagree with.
pub const op_header_bytes: u64 = 16;
/// The case id the rope golden declares and its reader asks for. Units: none. Its first header
/// field is an op id rather than a tensor format: a rope case's rotated operand is always f32, so
/// the format would name nothing, and its other operand is a length no row of the first has. The
/// second framing holds six case kinds: the rope file declares 0, the MoE router golden of
/// `router_test.zig` declares 1, the causal conv1d golden of `conv1d_test.zig` declares 2, the
/// recurrent-step golden of `gdn_step_test.zig` declares 3 and the dense gated attention golden of
/// `dense_attn_test.zig` declares 4 and the hyper-connection golden of `hc_mix_test.zig` declares
/// 5. The ids of the rope case and of the dense-attention case are constants of this file, 0 and 4
/// below; `op_id_router`, `op_id_conv1d` and `gdn_op_id` are constants of `router_test.zig`,
/// `conv1d_test.zig` and `gdn_step_test.zig`; and `op_id_hc_mix` below is the sixth of them.
pub const op_id_mrope: u32 = 0;
/// The fifth kind of case this framing holds: the dense gated attention of the qwen4exp model for
/// one query token, whose three cases are `tests/golden/ops/dense_attn.bin`. Units: none. Its
/// second operand is the four counts and the mask row of one query token, a length no row of its
/// first operand has -- every row there is one head of 256 values.
pub const op_id_dense_attn: u32 = 4;
/// The sixth kind of case this framing holds: the hyper-connection mix and combine of the qwen4exp
/// model for one token, whose two cases are `tests/golden/ops/hc_mix.bin`. Units: none. Its input
/// section holds the four streams, the gamma row and the block output, and for the mix case the
/// residual streams the combine adds to -- lengths no row of any earlier case has.
pub const op_id_hc_mix: u32 = 5;
/// Most elements one case of this framing may declare for the operand the op reads. Units:
/// elements. The recurrent-step case of `gdn_step.bin` sits exactly at the bound and prices
/// itself: 2 key heads x 128 of `q` and as many of `k`, 6 value heads x 128 of `v` and 6 states
/// of 128 x 128, so 99 584 elements and 398 336 bytes; the guard fires before that count is
/// widened and multiplied.
pub const op_element_count_max: u32 = 99_584;
/// Most values one case of this framing may declare for the operand the op reads second. Units:
/// values. The rope cases hold 16 positions, four for each of four tokens, and the conv cases 512
/// kernel values, four taps of each of 128 channels; the limit is that conv count exactly, priced
/// before any slice: 512 x 4 = 2 048 bytes.
pub const op_aux_count_max: u32 = 512;
/// Bytes of one value of the second operand's section. Units: bytes. That section holds `int32_t`
/// values for the rope and router kinds - the rope node insists its second operand is an `i32`
/// tensor (`ggml/src/ggml.c:4285`) - and the f32 kernel rows of the conv kind; the width is the
/// same 4 for both, which is why one constant prices every kind's section.
const aux_bytes_per_value: u64 = 4;
/// Most f32 values one case of this framing may write. Units: values. At the bound the output
/// section costs 99 072 x 4 = 396 288 bytes: the recurrent step's 6 heads x 128 of `o` plus its
/// 6 states of 128 x 128. That is one case's element count minus the 512 values of `q` and `k`
/// the step does not write back, so this is its own literal and not an alias of the constant
/// above; each rope case does declare the same count in both sections, pinned in `mrope_test.zig`.
pub const op_output_count_max: u32 = 99_072;
/// Cases one file of this framing holds. Units: cases. The rope file holds the query and the key
/// of one attention layer.
pub const op_case_count: u32 = 2;
/// Most cases one file of this framing may hold. Units: cases. One above what the rope file holds,
/// which is what makes a doubled rope file an input the walk refuses instead of reads.
pub const op_case_count_max: u32 = op_case_count + 1;

/// One case of the second framing: the four counts its header declares, the three section lengths
/// derived from them, and the three sections themselves. Every slice borrows the buffer the walk
/// was handed.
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
/// named for, so a case that declares another is corrupt, not a surprise. The three limits come
/// before any length is derived from a count, which is what keeps each derived length inside the
/// integer that holds it and the slicing after them inside the buffer.
pub fn read_op_case(bytes: []const u8, expected: u32) !OpCaseProgress {
    if (bytes.len < op_header_bytes) return error.TruncatedOpCase; // bounds the header read
    const op_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const aux_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_count = std.mem.readInt(u32, bytes[12..16], .little);
    // A file of this framing holds one case kind, so there is no table of known ids to look the
    // id up in: anything but the one the file is named for is a corrupt header, and it is refused
    // before a byte of any section is measured.
    if (op_id != expected) return error.UnknownOp;
    // A case with an empty section is refused before its counts are measured against the limits:
    // a header with no positions and an over-large element count is an empty case, not an
    // over-large one.
    if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;
    if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price
    if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;
    if (output_count > op_output_count_max) return error.TooManyOpOutputValues;
    // Each count is at most its limit above, so no product wraps and no sum of the three sections
    // can exceed 398 336 + 2 048 + 396 288 bytes. The whole case has to be in hand before anything
    // is sliced, which is why this guard, and not a bounds check on a slice, answers for a file
    // that is cut inside a case.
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
    // The three sections tile the case: no gap and no overlap between them. It fires when a section
    // is sliced at a length the header did not price - a length used twice would leave the three
    // sections short of the case that `consumed` prices.
    assert(consumed == op_header_bytes + case.input.len + case.aux.len + case.output.len);
    return .{ .case = case, .rest = bytes[@intCast(consumed)..] };
}

/// The cases of a file of the second framing, in order: the walk ends only when the cases cover
/// the file exactly, so a cut tail or trailing junk is a refusal and never a short read. Every
/// slice it hands out borrows `all`, which the caller owns for the whole walk.
pub const OpCases = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: u32, // the op id the file names
    walked: u32, // cases handed out so far; never above `op_case_count_max`

    /// A file of cases of `expected` and no other op. An empty file holds no case at all, which is
    /// a refusal, not an empty walk. A buffer shorter than one header starts a walk: the refusal
    /// comes from the read of the first case, which is what keeps that refusal reachable for a
    /// buffer of any length.
    pub fn init(all: []const u8, expected: u32) !OpCases {
        if (all.len == 0) return error.TruncatedOpCase; // an empty file holds no case
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next case, or `null` once the file is covered. The case limit fires before the next
    /// header is read, so junk after the last whole case answers `OpCaseCountTooLarge` and not the
    /// short read that walking off the end would give.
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

/// FNV-1a over every byte of `bytes`, in order: the value moves when any byte of the range moves,
/// and when two of its samples or cases trade places. Every checksum in the golden tests was read
/// off the generated file, so the tests that compare them pin the goldens bit for bit for the ops
/// that will be measured against them.
pub fn checksum(bytes: []const u8) u64 {
    assert(bytes.len > 0); // an empty range would pin nothing
    var hash: u64 = fnv_offset_basis;
    for (bytes) |byte| hash = (hash ^ byte) *% fnv_prime;
    return hash;
}

test "a sample that declares another format or an id outside the table is refused" {
    // Sixteen bytes hold a header and nothing else, so the error can only come from the type
    // check: nothing is sliced as block or value bytes before that check has passed.
    var header: [header_bytes]u8 = undefined;
    @memcpy(&header, samples_q4_k[0..header_bytes]); // Q4_K, 4096 elements, 2304 block bytes
    try std.testing.expectError(error.TypeMismatch, read_sample(&header, .q5_k));
    std.mem.writeInt(u32, header[0..4], 2, .little); // Q4_0, a ggml type outside the 13
    try std.testing.expectError(error.UnsupportedTensorType, read_sample(&header, .q4_k));
    // Id 0 is F32, a golden format, so `from_u32` accepts it and only the type check can refuse
    // it. With no elements declared, the empty guard fires on this input too, and the type answer
    // is the one given: an empty check above the type check answers `EmptySample` here instead.
    std.mem.writeInt(u32, header[0..4], 0, .little);
    std.mem.writeInt(u32, header[4..8], 0, .little);
    try std.testing.expectError(error.TypeMismatch, read_sample(&header, .q4_k));
    // The format the file is named for again, with the element count its header really holds: the
    // type and count guards pass, so only the buffer's length is left to refuse this one.
    std.mem.writeInt(u32, header[0..4], 12, .little); // Q4_K, the format asked for
    std.mem.writeInt(u32, header[4..8], element_count_max, .little);
    try std.testing.expectError(error.TruncatedSample, read_sample(&header, .q4_k));
}

test "a byte count that disagrees with the element count is refused" {
    // A whole Q4_K sample whose header then prices its block section one whole block too high
    // and one byte too low. Both are refused as a disagreement with the size table, which is what
    // pins `!=` rather than a bound that would let the short one through.
    var q4_k: [q4_k_sample_bytes]u8 = undefined;
    @memcpy(&q4_k, samples_q4_k[0..q4_k_sample_bytes]);
    std.mem.writeInt(u64, q4_k[8..16], 2_304 + 144, .little); // one whole Q4_K block too many
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&q4_k, .q4_k));
    std.mem.writeInt(u64, q4_k[8..16], 2_304 - 1, .little); // equality, not "the bytes fit"
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&q4_k, .q4_k));
    std.mem.writeInt(u64, q4_k[8..16], 2_304, .little);
    std.mem.writeInt(u32, q4_k[4..8], 4_095, .little); // one short of sixteen whole blocks
    try std.testing.expectError(error.NotBlockAligned, read_sample(&q4_k, .q4_k));

    // A whole F16 model sample, priced as an F32 row of the same 4096 elements: the block section
    // is what the table costs, and reading the wrong column of it is a byte-count disagreement.
    var wide: [f16_sample_bytes]u8 = undefined;
    @memcpy(&wide, samples_f16[0..f16_sample_bytes]);
    const stored: u64 = std.mem.readInt(u64, wide[8..16], .little);
    try std.testing.expectEqual(@as(u64, 8_192), stored); // 4096 elements at two bytes each
    std.mem.writeInt(u64, wide[8..16], element_count_max * f32_bytes_per_element, .little);
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&wide, .f16));
    // 8_191, one byte under the price of the same 4096 F16 elements, with every byte of the
    // sample still present. A guard reading `byte_count > table_bytes` passes this header and
    // hands back a whole sample, so this is the input that pins the `!=` and not only its `>` side.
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

    // One element over the limit with the byte count that count really prices: 4097 F32 elements
    // cost 16_388 bytes, and that pair is a legal row, so only the element limit stands between
    // this header and a row longer than the caller's buffer can hold.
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
    // The same no elements declaring 8 block bytes. `row_bytes` prices nothing at nothing, so the
    // empty answer has to come before that price is taken: a guard that also demanded
    // `byte_count == 0` would walk past this header and answer `ByteCountMismatch`.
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
    // One whole sample and a header that stops one byte short: junk after the samples. Reading
    // one sample hands back the whole one at the front and never looks past it, so the refusal
    // belongs to the walk, which reads the next header and finds only 15 of its 16 bytes.
    const tail: []const u8 = samples_q4_k[0 .. q4_k_sample_bytes + header_bytes - 1];
    var junk = try Samples.init(tail, .q4_k);
    _ = try junk.next(); // the whole sample at the front
    try std.testing.expectError(error.TruncatedSample, junk.next());
    // Three bytes of the last value of the last sample of `f16.bin` are missing, so the file
    // stops inside its third sample and only a walk that read two whole ones reaches it.
    const cut_file: []const u8 = samples_f16[0..49_239];
    var walk = try Samples.init(cut_file, .f16);
    _ = try walk.next(); // the first model sample, whole
    _ = try walk.next(); // and the second
    try std.testing.expectError(error.TruncatedSample, walk.next());
    // A buffer shorter than one header starts a walk, and its first read refuses: the
    // header-length guard belongs to the read, not to `init`, so a walk of any buffer starts.
    var short = try Samples.init(samples_q4_k[0 .. header_bytes - 1], .q4_k);
    try std.testing.expectError(error.TruncatedSample, short.next());
}

test "a file with more samples than the limit is refused, not walked to its end" {
    // Three whole Q4_K samples and a fourth header: the sample limit fires before that header is
    // read, so the answer is the count and not the short read walking into it would give.
    var many: [3 * q4_k_sample_bytes + header_bytes]u8 = undefined;
    const one: []const u8 = samples_q4_k[0..q4_k_sample_bytes];
    for (0..3) |copy| @memcpy(many[copy * one.len ..][0..one.len], one);
    @memcpy(many[3 * one.len ..][0..header_bytes], samples_q4_k[0..header_bytes]);
    try std.testing.expectError(error.SampleCountTooLarge, drain(&many, .q4_k));
    // `f16.bin` twice: six well-formed samples where the limit allows three, every one of them
    // agreeing with its own values, so nothing but the limit can stop this walk.
    const doubled_f16 = samples_f16 ++ samples_f16;
    try std.testing.expectError(error.SampleCountTooLarge, drain(doubled_f16, .f16));
    // `q4_k.bin` twice: 74_816 bytes of four whole samples where the limit allows three, with
    // nothing after them. A guard reading `walked > sample_count_max`, or one firing at four
    // rather than three, has no fifth sample to refuse and answers a walk of four samples.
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
