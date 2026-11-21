//! The framing of one golden sample in `tests/golden/quant/`, the reader every golden test shares:
//! the 16-byte sample header, the guards that read it, and the walk over a whole file. A sample
//! declares its format, its element count and the width of its block section, and only the first
//! two are taken at face value: the block section is priced by `row_bytes` of
//! `src/gguf/tensor_type.zig`, and the file's own count only has to agree with that price. The
//! walk ends when the samples of a file cover it exactly, so a cut tail or trailing junk is a
//! refusal rather than a short read. The bytes come from `@embedFile`: nothing here opens a file.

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
