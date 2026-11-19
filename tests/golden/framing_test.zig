//! The framing of the golden samples in `tests/golden/quant/`, checked against the size table of
//! `src/gguf/tensor_type.zig`: the type id a file declares, its `byte_count` against
//! `element_count / block elements × block bytes`, and the samples covering the file exactly.
//! Beyond the framing, one checksum per file and the F32 rule (a sample's values are its own
//! block bytes) pin the sample bytes themselves, which no framing rule can see. The bytes come
//! from `@embedFile`, so nothing here opens a file or reads the model.

const std = @import("std");
const assert = std.debug.assert;
const tensor_type_module = @import("tensor_type"); // `build.zig` points this at `src/gguf/`
const TensorType = tensor_type_module.TensorType;

const samples_f32 = @embedFile("quant/f32.bin");
const samples_f16 = @embedFile("quant/f16.bin");
const samples_bf16 = @embedFile("quant/bf16.bin");
const samples_q8_0 = @embedFile("quant/q8_0.bin");
const samples_q2_0 = @embedFile("quant/q2_0.bin");
const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_q5_k = @embedFile("quant/q5_k.bin");
const samples_q6_k = @embedFile("quant/q6_k.bin");
const samples_iq3_xxs = @embedFile("quant/iq3_xxs.bin");
const samples_iq4_nl = @embedFile("quant/iq4_nl.bin");
const samples_iq3_s = @embedFile("quant/iq3_s.bin");
const samples_iq2_s = @embedFile("quant/iq2_s.bin");
const samples_iq4_xs = @embedFile("quant/iq4_xs.bin");

/// Bytes of one sample header: `u32 type_id`, `u32 element_count`, `u64 byte_count`.
const header_bytes: u64 = 16;
/// Bytes of one dequantized value. Units: bytes per element.
const f32_bytes_per_element: u64 = 4;
/// Most elements one sample may declare. Units: elements. Every model sample holds this many,
/// and the limit is what keeps `element_count × 4` small before any slice is taken.
const element_count_max: u32 = 4_096;
/// Most samples one golden file may hold. Units: samples. Two from the model, plus one synthetic.
const sample_count_max: u32 = 3;
/// Model samples per golden file: the start of the first tensor of that format, and the middle of
/// the largest one. Units: samples.
const model_sample_count: u32 = 2;
/// One golden file's size budget. Units: bytes, over all thirteen files together.
const file_bytes_max: u64 = 1_048_576;
/// Boundary values in the synthetic F16 and BF16 samples: +0, -0, +inf, -inf, NaN, the smallest
/// subnormal and the largest finite value. Units: elements.
const special_count: u32 = 7;
/// Bytes of a synthetic sample: its header, the stored two-byte patterns, and their f32 values.
const special_sample_bytes: u64 = header_bytes + special_count * 2 + special_count * 4;
/// Bytes of the first sample of `q4_k.bin`: 4096 elements is sixteen 256-element blocks of 144.
const q4_k_sample_bytes: u64 = header_bytes + 2_304 + 4_096 * f32_bytes_per_element;
/// FNV-1a 64-bit start value, the hash of an empty input. Units: none.
const fnv_offset_basis: u64 = 14_695_981_039_346_656_037;
/// FNV-1a 64-bit prime, the multiplier of one round. Units: none.
const fnv_prime: u64 = 10_995_116_282_11;
/// Byte pairs the F32 rule compares: both samples of `f32.bin`, each holding `element_count_max`
/// elements in its block section and its value section. Units: byte pairs.
const f32_compared_pairs: u64 = 32_768;

comptime {
    assert(header_bytes == @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64));
    // A sample's element count is a whole number of blocks of every format in the table, so
    // `row_bytes` can be handed one without meeting a remainder.
    assert(element_count_max % tensor_type_module.block_elements_max == 0);
    assert(sample_count_max >= model_sample_count); // the two model samples always fit
    // The corrupt inputs below are whole `q4_k` samples: that file holds exactly two of them.
    assert(q4_k_sample_bytes * 2 == samples_q4_k.len);
}

const Sample = struct {
    tensor_type: TensorType,
    element_count: u32,
    byte_count: u64,
    block_bytes: []const u8,
    value_bytes: []const u8,
};

const Progress = struct { sample: Sample, rest: []const u8 };

/// The sample at the front of `bytes`, and the bytes after it. `expected` is the format the file
/// is named for: a sample that declares another type is corrupt, not a surprise.
fn read_sample(bytes: []const u8, expected: TensorType) !Progress {
    if (bytes.len < header_bytes) return error.TruncatedSample; // bounds the slicing below
    const type_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const byte_count = std.mem.readInt(u64, bytes[8..16], .little);
    const kind = try tensor_type_module.from_u32(type_id); // refuses ids outside the 13
    if (kind != expected) return error.TypeMismatch;
    if (element_count == 0) return error.EmptySample;
    if (element_count > element_count_max) return error.TooManyElements; // before the multiply
    // The width comes from the size table, never from the file's own `byte_count`, so an element
    // count that is not a whole number of blocks is refused here as `NotBlockAligned`.
    const table_bytes: u64 = try tensor_type_module.row_bytes(kind, element_count);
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

/// Every sample in `all`, of `expected` and no other type, covering `all` exactly: the walk ends
/// only when nothing is left, so a file with a cut tail or trailing junk fails here.
fn check_file(all: []const u8, expected: TensorType) !u32 {
    if (all.len == 0) return error.TruncatedSample; // an empty file holds no samples
    var rest: []const u8 = all;
    var count: u32 = 0;
    while (rest.len > 0) {
        if (count == sample_count_max) return error.SampleCountTooLarge; // bounds the walk
        rest = (try read_sample(rest, expected)).rest;
        count += 1;
    }
    return count;
}

/// FNV-1a over every byte of `bytes`, in order: the value moves when any byte of the file moves,
/// and when two of its samples trade places. Every `checksum` in the table below was read off the
/// generated file, so the test that compares them pins the goldens bit for bit for the
/// dequantizers that will be measured against them.
fn checksum(bytes: []const u8) u64 {
    assert(bytes.len > 0); // an empty file would pin nothing
    var hash: u64 = fnv_offset_basis;
    for (bytes) |byte| hash = (hash ^ byte) *% fnv_prime;
    return hash;
}

/// One row per golden file: the embedded bytes, the format its name names, and the sizes measured
/// from the generated file. Units: bytes, and samples.
const Golden = struct {
    bytes: []const u8,
    kind: TensorType,
    samples: u32,
    model_bytes: u64, // `byte_count` of a 4096-element model sample of this format
    file_bytes: u64, // the whole file's length
    checksum: u64, // FNV-1a over those bytes, read off the generated file
};

const golden = [_]Golden{
    .{
        .bytes = samples_f32,
        .kind = .f32,
        .samples = 2,
        .model_bytes = 16_384,
        .file_bytes = 65_568,
        .checksum = 0xe5d9_c213_7e11_e615,
    },
    .{
        .bytes = samples_f16,
        .kind = .f16,
        .samples = 3,
        .model_bytes = 8_192,
        .file_bytes = 49_242,
        .checksum = 0xc860_2626_c415_0cf6,
    },
    .{
        .bytes = samples_bf16,
        .kind = .bf16,
        .samples = 3,
        .model_bytes = 8_192,
        .file_bytes = 49_242,
        .checksum = 0x5c52_56bd_d9c3_302e,
    },
    .{
        .bytes = samples_q8_0,
        .kind = .q8_0,
        .samples = 2,
        .model_bytes = 4_352,
        .file_bytes = 41_504,
        .checksum = 0x690b_aa59_1d65_04fd,
    },
    .{
        .bytes = samples_q2_0,
        .kind = .q2_0,
        .samples = 2,
        .model_bytes = 1_152,
        .file_bytes = 35_104,
        .checksum = 0x6fc2_96ae_5903_00bb,
    },
    .{
        .bytes = samples_q4_k,
        .kind = .q4_k,
        .samples = 2,
        .model_bytes = 2_304,
        .file_bytes = 37_408,
        .checksum = 0x76e1_d569_0f98_1150,
    },
    .{
        .bytes = samples_q5_k,
        .kind = .q5_k,
        .samples = 2,
        .model_bytes = 2_816,
        .file_bytes = 38_432,
        .checksum = 0xc494_3c02_959a_ba52,
    },
    .{
        .bytes = samples_q6_k,
        .kind = .q6_k,
        .samples = 2,
        .model_bytes = 3_360,
        .file_bytes = 39_520,
        .checksum = 0x8fa5_ede2_6547_3788,
    },
    .{
        .bytes = samples_iq3_xxs,
        .kind = .iq3_xxs,
        .samples = 2,
        .model_bytes = 1_568,
        .file_bytes = 35_936,
        .checksum = 0x808d_3963_f860_8754,
    },
    .{
        .bytes = samples_iq4_nl,
        .kind = .iq4_nl,
        .samples = 2,
        .model_bytes = 2_304,
        .file_bytes = 37_408,
        .checksum = 0x8777_b997_e04a_36c9,
    },
    .{
        .bytes = samples_iq3_s,
        .kind = .iq3_s,
        .samples = 2,
        .model_bytes = 1_760,
        .file_bytes = 36_320,
        .checksum = 0xeb63_4c03_ee73_af4c,
    },
    .{
        .bytes = samples_iq2_s,
        .kind = .iq2_s,
        .samples = 2,
        .model_bytes = 1_312,
        .file_bytes = 35_424,
        .checksum = 0x7986_ee3b_cecf_6427,
    },
    .{
        .bytes = samples_iq4_xs,
        .kind = .iq4_xs,
        .samples = 2,
        .model_bytes = 2_176,
        .file_bytes = 37_152,
        .checksum = 0xfdb4_d380_bb0b_f0c6,
    },
};

comptime {
    // The table names every format `tensor_type.zig` declares, not a sample of them.
    assert(golden.len == @typeInfo(TensorType).@"enum".field_names.len);
}

test "every golden file is whole samples of the format its name names" {
    for (golden) |file| {
        const found: u32 = try check_file(file.bytes, file.kind);
        try std.testing.expectEqual(file.samples, found);
        var rest: []const u8 = file.bytes;
        for (0..file.samples) |index| {
            const progress = try read_sample(rest, file.kind);
            try std.testing.expectEqual(file.kind, progress.sample.tensor_type);
            const model = index < model_sample_count;
            const want_elements: u32 = if (model) element_count_max else special_count;
            const want_bytes: u64 = if (model) file.model_bytes else special_count * 2;
            try std.testing.expectEqual(want_elements, progress.sample.element_count);
            try std.testing.expectEqual(want_bytes, progress.sample.byte_count);
            const consumed: u64 = header_bytes + progress.sample.block_bytes.len +
                progress.sample.value_bytes.len;
            try std.testing.expectEqual(consumed, rest.len - progress.rest.len);
            rest = progress.rest;
        }
        try std.testing.expectEqual(@as(u64, 0), rest.len); // the samples cover the file
    }
}

test "each golden file's size is the samples that hold it, and all thirteen fit the budget" {
    var total: u64 = 0;
    for (golden) |file| {
        try std.testing.expectEqual(file.file_bytes, file.bytes.len);
        total += file.file_bytes;
    }
    // The sum is bounded, not summed again: each literal above is pinned to its file's length.
    try std.testing.expect(total < file_bytes_max);
}

test "the f16 and bf16 synthetic samples hold what ggml made of the special bit patterns" {
    const Case = struct {
        bytes: []const u8,
        kind: TensorType,
        patterns: [special_count]u16, // the stored bit patterns the sample's blocks hold
        made: [special_count]u32, // the f32 bit patterns ggml made from them
    };
    const cases = [_]Case{
        .{
            .bytes = samples_f16,
            .kind = .f16,
            .patterns = .{ 0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x0001, 0x7BFF },
            .made = .{
                0x0000_0000, // +0
                0x8000_0000, // -0
                0x7F80_0000, // +inf
                0xFF80_0000, // -inf
                0x7FC0_0000, // NaN
                0x3380_0000, // 2^-24 = 5.9604645e-8
                0x477F_E000, // 65504.0, the largest finite f16
            },
        },
        .{
            .bytes = samples_bf16,
            .kind = .bf16,
            .patterns = .{ 0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x7F7F },
            .made = .{
                0x0000_0000, // +0
                0x8000_0000, // -0
                0x7F80_0000, // +inf
                0xFF80_0000, // -inf
                0x7FC0_0000, // NaN
                0x0001_0000, // 2^-133 = 9.1834763e-41
                0x7F7F_0000, // 3.3895314e38, the largest finite bf16
            },
        },
    };
    for (cases) |case| {
        const tail: []const u8 = case.bytes[case.bytes.len - special_sample_bytes ..];
        const declared_id: u32 = std.mem.readInt(u32, tail[0..4], .little);
        try std.testing.expectEqual(@backingInt(case.kind), declared_id);
        const declared_elements: u32 = std.mem.readInt(u32, tail[4..8], .little);
        try std.testing.expectEqual(@as(u32, special_count), declared_elements);
        const declared_bytes: u64 = std.mem.readInt(u64, tail[8..16], .little);
        try std.testing.expectEqual(@as(u64, special_count) * 2, declared_bytes);
        const block_bytes: u64 = special_count * 2; // two stored bytes per element
        const value_bytes: u64 = special_count * 4; // one f32 per element
        const blocks: []const u8 = tail[header_bytes..][0..block_bytes];
        const values: []const u8 = tail[header_bytes + block_bytes ..][0..value_bytes];
        for (case.patterns, 0..) |pattern, index| {
            const stored: u32 = std.mem.readInt(u16, blocks[index * 2 ..][0..2], .little);
            try std.testing.expectEqual(@as(u32, pattern), stored);
        }
        for (case.made, 0..) |made, index| {
            const value: u32 = std.mem.readInt(u32, values[index * 4 ..][0..4], .little);
            try std.testing.expectEqual(made, value);
        }
        // The bit patterns above stand for these values; `isNan` is the only way to name NaN.
        try std.testing.expect(@as(f32, @bitCast(case.made[0])) == 0.0); // +0
        try std.testing.expect(@as(f32, @bitCast(case.made[1])) == 0.0); // -0
        try std.testing.expect(std.math.signbit(@as(f32, @bitCast(case.made[1]))));
        try std.testing.expect(std.math.isInf(@as(f32, @bitCast(case.made[2])))); // +inf
        try std.testing.expect(std.math.isInf(@as(f32, @bitCast(case.made[3])))); // -inf
        try std.testing.expect(std.math.isNan(@as(f32, @bitCast(case.made[4])))); // NaN
    }
}

test "a sample that declares another format is refused" {
    // Sixteen bytes hold a header and nothing else, so the error can only come from the type
    // check: nothing is sliced as block or value bytes before that check has passed.
    var header: [header_bytes]u8 = undefined;
    @memcpy(&header, samples_q4_k[0..header_bytes]);
    try std.testing.expectError(error.TypeMismatch, check_file(&header, .q5_k));
    std.mem.writeInt(u32, header[0..4], 2, .little); // Q4_0, a ggml type outside the 13
    try std.testing.expectError(error.UnsupportedTensorType, check_file(&header, .q4_k));
    std.mem.writeInt(u32, header[0..4], 12, .little); // the format the file is named for again
    try std.testing.expectError(error.TruncatedSample, check_file(&header, .q4_k));
}

test "a byte count that disagrees with the element count is refused" {
    var buffer: [q4_k_sample_bytes]u8 = undefined;
    @memcpy(&buffer, samples_q4_k[0..q4_k_sample_bytes]);

    std.mem.writeInt(u64, buffer[8..16], 2_304 + 144, .little); // one whole Q4_K block too many
    try std.testing.expectError(error.ByteCountMismatch, check_file(&buffer, .q4_k));
    std.mem.writeInt(u64, buffer[8..16], 2_304 - 1, .little); // equality, not "the bytes fit"
    try std.testing.expectError(error.ByteCountMismatch, check_file(&buffer, .q4_k));

    std.mem.writeInt(u64, buffer[8..16], 2_304, .little);
    std.mem.writeInt(u32, buffer[4..8], 4_095, .little); // one short of sixteen whole blocks
    try std.testing.expectError(error.NotBlockAligned, check_file(&buffer, .q4_k));

    // A count over the limit is refused as itself, before its multiply, so a hostile count
    // cannot wrap the framing arithmetic that the slicing above rests on.
    std.mem.writeInt(u32, buffer[4..8], std.math.maxInt(u32), .little);
    try std.testing.expectError(error.TooManyElements, check_file(&buffer, .q4_k));
}

test "truncation inside a sample is refused" {
    // A header plus eight bytes of blocks: the block bytes are cut, not the value bytes.
    const cut_blocks: []const u8 = samples_q4_k[0 .. header_bytes + 8];
    try std.testing.expectError(error.TruncatedSample, check_file(cut_blocks, .q4_k));
    // One whole block section and a single value byte: the value bytes are cut instead.
    const cut_values: []const u8 = samples_q4_k[0 .. header_bytes + 2_304 + 1];
    try std.testing.expectError(error.TruncatedSample, check_file(cut_values, .q4_k));
    // One whole sample and a header that stops one byte short: junk after the samples.
    var tail: [q4_k_sample_bytes + header_bytes - 1]u8 = undefined;
    @memcpy(&tail, samples_q4_k[0..tail.len]);
    try std.testing.expectError(error.TruncatedSample, check_file(&tail, .q4_k));

    // Three whole samples and a fourth header: the sample limit fires, not a walk off the end.
    var many: [3 * q4_k_sample_bytes + header_bytes]u8 = undefined;
    const one: []const u8 = samples_q4_k[0..q4_k_sample_bytes];
    for (0..3) |copy| {
        @memcpy(many[copy * one.len ..][0..one.len], one);
    }
    @memcpy(many[3 * one.len ..][0..header_bytes], samples_q4_k[0..header_bytes]);
    try std.testing.expectError(error.SampleCountTooLarge, check_file(&many, .q4_k));
}

test "an empty sample and an empty file are refused" {
    var buffer: [header_bytes]u8 = undefined;
    std.mem.writeInt(u32, buffer[0..4], 12, .little); // Q4_K, the format asked for
    std.mem.writeInt(u32, buffer[4..8], 0, .little); // no elements
    std.mem.writeInt(u64, buffer[8..16], 0, .little); // and no bytes: zero elements is not a row
    try std.testing.expectError(error.EmptySample, check_file(&buffer, .q4_k));
    try std.testing.expectError(error.TruncatedSample, check_file("", .q4_k));
}

test "every golden file holds the bytes the generator wrote" {
    for (golden) |file| {
        // A checksum read off the generated file, not summed from the numbers in the table: it
        // moves when one block byte or one value byte of a model sample is flipped, and when the
        // two samples of one file trade places. Neither changes the framing of a whole sample,
        // so nothing else here would see it, and these files are what the dequantizers of
        // `src/quant/` will be measured bit-exact against.
        try std.testing.expectEqual(file.checksum, checksum(file.bytes));
    }
}

test "the f32 samples hold their own block bytes as their values" {
    // ggml gives F32 no `to_float` (the `type_traits` entry of GGML_TYPE_F32 sets no such field),
    // so an F32 sample's values are its block bytes copied. Checking the two sections against
    // each other is a claim about the data that no framing rule implies.
    var rest: []const u8 = samples_f32;
    var samples: u32 = 0;
    var compared: u64 = 0;
    while (rest.len > 0) {
        const progress = try read_sample(rest, .f32);
        for (progress.sample.block_bytes, progress.sample.value_bytes) |block, value| {
            try std.testing.expectEqual(block, value);
            compared += 1;
        }
        rest = progress.rest;
        samples += 1;
    }
    // `f32.bin` holds its two model samples and no synthetic one.
    try std.testing.expectEqual(model_sample_count, samples);
    // A comparison loop that walked the samples but compared none of their bytes lands here on 0.
    try std.testing.expectEqual(f32_compared_pairs, compared);
}
