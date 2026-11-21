//! The framing of the golden samples in `tests/golden/quant/`, checked against the size table of
//! `src/gguf/tensor_type.zig`: the type id a file declares, its `byte_count` against
//! `element_count / block elements × block bytes`, and the samples covering the file exactly.
//! Beyond the framing, one checksum per file and the F32 rule (a sample's values are its own
//! block bytes) pin the sample bytes themselves, which no framing rule can see. The bytes come
//! from `@embedFile`, so nothing here opens a file or reads the model. Reading one sample header
//! is `sample.zig`'s, shared by every golden test; what is checked here is what that reader
//! answers for the thirteen files together.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at `src/quant.zig`
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the header reader and the walk over a file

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

/// One golden file's size budget. Units: bytes, over all thirteen files together.
const file_bytes_max: u64 = 1_048_576;
/// Boundary values in the synthetic F16 and BF16 samples: +0, -0, +inf, -inf, NaN, the smallest
/// subnormal and the largest finite value. Units: elements.
const special_count: u32 = 7;
/// Bytes of a synthetic sample: its header, the stored two-byte patterns, and their f32 values.
const special_sample_bytes: u64 = sample.header_bytes + special_count * 2 + special_count * 4;
/// FNV-1a 64-bit start value, the hash of an empty input. Units: none.
const fnv_offset_basis: u64 = 14_695_981_039_346_656_037;
/// FNV-1a 64-bit prime, the multiplier of one round. Units: none.
const fnv_prime: u64 = 10_995_116_282_11;
/// Byte pairs the F32 rule compares: both samples of `f32.bin`, each holding `element_count_max`
/// elements in its block section and its value section. Units: byte pairs.
const f32_compared_pairs: u64 = 32_768;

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
        var walk = try sample.Samples.init(file.bytes, file.kind);
        var walked: u32 = 0;
        for (0..file.samples) |index| {
            const before: u64 = walk.rest.len;
            const one = (try walk.next()).?; // a short file ends this test on `?`, not silently
            try std.testing.expectEqual(file.kind, one.tensor_type);
            const model = index < sample.model_sample_count;
            const want_elements: u32 = if (model) sample.element_count_max else special_count;
            const want_bytes: u64 = if (model) file.model_bytes else special_count * 2;
            try std.testing.expectEqual(want_elements, one.element_count);
            try std.testing.expectEqual(want_bytes, one.byte_count);
            const consumed: u64 = sample.header_bytes + one.block_bytes.len + one.value_bytes.len;
            try std.testing.expectEqual(consumed, before - walk.rest.len);
            walked += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the samples cover the file
        try std.testing.expectEqual(file.samples, walked); // and the walk handed out exactly them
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
        const blocks: []const u8 = tail[sample.header_bytes..][0..block_bytes];
        const values: []const u8 = tail[sample.header_bytes + block_bytes ..][0..value_bytes];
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
    var walk = try sample.Samples.init(samples_f32, .f32);
    var samples: u32 = 0;
    var compared: u64 = 0;
    while (try walk.next()) |one| {
        for (one.block_bytes, one.value_bytes) |block, value| {
            try std.testing.expectEqual(block, value);
            compared += 1;
        }
        samples += 1;
    }
    // `f32.bin` holds its two model samples and no synthetic one.
    try std.testing.expectEqual(sample.model_sample_count, samples);
    // A comparison loop that walked the samples but compared none of their bytes lands here on 0.
    try std.testing.expectEqual(f32_compared_pairs, compared);
}
