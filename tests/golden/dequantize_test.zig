//! The dequantized values of the golden samples in `tests/golden/quant/`, compared with what ggml
//! wrote for the same bytes. Every sample of `f32.bin`, `f16.bin`, `bf16.bin`, `q8_0.bin`,
//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin`, `q6_k.bin`, `iq4_nl.bin`, `iq4_xs.bin`, `iq3_xxs.bin`,
//! `iq3_s.bin` and `iq2_s.bin` is walked, its block bytes run through `quant.dequantize`, and
//! each value set against the sample's own f32 by bit pattern rather than by numeric equality,
//! because the synthetic samples carry NaNs and a negative zero, which a numeric comparison
//! either refuses or waves through. A mismatch prints the sample, the element index, and both
//! bit patterns, and only the test that expects every element to agree asks for those lines:
//! one flipped block byte moves every element of that byte's block, so a test that expects a
//! disagreement would print its own expected ones on every green run. What the framing of
//! these files means is `framing_test.zig`'s to check; this file reads the bytes that framing
//! describes.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const sample = @import("sample.zig"); // the sample header reader, shared with the framing tests

const samples_f32 = @embedFile("quant/f32.bin");
const samples_f16 = @embedFile("quant/f16.bin");
const samples_bf16 = @embedFile("quant/bf16.bin");
const samples_q8_0 = @embedFile("quant/q8_0.bin");
const samples_q2_0 = @embedFile("quant/q2_0.bin");
const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_q5_k = @embedFile("quant/q5_k.bin");
const samples_q6_k = @embedFile("quant/q6_k.bin");
const samples_iq4_nl = @embedFile("quant/iq4_nl.bin");
const samples_iq4_xs = @embedFile("quant/iq4_xs.bin");
const samples_iq3_xxs = @embedFile("quant/iq3_xxs.bin");
const samples_iq3_s = @embedFile("quant/iq3_s.bin");
const samples_iq2_s = @embedFile("quant/iq2_s.bin");

// The five IQ lookup tables, as ggml's own arrays hold them: raw little-endian elements, no header.
const golden_kmask_iq2xs = @embedFile("quant/tables/kmask_iq2xs.bin");
const golden_ksigns_iq2xs = @embedFile("quant/tables/ksigns_iq2xs.bin");
const golden_iq3xxs_grid = @embedFile("quant/tables/iq3xxs_grid.bin");
const golden_iq3s_grid = @embedFile("quant/tables/iq3s_grid.bin");
const golden_iq2s_grid = @embedFile("quant/tables/iq2s_grid.bin");

/// The largest golden file, `f32.bin`. Units: bytes. Sizes the buffer a corrupt-input test copies
/// a whole file into.
const largest_file_bytes: u64 = 65_568;

comptime {
    // The thirteen files, at their lengths on disk: a sample section is 16 header bytes plus
    // the blocks plus 4 bytes per element, so a length here pins how many samples a file holds.
    // Every quantized file's model samples hold 4_096 elements, so their value sections are all
    // 16_384 bytes and only the block sections differ; no comment below counts the files.
    assert(samples_f32.len == 65_568);
    assert(samples_f16.len == 49_242);
    assert(samples_bf16.len == 49_242);
    // 4352 block bytes is 128 Q8_0 blocks of 34 bytes, and 1152 is 64 Q2_0 blocks of 18, each
    // sample holding 4096 elements of 16_384 value bytes.
    assert(samples_q8_0.len == 41_504); // 16 + 4352 + 16384, then 16 + 4352 + 16384
    assert(samples_q2_0.len == 35_104); // 16 + 1152 + 16384, then 16 + 1152 + 16384
    // 2304 block bytes is 16 Q4_K blocks of 144 bytes and 2816 is 16 Q5_K blocks of 176, each
    // sample again holding 4096 elements of 16_384 value bytes.
    assert(samples_q4_k.len == 37_408); // 16 + 2304 + 16384, then 16 + 2304 + 16384
    assert(samples_q5_k.len == 38_432); // 16 + 2816 + 16384, then 16 + 2816 + 16384
    // 3360 block bytes is 16 Q6_K blocks of 210 bytes, the same 4096 elements of 16_384 value
    // bytes as every other quantized file.
    assert(samples_q6_k.len == 39_520); // 16 + 3360 + 16384, then 16 + 3360 + 16384
    // 2304 block bytes is 128 IQ4_NL blocks of 18 bytes, and 2176 is 16 IQ4_XS blocks of 136
    // bytes: the same 4096 elements of 16_384 value bytes as every other quantized file.
    assert(samples_iq4_nl.len == 37_408); // 16 + 2304 + 16384, then 16 + 2304 + 16384
    assert(samples_iq4_xs.len == 37_152); // 16 + 2176 + 16384, then 16 + 2176 + 16384
    // 1568 block bytes is 16 IQ3_XXS blocks of 98 bytes, the same 4096 elements of 16_384 value
    // bytes as every other quantized file.
    assert(samples_iq3_xxs.len == 35_936); // 16 + 1568 + 16384, then 16 + 1568 + 16384
    // 1760 block bytes is 16 IQ3_S blocks of 110 bytes, the same 4096 elements of 16_384 value
    // bytes as every other quantized file.
    assert(samples_iq3_s.len == 36_320); // 16 + 1760 + 16384, then 16 + 1760 + 16384
    // 1312 block bytes is 16 IQ2_S blocks of 82 bytes; each sample again holds 4096 elements of
    // 16_384 value bytes.
    assert(samples_iq2_s.len == 35_424); // 16 + 1312 + 16384, then 16 + 1312 + 16384
    // The element limit is also the out buffer's size, in bytes.
    assert(sample.element_count_max * sample.f32_bytes_per_element == 16_384);
}

/// What one walk over a golden file covered. Units: samples, and elements compared.
const Walk = struct { samples: u32, elements: u64 };

/// One golden file: its bytes, the format its name names, and the sample and element counts
/// measured off that file. Units: samples, and elements.
const Golden = struct {
    bytes: []const u8,
    kind: quant.TensorType,
    samples: u32,
    elements: u64,
};

/// Every value of one sample against the bits ggml wrote for it, by pattern rather than by value,
/// so a NaN payload and a negative zero count as the differences they are. Returns how many
/// elements disagreed. It prints each one unless `quiet` is true, which is what a test that
/// expects only that some value disagrees passes: one flipped block byte moves every element
/// of that byte's block, and those lines are then the test's own expected mismatches.
fn compare_sample(out: []const f32, values: []const u8, sample_index: u32, quiet: bool) u32 {
    var mismatches: u32 = 0;
    for (out, 0..) |element, index| {
        const base = index * sample.f32_bytes_per_element;
        const expected: u32 = std.mem.readInt(u32, values[base..][0..4], .little);
        const made: u32 = @bitCast(element);
        if (expected != made) {
            mismatches += 1;
            if (quiet) continue; // the caller expects a disagreement, it does not read it
            std.debug.print(
                "sample {d} element {d}: expected {x:0>8}, dequantized {x:0>8}\n",
                .{ sample_index, index, expected, made },
            );
        }
    }
    return mismatches;
}

/// Every sample of `all`, dequantized and compared, in the file's own order: the walk ends only
/// when nothing is left, so a cut tail or trailing junk fails here. `out` belongs to this
/// function and no sample's values escape it. `quiet` reaches `compare_sample`: pass true
/// unless the test's expectation is that every value of the file agrees.
fn check_file(all: []const u8, kind: quant.TensorType, quiet: bool) !Walk {
    var walk = try sample.Samples.init(all, kind); // the framing guards, an empty file included
    var out: [sample.element_count_max]f32 = undefined;
    var totals: Walk = .{ .samples = 0, .elements = 0 };
    var mismatches: u32 = 0;
    while (try walk.next()) |one| {
        const row: []f32 = out[0..one.element_count];
        try quant.dequantize(one.tensor_type, one.block_bytes, row);
        mismatches += compare_sample(row, one.value_bytes, totals.samples, quiet);
        totals.samples += 1;
        totals.elements += one.element_count;
    }
    if (mismatches != 0) return error.ValueMismatch; // one mismatch is enough, all are printed
    return totals;
}

const golden = [_]Golden{
    .{ .bytes = samples_f32, .kind = .f32, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_f16, .kind = .f16, .samples = 3, .elements = 8_199 },
    .{ .bytes = samples_bf16, .kind = .bf16, .samples = 3, .elements = 8_199 },
    .{ .bytes = samples_q8_0, .kind = .q8_0, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q2_0, .kind = .q2_0, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q4_k, .kind = .q4_k, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q5_k, .kind = .q5_k, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q6_k, .kind = .q6_k, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq4_nl, .kind = .iq4_nl, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq4_xs, .kind = .iq4_xs, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq3_xxs, .kind = .iq3_xxs, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq3_s, .kind = .iq3_s, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq2_s, .kind = .iq2_s, .samples = 2, .elements = 8_192 },
};

comptime {
    assert(golden.len == 13);
    for (golden) |file| {
        assert(file.bytes.len <= largest_file_bytes); // the corrupt-input buffer holds any of them
        // The values alone are longer than the file, so the blocks are a compressed section of it
        // and not the whole of it: the walk has somewhere to put both.
        assert(file.bytes.len > file.elements * sample.f32_bytes_per_element);
    }
}

test "all samples of the thirteen walked formats dequantize to the values ggml wrote, bit for bit" {
    // The counts are of the elements actually compared, not the samples walked: a walk that
    // looked at one value per sample lands thousands short of these.
    for (golden) |file| {
        const walked: Walk = try check_file(file.bytes, file.kind, false);
        try std.testing.expectEqual(file.samples, walked.samples);
        try std.testing.expectEqual(file.elements, walked.elements);
    }
}

test "a flipped value byte is a mismatch, and the walk names the format it belongs to" {
    for (golden) |file| {
        var buffer: [largest_file_bytes]u8 = undefined;
        @memcpy(buffer[0..file.bytes.len], file.bytes);
        const whole: []const u8 = buffer[0..file.bytes.len];
        // The last byte of every file is the top byte of the last value of its last sample: for
        // `f16.bin` that is the 0x47 of ggml's 65504.0. The loop runs each file as the kind its
        // table entry names, and a printed mismatch says only the sample index, the element
        // index and both bit patterns: what says the kind reached the row function is that this
        // is a value mismatch and not the shared reader's refusal of a foreign type id.
        buffer[whole.len - 1] ^= 0x01;
        try std.testing.expectError(error.ValueMismatch, check_file(whole, file.kind, true));
    }
}

test "a flipped block byte is a mismatch too, so the blocks really are what is read" {
    for (golden) |file| {
        var buffer: [largest_file_bytes]u8 = undefined;
        @memcpy(buffer[0..file.bytes.len], file.bytes);
        // The first block byte of the first sample, with the value section left exactly as ggml
        // wrote it: a dequantizer that read the wrong section, or nothing at all, agrees with the
        // values here and fails on this.
        buffer[sample.header_bytes] ^= 0xFF;
        const whole: []const u8 = buffer[0..file.bytes.len];
        try std.testing.expectError(error.ValueMismatch, check_file(whole, file.kind, true));
    }
}

test "a sample over the element limit is refused, not read into a row of its size" {
    // `f32.bin` in a buffer of its own size, its first header declaring `element_count_max + 1`
    // = 4_097 elements and the 4_097 * 4 = 16_388 bytes that count prices: the byte-count guard
    // accepts that pair, so the limit is the only thing between this header and the row of 4_097
    // elements that `out` cannot hold.
    var buffer: [largest_file_bytes]u8 = undefined;
    @memcpy(&buffer, samples_f32);
    const declared: u32 = sample.element_count_max + 1;
    std.mem.writeInt(u32, buffer[4..8], declared, .little);
    std.mem.writeInt(u64, buffer[8..16], declared * sample.f32_bytes_per_element, .little);
    try std.testing.expectError(error.TooManyElements, check_file(&buffer, .f32, true));
}

test "every entry of every IQ lookup table is the entry ggml's own array holds" {
    comptime {
        assert(golden_kmask_iq2xs.len == 8);
        assert(golden_ksigns_iq2xs.len == 128);
        assert(golden_iq3xxs_grid.len == 1024);
        assert(golden_iq3s_grid.len == 2048);
        assert(golden_iq2s_grid.len == 8192);
        assert(golden_iq2s_grid.len > golden_iq3s_grid.len); // the widest grid is the u64 one
    }
    const no_kmask = quant.first_difference(u8, &quant.kmask_iq2xs, golden_kmask_iq2xs);
    const no_ksigns = quant.first_difference(u8, &quant.ksigns_iq2xs, golden_ksigns_iq2xs);
    const no_3xxs = quant.first_difference(u32, &quant.iq3xxs_grid, golden_iq3xxs_grid);
    const no_3s = quant.first_difference(u32, &quant.iq3s_grid, golden_iq3s_grid);
    const no_2s = quant.first_difference(u64, &quant.iq2s_grid, golden_iq2s_grid);
    try std.testing.expectEqual(@as(?u32, null), no_kmask);
    try std.testing.expectEqual(@as(?u32, null), no_ksigns);
    try std.testing.expectEqual(@as(?u32, null), no_3xxs);
    try std.testing.expectEqual(@as(?u32, null), no_3s);
    try std.testing.expectEqual(@as(?u32, null), no_2s);
}

test "one changed table entry is reported at its own index, at both ends of the widest grid" {
    var low_entry: [quant.iq2s_grid.len]u64 = quant.iq2s_grid;
    var high_entry: [quant.iq2s_grid.len]u64 = quant.iq2s_grid;
    var middle_entry: [quant.iq3xxs_grid.len]u32 = quant.iq3xxs_grid;
    var sign_entry: [quant.ksigns_iq2xs.len]u8 = quant.ksigns_iq2xs;
    low_entry[0] ^= 1;
    high_entry[quant.iq2s_grid.len - 1] ^= 1;
    middle_entry[quant.iq3xxs_grid.len / 2] ^= 0x100;
    sign_entry[1] ^= 0x80;
    comptime {
        assert(quant.iq2s_grid.len - 1 == 1023); // the last entry of the widest grid
        assert(quant.iq3xxs_grid.len / 2 == 128); // and the middle of the 3-bit one
    }
    const low = quant.first_difference(u64, &low_entry, golden_iq2s_grid);
    const high = quant.first_difference(u64, &high_entry, golden_iq2s_grid);
    const middle = quant.first_difference(u32, &middle_entry, golden_iq3xxs_grid);
    const signs = quant.first_difference(u8, &sign_entry, golden_ksigns_iq2xs);
    try std.testing.expectEqual(@as(?u32, 0), low);
    try std.testing.expectEqual(@as(?u32, 1023), high);
    try std.testing.expectEqual(@as(?u32, 128), middle);
    try std.testing.expectEqual(@as(?u32, 1), signs);
}
