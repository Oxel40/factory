//! The tensor types this model uses, and the exact size of one block of each (`docs/GGUF.md`,
//! "Tensor types in our model"). A tensor info's `type` field is the only thing that says how
//! wide its elements are, so the byte arithmetic in T-005 and the decoders in T-006 both start
//! from this table.
//!
//! The sizes are pinned at comptime to the ggml struct each one comes from, because a size copied
//! wrong by a factor of two is not a wrong number in a table: it is a tensor whose bytes are read
//! from the wrong offset, and every weight after it is garbage. `docs/GGUF.md` is the source of
//! the numbers; each one agrees with `third_party/llama.cpp/ggml/src/ggml-common.h` (the struct
//! layouts and their `static_assert`s) and with `ggml/src/ggml.c` (`type_traits`), which is where
//! the field-by-field decompositions below come from.

const std = @import("std");
const assert = std.debug.assert;

/// The 13 tensor types of the table in `docs/GGUF.md`, tagged with their ids. The tag type is
/// `u32` because that is the width the id is stored as in the file. Types this model does not use
/// (Q4_0 at id 2, Q8_K, the MX types) are deliberately absent: refusing them is the requirement.
pub const TensorType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq3_xxs = 18,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    bf16 = 30,
    q2_0 = 42,
};

/// Largest tensor type id that means anything (Q2_0). Ids above it are corrupt.
pub const tensor_type_id_max: u32 = 42;

/// Widest block in the table: Q4_K and the other K/IQ types. Units: elements per block. This is
/// the largest divisor `row_bytes` can be handed.
pub const block_elements_max: u32 = 256;

/// Widest block in the table: Q6_K. Units: bytes per block. Bounds the multiply in `row_bytes`.
pub const block_bytes_max: u32 = 210;

/// Widest element in the table: F32, whose block is one element. Units: bytes per element. The
/// bound `row_bytes` checks its own answer against, since no quantized type is wider per element.
pub const element_bytes_max: u32 = 4;

/// Most elements one tensor row may declare. Units: elements. The model's largest tensor is
/// `per_layer_token_embd.weight`, 160 × 320_001_536 = 51_200_245_760 elements (`docs/GGUF.md`);
/// this limit is 687 times larger, and it is what keeps `blocks × block_bytes` inside `u64`.
pub const row_elements_max: u64 = 1 << 45; // 35_184_372_088_832

comptime {
    // The table has exactly the 13 types of `docs/GGUF.md`, and its ids are not an accident of
    // declaration order: Q2_0 sits at 42, which is what `tensor_type_id_max` claims.
    assert(@typeInfo(TensorType).@"enum".field_names.len == 13);
    assert(@backingInt(TensorType.q2_0) == tensor_type_id_max);
    assert(tensor_type_id_max == 42);
    // Each limit is a value from the table itself, not a number picked to be comfortably large.
    assert(block_elements_max == block_elements(.q4_k));
    assert(block_bytes_max == block_bytes(.q6_k));
    assert(element_bytes_max == block_bytes(.f32)); // F32 is one element per block
    // The unquantized types are the C types they name (`ggml-common.h`).
    assert(block_bytes(.f32) == 4); // sizeof(float)
    assert(block_bytes(.f16) == 2); // sizeof(ggml_fp16_t)
    assert(block_bytes(.bf16) == 2); // sizeof(ggml_bf16_t)
    // Every quantized size is the `sizeof` of that type's ggml struct, field by field, with
    // QK_K = 256, K_SCALE_SIZE = 12, QK8_0 = 32, QK2_0 = 64, QK4_NL = 32, ggml_half = 2 bytes.
    assert(block_bytes(.q8_0) == 2 + 32); // d + qs[QK8_0]
    assert(block_bytes(.q2_0) == 2 + 64 / 4); // d + qs[QK2_0/4]
    assert(block_bytes(.iq4_nl) == 2 + 32 / 2); // d + qs[QK4_NL/2]
    // Q4_K's four leading bytes are `d` and `dmin`, two 2-byte fields, never one 4-byte field.
    assert(block_bytes(.q4_k) == 2 + 2 + 12 + 128); // d, dmin, scales[K_SCALE_SIZE], qs[QK_K/2]
    assert(block_bytes(.q5_k) == 2 + 2 + 12 + 128 + 32); // the same, plus qh[QK_K/8]
    assert(block_bytes(.q6_k) == 2 + 16 + 64 + 128); // d, scales[QK_K/16], qh[QK_K/4], ql[QK_K/2]
    assert(block_bytes(.iq3_xxs) == 2 + 96); // d + qs[3 * QK_K/8]
    assert(block_bytes(.iq3_s) == 2 + 64 + 8 + 32 + 4); // d, qs, qh, signs, scales
    assert(block_bytes(.iq2_s) == 2 + 64 + 8 + 8); // d, qs[QK_K/4], qh, scales[QK_K/32]
    assert(block_bytes(.iq4_xs) == 2 + 2 + 4 + 128); // d, scales_h, scales_l[QK_K/64], qs[QK_K/2]
    // The limits cover the model this runtime is built for, and the arithmetic they guard, and
    // the largest row they allow, both stay inside `u64`.
    assert(row_elements_max > 160 * 320_001_536);
    assert(row_elements_max * block_bytes_max <= std.math.maxInt(u64));
}

/// The tensor type with this id, from the table in `docs/GGUF.md`. The switch is over the ids
/// rather than a `@enumFromInt` because an out-of-range tag read that way is undefined behaviour
/// in Zig 0.17 (there is no checked int-to-enum conversion in its `std.meta`); a corrupt id must
/// be an error.
pub fn from_u32(id: u32) !TensorType {
    const tensor_type: TensorType = switch (id) {
        0 => .f32,
        1 => .f16,
        8 => .q8_0,
        12 => .q4_k,
        13 => .q5_k,
        14 => .q6_k,
        18 => .iq3_xxs,
        20 => .iq4_nl,
        21 => .iq3_s,
        22 => .iq2_s,
        23 => .iq4_xs,
        30 => .bf16,
        42 => .q2_0,
        else => return error.UnsupportedTensorType,
    };
    // Paired: the enum re-encodes to the id that was read, so the switch arms match their tags.
    assert(@backingInt(tensor_type) == id);
    // `from_u32` and `block_bytes` are two copies of the same table; this catches one of them
    // being out of step with the other, e.g. a type whose size was never filled in.
    assert(block_bytes(tensor_type) > 0);
    return tensor_type;
}

/// Elements in one block of this type. Units: elements. The divisor `row_bytes` divides by, so
/// it is never zero. Q8_0 and IQ4_NL quantify 32 at a time and Q2_0 64; every K and IQ type
/// quantizes a super-block of 256.
pub fn block_elements(tensor_type: TensorType) u32 {
    const elements: u32 = switch (tensor_type) {
        .f32, .f16, .bf16 => 1,
        .q8_0, .iq4_nl => 32,
        .q2_0 => 64,
        .q4_k, .q5_k, .q6_k, .iq3_xxs, .iq3_s, .iq2_s, .iq4_xs => 256,
    };
    assert(elements >= 1); // Postcondition: no empty block, so no division by zero downstream.
    assert(elements <= block_elements_max); // Paired: inside the range callers may assume.
    return elements;
}

/// Bytes in one block of this type. Units: bytes. Every value is the `sizeof` of the ggml struct
/// for that type, decomposed against its fields in the comptime block above.
pub fn block_bytes(tensor_type: TensorType) u32 {
    const bytes: u32 = switch (tensor_type) {
        .f32 => 4, // sizeof(float)
        .f16, .bf16 => 2, // sizeof(ggml_fp16_t), sizeof(ggml_bf16_t)
        .q8_0 => 34,
        .iq4_nl => 18,
        .q2_0 => 18,
        .q4_k => 144,
        .q5_k => 176,
        .q6_k => 210,
        .iq3_xxs => 98,
        .iq3_s => 110,
        .iq2_s => 82,
        .iq4_xs => 136,
    };
    assert(bytes >= 1); // Postcondition: every block occupies space, even F16's two bytes.
    assert(bytes <= block_bytes_max); // Paired: the bound the overflow argument rests on.
    return bytes;
}

/// Bytes one contiguous row of `elements` elements of `tensor_type` occupies:
/// `elements / block_elements × block_bytes` (`docs/GGUF.md`). A row that is not a whole number
/// of blocks is corrupt tensor info, so it is an error, never an assertion.
pub fn row_bytes(tensor_type: TensorType, elements: u64) !u64 {
    // The limit comes first, before the modulo and the multiply: a hostile dimension is refused
    // as itself, and no arithmetic below can overflow, because `blocks` is at most
    // `row_elements_max` and `block_bytes` at most `block_bytes_max`, and that product fits
    // `u64` (comptime block above). Zero elements is a legal, empty row.
    if (elements > row_elements_max) return error.TooManyElements;
    const elements_per_block: u64 = block_elements(tensor_type);
    assert(elements_per_block >= 1); // Precondition for the modulo and the division below.
    assert(elements_per_block <= block_elements_max); // Paired with `block_elements`'s check.
    if (elements % elements_per_block != 0) return error.NotBlockAligned;
    const blocks: u64 = @divExact(elements, elements_per_block);
    const bytes: u64 = blocks * block_bytes(tensor_type);
    // Bits per element never exceeds an unquantized F32, so a size copied an order of magnitude
    // too high is caught here rather than in the model's output.
    assert(bytes <= elements * element_bytes_max);
    return bytes;
}

test "every type's block size matches the table in docs/GGUF.md" {
    const Case = struct { id: u32, elements: u32, bytes: u32 }; // sizes from `docs/GGUF.md`
    // All 13 types, in the order this file declares them.
    const cases = [_]Case{
        .{ .id = 0, .elements = 1, .bytes = 4 }, // F32
        .{ .id = 1, .elements = 1, .bytes = 2 }, // F16
        .{ .id = 8, .elements = 32, .bytes = 34 }, // Q8_0
        .{ .id = 12, .elements = 256, .bytes = 144 }, // Q4_K
        .{ .id = 13, .elements = 256, .bytes = 176 }, // Q5_K
        .{ .id = 14, .elements = 256, .bytes = 210 }, // Q6_K
        .{ .id = 18, .elements = 256, .bytes = 98 }, // IQ3_XXS
        .{ .id = 20, .elements = 32, .bytes = 18 }, // IQ4_NL
        .{ .id = 21, .elements = 256, .bytes = 110 }, // IQ3_S
        .{ .id = 22, .elements = 256, .bytes = 82 }, // IQ2_S
        .{ .id = 23, .elements = 256, .bytes = 136 }, // IQ4_XS
        .{ .id = 30, .elements = 1, .bytes = 2 }, // BF16
        .{ .id = 42, .elements = 64, .bytes = 18 }, // Q2_0
    };
    comptime {
        assert(cases.len == 13); // The whole table, not a sample of it.
    }

    for (cases) |case| {
        const tensor_type: TensorType = try from_u32(case.id);
        // No switch arm is off by one id: the tag re-encodes to the id that was read.
        try std.testing.expectEqual(case.id, @backingInt(tensor_type));
        try std.testing.expectEqual(@as(u32, case.elements), block_elements(tensor_type));
        try std.testing.expectEqual(@as(u32, case.bytes), block_bytes(tensor_type));
    }
}

test "unsupported ids are refused, including the ones ggml uses and we do not" {
    // 2 is Q4_0 and 41 is Q1_0, real ggml types this model never quantizes with; 43 is
    // GGML_TYPE_COUNT, one past ggml's last id. The accepted ids are scattered, so a range check
    // would let these through: only the switch itself refuses them.
    for ([_]u32{ 2, 3, 6, 41, 43, 100, 1000, std.math.maxInt(u32) }) |id| {
        try std.testing.expectError(error.UnsupportedTensorType, from_u32(id));
    }
}

test "a 2560-element row is 1440 bytes of Q4_K and 2720 bytes of Q8_0" {
    const elements: u64 = 2560; // `qwen4exp.embedding_length`, the model's most common row
    try std.testing.expectEqual(@as(u64, 1440), try row_bytes(.q4_k, elements));
    try std.testing.expectEqual(@as(u64, 2720), try row_bytes(.q8_0, elements));
    try std.testing.expectEqual(@as(u64, 2100), try row_bytes(.q6_k, elements));
    try std.testing.expectEqual(@as(u64, 720), try row_bytes(.q2_0, elements));
    try std.testing.expectEqual(@as(u64, 5120), try row_bytes(.f16, elements));
    try std.testing.expectEqual(@as(u64, 10240), try row_bytes(.f32, elements));
    // The same Q4_K row counted in whole blocks instead of elements: ten blocks of 256.
    try std.testing.expectEqual(@as(u64, 1440), try row_bytes(.q4_k, 256 * 10));
}

test "an element count that is not a multiple of the block is refused" {
    // Each count sits one element under or one over a whole block of its type.
    for ([_]u64{ 255, 257, 2559 }) |elements| {
        try std.testing.expectError(error.NotBlockAligned, row_bytes(.q4_k, elements));
    }
    try std.testing.expectError(error.NotBlockAligned, row_bytes(.q8_0, 33));
    try std.testing.expectError(error.NotBlockAligned, row_bytes(.q2_0, 63));
    try std.testing.expectError(error.NotBlockAligned, row_bytes(.iq4_nl, 31));

    // The guard is the remainder, not the size: exactly one block of each type sizes fine.
    try std.testing.expectEqual(@as(u64, 18), try row_bytes(.q2_0, 64));
    try std.testing.expectEqual(@as(u64, 34), try row_bytes(.q8_0, 32));
    // A one-element block has no remainder to miss, so any count is aligned.
    try std.testing.expectEqual(@as(u64, 4), try row_bytes(.f32, 1));
    try std.testing.expectEqual(@as(u64, 28), try row_bytes(.f32, 7));
}

test "zero elements is a valid row of zero bytes for every type" {
    // An empty row is not corrupt: it is a multiple of every block size, and it costs nothing.
    for ([_]TensorType{ .f32, .f16, .bf16, .q8_0, .iq4_nl, .q2_0, .q4_k, .q6_k }) |tensor_type| {
        try std.testing.expectEqual(@as(u64, 0), try row_bytes(tensor_type, 0));
    }
}

test "an element count over row_elements_max is refused before the multiply" {
    // maxInt(u64) rounded down to a multiple of 32, so alignment cannot be the reason this is
    // refused: only the limit can be.
    const aligned_max: u64 = std.math.maxInt(u64) - 31;
    try std.testing.expectError(error.TooManyElements, row_bytes(.q8_0, aligned_max));
    // F32's block is one element, so its rows are always aligned and only the limit refuses it.
    try std.testing.expectError(error.TooManyElements, row_bytes(.f32, std.math.maxInt(u64)));
    const over_limit: u64 = row_elements_max + 256; // one whole Q4_K block past the limit
    try std.testing.expectError(error.TooManyElements, row_bytes(.q4_k, over_limit));

    // The limit is inclusive: at it, and one block under it, the row still sizes.
    const q4_k_at_limit: u64 = try row_bytes(.q4_k, row_elements_max);
    try std.testing.expectEqual(@as(u64, 19_791_209_299_968), q4_k_at_limit);
    const f32_at_limit: u64 = try row_bytes(.f32, row_elements_max); // 2^45 × 4 bytes
    try std.testing.expectEqual(@as(u64, 140_737_488_355_328), f32_at_limit);
    const q4_k_under_limit: u64 = try row_bytes(.q4_k, row_elements_max - 256);
    try std.testing.expectEqual(@as(u64, 19_791_209_299_824), q4_k_under_limit); // 144 less
}
