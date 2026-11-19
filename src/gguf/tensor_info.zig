//! One GGUF tensor info (`docs/GGUF.md`, "Layout"): a name, 1 to 4 dimensions, a tensor type and
//! an offset into the data section. `gguf_file.parse` calls this once per entry of the header's
//! `tensor_count`, a count `header.zig` has already bounded. `data_start` then says where that
//! tensor data begins.
//!
//! The fields are validated in the order the file holds them, so the reported error names the
//! first broken field rather than an arbitrary one: a dimension count outside 1-4 is refused
//! before a single dimension byte is read, a zero dimension before the type id and the offset,
//! and the offset itself last. Sizing the dimensions is where the only limit lives:
//! `read_dimensions` caps their *product* at `element_count_max`, one division before each
//! multiply, which is what makes `element_count`'s unchecked multiply safe.
//!
//! `byte_count` prices the row (`dimensions[0]`) through `tensor_type.row_bytes` before it
//! multiplies anything, so a corrupt row is reported as `NotBlockAligned` or `TooManyElements`
//! rather than as `Overflow`. It measures the tensor's own bytes with no inter-tensor padding;
//! `docs/GGUF.md` pads every tensor to the alignment, and `data_start` is where that padding is
//! computed.
//!
//! `parse` is all-or-nothing, like the cursor it reads through and like `header.parse`: on every
//! error, its own validation errors included, `cursor.position` is where `parse` found it.

const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const gguf_tensor_type = @import("tensor_type.zig");

const Cursor = gguf_cursor.Cursor;
const TensorType = gguf_tensor_type.TensorType;
const row_bytes = gguf_tensor_type.row_bytes;

/// Most dimensions one tensor info may declare; `docs/GGUF.md` says "1 to 4". Units: dimensions.
/// The array in `TensorInfo` is exactly this long, which is what makes "a count of 5 is refused
/// before it indexes anything" true rather than lucky.
pub const dimension_count_max: u8 = 4;

/// Dimension slots in `TensorInfo.dimensions`. Units: dimensions. The slots the file did not
/// declare hold 1, never 0 and never leftover bytes.
const info_dimensions_len: u8 = 4;

/// Most elements one tensor may declare, counting every dimension. Units: elements. The model's
/// largest tensor is `per_layer_token_embd.weight`, 160 × 320_001_536 = 51_200_245_760 elements
/// (`docs/GGUF.md`); this limit is 687 times larger, and it is the bound on the products taken
/// here and on the unchecked multiply in `element_count`.
pub const element_count_max: u64 = 1 << 45; // 35_184_372_088_832

comptime {
    // The struct's array is as long as the largest accepted count, so no accepted count can
    // index past it: this is what `parse`'s upper guard and `read_dimensions`' precondition rest
    // on. Raising `dimension_count_max` alone breaks the build here, not in the tests.
    assert(dimension_count_max == info_dimensions_len);
    // The limit covers the model this runtime is built for (docs/GGUF.md), and it is the same
    // ceiling `tensor_type.row_elements_max` puts on one row, which is what makes the fact in
    // `byte_count`'s comment true: that helper sees `TooManyElements` only for a hand-built info.
    assert(element_count_max > 160 * 320_001_536);
    assert(element_count_max <= gguf_tensor_type.row_elements_max);
    // A row of exactly the limit is a whole number of blocks of the widest type, so `row_bytes`
    // reaches its limit without `NotBlockAligned` firing first.
    assert(element_count_max % gguf_tensor_type.block_elements_max == 0);
    // Why `byte_count` still needs its own guard: the limit bounds elements, not elements times
    // bytes per element, and elements squared is not representable in `u64`.
    assert(element_count_max > std.math.maxInt(u64) / element_count_max);
}

/// A parsed and validated tensor info. `name` aliases the caller's buffer: `read_string` copies
/// nothing. `dimensions[0]` is the row (fastest-varying) dimension and the slots the file did not
/// declare hold 1, so the whole four-slot array multiplies out to the declared element count.
/// `offset` is relative to the start of the data section and is a multiple of the `alignment`
/// that was handed to `parse`.
pub const TensorInfo = struct {
    name: []const u8,
    dimensions: [info_dimensions_len]u64,
    dimension_count: u8,
    tensor_type: TensorType,
    offset: u64,
};

/// The tensor info at `cursor.position`. Its guards run in file order, so the error is the first
/// broken field. `alignment` is a **precondition**, not input validated here: `gguf_file` reads
/// `general.alignment` from the metadata and refuses anything that is not a power of two in
/// 1..4096 before calling this, and a zero alignment would divide by zero below.
pub fn parse(cursor: *Cursor, alignment: u32) !TensorInfo {
    assert(alignment > 0); // Precondition: `read_alignment` guarantees it, the cursor never does.
    const before: u64 = cursor.position;
    // One mechanism makes the info all-or-nothing, for the cursor's errors *and* these ones: a
    // failed info consumes nothing, so the caller may report it and stop at this same offset.
    errdefer {
        assert(cursor.position >= before); // The cursor moves forward only.
        cursor.position = before;
    }

    const name = try cursor.read_string();
    const dimension_count: u32 = try cursor.read_u32();
    if (dimension_count < 1 or dimension_count > dimension_count_max) {
        return error.InvalidDimensionCount; // Before any dimension byte is read at all.
    }
    const dimensions = try read_dimensions(cursor, @intCast(dimension_count));
    const type_id: u32 = try cursor.read_u32();
    const tensor_type: TensorType = try gguf_tensor_type.from_u32(type_id);
    const offset: u64 = try cursor.read_u64();
    if (offset % alignment != 0) return error.MisalignedTensor; // Last field, last guard.

    const info: TensorInfo = .{
        .name = name,
        .dimensions = dimensions,
        .dimension_count = @intCast(dimension_count),
        .tensor_type = tensor_type,
        .offset = offset,
    };
    const info_size: u64 = 8 + name.len + 4 + 8 * dimension_count + 4 + 8;
    assert(cursor.position == before + info_size); // Every field, read exactly once.
    if (info.dimension_count < info_dimensions_len) {
        assert(info.dimensions[info.dimension_count] == 1); // The contract: first spare slot.
    }
    return info;
}

/// The `dimension_count` dimensions, as little-endian `u64`s, in an array whose spare slots hold
/// 1. Each dimension is capped against the running product by a division **before** the multiply,
/// so no arithmetic here can overflow even when the dimensions' true product is far past `u64`,
/// and the cap is on the product rather than on one dimension: two dimensions each far under the
/// single-dimension limits are still refused together. Bounded by `dimension_count_max`
/// iterations, the largest loop a tensor info needs.
fn read_dimensions(cursor: *Cursor, dimension_count: u8) ![info_dimensions_len]u64 {
    assert(dimension_count >= 1); // Precondition: `parse` refuses a count of 0 first.
    assert(dimension_count <= info_dimensions_len); // Paired: 5 would index past the array.

    var dimensions: [info_dimensions_len]u64 = @splat(1); // The contract, before any read.
    var product: u64 = 1; // every dimension is >= 1, so the product never shrinks
    for (0..dimension_count) |index| {
        const dimension: u64 = try cursor.read_u64();
        if (dimension == 0) return error.ZeroDimension; // before the offset, in file order
        if (dimension > element_count_max / product) return error.TooManyElements;
        product *= dimension;
        dimensions[index] = dimension;
    }
    // Postcondition, on the slots these reads never touched: `@splat(1)` is what keeps an
    // undeclared dimension at 1 rather than 0 or a leftover byte, and the reads above cannot
    // reach past `dimension_count`, so this range is independent of the per-read guards.
    for (dimensions[dimension_count..]) |dimension| assert(dimension == 1);
    return dimensions;
}

/// Elements this tensor holds: all four dimension slots multiplied out. Unchecked, because
/// `read_dimensions` capped the product at `element_count_max` and the comptime proofs above say
/// that product fits `u64`; a hand-built `TensorInfo` past the limit is the caller's bug.
pub fn element_count(info: *const TensorInfo) u64 {
    assert(info.dimension_count >= 1); // Precondition: dimensions[0] exists.
    assert(info.dimension_count <= dimension_count_max); // Paired: the array is that long.
    for (info.dimensions) |dimension| assert(dimension >= 1); // Precondition: no zero factor.

    const product: u64 = info.dimensions[0] * info.dimensions[1] *
        info.dimensions[2] * info.dimensions[3];
    var declared: u64 = 1;
    for (0..info.dimension_count) |index| declared *= info.dimensions[index];
    // The multiply above deliberately ignores `dimension_count`; these two agree only because
    // every slot the file did not declare holds 1.
    assert(declared == product);
    return product;
}

/// Bytes this tensor's data occupies, with **no** inter-tensor padding. The row is priced first,
/// by `tensor_type.row_bytes`, and the remaining dimensions are multiplied in one guarded factor
/// at a time (division form, so the guard itself cannot overflow). Order matters: a row that is
/// not a whole number of blocks, or is over the element limit, is reported as itself rather than
/// as `Overflow`, because the factors that would have overflowed are never reached.
pub fn byte_count(info: *const TensorInfo) !u64 {
    assert(info.dimension_count >= 1); // Precondition: dimensions[0] exists.
    const row: u64 = try row_bytes(info.tensor_type, info.dimensions[0]);
    var bytes: u64 = row;
    for (info.dimensions[1..]) |factor| {
        assert(factor >= 1); // Precondition: a zero factor would divide by zero below.
        if (bytes > std.math.maxInt(u64) / factor) return error.Overflow;
        bytes *= factor;
    }
    assert(bytes >= row); // Postcondition: the factors are >= 1, never 0.
    return bytes;
}

/// Where the data section starts when the last tensor info ended at `position`: `position`
/// rounded up to a multiple of `alignment` (`docs/GGUF.md`, "The data section starts at the first
/// multiple of the alignment after the last tensor info"). `alignment` is the same precondition
/// `parse` takes, never validated here.
pub fn data_start(position: u64, alignment: u32) u64 {
    assert(alignment > 0); // Precondition: the same one `parse` has.
    assert(position <= std.math.maxInt(u64) - @as(u64, alignment)); // rounding up cannot overflow
    const remainder: u64 = position % alignment;
    const padding: u64 = if (remainder == 0) 0 else @as(u64, alignment) - remainder;
    const aligned: u64 = position + padding;
    assert(aligned >= position); // Postcondition: rounding up never moves an offset backwards.
    assert(aligned - position < alignment); // Paired: the nearest multiple, not the next one.
    assert(aligned % alignment == 0); // And it is a multiple at all.
    return aligned;
}

/// Test helper: a tensor info's name and dimension count, little-endian, at `target[0]`. Returns
/// the bytes written, which is where that info's dimensions start.
fn write_info_head(target: []u8, name: []const u8, dimension_count: u32) u64 {
    assert(name.len > 0); // The tests never write an unnamed tensor.
    assert(target.len >= name.len + 12); // Precondition: room for the prefix, name and count.
    var count_bytes: [4]u8 = undefined; // `writeInt` wants a fixed-width array, not a slice.
    std.mem.writeInt(u32, &count_bytes, dimension_count, .little);
    std.mem.writeInt(u64, target[0..8], name.len, .little);
    @memcpy(target[8 .. 8 + name.len], name);
    @memcpy(target[8 + name.len .. 12 + name.len], &count_bytes);
    assert(target[8] == name[0]); // Paired: the name body follows its eight-byte prefix.
    assert(target[8 + name.len] == @as(u8, @truncate(dimension_count))); // then the count.
    return @intCast(12 + name.len);
}

/// Test helper: the dimensions of a tensor info, as little-endian `u64`s, at `target[0]`.
/// Returns the bytes written, which is where that info's type id starts.
fn write_dimensions(target: []u8, dimensions: []const u64) u64 {
    assert(dimensions.len >= 1); // Precondition: at least one dimension, as docs/GGUF.md says.
    assert(target.len >= dimensions.len * 8); // Precondition: one u64 per dimension.
    var written: u64 = 0;
    for (dimensions) |dimension| {
        var dim_bytes: [8]u8 = undefined; // `writeInt` wants a fixed-width array, not a slice.
        std.mem.writeInt(u64, &dim_bytes, dimension, .little);
        @memcpy(target[written .. written + 8], &dim_bytes);
        written += 8;
    }
    assert(target[0] == @as(u8, @truncate(dimensions[0]))); // Paired: the first dimension too.
    return written;
}

/// Test helper: a tensor info's type id and offset, little-endian, at `target[0]`. Always 12
/// bytes, the last two fields of an info.
fn write_info_tail(target: []u8, type_id: u32, offset: u64) void {
    assert(target.len >= 12); // Precondition: a type id and an offset, the info's whole tail.
    std.mem.writeInt(u32, target[0..4], type_id, .little);
    std.mem.writeInt(u64, target[4..12], offset, .little);
    assert(target[0] == @as(u8, @truncate(type_id))); // Paired: the id's low byte comes first.
    assert(target[4] == @as(u8, @truncate(offset))); // and the offset follows it.
}

/// Test helper: a whole tensor info, its dimensions' length being its dimension count. Returns
/// the total bytes written.
fn write_info(
    target: []u8,
    name: []const u8,
    dimensions: []const u64,
    type_id: u32,
    offset: u64,
) u64 {
    assert(dimensions.len >= 1); // Precondition: 1 to 4 dimensions, as the file states them.
    assert(dimensions.len <= dimension_count_max); // Paired: never more than the array holds.
    const head: u64 = write_info_head(target, name, @intCast(dimensions.len));
    const body: u64 = head + write_dimensions(target[head..], dimensions);
    write_info_tail(target[body..], type_id, offset);
    // Paired: the type id sits after name and dimensions, so a caller that skipped the name's
    // eight-byte prefix would land this byte on the wrong field.
    assert(target[body] == @as(u8, @truncate(type_id)));
    return body + 12;
}

test "a 2-D Q4_K tensor parses and its byte count is 737280" {
    var buffer: [64]u8 = undefined; // 50 bytes of info, and room to spare past its end
    const dimensions = [_]u64{ 2560, 512 }; // `qwen4exp.embedding_length`, 512 rows
    const written: u64 = write_info(&buffer, "blk.weight", &dimensions, 12, 64); // id 12: Q4_K
    assert(written == 50); // 12 + 10 for the name, 16 for the dimensions, 12 for the tail

    var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
    const info: TensorInfo = try parse(&cursor, 32); // the default alignment of docs/GGUF.md
    try std.testing.expectEqualStrings("blk.weight", info.name);
    try std.testing.expectEqual(@as(u8, 2), info.dimension_count);
    try std.testing.expectEqual(@as(u64, 2560), info.dimensions[0]); // the row dimension
    try std.testing.expectEqual(@as(u64, 512), info.dimensions[1]);
    try std.testing.expectEqual(@as(u64, 1), info.dimensions[2]); // the spare slots hold 1
    try std.testing.expectEqual(@as(u64, 1), info.dimensions[3]);
    try std.testing.expectEqual(TensorType.q4_k, info.tensor_type);
    try std.testing.expectEqual(@as(u64, 64), info.offset);
    try std.testing.expectEqual(written, cursor.position); // exactly this info, no over-read
    // No copy: the name points into the caller's buffer, just past its length prefix.
    try std.testing.expectEqual(@intFromPtr(&buffer) + 8, @intFromPtr(info.name.ptr));

    try std.testing.expectEqual(@as(u64, 1_310_720), element_count(&info));
    // 2560 elements is ten Q4_K blocks of 144 bytes: 1440 bytes a row, 512 rows.
    try std.testing.expectEqual(@as(u64, 737_280), try byte_count(&info));
}

test "a 3-D expert tensor is 2560/256 x 110 x 640 x 512 bytes of IQ3_S" {
    var buffer: [64]u8 = undefined; // 54 bytes of info
    const dimensions = [_]u64{ 2560, 640, 512 }; // row, expert size, expert count
    const written: u64 = write_info(&buffer, "expert", &dimensions, 21, 0); // id 21: IQ3_S
    assert(written == 54); // 12 + 6 for the name, 24 for the dimensions, 12 for the tail

    var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
    const info: TensorInfo = try parse(&cursor, 32);
    try std.testing.expectEqual(@as(u8, 3), info.dimension_count);
    try std.testing.expectEqual(@as(u64, 640), info.dimensions[1]);
    try std.testing.expectEqual(@as(u64, 1), info.dimensions[3]); // the one spare slot
    try std.testing.expectEqual(TensorType.iq3_s, info.tensor_type);
    try std.testing.expectEqual(@as(u64, 0), info.offset); // offset 0 is aligned for every one
    try std.testing.expectEqual(written, cursor.position);

    try std.testing.expectEqual(@as(u64, 838_860_800), element_count(&info));
    // 2560 elements is ten IQ3_S blocks of 110 bytes: 1100 bytes a row, 640 x 512 rows.
    try std.testing.expectEqual(@as(u64, 360_448_000), try byte_count(&info));
}

test "dimension counts 1 to 4 parse and leave the spare slots holding 1" {
    const Case = struct { count: u8, size: u64, elements: u64 }; // `size`: info bytes, name "k"
    // 13 bytes of head for the one-byte name, then 8 per dimension, then a 12-byte tail. Every
    // dimension is 8, so `elements` is 8 to the power of the count: a product, never a sum.
    const cases = [_]Case{
        .{ .count = 1, .size = 33, .elements = 8 },
        .{ .count = 2, .size = 41, .elements = 64 },
        .{ .count = 3, .size = 49, .elements = 512 },
        .{ .count = 4, .size = 57, .elements = 4096 },
    };
    comptime {
        assert(cases.len == dimension_count_max); // the whole accepted range, not a sample
        assert(cases[0].size == 12 + 1 + 8 * 1 + 12); // derived here, not copied from a run
    }

    for (cases) |case| {
        var buffer: [64]u8 = @splat(0);
        const dimensions = [_]u64{ 8, 8, 8, 8 };
        const written: u64 = write_info(
            &buffer,
            "k",
            dimensions[0..case.count],
            0, // id 0: F32, one element per block
            32,
        );
        try std.testing.expectEqual(case.size, written);

        var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
        const info: TensorInfo = try parse(&cursor, 32);
        try std.testing.expectEqual(case.count, info.dimension_count);
        try std.testing.expectEqual(written, cursor.position);
        for (0..case.count) |index| {
            try std.testing.expectEqual(@as(u64, 8), info.dimensions[index]); // the declared ones
        }
        for (case.count..info_dimensions_len) |index| {
            try std.testing.expectEqual(@as(u64, 1), info.dimensions[index]); // never 0, never 8
        }
        // F32 costs four bytes an element, so this ties `byte_count`'s row-based path (all
        // elements are one block) to `element_count`'s product.
        try std.testing.expectEqual(case.elements, element_count(&info));
        const expected_bytes: u64 = case.elements * gguf_tensor_type.block_bytes(.f32);
        try std.testing.expectEqual(expected_bytes, try byte_count(&info));
    }
}

test "a dimension count outside 1 to 4 is refused before any dimension is read" {
    // 0 and 5 are just outside the range; the larger values are what a corrupt u32 looks like.
    // Each buffer stops after the count, so an implementation that read dimensions first would
    // report error.Truncated here; these report the count, which is the first broken field.
    for ([_]u32{ 0, 5, 6, 99, std.math.maxInt(u32) }) |count| {
        assert(count < 1 or count > dimension_count_max); // Negative space, by the limit itself.
        var buffer: [32]u8 = undefined;
        const head: u64 = write_info_head(&buffer, "k", count);
        assert(head == 13); // 12 + the one-byte name: no dimension bytes exist at all

        var cursor: Cursor = .{ .bytes = buffer[0..head], .position = 0 };
        try std.testing.expectError(error.InvalidDimensionCount, parse(&cursor, 32));
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // the failed info is undone
    }
}

test "a zero dimension is refused before the type id and the offset are read" {
    // Dimension 0 in the first slot and in the last, and both with an offset that is itself
    // misaligned (7) and a type id that is itself unsupported (2, Q4_0): the zero dimension comes
    // first in the file, so it is the error, whatever follows it.
    const cases = [_][]const u64{
        &[_]u64{0},
        &[_]u64{ 2560, 0 },
        &[_]u64{ 2560, 640, 0 },
        &[_]u64{ 0, 1, 1, 1 },
    };
    for (cases) |dimensions| {
        var buffer: [64]u8 = undefined;
        const written: u64 = write_info(&buffer, "k", dimensions, 2, 7); // bad id, bad offset
        var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
        try std.testing.expectError(error.ZeroDimension, parse(&cursor, 32));
        try std.testing.expectEqual(@as(u64, 0), cursor.position);
    }
}

test "an offset that is not a multiple of the alignment is refused" {
    const dimensions = [_]u64{ 2560, 512 };
    // One past a multiple, one before, and values in other residue classes: 32 is the default
    // alignment of docs/GGUF.md, and 4096 is the largest alignment `gguf_file` allows.
    for ([_]u64{ 1, 31, 33, 2_560_001 }) |offset| {
        assert(offset % 32 != 0); // Negative space: none of these is aligned for 32.
        var buffer: [64]u8 = undefined;
        const written: u64 = write_info(&buffer, "k", &dimensions, 12, offset);

        var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
        try std.testing.expectError(error.MisalignedTensor, parse(&cursor, 32));
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // the failed info is undone
    }

    // The rule is "a multiple of the alignment that was passed in", not a property of the offset
    // alone: the same bytes are refused for 32 and accepted for 1, which divides everything.
    var tiny: [64]u8 = undefined;
    const tiny_written: u64 = write_info(&tiny, "k", &dimensions, 12, 1);
    var strict: Cursor = .{ .bytes = tiny[0..tiny_written], .position = 0 };
    try std.testing.expectError(error.MisalignedTensor, parse(&strict, 32));
    var lenient: Cursor = .{ .bytes = tiny[0..tiny_written], .position = 0 };
    const aligned_one: TensorInfo = try parse(&lenient, 1); // alignment 1 divides every offset
    try std.testing.expectEqual(@as(u64, 1), aligned_one.offset);
    try std.testing.expectEqual(tiny_written, lenient.position);

    // The guard is the remainder, not the magnitude: offsets well past a buffer's length are
    // accepted when they are aligned, because the data section is not read here.
    var huge: [64]u8 = undefined;
    const written: u64 = write_info(&huge, "k", &dimensions, 12, 1_048_576);
    var cursor: Cursor = .{ .bytes = huge[0..written], .position = 0 };
    const info: TensorInfo = try parse(&cursor, 4096);
    try std.testing.expectEqual(@as(u64, 1_048_576), info.offset);

    // An over-large offset whose low bits are aligned is not corrupt by this rule either, and no
    // arithmetic here can wrap it: maxInt(u64) - 31 is a multiple of 32.
    var edge: [64]u8 = undefined;
    const edge_written: u64 = write_info(&edge, "k", &dimensions, 12, std.math.maxInt(u64) - 31);
    var edge_cursor: Cursor = .{ .bytes = edge[0..edge_written], .position = 0 };
    const edge_info: TensorInfo = try parse(&edge_cursor, 32);
    try std.testing.expectEqual(std.math.maxInt(u64) - 31, edge_info.offset);
    // One byte less is the same offset in another residue class, and is refused.
    const bad_offset: u64 = std.math.maxInt(u64) - 32;
    assert(bad_offset % 32 != 0);
    _ = write_info(&edge, "k", &dimensions, 12, bad_offset);
    edge_cursor.position = 0;
    try std.testing.expectError(error.MisalignedTensor, parse(&edge_cursor, 32));
}

test "an unsupported type id is refused after the dimensions and before the offset is read" {
    const Case = struct { id: u32, offset: u64 };
    // Ids 2 (Q4_0) and 3 are real ggml types this model never uses, 43 is one past the last id,
    // and 12 (Q4_K) is supported. The offsets are misaligned too, so an implementation that read
    // and checked the offset first would report MisalignedTensor here instead.
    const cases = [_]Case{
        .{ .id = 2, .offset = 7 },
        .{ .id = 3, .offset = 33 },
        .{ .id = 43, .offset = 1 },
        .{ .id = std.math.maxInt(u32), .offset = 96 },
        .{ .id = 12, .offset = 7 }, // supported id, still refused for its offset alone
    };
    const dimensions = [_]u64{ 2560, 512 };
    for (cases) |case| {
        var buffer: [64]u8 = undefined;
        const written: u64 = write_info(&buffer, "k", &dimensions, case.id, case.offset);

        var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
        if (case.id == 12) {
            try std.testing.expectError(error.MisalignedTensor, parse(&cursor, 32));
        } else {
            try std.testing.expectError(error.UnsupportedTensorType, parse(&cursor, 32));
        }
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // the failed info is undone
    }
}

test "a dimension product over element_count_max is refused; the product, not each dimension" {
    // Each of these two is far under the limit on its own, and their product is one element over
    // it: a cap applied to each dimension instead of to the product would accept this tensor.
    const half = [_]u64{ element_count_max / 2 + 1, 2 };
    try std.testing.expect(half[0] < element_count_max);
    try std.testing.expect(half[1] < element_count_max);
    var buffer: [64]u8 = undefined;
    var written: u64 = write_info(&buffer, "k", &half, 12, 0);
    var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
    try std.testing.expectError(error.TooManyElements, parse(&cursor, 32));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // The limit itself is accepted, and one block over it is refused: the guard is the product,
    // inclusive at the limit.
    const at_limit = [_]u64{element_count_max};
    written = write_info(&buffer, "k", &at_limit, 12, 0);
    cursor = Cursor{ .bytes = buffer[0..written], .position = 0 };
    const info: TensorInfo = try parse(&cursor, 32);
    try std.testing.expectEqual(element_count_max, element_count(&info));

    const over_limit = [_]u64{element_count_max + 256};
    written = write_info(&buffer, "k", &over_limit, 12, 0);
    cursor = Cursor{ .bytes = buffer[0..written], .position = 0 };
    try std.testing.expectError(error.TooManyElements, parse(&cursor, 32));
    try std.testing.expectEqual(@as(u64, 0), cursor.position);

    // A product past `u64` itself, not merely past the limit: a cap that multiplied first and
    // compared afterwards would overflow here instead of refusing. Neither dimension gives it
    // away on its own; only their true product, 2^90, is unrepresentable.
    const wrap = [_]u64{ element_count_max, element_count_max };
    written = write_info(&buffer, "k", &wrap, 12, 0);
    cursor = Cursor{ .bytes = buffer[0..written], .position = 0 };
    try std.testing.expectError(error.TooManyElements, parse(&cursor, 32));
    try std.testing.expectEqual(@as(u64, 0), cursor.position); // the refused info consumes none
}

test "a truncated tensor info consumes nothing, at every field boundary" {
    var buffer: [64]u8 = undefined;
    const dimensions = [_]u64{ 2560, 640, 512 };
    const written: u64 = write_info(&buffer, "k", &dimensions, 21, 96); // id 21: IQ3_S
    assert(written == 49); // 13 head, 24 dimensions, 12 tail for the one-byte name

    // 0-7 name length, 8 name, 9-12 count, 13-36 dimensions, 37-40 type id, 41-48 offset.
    for ([_]u64{ 0, 7, 8, 12, 13, 20, 21, 28, 36, 37, 40, 44, 48 }) |length| {
        assert(length < written); // every case is a truncated view of the same info
        var cursor: Cursor = .{ .bytes = buffer[0..length], .position = 0 };
        try std.testing.expectError(error.Truncated, parse(&cursor, 32));
        try std.testing.expectEqual(@as(u64, 0), cursor.position); // no half-parsed info
    }

    // An info further into the buffer rewinds to where the parse started, not to the start of the
    // buffer: a caller that stops at the first bad info can carry on from where it was.
    var padded: [70]u8 = @splat(0); // six pad bytes, then the info minus its last two bytes
    @memcpy(padded[6 .. 6 + written - 2], buffer[0 .. written - 2]);
    var shifted: Cursor = .{ .bytes = padded[0 .. 6 + written - 2], .position = 6 };
    try std.testing.expectError(error.Truncated, parse(&shifted, 32));
    try std.testing.expectEqual(@as(u64, 6), shifted.position);
}

test "byte_count prices the row first, so a bad row is not reported as Overflow" {
    const Case = struct { tensor_type: TensorType, dimensions: [4]u64, expected: anyerror };
    // Every case has factors that would overflow a u64 product if the dimensions were multiplied
    // before the row was priced. `row_elements_max` is `element_count_max` (comptime block), so
    // parse could never produce these: they are the hand-built infos, and the two limit errors
    // can only come from sizing the row.
    const cases = [_]Case{
        // A row over the element limit is the row's error, not a product overflow.
        .{
            .tensor_type = .q8_0,
            .dimensions = .{ element_count_max + 256, element_count_max, 1, 1 },
            .expected = error.TooManyElements,
        },
        // 255 is not a whole 256-element Q4_K block, whatever the other dimensions say.
        .{
            .tensor_type = .q4_k,
            .dimensions = .{ 255, element_count_max, 1, 1 },
            .expected = error.NotBlockAligned,
        },
    };
    comptime {
        assert(element_count_max == gguf_tensor_type.row_elements_max);
    }

    for (cases) |case| {
        const info: TensorInfo = .{
            .name = "hand-built",
            .dimensions = case.dimensions,
            .dimension_count = 4,
            .tensor_type = case.tensor_type,
            .offset = 0,
        };
        try std.testing.expectError(case.expected, byte_count(&info));
    }

    // Overflow is still reported, when the row is fine and the rest of the product is not: a
    // row_bytes answer times element_count_max does not fit u64 (comptime block above).
    const huge: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ element_count_max, element_count_max, 1, 1 },
        .dimension_count = 4,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectError(error.Overflow, byte_count(&huge));

    // And a hand-built row of zero elements is a tensor of zero bytes, not an error: `parse`
    // refuses a zero dimension, `row_bytes` accepts a zero row, and this is where the two meet.
    const empty: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ 0, 1, 1, 1 },
        .dimension_count = 1,
        .tensor_type = .q4_k,
        .offset = 0,
    };
    try std.testing.expectEqual(@as(u64, 0), try byte_count(&empty));
}

test "byte_count guards each factor at the boundary where a u64 product stops fitting" {
    // The largest Q8_0 row the limit allows, then its other dimensions: the byte total stops just
    // under maxInt(u64), so every factor has to be checked before it is applied.
    const row: u64 = try row_bytes(.q8_0, element_count_max); // 37_383_395_344_384
    assert(row > 0); // Precondition: a zero row would make every case below pass trivially.
    // maxInt(u64) / row is 493_447: that factor fits and the next one over does not, so the
    // guard is pinned to the boundary rather than merely to "big".
    const factor_max: u64 = 493_447;
    assert(row * factor_max <= std.math.maxInt(u64)); // the boundary fact this test rests on

    const fits: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ element_count_max, factor_max, 1, 1 },
        .dimension_count = 4,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectEqual(row * factor_max, try byte_count(&fits));

    // One more a factor: past maxInt(u64), and reported as Overflow, never as a wrapped total.
    const over: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ element_count_max, factor_max + 1, 1, 1 },
        .dimension_count = 4,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectError(error.Overflow, byte_count(&over));

    // The first factor passes and the second one fails: the loop guards each factor in turn and
    // never forms the product of the dimensions first.
    const second: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ element_count_max, 4, factor_max, 1 },
        .dimension_count = 4,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectError(error.Overflow, byte_count(&second));
}

test "byte_count accepts the factor that fills a u64 exactly" {
    // The exact-fit partner of the test above. The guard is `bytes > maxInt(u64) / factor`, so
    // `>` and `>=` answer differently only where the two sides are equal, and that needs
    // `maxInt(u64) % factor < factor`. For a 32-element Q8_0 row (34 bytes) the factor
    // maxInt(u64) / 34 = 542_551_296_285_575_047 does it: 34 == maxInt(u64) / factor, so the
    // product 34 * factor is accepted. That product is maxInt(u64) - 17, pinned below.
    const exact_factor: u64 = 542_551_296_285_575_047; // maxInt(u64) / 34, the row's own price
    comptime {
        assert(34 * exact_factor == std.math.maxInt(u64) - 17); // the row's price, exactly
    }

    const fits: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ 32, exact_factor, 1, 1 },
        .dimension_count = 4,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectEqual(@as(u64, 34), try row_bytes(.q8_0, 32)); // the row this rests on
    try std.testing.expectEqual(
        @as(u64, 18_446_744_073_709_551_598), // 34 * exact_factor, maxInt(u64) - 17
        try byte_count(&fits),
    );

    // One more: the true product is past maxInt(u64), so the same guard refuses it. Without this
    // case a guard that wrapped the total instead of refusing it would pass.
    const over: TensorInfo = .{
        .name = "hand-built",
        .dimensions = .{ 32, exact_factor + 1, 1, 1 },
        .dimension_count = 4,
        .tensor_type = .q8_0,
        .offset = 0,
    };
    try std.testing.expectError(error.Overflow, byte_count(&over));
}

test "element_count multiplies the declared dimensions and nothing else" {
    // Four infos over the same shape: each holds 1 in every slot its count does not declare, so
    // `elements` is the product of the declared ones. The fourth is the only one where a spare
    // slot is in play at all, and an info holding 0 or a leftover byte there would trip
    // `element_count`'s precondition assert rather than return a wrong number.
    const Case = struct { dimensions: [4]u64, count: u8, elements: u64 };
    const cases = [_]Case{
        .{ .dimensions = .{ 2560, 1, 1, 1 }, .count = 1, .elements = 2560 },
        .{ .dimensions = .{ 2560, 640, 1, 1 }, .count = 2, .elements = 1_638_400 },
        .{ .dimensions = .{ 2560, 640, 512, 1 }, .count = 3, .elements = 838_860_800 },
        .{ .dimensions = .{ 2560, 640, 512, 3 }, .count = 4, .elements = 2_516_582_400 },
    };
    comptime {
        assert(cases.len == dimension_count_max); // the whole accepted range, not a sample
    }

    for (cases) |case| {
        const info: TensorInfo = .{
            .name = "hand-built",
            .dimensions = case.dimensions,
            .dimension_count = case.count,
            .tensor_type = .iq3_s,
            .offset = 0,
        };
        try std.testing.expectEqual(case.elements, element_count(&info));
        try std.testing.expect(element_count(&info) <= element_count_max);
    }

    // An info that parses is bounded by the limit, so `element_count` may be taken unchecked.
    var buffer: [64]u8 = undefined;
    const dimensions = [_]u64{ 2560, 640, 512 };
    const written: u64 = write_info(&buffer, "k", &dimensions, 21, 0);
    var cursor: Cursor = .{ .bytes = buffer[0..written], .position = 0 };
    const info: TensorInfo = try parse(&cursor, 32);
    try std.testing.expectEqual(@as(u64, 838_860_800), element_count(&info));
    try std.testing.expect(element_count(&info) <= element_count_max); // the parse-time cap holds
}

test "data_start rounds up to the nearest multiple of the alignment" {
    // The first three cases: the boundary cases of a round-up at the default alignment.
    try std.testing.expectEqual(@as(u64, 512), data_start(512, 32)); // exactly on one
    try std.testing.expectEqual(@as(u64, 512), data_start(511, 32)); // one below
    try std.testing.expectEqual(@as(u64, 544), data_start(513, 32)); // one above, the *next* one
    try std.testing.expectEqual(@as(u64, 0), data_start(0, 32)); // an empty header region
    // The residue one below a multiple needs alignment-1 of padding, never more.
    try std.testing.expectEqual(@as(u64, 32), data_start(1, 32));
    try std.testing.expectEqual(@as(u64, 32), data_start(31, 32));

    // Every residue class of a wider alignment: a position already on a multiple of 16 stays
    // where it is, and each residue above it rounds forward to the *next* multiple.
    for ([_]u64{ 0, 1, 7, 8, 15 }) |residue| {
        const position: u64 = 4096 + residue;
        const aligned: u64 = data_start(position, 16);
        const expected: u64 = if (residue == 0) 4096 else 4112;
        try std.testing.expectEqual(expected, aligned); // forward, never back to 4096
        try std.testing.expect(aligned >= position); // rounding up, never back
        try std.testing.expectEqual(@as(u64, 0), aligned % 16); // and a multiple at all
    }
    for ([_]u64{ 0, 1, 31, 4_294_967_295 }) |position| {
        try std.testing.expectEqual(position, data_start(position, 1)); // every offset is aligned
    }

    // The largest alignment `gguf_file` accepts, close to the top of the address space: where an
    // unchecked `position + alignment` would wrap, and where the precondition stops it.
    const top: u64 = std.math.maxInt(u64) - 4096; // residue 4095 for an alignment of 4096
    try std.testing.expectEqual(top + 1, data_start(top, 4096)); // one byte of padding
    try std.testing.expectEqual(@as(u64, 0), data_start(top, 4096) % 4096);
    try std.testing.expectEqual(@as(u64, 8_192), data_start(4_097, 4_096)); // next multiple up
}
