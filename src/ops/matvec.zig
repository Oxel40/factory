//! The reference matvec: `out[r]` is the dot of row `first_row + r` of a quantized tensor with
//! `x`. This is the plain form M5's fast kernels are measured against, so it is written for exact
//! agreement with one arithmetic and not for speed: each row is dequantized with
//! `quant/dequantize.zig`'s `dequantize_rows` into the caller's one-row scratch buffer, dotted in
//! `f64` in index order, and its sum rounded to f32 once. `tests/golden/gen/ops.c` names that
//! arithmetic `exact_dots` (`tests/golden/gen/ops.c:358`), which sums
//! `sum += (double) scratch[element] * (double) x[element];` for every `element` of a row,
//! and ends with `out[row] = (float) sum;`. Its output is the second half of the output
//! section of every case of `tests/golden/ops/matvec.bin`, which this op reproduces bit for
//! bit. ggml's own matvec, the first half of the same section, quantizes `x` to the format's
//! `vec_dot_type` before it dots, and differs by the per-format bound that file's README
//! records.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // a tensor: its info plus its own bytes
const tensor_type_module = @import("../gguf/tensor_type.zig");
const dequantize_module = @import("../quant/dequantize.zig");

const Tensor = gguf_model.Tensor; // the `model_files` pair: a parsed info and the bytes it views

/// `out[r]` holds the dot of row `first_row + r` (0-based) of `tensor` with `x`, for every `r` in
/// `0..out.len`. One row is `tensor.info.dimensions[0]` elements wide and costs
/// `row_bytes(tensor.info.tensor_type, row_elements)` bytes, so the tensor holds
/// `tensor.data.len / row_stride_bytes` rows, the count `dequantize_rows` counts them by.
///
/// `x` is one row long and `scratch` at least one row long: only `scratch[0..row_elements]`
/// is read or written, and that one-row window is reused for every row of the run. Nothing is
/// allocated, and no view of `tensor.data`, `x` or `scratch` outlives the call.
///
/// A row length the size table refuses is answered as the row itself (`NotBlockAligned`,
/// `TooManyElements`), and a row of no elements as `NotWholeRows`: the same answers
/// `dequantize_rows` gives the same tensor. `x` of any other length is `VectorLengthMismatch`
/// and a `scratch` shorter than one row `ScratchTooSmall`, both refused after the row's own
/// price (`row_bytes`) and before any of its bytes are read. `first_row` past the tensor's row
/// count, or a run of `out.len` rows that does not fit in `tensor.data`, is `RowOutOfRange`; the
/// run is bounded before the first row is dequantized, so a refusal leaves every element of
/// `out` and of `scratch` as it found them. `first_row` equal to the row count is legal exactly
/// when `out` is empty, and `out.len` of 0 writes nothing.
pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, scratch: []f32) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    // A row of no elements prices at zero bytes, and the division below would divide by that.
    // The answer is the one `dequantize_rows` gives a tensor whose `dimensions[0]` is zero.
    if (row_elements == 0) return error.NotWholeRows;
    const row_stride_bytes: u64 = try tensor_type_module.row_bytes(
        tensor.info.tensor_type,
        row_elements,
    );
    assert(row_stride_bytes >= 1); // Precondition: the row count and the window divide by this
    if (@as(u64, x.len) != row_elements) return error.VectorLengthMismatch;
    if (@as(u64, scratch.len) < row_elements) return error.ScratchTooSmall;

    const rows: u64 = @intCast(out.len);
    const data_bytes: u64 = @intCast(tensor.data.len);
    const rows_in_data: u64 = data_bytes / row_stride_bytes; // the tensor's own row count
    if (first_row > rows_in_data) return error.RowOutOfRange; // equal only when `out` is empty
    if (rows > rows_in_data - first_row) return error.RowOutOfRange; // cannot go negative: above

    const one_row: []f32 = scratch[0..@intCast(row_elements)]; // one row of the caller's buffer
    for (out, 0..) |*value, index| {
        try dequantize_module.dequantize_rows(tensor, first_row + @as(u64, index), one_row);
        var sum: f64 = 0.0; // wider than any product or partial sum, as `exact_dots` keeps it
        for (one_row, x) |row_value, x_value| {
            sum += @as(f64, row_value) * @as(f64, x_value); // the product too, not only the total
        }
        value.* = @floatCast(sum); // the one rounding from the f64 sum to the f32 result
    }
}

/// Test helper: whether every slot of `values` still holds `unwritten`, so the refusal that
/// came before this wrote none of them - a partial write shows up here. A NaN never equals
/// itself, so the bits are compared, not the value.
fn untouched(values: []const f32) bool {
    assert(values.len > 0); // Precondition: an empty slice says nothing about the write.
    for (values) |value| {
        if (@as(u32, @bitCast(value)) != 0xFFFF_FFFF) return false;
    }
    return true;
}

/// What no row of any fixture below can produce: every value they quantize or hold is a small
/// number, so a slot still carrying this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test fixture: three rows of eight f32 values, row `r` holding `(r + 1) * 1, ..., (r + 1) * 8`,
/// so the dot of row `r` with a vector of eight ones is `(r + 1) * 36` - 36 is 8 * 9 / 2, the sum
/// of 1 through 8.
const counted: [3 * 8 * 4]u8 = blk: {
    var bytes: [3 * 8 * 4]u8 = undefined;
    for (0..3) |row| {
        for (0..8) |element| {
            const value: f32 = @floatFromInt((row + 1) * (element + 1));
            const at = (row * 8 + element) * 4;
            std.mem.writeInt(u32, bytes[at..][0..4], @bitCast(value), .little);
        }
    }
    break :blk bytes;
};

/// Test fixture: the one row of `cancelling_values`, ten f32 values that add to 8 only when the
/// running total is wider than f32: 1e8 has an ulp of 8 there, so an f32 total absorbs the eight
/// ones and ends at 0.0.
const cancelling_values = [_]f32{ 1e8, 1, 1, 1, 1, 1, 1, 1, 1, -1e8 };
const cancelling: [40]u8 = blk: {
    var bytes: [40]u8 = undefined;
    for (cancelling_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: the one row `[0x3f80_0001, -1.0]` of two f32 values, which are 1.0000001192 and
/// -1.0, dotted below with the two 1e7 values of `wide` (0x4b18_9680). Each product needs the
/// 24 bits of one mantissa times the 24 of the other, which no f32 holds: taken in f32 the
/// first product is 0x4b18_9681, exactly 10000001, and the pair sums to 0x3f80_0000, one;
/// taken in f64 it is 10000001.1920929 and they sum to 0x3f98_9680.
const product_values = [_]f32{ @bitCast(@as(u32, 0x3f80_0001)), -1.0 };
const products: [8]u8 = blk: {
    var bytes: [8]u8 = undefined;
    for (product_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: two whole Q8_0 blocks, 34 bytes each - a little-endian f16 scale and 32 signed
/// quantized values. Block `r` scales by `r + 1` and holds 0, 1, ..., 31, so its dequantized row
/// is `(r + 1) * 0, ..., (r + 1) * 31` and its dot with a vector of 32 ones is `(r + 1) * 496`;
/// 496 is 32 * 31 / 2, the sum of 0 through 31. The scales are the f16 patterns 0x3c00 (1.0) and
/// 0x4000 (2.0).
const quantized: [2 * 34]u8 = blk: {
    var bytes: [2 * 34]u8 = undefined;
    for (0..2) |block| {
        const scale: u16 = if (block == 0) 0x3c00 else 0x4000; // 1.0 and 2.0 as f16
        std.mem.writeInt(u16, bytes[block * 34 ..][0..2], scale, .little);
        for (0..32) |element| {
            bytes[block * 34 + 2 + element] = @intCast(element);
        }
    }
    break :blk bytes;
};

/// Test helper: a tensor of `kind` whose `dimensions[0]` is `row_elements` and whose data is
/// `bytes`: the `model_files` pair `dequantize_rows` is handed, built here so a row length of any
/// shape can be named. The declared second dimension is 1 whatever the bytes hold, which no path
/// through the op reads.
fn tensor_of(kind: tensor_type_module.TensorType, row_elements: u64, bytes: []const u8) Tensor {
    return .{
        .info = .{
            .name = "fixture",
            .dimensions = .{ row_elements, 1, 1, 1 },
            .dimension_count = 2,
            .tensor_type = kind,
            .offset = 0,
        },
        .data = bytes,
    };
}

comptime {
    // The fixtures against the size table the op prices rows with: `counted` is three f32 rows of
    // eight elements and `quantized` two whole Q8_0 blocks, and a byte count that disagrees with
    // the table would make every range below agree with the wrong bytes.
    assert(counted.len == 3 * (tensor_type_module.row_bytes(.f32, 8) catch unreachable));
    assert(quantized.len == 2 * (tensor_type_module.row_bytes(.q8_0, 32) catch unreachable));
    // The `quantized` fixture spells Q8_0's geometry out in bytes - a 34-byte block of 32
    // elements - so the table that prices those bytes is pinned against it here too.
    assert(tensor_type_module.block_bytes(.q8_0) == 34);
    assert(tensor_type_module.block_elements(.q8_0) == 32);
    assert(cancelling.len == 10 * 4); // ten f32 values, four bytes each
    assert(products.len == 2 * 4); // and here two
    // Byte order, read back as the tensor's data section: the first value of `counted` is the f32
    // 1.0 (0x3f800000) and the first scale of `quantized` is the f16 1.0 (0x3c00), so a fixture
    // built in the wrong order is caught before any dot is compared.
    assert(std.mem.readInt(u32, counted[0..4], .little) == 0x3f80_0000);
    assert(std.mem.readInt(u16, quantized[0..2], .little) == 0x3c00);
    assert(std.mem.readInt(u16, quantized[34..36], .little) == 0x4000);
}

/// Test helper: eight 1.0 values, as long as one row of `counted`.
fn ones8() [8]f32 {
    return @splat(1.0);
}

test "one row of the tensor becomes one output value" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};

    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    // The same buffer and the same `x` at the last row: row 1 is scaled by 2 and row 2 by 3, so a
    // run that read the same bytes twice, or at a 4-byte stride, lands somewhere else.
    try matvec(&made, tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 72.0), made[0]);
    try matvec(&made, tensor, 2, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[0]);
}

test "a run of rows reaches the end of the tensor exactly" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [3]f32 = @splat(unwritten);

    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    try std.testing.expectEqual(@as(f32, 72.0), made[1]);
    try std.testing.expectEqual(@as(f32, 108.0), made[2]);
    // Rows 1 and 2: `first_row + out.len` is exactly the tensor's three rows, and the run that
    // asks for one more is refused below, so this bound is reached and not stepped over.
    @memset(&made, unwritten);
    try matvec(made[0..2], tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 72.0), made[0]);
    try std.testing.expectEqual(@as(f32, 108.0), made[1]);
}

test "the last row is in range and one row past the tensor is refused with `out` untouched" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    // 96 bytes of f32 at 32 bytes a row is 3 rows: row 2 is the last the bytes hold.
    try matvec(&made, tensor, 2, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[0]);
    @memset(&made, unwritten);
    try std.testing.expectError(error.RowOutOfRange, matvec(&made, tensor, 3, &ones, &row));
    assert(untouched(&made));
    // A run that starts inside the tensor and asks past its end is refused whole: rows 1 and
    // 2 fit and row 3 does not, so a bound taken from `first_row` alone would write two.
    var three: [3]f32 = @splat(unwritten);
    try std.testing.expectError(error.RowOutOfRange, matvec(&three, tensor, 1, &ones, &row));
    assert(untouched(&three));
}

test "an empty run is legal at the row limit and refused one past it" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = @splat(unwritten);
    var none: [0]f32 = .{};
    // Three rows, so row 3 is the end of the tensor and asks for nothing.
    try matvec(&none, tensor, 3, &ones, &row);
    try std.testing.expectError(error.RowOutOfRange, matvec(&none, tensor, 4, &ones, &row));
    assert(untouched(&row)); // no row was asked for, so no row of the scratch was written
}

test "`x` one element short and one element long are both refused" {
    const tensor = tensor_of(.f32, 8, &counted);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    // One row is eight elements, so seven and nine sit on either side of the comparison. Weaken
    // it to `<` and the long vector is no longer refused: it reaches `for (one_row, x)` with
    // lengths 8 and 9 and dies with `panic: for loop over objects with non-equal lengths`, so no
    // value is produced for the untouched buffer to report. No other input in the suite reaches
    // that comparison with an `x` longer than one row - the 7-element `x` of the zero-element row
    // case below is answered `NotWholeRows` by the `row_elements == 0` guard, which runs before
    // the length comparison - so this test's crash is what kills the weakening.
    const short: [7]f32 = @splat(1.0);
    const long: [9]f32 = @splat(1.0);
    try std.testing.expectError(
        error.VectorLengthMismatch,
        matvec(&made, tensor, 0, &short, &row),
    );
    try std.testing.expectError(
        error.VectorLengthMismatch,
        matvec(&made, tensor, 0, &long, &row),
    );
    assert(untouched(&made));
}

test "a `scratch` shorter than one row is refused and one row long is enough" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var made: [1]f32 = .{unwritten};
    var short: [7]f32 = @splat(unwritten);
    try std.testing.expectError(
        error.ScratchTooSmall,
        matvec(&made, tensor, 0, &ones, &short),
    );
    assert(untouched(&short)); // the refusal wrote no part of the buffer it was given
    // Eight is a row, and nine is more than a row: only the first eight of the nine are used, so
    // the ninth slot keeps what it was handed.
    var wide: [9]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, wide[0..8]);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    try matvec(&made, tensor, 0, &ones, &wide);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(wide[8])));
}

test "the buffer guards run before the range guard, and the row price before both" {
    const tensor = tensor_of(.f32, 8, &counted);
    const short_x: [7]f32 = @splat(1.0);
    var empty: [0]f32 = .{};
    var made: [1]f32 = .{unwritten};
    // `x` too short and no scratch at all: the length of `x` is the guard that runs first.
    try std.testing.expectError(
        error.VectorLengthMismatch,
        matvec(&made, tensor, 0, &short_x, &empty),
    );
    // A scratch of no rows and a `first_row` past the end: the scratch is the guard that runs.
    try std.testing.expectError(
        error.ScratchTooSmall,
        matvec(&made, tensor, 9, &ones8(), &empty),
    );
    // A row length the size table refuses, with both buffers wrong as well: the row's own refusal
    // comes first, because it is a fact about the tensor and not about the caller's buffers.
    // 255 is no whole number of `q8_0`'s 32-element blocks.
    const broken = tensor_of(.q8_0, 255, &quantized);
    const wide: [255]f32 = @splat(1.0);
    var big: [255]f32 = @splat(unwritten);
    try std.testing.expectError(error.NotBlockAligned, matvec(&made, broken, 0, &wide, &empty));
    try std.testing.expectError(error.NotBlockAligned, matvec(&made, broken, 9, &wide, &big));
    // An empty row, with an `x` that does not match it: still the row's own refusal, which is
    // also what keeps the division by the stride from dividing by zero.
    const empty_row = tensor_of(.f32, 0, &counted);
    try std.testing.expectError(
        error.NotWholeRows,
        matvec(&made, empty_row, 0, &short_x, &empty),
    );
    const none: [0]f32 = .{};
    try std.testing.expectError(error.NotWholeRows, matvec(&made, empty_row, 0, &none, &empty));
}

test "a row longer than the size table allows is refused as TooManyElements" {
    const tensor = tensor_of(
        .q8_0,
        tensor_type_module.row_elements_max + 32, // 2^45 + 32, one block past the limit
        &quantized,
    );
    var made: [1]f32 = .{unwritten};
    const none_x: [0]f32 = .{};
    const none_scratch: [0]f32 = .{};
    // No `x` of that length exists here, so the refusal must come before the two buffer guards,
    // which is what the case above pins as well.
    try std.testing.expectError(
        error.TooManyElements,
        matvec(&made, tensor, 0, &none_x, &none_scratch),
    );
    assert(untouched(&made));
}

test "the dot is summed in f64 and its products are taken in f64" {
    // Ten values whose f32 running total absorbs the eight ones into 1e8 and ends at 0.0; the f64
    // total keeps them and rounds once, to 8.0 exactly (0x41000000).
    const cancelling_tensor = tensor_of(.f32, 10, &cancelling);
    const ones: [10]f32 = @splat(1.0);
    var row: [10]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    try matvec(&made, cancelling_tensor, 0, &ones, &row);
    assert(@as(u32, @bitCast(made[0])) == 0x4100_0000); // 8.0, and an f32 total answers 0.0
    // Two products of 24-bit mantissa times 24-bit exponent: an f32 product is 1e7 + 1 exactly,
    // so the pair sums to 1.0, while the f64 products sum to 1.1920929 (0x3f98_9680).
    const products_tensor = tensor_of(.f32, 2, &products);
    const wide: [2]f32 = .{ 1e7, 1e7 };
    var two: [2]f32 = undefined;
    @memset(&two, unwritten);
    try matvec(&made, products_tensor, 0, &wide, &two);
    assert(@as(u32, @bitCast(made[0])) == 0x3f98_9680);
}

test "a quantized row is dequantized before it is dotted" {
    const tensor = tensor_of(.q8_0, 32, &quantized);
    const ones: [32]f32 = @splat(1.0);
    var row: [32]f32 = undefined;
    var made: [2]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, &row);
    // 496 and 992 are the two rows' sums; the raw bytes of a Q8_0 block sum to neither, and a run
    // that read block 0 twice, or at a 32-byte stride instead of 34, misses the scale of block 1.
    try std.testing.expectEqual(@as(f32, 496.0), made[0]);
    try std.testing.expectEqual(@as(f32, 992.0), made[1]);
    // One row at a time, out of the same buffer: row 1 alone starts at byte 34.
    @memset(&made, unwritten);
    try matvec(made[0..1], tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 992.0), made[0]);
    assert(untouched(made[1..]));
}

test "the row range comes from the tensor's bytes, not from its declared shape" {
    // `tensor_of` declares one row while the bytes hold three: the count these bounds come from
    // is `data.len / row_bytes`, so the third row is in range here and a bound read from
    // `dimensions[1]` would refuse it.
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [3]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[2]);
}
