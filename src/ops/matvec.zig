//! The reference matvec: `out[r]` is the dot of row `first_row + r` of a quantized tensor with
//! `x`. This is the plain form the fast kernels are measured against, so it is written for
//! exact agreement with one arithmetic and not for speed: each row is dequantized with
//! `quant/dequantize.zig`'s `dequantize_rows` into the caller's one-row scratch buffer, dotted
//! in `f64` in index order, rounded to f32 once: `exact_dots` of tests/golden/gen/ops_common.h.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // a tensor: its info plus its own bytes
const tensor_type_module = @import("../gguf/tensor_type.zig");
const dequantize_module = @import("../quant/dequantize.zig");

const Tensor = gguf_model.Tensor; // the `model_files` pair: a parsed info and the bytes it views

/// `out[r]` holds the dot of row `first_row + r` (0-based) of `tensor` with `x`, for every `r`
/// in `0..out.len`. One row is `tensor.info.dimensions[0]` elements wide and costs
/// `row_bytes(tensor.info.tensor_type, row_elements)` bytes, so the tensor holds
/// `tensor.data.len / row_stride_bytes` rows. `x` is one row long and `scratch` at least one
/// row long, only `scratch[0..row_elements]` is touched, and nothing is allocated. A row length
/// the size table refuses answers as the row itself (`NotBlockAligned`, `TooManyElements`), an
/// empty row as `NotWholeRows`, a wrong `x` length as `VectorLengthMismatch`, a short `scratch`
/// as `ScratchTooSmall`, and a run past the tensor's rows as `RowOutOfRange` -- each before the
/// first row is dequantized, so a refusal leaves `out` and `scratch` as it found them.
pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, scratch: []f32) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    // A row of no elements prices at zero bytes, and the row count divides by that.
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

/// Test helper: whether every slot of `values` still holds `unwritten`, so the refusal that came
/// before this wrote none of them. A NaN never equals itself, so the bits are compared.
fn untouched(values: []const f32) bool {
    assert(values.len > 0); // Precondition: an empty slice says nothing about the write.
    for (values) |value| {
        if (@as(u32, @bitCast(value)) != 0xFFFF_FFFF) return false;
    }
    return true;
}

/// What no row of any fixture below can produce: a quiet NaN in a slot says it was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test fixture: three rows of eight f32 values, row `r` holding `(r + 1) * 1, ..., (r + 1) * 8`,
/// so its dot with a vector of eight ones is `(r + 1) * 36`.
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

/// Test fixture: ten f32 values that add to 8 only when the running total is wider than f32:
/// 1e8 has an ulp of 8 there, so an f32 total absorbs the eight ones and ends at 0.0.
const cancelling_values = [_]f32{ 1e8, 1, 1, 1, 1, 1, 1, 1, 1, -1e8 };
const cancelling: [40]u8 = blk: {
    var bytes: [40]u8 = undefined;
    for (cancelling_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: the one row `[0x3f80_0001, -1.0]`, dotted below with two 1e7 values. Each
/// product needs 24 mantissa bits times 24: taken in f32 the pair sums to 1.0, in f64 to
/// 0x3f98_9680.
const product_values = [_]f32{ @bitCast(@as(u32, 0x3f80_0001)), -1.0 };
const products: [8]u8 = blk: {
    var bytes: [8]u8 = undefined;
    for (product_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: two whole Q8_0 blocks, 34 bytes each - an f16 scale, 0x3c00 (1.0) and 0x4000
/// (2.0), and 32 signed values 0 through 31, so block `r`'s dot with 32 ones is `(r + 1) * 496`.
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
/// `bytes`, built here so a row length of any shape can be named.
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
    // The fixtures against the size table the op prices rows with, and their byte order.
    assert(counted.len == 3 * (tensor_type_module.row_bytes(.f32, 8) catch unreachable));
    assert(quantized.len == 2 * (tensor_type_module.row_bytes(.q8_0, 32) catch unreachable));
    assert(tensor_type_module.block_bytes(.q8_0) == 34);
    assert(tensor_type_module.block_elements(.q8_0) == 32);
    assert(cancelling.len == 10 * 4); // ten f32 values, four bytes each
    assert(products.len == 2 * 4); // and here two
    assert(std.mem.readInt(u32, counted[0..4], .little) == 0x3f80_0000);
    assert(std.mem.readInt(u16, quantized[0..2], .little) == 0x3c00);
    assert(std.mem.readInt(u16, quantized[34..36], .little) == 0x4000);
}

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
    // Row 1 is scaled by 2 and row 2 by 3: a run at the wrong stride lands elsewhere.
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
    // Rows 1 and 2: `first_row + out.len` is exactly the tensor's three rows.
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
    // Rows 1 and 2 fit and row 3 does not: a bound taken from `first_row` alone would write two.
    var three: [3]f32 = @splat(unwritten);
    try std.testing.expectError(error.RowOutOfRange, matvec(&three, tensor, 1, &ones, &row));
    assert(untouched(&three));
}

test "an empty run is legal at the row limit and refused one past it" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = @splat(unwritten);
    var none: [0]f32 = .{};
    try matvec(&none, tensor, 3, &ones, &row);
    try std.testing.expectError(error.RowOutOfRange, matvec(&none, tensor, 4, &ones, &row));
    assert(untouched(&row)); // no row was asked for, so no row of the scratch was written
}

test "`x` one element short and one element long are both refused" {
    const tensor = tensor_of(.f32, 8, &counted);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    // Seven and nine sit on either side of the length comparison. Weaken it to `<` and the long
    // vector reaches `for (one_row, x)` with lengths 8 and 9 and panics on the spot.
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
    // Nine slots given, a row of eight used: the ninth keeps what it was handed.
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
    // 255 is no whole number of `q8_0`'s 32-element blocks: the row's own refusal.
    const broken = tensor_of(.q8_0, 255, &quantized);
    const wide: [255]f32 = @splat(1.0);
    var big: [255]f32 = @splat(unwritten);
    try std.testing.expectError(error.NotBlockAligned, matvec(&made, broken, 0, &wide, &empty));
    try std.testing.expectError(error.NotBlockAligned, matvec(&made, broken, 9, &wide, &big));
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
    // No `x` of that length exists here, so the refusal must precede the two buffer guards.
    try std.testing.expectError(
        error.TooManyElements,
        matvec(&made, tensor, 0, &none_x, &none_scratch),
    );
    assert(untouched(&made));
}

test "the dot is summed in f64 and its products are taken in f64" {
    // An f32 total absorbs the eight ones into 1e8 and ends at 0.0; the f64 total rounds once,
    // to 8.0 (0x41000000).
    const cancelling_tensor = tensor_of(.f32, 10, &cancelling);
    const ones: [10]f32 = @splat(1.0);
    var row: [10]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    try matvec(&made, cancelling_tensor, 0, &ones, &row);
    assert(@as(u32, @bitCast(made[0])) == 0x4100_0000); // 8.0, and an f32 total answers 0.0
    // An f32 product here is 1e7 + 1 exactly, so the pair sums to 1.0; in f64, 0x3f98_9680.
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
    // A run at a 32-byte stride instead of the block's 34 misses the scale of block 1.
    try std.testing.expectEqual(@as(f32, 496.0), made[0]);
    try std.testing.expectEqual(@as(f32, 992.0), made[1]);
    @memset(&made, unwritten);
    try matvec(made[0..1], tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 992.0), made[0]);
    assert(untouched(made[1..]));
}

test "the row range comes from the tensor's bytes, not from its declared shape" {
    // `tensor_of` declares one row while the bytes hold three: the bound comes from the bytes.
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [3]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[2]);
}
