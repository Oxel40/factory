//! The matrix-vector product every projection of the model is made of: `out[r]` is the dot of row
//! `first_row + r` of a tensor with the input vector `x`. It is computed the way `ggml_mul_mat`
//! computes it, in two steps: `x` is quantized to the `vec_dot_type` of the tensor's format
//! (`from_float` of that type, `ggml-cpu/convert-floats.cpp` and `ggml-cpu/ggml-cpu.c`), and each
//! row is dotted with that one row by the `ggml_vec_dot_*` port of the same format
//! (`ops/vec_dot_float.zig`, `vec_dot_q8_0.zig`, `vec_dot_k_quants.zig`, `vec_dot_iq.zig`). The
//! input is therefore not the vector the caller handed over but the same quantized row ggml would
//! multiply the weights with, and the arithmetic is that dot's, not an exact dot's.
//!
//! The quantization happens once per call, before the first row, and its row lives in the caller's
//! `input_row`, which `input_row_bytes` prices at the width of the weight row. The op allocates
//! nothing and keeps nothing between calls.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // a tensor: its info plus its own bytes
const tensor_type_module = @import("../gguf/tensor_type.zig");
const quant_float = @import("../quant/float.zig");
const quant_q8_0 = @import("../quant/q8_0.zig");
const q8_k = @import("../quant/q8_k.zig");
const vec_dot_float = @import("vec_dot_float.zig");
const vec_dot_k_quants = @import("vec_dot_k_quants.zig");
const vec_dot_q8_0 = @import("vec_dot_q8_0.zig");
const vec_dot_iq = @import("vec_dot_iq.zig");

const Tensor = gguf_model.Tensor; // the `model_files` pair: a parsed info and the bytes it views

/// The widest an input row is per element: an F32 row, the only `vec_dot_type` as wide as the f32
/// vector it comes from. Units: bytes per element.
const element_bytes_max: u64 = 4;

comptime {
    // The bound is the size table's own widest element, and Q8_K -- the input type of seven of the
    // thirteen formats -- is narrower per element than that.
    assert(element_bytes_max == tensor_type_module.element_bytes_max);
    assert((q8_k_row_bytes(256) catch unreachable) < 256 * element_bytes_max);
}

/// Bytes the quantized copy of one input row takes: the row price of the format `tensor_type`'s dot
/// reads, which is the width every `vec_dot_*` port checks its input against. A row length that
/// format is not a whole number of blocks of, or that the size table refuses, answers
/// `NotBlockAligned` and `TooManyElements` like `row_bytes` does.
pub fn input_row_bytes(tensor_type: tensor_type_module.TensorType, row_elements: u64) !u64 {
    const bytes: u64 = switch (tensor_type) {
        .f32, .f16, .bf16 => try tensor_type_module.row_bytes(tensor_type, row_elements),
        .q8_0, .q2_0, .iq4_nl => try tensor_type_module.row_bytes(.q8_0, row_elements),
        .q4_k, .q5_k, .q6_k, .iq3_s, .iq3_xxs, .iq4_xs, .iq2_s => try q8_k_row_bytes(row_elements),
    };
    assert(bytes >= 1); // a row of elements is never priced at nothing
    assert(bytes <= row_elements * element_bytes_max); // the bound `row_bytes` keeps as well
    return bytes;
}

/// The row price of Q8_K, the input type the K-quant dots read. The size table holds no price for
/// it: the real model stores no Q8_K tensor, so the price is made here from the format's own two
/// constants.
fn q8_k_row_bytes(row_elements: u64) !u64 {
    if (row_elements > tensor_type_module.row_elements_max) return error.TooManyElements;
    if (row_elements % q8_k.block_elements != 0) return error.NotBlockAligned;
    const bytes: u64 = @divExact(row_elements, q8_k.block_elements) * q8_k.block_bytes;
    assert(bytes >= row_elements); // one signed byte per element, plus the scale and the sums
    return bytes;
}

/// The one quantization of `x` that every row of this call is dotted with: `from_float` of the
/// format `tensor_type` dots with. `input_row` is exactly `input_row_bytes` wide and `x` exactly
/// `row_elements` long, which is what the two quantizers below check for themselves -- their size
/// guards are the same two conditions `input_row_bytes` has already answered for, so they cannot
/// fire. A value of `x` that is not finite is their own refusal, and it writes no byte of
/// `input_row`.
fn write_input(tensor_type: tensor_type_module.TensorType, x: []const f32, input_row: []u8) !void {
    switch (tensor_type) {
        .f32 => quant_float.copy_f32(x, input_row), // F32's `from_float` is a copy of the f32 bits
        .f16 => quant_float.quantize_f16(x, input_row),
        .bf16 => quant_float.quantize_bf16(x, input_row),
        .q8_0, .q2_0, .iq4_nl => try quant_q8_0.quantize_q8_0(x, input_row),
        else => try q8_k.quantize_q8_k(x, input_row),
    }
}

/// The dot of this format's rows with the input row above: the `ggml_vec_dot_*` the ggml-cpu traits
/// name for it. One arm per format of `gguf/tensor_type.zig`, so a format added there has to be
/// added here too.
fn dot_of(tensor_type: tensor_type_module.TensorType) vec_dot_k_quants.Dot {
    return switch (tensor_type) {
        .f32 => vec_dot_float.dot_f32,
        .f16 => vec_dot_float.dot_f16,
        .bf16 => vec_dot_float.dot_bf16,
        .q8_0 => vec_dot_q8_0.dot_q8_0,
        .q2_0 => vec_dot_q8_0.dot_q2_0,
        .iq4_nl => vec_dot_iq.dot_iq4_nl_q8_0,
        .q4_k => vec_dot_k_quants.dot_q4_k,
        .q5_k => vec_dot_k_quants.dot_q5_k,
        .q6_k => vec_dot_k_quants.dot_q6_k,
        .iq3_xxs => vec_dot_iq.dot_iq3_xxs_q8_K,
        .iq3_s => vec_dot_iq.dot_iq3_s_q8_K,
        .iq2_s => vec_dot_iq.dot_iq2_s_q8_K,
        .iq4_xs => vec_dot_iq.dot_iq4_xs_q8_K,
    };
}

/// `out[r]` holds the dot of row `first_row + r` (0-based) of `tensor` with `x`, for every `r` in
/// `0..out.len`. One row is `tensor.info.dimensions[0]` elements wide and costs
/// `row_bytes(tensor.info.tensor_type, row_elements)` bytes, so the tensor holds
/// `tensor.data.len / row_stride_bytes` rows. `x` is one row long and `input_row` at least
/// `input_row_bytes(tensor.info.tensor_type, row_elements)` bytes; only that many bytes of it are
/// written, and nothing is allocated. A row length the size table refuses answers as the row itself
/// (`NotBlockAligned`, `TooManyElements`), an empty row as `NotWholeRows`, a wrong `x` length as
/// `VectorLengthMismatch`, a short `input_row` as `ScratchTooSmall`, a run past the tensor's rows
/// as `RowOutOfRange`, and a value of `x` that is not a number as `NonFiniteActivation` -- each
/// before `input_row` or `out` is written to.
pub fn matvec(
    out: []f32,
    tensor: Tensor,
    first_row: u64,
    x: []const f32,
    input_row: []u8,
) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    // A row of no elements prices at zero bytes, and the row count divides by that.
    if (row_elements == 0) return error.NotWholeRows;
    const row_stride_bytes: u64 = try tensor_type_module.row_bytes(
        tensor.info.tensor_type,
        row_elements,
    );
    assert(row_stride_bytes >= 1); // Precondition: the row count and the window divide by this
    if (@as(u64, x.len) != row_elements) return error.VectorLengthMismatch;
    const input_bytes: u64 = try input_row_bytes(tensor.info.tensor_type, row_elements);
    if (input_bytes > @as(u64, input_row.len)) return error.ScratchTooSmall;

    const rows: u64 = @intCast(out.len);
    const data_bytes: u64 = @intCast(tensor.data.len);
    const rows_in_data: u64 = data_bytes / row_stride_bytes; // the tensor's own row count
    if (first_row > rows_in_data) return error.RowOutOfRange; // equal only when `out` is empty
    if (rows > rows_in_data - first_row) return error.RowOutOfRange; // cannot go negative: above
    if (rows == 0) return; // nothing was asked for, so the input row is never quantized

    const input: []const u8 = input_row[0..@intCast(input_bytes)]; // one row of the caller's buffer
    try write_input(tensor.info.tensor_type, x, input_row[0..@intCast(input_bytes)]);
    const dot: vec_dot_k_quants.Dot = dot_of(tensor.info.tensor_type);
    for (out, 0..) |*value, index| {
        const at: u64 = row_stride_bytes * (first_row + @as(u64, index));
        assert(at + row_stride_bytes <= data_bytes); // the whole row this window reads
        value.* = dot(tensor.data[at..][0..@intCast(row_stride_bytes)], input);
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

/// Test helper: whether every byte of `bytes` still holds `unwritten_byte`.
fn untouched_bytes(bytes: []const u8) bool {
    assert(bytes.len > 0); // Precondition: an empty slice says nothing about the write.
    for (bytes) |byte| {
        if (byte != unwritten_byte) return false;
    }
    return true;
}

/// What no output of any fixture below can produce: a quiet NaN marks a slot never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The byte that says no input row was ever written to that slot.
const unwritten_byte: u8 = 0xFF;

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

/// Test fixture: the one row `[0x3f80_0001, -1.0]`, dotted below with two 1e7 values. Taken in f32
/// each product is exact -- 10000001.0 and -10000000.0, and 10000001 is under 2²⁴ -- so the pair
/// sums to 1.0; taken in f64 the first product is 10000000.125 and the pair sums to 0x3f98_9680.
const product_values = [_]f32{ @bitCast(@as(u32, 0x3f80_0001)), -1.0 };
const products: [8]u8 = blk: {
    var bytes: [8]u8 = undefined;
    for (product_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: two whole Q8_0 blocks, 34 bytes each - an f16 scale, 0x3c00 (1.0) and 0x4000
/// (2.0), and 32 signed values 0 through 31, so block `r`'s quants sum to 496.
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
    var row: [32]u8 = @splat(unwritten_byte);
    var made: [1]f32 = .{unwritten};

    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    // Row 1 is scaled by 2 and row 2 by 3: a run at the wrong stride lands elsewhere.
    try matvec(&made, tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 72.0), made[0]);
    try matvec(&made, tensor, 2, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[0]);
    // The input row of an F32 tensor is the vector itself: eight f32 values, little-endian.
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), std.mem.readInt(u32, row[0..4], .little));
}

test "a run of rows reaches the end of the tensor exactly" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [32]u8 = @splat(unwritten_byte);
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
    var row: [32]u8 = @splat(unwritten_byte);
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
    var row: [32]u8 = @splat(unwritten_byte);
    var none: [0]f32 = .{};
    try matvec(&none, tensor, 3, &ones, &row);
    try std.testing.expectError(error.RowOutOfRange, matvec(&none, tensor, 4, &ones, &row));
    assert(untouched_bytes(&row)); // no row was asked for, so the input was never quantized
}

test "`x` one element short and one element long are both refused" {
    const tensor = tensor_of(.f32, 8, &counted);
    var row: [32]u8 = @splat(unwritten_byte);
    var made: [1]f32 = .{unwritten};
    // Seven and nine sit on either side of the length comparison. Weaken it to `<` and the long
    // vector reaches `write_input` with lengths 8 and 9 and panics on the spot.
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
    assert(untouched_bytes(&row));
}

test "an `input_row` one byte short of the quantized row is refused, and the price is enough" {
    const tensor = tensor_of(.q8_0, 32, &quantized);
    const ones: [32]f32 = @splat(1.25);
    var made: [1]f32 = .{unwritten};
    // The input row of a Q8_0 tensor is 34 bytes, the row price of one Q8_0 block, and the weight
    // row of this tensor is the same 34.
    const price: u64 = input_row_bytes(.q8_0, 32) catch unreachable;
    assert(price == 34);
    var short: [33]u8 = @splat(unwritten_byte);
    try std.testing.expectError(
        error.ScratchTooSmall,
        matvec(&made, tensor, 0, &ones, &short),
    );
    assert(untouched_bytes(&short)); // the refusal wrote no part of the buffer it was given
    // One Q8_K row is 292 bytes, wider than the 144-byte weight row of a Q4_K tensor of the same
    // width: a scratch priced by the weight row is a byte-short scratch here.
    const k_price: u64 = input_row_bytes(.q4_k, 256) catch unreachable;
    const k_bytes: u64 = tensor_type_module.row_bytes(.q4_k, 256) catch unreachable;
    assert(k_price == 292 and k_price > k_bytes);
    // 35 given, 34 used: the byte past the row keeps what it was handed.
    var wide: [35]u8 = @splat(unwritten_byte);
    try matvec(&made, tensor, 0, &ones, wide[0..price]);
    try std.testing.expectEqual(@as(u8, unwritten_byte), wide[price]);
}

test "the buffer guards run before the range guard, and the row price before both" {
    const tensor = tensor_of(.f32, 8, &counted);
    const short_x: [7]f32 = @splat(1.0);
    var empty: [0]u8 = .{};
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
    var big: [1024]u8 = @splat(unwritten_byte);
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
    const none_scratch: [0]u8 = .{};
    // No `x` of that length exists here, so the refusal must precede the two buffer guards.
    try std.testing.expectError(
        error.TooManyElements,
        matvec(&made, tensor, 0, &none_x, &none_scratch),
    );
    assert(untouched(&made));
}

test "the F32 dot takes each product in f32 and keeps the running total in f64" {
    // An f32 total absorbs the eight ones into 1e8 and ends at 0.0; the f64 total rounds once,
    // to 8.0 (0x41000000).
    const cancelling_tensor = tensor_of(.f32, 10, &cancelling);
    const ones: [10]f32 = @splat(1.0);
    var row: [40]u8 = @splat(unwritten_byte);
    var made: [1]f32 = .{unwritten};
    try matvec(&made, cancelling_tensor, 0, &ones, &row);
    assert(@as(u32, @bitCast(made[0])) == 0x4100_0000); // 8.0, and an f32 total answers 0.0
    // An f32 product here is 1e7 + 1 exactly, so the pair sums to 1.0; an f64 product, 0x3f98_9680.
    const products_tensor = tensor_of(.f32, 2, &products);
    const wide: [2]f32 = .{ 1e7, 1e7 };
    var two: [8]u8 = @splat(unwritten_byte);
    @memset(&two, unwritten_byte);
    try matvec(&made, products_tensor, 0, &wide, &two);
    assert(@as(u32, @bitCast(made[0])) == 0x3f80_0000); // 1.0, the f32 product's sum
}

test "the input is quantized: a Q8_0 row is dotted with Q8_0 quants, not with `x` itself" {
    const tensor = tensor_of(.q8_0, 32, &quantized);
    const wide: [32]f32 = @splat(128.0);
    var row: [34]u8 = @splat(unwritten_byte);
    var made: [2]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &wide, &row);
    // `x` becomes one Q8_0 block whose f16 scale is 1.0078125 -- the f16 of 128/127, which is not
    // 128/127 -- and 127 in every quant. Each block's integer sum is 496 * 127 = 62992, scaled by
    // the two block scales: 63484.125, and twice that for the row whose scale is 2.0. The dot of
    // the row with `x` itself would be 63488.0 and 126976.0, and a run at the 32-byte quant stride
    // instead of the block's 34 misses block 1's scale.
    try std.testing.expectEqual(@as(f32, 63484.125), made[0]);
    try std.testing.expectEqual(@as(f32, 126968.25), made[1]);
    try std.testing.expectEqual(@as(u16, 0x3c08), std.mem.readInt(u16, row[0..2], .little));
    @memset(&made, unwritten);
    try matvec(made[0..1], tensor, 1, &wide, &row);
    try std.testing.expectEqual(@as(f32, 126968.25), made[0]);
    assert(untouched(made[1..]));
}

test "the row range comes from the tensor's bytes, not from its declared shape" {
    // `tensor_of` declares one row while the bytes hold three: the bound comes from the bytes.
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [32]u8 = @splat(unwritten_byte);
    var made: [3]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[2]);
}

test "the input row is priced by the format the dot reads, not by the weight row" {
    // The three float formats dot with themselves; Q2_0 and IQ4_NL with Q8_0; the seven
    // 256-element formats with Q8_K. Every width is a literal, so a format moved between two arms
    // of the switch is a different number here.
    const Case = struct { kind: tensor_type_module.TensorType, elements: u64, bytes: u64 };
    const cases = [_]Case{
        .{ .kind = .f32, .elements = 256, .bytes = 1024 },
        .{ .kind = .f16, .elements = 256, .bytes = 512 },
        .{ .kind = .bf16, .elements = 256, .bytes = 512 },
        .{ .kind = .q8_0, .elements = 256, .bytes = 272 },
        .{ .kind = .q2_0, .elements = 256, .bytes = 272 },
        .{ .kind = .iq4_nl, .elements = 256, .bytes = 272 },
        .{ .kind = .q4_k, .elements = 256, .bytes = 292 },
        .{ .kind = .q5_k, .elements = 256, .bytes = 292 },
        .{ .kind = .q6_k, .elements = 256, .bytes = 292 },
        .{ .kind = .iq3_xxs, .elements = 256, .bytes = 292 },
        .{ .kind = .iq3_s, .elements = 256, .bytes = 292 },
        .{ .kind = .iq2_s, .elements = 256, .bytes = 292 },
        .{ .kind = .iq4_xs, .elements = 256, .bytes = 292 },
    };
    comptime {
        assert(cases.len == 13); // one row per format of the size table
    }
    for (cases) |case| {
        try std.testing.expectEqual(case.bytes, try input_row_bytes(case.kind, case.elements));
    }
    // A Q8_K row is not a whole number of Q8_K blocks: the K arm's own refusal, the one the weight
    // row of a Q4_K tensor of that width would also answer.
    try std.testing.expectError(error.NotBlockAligned, input_row_bytes(.q4_k, 255));
    try std.testing.expectError(error.NotBlockAligned, input_row_bytes(.q8_0, 31));
    // And a width the size table refuses is refused here too, not only for the weight row.
    try std.testing.expectError(
        error.TooManyElements,
        input_row_bytes(.q6_k, tensor_type_module.row_elements_max + 256),
    );
    try std.testing.expectError(
        error.TooManyElements,
        input_row_bytes(.f32, tensor_type_module.row_elements_max + 1),
    );
    // At the limit exactly the Q8_K price is made, not refused: 2^45 elements are 2^37 blocks of
    // 292 bytes.
    try std.testing.expectEqual(
        @as(u64, 40_132_174_413_824),
        try input_row_bytes(.q4_k, tensor_type_module.row_elements_max),
    );
    // Past the limit and unaligned at once, the limit answers before the alignment guard.
    try std.testing.expectError(
        error.TooManyElements,
        input_row_bytes(.q4_k, tensor_type_module.row_elements_max + 1),
    );
}

test "a NaN in the vector of a Q8_0-arm tensor is refused as NonFiniteActivation" {
    const tensor = tensor_of(.q8_0, 32, &quantized);
    var x: [32]f32 = @splat(1.0);
    x[5] = std.math.nan(f32);
    const price: u64 = input_row_bytes(.q8_0, 32) catch unreachable;
    var row: [40]u8 = @splat(unwritten_byte);
    var made: [1]f32 = .{unwritten};
    try std.testing.expectError(
        error.NonFiniteActivation,
        matvec(&made, tensor, 0, &x, row[0..@intCast(price)]),
    );
    assert(untouched(&made));
    assert(untouched_bytes(&row)); // the quantizer that refused wrote no byte of the input row
}

test "an infinity in the vector of a Q8_K-arm tensor is refused as NonFiniteActivation" {
    // The K-quant arms quantize the vector to Q8_K, so this is the other entry point's refusal.
    var k_rows: [288]u8 = @splat(0x11); // two Q4_K rows of 256 elements, never read
    const tensor = tensor_of(.q4_k, 256, &k_rows);
    var x: [256]f32 = @splat(1.0);
    x[200] = std.math.inf(f32);
    const price: u64 = input_row_bytes(.q4_k, 256) catch unreachable;
    var row: [300]u8 = @splat(unwritten_byte);
    var made: [1]f32 = .{unwritten};
    try std.testing.expectError(
        error.NonFiniteActivation,
        matvec(&made, tensor, 0, &x, row[0..@intCast(price)]),
    );
    assert(untouched(&made));
    assert(untouched_bytes(&row));
}
