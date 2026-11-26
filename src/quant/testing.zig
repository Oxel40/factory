//! The GGUF fixture that every test of the row entry point builds its tensors on: one whole small
//! shard written by `gguf/builder.zig`, the byte map of its two tensors, the helpers that write it
//! and read it back, and the tests themselves. Tests are its only callers, as `gguf/builder.zig`'s
//! are: nothing in the runtime imports this file, and the runtime reaches the same entry point
//! through `quant/dequantize.zig`. Every tensor these tests hand to `dequantize_rows` is read back
//! out of a whole GGUF built here and parsed by `gguf/file.zig`, the way `gguf/model_files.zig`'s
//! tests build theirs, and then looked up by name through that file's `find_tensor`, so what
//! arrives has the shape the model's own tensor lookup hands out. The fixture is two tensors of two
//! formats — a `q8_0` one and an `f32` one — with padding between them, because that padding is
//! exactly what a row stride must not read. Units: bytes.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // the shard lookup these tests read with
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the writer these tests use
const gguf_file = @import("../gguf/file.zig"); // test-only: the reader they read back with
const tensor_type_module = @import("../gguf/tensor_type.zig");
const dequantize_module = @import("dequantize.zig"); // the entry point these tests call

const Tensor = gguf_model.Tensor; // the `model_files` pair of one tensor: info plus its bytes
const dequantize_rows = dequantize_module.dequantize_rows;

const attn_name: []const u8 = "attn.weight"; // 11 bytes
const norm_name: []const u8 = "norm.weight"; // 11 bytes too, so both infos cost the same
const attn_dims = [_]u64{ 64, 3 }; // .q8_0: 64 elements a row, 3 rows
const norm_dims = [_]u64{ 128, 2 }; // .f32: 128 elements a row, 2 rows

const alignment: u64 = gguf_file.alignment_default; // 32, the alignment this file writes
const attn_row_bytes: u64 = 68; // two Q8_0 blocks of 34 bytes
const attn_rows: u64 = 3; // rows of attn.weight; its last row index is one under this
const attn_bytes: u64 = attn_rows * attn_row_bytes; // 204
const norm_offset: u64 = 224; // the next multiple of `alignment` past 204
const norm_row_bytes: u64 = 512; // 128 F32 elements, four bytes each
const norm_rows: u64 = 2; // rows of norm.weight; its last row index is one under this
const norm_bytes: u64 = norm_rows * norm_row_bytes; // 1024
const padding_bytes: u64 = norm_offset - attn_bytes; // 20, between the tensors, in neither
const padding_fill: u8 = 0xEE; // what fills that gap and nothing else in the data section
const fixture_data_bytes: u64 = attn_bytes + padding_bytes + norm_bytes; // 1248
const attn_info_bytes: u64 = 51; // 8 + 11 of name + 4 + 2 * 8 of dims + 4 + 8
const fixture_infos_bytes: u64 = 24 + 2 * attn_info_bytes; // header and two infos, no entry
const fixture_pad_bytes: u64 = alignment - fixture_infos_bytes % alignment; // 2 to reach the pad
const fixture_data_start: u64 = fixture_infos_bytes + fixture_pad_bytes; // 128
const fixture_file_bytes: u64 = fixture_data_start + fixture_data_bytes; // 1376

comptime {
    // The fixture's byte map, each number against a source other than the one that defines it:
    // the two row prices come from `gguf/tensor_type.zig`'s table, the data start from the
    // rounding rule `data_start` applies, and the file length from the two sections it holds.
    assert(attn_row_bytes == 2 * @as(u64, tensor_type_module.block_bytes(.q8_0)));
    assert(norm_row_bytes == 128 * @as(u64, tensor_type_module.block_bytes(.f32)));
    assert(attn_bytes == 204); // 3 rows of 68 bytes
    assert(norm_bytes == 1024); // 2 rows of 512 bytes
    assert(padding_bytes == 20); // padding belongs to no tensor, so it is counted on its own
    assert(norm_offset + norm_bytes == fixture_data_bytes); // the two tensors tile the section
    assert(attn_bytes < norm_offset); // ... without overlapping each other
    assert(fixture_data_bytes == 1248);
    assert(attn_name.len == 11); // the two names are the same length on purpose,
    assert(norm_name.len == 11); // so one info's 51 bytes is the other's too
    assert(fixture_infos_bytes == 126); // 24-byte header plus two infos, no metadata entry
    assert(fixture_data_start == 128); // the nearest multiple of 32 at or after 126
    assert(fixture_file_bytes == 1376);
}

/// Test helper: the fixture's data section into `target` — `attn.weight`'s 204 Q8_0 bytes, the 20
/// padding bytes, then `norm.weight`'s 1024 F32 bytes. Element `i` of row `r` of `attn.weight` is
/// `(r + 1) * (i % 32)`: each of the row's two blocks holds the signed quants 0 through 31, and
/// the f16 scale of row `r` is `r + 1`, so no two rows agree and a stride of 64 bytes instead of
/// 68 reads the wrong bytes. Element `v` of `norm.weight` is the f32 value `v`, written
/// little-endian, so its 256 elements are 0 through 255 and its last byte is not zero.
fn write_fixture_data(target: []u8) void {
    assert(@as(u64, target.len) == fixture_data_bytes); // Precondition: the whole data section.
    for (0..attn_rows) |row| {
        for (0..2) |block| { // two 34-byte Q8_0 blocks in one 64-element row
            const start: u64 = row * attn_row_bytes + block * 34;
            const scale: f16 = @floatFromInt(row + 1); // 1.0, 2.0 and 3.0 for rows 0, 1 and 2
            const scale_bits: u16 = @bitCast(scale);
            std.mem.writeInt(u16, target[start..][0..2], scale_bits, .little);
            for (0..32) |quant| target[start + 2 + quant] = @intCast(quant);
        }
    }
    @memset(target[attn_bytes..norm_offset], padding_fill);
    for (0..norm_bytes / 4) |element| { // one f32 per element: the value `element` itself
        const value: f32 = @floatFromInt(element);
        const at: u64 = norm_offset + element * 4;
        const bits: u32 = @bitCast(value);
        std.mem.writeInt(u32, target[at..][0..4], bits, .little);
    }
    // Bytes read back off what was just written, at positions derived from the row map rather than
    // typed in. 0x42 is the top byte of the f16 3.0 that scales attn's third row's second block,
    // so an attn row written at the wrong offset moves it. 0x3F is the top byte of the f32 of 1.0
    // — norm's element 1 — and 0x43 that of 255.0, its last element, so a norm section written at
    // the wrong offset moves those. The padding byte is 0xEE, not zero, so a data section that
    // left its gap empty fails the last one.
    assert(target[2 * attn_row_bytes + 34 + 1] == 0x42);
    assert(target[norm_offset + 7] == 0x3F);
    assert(target[norm_offset + norm_bytes - 1] == 0x43);
    // The gap is filled, with a byte that appears nowhere else in the data section.
    assert(target[attn_bytes] == padding_fill);
}

/// Test helper: the fixture GGUF into `buffer`: the header, no metadata entry, the two tensor
/// infos, padding to `gguf_file.alignment_default`, then `data`. `attn.weight` starts at the
/// data section's offset 0 and `norm.weight` at `norm_offset`, so the 20 padding bytes sit inside
/// the data section where a row stride that overshoots a tensor would read them.
fn build_fixture_file(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    assert(@as(u64, data.len) == fixture_data_bytes); // Precondition: the whole data section.
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 2, 0);
    try builder.add_tensor(attn_name, &attn_dims, .q8_0, 0);
    try builder.add_tensor(norm_name, &norm_dims, .f32, norm_offset);
    assert(builder.position == fixture_infos_bytes); // Paired: header and two infos, no entry
    return builder.finish(gguf_file.alignment_default, data);
}

/// The fixture's two tensors as the model's lookup hands them out, plus the parsed `File` whose
/// arrays the caller has to release.
const Fixture = struct {
    file: gguf_file.File,
    attn: Tensor,
    norm: Tensor,
};

/// Test helper: the fixture bytes `bytes`, parsed by `gguf/file.zig` and looked up by name through
/// `gguf/model_files.zig`'s `find_tensor` — one `ModelFiles` holding one parsed shard, the shape a
/// model of one file has. Every tensor the tests below hand to `dequantize_rows` therefore arrives
/// the way a model tensor does: a copied info, and a `data` view that excludes the padding on both
/// sides of it. The caller keeps `bytes` alive and releases the two arrays `parse` allocated.
fn parse_fixture(bytes: []const u8, allocator: std.mem.Allocator) !Fixture {
    const file: gguf_file.File = try gguf_file.parse(allocator, bytes);
    var model: gguf_model.ModelFiles = .{}; // one shard in slot 0; the rest stay empty files
    model.files[0] = file;
    model.shard_count = 1;
    const attn: ?Tensor = gguf_model.find_tensor(&model, attn_name);
    const norm: ?Tensor = gguf_model.find_tensor(&model, norm_name);
    // Precondition: the fixture wrote both names it asks for here.
    assert(attn != null and norm != null);
    return .{ .file = file, .attn = attn.?, .norm = norm.? };
}

/// The bit pattern no value of this fixture can produce: every value its bytes quantize is a small
/// integer, so a slot still holding this one was never written. A NaN never equals itself, so the
/// helper below compares bit patterns rather than values.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: every slot of `values` still holds `unwritten`, so the refusal that preceded this
/// wrote none of them — a partial write shows up here.
fn expect_untouched(values: []const f32) !void {
    assert(values.len > 0); // Precondition: an empty slice says nothing about the write.
    for (values) |value| {
        const bits: u32 = @bitCast(value);
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), bits);
    }
}

/// Test helper: `values` holds whole rows of `attn.weight` from row `first_row` up, where element
/// `i` of row `r` is `(r + 1) * (i % 32)`. A row read from the wrong bytes, or a run of rows read
/// with a stride of 64 bytes instead of 68, disagrees with this.
fn expect_attn_rows(values: []const f32, first_row: u64) !void {
    assert(values.len % attn_dims[0] == 0); // Precondition: whole rows of 64 elements.
    for (values, 0..) |value, index| {
        const expected: f32 = @floatFromInt((first_row + index / attn_dims[0] + 1) * (index % 32));
        try std.testing.expectEqual(expected, value);
    }
}

/// Test helper: `values` holds whole rows of `norm.weight` from row `first_row` up, whose element
/// `v` is the value `v` — an f32 written straight out of the file, so these comparisons are exact.
fn expect_norm_rows(values: []const f32, first_row: u64) !void {
    assert(values.len % norm_dims[0] == 0); // Precondition: whole rows of 128 elements.
    for (values, 0..) |value, index| {
        const expected: f32 = @floatFromInt(first_row * norm_dims[0] + index);
        try std.testing.expectEqual(expected, value);
    }
}

test "the first row, the middle row and the last row of a Q8_0 tensor come from their own bytes" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // The fixture's own shape, measured off the parsed file rather than assumed from the writer:
    // each tensor got the bytes and the offset the byte map above says it has, and `data` stops at
    // the tensor's last byte rather than running on into the padding after it.
    try std.testing.expectEqual(@as(u64, attn_bytes), @as(u64, fixture.attn.data.len));
    try std.testing.expectEqual(@as(u64, 0), fixture.attn.info.offset);
    try std.testing.expectEqual(norm_offset, fixture.norm.info.offset);
    try std.testing.expectEqual(@as(u64, norm_bytes), @as(u64, fixture.norm.data.len));
    try std.testing.expectEqual(fixture_data_start, fixture.file.data_start);
    try std.testing.expectEqual(@as(u64, fixture_file_bytes), @as(u64, fixture.file.bytes.len));

    // The 20 bytes between the two tensors are covered by no tensor's rows, and their fill byte is
    // this fixture's own marker. It is spelled here as a literal, at both ends of the gap, and not
    // as the constant the writer fills with: its own assert on that byte reads the constant, so a
    // literal is the second source for the value, and the only one that says it is still 0xEE.
    const gap_first: u8 = fixture.file.bytes[fixture_data_start + attn_bytes]; // file byte 332
    const gap_last: u8 = fixture.file.bytes[fixture_data_start + norm_offset - 1]; // file byte 351
    try std.testing.expectEqual(@as(u8, 0xEE), gap_first);
    try std.testing.expectEqual(@as(u8, 0xEE), gap_last);

    var row: [64]f32 = undefined; // one row of attn.weight: 68 of its 204 bytes
    for (0..attn_rows) |index| { // rows 0, 1 and 2: row 2 ends at byte 203, the tensor's last
        try dequantize_rows(fixture.attn, index, &row);
        try expect_attn_rows(&row, index);
    }
    // Row 2's element 31 is the first block's last quant, 31, at that row's scale of 3.0, and its
    // element 32 is the second block's first quant, 0. The two 32-element blocks of a Q8_0 row
    // meet exactly there, so a row decoded as one 64-element block, or whose second block were
    // read at the wrong byte offset, gets one of these two slots wrong.
    try std.testing.expectEqual(@as(f32, 93), row[31]);
    try std.testing.expectEqual(@as(f32, 0), row[32]);

    var norm_row: [128]f32 = undefined; // one row of norm.weight: 512 of its 1024 bytes
    try dequantize_rows(fixture.norm, 0, &norm_row);
    try expect_norm_rows(&norm_row, 0);
    try std.testing.expectEqual(@as(f32, 127), norm_row[127]); // the row's last element, at 512
}

test "several rows at once come back contiguous, in the tensor's own order" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // Two rows of the 68-byte format in one 128-element `out`: 136 bytes read, and the two rows
    // meet between out[63] and out[64]. A stride of 64 bytes would start the second row four bytes
    // early — inside the first row's second block — and neither of these two values would hold.
    var pair: [128]f32 = undefined;
    try dequantize_rows(fixture.attn, 0, &pair);
    try std.testing.expectEqual(@as(f32, 31), pair[63]); // row 0's last value: 1 * 31
    try std.testing.expectEqual(@as(f32, 0), pair[64]); // row 1's first: 2 * 0
    try expect_attn_rows(&pair, 0);

    // The whole three-row tensor at once, and the same run of two rows starting at row 1 instead
    // of 0: it ends at byte 203, the tensor's last byte, so it fits exactly.
    var whole: [192]f32 = undefined;
    try dequantize_rows(fixture.attn, 0, &whole);
    try expect_attn_rows(&whole, 0);
    var tail: [128]f32 = undefined;
    try dequantize_rows(fixture.attn, 1, &tail);
    try expect_attn_rows(&tail, 1);

    // The 512-byte f32 row stride the same way: out[127] is row 0's last element and out[128] row
    // 1's first, whose value is 128 and not 127 — the one place where the two rows are one apart.
    var norm_pair: [256]f32 = undefined;
    try dequantize_rows(fixture.norm, 0, &norm_pair);
    try std.testing.expectEqual(@as(f32, 127), norm_pair[127]);
    try std.testing.expectEqual(@as(f32, 128), norm_pair[128]);
    try expect_norm_rows(&norm_pair, 0);

    // The last row of the f32 tensor alone, and an empty `out`, which is a run of no rows at all
    // and so reads nothing and asks for nothing.
    var norm_last: [128]f32 = undefined;
    try dequantize_rows(fixture.norm, 1, &norm_last);
    try expect_norm_rows(&norm_last, 1);
    var none: [0]f32 = .{};
    try dequantize_rows(fixture.attn, 1, &none);
}

test "rows past the tensor's last row are refused, and leave out untouched" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // Both sides of the first range guard, in both formats: 204 / 68 = 3 rows of attn.weight, so
    // row 2 is a row and row 3 is not one; 1024 / 512 = 2 rows of norm.weight, so row 1 is and row
    // 2 is not.
    var row: [64]f32 = undefined;
    try dequantize_rows(fixture.attn, 2, &row);
    try expect_attn_rows(&row, 2);
    @memset(&row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 3, &row));
    try expect_untouched(&row);

    var norm_row: [128]f32 = undefined;
    try dequantize_rows(fixture.norm, 1, &norm_row);
    try expect_norm_rows(&norm_row, 1);
    @memset(&norm_row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.norm, 2, &norm_row));
    try expect_untouched(&norm_row);

    // Both sides of the run guard: two rows from row 1 fit (136 bytes, ending at the tensor's last
    // byte), three rows from row 1 do not, three rows from row 0 are the whole tensor and fit, and
    // four rows from row 0 are one row more than the tensor has.
    var two: [128]f32 = undefined;
    try dequantize_rows(fixture.attn, 1, &two);
    try expect_attn_rows(&two, 1);
    var three: [192]f32 = undefined;
    try dequantize_rows(fixture.attn, 0, &three);
    try expect_attn_rows(&three, 0);
    @memset(&three, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 1, &three));
    try expect_untouched(&three);
    var four: [256]f32 = undefined;
    @memset(&four, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 0, &four));
    try expect_untouched(&four);
    var norm_three: [384]f32 = undefined; // three rows asked of a two-row f32 tensor
    @memset(&norm_three, unwritten);
    try std.testing.expectError(
        error.RowOutOfRange,
        dequantize_rows(fixture.norm, 0, &norm_three),
    );
    try expect_untouched(&norm_three);

    // A row index so far past the tensor that a byte offset worked out before the comparison would
    // overflow: 2^32 rows of 68 bytes is 292 gigabytes, far past a 204-byte tensor, and 2^40 rows
    // of it is 75 terabytes. `maxInt(u64)` names the case a multiply before the guard dies on:
    // Zig's `*` traps on overflow ("integer overflow") instead of wrapping, and the guard divides
    // first, so that product is never formed. Both formats, and `out` untouched in every case.
    for ([_]u64{ 1 << 32, 1 << 40, std.math.maxInt(u64) }) |far| {
        @memset(&row, unwritten);
        try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, far, &row));
        try expect_untouched(&row);
        @memset(&norm_row, unwritten);
        try std.testing.expectError(
            error.RowOutOfRange,
            dequantize_rows(fixture.norm, far, &norm_row),
        );
        try expect_untouched(&norm_row);
    }

    // An empty `out` is a run of no rows: legal up to and including the index one past the last
    // row, which names the end of the tensor, and refused one further.
    var none: [0]f32 = .{};
    try dequantize_rows(fixture.attn, 2, &none);
    try dequantize_rows(fixture.attn, 3, &none); // 204 / 68 = 3, the tensor's end, no bytes read
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 4, &none));
    try dequantize_rows(fixture.norm, 2, &none); // 1024 / 512 = 2 for the f32 tensor
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.norm, 3, &none));
}

test "an out that is not a whole number of rows is refused before the range is read" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // One element under a 64-element row, one over it, and the shortest non-row request there is.
    var values: [65]f32 = undefined;
    @memset(&values, unwritten);
    for ([_]u64{ 63, 65, 1 }) |count| {
        try std.testing.expectError(
            error.NotWholeRows,
            dequantize_rows(fixture.attn, 0, values[0..count]),
        );
    }
    // The same on both sides of the f32 tensor's 128-element row: a whole-rows guard written as
    // `out_elements < row_elements` would take 127 and refuse nothing at all here.
    var norm_values: [129]f32 = undefined;
    @memset(&norm_values, unwritten);
    for ([_]u64{ 127, 129 }) |count| {
        try std.testing.expectError(
            error.NotWholeRows,
            dequantize_rows(fixture.norm, 0, norm_values[0..count]),
        );
    }

    // The order pin, in both directions on one input: a `first_row` of `maxInt(u64)` and a
    // 1-element `out` trips the whole-rows guard *and* the range guard, and the answer names the
    // row one. The same tensor with a whole row of `out` at that same row index, and at row 3,
    // answers `RowOutOfRange`, so the guard below is reached and not skipped.
    try std.testing.expectError(
        error.NotWholeRows,
        dequantize_rows(fixture.attn, std.math.maxInt(u64), values[0..1]),
    );
    var row: [64]f32 = undefined;
    @memset(&row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 3, &row));
    try std.testing.expectError(
        error.RowOutOfRange,
        dequantize_rows(fixture.attn, std.math.maxInt(u64), &row),
    );
    try expect_untouched(&values);
    try expect_untouched(&norm_values);
    try expect_untouched(&row);
}

test "a corrupt row is refused as a row, before out or the range is read" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // Three infos put together by hand over a real tensor's bytes. `gguf/file.zig`'s `check_data`
    // prices every tensor it parses with `tensor_info.byte_count`, so a row of 63 elements, of 0
    // elements or of `row_elements_max + 32` of them cannot reach a `Tensor` from a parsed file at
    // all: it arrives only this way. Each case is handed a 1-element `out` (not a whole number of
    // rows) *and* `first_row` 99 (past the tensor's 3 rows), so the answer that comes back is the
    // row's own, given before `out` or the range was looked at.
    const Corrupt = struct {
        elements: u64,
        expected: error{ NotBlockAligned, TooManyElements, NotWholeRows },
    };
    const cases = [_]Corrupt{
        .{ .elements = 63, .expected = error.NotBlockAligned }, // 31 short of two blocks
        .{ // past the element limit `row_bytes` itself refuses
            .elements = tensor_type_module.row_elements_max + 32,
            .expected = error.TooManyElements,
        },
        .{ .elements = 0, .expected = error.NotWholeRows }, // a row of no elements costs no bytes
    };
    for (cases) |case| {
        var info = fixture.attn.info; // the parsed info, with only its row length rewritten
        info.dimensions[0] = case.elements;
        const broken: Tensor = .{ .info = info, .data = fixture.attn.data };
        var one: [1]f32 = .{unwritten};
        try std.testing.expectError(case.expected, dequantize_rows(broken, 99, &one));
        try expect_untouched(&one);
    }

    // The same `first_row` and the same bytes, with the row length left whole, answer
    // `RowOutOfRange`: the refusals above are the row's own, not the range's, and 63 refuses
    // on the modulo rather than on the tensor's size, since 64 and 32 are both whole numbers of
    // Q8_0 blocks.
    var row: [64]f32 = undefined;
    @memset(&row, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(fixture.attn, 99, &row));
    try expect_untouched(&row);
}

test "the rows of a tensor are the rows of the bytes handed with it" {
    var data: [fixture_data_bytes]u8 = undefined;
    write_fixture_data(&data);
    var buffer: [fixture_file_bytes]u8 = @splat(0xa5);
    const bytes: []const u8 = try build_fixture_file(&buffer, &data);
    var fixture: Fixture = try parse_fixture(bytes, std.testing.allocator);
    defer gguf_file.deinit(&fixture.file, std.testing.allocator);

    // The parsed info with `data` windowed to the last row alone: bytes 136 to 204 of attn.weight
    // are row 2, so inside this window that row is row 0 and there is no row 1. Nothing here reads
    // `info.offset`, `info.dimensions` or the file's own size to find the bytes, so a bound taken
    // from the info instead of from `data` answers differently at every one of these four calls.
    const last_row: Tensor = .{ .info = fixture.attn.info, .data = fixture.attn.data[136..204] };
    var values: [64]f32 = undefined;
    try dequantize_rows(last_row, 0, &values); // 68 bytes exactly: one row, at the window's end
    try expect_attn_rows(&values, 2);
    @memset(&values, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(last_row, 1, &values));
    try expect_untouched(&values);

    // One byte short of a whole row: no row fits in the window at all, so even row 0 is refused.
    const short: Tensor = .{ .info = fixture.attn.info, .data = fixture.attn.data[0..67] };
    @memset(&values, unwritten);
    try std.testing.expectError(error.RowOutOfRange, dequantize_rows(short, 0, &values));
    try expect_untouched(&values);

    // And the empty run is still legal at the window's end: 68 / 68 = 1, so row 1 names that end.
    var none: [0]f32 = .{};
    try dequantize_rows(last_row, 1, &none);
}
