//! The `dequantize` command: look one tensor of the model up by name and print the first
//! `values_printed` f32 values of one of its rows through `quant/dequantize.zig`. This is the one
//! command that reads tensor *data*, and the one that allocates: `write_row` takes one row of f32
//! to hold the decoded values, and frees it before the model is unregistered.
//!
//! A name no shard holds answers `error.TensorNotFound` and a row past the tensor's last one
//! answers `error.RowOutOfRange`: both are the library's own answers, reported as a failure rather
//! than as a usage line, because the argument list itself was well-formed. Neither prints anything
//! — the row is decoded into a buffer before a single value reaches the writer.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture shard's writer
const gguf_file = @import("../gguf/file.zig"); // test-only: the alignment that fixture pads to
const gguf_model = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");

const Tensor = gguf_model.Tensor;
const Writer = std.Io.Writer;

/// Values of the row the `dequantize` command prints: the first ones, and no more, so the answer
/// is a screenful whatever the tensor's row length is. Units: f32 values.
const values_printed: u8 = 8;

/// What the `dequantize` command was asked for. `path` and `name` are views into the argument
/// list, read while that list is still alive; `row` is the digits of the last argument, turned into
/// a number by the parser. Units of `row`: rows, counted from the tensor's first row.
pub const Request = struct {
    path: []const u8, // the first shard's path
    name: []const u8, // the tensor's name, as GGUF spells it
    row: u64, // units: rows from the tensor's first row
};

/// `app dequantize <path> <tensor> <row>`: open every shard of the model, look the tensor up by
/// name, and print its row. The model is unregistered on every path, the two refusals included.
pub fn print_row(io: std.Io, allocator: std.mem.Allocator, request: Request) !void {
    var model: gguf_model.ModelFiles = try gguf_model.open(io, allocator, request.path);
    defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
    assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.

    const tensor: Tensor = gguf_model.find_tensor(&model, request.name) orelse
        return error.TensorNotFound; // the name is the caller's, so this is an answer, not a panic

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    try write_row(&stdout.interface, allocator, tensor, request.row);
}

/// The row's values into `out`: `row` dequantized whole, and the first `values_printed` of them
/// printed, one per line in `{e}` form. The whole row is decoded because `dequantize_rows` takes a
/// whole number of rows, and only its first values print — `@min` rather than an assert, because a
/// row shorter than `values_printed` is a real tensor and prints what it has.
fn write_row(out: *Writer, allocator: std.mem.Allocator, tensor: Tensor, row: u64) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    const values: []f32 = try allocator.alloc(f32, @intCast(row_elements));
    defer allocator.free(values); // one row of f32, the only allocation this command needs
    try quant_dequantize.dequantize_rows(tensor, row, values);

    const printed: u64 = @min(row_elements, @as(u64, values_printed));
    for (values[0..@intCast(printed)]) |value| try out.print("{e}\n", .{value});
    try out.flush(); // the values are buffered until here
}

// ---------------------------------------------------------------------------
// Tests: every tensor here is hand-built — a `TensorInfo` and the bytes of its own data section —
// except the one command-level test, which writes a whole one-shard model with `gguf/builder.zig`
// into a temporary directory and opens it. No test of this file reads one of the real model files
// under `models/`. Every fixture is F32, the one format whose decoded values are exact, so the
// printed lines are the row's own values: element `i` of the tensor's bytes holds the value
// `i + 1`, and `{e}` prints those twelve values as `1e0` to `1.2e1`.
// ---------------------------------------------------------------------------

/// Test helper: the F32 tensor of `rows` rows of `elements` elements each, element `i` of the whole
/// data section holding the value `i + 1` as the four little-endian bytes `quant/roundtrip.zig`
/// reads back. `data` is the caller's buffer, of `elements` × `rows` × 4 bytes.
fn test_tensor(elements: u64, rows: u64, data: []u8) Tensor {
    assert(@as(u64, data.len) == elements * rows * 4); // Precondition: F32 prices 4 bytes here.
    assert(elements >= 1 and rows >= 1); // Paired: a row of no elements is refused, not decoded.

    for (0..data.len / 4) |element| {
        const value: f32 = @floatFromInt(element + 1); // 1.0, 2.0, 3.0 …
        const at: u64 = element * 4;
        std.mem.writeInt(u32, data[at..][0..4], @bitCast(value), .little);
    }
    return .{
        .info = .{
            .name = "t",
            .dimensions = .{ elements, 1, 1, 1 },
            .dimension_count = 1,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = data,
    };
}

/// Test helper: a writer over the caller's `captured` list, so what a command prints can be read
/// back rather than sent to the terminal.
fn capture(captured: *std.ArrayList(u8)) Writer {
    return Writer.fromArrayList(captured);
}

/// The one tensor of the fixture shard and the shard's own name. Units of
/// `fixture_row_elements`: elements in that tensor's row.
const fixture_tensor_name: []const u8 = "t";
const fixture_row_elements: u64 = 12;
const fixture_shard_name: []const u8 = "model.gguf";

/// Where `std.testing.tmpDir` writes, relative to the process's working directory
/// (`std/testing.zig`, `tmpDir`), and the directory `gguf/model_files.zig`'s `open` resolves a
/// path against: the same working directory. Joining these names the file a test just wrote.
const tmp_subdirectory: []const u8 = ".zig-cache/tmp";

/// Test helper: the whole one-shard model of the end-to-end test below, built into `buffer` by
/// `gguf/builder.zig`: the 24-byte header, no metadata entries, one F32 tensor info of
/// `fixture_row_elements` elements at offset 0, padding to the default alignment, then `data`. A
/// file with no `split.count` entry is a model of one shard, so `open` opens this path and no
/// other.
fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    // Precondition: F32 prices four bytes an element, so this is the whole data section.
    assert(@as(u64, data.len) == fixture_row_elements * 4);
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 0);
    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
    return builder.finish(gguf_file.alignment_default, data);
}

/// Test helper: `write_row` with the allocator its caller hands it, so
/// `std.testing.checkAllAllocationFailures` can fail the row's allocation in turn. The values go
/// to a discarding writer: this test is about the allocation, and what a row prints is pinned by
/// the tests above.
fn write_row_with_allocator(allocator: std.mem.Allocator, tensor: Tensor, row: u64) !void {
    var sink_buffer: [64]u8 = undefined;
    var sink: Writer.Discarding = Writer.Discarding.init(&sink_buffer);
    try write_row(&sink.writer, allocator, tensor, row);
}

test "the first values of a row print, one per line, and no more" {
    // A row of 12 values, 1.0 to 12.0: only the first `values_printed` of them print, so the
    // eighth line is the last one, and a cap of 9 would add `9e0` after it and a cap of 7 would
    // drop `8e0`.
    var data: [12 * 4]u8 = undefined;
    const tensor: Tensor = test_tensor(12, 1, &data);

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 256); // room for eight short lines
    var out: Writer = capture(&captured);
    try write_row(&out, std.testing.allocator, tensor, 0);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);

    try std.testing.expectEqualStrings(
        "1e0\n2e0\n3e0\n4e0\n5e0\n6e0\n7e0\n8e0\n",
        written.items,
    );
    written.deinit(std.testing.allocator);
}

test "a row of fewer values than the cap prints all of them" {
    // 3 values, under `values_printed`: the `@min` is what keeps the printed run inside the row,
    // and an implementation that printed `values_printed` values unconditionally read past it.
    var data: [3 * 4]u8 = undefined;
    const tensor: Tensor = test_tensor(3, 1, &data);

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 256);
    var out: Writer = capture(&captured);
    try write_row(&out, std.testing.allocator, tensor, 0);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);

    try std.testing.expectEqualStrings("1e0\n2e0\n3e0\n", written.items);
    written.deinit(std.testing.allocator);
}

test "row 1 of a two-row tensor starts at that row's first value" {
    // Two rows of 4: row 0 holds 1 to 4 and row 1 holds 5 to 8, so the answer says which bytes the
    // row was read from. A row read at the stride of a row of *elements* rather than of bytes, or a
    // `first_row` never multiplied by the stride, prints 1 to 4 again.
    var data: [8 * 4]u8 = undefined;
    const tensor: Tensor = test_tensor(4, 2, &data);

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 256);
    var out: Writer = capture(&captured);
    try write_row(&out, std.testing.allocator, tensor, 1);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);

    try std.testing.expectEqualStrings("5e0\n6e0\n7e0\n8e0\n", written.items);
    written.deinit(std.testing.allocator);
}

test "a row the tensor does not have is refused, and prints nothing" {
    // Two rows of 4: row 1 is the tensor's last row and row 2 is past it, so these two answers sit
    // on both sides of the bound, and the refusal leaves the writer empty — a half-printed row is
    // not an answer this command gives.
    var data: [8 * 4]u8 = undefined;
    const tensor: Tensor = test_tensor(4, 2, &data);

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 256);
    var out: Writer = capture(&captured);
    try std.testing.expectError(
        error.RowOutOfRange,
        write_row(&out, std.testing.allocator, tensor, 2),
    );
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);
    try std.testing.expectEqual(@as(u64, 0), written.items.len); // nothing reached the writer
    written.deinit(std.testing.allocator);

    // An info that claims 8 elements a row over 16 bytes of data: that row costs 32 bytes, so
    // these bytes hold no row of it at all and even row 0 is refused. The refusal is the data
    // section's answer, reached without the row number going past the tensor's own count.
    var window_data: [32]u8 = undefined;
    const claimed: Tensor = test_tensor(8, 1, &window_data); // its info claims 8 elements a row
    const window: Tensor = .{ .info = claimed.info, .data = window_data[0..16] };
    var second: std.ArrayList(u8) = .empty;
    try second.ensureTotalCapacity(std.testing.allocator, 256);
    var second_out: Writer = capture(&second);
    try std.testing.expectError(
        error.RowOutOfRange,
        write_row(&second_out, std.testing.allocator, window, 0),
    );
    var second_written: std.ArrayList(u8) = Writer.toArrayList(&second_out);
    try std.testing.expectEqual(@as(u64, 0), second_written.items.len);
    second_written.deinit(std.testing.allocator);
}

test "the command refuses through a shard this repository wrote, mapped and parsed whole" {
    // The fixture is a whole GGUF rather than a hand-assembled `Tensor`: `open` maps it, parses
    // it, and bounds every tensor's bytes, so `find_tensor` and `dequantize_rows` below are
    // reached the way the runtime reaches them. The bytes are the ones `test_tensor` writes —
    // element `i` holding `i + 1` — and the tensor's 48 bytes are the whole data section.
    var data: [fixture_row_elements * 4]u8 = undefined;
    _ = test_tensor(fixture_row_elements, 1, &data);
    var shard_buffer: [1024]u8 = undefined;
    const shard_bytes: []const u8 = try build_shard(&shard_buffer, &data);
    // The fixture's shape, counted off the bytes the writer built: 24 of header, one info of four
    // dimensions at 8 + 1 + 4 + 4 * 8 + 4 + 8 = 57, the padding out to the 96th byte, and the
    // tensor's own 48 bytes last.
    try std.testing.expectEqual(@as(u64, 144), @as(u64, shard_bytes.len));

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{}); // a real directory, as `open` needs
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = fixture_shard_name, .data = shard_bytes });
    var path_buffer: [128]u8 = undefined;
    const path: []const u8 = try std.fmt.bufPrint(
        &path_buffer,
        "{s}/{s}/{s}",
        .{ tmp_subdirectory, &tmp.sub_path, fixture_shard_name },
    );

    // Both refusals, reached through a model that opened cleanly: the library's own answers, not
    // a usage line, and the row refusal is one row past the 48 bytes of one row of 12. Neither
    // reaches `print_row`'s writing, which is deliberate: it writes to the process's own standard
    // output, and `zig build test` runs the artifact with `--listen=-` over that same descriptor,
    // so a test that lets a command print hangs the run rather than failing it. What a row prints
    // is pinned by the writer tests above and below this one — into a captured list, and into a
    // real file — and this test pins what is above the writing: the mapping, the parse, the
    // lookup, and the shard being closed on both ways out.
    try std.testing.expectError(
        error.TensorNotFound,
        print_row(io, std.testing.allocator, .{
            .path = path,
            .name = "no-such-tensor", // a name no entry of this shard spells
            .row = 0,
        }),
    );
    try std.testing.expectError(
        error.RowOutOfRange,
        print_row(io, std.testing.allocator, .{
            .path = path,
            .name = fixture_tensor_name,
            .row = 1,
        }),
    );
}

test "a row written to a real file is in that file, not still in the buffer" {
    // The sink the command prints through: a `File.Writer` holds what it is handed in its caller's
    // buffer until something flushes it, and the tests above capture into an `ArrayList`, where no
    // flush is ever needed. So the values are written to a file here and read back, and the buffer
    // is far longer than the four lines, so nothing drains before `write_row` flushes.
    const row_file_name: []const u8 = "row.txt";

    var data: [4 * 4]u8 = undefined;
    const tensor: Tensor = test_tensor(4, 1, &data); // the row 1.0 to 4.0, four values

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var file: std.Io.File = try tmp.dir.createFile(io, row_file_name, .{});
    defer file.close(io);

    var buffer: [64]u8 = undefined;
    var out: std.Io.File.Writer = .init(file, io, &buffer);
    try write_row(&out.interface, std.testing.allocator, tensor, 0);

    const written: []u8 = try tmp.dir.readFileAlloc(
        io,
        row_file_name,
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);

    // The fixture's own shape, counted in the file: four values, four lines of four bytes each.
    try std.testing.expectEqual(@as(u64, 16), @as(u64, written.len));
    try std.testing.expectEqualStrings("1e0\n2e0\n3e0\n4e0\n", written);
}

test "the row's allocation failing is reported and leaves nothing behind" {
    // `write_row` allocates once, the row of f32, and frees it with `defer`: the checker fails
    // that one allocation in turn, so a missing `free` shows as a leaked byte count, and a
    // swallowed `error.OutOfMemory` as the call returning success.
    var data: [4 * 4]u8 = undefined;
    const tensor: Tensor = test_tensor(4, 1, &data);
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        write_row_with_allocator,
        .{ tensor, 0 },
    );
}
