//! The product's two commands: `app inspect <path-to-first-shard.gguf>` and
//! `app dequantize <path-to-first-shard.gguf> <tensor> <row>`. `parse_args` decides what an
//! argument list asks for, `inspect` opens every shard of the model with `gguf/model_files.zig`
//! and reads the first shard's hyperparameters with `model/config.zig`, and `print_row` looks one
//! tensor up by name and prints the first `values_printed` values of one of its rows through
//! `quant/dequantize.zig`. The rest of the report prints the model's shape: architecture, shard
//! count, tensor count over all shards, every `Config` field, and the bytes of tensor data per
//! tensor type in GiB, largest first.
//!
//! `inspect` reads no tensor *data*: its per-type totals come from `tensor_info.byte_count`, which
//! prices each tensor from its own dimensions, so that whole report is built out of the parsed
//! headers and the model stays mapped rather than copied. The totals need no allocation either:
//! one slot per tensor type in a fixed array, `type_slot_count_max` of them. `print_row` is the
//! one command that does read tensor data, and it allocates one row of f32 to hold it.
//!
//! An argument list that is neither command is the two usage lines on stderr and exit status 2 —
//! an answer, not an error. A path-shaped argument that names no model (`--help`, the second
//! shard, a directory, a missing file) is handed to `open`, which reports it as the bad path it
//! is. A tensor name no shard holds, and a row past the tensor's last row, are the library's own
//! answers — `TensorNotFound` and `RowOutOfRange` — reported as a failure with exit status 1.

const std = @import("std");
const assert = std.debug.assert;

const gguf_file = @import("gguf/file.zig");
const gguf_header = @import("gguf/header.zig");
const gguf_model = @import("gguf/model_files.zig");
const gguf_tensor_info = @import("gguf/tensor_info.zig");
const gguf_tensor_type = @import("gguf/tensor_type.zig");
const model_config = @import("model/config.zig");
const quant_dequantize = @import("quant/dequantize.zig");

const Config = model_config.Config;
const ModelFiles = gguf_model.ModelFiles;
const TensorInfo = gguf_tensor_info.TensorInfo;
const TensorType = gguf_tensor_type.TensorType;
const Writer = std.Io.Writer;

/// The commands this program runs, one per line of `usage_message`.
const command_inspect: []const u8 = "inspect";
const command_dequantize: []const u8 = "dequantize";

/// Arguments `inspect` takes: the command itself and the first shard's path. Units: arguments.
const argument_count_inspect: u8 = 2;

/// Arguments `dequantize` takes: the command, the first shard's path, the tensor's name, and the
/// row number. Units: arguments.
const argument_count_dequantize: u8 = 4;

/// The exit status of an argument list this program does not run. Units: exit status.
const exit_status_usage: u8 = 2;

/// Bytes in one GiB, the divisor of the report's GiB column. Units: bytes.
const gib_bytes: u64 = 1 << 30;

/// The same divisor as the float the division is taken in, so a byte count of any size prints a
/// decimal rather than an integer. Units: bytes.
const gib_bytes_f64: f64 = @floatFromInt(gib_bytes);

/// The two lines printed for every other argument list, one per command. Units: bytes, newlines
/// included — `usage_buffer_bytes` is what bounds them, so the usage arm writes once.
const usage_message: []const u8 =
    "usage: app inspect <path-to-first-shard.gguf>\n" ++
    "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n";

/// Bytes of the buffer `main`'s usage arm writes those two lines with. Units: bytes. It sits above
/// `usage_message.len` by the margin the comptime assert below measures, and it is what the
/// runtime assert in the usage arm compares against.
const usage_buffer_bytes: u16 = 128;

/// Values of the row the `dequantize` command prints: the first ones, and no more, so the answer
/// is a screenful whatever the tensor's row length is. Units: f32 values.
const values_printed: u8 = 8;

/// One slot per tensor type in `gguf/tensor_type.zig`'s table. Units: slots. It bounds
/// `TypeTotals.slots`, and the pinned comptime assert below is what keeps it from going stale.
const type_slot_count_max: u8 = 13;

comptime {
    // The capacity is the size of the type table, not a guess at it: a type added to
    // `tensor_type.zig` without raising this limit breaks the build here, not in the report.
    assert(type_slot_count_max == @typeInfo(TensorType).@"enum".field_names.len);
    // gibi is three thousands, not a million and not a billion: a divisor off by an order of
    // magnitude prints a plausible-looking column of numbers that every one of them means wrong.
    assert(gib_bytes == 1_024 * 1_024 * 1_024);
    assert(usage_message[usage_message.len - 1] == '\n'); // the last line ends in a newline
    assert(command_inspect.len > 0); // an empty command would match an empty argument
    assert(command_dequantize.len > 0); // the same for the second command's name
    // The count alone picks the command, so the two lists it counts have to differ in length.
    assert(argument_count_inspect != argument_count_dequantize);
    // The usage arm writes both lines out of one buffer, in one write, so the buffer has to hold
    // both of them whole.
    assert(usage_message.len <= usage_buffer_bytes);
}

pub fn main(init: std.process.Init) !void {
    const argv: []const [:0]const u8 = try init.minimal.args.toSlice(init.arena.allocator());
    // `toSlice` puts the program name first, and an empty command line has no entry at all.
    const no_arguments: [0][]const u8 = .{};
    const arguments: []const []const u8 = if (argv.len == 0) &no_arguments else argv[1..];

    switch (parse_args(arguments)) {
        .usage => {
            var buffer: [usage_buffer_bytes]u8 = undefined;
            assert(usage_message.len <= buffer.len); // One write, never a partial flush.
            var stderr: std.Io.File.Writer = .init(.stderr(), init.io, &buffer);
            try stderr.interface.writeAll(usage_message);
            try stderr.interface.flush(); // flushed before the exit, or the line is lost
            std.process.exit(exit_status_usage);
        },
        .inspect => |path| try inspect(init.io, init.gpa, path),
        .dequantize => |request| try print_row(init.io, init.gpa, request),
    }
}

/// What an argument list asks for. `usage` is an answer rather than an error: it answers with
/// `exit_status_usage`, not a failure to report.
const Action = union(enum) {
    inspect: []const u8, // the first shard's path, a view into `arguments`
    dequantize: Request, // the model, the tensor and the row of one row to print
    usage, // anything else at all
};

/// What the `dequantize` command was asked for. `path` and `name` are views into `arguments`, read
/// while that list is still alive; `row` is the digits of the last argument, turned into a number
/// by `parse_args`. Units of `row`: rows, counted from the tensor's first row.
const Request = struct {
    path: []const u8, // the first shard's path
    name: []const u8, // the tensor's name, as GGUF spells it
    row: u64, // units: rows from the tensor's first row
};

/// Bytes of tensor data of one tensor type, as counted over every shard.
const TypeBytes = struct {
    tensor_type: TensorType,
    bytes: u64, // units: bytes, inter-tensor padding excluded (`tensor_info.byte_count`)
};

/// The per-type totals of one model: `slots[0..used]` are the types seen, in the order their
/// shards gave them until `sort_type_bytes` orders them. The invariant is that `used` never
/// passes `type_slot_count_max` and that those slots hold **distinct** types, so the whole model
/// fits without allocation: at most 13 slots. The slots past `used` are undefined.
const TypeTotals = struct {
    slots: [type_slot_count_max]TypeBytes = undefined,
    used: u8 = 0, // units: slots, never over `type_slot_count_max`
};

/// The command to run for `arguments` — the command line with its program name removed. The count
/// picks the command: 2 arguments can only be `inspect` and 4 only `dequantize`, so a list of the
/// wrong length is never read for its content, and a `dequantize` list of 2 or an `inspect` list
/// of 4 is refused rather than half-parsed. The names come next and the row number last, so a
/// malformed list is answered before any number is read. There are no assertions here on purpose:
/// every claim this function could make is about a caller-supplied list that already has a
/// documented answer (`.usage`), and asserting it would turn a refusal into a panic — including
/// the row number, whose unparseable spellings (`-1`, `0x10`, a leading space, a value past
/// `maxInt(u64)`) are `.usage` for that same reason rather than an error to report.
fn parse_args(arguments: []const []const u8) Action {
    if (arguments.len != argument_count_inspect and arguments.len != argument_count_dequantize) {
        return .usage; // 0, 1, 3, 5 or more arguments
    }
    if (arguments.len == argument_count_inspect) {
        if (!std.mem.eql(u8, arguments[0], command_inspect)) return .usage; // another command
        if (arguments[1].len == 0) return .usage; // an empty path names no file
        // The path is the caller's own bytes, a view `open` reads while it opens the shards:
        // nothing here copies or frees it, so there is no length or content claim left to check.
        return .{ .inspect = arguments[1] };
    }
    if (!std.mem.eql(u8, arguments[0], command_dequantize)) return .usage; // another command
    if (arguments[1].len == 0) return .usage; // an empty path names no file
    if (arguments[2].len == 0) return .usage; // an empty tensor name names no tensor
    // The row number is the last thing read, and `parseInt` is taken at its word: it refuses a
    // minus sign, a radix prefix, a leading space and a value past `u64`, and all of those are
    // `.usage`.
    const row: u64 = std.fmt.parseInt(u64, arguments[3], 10) catch return .usage;
    return .{ .dequantize = .{ .path = arguments[1], .name = arguments[2], .row = row } };
}

/// Add this tensor's bytes to its type's slot, opening a slot for a type not seen yet. A tensor
/// whose row is not a whole number of blocks, or past the element limit, is the error
/// `tensor_info.byte_count` reports — a parsed shard cannot hold one, a hand-assembled info can.
fn add_tensor_bytes(totals: *TypeTotals, info: *const TensorInfo) !void {
    assert(totals.used <= type_slot_count_max); // Precondition: the invariant of this struct.
    const bytes: u64 = try gguf_tensor_info.byte_count(info);

    for (totals.slots[0..totals.used]) |*slot| {
        if (slot.tensor_type != info.tensor_type) continue;
        const before: u64 = slot.bytes;
        slot.bytes += bytes;
        // The type was matched, so the old total is still in the new one: an assignment instead
        // of an add, or bytes counted into a slot of another type, fails here.
        assert(slot.bytes - bytes == before);
        return; // one slot per type, whatever else follows
    }
    assert(totals.used < type_slot_count_max); // Precondition: a new type needs a free slot.
    totals.slots[totals.used] = .{ .tensor_type = info.tensor_type, .bytes = bytes };
    totals.used += 1; // the scan above found no slot of this type, so this one is the first
}

/// Order `slots[0..used]` by descending `bytes`, the order the report prints them in. Insertion
/// sort: at most `type_slot_count_max` slots, so the two loops run at most 13 and 12 times, and
/// it is stable, so two types holding the same number of bytes keep their first-appearance order.
fn sort_type_bytes(totals: *TypeTotals) void {
    assert(totals.used <= type_slot_count_max); // Precondition: the array bound.
    var position: u8 = 1; // units: slots; slot 0 alone is already in order
    while (position < totals.used) : (position += 1) { // bounded by `used`, at most 13 times
        const moved: TypeBytes = totals.slots[position];
        var shift: u8 = position;
        while (shift > 0 and totals.slots[shift - 1].bytes < moved.bytes) : (shift -= 1) {
            totals.slots[shift] = totals.slots[shift - 1]; // at most `position` shifts
        }
        totals.slots[shift] = moved;
    }
    // Postcondition, over the pairs the report reads: neighbours descend. An implementation that
    // compared the other way round, or sorted the wrong range, trips here.
    var pair: u8 = 1; // units: slots
    while (pair < totals.used) : (pair += 1) {
        assert(totals.slots[pair - 1].bytes >= totals.slots[pair].bytes);
    }
    assert(totals.used <= type_slot_count_max); // Paired: sorting moves slots, never adds one.
}

/// The bytes of every tensor of every **registered** shard, summed per type. `open`'s invariant
/// is that `files[0..shard_count]` are the shards and the other slots are `empty_file`, so the
/// loop bound is what keeps an unregistered slot out of the totals.
fn collect_type_bytes(totals: *TypeTotals, model: *const ModelFiles) !void {
    assert(model.shard_count <= gguf_model.shard_count_max); // Invariant `open` maintains.
    for (model.files[0..model.shard_count]) |*shard| {
        for (shard.tensors) |*info| try add_tensor_bytes(totals, info);
    }
    assert(totals.used <= type_slot_count_max); // Paired: the array's own capacity, unfilled
}

/// Tensors over all registered shards. The bound is `header.zig`'s per-shard ceiling times
/// `model_files.zig`'s shard ceiling, two limits this file reads but does not set.
fn count_tensors(model: *const ModelFiles) u64 {
    assert(model.shard_count <= gguf_model.shard_count_max); // Invariant `open` maintains.
    var total: u64 = 0; // units: tensors
    for (model.files[0..model.shard_count]) |*shard| {
        // Paired with the shard bound above, and the reason the total below cannot overflow: the
        // array `parse` built holds at most one shard's worth of infos.
        assert(shard.tensors.len <= gguf_header.tensor_count_max);
        total += @intCast(shard.tensors.len);
    }
    assert(total <= gguf_header.tensor_count_max * gguf_model.shard_count_max); // the bound
    return total;
}

/// Every `Config` field, one per line, as `name = value`. The names come from the struct itself,
/// so a field added to `Config` is printed without editing this function — and the count below
/// says it was printed.
fn print_config(out: *Writer, config: *const Config) !void {
    var printed: u8 = 0; // units: lines
    inline for (@typeInfo(Config).@"struct".field_names) |name| {
        // `{d}` is decimal for `u32` and for `f32`: a field of any other type is a format error
        // at compile time, never a line printed wrong.
        try out.print("{s} = {d}\n", .{ name, @field(config, name) });
        printed += 1;
    }
    assert(printed == 25); // the 25 hyperparameters of `docs/ROADMAP.md`, counted as printed
}

/// The report's tensor-type table: GiB with two decimals, largest first.
fn print_type_bytes(out: *Writer, totals: *const TypeTotals) !void {
    assert(totals.used <= type_slot_count_max); // Precondition: the slots are the array's.
    var previous: u64 = std.math.maxInt(u64); // units: bytes; nothing precedes the first slot
    for (totals.slots[0..totals.used]) |slot| {
        // Paired with `sort_type_bytes`'s postcondition, where the reader sees it: printing a
        // table that was never sorted, or sorted the other way round, stops here.
        assert(slot.bytes <= previous);
        previous = slot.bytes;
        const gib: f64 = @floatFromInt(slot.bytes);
        try out.print("{s} = {d:.2} GiB\n", .{ @tagName(slot.tensor_type), gib / gib_bytes_f64 });
    }
}

/// `app inspect <path>`: open every shard, read the first shard's config, print the report.
fn inspect(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void {
    var model: ModelFiles = try gguf_model.open(io, allocator, path);
    defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
    assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.
    // The 26 entries of this model are in the first shard, and `open` puts shard 1 in slot 0.
    const config: Config = try model_config.from_metadata(&model.files[0]);

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const out: *Writer = &stdout.interface;

    // The architecture is the one `from_metadata` proved the file declares: it refuses any file
    // whose `general.architecture` entry says otherwise, so this prints the model's own name.
    try out.print("architecture = {s}\n", .{model_config.architecture_name});
    try out.print("shard_count = {d}\n", .{model.shard_count});
    try out.print("tensor_count = {d}\n", .{count_tensors(&model)});
    try print_config(out, &config);

    var totals: TypeTotals = .{};
    try collect_type_bytes(&totals, &model);
    sort_type_bytes(&totals);
    try print_type_bytes(out, &totals);
    try out.flush(); // the whole report is buffered until here
}

/// The `dequantize` command: open every shard of the model, look the tensor up by name, and print
/// the first `values_printed` f32 values of its row `request.row`, one per line in `{e}` form. The
/// whole row is dequantized because `dequantize_rows` takes a whole number of rows, and only its
/// first values are printed — `@min` rather than an assert, because a row shorter than
/// `values_printed` is a real tensor and prints what it has. A name no shard holds answers
/// `error.TensorNotFound` and a row past the tensor's last one answers `error.RowOutOfRange`: both
/// are the library's own answers, reported as a failure rather than as a usage line, because the
/// argument list itself was well-formed.
fn print_row(io: std.Io, allocator: std.mem.Allocator, request: Request) !void {
    var model: ModelFiles = try gguf_model.open(io, allocator, request.path);
    defer gguf_model.close(&model, io); // unmaps every shard, whatever the printing does
    assert(model.shard_count >= 1); // Postcondition of `open`: it never hands back no shards.

    const tensor: gguf_model.Tensor = gguf_model.find_tensor(&model, request.name) orelse
        return error.TensorNotFound; // the name is the caller's, so this is an answer, not a panic
    const row_elements: u64 = tensor.info.dimensions[0];
    const values: []f32 = try allocator.alloc(f32, @intCast(row_elements));
    defer allocator.free(values); // one row of f32, the only allocation this command needs
    try quant_dequantize.dequantize_rows(tensor, request.row, values);

    var buffer: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const out: *Writer = &stdout.interface;
    const printed: u64 = @min(row_elements, @as(u64, values_printed));
    for (values[0..@intCast(printed)]) |value| try out.print("{e}\n", .{value});
    try out.flush(); // the values are buffered until here
}

// ---------------------------------------------------------------------------
// Tests: every fixture here is hand-built — an argument list, a `TensorInfo`, or a whole
// `ModelFiles` of `gguf_file.File`s whose `bytes` are empty — because no test of this file reads a
// file.
// The byte counts are `row_bytes(type, n) = ceil(n / block_elements) × block_bytes`, from
// `gguf/tensor_type.zig`: Q4_K 256 elements / 144 bytes, Q8_0 32 / 34, IQ3_S 256 / 110,
// Q6_K 256 / 210, F16 and BF16 1 / 2, F32 1 / 4.
// ---------------------------------------------------------------------------

/// Test helper: a tensor info of the shape `parse` leaves behind — `count` declared dimensions,
/// the slots past them holding 1 — so no test below trips the spare-slot contract that
/// `tensor_info.element_count` asserts.
fn test_info(dimensions: [4]u64, count: u8, tensor_type: TensorType) TensorInfo {
    assert(count >= 1); // Precondition: `byte_count` reads dimensions[0].
    assert(count <= dimensions.len); // Paired: 5 would index past the array.

    var declared: [4]u64 = dimensions;
    var slot: u8 = count; // units: dimension slots
    while (slot < declared.len) : (slot += 1) declared[slot] = 1;
    return .{
        .name = "t",
        .offset = 0,
        .dimensions = declared,
        .dimension_count = count,
        .tensor_type = tensor_type,
    };
}

test "inspect with a path is the inspect command, and its path is the caller's own bytes" {
    const arguments = [_][]const u8{ "inspect", "models/IQ3_S/model-00001-of-00002.gguf" };
    const action: Action = parse_args(&arguments);
    try std.testing.expectEqualStrings("models/IQ3_S/model-00001-of-00002.gguf", action.inspect);
    // Not a copy: the answer is the caller's own bytes, which `open` reads while it opens shards.
    try std.testing.expectEqual(@intFromPtr(arguments[1].ptr), @intFromPtr(action.inspect.ptr));

    // The shortest path this accepts, and a file literally named `inspect`: a parser that matched
    // the command against both slots, or that refused a path shorter than some guess, gets one of
    // these wrong.
    const shortest = [_][]const u8{ "inspect", "m.gguf" };
    try std.testing.expectEqualStrings("m.gguf", parse_args(&shortest).inspect);
    const named = [_][]const u8{ "inspect", "inspect" };
    try std.testing.expectEqualStrings("inspect", parse_args(&named).inspect);
}

test "no arguments, a bare inspect, and an unknown command are all usage" {
    // Nine lists, each answered `.usage`. The two wrong counts (1 and 3) pin the count guard at
    // both of its comparisons; `inspector` and `INSPECT` have the right count and the wrong name,
    // so they pin the name guard rather than the count guard, and they are what kills a prefix
    // compare and a case-insensitive one.
    const lists = [_][]const []const u8{
        &.{}, // no arguments at all
        &.{"inspect"}, // the command, and no path to inspect
        &.{ "inspect", "a.gguf", "b.gguf" }, // one argument too many
        &.{ "inspect", "a.gguf", "b.gguf", "c.gguf" }, // and two too many
        &.{ "inspector", "a.gguf" }, // the command's name, with four bytes added to it
        &.{ "INSPECT", "a.gguf" }, // this command's name, spelled another way
        &.{ "", "a.gguf" }, // an empty command
        &.{ "open", "a.gguf" }, // some other verb entirely
        &.{ "a.gguf", "inspect" }, // the path in the slot the command belongs in
    };
    try std.testing.expectEqual(@as(u8, 9), @as(u8, @intCast(lists.len)));
    for (lists) |list| {
        try std.testing.expectEqual(Action.usage, parse_args(list));
    }
}

test "an empty path is usage; a flag is passed on as the path it is spelled like" {
    // The only guard that looks at content, at its boundary: "" is no path at all, "x" is one.
    const empty = [_][]const u8{ "inspect", "" };
    try std.testing.expectEqual(Action.usage, parse_args(&empty));
    const one_byte = [_][]const u8{ "inspect", "x" };
    try std.testing.expectEqualStrings("x", parse_args(&one_byte).inspect);

    // This CLI parses no flags, so `--help` is a path-shaped argument and stays one: `open`
    // answers it with a file error (`FileNotFound`, exit 1), which is a different answer from the
    // usage line and status 2 that a malformed *argument list* gets.
    const flag = [_][]const u8{ "inspect", "--help" };
    try std.testing.expectEqualStrings("--help", parse_args(&flag).inspect);
}

test "a row request is the command, its two names, and its row number" {
    const arguments = [_][]const u8{
        "dequantize",
        "models/IQ3_S/model-00001-of-00002.gguf",
        "blk.0.attn_gate.weight",
        "12",
    };
    const request: Request = parse_args(&arguments).dequantize;
    try std.testing.expectEqualStrings("models/IQ3_S/model-00001-of-00002.gguf", request.path);
    try std.testing.expectEqualStrings("blk.0.attn_gate.weight", request.name);
    try std.testing.expectEqual(@as(u64, 12), request.row);
    // Both names are the caller's own bytes, not copies: `open` and `find_tensor` read them out of
    // the argument list while it is still alive, so a copy here would show as another address.
    try std.testing.expectEqual(@intFromPtr(arguments[1].ptr), @intFromPtr(request.path.ptr));
    try std.testing.expectEqual(@intFromPtr(arguments[2].ptr), @intFromPtr(request.name.ptr));

    // Row 0 and the largest number a `u64` holds are both commands *here*: the far one answers
    // `RowOutOfRange` in `quant/dequantize.zig`, which is a different answer from the usage line a
    // malformed argument list gets, and no amount of parsing here decides it.
    const first_row = [_][]const u8{ "dequantize", "m.gguf", "t", "0" };
    try std.testing.expectEqual(@as(u64, 0), parse_args(&first_row).dequantize.row);
    const far_row = [_][]const u8{ "dequantize", "m.gguf", "t", "18446744073709551615" };
    try std.testing.expectEqual(std.math.maxInt(u64), parse_args(&far_row).dequantize.row);

    // `1_0` is ten and `+0` is zero: both are what `std.fmt.parseInt` answers on Zig 0.17, pinned
    // here so a std change that re-reads the argument is visible instead of silent.
    const underscored = [_][]const u8{ "dequantize", "m.gguf", "t", "1_0" };
    try std.testing.expectEqual(@as(u64, 10), parse_args(&underscored).dequantize.row);
    const signed = [_][]const u8{ "dequantize", "m.gguf", "t", "+0" };
    try std.testing.expectEqual(@as(u64, 0), parse_args(&signed).dequantize.row);

    // The shortest tensor name this accepts, and a name spelled like a number: the row is the last
    // slot, so nothing about the name's content is read, and `t` and `42` are both tensors.
    const short_name = [_][]const u8{ "dequantize", "m.gguf", "t", "7" };
    try std.testing.expectEqualStrings("t", parse_args(&short_name).dequantize.name);
    const numeric_name = [_][]const u8{ "dequantize", "m.gguf", "42", "1" };
    try std.testing.expectEqualStrings("42", parse_args(&numeric_name).dequantize.name);
}

test "the row command's count, name, empty names and non-numbers are all usage" {
    // Eleven lists, each answered `.usage`. The 2-argument `dequantize` list and the 4-argument
    // `inspect` list are the two halves of one pin: the *count* picks the branch, so each command
    // is refused on the other's count rather than half-parsed. The last four are the row number's
    // own refusals — `parseInt` answers a minus sign, a radix prefix, a leading space and a value
    // past `maxInt(u64)` all with an error, and an error here is `.usage`, never a failure to
    // report.
    const lists = [_][]const []const u8{
        &.{ "dequantize", "a.gguf", "t" }, // 3 arguments: the row is missing
        &.{ "dequantize", "a.gguf", "t", "0", "x" }, // 5 arguments, one past the row
        &.{ "dequantize", "a.gguf" }, // this command, on `inspect`'s count
        &.{ "inspect", "a.gguf", "t", "0" }, // the other command, on this command's count
        &.{ "dequantize", "a.gguf", "", "0" }, // an empty tensor name names no tensor
        &.{ "dequantize", "", "t", "0" }, // an empty path names no file
        &.{ "Dequantize", "a.gguf", "t", "0" }, // this command's name, spelled another way
        &.{ "dequantize", "a.gguf", "t", "-1" }, // a row below the tensor's first row
        &.{ "dequantize", "a.gguf", "t", "0x10" }, // a row written in another radix
        &.{ "dequantize", "a.gguf", "t", " 0" }, // a row with a space in front of it
        &.{ "dequantize", "a.gguf", "t", "18446744073709551616" }, // one past maxInt(u64)
    };
    try std.testing.expectEqual(@as(u8, 11), @as(u8, @intCast(lists.len)));
    for (lists) |list| {
        try std.testing.expectEqual(Action.usage, parse_args(list));
    }
}

test "tensor bytes are summed per type, one slot per type" {
    const q4_k_first: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 2 rows × 144 = 288
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 8 blocks × 34 = 272
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 2 × 110 × 3 = 660
    const q4_k_second: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q4_k); // 1 row × 144 = 144

    var totals: TypeTotals = .{};
    try add_tensor_bytes(&totals, &q4_k_first);
    try add_tensor_bytes(&totals, &q8_0_info);
    try add_tensor_bytes(&totals, &iq3_s_info);
    try add_tensor_bytes(&totals, &q4_k_second);

    // Four tensors, three types: the Q4_K pair shares one slot, in the order the tensors arrived.
    // An implementation that opened a slot per tensor ends this test on this very line.
    try std.testing.expectEqual(@as(u8, 3), totals.used);
    const Slot = struct { tensor_type: TensorType, bytes: u64 };
    const slots = [_]Slot{
        .{ .tensor_type = .q4_k, .bytes = 432 }, // 288 + 144, both tensors of that type
        .{ .tensor_type = .q8_0, .bytes = 272 },
        .{ .tensor_type = .iq3_s, .bytes = 660 },
    };
    for (slots, 0..) |want, index| {
        try std.testing.expectEqual(want.tensor_type, totals.slots[index].tensor_type);
        try std.testing.expectEqual(want.bytes, totals.slots[index].bytes);
    }
}

test "types are ordered by descending bytes, ties keeping their first appearance" {
    const q4_k_info: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 288 bytes
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 272 bytes
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 660 bytes

    var totals: TypeTotals = .{};
    try add_tensor_bytes(&totals, &q4_k_info);
    try add_tensor_bytes(&totals, &q8_0_info);
    try add_tensor_bytes(&totals, &iq3_s_info);
    sort_type_bytes(&totals);

    // First-appearance order was q4_k, q8_0, iq3_s; the bytes are 288, 272, 660, so the only
    // order that is both descending and a reorder of those three is the one below.
    const sorted = [_]struct { tensor_type: TensorType, bytes: u64 }{
        .{ .tensor_type = .iq3_s, .bytes = 660 },
        .{ .tensor_type = .q4_k, .bytes = 288 },
        .{ .tensor_type = .q8_0, .bytes = 272 },
    };
    try std.testing.expectEqual(@as(u8, 3), totals.used); // sorted, never added to or trimmed
    for (sorted, 0..) |want, index| {
        try std.testing.expectEqual(want.tensor_type, totals.slots[index].tensor_type);
        try std.testing.expectEqual(want.bytes, totals.slots[index].bytes);
    }

    // The tie: F16 and BF16 both cost 2 bytes an element, so both slots hold 512 bytes, and a
    // shift that moved on `<=` as well as on `<` would swap them.
    const f16_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .f16); // 256 × 2 = 512
    const bf16_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .bf16); // 256 × 2 = 512
    var tie: TypeTotals = .{};
    try add_tensor_bytes(&tie, &f16_info);
    try add_tensor_bytes(&tie, &bf16_info);
    sort_type_bytes(&tie);
    try std.testing.expectEqual(TensorType.f16, tie.slots[0].tensor_type); // F16 came first
    try std.testing.expectEqual(TensorType.bf16, tie.slots[1].tensor_type); // and stayed first

    // One type, and none at all: a `for (1..used)` range panics on a length of 0 or 1, and both
    // of these totals come back exactly as they went in.
    var one: TypeTotals = .{};
    try add_tensor_bytes(&one, &q8_0_info);
    sort_type_bytes(&one);
    try std.testing.expectEqual(@as(u8, 1), one.used);
    try std.testing.expectEqual(TensorType.q8_0, one.slots[0].tensor_type);

    var none: TypeTotals = .{};
    sort_type_bytes(&none);
    try std.testing.expectEqual(@as(u8, 0), none.used); // the empty total survives the sort
}

test "all 13 tensor types fit one TypeTotals" {
    // The limit case of the fixed-size array: the 13th add has to open a slot, and the capacity
    // claim is the comptime assert above, tying `type_slot_count_max` to the type table.
    var totals: TypeTotals = .{};
    var added: u8 = 0; // units: types
    inline for (@typeInfo(TensorType).@"enum".field_names) |name| {
        // 256 is a whole number of blocks of every block size in the table (1, 32, 64 and 256),
        // so every type sizes here and none is refused for its row.
        const info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, @field(TensorType, name));
        try add_tensor_bytes(&totals, &info);
        added += 1;
    }
    try std.testing.expectEqual(@as(u8, 13), added); // the whole table, not a sample of it
    try std.testing.expectEqual(@as(u8, 13), totals.used); // every add opened its own slot

    var index: u8 = 0; // units: slots
    inline for (@typeInfo(TensorType).@"enum".field_names) |name| {
        try std.testing.expectEqual(@field(TensorType, name), totals.slots[index].tensor_type);
        index += 1;
    }

    // Sorted, the same 13 slots hold the widest type first: at 256 elements, F32 costs 1024 bytes
    // and Q2_0 the table's narrowest 72. Sorting moves slots; it never adds or drops one.
    sort_type_bytes(&totals);
    try std.testing.expectEqual(@as(u8, 13), totals.used);
    try std.testing.expectEqual(TensorType.f32, totals.slots[0].tensor_type); // 1024 bytes
    try std.testing.expectEqual(TensorType.q2_0, totals.slots[12].tensor_type); // 72 bytes
}

test "a tensor row that cannot be sized is refused, not summed" {
    // Two different corruptions, so two different error codes, both from `byte_count` and both
    // propagated unchanged: 255 is not a whole Q4_K block, and no `u64` row of F32 fits the
    // element limit. A parsed shard cannot hold either; a hand-assembled info can.
    const ragged: TensorInfo = test_info(.{ 255, 1, 1, 1 }, 1, .q4_k);
    var totals: TypeTotals = .{};
    try std.testing.expectError(error.NotBlockAligned, add_tensor_bytes(&totals, &ragged));
    try std.testing.expectEqual(@as(u8, 0), totals.used); // no slot opened, no partial bytes

    const huge: TensorInfo = test_info(.{ std.math.maxInt(u64), 1, 1, 1 }, 1, .f32);
    try std.testing.expectError(error.TooManyElements, add_tensor_bytes(&totals, &huge));
    try std.testing.expectEqual(@as(u8, 0), totals.used); // the refused tensor counts for nothing
}

test "only the registered shards are counted, in tensors and in bytes" {
    // Three shards in the fixed array, `shard_count` two: the tensors and the bytes of the third
    // are in no answer. Its `q6_k` type appears nowhere, which is what a loop over all eight
    // slots would give away. `entries` is empty in every shard, so a total read from the metadata
    // entries rather than the tensor infos would be zero rather than the 1220 bytes below.
    const q4_k_info: TensorInfo = test_info(.{ 256, 2, 1, 1 }, 2, .q4_k); // 288 bytes
    const q8_0_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q8_0); // 272 bytes
    const iq3_s_info: TensorInfo = test_info(.{ 512, 3, 1, 1 }, 2, .iq3_s); // 660 bytes
    const q6_k_info: TensorInfo = test_info(.{ 256, 1, 1, 1 }, 1, .q6_k); // 210, unregistered

    var first_tensors = [_]TensorInfo{ q4_k_info, q8_0_info };
    var second_tensors = [_]TensorInfo{iq3_s_info};
    var third_tensors = [_]TensorInfo{q6_k_info};

    var model: ModelFiles = .{};
    model.files[0] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &.{},
        .tensors = &first_tensors,
    };
    model.files[1] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &.{},
        .tensors = &second_tensors,
    };
    model.files[2] = .{
        .bytes = &.{},
        .alignment = gguf_file.alignment_default,
        .data_start = 0,
        .entries = &.{},
        .tensors = &third_tensors,
    };
    model.shard_count = 2; // the third slot holds a real file that is not part of this model

    try std.testing.expectEqual(@as(u64, 3), count_tensors(&model)); // 2 + 1, never 2 + 1 + 1

    var totals: TypeTotals = .{};
    try collect_type_bytes(&totals, &model);
    try std.testing.expectEqual(@as(u8, 3), totals.used); // no q6_k slot at all
    var bytes: u64 = 0; // units: bytes
    for (totals.slots[0..totals.used]) |slot| bytes += slot.bytes;
    try std.testing.expectEqual(@as(u64, 1220), bytes); // 288 + 272 + 660

    // The degenerate bound of both shard loops: a model of no shards has no tensors and no types.
    var empty: ModelFiles = .{};
    try std.testing.expectEqual(@as(u16, 0), empty.shard_count);
    try std.testing.expectEqual(@as(u64, 0), count_tensors(&empty));
    var empty_totals: TypeTotals = .{};
    try collect_type_bytes(&empty_totals, &empty);
    try std.testing.expectEqual(@as(u8, 0), empty_totals.used);
}

test "the report prints GiB with two decimals and the sorted order" {
    // 1.5 GiB, 1.0 GiB, and 306 bytes, which is 0.00 GiB at two decimals: one comparison pins the
    // `{d:.2}` format, the ` GiB` suffix, the type names, the descending order, and the divisor —
    // 1e9 instead of 2^30 prints 1.61, and one decimal prints 1.5.
    const f32_info: TensorInfo = test_info(.{ 402_653_184, 1, 1, 1 }, 1, .f32); // 1.5 × 2^30
    const f16_info: TensorInfo = test_info(.{ 536_870_912, 1, 1, 1 }, 1, .f16); // 1.0 × 2^30
    const q8_0_info: TensorInfo = test_info(.{ 288, 1, 1, 1 }, 1, .q8_0); // 9 × 34 = 306

    var totals: TypeTotals = .{};
    try add_tensor_bytes(&totals, &f32_info);
    try add_tensor_bytes(&totals, &f16_info);
    try add_tensor_bytes(&totals, &q8_0_info);
    sort_type_bytes(&totals);

    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 512); // room for three short lines
    var out: Writer = Writer.fromArrayList(&captured); // the writer takes over the buffer
    try print_type_bytes(&out, &totals);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out); // the buffer, with its bytes back

    try std.testing.expectEqualStrings(
        "f32 = 1.50 GiB\nf16 = 1.00 GiB\nq8_0 = 0.00 GiB\n",
        written.items,
    );
    written.deinit(std.testing.allocator);
}

test {
    _ = @import("gguf/cursor.zig");
}

test {
    _ = @import("gguf/header.zig");
}

test {
    _ = @import("gguf/metadata.zig");
}

test {
    _ = @import("gguf/tensor_type.zig");
}

test {
    _ = @import("quant/dequantize.zig");
    _ = @import("quant/float.zig");
    _ = @import("quant/iq4.zig");
    _ = @import("quant/iq2_s.zig");
    _ = @import("quant/iq3_xxs.zig");
    _ = @import("quant/iq3_s.zig");
    _ = @import("quant/iq_tables.zig");
    _ = @import("quant/k_quants.zig");
    _ = @import("quant/q2_0.zig");
    _ = @import("quant/q8_0.zig");
}

test {
    _ = @import("gguf/tensor_info.zig");
}

test {
    _ = @import("gguf/builder.zig");
}

test {
    _ = @import("gguf/file.zig");
}

test {
    _ = @import("gguf/model_files.zig");
}

test {
    _ = @import("model/config.zig");
}
