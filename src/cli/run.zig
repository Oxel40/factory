//! The CLI front end: `run` takes the argument vector and answers an exit status. It removes the
//! program name, asks `parse_args` what the list asks for, runs that command through the file that
//! owns it, and answers `exit_status_usage` for every list that is neither command — an answer, not
//! a failure to report. `main` gathers the process's own inputs and calls it; nothing else here
//! reads the process, so every argument list, the empty one included, is reachable from a test.
//!
//! A path-shaped argument that names no model (`--help`, the second shard, a directory, a missing
//! file) is handed to `open`, which reports it as the bad path it is. A tensor name no shard holds,
//! and a row past the tensor's last row, are the library's own answers — `TensorNotFound` and
//! `RowOutOfRange` — reported as a failure with exit status 1.

const std = @import("std");
const assert = std.debug.assert;

const cli_dequantize = @import("dequantize.zig");
const cli_forward = @import("forward.zig");
const cli_inspect = @import("inspect.zig");

const Request = cli_dequantize.Request;
const Writer = std.Io.Writer;

/// The commands this program runs, one per line of `usage_message`.
const command_inspect: []const u8 = "inspect";
const command_dequantize: []const u8 = "dequantize";
const command_forward: []const u8 = "forward";

/// Arguments `inspect` takes: the command itself and the first shard's path. Units: arguments.
const argument_count_inspect: u8 = 2;

/// Arguments `inspect --metadata` takes: those two plus the flag. Units: arguments.
const argument_count_inspect_metadata: u8 = 3;

/// Arguments `dequantize` takes: the command, the first shard's path, the tensor's name, and the
/// row number. Units: arguments.
const argument_count_dequantize: u8 = 4;

/// Arguments `forward` takes: its name, the mode, and the reference directory. Units: arguments.
const argument_count_forward: u8 = 3;

/// Those three plus the flag that asks for JSON. Units: arguments.
const argument_count_forward_json: u8 = 4;

/// Arguments `forward` takes when it asks for no comparison: just its name. Units: arguments.
const argument_count_tokens: u8 = 1;

/// That one plus the flag that asks for JSON. Units: arguments.
const argument_count_tokens_json: u8 = 2;

/// The one argument this CLI reads for its content rather than its position: it follows the path,
/// and it makes `inspect` print the first shard's metadata as well as its config.
const flag_metadata: []const u8 = "--metadata";

/// The mode `forward` runs when it names a capture: the comparison of the walk with that capture. A
/// `forward` line without it asks for the model's own answer, the head's top tokens.
const flag_check: []const u8 = "--check";

/// The flag that makes the comparison report one JSON object per line instead of one text line.
const flag_json: []const u8 = "--json";

/// The exit status of an argument list this program does not run. Units: exit status.
const exit_status_usage: u8 = 2;

/// The exit status of a command that started and could not finish, the same status an error out
/// of `main` gets. Units: exit status.
const exit_status_failure: u8 = 1;

/// The lines printed for every other argument list, one per command. Units: bytes, newlines
/// included — the usage arm's buffer is exactly this long, which is why that arm writes once.
const usage_message: []const u8 =
    "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
    "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n" ++
    "       app forward --check <path-to-reference-dir> [--json]\n" ++
    "       app forward [--json]\n";

comptime {
    assert(usage_message[usage_message.len - 1] == '\n'); // the last line ends in a newline
    assert(command_inspect.len > 0); // an empty command would match an empty argument
    assert(command_dequantize.len > 0); // the same for the second command's name
    // The count alone picks the command, so the two lists it counts have to differ in length.
    assert(argument_count_inspect != argument_count_dequantize);
    assert(argument_count_inspect_metadata == argument_count_inspect + 1); // the flag is one entry
    assert(flag_metadata.len > 1); // a one-character flag could be a path
    assert(command_forward.len > 0); // the same for the third command's name
    assert(flag_check.len > 1 and flag_json.len > 1); // a one-character flag could be a directory
    // `forward` shares its counts with the other two commands, which is why its name is read
    // before any count is: these two equalities are what the parse order rests on.
    assert(exit_status_failure != exit_status_usage); // a failed command is not a usage answer
    assert(argument_count_forward == argument_count_inspect_metadata);
    assert(argument_count_forward_json == argument_count_dequantize);
}

/// What an argument list asks for. `usage` is an answer rather than an error: it answers with
/// `exit_status_usage`, not a failure to report.
const Action = union(enum) {
    inspect: cli_inspect.Request, // the path, and whether to dump the first shard's metadata
    dequantize: Request, // the model, the tensor and the row of one row to print
    forward: cli_forward.Request, // the reference directory, and the shape of the report
    tokens: cli_forward.Tokens_request, // the head's answer, with no capture to compare
    usage, // anything else at all
};

/// The exit status for the argument vector `argv`, and `argv[0]` is its program name: a command
/// line of no entries at all has no name either, and both it and a line of nothing but a name
/// answer `exit_status_usage`. A command that runs answers 0 and a command that could not finish
/// answers 1: `forward` answers `exit_status_failure` itself, because the line saying what it
/// refused is already on standard error by then, and `inspect` and `dequantize` answer with the
/// error their own file reported, which leaves `main` and becomes status 1 too.
pub fn run(io: std.Io, gpa: std.mem.Allocator, argv: []const []const u8) !u8 {
    // The program name comes first, so the command starts one entry in — except when there is no
    // entry to skip, where `arguments` is the empty list again rather than a slice out of range.
    const arguments: []const []const u8 = if (argv.len == 0) argv else argv[1..];

    switch (parse_args(arguments)) {
        .usage => {
            // A buffer exactly as long as the usage lines, so the one write is never partial.
            var buffer: [usage_message.len]u8 = undefined;
            var stderr: std.Io.File.Writer = .init(.stderr(), io, &buffer);
            try write_usage(&stderr.interface);
            return exit_status_usage;
        },
        .inspect => |request| try cli_inspect.inspect(io, gpa, request),
        .dequantize => |request| try cli_dequantize.print_row(io, gpa, request),
        // `check` writes the line that names the capture file it refused on, and an error that
        // reaches `main` writes Zig's report at the start of standard error, on top of that line.
        // So this command answers the status instead of the error.
        .forward => |request| {
            cli_forward.check(io, gpa, request) catch return exit_status_failure;
        },
        .tokens => |request| {
            cli_forward.print_tokens(io, gpa, request) catch return exit_status_failure;
        },
    }
    return 0; // the command ran, and wrote its own answer to standard output
}

/// The usage lines, one per command, in one write flushed here so the answer is out before the
/// process exits.
fn write_usage(out: *Writer) !void {
    try out.writeAll(usage_message);
    try out.flush(); // flushed before the exit, or the line is lost
}

/// The command to run for `arguments` — the command line with its program name removed. The count
/// picks the command between `inspect` (2 or 3 entries) and `dequantize` (4), so a list of the
/// wrong length is never read for their content. `forward` takes 3 and 4, the same two counts, so
/// its name is read first and its own parser checks the count: a list of 3 starting `inspect` is
/// still the metadata dump and a list of 4 starting `dequantize` is still the row. The names come
/// next and the row number last, so a malformed list is answered before any number is read.
/// There are no assertions here on purpose: every claim these functions could make is about a
/// caller-supplied list that already has a
/// documented answer (`.usage`), and asserting it would turn a refusal into a panic — including
/// the row number, whose unparseable spellings (`-1`, `0x10`, a leading space, a value past
/// `maxInt(u64)`) are `.usage` for that same reason rather than an error to report.
fn parse_args(arguments: []const []const u8) Action {
    if (arguments.len > 0 and std.mem.eql(u8, arguments[0], command_forward)) {
        return parse_forward(arguments); // the name is read before any count is
    }
    if (arguments.len == argument_count_inspect or
        arguments.len == argument_count_inspect_metadata) return parse_inspect(arguments);
    if (arguments.len == argument_count_dequantize) return parse_dequantize(arguments);
    return .usage; // 0, 1 or 5 entries, or 3 whose last entry is not the flag
}

/// The `inspect` request for a list of 2 or 3 entries: the command's name, the path, and in the
/// last slot the metadata flag when the list has room for one. The path stays the caller's own
/// bytes, a view `open` reads while it opens the shards: nothing here copies or frees it. A third
/// entry that is not the flag spells no command, so `inspect a.gguf b.gguf` and
/// `inspect --metadata a.gguf` both stay usage.
fn parse_inspect(arguments: []const []const u8) Action {
    if (!std.mem.eql(u8, arguments[0], command_inspect)) return .usage; // another command's name
    if (arguments[1].len == 0) return .usage; // an empty path names no file
    if (arguments.len == argument_count_inspect) {
        return .{ .inspect = .{ .path = arguments[1], .metadata = false } };
    }
    if (!std.mem.eql(u8, arguments[2], flag_metadata)) return .usage; // the flag spells itself
    return .{ .inspect = .{ .path = arguments[1], .metadata = true } };
}

/// The `dequantize` request for a list of 4 entries: the command's name, the model, the tensor and
/// the row. The two refusals come before the row is read, so an empty name answers before a row
/// that is not a number. `parseInt` is taken at its word: it refuses a minus sign, a radix prefix,
/// a leading space and a value past `u64`, and all of those are `.usage`.
fn parse_dequantize(arguments: []const []const u8) Action {
    if (!std.mem.eql(u8, arguments[0], command_dequantize)) return .usage; // another command's name
    // One of the two names is empty.
    if (arguments[1].len == 0 or arguments[2].len == 0) return .usage;
    const row: u64 = std.fmt.parseInt(u64, arguments[3], 10) catch return .usage;
    return .{ .dequantize = .{ .path = arguments[1], .name = arguments[2], .row = row } };
}

/// The `forward` request. A line of one or two entries asks for the head's answer and names no
/// capture. A line of 3 or 4 is the comparison: the command's name, the `--check` mode, the
/// reference directory, and in the last slot the JSON flag when the list has room. There the
/// mode is required and spelled itself, so `forward --json --check dir` — the flag in the mode's
/// place — is usage, and so is an empty directory. No model is on the line: `cli/forward.zig` names
/// the one the reference was captured on.
fn parse_forward(arguments: []const []const u8) Action {
    if (arguments.len == argument_count_tokens) return .{ .tokens = .{ .json = false } };
    if (arguments.len == argument_count_tokens_json) {
        if (!std.mem.eql(u8, arguments[1], flag_json)) return .usage; // the flag spells itself
        return .{ .tokens = .{ .json = true } };
    }
    if (arguments.len != argument_count_forward and
        arguments.len != argument_count_forward_json) return .usage; // 2 or 5 entries spell nothing
    if (!std.mem.eql(u8, arguments[1], flag_check)) return .usage; // the mode, or another word
    if (arguments[2].len == 0) return .usage; // an empty directory names no directory
    if (arguments.len == argument_count_forward) {
        return .{ .forward = .{ .reference = arguments[2], .json = false } };
    }
    if (!std.mem.eql(u8, arguments[3], flag_json)) return .usage; // the flag spells itself
    return .{ .forward = .{ .reference = arguments[2], .json = true } };
}

// ---------------------------------------------------------------------------
// Tests: every argument list here is a literal array of `[]const u8`, and the only paths handed to
// a command are ones no operating system has, so nothing reads a model. `run` writes the usage
// lines to standard error, which is why those calls answer with an exit status rather than with
// text; the one test that reads the text back does it through a writer over a file of its own.
// ---------------------------------------------------------------------------

test "no arguments, a bare program name and an unknown command each answer exit status 2" {
    const want: u8 = 2; // units: exit status; the same value `exit_status_usage` names
    // The three front-end cases, in the order the process can meet them: a command line with no
    // entries at all (no program name to remove), one with nothing but the name, and one whose
    // first entry after the name is not a command. None of them crashes, and none of them is an
    // error to report: each returns.
    const empty: []const []const u8 = &.{};
    const only_name: []const []const u8 = &.{"app"};
    const unknown: []const []const u8 = &.{ "app", "frobnicate", "model.gguf" };
    // A name too many: the list is neither command's, and the extra entry is never read.
    const too_many: []const []const u8 = &.{ "app", "inspect", "model.gguf", "extra" };

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    try std.testing.expectEqual(want, try run(io, std.testing.allocator, empty));
    try std.testing.expectEqual(want, try run(io, std.testing.allocator, only_name));
    try std.testing.expectEqual(want, try run(io, std.testing.allocator, unknown));
    try std.testing.expectEqual(want, try run(io, std.testing.allocator, too_many));
}

test "the usage answer is every command line, in full" {
    var captured: std.ArrayList(u8) = .empty;
    try captured.ensureTotalCapacity(std.testing.allocator, 256); // room for the three lines
    var out: Writer = Writer.fromArrayList(&captured);
    try write_usage(&out);
    var written: std.ArrayList(u8) = Writer.toArrayList(&out);

    // Every command, each with the arguments it takes, and a newline that ends the last line.
    try std.testing.expectEqualStrings(
        "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
            "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n" ++
            "       app forward --check <path-to-reference-dir> [--json]\n" ++
            "       app forward [--json]\n",
        written.items,
    );
    written.deinit(std.testing.allocator);
}

test "the usage lines are in the file they are written to, not still in the buffer" {
    // The sink the command actually answers through: a `File.Writer` keeps what it is handed in
    // its caller's buffer until something flushes it, and an `ArrayList` writer needs no flush at
    // all, so only a real file shows whether `write_usage` pushed the lines out. The buffer is
    // exactly as long as the message, so nothing drains before the flush either.
    const usage_file_name: []const u8 = "usage.txt";

    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var file: std.Io.File = try tmp.dir.createFile(io, usage_file_name, .{});
    defer file.close(io);

    var buffer: [usage_message.len]u8 = undefined;
    var out: std.Io.File.Writer = .init(file, io, &buffer);
    try write_usage(&out.interface);

    const written: []u8 = try tmp.dir.readFileAlloc(
        io,
        usage_file_name,
        std.testing.allocator,
        .limited(4096),
    );
    defer std.testing.allocator.free(written);

    // The fixture's own shape, counted in the file rather than in the constant: all four lines,
    // whole.
    try std.testing.expectEqual(@as(u64, 211), @as(u64, written.len));
    try std.testing.expectEqualStrings(usage_message, written);
}

test "a well-formed command whose path names no file is a failure, not a usage answer" {
    // One call per command, both lists well-formed, so the answer is the file's own: exit status 2
    // is reserved for a list that names no command. `dequantize`'s call says its arm reaches
    // `print_row` and not `inspect`, which would answer the same error for the same reason.
    var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    try std.testing.expectError(
        error.FileNotFound,
        run(io, std.testing.allocator, &.{ "app", "inspect", "no-such-model.gguf" }),
    );
    try std.testing.expectError(
        error.FileNotFound,
        run(
            io,
            std.testing.allocator,
            &.{ "app", "dequantize", "no-such-model.gguf", "blk.0.attn_gate.weight", "12" },
        ),
    );
}

test "inspect with a path is the inspect command, and its path is the caller's own bytes" {
    const arguments = [_][]const u8{ "inspect", "models/IQ3_S/model-00001-of-00002.gguf" };
    const action: Action = parse_args(&arguments);
    const wanted: []const u8 = "models/IQ3_S/model-00001-of-00002.gguf";
    try std.testing.expectEqualStrings(wanted, action.inspect.path);
    // Not a copy: the answer is the caller's own bytes, which `open` reads while it opens shards.
    const path: []const u8 = action.inspect.path;
    try std.testing.expectEqual(@intFromPtr(arguments[1].ptr), @intFromPtr(path.ptr));

    // The shortest path this accepts, and a file literally named `inspect`: a parser that matched
    // the command against both slots, or that refused a path shorter than some guess, gets one of
    // these wrong.
    const shortest = [_][]const u8{ "inspect", "m.gguf" };
    try std.testing.expectEqualStrings("m.gguf", parse_args(&shortest).inspect.path);
    const named = [_][]const u8{ "inspect", "inspect" };
    try std.testing.expectEqualStrings("inspect", parse_args(&named).inspect.path);
}

test "no arguments, a bare inspect, and an unknown command are all usage" {
    // Nine lists, each answered `.usage`. The wrong counts (0, 1 and 5) pin the count guard at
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
    // A guard that reads content rather than position, at its boundary: "" is no path at all,
    // "x" is one.
    const empty = [_][]const u8{ "inspect", "" };
    try std.testing.expectEqual(Action.usage, parse_args(&empty));
    const one_byte = [_][]const u8{ "inspect", "x" };
    try std.testing.expectEqualStrings("x", parse_args(&one_byte).inspect.path);

    // `--metadata` is the only entry this CLI reads for its content, and only in the third slot,
    // so `--help` in the path's slot is a path-shaped argument and stays one: `open` answers it
    // with a file error (`FileNotFound`, exit 1), which is a different answer from the usage line
    // and status 2 that a malformed *argument list* gets.
    const flag = [_][]const u8{ "inspect", "--help" };
    try std.testing.expectEqualStrings("--help", parse_args(&flag).inspect.path);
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

test "the metadata flag is read for its content, and anything else in its slot is usage" {
    // The flag in its own slot: the path stays the caller's own bytes, and the flag is remembered.
    const flag: []const []const u8 = &.{ "inspect", "m.gguf", "--metadata" };
    const action: Action = parse_args(flag);
    try std.testing.expectEqual(true, action.inspect.metadata);
    try std.testing.expectEqualStrings("m.gguf", action.inspect.path);
    try std.testing.expectEqual(@intFromPtr(flag[1].ptr), @intFromPtr(action.inspect.path.ptr));

    // No third entry: the flag is false, so the plain report is the one asked for.
    const plain: []const []const u8 = &.{ "inspect", "m.gguf" };
    try std.testing.expectEqual(false, parse_args(plain).inspect.metadata);

    // Six lists on the flag's count, each answered `.usage`: another command with the flag, a
    // second path where the flag belongs, and four near-miss spellings of the flag.
    const wrong_name: []const []const u8 = &.{ "show", "m.gguf", "--metadata" };
    const two_paths: []const []const u8 = &.{ "inspect", "a.gguf", "b.gguf" };
    const one_dash: []const []const u8 = &.{ "inspect", "m.gguf", "-metadata" };
    const misspelled: []const []const u8 = &.{ "inspect", "m.gguf", "--meta" };
    const empty_path: []const []const u8 = &.{ "inspect", "", "--metadata" };
    const four: []const []const u8 = &.{ "inspect", "m.gguf", "--metadata", "extra" };
    const refused = [_][]const []const u8{
        wrong_name, two_paths, one_dash, misspelled, empty_path, four,
    };
    for (refused) |list| {
        try std.testing.expectEqual(Action.usage, parse_args(list));
    }

    // The flag in the *path's* slot: the path is what the count reserves a slot for, and a list
    // whose third entry is a path is not `inspect --metadata`, so the whole list is usage.
    const leading: []const []const u8 = &.{ "inspect", "--metadata", "m.gguf" };
    try std.testing.expectEqual(Action.usage, parse_args(leading));
}

test "a forward line with no mode asks for the head's top tokens, with or without the JSON flag" {
    switch (parse_args(&.{"forward"})) {
        .tokens => |request| try std.testing.expectEqual(false, request.json),
        else => return std.testing.expectEqualStrings("forward alone", "not a tokens answer"),
    }
    switch (parse_args(&.{ "forward", "--json" })) {
        .tokens => |request| try std.testing.expectEqual(true, request.json),
        else => return std.testing.expectEqualStrings("forward --json", "not a tokens answer"),
    }
    // A second word that is not the flag, and a mode word with no directory, spell nothing.
    try std.testing.expectEqualStrings("usage", switch (parse_args(&.{ "forward", "--check" })) {
        .usage => "usage",
        else => "not usage",
    });
    const with_mode: Action = parse_args(&.{ "forward", "--json", "--check" });
    try std.testing.expectEqualStrings("usage", switch (with_mode) {
        .usage => "usage",
        else => "not usage",
    });
}

test "a forward line asks for the comparison, with the directory it names" {
    // The two shapes of the command: the reference directory alone, and the same with the JSON
    // flag; then every near miss, each of which answers usage without opening a file.
    switch (parse_args(&.{ "forward", "--check", "ref" })) {
        .forward => |request| {
            try std.testing.expectEqualStrings("ref", request.reference);
            try std.testing.expectEqual(false, request.json);
        },
        else => return std.testing.expect(false), // this list spells the command
    }
    switch (parse_args(&.{ "forward", "--check", "ref", "--json" })) {
        .forward => |request| {
            try std.testing.expectEqualStrings("ref", request.reference);
            try std.testing.expectEqual(true, request.json);
        },
        else => return std.testing.expect(false),
    }
    const near_misses = [_][]const []const u8{
        &.{ "forward", "ref" }, // the mode missing
        &.{ "check", "ref" }, // another word in the command's place
        &.{ "forward", "--json", "--check", "ref" }, // the flag in the mode's place
        &.{ "forward", "--check", "" }, // an empty directory names no directory
        &.{ "forward", "--check" }, // the directory missing
        &.{ "forward", "--check", "ref", "--jsonx" }, // a flag spelled wrong
        &.{ "forward", "--check", "ref", "--json", "more" }, // one entry too many
        &.{ "inspect", "--check", "ref" }, // another command's name in a list of 3
    };
    for (near_misses) |arguments| {
        switch (parse_args(arguments)) {
            .usage => {},
            else => return std.testing.expect(false), // this list is a near miss above
        }
    }
}

test "a reference directory that is not there answers exit status 1, and is not usage" {
    // The list parses, so the answer is the command's own failure and not exit status 2: the
    // directory is the one path this command reads, and no model is opened to get to it. `run`
    // answers the status rather than handing the reader's error to `main`, which is what keeps the
    // refusal line the command printed the only thing on standard error. Both shapes of the
    // command answer it: the JSON flag changes the report, not the exit status.
    const want: u8 = 1; // units: exit status; `exit_status_failure`, spelled as the number
    try std.testing.expectEqual(
        want,
        try run(std.testing.io, std.testing.allocator, &.{ "app", "forward", "--check", "nope" }),
    );
    try std.testing.expectEqual(
        want,
        try run(
            std.testing.io,
            std.testing.allocator,
            &.{ "app", "forward", "--check", "nope", "--json" },
        ),
    );
}
