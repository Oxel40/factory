//! TigerStyle static analyzer: the measuring instrument behind the static fitness functions.
//!
//! Usage: analyzer <file.zig>...
//!
//! Parses every file with std.zig.Ast and prints one JSON report on stdout. The report holds
//! raw measurements only. Thresholds live in fitness/manifest.json and are applied by
//! fitness/run.sh, so tightening a threshold never requires touching this program.

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;

/// Put a limit on everything: inputs beyond these bounds are rejected, not processed slowly.
const files_max = 4096;
const file_size_max = 4 * 1024 * 1024;
const lines_per_file_max = 1 << 20;

/// Functions shorter than this are excluded from assertion density, because one-line getters
/// would otherwise force meaningless assertions.
const density_lines_min = 5;

const Function = struct {
    file: []const u8,
    name: []const u8,
    line: u32,
    lines: u32,
    asserts: u32,
    recursive: bool,
};

const FileStats = struct {
    path: []const u8,
    lines: u32,
    line_length_max: u32,
    line_length_max_line: u32,
    todos: u32,
    usizes: u32,
    tests: u32,
    parse_errors: u32,
};

const Summary = struct {
    files: u32,
    functions: u32,
    tests: u32,
    loc: u32,
    fn_lines_max: u32,
    line_length_max: u32,
    asserts: u32,
    assert_density: ?f64,
    density_functions: u32,
    recursive_fns: u32,
    usize_count: u32,
    todo_count: u32,
    parse_errors: u32,
};

const Report = struct {
    summary: Summary,
    files: []const FileStats,
    functions: []const Function,
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    assert(args.len >= 1);
    if (args.len > files_max + 1) {
        std.debug.print("analyzer: at most {d} files\n", .{files_max});
        std.process.exit(2);
    }

    var files: std.ArrayList(FileStats) = .empty;
    var functions: std.ArrayList(Function) = .empty;
    for (args[1..]) |path| {
        try analyze_file(arena, io, path, &files, &functions);
    }
    assert(files.items.len == args.len - 1);

    const report: Report = .{
        .summary = summarize(files.items, functions.items),
        .files = files.items,
        .functions = functions.items,
    };

    var buffer: [4096]u8 = undefined;
    var file_writer: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const writer = &file_writer.interface;
    try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, writer);
    try writer.writeByte('\n');
    try writer.flush();
}

fn analyze_file(
    arena: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    files: *std.ArrayList(FileStats),
    functions: *std.ArrayList(Function),
) !void {
    assert(path.len > 0);
    const source = try std.Io.Dir.cwd().readFileAllocOptions(
        io,
        path,
        arena,
        .limited(file_size_max),
        .of(u8),
        0,
    );
    const tree = try Ast.parse(arena, source, .{});
    const line_starts = try line_table(arena, source);

    var stats = scan_lines(path, source);
    stats.parse_errors = @intCast(tree.errors.len);
    stats.usizes = count_identifier(&tree, "usize");

    stats.tests = count_tag(&tree, .test_decl);
    const spans = try collect_spans(arena, &tree);
    for (spans) |span| {
        try functions.append(arena, analyze_function(&tree, span, spans, path, line_starts));
    }
    assert(stats.lines == line_starts.len);
    try files.append(arena, stats);
}

/// The token range of one fn_decl. Sorted by `first` so nested functions can be found by
/// binary search.
const Span = struct {
    node: Ast.Node.Index,
    first: Ast.TokenIndex,
    last: Ast.TokenIndex,

    fn less_than(_: void, a: Span, b: Span) bool {
        return a.first < b.first;
    }
};

/// Every fn_decl in the tree, sorted by first token.
fn collect_spans(arena: std.mem.Allocator, tree: *const Ast) ![]const Span {
    var spans: std.ArrayList(Span) = .empty;
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        if (tree.nodeTag(node) != .fn_decl) continue;
        try spans.append(arena, .{
            .node = node,
            .first = tree.firstToken(node),
            .last = tree.lastToken(node),
        });
    }
    std.mem.sort(Span, spans.items, {}, Span.less_than);
    assert(spans.items.len <= tree.nodes.len);
    return spans.items;
}

fn count_tag(tree: *const Ast, tag: Ast.Node.Tag) u32 {
    var count: u32 = 0;
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        if (tree.nodeTag(node) == tag) count += 1;
    }
    assert(count <= tree.nodes.len);
    return count;
}

/// Measures one function, excluding functions nested inside it (methods of a struct returned by
/// a generic function), which are measured on their own. Otherwise `fn RingBuffer(...) type`
/// would count every method's lines and assertions as its own.
fn analyze_function(
    tree: *const Ast,
    span: Span,
    spans: []const Span,
    path: []const u8,
    line_starts: []const u32,
) Function {
    assert(tree.nodeTag(span.node) == .fn_decl);
    var buffer: [1]Ast.Node.Index = undefined;
    const name_token = tree.fullFnProto(&buffer, span.node).?.name_token.?;
    const name = tree.tokenSlice(name_token);
    assert(span.first <= name_token);
    assert(name_token < span.last);

    var asserts: u32 = 0;
    var recursive = false;
    var lines_nested: u32 = 0;
    var token = name_token + 1;
    while (token < span.last) : (token += 1) {
        if (span_starting_at(spans, token)) |nested| {
            assert(nested.last <= span.last);
            lines_nested += lines_spanned(tree, line_starts, nested.first, nested.last);
            token = nested.last;
            continue;
        }
        if (tree.tokenTag(token) != .identifier) continue;
        if (tree.tokenTag(token + 1) != .l_paren) continue;
        const callee = tree.tokenSlice(token);
        if (std.mem.eql(u8, callee, "assert")) asserts += 1;
        if (std.mem.eql(u8, callee, name)) recursive = true;
    }

    const lines_total = lines_spanned(tree, line_starts, span.first, span.last);
    assert(lines_nested < lines_total);
    return .{
        .file = path,
        .name = name,
        .line = line_of(line_starts, tree.tokenStart(span.first)) + 1,
        .lines = lines_total - lines_nested,
        .asserts = asserts,
        .recursive = recursive,
    };
}

fn lines_spanned(
    tree: *const Ast,
    line_starts: []const u32,
    first: Ast.TokenIndex,
    last: Ast.TokenIndex,
) u32 {
    assert(first <= last);
    const line_first = line_of(line_starts, tree.tokenStart(first));
    const line_last = line_of(line_starts, tree.tokenStart(last));
    assert(line_first <= line_last);
    return line_last - line_first + 1;
}

/// Binary search for the fn_decl whose first token is `token`.
fn span_starting_at(spans: []const Span, token: Ast.TokenIndex) ?Span {
    var low: usize = 0;
    var high: usize = spans.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (spans[middle].first == token) return spans[middle];
        if (spans[middle].first < token) low = middle + 1 else high = middle;
    }
    assert(low <= spans.len);
    return null;
}

fn scan_lines(path: []const u8, source: []const u8) FileStats {
    var stats: FileStats = .{
        .path = path,
        .lines = 0,
        .line_length_max = 0,
        .line_length_max_line = 0,
        .todos = 0,
        .usizes = 0,
        .tests = 0,
        .parse_errors = 0,
    };
    var iterator = std.mem.splitScalar(u8, source, '\n');
    while (iterator.next()) |line| {
        stats.lines += 1;
        assert(stats.lines <= lines_per_file_max);
        const length: u32 = @intCast(std.unicode.utf8CountCodepoints(line) catch line.len);
        if (length > stats.line_length_max) {
            stats.line_length_max = length;
            stats.line_length_max_line = stats.lines;
        }
        if (contains_marker(line)) stats.todos += 1;
    }
    assert(stats.lines >= 1);
    return stats;
}

fn contains_marker(line: []const u8) bool {
    // Concatenated at comptime so this file does not count its own markers.
    const markers = [_][]const u8{ "TO" ++ "DO", "FIX" ++ "ME", "X" ++ "XX" };
    comptime assert(markers.len == 3);
    for (markers) |marker| {
        assert(marker.len > 0);
        if (std.mem.find(u8, line, marker) != null) return true;
    }
    return false;
}

fn count_identifier(tree: *const Ast, identifier: []const u8) u32 {
    assert(identifier.len > 0);
    var count: u32 = 0;
    var token: Ast.TokenIndex = 0;
    while (token < tree.tokens.len) : (token += 1) {
        if (tree.tokenTag(token) != .identifier) continue;
        if (std.mem.eql(u8, tree.tokenSlice(token), identifier)) count += 1;
    }
    assert(count <= tree.tokens.len);
    return count;
}

/// Returns the byte offset at which each line starts. Line i (0-based) starts at result[i].
fn line_table(arena: std.mem.Allocator, source: []const u8) ![]const u32 {
    assert(source.len <= file_size_max);
    var starts: std.ArrayList(u32) = .empty;
    try starts.append(arena, 0);
    for (source, 0..) |byte, offset| {
        if (byte == '\n') try starts.append(arena, @intCast(offset + 1));
    }
    assert(starts.items.len <= lines_per_file_max);
    return starts.items;
}

/// Returns the 0-based line containing `offset`, by binary search over the line table.
fn line_of(line_starts: []const u32, offset: u32) u32 {
    assert(line_starts.len > 0);
    assert(line_starts[0] == 0);
    var low: usize = 0;
    var high: usize = line_starts.len;
    // Invariant: line_starts[low] <= offset, and offset < line_starts[high] when high < len.
    while (high - low > 1) {
        const middle = low + (high - low) / 2;
        if (line_starts[middle] <= offset) low = middle else high = middle;
    }
    assert(line_starts[low] <= offset);
    return @intCast(low);
}

fn summarize(files: []const FileStats, functions: []const Function) Summary {
    var summary = std.mem.zeroes(Summary);
    summary.files = @intCast(files.len);
    summary.functions = @intCast(functions.len);
    for (files) |file| {
        summary.tests += file.tests;
        summary.loc += file.lines;
        summary.line_length_max = @max(summary.line_length_max, file.line_length_max);
        summary.usize_count += file.usizes;
        summary.todo_count += file.todos;
        summary.parse_errors += file.parse_errors;
    }
    var density_asserts: u32 = 0;
    for (functions) |function| {
        summary.fn_lines_max = @max(summary.fn_lines_max, function.lines);
        summary.asserts += function.asserts;
        if (function.recursive) summary.recursive_fns += 1;
        if (function.lines >= density_lines_min) {
            summary.density_functions += 1;
            density_asserts += function.asserts;
        }
    }
    if (summary.density_functions > 0) {
        const numerator: f64 = @floatFromInt(density_asserts);
        const denominator: f64 = @floatFromInt(summary.density_functions);
        summary.assert_density = numerator / denominator;
    }
    assert(summary.recursive_fns <= summary.functions);
    assert(summary.density_functions <= summary.functions);
    return summary;
}

test "line_of finds the line containing an offset" {
    const starts = [_]u32{ 0, 4, 10 };
    try std.testing.expectEqual(@as(u32, 0), line_of(&starts, 0));
    try std.testing.expectEqual(@as(u32, 0), line_of(&starts, 3));
    try std.testing.expectEqual(@as(u32, 1), line_of(&starts, 4));
    try std.testing.expectEqual(@as(u32, 2), line_of(&starts, 99));
}

test "analyze_function counts asserts and detects direct recursion" {
    const source =
        \\fn walk(n: u32) u32 {
        \\    assert(n < 10);
        \\    if (n == 0) return 0;
        \\    return walk(n - 1);
        \\}
    ;
    var tree = try Ast.parse(std.testing.allocator, source, .{});
    defer tree.deinit(std.testing.allocator);
    const functions = try analyze_source(std.testing.allocator, &tree);
    defer std.testing.allocator.free(functions);
    try std.testing.expectEqual(@as(usize, 1), functions.len);
    try std.testing.expectEqual(@as(u32, 1), functions[0].asserts);
    try std.testing.expect(functions[0].recursive);
}

test "analyze_function excludes nested methods from the outer function" {
    const source =
        \\fn Queue(comptime capacity: u32) type {
        \\    assert(capacity > 0);
        \\    return struct {
        \\        count: u32 = 0,
        \\        fn push(self: *@This()) void {
        \\            assert(self.count < capacity);
        \\            self.count += 1;
        \\            assert(self.count <= capacity);
        \\        }
        \\    };
        \\}
    ;
    var tree = try Ast.parse(std.testing.allocator, source, .{});
    defer tree.deinit(std.testing.allocator);
    const functions = try analyze_source(std.testing.allocator, &tree);
    defer std.testing.allocator.free(functions);
    try std.testing.expectEqual(@as(usize, 2), functions.len);
    try std.testing.expectEqualStrings("Queue", functions[0].name);
    try std.testing.expectEqual(@as(u32, 6), functions[0].lines);
    try std.testing.expectEqual(@as(u32, 1), functions[0].asserts);
    try std.testing.expectEqualStrings("push", functions[1].name);
    try std.testing.expectEqual(@as(u32, 5), functions[1].lines);
    try std.testing.expectEqual(@as(u32, 2), functions[1].asserts);
}

/// Test helper: measures every function in an already parsed tree.
fn analyze_source(gpa: std.mem.Allocator, tree: *const Ast) ![]Function {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const line_starts = try line_table(arena, tree.source);
    const spans = try collect_spans(arena, tree);
    const functions = try gpa.alloc(Function, spans.len);
    for (spans, functions) |span, *function| {
        function.* = analyze_function(tree, span, spans, "x.zig", line_starts);
    }
    assert(functions.len == spans.len);
    return functions;
}

test "contains_marker" {
    try std.testing.expect(contains_marker("// TO" ++ "DO: later"));
    try std.testing.expect(!contains_marker("const todo_list = 1;"));
}
