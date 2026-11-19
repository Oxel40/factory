//! Mutant generation for `fitness/mutate.sh`: small, plausible bugs on the lines a task changed.
//!
//! Usage: analyzer --mutants <file.zig> [<line>...]
//!
//! Prints one JSON object per mutant: `{"line":N,"lines":K,"operator":"...","text":"..."}`, where
//! `text` replaces the K source lines starting at line N (1-based; K is 1, or 2 for a swap). With
//! no lines given, every line is a candidate.
//!
//! Only product code is mutated: tokens inside a function body, outside `test` blocks, outside
//! `comptime` blocks and `/// Test helper` functions, and never on a line that holds an
//! `assert(`. Mutating an assert tests the assert, not the tests. The operators are the bugs the
//! evaluators planted by hand from T-004 to T-009:
//!
//! - `boundary`: `<` and `<=`, `>` and `>=` swapped.        - `negate`: `==` and `!=` swapped.
//! - `logic`: `and` and `or` swapped.                       - `boolean`: `true` and `false`.
//! - `arithmetic`: binary `+` and `-` swapped.
//! - `operand`: the right operand of a binary `+`/`-` dropped, `length - start` to `length`.
//! - `guard-delete`: an `if (...) return error.X;` line removed.
//! - `guard-swap`: two adjacent guard lines in the other order.
//! - `limit`: `pub const name: T = N;` becomes N + 1.

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;
const Tag = std.zig.Token.Tag;

/// More mutants than this in one file is a request to mutate generated code: refuse it.
const mutants_max = 4096;

pub const Mutant = struct {
    line: u32,
    lines: u32,
    operator: []const u8,
    text: []const u8,
};

/// One source file, with what generation needs to know about each line (0-based).
const Source = struct {
    tree: *const Ast,
    line_starts: []const u32,
    /// Whether a mutant may touch this line: inside product code, no assert, asked for.
    eligible: []const bool,
};

/// Every mutant of `tree` on the lines marked in `wanted` (0-based, one flag per line).
pub fn generate(
    arena: std.mem.Allocator,
    tree: *const Ast,
    line_starts: []const u32,
    wanted: []const bool,
) ![]const Mutant {
    assert(wanted.len == line_starts.len);
    assert(tree.errors.len == 0);
    const source: Source = .{
        .tree = tree,
        .line_starts = line_starts,
        .eligible = try eligible_lines(arena, tree, line_starts, wanted),
    };
    var mutants: std.ArrayList(Mutant) = .empty;
    for (0..tree.tokens.len) |index| {
        const token: Ast.TokenIndex = @intCast(index);
        if (!source.eligible[line_of_token(source, token)]) continue;
        try token_mutants(arena, source, token, &mutants);
        if (mutants.items.len > mutants_max) return error.TooManyMutants;
    }
    try guard_mutants(arena, source, &mutants);
    try limit_mutants(arena, tree, line_starts, wanted, &mutants);
    if (mutants.items.len > mutants_max) return error.TooManyMutants;
    return mutants.items;
}

/// What one token becomes, and the name of the operator that does it.
const Rule = struct {
    with: ?[]const u8,
    operator: []const u8,
};

/// The mutants of one token: an operator replaced, or a right operand dropped.
fn token_mutants(
    arena: std.mem.Allocator,
    source: Source,
    token: Ast.TokenIndex,
    mutants: *std.ArrayList(Mutant),
) !void {
    const tree = source.tree;
    assert(token < tree.tokens.len);
    const tag = tree.tokenTag(token);
    const rule: Rule = switch (tag) {
        .angle_bracket_left => .{ .with = "<=", .operator = "boundary" },
        .angle_bracket_left_equal => .{ .with = "<", .operator = "boundary" },
        .angle_bracket_right => .{ .with = ">=", .operator = "boundary" },
        .angle_bracket_right_equal => .{ .with = ">", .operator = "boundary" },
        .equal_equal => .{ .with = "!=", .operator = "negate" },
        .bang_equal => .{ .with = "==", .operator = "negate" },
        .keyword_and => .{ .with = "or", .operator = "logic" },
        .keyword_or => .{ .with = "and", .operator = "logic" },
        .plus => .{ .with = if (binary(tree, token)) "-" else null, .operator = "arithmetic" },
        .minus => .{ .with = if (binary(tree, token)) "+" else null, .operator = "arithmetic" },
        .identifier => .{ .with = boolean_flip(tree.tokenSlice(token)), .operator = "boolean" },
        else => .{ .with = null, .operator = "none" },
    };
    const with = rule.with orelse return;
    const operator = rule.operator;
    assert(operator.len > 0);
    const start = tree.tokenStart(token);
    const end = start + @as(u32, @intCast(tree.tokenSlice(token).len));
    try mutants.append(arena, try replaced(arena, source, start, end, with, operator));
    if ((tag == .plus or tag == .minus) and binary(tree, token)) {
        const last = operand_end(tree, token + 1) orelse return;
        const drop_end = tree.tokenStart(last) + @as(u32, @intCast(tree.tokenSlice(last).len));
        const drop_start = operator_start(tree, token);
        try mutants.append(arena, try replaced(arena, source, drop_start, drop_end, "", "operand"));
    }
}

/// The line of byte `start` with bytes `start..end` replaced by `with`, as a one-line mutant.
fn replaced(
    arena: std.mem.Allocator,
    source: Source,
    start: u32,
    end: u32,
    with: []const u8,
    operator: []const u8,
) !Mutant {
    assert(start <= end);
    const line = line_of(source.line_starts, start);
    const text = line_text(source, line);
    const first = source.line_starts[line];
    assert(end <= first + text.len); // A token never spans lines.
    const mutated = try std.mem.concat(arena, u8, &.{
        text[0 .. start - first], with, text[end - first ..],
    });
    return .{ .line = line + 1, .lines = 1, .operator = operator, .text = mutated };
}

/// Whether the `+` or `-` at `token` has a left operand, so it is not a negation.
fn binary(tree: *const Ast, token: Ast.TokenIndex) bool {
    assert(token < tree.tokens.len);
    assert(tree.tokenTag(token) != .eof);
    if (token == 0) return false;
    return switch (tree.tokenTag(token - 1)) {
        .identifier, .number_literal, .r_paren, .r_bracket, .period_asterisk => true,
        else => false,
    };
}

/// The last token of a simple right operand starting at `first`: a number, or a name with
/// fields (`self.bytes.len`). Null for anything followed by a call or an index, whose extent
/// the token stream does not show.
fn operand_end(tree: *const Ast, first: Ast.TokenIndex) ?Ast.TokenIndex {
    assert(first > 0);
    if (first >= tree.tokens.len) return null;
    const tag = tree.tokenTag(first);
    if (tag != .identifier and tag != .number_literal) return null;
    var last: Ast.TokenIndex = first;
    while (last + 2 < tree.tokens.len and tree.tokenTag(last + 1) == .period and
        tree.tokenTag(last + 2) == .identifier) : (last += 2)
    {}
    if (last + 1 < tree.tokens.len) {
        const next = tree.tokenTag(last + 1);
        if (next == .l_paren or next == .l_bracket) return null;
    }
    assert(last >= first);
    return last;
}

/// Where a dropped `+ operand` begins: at the space before the operator, when there is one.
fn operator_start(tree: *const Ast, token: Ast.TokenIndex) u32 {
    const start = tree.tokenStart(token);
    assert(start > 0); // A binary operator has a left operand before it.
    assert(start < tree.source.len);
    return if (tree.source[start - 1] == ' ') start - 1 else start;
}

fn boolean_flip(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    const flipped: ?[]const u8 = if (std.mem.eql(u8, name, "true"))
        "false"
    else if (std.mem.eql(u8, name, "false")) "true" else null;
    if (flipped) |with| assert(!std.mem.eql(u8, with, name));
    return flipped;
}

/// `if (...) return error.X;` lines: each one deleted, and each adjacent pair swapped.
fn guard_mutants(arena: std.mem.Allocator, source: Source, mutants: *std.ArrayList(Mutant)) !void {
    assert(source.eligible.len == source.line_starts.len);
    var previous_guard = false;
    for (0..source.line_starts.len) |index| {
        const line: u32 = @intCast(index);
        const guard = source.eligible[line] and is_guard(line_text(source, line));
        if (guard) {
            try mutants.append(arena, .{
                .line = line + 1,
                .lines = 1,
                .operator = "guard-delete",
                .text = "",
            });
        }
        if (guard and previous_guard) {
            const text = try std.mem.concat(arena, u8, &.{
                line_text(source, line), "\n", line_text(source, line - 1),
            });
            try mutants.append(arena, .{
                .line = line,
                .lines = 2,
                .operator = "guard-swap",
                .text = text,
            });
        }
        previous_guard = guard;
    }
    assert(mutants.items.len <= mutants_max + 2 * source.line_starts.len);
}

fn is_guard(text: []const u8) bool {
    const trimmed = std.mem.trim(u8, text, " \t");
    assert(trimmed.len <= text.len);
    if (!std.mem.startsWith(u8, trimmed, "if (")) return false;
    const end = std.mem.find(u8, trimmed, ";") orelse return false;
    assert(end < trimmed.len);
    return std.mem.find(u8, trimmed[0..end], ") return error.") != null;
}

/// `pub const name: T = N;` on a wanted line becomes `N + 1`: a limit one past where the tests
/// pin it.
fn limit_mutants(
    arena: std.mem.Allocator,
    tree: *const Ast,
    line_starts: []const u32,
    wanted: []const bool,
    mutants: *std.ArrayList(Mutant),
) !void {
    assert(wanted.len == line_starts.len);
    const pattern = [_]Tag{
        .keyword_pub,    .keyword_const, .identifier, .colon, .identifier, .equal,
        .number_literal, .semicolon,
    };
    const source: Source = .{ .tree = tree, .line_starts = line_starts, .eligible = wanted };
    var token: Ast.TokenIndex = 0;
    while (token + pattern.len <= tree.tokens.len) : (token += 1) {
        if (!tags_match(tree, token, &pattern)) continue;
        const literal = token + 6;
        assert(literal < tree.tokens.len);
        if (!wanted[line_of_token(source, literal)]) continue;
        const digits = try std.mem.replaceOwned(u8, arena, tree.tokenSlice(literal), "_", "");
        const value = std.fmt.parseInt(u64, digits, 0) catch continue; // Hex floats and such.
        if (value == std.math.maxInt(u64)) continue;
        const with = try std.fmt.allocPrint(arena, "{d}", .{value + 1});
        const start = tree.tokenStart(literal);
        const end = start + @as(u32, @intCast(tree.tokenSlice(literal).len));
        try mutants.append(arena, try replaced(arena, source, start, end, with, "limit"));
    }
}

/// Per line: whether a mutant may touch it. Wanted, inside a non-test function, and without an
/// assert on it.
fn eligible_lines(
    arena: std.mem.Allocator,
    tree: *const Ast,
    line_starts: []const u32,
    wanted: []const bool,
) ![]const bool {
    assert(wanted.len == line_starts.len);
    const eligible = try arena.alloc(bool, line_starts.len);
    @memset(eligible, false);
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        if (tree.nodeTag(node) != .fn_decl) continue;
        if (test_helper(tree, tree.firstToken(node))) continue;
        const first = line_of(line_starts, tree.tokenStart(tree.firstToken(node)));
        const last = line_of(line_starts, tree.tokenStart(tree.lastToken(node)));
        // The signature line holds no statement, and the closing brace none either.
        for (first + 1..last) |line| eligible[line] = wanted[line];
    }
    exclude(tree, line_starts, eligible);
    assert(eligible.len == wanted.len);
    return eligible;
}

/// Clears lines inside `test` and `comptime` blocks, and lines that call `assert`.
fn exclude(tree: *const Ast, line_starts: []const u32, eligible: []bool) void {
    assert(eligible.len == line_starts.len);
    var token: Ast.TokenIndex = 0;
    while (token < tree.tokens.len) : (token += 1) {
        const tag = tree.tokenTag(token);
        const block = tag == .keyword_test or
            (tag == .keyword_comptime and token + 1 < tree.tokens.len and
                tree.tokenTag(token + 1) == .l_brace);
        if (block) {
            const open = brace_after(tree, token) orelse continue;
            const close = matching_brace(tree, open) orelse continue;
            const first = line_of(line_starts, tree.tokenStart(token));
            const last = line_of(line_starts, tree.tokenStart(close));
            @memset(eligible[first .. last + 1], false);
        }
        if (tag == .identifier and std.mem.eql(u8, tree.tokenSlice(token), "assert")) {
            eligible[line_of(line_starts, tree.tokenStart(token))] = false;
        }
    }
    assert(token == tree.tokens.len);
}

/// Whether the doc comment of the declaration starting at `first` begins with "Test helper".
fn test_helper(tree: *const Ast, first: Ast.TokenIndex) bool {
    assert(first < tree.tokens.len);
    var token = first;
    while (token > 0 and tree.tokenTag(token - 1) == .doc_comment) token -= 1;
    if (token == first) return false;
    assert(tree.tokenTag(token) == .doc_comment);
    return std.mem.startsWith(u8, tree.tokenSlice(token), "/// Test helper");
}

fn brace_after(tree: *const Ast, token: Ast.TokenIndex) ?Ast.TokenIndex {
    assert(token < tree.tokens.len);
    var index = token;
    while (index < tree.tokens.len) : (index += 1) {
        if (tree.tokenTag(index) == .l_brace) return index;
        if (tree.tokenTag(index) == .semicolon) return null;
    }
    assert(index == tree.tokens.len);
    return null;
}

fn matching_brace(tree: *const Ast, open: Ast.TokenIndex) ?Ast.TokenIndex {
    assert(tree.tokenTag(open) == .l_brace);
    var depth: u32 = 0;
    var token = open;
    while (token < tree.tokens.len) : (token += 1) {
        switch (tree.tokenTag(token)) {
            .l_brace => depth += 1,
            .r_brace => {
                assert(depth > 0); // The scan starts at an opening brace.
                depth -= 1;
                if (depth == 0) return token;
            },
            else => {},
        }
    }
    return null;
}

fn tags_match(tree: *const Ast, start: Ast.TokenIndex, pattern: []const Tag) bool {
    assert(pattern.len > 0);
    assert(start + pattern.len <= tree.tokens.len);
    for (pattern, 0..) |tag, offset| {
        if (tree.tokenTag(start + @as(u32, @intCast(offset))) != tag) return false;
    }
    return true;
}

/// Line `line` (0-based) of the source, without its newline.
fn line_text(source: Source, line: u32) []const u8 {
    assert(line < source.line_starts.len);
    const text = source.tree.source;
    const start = source.line_starts[line];
    var end: usize = text.len;
    if (line + 1 < source.line_starts.len) end = source.line_starts[line + 1] - 1;
    assert(start <= end);
    return text[start..end];
}

fn line_of_token(source: Source, token: Ast.TokenIndex) u32 {
    return line_of(source.line_starts, source.tree.tokenStart(token));
}

fn line_of(line_starts: []const u32, offset: u32) u32 {
    assert(line_starts.len > 0);
    assert(line_starts[0] == 0);
    var low: usize = 0;
    var high: usize = line_starts.len;
    while (high - low > 1) {
        const middle = low + (high - low) / 2;
        if (line_starts[middle] <= offset) low = middle else high = middle;
    }
    return @intCast(low);
}

fn mutants_of(arena: std.mem.Allocator, source: [:0]const u8) ![]const Mutant {
    assert(source.len < std.math.maxInt(u32)); // Line starts are u32 offsets.
    const tree = try Ast.parse(arena, source, .{});
    var starts: std.ArrayList(u32) = .empty;
    try starts.append(arena, 0);
    for (source, 0..) |byte, offset| {
        if (byte == '\n') try starts.append(arena, @intCast(offset + 1));
    }
    assert(starts.items.len <= source.len + 1);
    const wanted = try arena.alloc(bool, starts.items.len);
    @memset(wanted, true);
    return generate(arena, &tree, starts.items, wanted);
}

test "operators, operands, guards and limits each produce their mutant" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\pub const count_max: u32 = 4_096;
        \\fn check(self: *C, count: u32) !u32 {
        \\    if (count > count_max) return error.TooMany;
        \\    if (count == 0) return error.Empty;
        \\    assert(count >= 1);
        \\    return self.length - self.start;
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    const expected = [_]struct { u32, []const u8, []const u8 }{
        .{ 3, "boundary", "    if (count >= count_max) return error.TooMany;" },
        .{ 4, "negate", "    if (count != 0) return error.Empty;" },
        .{ 6, "arithmetic", "    return self.length + self.start;" },
        .{ 6, "operand", "    return self.length;" },
        .{ 3, "guard-delete", "" },
        .{ 4, "guard-delete", "" },
        .{ 3, "guard-swap", "    if (count == 0) return error.Empty;\n" ++
            "    if (count > count_max) return error.TooMany;" },
        .{ 1, "limit", "pub const count_max: u32 = 4097;" },
    };
    try std.testing.expectEqual(expected.len, mutants.len);
    for (expected, mutants) |want, mutant| {
        try std.testing.expectEqual(want[0], mutant.line);
        try std.testing.expectEqualStrings(want[1], mutant.operator);
        try std.testing.expectEqualStrings(want[2], mutant.text);
    }
}

test "tests, comptime blocks, test helpers and unary minus are not mutated" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\comptime {
        \\    assert(1 < 2);
        \\}
        \\/// Test helper: builds a fixture.
        \\fn fixture(a: u32) bool {
        \\    return a < 2;
        \\}
        \\fn negative(a: i32) i32 {
        \\    return -a;
        \\}
        \\test "anything" {
        \\    try expect(fixture(1) == true);
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    try std.testing.expectEqual(@as(usize, 0), mutants.len);
}
