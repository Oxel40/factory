//! Vacuous assertions: asserts that can never fire, because they compare a value with itself.
//!
//! TigerStyle asks for assertions that catch a wrong program. These four shapes catch nothing, and
//! they recur in review (T-004, T-005, T-007, T-008, T-009), so they are measured here instead of
//! being found by hand:
//!
//! - `constant_only`: both sides are literals and `maxInt`/`minInt` of a primitive type,
//!   `assert(maxInt(u32) == 4_294_967_295)`.
//! - `own_definition`: one side is a constant and the other is, token for token, the expression
//!   that defines it: `const total = a + b;` then `assert(total == a + b)`.
//! - `restated_assignment`: the assert repeats an assignment a few statements above it in the same
//!   block, `len = 0; assert(len == 0);`.
//! - `comptime_twin`: a runtime assert whose argument is, token for token, a `comptime` assert in
//!   the same file. The compiler already proved it.
//!
//! Matching is by tokens, without types or scopes, so it only flags what is plainly the same text.
//! An assert that compares with a *measured* literal (`assert(header_bytes == 24)`) is not flagged:
//! that is the fireable form the planner guidance asks for.

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;
const Tag = std.zig.Token.Tag;

pub const Shape = enum { constant_only, own_definition, restated_assignment, comptime_twin };

/// One vacuous assert: the token of its `assert` identifier, and why it can never fire.
pub const Hit = struct {
    token: Ast.TokenIndex,
    shape: Shape,
};

/// How many statements above an assert are searched for the assignment it restates.
const statements_back_max = 4;

/// Tokens of one bracketed argument list, an expression or a statement: `first` up to, not
/// including, `end`.
const Range = struct {
    first: Ast.TokenIndex,
    end: Ast.TokenIndex,
};

/// `const name = expression;`, as normalized text, and the block it is visible in: the range
/// of tokens inside its enclosing braces, or the whole file for a top-level constant.
const Definition = struct {
    name: []const u8,
    expression: []const u8,
    scope: Range,
};

/// One `assert(...)` call: its argument, and whether it is evaluated at compile time.
const Call = struct {
    token: Ast.TokenIndex,
    start: Ast.TokenIndex,
    argument: Range,
    comptime_context: bool,
};

/// Every vacuous assert in `tree`, in token order.
pub fn find(arena: std.mem.Allocator, tree: *const Ast) ![]const Hit {
    assert(tree.tokens.len > 0);
    const calls = try collect_calls(arena, tree);
    const definitions = try collect_definitions(arena, tree);
    var hits: std.ArrayList(Hit) = .empty;
    for (calls) |call| {
        const shape = try classify(arena, tree, call, calls, definitions) orelse continue;
        try hits.append(arena, .{ .token = call.token, .shape = shape });
    }
    assert(hits.items.len <= calls.len);
    return hits.items;
}

/// The first shape `call` has, or null when it can fire.
fn classify(
    arena: std.mem.Allocator,
    tree: *const Ast,
    call: Call,
    calls: []const Call,
    definitions: []const Definition,
) !?Shape {
    assert(call.argument.first <= call.argument.end);
    assert(call.start <= call.token);
    if (!call.comptime_context) {
        const argument = try text(arena, tree, call.argument);
        for (calls) |other| {
            if (!other.comptime_context) continue;
            if (std.mem.eql(u8, argument, try text(arena, tree, other.argument))) {
                return .comptime_twin;
            }
        }
    }
    const equal = top_level(tree, call.argument, .equal_equal) orelse return null;
    const left: Range = .{ .first = call.argument.first, .end = equal };
    const right: Range = .{ .first = equal + 1, .end = call.argument.end };
    if (left.first == left.end or right.first == right.end) return null;
    if (constant_only(tree, left) and constant_only(tree, right)) return .constant_only;
    const left_text = try text(arena, tree, left);
    const right_text = try text(arena, tree, right);
    if (defines(definitions, call.token, left_text, right_text)) return .own_definition;
    if (defines(definitions, call.token, right_text, left_text)) return .own_definition;
    if (try restates(arena, tree, call.start, left_text, right_text)) return .restated_assignment;
    return null;
}

/// Whether a `const name = expression;` visible at `token` has exactly this name and expression.
fn defines(
    definitions: []const Definition,
    token: Ast.TokenIndex,
    name: []const u8,
    expression: []const u8,
) bool {
    assert(name.len > 0);
    assert(expression.len > 0);
    for (definitions) |definition| {
        if (token <= definition.scope.first or token >= definition.scope.end) continue;
        if (!std.mem.eql(u8, definition.name, name)) continue;
        if (std.mem.eql(u8, definition.expression, expression)) return true;
    }
    return false;
}

/// Whether one of the few statements before `start`, in the same block, assigns `right` to
/// `left` (or `left` to `right`). The search stops at the block's opening brace.
fn restates(
    arena: std.mem.Allocator,
    tree: *const Ast,
    start: Ast.TokenIndex,
    left: []const u8,
    right: []const u8,
) !bool {
    assert(left.len > 0);
    assert(right.len > 0);
    var end: Ast.TokenIndex = start;
    for (0..statements_back_max) |_| {
        if (end == 0 or tree.tokenTag(end - 1) != .semicolon) return false;
        const statement = statement_before(tree, end - 1) orelse return false;
        end = statement.first;
        const equal = top_level(tree, statement, .equal) orelse continue;
        var target: Range = .{ .first = statement.first, .end = equal };
        // `const x: T = v;` assigns to `x`: skip the keyword, and drop the type annotation.
        const tag = tree.tokenTag(target.first);
        if (tag == .keyword_const or tag == .keyword_var) {
            target.first += 1;
            target.end = top_level(tree, target, .colon) orelse target.end;
        }
        if (target.first == target.end) continue;
        const assigned = try text(arena, tree, .{ .first = equal + 1, .end = statement.end });
        const name = try text(arena, tree, target);
        if (std.mem.eql(u8, name, left) and std.mem.eql(u8, assigned, right)) return true;
        if (std.mem.eql(u8, name, right) and std.mem.eql(u8, assigned, left)) return true;
    }
    return false;
}

/// The statement that ends at the semicolon `semicolon`: it begins after the previous
/// semicolon, opening brace or closing brace at its own depth. Null when it is not inside a
/// block (a container field or a top-level declaration).
fn statement_before(tree: *const Ast, semicolon: Ast.TokenIndex) ?Range {
    assert(tree.tokenTag(semicolon) == .semicolon);
    var depth: u32 = 0;
    var token: Ast.TokenIndex = semicolon;
    while (token > 0) {
        token -= 1;
        switch (tree.tokenTag(token)) {
            .r_paren, .r_bracket => depth += 1,
            .l_paren, .l_bracket => {
                if (depth == 0) return null;
                depth -= 1;
            },
            .semicolon, .l_brace, .r_brace => if (depth == 0) {
                assert(token < semicolon);
                return .{ .first = token + 1, .end = semicolon };
            },
            else => {},
        }
    }
    return null;
}

/// Whether every token of `range` is a literal, an operator, a bracket, or part of
/// `std.math.maxInt(T)`/`minInt(T)` or `@as(T, ...)` over a primitive integer type.
fn constant_only(tree: *const Ast, range: Range) bool {
    assert(range.first < range.end);
    assert(range.end <= tree.tokens.len);
    var literals: u32 = 0;
    for (range.first..range.end) |index| {
        const token: Ast.TokenIndex = @intCast(index);
        switch (tree.tokenTag(token)) {
            .number_literal, .char_literal => literals += 1,
            .identifier => {
                const name = tree.tokenSlice(token);
                if (std.mem.eql(u8, name, "maxInt") or std.mem.eql(u8, name, "minInt")) {
                    literals += 1;
                } else if (!constant_identifier(name)) return false;
            },
            .builtin => if (!std.mem.eql(u8, tree.tokenSlice(token), "@as")) return false,
            else => if (!operator(tree.tokenTag(token))) return false,
        }
    }
    return literals > 0;
}

/// Arithmetic and bitwise operators, brackets and the separators of a call.
fn operator(tag: Tag) bool {
    assert(tag != .invalid);
    const operators = [_]Tag{
        .plus,                              .minus,     .asterisk, .slash, .percent,
        .angle_bracket_angle_bracket_left,  .ampersand, .pipe,     .caret, .tilde,
        .angle_bracket_angle_bracket_right, .l_paren,   .r_paren,  .comma, .period,
    };
    comptime assert(operators.len == 15);
    for (operators) |candidate| {
        if (candidate == tag) return true;
    }
    return false;
}

/// `std`, `math`, and the primitive integer types: what a `maxInt` call is spelled with.
fn constant_identifier(name: []const u8) bool {
    assert(name.len > 0);
    assert(std.ascii.isAlphabetic(name[0]) or name[0] == '_' or name[0] == '@');
    if (std.mem.eql(u8, name, "std") or std.mem.eql(u8, name, "math")) return true;
    if (std.mem.eql(u8, name, "usize") or std.mem.eql(u8, name, "isize")) return true;
    if (name.len < 2 or (name[0] != 'u' and name[0] != 'i')) return false;
    for (name[1..]) |byte| {
        if (byte < '0' or byte > '9') return false;
    }
    return true;
}

/// The first token tagged `tag` at bracket depth zero inside `range`.
fn top_level(tree: *const Ast, range: Range, tag: Tag) ?Ast.TokenIndex {
    assert(range.first <= range.end);
    assert(range.end <= tree.tokens.len);
    var depth: u32 = 0;
    for (range.first..range.end) |index| {
        const token: Ast.TokenIndex = @intCast(index);
        const current = tree.tokenTag(token);
        if (current == .l_paren or current == .l_bracket or current == .l_brace) depth += 1;
        if (current == .r_paren or current == .r_bracket or current == .r_brace) {
            if (depth == 0) return null; // Unbalanced: not an expression of its own.
            depth -= 1;
        }
        if (depth == 0 and current == tag) return token;
    }
    return null;
}

/// The tokens of `range` joined by single spaces, so layout and comments never matter.
fn text(arena: std.mem.Allocator, tree: *const Ast, range: Range) ![]const u8 {
    assert(range.first <= range.end);
    assert(range.end <= tree.tokens.len);
    var bytes: std.ArrayList(u8) = .empty;
    for (range.first..range.end) |index| {
        if (index > range.first) try bytes.append(arena, ' ');
        try bytes.appendSlice(arena, tree.tokenSlice(@intCast(index)));
    }
    return bytes.items;
}

/// Every `assert(` and `std.debug.assert(` call, with its argument and compile-time context.
fn collect_calls(arena: std.mem.Allocator, tree: *const Ast) ![]const Call {
    assert(tree.tokens.len > 0);
    const blocks = try comptime_blocks(arena, tree);
    var calls: std.ArrayList(Call) = .empty;
    var token: Ast.TokenIndex = 1;
    while (token + 1 < tree.tokens.len) : (token += 1) {
        if (tree.tokenTag(token) != .identifier) continue;
        if (tree.tokenTag(token + 1) != .l_paren) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(token), "assert")) continue;
        if (tree.tokenTag(token - 1) == .keyword_fn) continue; // A declaration, not a call.
        const close = matching(tree, token + 1) orelse continue;
        var start: Ast.TokenIndex = token;
        if (token >= 4 and tree.tokenTag(token - 1) == .period) start = token - 4; // std.debug.
        const marked = start > 0 and tree.tokenTag(start - 1) == .keyword_comptime;
        try calls.append(arena, .{
            .token = token,
            .start = start,
            .argument = .{ .first = token + 2, .end = close },
            .comptime_context = marked or inside(blocks, token),
        });
    }
    assert(calls.items.len <= tree.tokens.len);
    return calls.items;
}

/// `const name = expression;` and `const name: T = expression;`, anywhere in the file, each with
/// the block it is declared in.
fn collect_definitions(arena: std.mem.Allocator, tree: *const Ast) ![]const Definition {
    assert(tree.tokens.len > 0);
    const file: Range = .{ .first = 0, .end = @intCast(tree.tokens.len) };
    var blocks: std.ArrayList(Range) = .empty; // The enclosing blocks, innermost last.
    var definitions: std.ArrayList(Definition) = .empty;
    var token: Ast.TokenIndex = 0;
    while (token + 2 < tree.tokens.len) : (token += 1) {
        switch (tree.tokenTag(token)) {
            .l_brace => {
                const close = matching(tree, token) orelse file.end;
                try blocks.append(arena, .{ .first = token, .end = close });
            },
            .r_brace => _ = blocks.pop(),
            else => {},
        }
        if (tree.tokenTag(token) != .keyword_const) continue;
        if (tree.tokenTag(token + 1) != .identifier) continue;
        const end = semicolon_after(tree, token + 2) orelse break;
        const declaration: Range = .{ .first = token + 2, .end = end };
        const equal = top_level(tree, declaration, .equal) orelse continue;
        if (equal + 1 == end) continue;
        try definitions.append(arena, .{
            .name = tree.tokenSlice(token + 1),
            .expression = try text(arena, tree, .{ .first = equal + 1, .end = end }),
            .scope = blocks.getLastOrNull() orelse file,
        });
    }
    assert(definitions.items.len <= tree.tokens.len);
    return definitions.items;
}

/// The first semicolon at or after `first`, or null when the file ends first.
fn semicolon_after(tree: *const Ast, first: Ast.TokenIndex) ?Ast.TokenIndex {
    assert(first < tree.tokens.len);
    for (first..tree.tokens.len) |index| {
        if (tree.tokenTag(@intCast(index)) == .semicolon) return @intCast(index);
    }
    return null;
}

/// The token ranges of `comptime { ... }` blocks.
fn comptime_blocks(arena: std.mem.Allocator, tree: *const Ast) ![]const Range {
    assert(tree.tokens.len > 0);
    var blocks: std.ArrayList(Range) = .empty;
    var token: Ast.TokenIndex = 0;
    while (token + 1 < tree.tokens.len) : (token += 1) {
        if (tree.tokenTag(token) != .keyword_comptime) continue;
        if (tree.tokenTag(token + 1) != .l_brace) continue;
        const close = matching(tree, token + 1) orelse continue;
        try blocks.append(arena, .{ .first = token + 1, .end = close });
    }
    assert(blocks.items.len <= tree.tokens.len);
    return blocks.items;
}

fn inside(ranges: []const Range, token: Ast.TokenIndex) bool {
    assert(token > 0);
    for (ranges) |range| {
        assert(range.first <= range.end);
        if (range.first < token and token < range.end) return true;
    }
    return false;
}

/// The bracket that closes the one at `open`, or null for unbalanced input.
fn matching(tree: *const Ast, open: Ast.TokenIndex) ?Ast.TokenIndex {
    const opening = tree.tokenTag(open);
    assert(opening == .l_paren or opening == .l_brace);
    const closing: Tag = if (opening == .l_paren) .r_paren else .r_brace;
    var depth: u32 = 0;
    var token: Ast.TokenIndex = open;
    while (token < tree.tokens.len) : (token += 1) {
        const tag = tree.tokenTag(token);
        if (tag == opening) depth += 1;
        if (tag == closing) {
            depth -= 1;
            if (depth == 0) return token;
        }
    }
    return null;
}

fn shapes_of(arena: std.mem.Allocator, source: [:0]const u8) ![]const Shape {
    const tree = try Ast.parse(arena, source, .{});
    assert(tree.errors.len == 0);
    const hits = try find(arena, &tree);
    const shapes = try arena.alloc(Shape, hits.len);
    for (hits, shapes) |hit, *shape| shape.* = hit.shape;
    return shapes;
}

test "each of the four shapes is found" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\const total: u64 = first + second;
        \\comptime {
        \\    assert(std.math.maxInt(u32) == 4_294_967_295);
        \\    assert(total == first + second);
        \\    assert(limit > 0);
        \\}
        \\fn reset(file: *File) void {
        \\    file.entries.len = 0;
        \\    file.tensors.len = 0;
        \\    assert(file.entries.len == 0);
        \\    assert(limit > 0);
        \\}
    ;
    const shapes = try shapes_of(arena_state.allocator(), source);
    try std.testing.expectEqualSlices(Shape, &.{
        .constant_only, .own_definition, .restated_assignment, .comptime_twin,
    }, shapes);
}

test "fireable asserts are not flagged" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\const header_bytes: u64 = 8 + 8 + 4 + 4;
        \\comptime {
        \\    assert(header_bytes == 24);
        \\    assert(@sizeOf(Header) == 24);
        \\}
        \\fn advance(self: *Cursor, count: u64) void {
        \\    const before = self.position;
        \\    self.position += count;
        \\    assert(self.position == before + count);
        \\    const length: u64 = self.limit();
        \\    other();
        \\    assert(length == self.bytes.len);
        \\    std.debug.assert(count <= length);
        \\}
        \\fn far(x: *u32) void {
        \\    x.* = 0;
        \\    a();
        \\    b();
        \\    c();
        \\    d();
        \\    assert(x.* == 0);
        \\}
    ;
    const shapes = try shapes_of(arena_state.allocator(), source);
    try std.testing.expectEqual(@as(usize, 0), shapes.len);
}

test "a constant of the same name in another block is not a definition" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn first() void {
        \\    const head: u64 = 13;
        \\    use(head);
        \\}
        \\fn second() void {
        \\    const head: u64 = write_head();
        \\    use(head);
        \\    assert(head == 13);
        \\}
    ;
    const shapes = try shapes_of(arena_state.allocator(), source);
    try std.testing.expectEqual(@as(usize, 0), shapes.len);
}

test "a restated const and the std.debug.assert spelling are found" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn f(a: u64) void {
        \\    const b: u64 = a * 2;
        \\    std.debug.assert(b == a * 2);
        \\}
    ;
    const shapes = try shapes_of(arena_state.allocator(), source);
    // `const b = a * 2;` is both a definition and the statement just above: the first shape
    // checked wins.
    try std.testing.expectEqualSlices(Shape, &.{.own_definition}, shapes);
}
