//! Vacuous assertions: asserts that can never fire, because they compare a value with itself or
//! restate a guard that already returned.
//!
//! TigerStyle asks for assertions that catch a wrong program. These six shapes catch nothing, and
//! they recur in review (T-004, T-005, T-007, T-008, T-009, T-037, T-100, T-101, T-102), so they
//! are measured here instead of being found by hand:
//!
//! - `constant_only`: both sides are literals and `maxInt`/`minInt` of a primitive type,
//!   `assert(maxInt(u32) == 4_294_967_295)`.
//! - `own_definition`: one side is a constant and the other is, token for token, the expression
//!   that defines it: `const total = a + b;` then `assert(total == a + b)`.
//! - `restated_assignment`: the assert repeats an assignment a few statements above it in the same
//!   block, `len = 0; assert(len == 0);`.
//! - `comptime_twin`: a runtime assert whose argument is, token for token, a `comptime` assert in
//!   the same file. The compiler already proved it.
//! - `fixed_length`: the `.len` of a parameter whose type is an array, `[N]T`, `*[N]T` or
//!   `*const [N]T`, compared with that same `N` inside its function. The type already says so.
//! - `guarded`: the assert is the exact complement of a guard a few statements above it in the
//!   same block, `if (count > limit) return error.TooMany;` then `assert(count <= limit);`, with
//!   no assignment to either side in between. The guard already returned on every other value.
//!   Only exact complements are matched: `if (n == 0) return` then `assert(n > 0)` is left alone,
//!   since it holds only for an unsigned `n`, and matching sees no types.
//!
//! Matching is by tokens, without types or scopes, so it only flags what is plainly the same text.
//! An assert that compares with a *measured* literal (`assert(header_bytes == 24)`) is not flagged:
//! that is the fireable form the planner guidance asks for.

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;
const Tag = std.zig.Token.Tag;

pub const Shape = enum {
    constant_only,
    own_definition,
    restated_assignment,
    comptime_twin,
    fixed_length,
    guarded,
};

/// One vacuous assert: the token of its `assert` identifier, and why it can never fire.
pub const Hit = struct {
    token: Ast.TokenIndex,
    shape: Shape,
};

/// How many statements above an assert are searched for the assignment it restates.
const statements_back_max = 4;

/// How many statements above an assert are searched for the guard it restates. Guards come in
/// a run at the top of a function, so this reaches further than an assignment does.
const guard_statements_back_max = 12;

/// The comparison operators, each with its complement (the comparison that holds exactly when it
/// does not) and its mirror (the same comparison with the operands swapped).
const Comparison = struct {
    tag: Tag,
    complement: Tag,
    mirror: Tag,
};

const less: Tag = .angle_bracket_left;
const greater: Tag = .angle_bracket_right;
const less_equal: Tag = .angle_bracket_left_equal;
const greater_equal: Tag = .angle_bracket_right_equal;

const comparisons = [_]Comparison{
    .{ .tag = .equal_equal, .complement = .bang_equal, .mirror = .equal_equal },
    .{ .tag = .bang_equal, .complement = .equal_equal, .mirror = .bang_equal },
    .{ .tag = less, .complement = greater_equal, .mirror = greater },
    .{ .tag = greater, .complement = less_equal, .mirror = less },
    .{ .tag = less_equal, .complement = greater, .mirror = greater_equal },
    .{ .tag = greater_equal, .complement = less, .mirror = less_equal },
};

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

/// A parameter declared with an array type, `name: [N]T`, `*[N]T` or `*const [N]T`, as the
/// normalized text of `N`, and the body of its function, where `name.len` is `N` by type.
const FixedParameter = struct {
    name: []const u8,
    length: []const u8,
    body: Range,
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
    const fixed = try collect_fixed_parameters(arena, tree);
    var hits: std.ArrayList(Hit) = .empty;
    for (calls) |call| {
        const shape = try classify(arena, tree, call, calls, definitions, fixed) orelse continue;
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
    fixed: []const FixedParameter,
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
    if (try guarded(arena, tree, call)) return .guarded;
    const equal = top_level(tree, call.argument, .equal_equal) orelse return null;
    const left: Range = .{ .first = call.argument.first, .end = equal };
    const right: Range = .{ .first = equal + 1, .end = call.argument.end };
    if (left.first == left.end or right.first == right.end) return null;
    if (constant_only(tree, left) and constant_only(tree, right)) return .constant_only;
    const left_text = try text(arena, tree, left);
    const right_text = try text(arena, tree, right);
    if (fixed_length(fixed, call.token, left_text, right_text)) return .fixed_length;
    if (fixed_length(fixed, call.token, right_text, left_text)) return .fixed_length;
    if (defines(definitions, call.token, left_text, right_text)) return .own_definition;
    if (defines(definitions, call.token, right_text, left_text)) return .own_definition;
    if (try restates(arena, tree, call.start, left_text, right_text)) return .restated_assignment;
    return null;
}

/// Whether the assert of `call` is the complement of an `if (condition) return ...;` guard a few
/// statements above it in the same block, with no statement in between assigning to the guard's
/// operands.
fn guarded(arena: std.mem.Allocator, tree: *const Ast, call: Call) !bool {
    assert(call.argument.first <= call.argument.end);
    assert(call.start <= call.token);
    if (call.argument.first == call.argument.end) return false;
    var end: Ast.TokenIndex = call.start;
    var assigned: std.ArrayList([]const u8) = .empty; // Targets of the statements walked over.
    for (0..guard_statements_back_max) |_| {
        if (end == 0 or tree.tokenTag(end - 1) != .semicolon) return false;
        const statement = statement_before(tree, end - 1) orelse return false;
        end = statement.first;
        if (try guard_condition(tree, statement)) |condition| {
            if (try complements(arena, tree, condition, call.argument, assigned.items)) return true;
            continue;
        }
        if (try assignment_target(arena, tree, statement)) |target| {
            try assigned.append(arena, target);
        }
    }
    return false;
}

/// The condition of `if (condition) return ...`, or null for any other statement. An `if` with an
/// `else`, a capture or braces is not a guard.
fn guard_condition(tree: *const Ast, statement: Range) !?Range {
    assert(statement.first <= statement.end);
    if (statement.end - statement.first < 4) return null;
    if (tree.tokenTag(statement.first) != .keyword_if) return null;
    if (tree.tokenTag(statement.first + 1) != .l_paren) return null;
    const close = matching(tree, statement.first + 1) orelse return null;
    if (close + 1 >= statement.end) return null;
    if (tree.tokenTag(close + 1) != .keyword_return) return null;
    if (top_level(tree, .{ .first = close + 1, .end = statement.end }, .keyword_else) != null) {
        return null;
    }
    assert(close > statement.first + 1);
    return .{ .first = statement.first + 2, .end = close };
}

/// Whether `argument` holds exactly when `condition` does not: `!x` against `x`, or one
/// comparison against its complement, either way round. Neither may contain `and` or `or`, and
/// no operand of `condition` may be among `assigned`.
fn complements(
    arena: std.mem.Allocator,
    tree: *const Ast,
    condition: Range,
    argument: Range,
    assigned: []const []const u8,
) !bool {
    assert(condition.first < condition.end);
    assert(argument.first < argument.end);
    if (compound(tree, condition) or compound(tree, argument)) return false;
    if (negates(tree, condition, argument) or negates(tree, argument, condition)) {
        const plain = if (tree.tokenTag(condition.first) == .bang) Range{
            .first = condition.first + 1,
            .end = condition.end,
        } else condition;
        return !try mentions(arena, tree, plain, assigned);
    }
    const guard = comparison(tree, condition) orelse return false;
    const claim = comparison(tree, argument) orelse return false;
    const guard_left = try text(arena, tree, .{ .first = condition.first, .end = guard.at });
    const guard_right = try text(arena, tree, .{ .first = guard.at + 1, .end = condition.end });
    const claim_left = try text(arena, tree, .{ .first = argument.first, .end = claim.at });
    const claim_right = try text(arena, tree, .{ .first = claim.at + 1, .end = argument.end });
    for (assigned) |target| {
        if (std.mem.eql(u8, target, guard_left) or std.mem.eql(u8, target, guard_right)) {
            return false;
        }
    }
    const same_order = claim.kind.tag == guard.kind.complement and
        std.mem.eql(u8, claim_left, guard_left) and std.mem.eql(u8, claim_right, guard_right);
    const swapped = claim.kind.mirror == guard.kind.complement and
        std.mem.eql(u8, claim_left, guard_right) and std.mem.eql(u8, claim_right, guard_left);
    return same_order or swapped;
}

/// Whether `range` has `and` or `or` at its top level.
fn compound(tree: *const Ast, range: Range) bool {
    assert(range.first <= range.end);
    assert(range.end <= tree.tokens.len);
    return top_level(tree, range, .keyword_and) != null or
        top_level(tree, range, .keyword_or) != null;
}

/// Whether `negation` is `!` followed by exactly the tokens of `plain`, or `!(` those `)`.
fn negates(tree: *const Ast, negation: Range, plain: Range) bool {
    assert(negation.first < negation.end);
    assert(plain.first < plain.end);
    if (tree.tokenTag(negation.first) != .bang) return false;
    var inner: Range = .{ .first = negation.first + 1, .end = negation.end };
    if (inner.first == inner.end) return false;
    if (tree.tokenTag(inner.first) == .l_paren and
        matching(tree, inner.first) == inner.end - 1)
    {
        inner = .{ .first = inner.first + 1, .end = inner.end - 1 };
    }
    if (inner.end - inner.first != plain.end - plain.first) return false;
    for (0..inner.end - inner.first) |offset| {
        const a: Ast.TokenIndex = @intCast(inner.first + offset);
        const b: Ast.TokenIndex = @intCast(plain.first + offset);
        if (!std.mem.eql(u8, tree.tokenSlice(a), tree.tokenSlice(b))) return false;
    }
    return true;
}

/// Whether the text of `range` contains one of `targets` as a whole run of tokens.
fn mentions(
    arena: std.mem.Allocator,
    tree: *const Ast,
    range: Range,
    targets: []const []const u8,
) !bool {
    assert(range.first <= range.end);
    const whole = try text(arena, tree, range);
    for (targets) |target| {
        assert(target.len > 0);
        if (std.mem.indexOf(u8, whole, target) != null) return true;
    }
    return false;
}

/// One comparison: the token of its operator, and which operator it is.
const Claim = struct {
    at: Ast.TokenIndex,
    kind: Comparison,
};

/// The one comparison operator at the top level of `range`, with both sides non-empty.
fn comparison(tree: *const Ast, range: Range) ?Claim {
    assert(range.first <= range.end);
    assert(range.end <= tree.tokens.len);
    var found: ?Ast.TokenIndex = null;
    var kind: Comparison = undefined;
    for (comparisons) |candidate| {
        const at = top_level(tree, range, candidate.tag) orelse continue;
        if (found != null) return null; // Two comparisons: not one claim.
        found = at;
        kind = candidate;
    }
    const at = found orelse return null;
    if (at == range.first or at + 1 == range.end) return null;
    return .{ .at = at, .kind = kind };
}

/// The target of an assignment statement (`x = v;`, `x += v;`, `var x = v;`), as normalized
/// text, or null for a statement that assigns nothing.
fn assignment_target(arena: std.mem.Allocator, tree: *const Ast, statement: Range) !?[]const u8 {
    assert(statement.first <= statement.end);
    const assignments = [_]Tag{
        .equal,
        .plus_equal,
        .minus_equal,
        .asterisk_equal,
        .slash_equal,
        .percent_equal,
        .ampersand_equal,
        .pipe_equal,
        .caret_equal,
        .plus_percent_equal,
        .minus_percent_equal,
        .asterisk_percent_equal,
        .plus_pipe_equal,
        .minus_pipe_equal,
        .asterisk_pipe_equal,
        .angle_bracket_angle_bracket_left_equal,
        .angle_bracket_angle_bracket_right_equal,
    };
    comptime assert(assignments.len == 17);
    for (assignments) |tag| {
        const at = top_level(tree, statement, tag) orelse continue;
        var target: Range = .{ .first = statement.first, .end = at };
        const first_tag = tree.tokenTag(target.first);
        if (first_tag == .keyword_const or first_tag == .keyword_var) {
            target.first += 1;
            target.end = top_level(tree, target, .colon) orelse target.end;
        }
        if (target.first == target.end) return null;
        return try text(arena, tree, target);
    }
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

/// Whether `left` is `name . len` and `right` the length of the array parameter `name` of the
/// function whose body holds `token`.
fn fixed_length(
    fixed: []const FixedParameter,
    token: Ast.TokenIndex,
    left: []const u8,
    right: []const u8,
) bool {
    assert(left.len > 0);
    assert(right.len > 0);
    const suffix = " . len";
    if (!std.mem.endsWith(u8, left, suffix)) return false;
    const name = left[0 .. left.len - suffix.len];
    for (fixed) |parameter| {
        if (token <= parameter.body.first or token >= parameter.body.end) continue;
        if (!std.mem.eql(u8, parameter.name, name)) continue;
        if (std.mem.eql(u8, parameter.length, right)) return true;
    }
    return false;
}

/// Every parameter of a function with a body whose type is an array or a pointer to one.
fn collect_fixed_parameters(arena: std.mem.Allocator, tree: *const Ast) ![]const FixedParameter {
    assert(tree.nodes.len <= std.math.maxInt(u32)); // Node indexes are u32.
    var parameters: std.ArrayList(FixedParameter) = .empty;
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        if (tree.nodeTag(node) != .fn_decl) continue;
        var buffer: [1]Ast.Node.Index = undefined;
        const proto = tree.fullFnProto(&buffer, node).?;
        const body_node = tree.nodeData(node).node_and_node[1];
        const body: Range = .{
            .first = tree.firstToken(body_node),
            .end = tree.lastToken(body_node),
        };
        var iterator = proto.iterate(tree);
        while (iterator.next()) |parameter| {
            const name_token = parameter.name_token orelse continue;
            const type_node = parameter.type_expr orelse continue;
            const type_range: Range = .{
                .first = tree.firstToken(type_node),
                .end = tree.lastToken(type_node) + 1,
            };
            const length = array_length(tree, type_range) orelse continue;
            try parameters.append(arena, .{
                .name = tree.tokenSlice(name_token),
                .length = try text(arena, tree, length),
                .body = body,
            });
        }
    }
    assert(parameters.items.len <= tree.tokens.len);
    return parameters.items;
}

/// The tokens of `N` in a type `[N]T`, `*[N]T` or `*const [N]T`, without a sentinel (`[N:0]T`).
/// Null for every other type: a slice, a many-item pointer, an inferred length.
fn array_length(tree: *const Ast, type_range: Range) ?Range {
    assert(type_range.first < type_range.end);
    assert(type_range.end <= tree.tokens.len);
    var token = type_range.first;
    if (tree.tokenTag(token) == .asterisk) token += 1;
    if (token < type_range.end and tree.tokenTag(token) == .keyword_const) token += 1;
    if (token + 1 >= type_range.end or tree.tokenTag(token) != .l_bracket) return null;
    const first = token + 1;
    const close = closing_bracket(tree, .{ .first = first, .end = type_range.end }) orelse
        return null;
    const end = top_level(tree, .{ .first = first, .end = close }, .colon) orelse close;
    if (end == first) return null; // `[]T`, a slice.
    if (tree.tokenTag(first) == .asterisk) return null; // `[*]T`, a many-item pointer.
    if (end == first + 1 and std.mem.eql(u8, tree.tokenSlice(first), "_")) return null;
    assert(first < end);
    return .{ .first = first, .end = end };
}

/// The `]` that closes a `[` just before `range.first`, or null when `range` ends first.
fn closing_bracket(tree: *const Ast, range: Range) ?Ast.TokenIndex {
    assert(range.first <= range.end);
    assert(range.end <= tree.tokens.len);
    var depth: u32 = 0;
    for (range.first..range.end) |index| {
        const token: Ast.TokenIndex = @intCast(index);
        switch (tree.tokenTag(token)) {
            .l_bracket, .l_paren => depth += 1,
            .r_bracket, .r_paren => {
                if (depth == 0) return if (tree.tokenTag(token) == .r_bracket) token else null;
                depth -= 1;
            },
            else => {},
        }
    }
    return null;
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

test "the length of an array parameter compared with its own type is found" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn decode(signs: *const [group]u8, values: []f32, scales: [2]f32, raw: [*]u8) void {
        \\    assert(signs.len == group);
        \\    assert(2 == scales.len);
        \\    assert(values.len == group);
        \\    assert(signs.len == 2 * group);
        \\    assert(raw[0] == 0);
        \\}
        \\fn sentinel(name: *const [count:0]u8, rows: *[@sizeOf(Row)]u8) void {
        \\    assert(name.len == count);
        \\    assert(rows.len == @sizeOf(Row));
        \\}
        \\fn other(signs: []const u8) void {
        \\    assert(signs.len == group);
        \\}
    ;
    const shapes = try shapes_of(arena_state.allocator(), source);
    try std.testing.expectEqualSlices(Shape, &.{
        .fixed_length, .fixed_length, .fixed_length, .fixed_length,
    }, shapes);
}

test "an assert that restates a guard above it is found" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn read(count: u32, limit: u32, ok: bool, alignment: u32) !u32 {
        \\    if (count > limit) return error.TooMany;
        \\    if (!ok) return error.NotOk;
        \\    if (alignment == 0) return error.Zero;
        \\    const half = count / 2;
        \\    use(half);
        \\    assert(count <= limit);
        \\    assert(limit >= count);
        \\    assert(ok);
        \\    assert(alignment != 0);
        \\    return half;
        \\}
    ;
    const shapes = try shapes_of(arena_state.allocator(), source);
    try std.testing.expectEqualSlices(Shape, &.{ .guarded, .guarded, .guarded, .guarded }, shapes);
}

test "an assert a guard does not already imply is not flagged" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn read(count: u32, limit: u32, other: u32) !u32 {
        \\    if (count == 0) return error.Zero;
        \\    assert(count > 0);
        \\    if (count > limit) return error.TooMany;
        \\    assert(count < limit);
        \\    assert(other <= limit);
        \\    if (count > limit and other > 0) return error.Both;
        \\    assert(count <= limit and other == 0);
        \\    if (count > limit) {
        \\        return error.Braced;
        \\    }
        \\    if (count > limit) log() else return error.Other;
        \\    assert(count <= limit);
        \\    return count;
        \\}
        \\fn moved(count: *u32, limit: u32) !void {
        \\    if (count.* > limit) return error.TooMany;
        \\    count.* += 1;
        \\    assert(count.* <= limit);
        \\}
        \\fn far(count: u32, limit: u32) !void {
        \\    if (count > limit) return error.TooMany;
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    a();
        \\    assert(count <= limit);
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
