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
//! - `arithmetic`: binary `+` and `-` swapped, and `*` and `/`.
//! - `operand`: the right operand of a binary `+`, `-`, `*` or `/` dropped, `16 * block` to `16`.
//! - `guard-delete`: a one-line guard `if (...) return ...;` that no longer returns,
//!   `if (...) {}`, whatever it returned: `error.X`, `false`, a value or nothing. The condition
//!   stays, so the values it reads stay used and the mutant still compiles.
//! - `guard-swap`: two adjacent guard lines in the other order.
//! - `limit`: `const name: T = N;` or `const name = N;`, `pub` or not, becomes N + 1.
//! - `string`: `const name = "text";` or `const name: []const u8 = "text";`, `pub` or not,
//!   becomes `"text_"`. A test that writes the product's own constant cannot see a misspelt file
//!   name or key, and the survivor says so: T-105's fixture wrote `logits_name` itself, and only a
//!   hand plant found that a renamed `"result_output.bin"` passed every test.
//!
//! And the bit-level bugs the quant ports risk, which evaluators planted by hand from T-030 to
//! T-034 because none of the above reaches them:
//!
//! - `shift`: `<<` and `>>` swapped.             - `shift-amount`: `x >> N` becomes `x >> N + 1`.
//! - `mask`: `x & M` loses M's highest set bit, `& 0x0F` to `& 0x7`.
//! - `endian`: `.little` and `.big` swapped.
//!
//! And the bug no token operator can plant, which made all three of T-040's round-2 REVISE items:
//!
//! - `statement-delete`: one whole statement gone, a `flush()`, a counter's `+= 1`, or a `defer`
//!   or `errdefer` that frees. Only calls, `try`, assignments and `defer`/`errdefer` are deleted,
//!   and only when the statement is alone on its lines: a declaration's uses would stop compiling,
//!   and a guard's `return` is the guard operators'. `break` and `continue` are not deleted.
//!
//! And the bug of a switch or a port, which T-131's evaluator planted by hand: `expf(x)` back to
//! `@exp(x)` left 564 tests green at three of six sites.
//!
//! - `call-swap`: a call of a function named after a float builtin (`exp`, or `expf` in the C
//!   style), `exp.expf(v)`, becomes the builtin, `@exp(v)`; and `@min` and `@max`, `@floor` and
//!   `@ceil`, `@trunc` and `@round` are swapped. A swap that does not compile counts for nothing.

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
    try string_mutants(arena, tree, line_starts, wanted, &mutants);
    if (mutants.items.len > mutants_max) return error.TooManyMutants;
    try statement_mutants(arena, source, &mutants);
    if (mutants.items.len > mutants_max) return error.TooManyMutants;
    return mutants.items;
}

/// How many of the lines marked in `wanted` lie inside the body of a `/// Test helper` function,
/// where no mutant is planted. T-133's pass printed "7 of 7 killed" while ~140 new lines of
/// fixture arithmetic got none, so `fitness/mutate.sh` reports this count beside the kills.
pub fn helper_lines(tree: *const Ast, line_starts: []const u32, wanted: []const bool) u32 {
    assert(wanted.len == line_starts.len);
    var count: u32 = 0;
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        if (tree.nodeTag(node) != .fn_decl) continue;
        if (!test_helper(tree, tree.firstToken(node))) continue;
        const first = line_of(line_starts, tree.tokenStart(tree.firstToken(node)));
        const last = line_of(line_starts, tree.tokenStart(tree.lastToken(node)));
        for (first + 1..last) |line| count += @intFromBool(wanted[line]);
    }
    assert(count <= wanted.len);
    return count;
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
    try wrapper_mutant(arena, source, token, mutants);
    const rule = try rule_of(arena, tree, token);
    const with = rule.with orelse return;
    const operator = rule.operator;
    assert(operator.len > 0);
    const start = tree.tokenStart(token);
    const end = start + @as(u32, @intCast(tree.tokenSlice(token).len));
    try mutants.append(arena, try replaced(arena, source, start, end, with, operator));
    const arithmetic = tag == .plus or tag == .minus or tag == .asterisk or tag == .slash;
    if (arithmetic and binary(tree, token)) {
        const last = operand_end(tree, token + 1) orelse return;
        // `a +` at a line's end: a mutant replaces one line, and the operand is on the next.
        if (line_of_token(source, last) != line_of_token(source, token)) return;
        const drop_end = tree.tokenStart(last) + @as(u32, @intCast(tree.tokenSlice(last).len));
        const drop_start = operator_start(tree, token);
        try mutants.append(arena, try replaced(arena, source, drop_start, drop_end, "", "operand"));
    }
}

/// What the token at `token` becomes, if anything.
fn rule_of(arena: std.mem.Allocator, tree: *const Ast, token: Ast.TokenIndex) !Rule {
    assert(token < tree.tokens.len);
    const is_binary = binary(tree, token);
    const rule: Rule = switch (tree.tokenTag(token)) {
        .angle_bracket_left => .{ .with = "<=", .operator = "boundary" },
        .angle_bracket_left_equal => .{ .with = "<", .operator = "boundary" },
        .angle_bracket_right => .{ .with = ">=", .operator = "boundary" },
        .angle_bracket_right_equal => .{ .with = ">", .operator = "boundary" },
        .equal_equal => .{ .with = "!=", .operator = "negate" },
        .bang_equal => .{ .with = "==", .operator = "negate" },
        .keyword_and => .{ .with = "or", .operator = "logic" },
        .keyword_or => .{ .with = "and", .operator = "logic" },
        .plus => .{ .with = if (is_binary) "-" else null, .operator = "arithmetic" },
        .minus => .{ .with = if (is_binary) "+" else null, .operator = "arithmetic" },
        .asterisk => .{ .with = if (is_binary) "/" else null, .operator = "arithmetic" },
        .slash => .{ .with = if (is_binary) "*" else null, .operator = "arithmetic" },
        .angle_bracket_angle_bracket_left => .{ .with = ">>", .operator = "shift" },
        .angle_bracket_angle_bracket_right => .{ .with = "<<", .operator = "shift" },
        .number_literal => try literal_rule(arena, tree, token),
        .builtin => .{ .with = builtin_swap(tree.tokenSlice(token)), .operator = "call-swap" },
        .identifier => identifier_rule(tree, token),
        else => .{ .with = null, .operator = "none" },
    };
    assert(rule.operator.len > 0);
    return rule;
}

/// `true` and `false` flipped, and `.little` and `.big` after a period.
fn identifier_rule(tree: *const Ast, token: Ast.TokenIndex) Rule {
    assert(tree.tokenTag(token) == .identifier);
    const name = tree.tokenSlice(token);
    assert(name.len > 0);
    const after_period = token > 0 and tree.tokenTag(token - 1) == .period;
    if (after_period and std.mem.eql(u8, name, "little")) {
        return .{ .with = "big", .operator = "endian" };
    }
    if (after_period and std.mem.eql(u8, name, "big")) {
        return .{ .with = "little", .operator = "endian" };
    }
    return .{ .with = boolean_flip(name), .operator = "boolean" };
}

/// A shift amount one larger, or a mask without its highest set bit. Other literals stay: their
/// meaning is not visible in the token stream.
fn literal_rule(arena: std.mem.Allocator, tree: *const Ast, token: Ast.TokenIndex) !Rule {
    assert(tree.tokenTag(token) == .number_literal);
    const none: Rule = .{ .with = null, .operator = "none" };
    if (token == 0) return none;
    const before = tree.tokenTag(token - 1);
    const shift = before == .angle_bracket_angle_bracket_left or
        before == .angle_bracket_angle_bracket_right;
    const mask = before == .ampersand and binary(tree, token - 1);
    if (!shift and !mask) return none;
    const digits = try std.mem.replaceOwned(u8, arena, tree.tokenSlice(token), "_", "");
    const value = std.fmt.parseInt(u64, digits, 0) catch return none;
    if (shift) {
        if (value >= 63) return none;
        const with = try std.fmt.allocPrint(arena, "{d}", .{value + 1});
        return .{ .with = with, .operator = "shift-amount" };
    }
    if (value < 2) return none; // A one-bit mask has no lower mask to fall back to.
    const top = @as(u64, 1) << @intCast(63 - @clz(value));
    assert(value & top != 0);
    const with = try std.fmt.allocPrint(arena, "0x{x}", .{value & ~top});
    return .{ .with = with, .operator = "mask" };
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
    // `[]*T` and `[]const T`: the `]` closes a slice type, not an index.
    if (token >= 2 and tree.tokenTag(token - 1) == .r_bracket and
        tree.tokenTag(token - 2) == .l_bracket) return false;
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

/// The float builtins a wrapper may stand in for: one argument, a float or a vector of floats.
const float_builtins = [_][]const u8{
    "sqrt",  "sin", "cos", "tan", "exp", "exp2", "log", "log2", "log10", "floor", "ceil", "trunc",
    "round", "abs",
};

/// The builtins that are each other's plausible slip, both ways.
const builtin_pairs = [_][2][]const u8{
    .{ "@min", "@max" }, .{ "@floor", "@ceil" }, .{ "@trunc", "@round" },
};

fn builtin_swap(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    for (builtin_pairs) |pair| {
        if (std.mem.eql(u8, name, pair[0])) return pair[1];
        if (std.mem.eql(u8, name, pair[1])) return pair[0];
    }
    return null;
}

/// `exp.expf(v)` as `@exp(v)`: the call of a function named after a float builtin, with the
/// builtin in its place. The callee is the identifier at `token` and the `a.b.` path before it.
fn wrapper_mutant(
    arena: std.mem.Allocator,
    source: Source,
    token: Ast.TokenIndex,
    mutants: *std.ArrayList(Mutant),
) !void {
    const tree = source.tree;
    assert(token < tree.tokens.len);
    if (tree.tokenTag(token) != .identifier) return;
    if (token + 1 >= tree.tokens.len or tree.tokenTag(token + 1) != .l_paren) return;
    if (token > 0 and tree.tokenTag(token - 1) == .keyword_fn) return; // A declaration.
    const builtin = wrapped_builtin(tree.tokenSlice(token)) orelse return;
    var first = token;
    while (first >= 2 and tree.tokenTag(first - 1) == .period and
        tree.tokenTag(first - 2) == .identifier) first -= 2;
    assert(first <= token);
    if (line_of_token(source, first) != line_of_token(source, token)) return;
    const start = tree.tokenStart(first);
    const end = tree.tokenStart(token) + @as(u32, @intCast(tree.tokenSlice(token).len));
    const with = try std.fmt.allocPrint(arena, "@{s}", .{builtin});
    try mutants.append(arena, try replaced(arena, source, start, end, with, "call-swap"));
}

/// The float builtin `name` is named after: `exp` for `exp` and for `expf`.
fn wrapped_builtin(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    for (float_builtins) |builtin| {
        if (std.mem.eql(u8, name, builtin)) return builtin;
        if (name.len == builtin.len + 1 and name[builtin.len] == 'f' and
            std.mem.startsWith(u8, name, builtin)) return builtin;
    }
    return null;
}

fn boolean_flip(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    const flipped: ?[]const u8 = if (std.mem.eql(u8, name, "true"))
        "false"
    else if (std.mem.eql(u8, name, "false")) "true" else null;
    if (flipped) |with| assert(!std.mem.eql(u8, with, name));
    return flipped;
}

/// `if (...) return ...;` lines: each one deleted, and each adjacent pair swapped.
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
                .text = try guard_disarmed(arena, line_text(source, line)),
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

/// The guard `if (condition) return ...;` as `if (condition) {}`: it still evaluates the
/// condition, so every value it reads stays used, but it no longer returns early. T-102's one
/// product item was a length guard returning `false` that the error-only form never planted.
fn guard_disarmed(arena: std.mem.Allocator, text: []const u8) ![]const u8 {
    assert(is_guard(text));
    const at = guard_close(text).?;
    const end = std.mem.findScalarPos(u8, text, at, ';').?;
    assert(at < end);
    return std.mem.concat(arena, u8, &.{ text[0 .. at + 1], " {}", text[end + 1 ..] });
}

fn is_guard(text: []const u8) bool {
    return guard_close(text) != null;
}

/// The offset of the `)` that closes a one-line guard's condition, `if (...) return ...;`, or
/// null when `text` is no such guard. `) return_count = ...` is an assignment, not a guard.
fn guard_close(text: []const u8) ?usize {
    const trimmed = std.mem.trim(u8, text, " \t");
    assert(trimmed.len <= text.len);
    if (!std.mem.startsWith(u8, trimmed, "if (")) return null;
    const end = std.mem.findScalar(u8, text, ';') orelse return null;
    const at = std.mem.find(u8, text[0..end], ") return") orelse return null;
    const after = at + ") return".len;
    assert(after <= end);
    if (text[after] != ' ' and text[after] != ';') return null;
    return at;
}

/// `const name: T = N;` and `const name = N;`, `pub` or not, on a wanted line outside test and
/// comptime blocks, becomes `N + 1`: a limit or a stride one past where the tests pin it.
fn limit_mutants(
    arena: std.mem.Allocator,
    tree: *const Ast,
    line_starts: []const u32,
    wanted: []const bool,
    mutants: *std.ArrayList(Mutant),
) !void {
    assert(wanted.len == line_starts.len);
    const typed = [_]Tag{
        .keyword_const, .identifier, .colon, .identifier, .equal, .number_literal, .semicolon,
    };
    const untyped = [_]Tag{ .keyword_const, .identifier, .equal, .number_literal, .semicolon };
    const allowed = try arena.dupe(bool, wanted);
    exclude(tree, line_starts, allowed);
    const source: Source = .{ .tree = tree, .line_starts = line_starts, .eligible = allowed };
    var token: Ast.TokenIndex = 0;
    while (token + untyped.len <= tree.tokens.len) : (token += 1) {
        const literal = if (token + typed.len <= tree.tokens.len and
            tags_match(tree, token, &typed))
            token + 5
        else if (tags_match(tree, token, &untyped)) token + 3 else continue;
        assert(tree.tokenTag(literal) == .number_literal);
        if (!allowed[line_of_token(source, literal)]) continue;
        const digits = try std.mem.replaceOwned(u8, arena, tree.tokenSlice(literal), "_", "");
        const value = std.fmt.parseInt(u64, digits, 0) catch continue; // Hex floats and such.
        if (value == std.math.maxInt(u64)) continue;
        const with = try std.fmt.allocPrint(arena, "{d}", .{value + 1});
        const start = tree.tokenStart(literal);
        const end = start + @as(u32, @intCast(tree.tokenSlice(literal).len));
        try mutants.append(arena, try replaced(arena, source, start, end, with, "limit"));
    }
}

/// `const name = "text";` and `const name: []const u8 = "text";`, `pub` or not, on a wanted line
/// outside test and comptime blocks, becomes `"text_"`: a file name or a key one character off.
fn string_mutants(
    arena: std.mem.Allocator,
    tree: *const Ast,
    line_starts: []const u32,
    wanted: []const bool,
    mutants: *std.ArrayList(Mutant),
) !void {
    assert(wanted.len == line_starts.len);
    const typed = [_]Tag{
        .keyword_const, .identifier, .colon, .l_bracket,      .r_bracket,
        .keyword_const, .identifier, .equal, .string_literal, .semicolon,
    };
    const untyped = [_]Tag{ .keyword_const, .identifier, .equal, .string_literal, .semicolon };
    const allowed = try arena.dupe(bool, wanted);
    exclude(tree, line_starts, allowed);
    const source: Source = .{ .tree = tree, .line_starts = line_starts, .eligible = allowed };
    var token: Ast.TokenIndex = 0;
    while (token + untyped.len <= tree.tokens.len) : (token += 1) {
        const literal = if (token + typed.len <= tree.tokens.len and
            tags_match(tree, token, &typed) and
            std.mem.eql(u8, tree.tokenSlice(token + 6), "u8"))
            token + 8
        else if (tags_match(tree, token, &untyped) and !in_type(tree, token))
            token + 3
        else
            continue;
        assert(tree.tokenTag(literal) == .string_literal);
        if (!allowed[line_of_token(source, literal)]) continue;
        const text = tree.tokenSlice(literal);
        assert(text.len >= 2 and text[text.len - 1] == '"');
        const with = try std.mem.concat(arena, u8, &.{ text[0 .. text.len - 1], "_\"" });
        const start = tree.tokenStart(literal);
        const end = start + @as(u32, @intCast(text.len));
        try mutants.append(arena, try replaced(arena, source, start, end, with, "string"));
    }
}

/// Whether the `const` at `token` qualifies a pointer type, `[]const u8`, rather than opening a
/// declaration: the `const u8 = "x";` inside `name: []const u8 = "x";` is no constant of its own.
fn in_type(tree: *const Ast, token: Ast.TokenIndex) bool {
    assert(tree.tokenTag(token) == .keyword_const);
    assert(token < tree.tokens.len);
    return token > 0 and tree.tokenTag(token - 1) == .r_bracket;
}

/// Each deletable statement of every block on eligible lines, deleted one at a time. Its lines
/// become one empty line, which `fitness/mutate.sh` reports as "(line deleted)".
fn statement_mutants(
    arena: std.mem.Allocator,
    source: Source,
    mutants: *std.ArrayList(Mutant),
) !void {
    const tree = source.tree;
    assert(source.eligible.len == source.line_starts.len);
    const count_before = mutants.items.len;
    var buffer: [2]Ast.Node.Index = undefined;
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        const statements = tree.blockStatements(&buffer, node) orelse continue;
        for (statements) |statement| {
            if (!deletable(tree, statement)) continue;
            const lines = statement_lines(source, statement) orelse continue;
            try mutants.append(arena, .{
                .line = lines.first + 1,
                .lines = lines.last - lines.first + 1,
                .operator = "statement-delete",
                .text = "",
            });
        }
    }
    assert(mutants.items.len - count_before <= tree.nodes.len);
}

/// Whether deleting `statement` is a plausible bug that still compiles: a call, a `try`, an
/// assignment other than a `_ = x;` discard, or a `defer`/`errdefer`.
fn deletable(tree: *const Ast, statement: Ast.Node.Index) bool {
    const first = tree.firstToken(statement);
    assert(first < tree.tokens.len);
    const result = switch (tree.nodeTag(statement)) {
        .@"defer", .@"errdefer", .@"try" => true,
        .call, .call_one, .call_comma, .call_one_comma => true,
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => true,
        .assign_mul, .assign_div, .assign_mod, .assign_add, .assign_sub => true,
        .assign_shl, .assign_shl_sat, .assign_shr, .assign_bit_and, .assign_bit_xor => true,
        .assign_bit_or, .assign_mul_wrap, .assign_add_wrap, .assign_sub_wrap => true,
        .assign_mul_sat, .assign_add_sat, .assign_sub_sat => true,
        .assign => !(tree.tokenTag(first) == .identifier and
            std.mem.eql(u8, tree.tokenSlice(first), "_")),
        else => false,
    };
    assert(!result or tree.lastToken(statement) >= first);
    return result;
}

/// The first and last line (0-based) of a statement and its semicolon.
const Lines = struct {
    first: u32,
    last: u32,
};

/// The lines `statement` fills, when it fills them alone: only indentation before it, only a
/// comment after its semicolon, and every line eligible. Null otherwise.
fn statement_lines(source: Source, statement: Ast.Node.Index) ?Lines {
    const tree = source.tree;
    const first_token = tree.firstToken(statement);
    var end = tree.lastToken(statement);
    if (end + 1 < tree.tokens.len and tree.tokenTag(end + 1) == .semicolon) end += 1;
    const lines: Lines = .{
        .first = line_of_token(source, first_token),
        .last = line_of_token(source, end),
    };
    assert(lines.first <= lines.last);
    for (lines.first..lines.last + 1) |line| {
        if (!source.eligible[line]) return null;
    }
    const first_text = line_text(source, lines.first);
    const before = first_text[0 .. tree.tokenStart(first_token) - source.line_starts[lines.first]];
    if (std.mem.trim(u8, before, " \t").len != 0) return null;
    const last_text = line_text(source, lines.last);
    const end_column = tree.tokenStart(end) - source.line_starts[lines.last] +
        @as(u32, @intCast(tree.tokenSlice(end).len));
    assert(end_column <= last_text.len);
    const after = std.mem.trim(u8, last_text[end_column..], " \t");
    if (after.len != 0 and !std.mem.startsWith(u8, after, "//")) return null;
    return lines;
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
        \\fn fits(count: u32) bool {
        \\    if (count == 7) return false;
        \\    if (count == 9) return;
        \\    if (count == 8) return_count = count;
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    const expected = [_]struct { u32, []const u8, []const u8 }{
        .{ 3, "boundary", "    if (count >= count_max) return error.TooMany;" },
        .{ 4, "negate", "    if (count != 0) return error.Empty;" },
        .{ 6, "arithmetic", "    return self.length + self.start;" },
        .{ 6, "operand", "    return self.length;" },
        .{ 9, "negate", "    if (count != 7) return false;" },
        .{ 9, "boolean", "    if (count == 7) return true;" },
        .{ 10, "negate", "    if (count != 9) return;" },
        .{ 11, "negate", "    if (count != 8) return_count = count;" },
        .{ 3, "guard-delete", "    if (count > count_max) {}" },
        .{ 4, "guard-delete", "    if (count == 0) {}" },
        .{ 3, "guard-swap", "    if (count == 0) return error.Empty;\n" ++
            "    if (count > count_max) return error.TooMany;" },
        .{ 9, "guard-delete", "    if (count == 7) {}" },
        .{ 10, "guard-delete", "    if (count == 9) {}" },
        .{ 9, "guard-swap", "    if (count == 9) return;\n    if (count == 7) return false;" },
        .{ 1, "limit", "pub const count_max: u32 = 4097;" },
    };
    try std.testing.expectEqual(expected.len, mutants.len);
    for (expected, mutants) |want, mutant| {
        try std.testing.expectEqual(want[0], mutant.line);
        try std.testing.expectEqualStrings(want[1], mutant.operator);
        try std.testing.expectEqualStrings(want[2], mutant.text);
    }
}

test "shifts, masks, endianness, products and private limits each produce their mutant" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\const stride = 34;
        \\fn nibble(bytes: []const u8, block: u32) u32 {
        \\    const word = std.mem.readInt(u16, bytes[0..2], .little);
        \\    return (word >> 4) & 0x0F;
        \\}
        \\fn offset(block: u32) u32 {
        \\    return block * stride;
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    const expected = [_]struct { u32, []const u8, []const u8 }{
        .{ 3, "endian", "    const word = std.mem.readInt(u16, bytes[0..2], .big);" },
        .{ 4, "shift", "    return (word << 4) & 0x0F;" },
        .{ 4, "shift-amount", "    return (word >> 5) & 0x0F;" },
        .{ 4, "mask", "    return (word >> 4) & 0x7;" },
        .{ 7, "arithmetic", "    return block / stride;" },
        .{ 7, "operand", "    return block;" },
        .{ 1, "limit", "const stride = 35;" },
    };
    try std.testing.expectEqual(expected.len, mutants.len);
    for (expected, mutants) |want, mutant| {
        try std.testing.expectEqual(want[0], mutant.line);
        try std.testing.expectEqualStrings(want[1], mutant.operator);
        try std.testing.expectEqualStrings(want[2], mutant.text);
    }
}

test "a string constant's value gains a character; a string elsewhere does not" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\pub const logits_name = "result_output.bin";
        \\const separator: []const u8 = "  ";
        \\const raw: [:0]const u8 = "kept";
        \\fn open(dir: Dir) !File {
        \\    return dir.open("nodes/index.tsv");
        \\}
        \\test "names" {
        \\    const name = "fixture.bin";
        \\    _ = name;
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    const expected = [_]struct { u32, []const u8, []const u8 }{
        .{ 1, "string", "pub const logits_name = \"result_output.bin_\";" },
        .{ 2, "string", "const separator: []const u8 = \"  _\";" },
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
        \\    const fixture_count = 3;
        \\    try expect(fixture(1) == true);
        \\}
        \\fn slices(items: []*u8) []const u8 {
        \\    return items[0][0..1];
        \\}
    ;
    const arena = arena_state.allocator();
    const mutants = try mutants_of(arena, source);
    try std.testing.expectEqual(@as(usize, 0), mutants.len);

    // The helper's one body line is counted as skipped, and only while it is wanted.
    const tree = try Ast.parse(arena, source, .{});
    var starts: std.ArrayList(u32) = .empty;
    try starts.append(arena, 0);
    for (source, 0..) |byte, offset| {
        if (byte == '\n') try starts.append(arena, @intCast(offset + 1));
    }
    const wanted = try arena.alloc(bool, starts.items.len);
    @memset(wanted, true);
    try std.testing.expectEqual(@as(u32, 1), helper_lines(&tree, starts.items, wanted));
    wanted[5] = false; // `return a < 2;`, the helper's body
    try std.testing.expectEqual(@as(u32, 0), helper_lines(&tree, starts.items, wanted));
}

test "a float wrapper becomes its builtin, and min, max, floor and ceil swap" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn expf(x: f32) f32 {
        \\    return @exp(x);
        \\}
        \\fn gate(x: f32, y: f32) f32 {
        \\    const e = exp.expf(x) + sqrt(y);
        \\    return @min(@floor(e), 1.0);
        \\}
        \\fn expand(x: f32) f32 {
        \\    return expansion(x);
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    const expected = [_]struct { u32, []const u8, []const u8 }{
        .{ 5, "call-swap", "    const e = @exp(x) + sqrt(y);" },
        .{ 5, "arithmetic", "    const e = exp.expf(x) - sqrt(y);" },
        .{ 5, "call-swap", "    const e = exp.expf(x) + @sqrt(y);" },
        .{ 6, "call-swap", "    return @max(@floor(e), 1.0);" },
        .{ 6, "call-swap", "    return @min(@ceil(e), 1.0);" },
    };
    try std.testing.expectEqual(expected.len, mutants.len);
    for (expected, mutants) |want, mutant| {
        try std.testing.expectEqual(want[0], mutant.line);
        try std.testing.expectEqualStrings(want[1], mutant.operator);
        try std.testing.expectEqualStrings(want[2], mutant.text);
    }
}

test "an operand on the next line is not dropped" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn total(a: u64, b: u64) u64 {
        \\    return a +
        \\        b;
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    try std.testing.expectEqual(@as(usize, 1), mutants.len);
    try std.testing.expectEqualStrings("arithmetic", mutants[0].operator);
    try std.testing.expectEqualStrings("    return a -", mutants[0].text);
}

test "calls, tries, assignments and defers are deleted whole; declarations and returns are not" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn flush(writer: *W, count: *u32) !void {
        \\    defer writer.unlock();
        \\    errdefer count.* = 0;
        \\    count.* += 1;
        \\    try writer.flush(); // the bytes leave here
        \\    _ = writer.end;
        \\    const width = 1;
        \\    writer.print(
        \\        "{d}",
        \\        .{width},
        \\    );
        \\    if (count.* == 2) {
        \\        writer.reset();
        \\    }
        \\    if (count.* == 3) writer.reset();
        \\    writer.a(); writer.b();
        \\    assert(count.* > 0);
        \\    return;
        \\}
    ;
    const mutants = try mutants_of(arena_state.allocator(), source);
    const expected = [_]struct { u32, u32, []const u8 }{
        .{ 12, 1, "negate" },
        .{ 15, 1, "negate" },
        .{ 7, 1, "limit" },
        .{ 13, 1, "statement-delete" },
        .{ 2, 1, "statement-delete" },
        .{ 3, 1, "statement-delete" },
        .{ 4, 1, "statement-delete" },
        .{ 5, 1, "statement-delete" },
        .{ 8, 4, "statement-delete" },
    };
    try std.testing.expectEqual(expected.len, mutants.len);
    for (expected, mutants) |want, mutant| {
        try std.testing.expectEqual(want[0], mutant.line);
        try std.testing.expectEqual(want[1], mutant.lines);
        try std.testing.expectEqualStrings(want[2], mutant.operator);
        if (std.mem.eql(u8, want[2], "statement-delete")) {
            try std.testing.expectEqualStrings("", mutant.text);
        }
    }
}
