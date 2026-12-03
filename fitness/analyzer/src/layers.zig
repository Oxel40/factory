//! Layering: the direction product code may depend in (Building Evolutionary Architectures'
//! dependency fitness functions).
//!
//! An area is the directory under `src/` a file lives in (`src/quant/iq4.zig` is `quant`), or
//! the module root next to it (`src/quant.zig` is `quant` too). The areas are layered, lowest
//! first, in `layers`: a file may import its own area and the areas below it, never one above.
//! So the format reader knows nothing of the model, and an op knows nothing of the CLI.
//!
//! Three things are measured, over `src/` files only:
//!
//! - `upward` and `imports_tests` imports are layer violations: a file importing a higher
//!   area, or one under `tests/`. Product code must not depend on its own tests.
//! - Files on an import cycle. Layering already rules out cycles between areas; a cycle inside
//!   one area still means two files that cannot change apart.
//! - Areas that `layers` does not list. Where a new area belongs is an architecture decision,
//!   so it is reported for the humans to make instead of guessed.
//!
//! Imports are found by token: every `@import("...zig")`, wherever it is. Named modules
//! (`@import("std")`, `@import("quant")`) are build wiring, not file dependencies, and are left
//! out.

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;

/// The product's areas, lowest first. Humans own this list: a new area is placed here.
pub const layers = [_][]const u8{ "gguf", "tokenizer", "quant", "ops", "model", "cli", "main" };

/// How many imports one run may hold. Inputs beyond it are rejected, not processed slowly.
const imports_max = 1 << 16;

/// One `@import` of a `.zig` file, resolved against the importing file.
pub const Import = struct {
    file: []const u8,
    line: u32,
    from: []const u8,
    to: []const u8,
    /// Inside a `test` block: an import that makes the target's tests run (`reach.zig`).
    in_test: bool,
};

pub const Kind = enum { upward, imports_tests };

/// One import that breaks the layering, for the evaluator to see by file and line.
pub const Violation = struct {
    file: []const u8,
    line: u32,
    target: []const u8,
    kind: Kind,
};

pub const Result = struct {
    violations: []const Violation,
    /// Product files that lie on an import cycle.
    cycle_files: []const []const u8,
    /// Distinct areas under `src/` that `layers` does not list.
    unlisted_areas: []const []const u8,
};

/// Every `.zig` import in `tree`, the file at `path`.
pub fn imports(arena: std.mem.Allocator, tree: *const Ast, path: []const u8) ![]const Import {
    assert(path.len > 0);
    assert(tree.tokens.len > 0);
    const from = try std.fs.path.resolveAlloc(arena, &.{path});
    const directory = std.fs.path.dirname(path) orelse ".";
    var found: std.ArrayList(Import) = .empty;
    var test_end: Ast.TokenIndex = 0; // The closing brace of the test block `token` is in.
    var token: Ast.TokenIndex = 0;
    while (token + 2 < tree.tokens.len) : (token += 1) {
        if (tree.tokenTag(token) == .keyword_test) test_end = test_block_end(tree, token);
        if (tree.tokenTag(token) != .builtin) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(token), "@import")) continue;
        if (tree.tokenTag(token + 1) != .l_paren) continue;
        if (tree.tokenTag(token + 2) != .string_literal) continue;
        const literal = tree.tokenSlice(token + 2);
        assert(literal.len >= 2); // The quotes.
        const target = literal[1 .. literal.len - 1];
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        const start = tree.tokenStart(token);
        try found.append(arena, .{
            .file = path,
            .line = @intCast(std.mem.count(u8, tree.source[0..start], "\n") + 1),
            .from = from,
            .to = try std.fs.path.resolveAlloc(arena, &.{ directory, target }),
            .in_test = token < test_end,
        });
    }
    assert(found.items.len <= tree.tokens.len);
    return found.items;
}

/// The closing brace of the `test` block that starts at `test_token`, or the token itself when
/// the block has none (a parse the analyzer reports elsewhere).
fn test_block_end(tree: *const Ast, test_token: Ast.TokenIndex) Ast.TokenIndex {
    assert(tree.tokenTag(test_token) == .keyword_test);
    var depth: u32 = 0;
    var token = test_token;
    while (token < tree.tokens.len) : (token += 1) {
        switch (tree.tokenTag(token)) {
            .l_brace => depth += 1,
            .r_brace => {
                if (depth == 0) return test_token; // A brace closing something outside.
                depth -= 1;
                if (depth == 0) return token;
            },
            else => {},
        }
    }
    assert(token == tree.tokens.len);
    return test_token;
}

/// Checks every import of a product file against `layers`, and finds the files on cycles.
pub fn check(arena: std.mem.Allocator, all: []const Import) !Result {
    if (all.len > imports_max) return error.TooManyImports;
    var violations: std.ArrayList(Violation) = .empty;
    var unlisted: std.ArrayList([]const u8) = .empty;
    for (all) |import| {
        const from = area(import.from) orelse continue;
        if (!from.product) continue;
        try note_unlisted(arena, &unlisted, from.name);
        const to = area(import.to) orelse continue;
        if (!to.product) {
            if (std.mem.eql(u8, to.name, "tests")) {
                try violations.append(arena, violation(import, .imports_tests));
            }
            continue;
        }
        try note_unlisted(arena, &unlisted, to.name);
        const from_rank = rank(from.name) orelse continue;
        const to_rank = rank(to.name) orelse continue;
        if (to_rank > from_rank) try violations.append(arena, violation(import, .upward));
    }
    assert(violations.items.len <= all.len);
    return .{
        .violations = violations.items,
        .cycle_files = try cycle_files(arena, all),
        .unlisted_areas = unlisted.items,
    };
}

fn violation(import: Import, kind: Kind) Violation {
    assert(import.file.len > 0);
    assert(import.line > 0);
    return .{ .file = import.file, .line = import.line, .target = import.to, .kind = kind };
}

/// Adds `name` to `unlisted` once, when `layers` does not list it.
fn note_unlisted(
    arena: std.mem.Allocator,
    unlisted: *std.ArrayList([]const u8),
    name: []const u8,
) !void {
    assert(name.len > 0);
    if (rank(name) != null) return;
    for (unlisted.items) |known| {
        if (std.mem.eql(u8, known, name)) return;
    }
    try unlisted.append(arena, name);
    assert(unlisted.items.len > 0);
}

const Area = struct {
    name: []const u8,
    /// Under `src/`. Otherwise the area is the top directory (`tests`, `bench`).
    product: bool,
};

/// The area of a resolved path: the component after its last `src`, without `.zig` when that
/// component is the file itself. Null for a path with neither `src`, `tests` nor `bench`.
fn area(path: []const u8) ?Area {
    assert(path.len > 0);
    var components = std.mem.splitScalar(u8, path, '/');
    var after_src: ?[]const u8 = null;
    var top: ?[]const u8 = null;
    var previous: []const u8 = "";
    while (components.next()) |component| {
        if (std.mem.eql(u8, previous, "src")) after_src = component;
        if (std.mem.eql(u8, component, "tests") or std.mem.eql(u8, component, "bench")) {
            top = component;
            after_src = null;
        }
        previous = component;
    }
    if (after_src) |name| {
        const bare = if (std.mem.endsWith(u8, name, ".zig")) name[0 .. name.len - 4] else name;
        if (bare.len == 0) return null;
        return .{ .name = bare, .product = true };
    }
    const name = top orelse return null;
    return .{ .name = name, .product = false };
}

fn rank(name: []const u8) ?u32 {
    assert(name.len > 0);
    for (layers, 0..) |layer, index| {
        if (std.mem.eql(u8, layer, name)) return @intCast(index);
    }
    return null;
}

/// The product files that can reach themselves through their imports. Each file enters the
/// search queue at most once per start, so the search is bounded by the file count.
fn cycle_files(arena: std.mem.Allocator, all: []const Import) ![]const []const u8 {
    var files: std.ArrayList([]const u8) = .empty;
    for (all) |import| {
        const from = area(import.from) orelse continue;
        if (!from.product) continue;
        if (index_of(files.items, import.from) == null) try files.append(arena, import.from);
    }
    const seen = try arena.alloc(bool, files.items.len);
    const queue = try arena.alloc(u32, files.items.len);
    var cyclic: std.ArrayList([]const u8) = .empty;
    for (files.items, 0..) |file, start| {
        if (reaches(all, files.items, @intCast(start), seen, queue)) try cyclic.append(arena, file);
    }
    assert(cyclic.items.len <= files.items.len);
    return cyclic.items;
}

/// Breadth-first search over the imports from `files[start]`: true when one leads back to it.
fn reaches(
    all: []const Import,
    files: []const []const u8,
    start: u32,
    seen: []bool,
    queue: []u32,
) bool {
    assert(start < files.len);
    assert(seen.len == files.len and queue.len == files.len);
    @memset(seen, false);
    seen[start] = true;
    queue[0] = start;
    var head: u32 = 0;
    var tail: u32 = 1;
    while (head < tail) : (head += 1) {
        const node = files[queue[head]];
        for (all) |import| {
            if (!std.mem.eql(u8, import.from, node)) continue;
            const target: u32 = @intCast(index_of(files, import.to) orelse continue);
            if (target == start) return true;
            if (seen[target]) continue;
            seen[target] = true;
            queue[tail] = target;
            tail += 1;
        }
    }
    assert(tail <= files.len);
    return false;
}

fn index_of(items: []const []const u8, wanted: []const u8) ?usize {
    assert(wanted.len > 0);
    for (items, 0..) |item, index| {
        if (std.mem.eql(u8, item, wanted)) return index;
    }
    return null;
}

/// Test helper: the imports of each source, parsed as the file at the same index of `paths`.
fn imports_of(
    arena: std.mem.Allocator,
    paths: []const []const u8,
    sources: []const [:0]const u8,
) ![]const Import {
    assert(paths.len == sources.len);
    var all: std.ArrayList(Import) = .empty;
    for (paths, sources) |path, source| {
        const tree = try Ast.parse(arena, source, .{});
        assert(tree.errors.len == 0);
        try all.appendSlice(arena, try imports(arena, &tree, path));
    }
    return all.items;
}

test "imports down the layers pass; up a layer, or into tests, is a violation" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const paths = [_][]const u8{
        "p/src/quant/iq4.zig", "p/src/quant.zig", "p/src/gguf/file.zig", "p/src/main.zig",
    };
    const sources = [_][:0]const u8{
        \\const tensor_type = @import("../gguf/tensor_type.zig");
        \\const float = @import("float.zig");
        \\const std = @import("std");
        ,
        \\const dequantize = @import("quant/dequantize.zig");
        ,
        \\const config = @import("../model/config.zig");
        \\test { _ = @import("../../tests/golden/sample.zig"); }
        ,
        \\test { _ = @import("gguf/file.zig"); }
        ,
    };
    const result = try check(arena, try imports_of(arena, &paths, &sources));
    try std.testing.expectEqual(@as(usize, 2), result.violations.len);
    try std.testing.expectEqual(Kind.upward, result.violations[0].kind);
    try std.testing.expectEqualStrings("p/src/gguf/file.zig", result.violations[0].file);
    try std.testing.expectEqual(@as(u32, 1), result.violations[0].line);
    try std.testing.expectEqual(Kind.imports_tests, result.violations[1].kind);
    try std.testing.expectEqual(@as(u32, 2), result.violations[1].line);
    try std.testing.expectEqual(@as(usize, 0), result.cycle_files.len);
    try std.testing.expectEqual(@as(usize, 0), result.unlisted_areas.len);
}

test "an import inside a test block is marked as one, and one outside it is not" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const paths = [_][]const u8{"src/quant.zig"};
    const sources = [_][:0]const u8{
        \\const table = @import("gguf/tensor_type.zig");
        \\test {
        \\    if (true) {}
        \\    _ = @import("quant/float.zig");
        \\}
        \\const late = @import("quant/q8_0.zig");
        ,
    };
    const found = try imports_of(arena, &paths, &sources);
    try std.testing.expectEqual(@as(usize, 3), found.len);
    try std.testing.expect(!found[0].in_test);
    try std.testing.expect(found[1].in_test);
    try std.testing.expectEqualStrings("src/quant/float.zig", found[1].to);
    try std.testing.expect(!found[2].in_test);
}

test "files on an import cycle are found, and an unlisted area is reported once" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const paths = [_][]const u8{
        "src/gguf/a.zig", "src/gguf/b.zig", "src/gguf/c.zig", "src/server/http.zig",
    };
    const sources = [_][:0]const u8{
        \\const b = @import("b.zig");
        ,
        \\const a = @import("a.zig");
        ,
        \\const a = @import("a.zig");
        ,
        \\const cursor = @import("../gguf/cursor.zig");
        \\const routes = @import("routes.zig");
        ,
    };
    const result = try check(arena, try imports_of(arena, &paths, &sources));
    try std.testing.expectEqual(@as(usize, 0), result.violations.len);
    try std.testing.expectEqual(@as(usize, 2), result.cycle_files.len);
    try std.testing.expect(std.mem.endsWith(u8, result.cycle_files[0], "src/gguf/a.zig"));
    try std.testing.expect(std.mem.endsWith(u8, result.cycle_files[1], "src/gguf/b.zig"));
    try std.testing.expectEqual(@as(usize, 1), result.unlisted_areas.len);
    try std.testing.expectEqualStrings("server", result.unlisted_areas[0]);
}

test "area names a directory under src, its module root, or a top directory" {
    try std.testing.expectEqualStrings("quant", area("/w/src/quant/iq4.zig").?.name);
    try std.testing.expectEqualStrings("quant", area("/w/src/quant.zig").?.name);
    try std.testing.expectEqualStrings("main", area("src/main.zig").?.name);
    try std.testing.expect(area("src/main.zig").?.product);
    try std.testing.expectEqualStrings("tests", area("/w/tests/golden/x.zig").?.name);
    try std.testing.expect(!area("/w/tests/golden/x.zig").?.product);
    try std.testing.expectEqual(@as(?Area, null), area("/w/build.zig"));
}
