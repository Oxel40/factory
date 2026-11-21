//! Reachability: Zig compiles only what a root reaches, so a file that nothing reaches is judged
//! by `fmt_ok` and the line rules but never built or tested, and a file its area root does not
//! name in a `test` block is built but its tests never run.
//!
//! Two lists of files:
//!
//! - `unreferenced`: files that no `build.zig` root reaches through `.zig` imports. The roots
//!   are the `.zig` string literals of `build.zig` (`b.path("src/main.zig")`). T-049's scratch
//!   probe, a file in `tests/golden/` that nothing imported, failed three gates as dead code.
//! - `unregistered`: files under `src/<area>/` that `src/<area>.zig` does not import inside a
//!   `test` block, and area roots that `src/main.zig` does not import inside one. AGENTS.md:
//!   "Tests of a new file only run if the file is referenced."
//!
//! Paths are compared as `std.fs.path.resolve` writes them, the form `layers.imports` uses.

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;
const layers = @import("layers.zig");

/// The roots one `build.zig` may name. More is a request to analyze something else.
const roots_max = 256;

pub const Result = struct {
    /// Null when no `build.zig` was given: without roots, reachability is unknown.
    unreferenced: ?[]const []const u8,
    unregistered: []const []const u8,
};

/// Every `.zig` string literal of `build.zig` at `build_path`, resolved against its directory.
pub fn build_roots(
    arena: std.mem.Allocator,
    tree: *const Ast,
    build_path: []const u8,
) ![]const []const u8 {
    assert(build_path.len > 0);
    const directory = std.fs.path.dirname(build_path) orelse ".";
    var roots: std.ArrayList([]const u8) = .empty;
    for (0..tree.tokens.len) |index| {
        const token: Ast.TokenIndex = @intCast(index);
        if (tree.tokenTag(token) != .string_literal) continue;
        const literal = tree.tokenSlice(token);
        assert(literal.len >= 2); // The quotes.
        const path = literal[1 .. literal.len - 1];
        if (!std.mem.endsWith(u8, path, ".zig")) continue;
        if (roots.items.len == roots_max) return error.TooManyRoots;
        try roots.append(arena, try std.fs.path.resolveAlloc(arena, &.{ directory, path }));
    }
    assert(roots.items.len <= roots_max);
    return roots.items;
}

/// The unreferenced and unregistered files among `files` (resolved paths), given every import
/// they make and the roots of `build.zig` (null without one).
pub fn check(
    arena: std.mem.Allocator,
    files: []const []const u8,
    all: []const layers.Import,
    roots: ?[]const []const u8,
) !Result {
    if (roots) |found| assert(found.len <= roots_max);
    var unregistered: std.ArrayList([]const u8) = .empty;
    for (files) |file| {
        const registrar = try registrar_of(arena, file) orelse continue;
        if (!imported_in_test(all, registrar, file)) try unregistered.append(arena, file);
    }
    assert(unregistered.items.len <= files.len);
    return .{
        .unreferenced = if (roots) |found| try unreached(arena, files, all, found) else null,
        .unregistered = unregistered.items,
    };
}

/// The file whose `test` block must import `file`: `src/<area>.zig` for a file under
/// `src/<area>/`, and `src/main.zig` for an area root. Null for `src/main.zig` itself and for
/// files outside `src/`.
fn registrar_of(arena: std.mem.Allocator, file: []const u8) !?[]const u8 {
    assert(file.len > 0);
    const at = src_start(file) orelse return null;
    const prefix = file[0..at];
    const rest = file[at + "src/".len ..];
    if (std.mem.findScalar(u8, rest, '/')) |slash| {
        assert(slash < rest.len);
        return try std.mem.concat(arena, u8, &.{ prefix, "src/", rest[0..slash], ".zig" });
    }
    if (std.mem.eql(u8, rest, "main.zig")) return null;
    return try std.mem.concat(arena, u8, &.{ prefix, "src/main.zig" });
}

/// Where the last `src/` component of `path` starts, or null when it has none.
fn src_start(path: []const u8) ?u32 {
    assert(path.len > 0);
    assert(path.len < std.math.maxInt(u32)); // A path, so an offset into it fits a u32.
    if (std.mem.findLast(u8, path, "/src/")) |slash| return @intCast(slash + 1);
    if (std.mem.startsWith(u8, path, "src/")) return 0;
    return null;
}

fn imported_in_test(all: []const layers.Import, from: []const u8, to: []const u8) bool {
    assert(from.len > 0);
    assert(to.len > 0);
    for (all) |import| {
        if (!import.in_test) continue;
        if (std.mem.eql(u8, import.from, from) and std.mem.eql(u8, import.to, to)) return true;
    }
    return false;
}

/// The files that no root reaches. Breadth-first over the imports: each file enters the queue
/// at most once, so the search is bounded by the file count.
fn unreached(
    arena: std.mem.Allocator,
    files: []const []const u8,
    all: []const layers.Import,
    roots: []const []const u8,
) ![]const []const u8 {
    const seen = try arena.alloc(bool, files.len);
    @memset(seen, false);
    const queue = try arena.alloc(u32, files.len);
    var tail: u32 = 0;
    for (roots) |root| {
        const index = index_of(files, root) orelse continue;
        if (seen[index]) continue;
        seen[index] = true;
        queue[tail] = index;
        tail += 1;
    }
    var head: u32 = 0;
    while (head < tail) : (head += 1) {
        for (all) |import| {
            if (!std.mem.eql(u8, import.from, files[queue[head]])) continue;
            const target = index_of(files, import.to) orelse continue;
            if (seen[target]) continue;
            seen[target] = true;
            queue[tail] = target;
            tail += 1;
        }
    }
    assert(tail <= files.len);
    var missed: std.ArrayList([]const u8) = .empty;
    for (files, seen) |file, reached| {
        if (!reached) try missed.append(arena, file);
    }
    assert(missed.items.len + tail == files.len);
    return missed.items;
}

fn index_of(items: []const []const u8, wanted: []const u8) ?u32 {
    assert(wanted.len > 0);
    assert(items.len < std.math.maxInt(u32));
    for (items, 0..) |item, index| {
        if (std.mem.eql(u8, item, wanted)) return @intCast(index);
    }
    return null;
}

/// Test helper: `check` over sources parsed as the files at the same index of `paths`, with
/// the roots of `build_source` when it is given.
fn check_sources(
    arena: std.mem.Allocator,
    paths: []const []const u8,
    sources: []const [:0]const u8,
    build_source: ?[:0]const u8,
) !Result {
    assert(paths.len == sources.len);
    var all: std.ArrayList(layers.Import) = .empty;
    for (paths, sources) |path, source| {
        const tree = try Ast.parse(arena, source, .{});
        assert(tree.errors.len == 0);
        try all.appendSlice(arena, try layers.imports(arena, &tree, path));
    }
    var roots: ?[]const []const u8 = null;
    if (build_source) |source| {
        const tree = try Ast.parse(arena, source, .{});
        roots = try build_roots(arena, &tree, "p/build.zig");
    }
    return check(arena, paths, all.items, roots);
}

test "a file no build root reaches is unreferenced; one a test helper imports is not" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const paths = [_][]const u8{
        "p/src/main.zig",            "p/src/gguf.zig",
        "p/src/gguf/file.zig",       "p/tests/golden/framing_test.zig",
        "p/tests/golden/sample.zig", "p/tests/golden/probe.zig",
    };
    const sources = [_][:0]const u8{
        \\test { _ = @import("gguf.zig"); }
        ,
        \\test { _ = @import("gguf/file.zig"); }
        ,
        \\const std = @import("std");
        ,
        \\const sample = @import("sample.zig");
        ,
        \\const std = @import("std");
        ,
        \\const quant = @import("quant");
        ,
    };
    const build =
        \\const exe = b.path("src/main.zig");
        \\const golden = b.path("tests/golden/framing_test.zig");
        \\const name = "app";
    ;
    const result = try check_sources(arena_state.allocator(), &paths, &sources, build);
    try std.testing.expectEqual(@as(usize, 1), result.unreferenced.?.len);
    try std.testing.expectEqualStrings("p/tests/golden/probe.zig", result.unreferenced.?[0]);
    try std.testing.expectEqual(@as(usize, 0), result.unregistered.len);
}

test "an area file outside its root's test block, and a root main.zig skips, are unregistered" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const paths = [_][]const u8{
        "src/main.zig",       "src/quant.zig", "src/quant/float.zig",
        "src/quant/q8_0.zig", "src/model.zig", "src/model/config.zig",
    };
    const sources = [_][:0]const u8{
        \\test { _ = @import("quant.zig"); }
        ,
        \\const q8_0 = @import("quant/q8_0.zig");
        \\test { _ = @import("quant/float.zig"); }
        ,
        \\const std = @import("std");
        ,
        \\const std = @import("std");
        ,
        \\test { _ = @import("model/config.zig"); }
        ,
        \\const std = @import("std");
        ,
    };
    const result = try check_sources(arena_state.allocator(), &paths, &sources, null);
    try std.testing.expectEqual(@as(?[]const []const u8, null), result.unreferenced);
    try std.testing.expectEqual(@as(usize, 2), result.unregistered.len);
    try std.testing.expectEqualStrings("src/quant/q8_0.zig", result.unregistered[0]);
    try std.testing.expectEqualStrings("src/model.zig", result.unregistered[1]);
}

test "the registrar of a file is its area root, and main.zig for a root" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const cases = [_]struct { []const u8, ?[]const u8 }{
        .{ "/w/src/gguf/file.zig", "/w/src/gguf.zig" },
        .{ "/w/src/gguf.zig", "/w/src/main.zig" },
        .{ "/w/src/main.zig", null },
        .{ "/w/tests/x.zig", null },
        .{ "/a/src/b/src/ops/norm.zig", "/a/src/b/src/ops.zig" }, // the last `src/` counts
    };
    for (cases) |case| {
        const registrar = try registrar_of(arena, case[0]);
        if (case[1]) |want| {
            try std.testing.expectEqualStrings(want, registrar.?);
        } else {
            try std.testing.expectEqual(@as(?[]const u8, null), registrar);
        }
    }
}
