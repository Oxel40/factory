//! TigerStyle static analyzer: the measuring instrument behind the static fitness functions.
//!
//! Usage: analyzer <file.zig>...
//!        analyzer --mutants <file.zig> [<line>...]   (see mutants.zig)
//!
//! Parses every file with std.zig.Ast and prints one JSON report on stdout. The report holds
//! raw measurements only. Thresholds live in fitness/manifest.json and are applied by
//! fitness/run.sh, so tightening a threshold never requires touching this program.
//!
//! Recursion is measured over a call graph of all files at once: a function is recursive when
//! it lies on a call cycle, direct or through other functions. Calls are resolved without type
//! information, so only calls whose callee can be found by name are edges: bare calls,
//! `self.name(`, `Self.name(` (both in the caller's file), and `alias.name(` where `alias` is
//! `const alias = @import("file.zig")`. A method called on a value (`cursor.read(`) is not
//! resolved; the evaluator covers what the graph cannot see.
//!
//! Vacuous assertions (asserts that compare a value with itself) are found by `vacuous.zig`,
//! and imports that break the product's layering by `layers.zig`.
//!
//! A file's allocation-failure test may live in its `<name>_test.zig` sibling, where a file's
//! tests move when they outgrow it (T-108, T-159). Dead declarations are the non-`pub` file-scope
//! names no other token of their file holds: Zig analyzes only what is referenced, so neither the
//! compiler nor a test ever sees them (T-101, T-141).

const std = @import("std");
const assert = std.debug.assert;
const Ast = std.zig.Ast;
const Tag = std.zig.Token.Tag;

const layers = @import("layers.zig");
const mutants = @import("mutants.zig");
const reach = @import("reach.zig");
const vacuous = @import("vacuous.zig");

/// Put a limit on everything: inputs beyond these bounds are rejected, not processed slowly.
const files_max = 4096;
const file_size_max = 4 * 1024 * 1024;
const lines_per_file_max = 1 << 20;
const comment_scan_bytes_max = 512; // Longer comments are checked on their first 512 bytes.
const functions_max = 1 << 16;
const calls_max = 1 << 20;

/// Functions shorter than this are excluded from assertion density, because one-line getters
/// would otherwise force meaningless assertions.
const density_lines_min = 5;

/// A `while (true)` whose line carries this comment is a deliberate unbounded loop (an event
/// loop), which TigerStyle allows when it says so. Every other one is counted.
const unbounded_marker = "unbounded:";

/// Methods that allocate, counted outside tests when the call takes an allocator, as an advisory
/// trend: TigerStyle allocates at startup only, and whether a site is startup is the evaluator's
/// judgment. A method of this name that takes none allocates nothing: T-145 renamed a fixed
/// ring's `append` to `push` only to keep the count down.
const allocating_methods = [_][]const u8{
    "alloc",        "alignedAlloc",        "allocWithOptions",     "create",
    "dupe",         "dupeZ",               "realloc",              "append",
    "appendSlice",  "ensureTotalCapacity", "ensureUnusedCapacity", "initCapacity",
    "toOwnedSlice", "allocPrint",          "readFileAlloc",        "readFileAllocOptions",
};

/// Names that hold an allocator wherever they appear: `init.gpa`, `std.testing.allocator`.
/// `allocator_names` adds the ones a file declares.
const allocator_names_default = [_][]const u8{ "gpa", "allocator" };
const allocator_names_max = 256;

/// How far back from `.allocator()` the `const name =` it binds may start.
const binding_tokens_max = 64;

const Function = struct {
    file: []const u8,
    name: []const u8,
    line: u32,
    lines: u32,
    asserts: u32,
    /// Cyclomatic complexity: one plus the decision points of `decision_tags` in its body.
    complexity: u32,
    recursive: bool,
};

const FileStats = struct {
    path: []const u8,
    lines: u32,
    line_length_max: u32,
    line_length_max_line: u32,
    todos: u32,
    history_refs: u32,
    history_refs_first_line: u32,
    usizes: u32,
    tests: u32,
    parse_errors: u32,
    unbounded_loops: u32,
    swallowed_errors: u32,
    allocation_sites: u32,
    vacuous_asserts: u32,
    /// Asserts that restate a guard just above them (`vacuous.Shape.guarded`), counted apart
    /// from `vacuous_asserts` while the tree still holds some.
    guarded_asserts: u32,
    /// Calls of `checkAllAllocationFailures(`: tests that fail every allocation in turn.
    alloc_failure_tests: u32,
    /// Allocates outside tests, and neither the file nor its `<name>_test.zig` sibling holds an
    /// allocation-failure test. Set by `mark_alloc_untested` once every file is read.
    alloc_untested: bool,
    /// Non-`pub` file-scope declarations that no other token of the file names.
    dead_declarations: u32,
    /// Calls of `testing.fuzz(`: fuzz tests, which `zig build fuzz --fuzz=N` runs.
    fuzz_tests: u32,
    /// The sum of its functions' complexity, and the largest. Test blocks are not functions, so a
    /// test file of fixture tables is long but not complex: churn x complexity sees the difference
    /// (factory/hotspots.sh, after Feathers' churn-versus-complexity quadrants).
    complexity: u32,
    complexity_fn_max: u32,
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
    /// `assert_density`'s numerator: the asserts of the functions `density_functions` counts.
    density_asserts: u32,
    density_functions: u32,
    recursive_fns: u32,
    usize_count: u32,
    todo_count: u32,
    history_refs: u32,
    parse_errors: u32,
    unbounded_loops: u32,
    swallowed_errors: u32,
    allocation_sites: u32,
    vacuous_asserts: u32,
    guarded_asserts: u32,
    layer_violations: u32,
    import_cycles: u32,
    unlisted_areas: u32,
    /// Files that allocate outside tests and have no allocation-failure test, of their own or in
    /// their `<name>_test.zig` sibling.
    alloc_untested_files: u32,
    dead_declarations: u32,
    fuzz_tests: u32,
    /// Files no `build.zig` root reaches; null without `--build`.
    unreferenced_files: ?u32,
    /// Files whose tests never run: their area root (or `src/main.zig`) skips them.
    unregistered_files: u32,
};

const Report = struct {
    summary: Summary,
    files: []const FileStats,
    functions: []const Function,
    vacuous: []const Vacuous,
    dead: []const Dead,
    layering: layers.Result,
    reach: reach.Result,
};

/// One assert that can never fire, for the evaluator to see by file and line.
const Vacuous = struct {
    file: []const u8,
    line: u32,
    shape: vacuous.Shape,
};

/// A file-scope declaration that nothing in its file names, for the evaluator to see by line.
const Dead = struct {
    file: []const u8,
    line: u32,
    name: []const u8,
};

/// A call site, resolved to functions once every file is parsed.
const Call = struct {
    caller: u32,
    unit: u32,
    /// Null for a bare, `self.` or `Self.` call: the callee is in the caller's file.
    qualifier: ?[]const u8,
    name: []const u8,
};

/// `const alias = @import("path.zig");`, with the path resolved against the importing file.
const Import = struct {
    alias: []const u8,
    target: []const u8,
};

/// What call resolution needs to know about one file. Not part of the report.
const Unit = struct {
    resolved: []const u8,
    function_first: u32,
    function_count: u32,
    imports: []const Import,
};

/// Everything measured so far, over all files.
const Collection = struct {
    files: std.ArrayList(FileStats) = .empty,
    units: std.ArrayList(Unit) = .empty,
    functions: std.ArrayList(Function) = .empty,
    calls: std.ArrayList(Call) = .empty,
    vacuous: std.ArrayList(Vacuous) = .empty,
    dead: std.ArrayList(Dead) = .empty,
    imports: std.ArrayList(layers.Import) = .empty,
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

    if (args.len >= 3 and std.mem.eql(u8, args[1], "--mutants")) {
        return print_mutants(arena, io, args[2], args[3..]);
    }
    // `--build <build.zig>` names the roots that `reach.zig` searches from.
    var sources_first: u32 = 1;
    var roots: ?[]const []const u8 = null;
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--build")) {
        roots = try read_build_roots(arena, io, args[2]);
        sources_first = 3;
    }

    var collection: Collection = .{};
    for (args[sources_first..]) |path| {
        const source = try std.Io.Dir.cwd().readFileAllocOptions(
            io,
            path,
            arena,
            .limited(file_size_max),
            .of(u8),
            0,
        );
        try analyze_source(arena, path, source, &collection);
    }
    assert(collection.files.items.len == args.len - sources_first);
    try mark_recursion(arena, &collection);
    mark_alloc_untested(&collection);
    const layering = try layers.check(arena, collection.imports.items);
    const resolved = try arena.alloc([]const u8, collection.units.items.len);
    for (collection.units.items, resolved) |unit, *path| path.* = unit.resolved;
    const reached = try reach.check(arena, resolved, collection.imports.items, roots);

    var summary = summarize(collection.files.items, collection.functions.items);
    summary.layer_violations = @intCast(layering.violations.len);
    summary.import_cycles = @intCast(layering.cycle_files.len);
    summary.unlisted_areas = @intCast(layering.unlisted_areas.len);
    if (reached.unreferenced) |files| summary.unreferenced_files = @intCast(files.len);
    summary.unregistered_files = @intCast(reached.unregistered.len);
    const report: Report = .{
        .summary = summary,
        .files = collection.files.items,
        .functions = collection.functions.items,
        .vacuous = collection.vacuous.items,
        .dead = collection.dead.items,
        .layering = layering,
        .reach = reached,
    };

    var buffer: [4096]u8 = undefined;
    var file_writer: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const writer = &file_writer.interface;
    try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, writer);
    try writer.writeByte('\n');
    try writer.flush();
}

/// The roots `build.zig` at `path` names, resolved against its directory.
fn read_build_roots(
    arena: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![]const []const u8 {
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
    const roots = try reach.build_roots(arena, &tree, path);
    assert(roots.len <= tree.tokens.len);
    return roots;
}

/// Prints the mutants of `path` on `lines` (1-based; every line when none are given), one JSON
/// object per line, for fitness/mutate.sh, and last `{"skipped":N,"rule":"test-helper"}` when N
/// of those lines are in `/// Test helper` bodies, which are never mutated.
fn print_mutants(
    arena: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    lines: []const []const u8,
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
    if (tree.errors.len > 0) return error.ParseError;
    const line_starts = try line_table(arena, source);
    const wanted = try arena.alloc(bool, line_starts.len);
    @memset(wanted, lines.len == 0);
    for (lines) |argument| {
        const line = try std.fmt.parseInt(u32, argument, 10);
        if (line == 0 or line > wanted.len) return error.LineOutOfRange;
        wanted[line - 1] = true;
    }

    var buffer: [4096]u8 = undefined;
    var file_writer: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const writer = &file_writer.interface;
    const found = try mutants.generate(arena, &tree, line_starts, wanted);
    for (found) |mutant| {
        try std.json.Stringify.value(mutant, .{}, writer);
        try writer.writeByte('\n');
    }
    const skipped = mutants.helper_lines(&tree, line_starts, wanted);
    assert(skipped <= wanted.len);
    if (skipped > 0) try writer.print("{{\"skipped\":{d},\"rule\":\"test-helper\"}}\n", .{skipped});
    try writer.flush();
    assert(found.len <= tree.tokens.len + 2 * line_starts.len);
}

/// Measures one file and adds its stats, functions, calls and imports to `collection`.
fn analyze_source(
    arena: std.mem.Allocator,
    path: []const u8,
    source: [:0]const u8,
    collection: *Collection,
) !void {
    assert(path.len > 0);
    assert(collection.files.items.len == collection.units.items.len);
    const tree = try Ast.parse(arena, source, .{});
    const line_starts = try line_table(arena, source);
    const test_spans = try collect_spans(arena, &tree, .test_decl);

    var stats = scan_lines(path, source);
    stats.parse_errors = @intCast(tree.errors.len);
    stats.usizes = count_identifier(&tree, "usize");
    stats.tests = @intCast(test_spans.len);
    stats.alloc_failure_tests = count_calls(&tree, null, "checkAllAllocationFailures");
    stats.fuzz_tests = count_calls(&tree, "testing", "fuzz");
    const allocators = try allocator_names(arena, &tree);
    scan_tokens(&tree, line_starts, test_spans, allocators, &stats);
    if (tree.errors.len == 0) {
        const dead_first = collection.dead.items.len;
        try find_dead(arena, &tree, line_starts, path, &collection.dead);
        stats.dead_declarations = @intCast(collection.dead.items.len - dead_first);
        for (try vacuous.find(arena, &tree)) |hit| {
            const line = line_of(line_starts, tree.tokenStart(hit.token)) + 1;
            const found: Vacuous = .{ .file = path, .line = line, .shape = hit.shape };
            try collection.vacuous.append(arena, found);
            if (hit.shape == .guarded) {
                stats.guarded_asserts += 1;
            } else {
                stats.vacuous_asserts += 1;
            }
        }
        try collection.imports.appendSlice(arena, try layers.imports(arena, &tree, path));
    }

    const function_first: u32 = @intCast(collection.functions.items.len);
    const spans = try collect_spans(arena, &tree, .fn_decl);
    if (function_first + spans.len > functions_max) return error.TooManyFunctions;
    for (spans) |span| {
        const function =
            try analyze_function(arena, &tree, span, spans, path, line_starts, collection);
        try collection.functions.append(arena, function);
        stats.complexity += function.complexity;
        stats.complexity_fn_max = @max(stats.complexity_fn_max, function.complexity);
    }
    assert(stats.complexity_fn_max <= stats.complexity);
    try collection.units.append(arena, .{
        .resolved = try std.fs.path.resolveAlloc(arena, &.{path}),
        .function_first = function_first,
        .function_count = @intCast(spans.len),
        .imports = try collect_imports(arena, &tree, path),
    });
    assert(stats.lines == line_starts.len);
    try collection.files.append(arena, stats);
    assert(collection.files.items.len == collection.units.items.len);
}

/// The token range of one node. Sorted by `first` so nested functions can be found by binary
/// search.
const Span = struct {
    node: Ast.Node.Index,
    first: Ast.TokenIndex,
    last: Ast.TokenIndex,

    fn less_than(_: void, a: Span, b: Span) bool {
        return a.first < b.first;
    }
};

/// Every node with `tag` in the tree, sorted by first token.
fn collect_spans(arena: std.mem.Allocator, tree: *const Ast, tag: Ast.Node.Tag) ![]const Span {
    assert(tree.nodes.len <= std.math.maxInt(u32)); // Node indexes are u32.
    var spans: std.ArrayList(Span) = .empty;
    for (0..tree.nodes.len) |index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(index))));
        if (tree.nodeTag(node) != tag) continue;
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

/// Measures one function, excluding functions nested inside it (methods of a struct returned by
/// a generic function), which are measured on their own. Otherwise `fn RingBuffer(...) type`
/// would count every method's lines and assertions as its own. Its calls go to `collection`.
fn analyze_function(
    arena: std.mem.Allocator,
    tree: *const Ast,
    span: Span,
    spans: []const Span,
    path: []const u8,
    line_starts: []const u32,
    collection: *Collection,
) !Function {
    assert(tree.nodeTag(span.node) == .fn_decl);
    var buffer: [1]Ast.Node.Index = undefined;
    const name_token = tree.fullFnProto(&buffer, span.node).?.name_token.?;
    assert(span.first <= name_token);
    assert(name_token < span.last);
    const caller: u32 = @intCast(collection.functions.items.len);
    const unit: u32 = @intCast(collection.units.items.len);

    var asserts: u32 = 0;
    var decisions: u32 = 0;
    var lines_nested: u32 = 0;
    var token = name_token + 1;
    while (token < span.last) : (token += 1) {
        if (span_starting_at(spans, token)) |nested| {
            assert(nested.last <= span.last);
            lines_nested += lines_spanned(tree, line_starts, nested.first, nested.last);
            token = nested.last;
            continue;
        }
        if (is_decision(tree.tokenTag(token))) decisions += 1;
        if (tree.tokenTag(token) != .identifier) continue;
        if (tree.tokenTag(token + 1) != .l_paren) continue;
        if (std.mem.eql(u8, tree.tokenSlice(token), "assert")) {
            asserts += 1;
            continue;
        }
        if (is_testing_expect(tree, token)) {
            asserts += 1;
            continue;
        }
        const call = call_at(tree, name_token, token, caller, unit) orelse continue;
        if (collection.calls.items.len == calls_max) return error.TooManyCalls;
        try collection.calls.append(arena, call);
    }

    const lines_total = lines_spanned(tree, line_starts, span.first, span.last);
    assert(lines_nested < lines_total);
    return .{
        .file = path,
        .name = tree.tokenSlice(name_token),
        .line = line_of(line_starts, tree.tokenStart(span.first)) + 1,
        .lines = lines_total - lines_nested,
        .asserts = asserts,
        .complexity = 1 + decisions,
        .recursive = false, // Set by mark_recursion once every file is parsed.
    };
}

/// The tokens that open a path through a function: a branch or loop, a short-circuit operand, an
/// error or null fallback, and each switch prong (`=>`). `try` is left out: it is on nearly every
/// line of Zig that does I/O, and would rank files by how much they read.
const decision_tags = [_]Tag{
    .keyword_if,    .keyword_while,  .keyword_for,               .keyword_and, .keyword_or,
    .keyword_catch, .keyword_orelse, .equal_angle_bracket_right,
};

fn is_decision(tag: Tag) bool {
    for (decision_tags) |decision| {
        if (tag == decision) return true;
    }
    return false;
}

/// Whether `token` calls one of `std.testing`'s `expect*` functions: `testing.expectEqual(`, or a
/// bare `expect(` / `expectError(` through a file's `const expect = std.testing.expect;` alias. In
/// a test helper these are its assertions: a fixture function that checks its input with
/// `try std.testing.expect(...)` asserts as much as one that calls `assert`, and counting only
/// `assert` charged every such helper zero (T-106 retro, proposal 4: density 2.08 to 2.007 over
/// twelve tasks of test fixtures). A snake_case helper of our own (`expect_config_error`) is not
/// one: it is a call, and its own body is counted.
fn is_testing_expect(tree: *const Ast, token: Ast.TokenIndex) bool {
    assert(tree.tokenTag(token) == .identifier);
    const name = tree.tokenSlice(token);
    if (!std.mem.startsWith(u8, name, "expect")) return false;
    if (name.len > "expect".len and !std.ascii.isUpper(name["expect".len])) return false;
    if (tree.tokenTag(token - 1) != .period) return true;
    assert(token >= 2); // A period is never the first token of a function body.
    if (tree.tokenTag(token - 2) != .identifier) return false;
    return std.mem.eql(u8, tree.tokenSlice(token - 2), "testing");
}

/// The call whose callee name is `token`, when it can be resolved without types: a bare call,
/// or a call through a single identifier (`self.name(`, `Self.name(`, `alias.name(`). A longer
/// chain (`a.b.name(`) or a decl literal (`.name(`) is null.
fn call_at(
    tree: *const Ast,
    name_token: Ast.TokenIndex,
    token: Ast.TokenIndex,
    caller: u32,
    unit: u32,
) ?Call {
    assert(name_token < token);
    assert(tree.tokenTag(token) == .identifier);
    const name = tree.tokenSlice(token);
    if (tree.tokenTag(token - 1) != .period) {
        return .{ .caller = caller, .unit = unit, .qualifier = null, .name = name };
    }
    // The token before `token` is a period, so it is not the function's own name: `token - 3`
    // is at least the `fn` keyword.
    assert(token >= name_token + 2);
    if (tree.tokenTag(token - 2) != .identifier) return null;
    if (tree.tokenTag(token - 3) == .period) return null;
    const qualifier = tree.tokenSlice(token - 2);
    const local = std.mem.eql(u8, qualifier, "self") or std.mem.eql(u8, qualifier, "Self");
    return .{
        .caller = caller,
        .unit = unit,
        .qualifier = if (local) null else qualifier,
        .name = name,
    };
}

/// File-level aliases of other Zig files: `const alias = @import("path.zig");`.
fn collect_imports(arena: std.mem.Allocator, tree: *const Ast, path: []const u8) ![]const Import {
    assert(path.len > 0);
    const pattern = [_]Tag{
        .keyword_const, .identifier, .equal, .builtin, .l_paren, .string_literal,
    };
    const directory = std.fs.path.dirname(path) orelse ".";
    var imports: std.ArrayList(Import) = .empty;
    var token: Ast.TokenIndex = 0;
    while (token < tree.tokens.len) : (token += 1) {
        if (!tags_match(tree, token, &pattern)) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(token + 3), "@import")) continue;
        const literal = tree.tokenSlice(token + 5);
        assert(literal.len >= 2); // The quotes.
        const target = literal[1 .. literal.len - 1];
        if (!std.mem.endsWith(u8, target, ".zig")) continue;
        try imports.append(arena, .{
            .alias = tree.tokenSlice(token + 1),
            .target = try std.fs.path.resolveAlloc(arena, &.{ directory, target }),
        });
    }
    assert(imports.items.len <= tree.tokens.len);
    return imports.items;
}

/// Whether the tokens from `start` on have exactly the tags of `pattern`.
fn tags_match(tree: *const Ast, start: Ast.TokenIndex, pattern: []const Tag) bool {
    assert(pattern.len > 0);
    assert(start < tree.tokens.len);
    if (start + pattern.len > tree.tokens.len) return false;
    for (pattern, 0..) |tag, offset| {
        if (tree.tokenTag(start + @as(u32, @intCast(offset))) != tag) return false;
    }
    return true;
}

/// Counts, outside test blocks: `while (true)` loops without the unbounded marker, swallowed
/// errors (`catch {}`, `catch |_| {}`), and calls to allocating methods that take an allocator.
fn scan_tokens(
    tree: *const Ast,
    line_starts: []const u32,
    test_spans: []const Span,
    allocators: []const []const u8,
    stats: *FileStats,
) void {
    assert(stats.unbounded_loops == 0);
    assert(stats.swallowed_errors == 0);
    assert(stats.allocation_sites == 0);
    const loop = [_]Tag{ .keyword_while, .l_paren, .identifier, .r_paren };
    const swallow = [_]Tag{ .keyword_catch, .l_brace, .r_brace };
    const swallow_capture = [_]Tag{ .keyword_catch, .pipe, .identifier, .pipe, .l_brace, .r_brace };
    var token: Ast.TokenIndex = 0;
    while (token < tree.tokens.len) : (token += 1) {
        if (in_spans(test_spans, token)) continue;
        if (tags_match(tree, token, &loop) and
            std.mem.eql(u8, tree.tokenSlice(token + 2), "true") and
            std.mem.find(u8, line_text(tree, line_starts, token), unbounded_marker) == null)
        {
            stats.unbounded_loops += 1;
        }
        if (tags_match(tree, token, &swallow)) stats.swallowed_errors += 1;
        if (tags_match(tree, token, &swallow_capture) and
            std.mem.eql(u8, tree.tokenSlice(token + 2), "_"))
        {
            stats.swallowed_errors += 1;
        }
        if (is_allocation(tree, token, allocators)) stats.allocation_sites += 1;
    }
    assert(stats.unbounded_loops <= tree.tokens.len);
    assert(stats.allocation_sites <= tree.tokens.len);
}

/// A call `x.method(` where `method` is in `allocating_methods` and an allocator is `x`
/// (`gpa.alloc(u8, n)`) or an argument (`list.append(gpa, item)`, `dir.readFileAlloc(io, path,
/// gpa, limit)`).
fn is_allocation(tree: *const Ast, token: Ast.TokenIndex, allocators: []const []const u8) bool {
    assert(token < tree.tokens.len);
    assert(allocators.len >= allocator_names_default.len);
    if (token < 2 or token + 1 == tree.tokens.len) return false;
    if (tree.tokenTag(token) != .identifier) return false;
    if (tree.tokenTag(token - 1) != .period) return false;
    if (tree.tokenTag(token + 1) != .l_paren) return false;
    if (!is_listed(&allocating_methods, tree.tokenSlice(token))) return false;
    const receiver = token - 2;
    if (tree.tokenTag(receiver) == .identifier and
        is_listed(allocators, tree.tokenSlice(receiver))) return true;
    return takes_allocator(tree, token + 1, allocators);
}

/// Whether an identifier at the top level of the arguments of the call that opens at `open`
/// names an allocator: `gpa`, `self.gpa` and `std.testing.allocator` do, `size(gpa)` does not.
fn takes_allocator(
    tree: *const Ast,
    open: Ast.TokenIndex,
    allocators: []const []const u8,
) bool {
    assert(tree.tokenTag(open) == .l_paren);
    assert(allocators.len > 0);
    var depth: u32 = 0;
    var token = open;
    while (token < tree.tokens.len) : (token += 1) {
        switch (tree.tokenTag(token)) {
            .l_paren, .l_bracket, .l_brace => depth += 1,
            .r_paren, .r_bracket, .r_brace => {
                assert(depth > 0); // The scan starts on the opening parenthesis.
                depth -= 1;
                if (depth == 0) return false;
            },
            .identifier => if (depth == 1 and is_listed(allocators, tree.tokenSlice(token))) {
                return true;
            },
            else => {},
        }
    }
    return false; // Unbalanced: the file does not parse, and its parse error is counted.
}

fn is_listed(names: []const []const u8, name: []const u8) bool {
    assert(name.len > 0);
    for (names) |listed| {
        assert(listed.len > 0);
        if (std.mem.eql(u8, listed, name)) return true;
    }
    return false;
}

/// The names that hold an allocator in `tree`: `allocator_names_default`, the names declared
/// with the type `Allocator` or `std.mem.Allocator` (parameters, fields, typed constants), and
/// those bound to an `.allocator()` call (`const arena = arena_state.allocator();`).
fn allocator_names(arena: std.mem.Allocator, tree: *const Ast) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    try names.appendSlice(arena, &allocator_names_default);
    const typed_long = [_]Tag{
        .identifier, .colon, .identifier, .period, .identifier, .period, .identifier,
    };
    const typed_short = [_]Tag{ .identifier, .colon, .identifier };
    const bound = [_]Tag{ .period, .identifier, .l_paren, .r_paren, .semicolon };
    var token: Ast.TokenIndex = 0;
    while (token < tree.tokens.len) : (token += 1) {
        const name: ?Ast.TokenIndex = if (tags_match(tree, token, &typed_long) and
            std.mem.eql(u8, tree.tokenSlice(token + 2), "std") and
            std.mem.eql(u8, tree.tokenSlice(token + 4), "mem") and
            std.mem.eql(u8, tree.tokenSlice(token + 6), "Allocator"))
            token
        else if (tags_match(tree, token, &typed_short) and
            std.mem.eql(u8, tree.tokenSlice(token + 2), "Allocator"))
            token
        else if (tags_match(tree, token, &bound) and
            std.mem.eql(u8, tree.tokenSlice(token + 1), "allocator"))
            bound_name(tree, token)
        else
            null;
        const found = tree.tokenSlice(name orelse continue);
        if (is_listed(names.items, found)) continue;
        if (names.items.len == allocator_names_max) return error.TooManyAllocatorNames;
        try names.append(arena, found);
    }
    assert(names.items.len >= allocator_names_default.len);
    assert(names.items.len <= allocator_names_max);
    return names.items;
}

/// The name that `const name = ... .allocator();` binds, where `period` is the `.` before
/// `allocator`, or null when the call is not a declaration's whole value.
fn bound_name(tree: *const Ast, period: Ast.TokenIndex) ?Ast.TokenIndex {
    assert(tree.tokenTag(period) == .period);
    assert(period + 1 < tree.tokens.len); // `allocator` follows.
    var token = period;
    var steps: u32 = 0;
    while (token >= 2 and steps < binding_tokens_max) : (steps += 1) {
        token -= 1;
        switch (tree.tokenTag(token)) {
            .semicolon, .l_brace, .r_brace, .comma => return null,
            .equal => {
                if (tree.tokenTag(token - 1) != .identifier) return null;
                const keyword = tree.tokenTag(token - 2);
                if (keyword != .keyword_const and keyword != .keyword_var) return null;
                return token - 1;
            },
            else => {},
        }
    }
    return null;
}

/// Adds to `dead` each non-`pub`, non-`export` file-scope `const`, `var` or `fn` of `tree` whose
/// name is held by no other identifier token of the file. A field access or an enum literal of
/// the same name counts as a use, so a name this misses is one no rule could prove dead.
fn find_dead(
    arena: std.mem.Allocator,
    tree: *const Ast,
    line_starts: []const u32,
    path: []const u8,
    dead: *std.ArrayList(Dead),
) !void {
    assert(tree.errors.len == 0);
    assert(path.len > 0);
    var uses: std.StringHashMapUnmanaged(u32) = .empty;
    var token: Ast.TokenIndex = 0;
    while (token < tree.tokens.len) : (token += 1) {
        if (tree.tokenTag(token) != .identifier) continue;
        const entry = try uses.getOrPut(arena, tree.tokenSlice(token));
        entry.value_ptr.* = if (entry.found_existing) entry.value_ptr.* + 1 else 1;
    }
    var buffer: [1]Ast.Node.Index = undefined;
    for (tree.rootDecls()) |node| {
        const name: Ast.TokenIndex = if (tree.fullVarDecl(node)) |decl| name: {
            if (decl.visib_token != null or decl.extern_export_token != null) continue;
            break :name decl.ast.mut_token + 1;
        } else if (tree.nodeTag(node) == .fn_decl) name: {
            const proto = tree.fullFnProto(&buffer, node).?;
            if (proto.visib_token != null or proto.extern_export_inline_token != null) continue;
            break :name proto.name_token orelse continue;
        } else continue;
        assert(tree.tokenTag(name) == .identifier);
        const count = uses.get(tree.tokenSlice(name)).?;
        assert(count >= 1); // The declaration's own name.
        if (count > 1) continue;
        const line = line_of(line_starts, tree.tokenStart(name)) + 1;
        try dead.append(arena, .{ .file = path, .line = line, .name = tree.tokenSlice(name) });
    }
}

/// Sets `alloc_untested` on every file that allocates outside tests and holds no
/// allocation-failure test of its own, unless its `<name>_test.zig` sibling holds one.
fn mark_alloc_untested(collection: *Collection) void {
    const files = collection.files.items;
    const units = collection.units.items;
    assert(files.len == units.len);
    for (files, units) |*file, unit| {
        assert(unit.resolved.len > 0);
        file.alloc_untested = file.allocation_sites > 0 and file.alloc_failure_tests == 0 and
            !sibling_tests_allocations(files, units, unit.resolved);
    }
}

/// Whether the file at `resolved`, `dir/name.zig`, has a sibling `dir/name_test.zig` among the
/// analyzed files that holds an allocation-failure test.
fn sibling_tests_allocations(
    files: []const FileStats,
    units: []const Unit,
    resolved: []const u8,
) bool {
    assert(files.len == units.len);
    assert(resolved.len > 0);
    if (!std.mem.endsWith(u8, resolved, ".zig")) return false;
    const stem = resolved[0 .. resolved.len - ".zig".len];
    for (files, units) |file, unit| {
        const name = unit.resolved;
        if (name.len != stem.len + "_test.zig".len) continue;
        if (!std.mem.startsWith(u8, name, stem)) continue;
        if (!std.mem.endsWith(u8, name, "_test.zig")) continue;
        if (file.alloc_failure_tests > 0) return true;
    }
    return false;
}

/// The source line that holds `token`, without its newline.
fn line_text(tree: *const Ast, line_starts: []const u32, token: Ast.TokenIndex) []const u8 {
    const line = line_of(line_starts, tree.tokenStart(token));
    const start = line_starts[line];
    const end = if (line + 1 < line_starts.len) line_starts[line + 1] else tree.source.len;
    assert(start <= end);
    assert(end <= tree.source.len);
    return tree.source[start..end];
}

/// Whether `token` lies inside one of `spans` (sorted by `first`, not overlapping).
fn in_spans(spans: []const Span, token: Ast.TokenIndex) bool {
    var low: usize = 0;
    var high: usize = spans.len;
    // Invariant: spans[0..low] start at or before `token`, spans[high..] after it.
    while (low < high) {
        const middle = low + (high - low) / 2;
        if (spans[middle].first <= token) low = middle + 1 else high = middle;
    }
    assert(low <= spans.len);
    if (low == 0) return false;
    assert(spans[low - 1].first <= token);
    return token <= spans[low - 1].last;
}

/// Edges of function `i` are `targets[starts[i]..starts[i + 1]]`.
const Graph = struct {
    starts: []const u32,
    targets: []const u32,
};

const Edge = struct {
    from: u32,
    to: u32,

    fn less_than(_: void, a: Edge, b: Edge) bool {
        return a.from < b.from;
    }
};

/// Marks every function that lies on a call cycle: it calls itself, directly or through other
/// functions. TigerStyle bans recursion because the depth of a cycle is unbounded.
fn mark_recursion(arena: std.mem.Allocator, collection: *Collection) !void {
    const functions = collection.functions.items;
    assert(functions.len <= functions_max);
    const graph = try build_graph(arena, collection);
    assert(graph.starts.len == functions.len + 1);
    const seen = try arena.alloc(bool, functions.len);
    const queue = try arena.alloc(u32, functions.len);
    for (functions, 0..) |*function, index| {
        function.recursive = reaches(graph, @intCast(index), seen, queue);
    }
}

/// The call graph in compressed form: every resolved call becomes an edge to each function of
/// that name in the callee's file.
fn build_graph(arena: std.mem.Allocator, collection: *const Collection) !Graph {
    const functions = collection.functions.items;
    var edges: std.ArrayList(Edge) = .empty;
    for (collection.calls.items) |call| {
        const unit = resolve_unit(collection, call) orelse continue;
        const first: usize = unit.function_first;
        for (functions[first..][0..unit.function_count], first..) |callee, index| {
            if (!std.mem.eql(u8, callee.name, call.name)) continue;
            if (edges.items.len == calls_max) return error.TooManyCalls;
            try edges.append(arena, .{ .from = call.caller, .to = @intCast(index) });
        }
    }
    std.mem.sort(Edge, edges.items, {}, Edge.less_than);

    const starts = try arena.alloc(u32, functions.len + 1);
    @memset(starts, 0);
    for (edges.items) |edge| starts[edge.from + 1] += 1;
    for (1..starts.len) |index| starts[index] += starts[index - 1];
    const targets = try arena.alloc(u32, edges.items.len);
    for (edges.items, targets) |edge, *target| target.* = edge.to;
    assert(starts[0] == 0);
    assert(starts[functions.len] == targets.len);
    return .{ .starts = starts, .targets = targets };
}

/// The file a call's callee lives in: the caller's own for an unqualified call, the imported
/// file for `alias.name(`, and null when the qualifier is not an import of an analyzed file (a
/// value, a type, or std).
fn resolve_unit(collection: *const Collection, call: Call) ?Unit {
    const units = collection.units.items;
    assert(call.unit < units.len);
    const qualifier = call.qualifier orelse return units[call.unit];
    assert(qualifier.len > 0);
    for (units[call.unit].imports) |import| {
        if (!std.mem.eql(u8, import.alias, qualifier)) continue;
        for (units) |unit| {
            if (std.mem.eql(u8, unit.resolved, import.target)) return unit;
        }
        return null;
    }
    return null;
}

/// Breadth-first search from `start`'s callees: true when a path leads back to `start`. Each
/// function enters the queue at most once, so the search is bounded by the function count.
fn reaches(graph: Graph, start: u32, seen: []bool, queue: []u32) bool {
    assert(seen.len + 1 == graph.starts.len);
    assert(queue.len == seen.len);
    @memset(seen, false);
    seen[start] = true;
    queue[0] = start;
    var head: u32 = 0;
    var tail: u32 = 1;
    while (head < tail) : (head += 1) {
        const node = queue[head];
        for (graph.targets[graph.starts[node]..graph.starts[node + 1]]) |target| {
            if (target == start) return true;
            if (seen[target]) continue;
            seen[target] = true;
            queue[tail] = target;
            tail += 1;
        }
    }
    assert(tail <= queue.len);
    return false;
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
        assert(middle < high);
        if (spans[middle].first == token) return spans[middle];
        if (spans[middle].first < token) low = middle + 1 else high = middle;
    }
    assert(low <= spans.len);
    return null;
}

fn scan_lines(path: []const u8, source: []const u8) FileStats {
    var stats = std.mem.zeroes(FileStats);
    stats.path = path;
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
        if (narrates_history(comment_of(line))) {
            if (stats.history_refs == 0) stats.history_refs_first_line = stats.lines;
            stats.history_refs += 1;
        }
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

/// The `//` comment on a line, without the slashes, or "" when there is none. Skips string and
/// character literals, and multiline string lines (`\\`), so "//" inside them is not a comment.
fn comment_of(line: []const u8) []const u8 {
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (std.mem.startsWith(u8, trimmed, "\\\\")) return "";
    var quote: u8 = 0;
    var index: usize = 0;
    while (index < line.len) : (index += 1) {
        const char = line[index];
        if (quote != 0) {
            if (char == '\\') index += 1 else if (char == quote) quote = 0;
        } else if (char == '"' or char == '\'') {
            quote = char;
        } else if (char == '/' and index + 1 < line.len and line[index + 1] == '/') {
            assert(index + 2 <= line.len);
            return line[index + 2 ..];
        }
    }
    assert(index >= line.len);
    return "";
}

/// Whether a comment narrates how the code came to be instead of what it does: a backlog task
/// id, a mutant, the factory's roles or task documents, or a quoted declaration. That history
/// belongs in commits and run journals, where it cannot go stale.
fn narrates_history(comment: []const u8) bool {
    if (comment.len == 0) return false;
    const scanned = comment[0..@min(comment.len, comment_scan_bytes_max)];
    if (contains_task_id(scanned)) return true;
    const phrases = [_][]const u8{
        "mutant",       "this task",    "the acceptance", "the evaluator",
        "the planner",  "the reviewer", "pub const ",     "pub fn ",
        "renamed from", "formerly",     "the old name",   "used to be",
    };
    comptime assert(phrases.len == 12);
    var lower_buffer: [comment_scan_bytes_max]u8 = undefined;
    const length = @min(comment.len, lower_buffer.len);
    const lower = std.ascii.lowerString(lower_buffer[0..length], comment[0..length]);
    assert(lower.len == length);
    for (phrases) |phrase| {
        if (std.mem.find(u8, lower, phrase) != null) return true;
    }
    return false;
}

/// Whether the text holds "T-" and at least three digits, not preceded by a letter or digit.
fn contains_task_id(text: []const u8) bool {
    assert(text.len <= comment_scan_bytes_max);
    var index: usize = 0;
    while (index + 5 <= text.len) : (index += 1) {
        if (text[index] != 'T' or text[index + 1] != '-') continue;
        if (index > 0 and std.ascii.isAlphanumeric(text[index - 1])) continue;
        const digits = text[index + 2 ..][0..3];
        if (std.ascii.isDigit(digits[0]) and std.ascii.isDigit(digits[1]) and
            std.ascii.isDigit(digits[2])) return true;
    }
    assert(index + 5 > text.len);
    return false;
}

/// Calls of `name(`, or of `qualifier.name(` when a qualifier is given.
fn count_calls(tree: *const Ast, qualifier: ?[]const u8, name: []const u8) u32 {
    assert(name.len > 0);
    var count: u32 = 0;
    var token: Ast.TokenIndex = 2;
    while (token + 1 < tree.tokens.len) : (token += 1) {
        if (tree.tokenTag(token) != .identifier or tree.tokenTag(token + 1) != .l_paren) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(token), name)) continue;
        if (qualifier) |wanted| {
            if (tree.tokenTag(token - 1) != .period) continue;
            if (!std.mem.eql(u8, tree.tokenSlice(token - 2), wanted)) continue;
        }
        count += 1;
    }
    assert(count <= tree.tokens.len);
    return count;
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
        summary.history_refs += file.history_refs;
        summary.parse_errors += file.parse_errors;
        summary.unbounded_loops += file.unbounded_loops;
        summary.swallowed_errors += file.swallowed_errors;
        summary.allocation_sites += file.allocation_sites;
        summary.vacuous_asserts += file.vacuous_asserts;
        summary.guarded_asserts += file.guarded_asserts;
        summary.fuzz_tests += file.fuzz_tests;
        summary.dead_declarations += file.dead_declarations;
        if (file.alloc_untested) summary.alloc_untested_files += 1;
    }
    for (functions) |function| {
        summary.fn_lines_max = @max(summary.fn_lines_max, function.lines);
        summary.asserts += function.asserts;
        if (function.recursive) summary.recursive_fns += 1;
        if (function.lines >= density_lines_min) {
            summary.density_functions += 1;
            summary.density_asserts += function.asserts;
        }
    }
    if (summary.density_functions > 0) {
        const numerator: f64 = @floatFromInt(summary.density_asserts);
        const denominator: f64 = @floatFromInt(summary.density_functions);
        summary.assert_density = numerator / denominator;
    }
    assert(summary.recursive_fns <= summary.functions);
    assert(summary.density_functions <= summary.functions);
    assert(summary.density_asserts <= summary.asserts);
    return summary;
}

/// Test helper: analyzes `sources` as the files `paths`, then marks recursion.
fn analyze_for_test(
    arena: std.mem.Allocator,
    paths: []const []const u8,
    sources: []const [:0]const u8,
) !Collection {
    assert(paths.len == sources.len);
    var collection: Collection = .{};
    for (paths, sources) |path, source| try analyze_source(arena, path, source, &collection);
    try mark_recursion(arena, &collection);
    mark_alloc_untested(&collection);
    assert(collection.files.items.len == paths.len);
    return collection;
}

test "line_of finds the line containing an offset" {
    const starts = [_]u32{ 0, 4, 10 };
    try std.testing.expectEqual(@as(u32, 0), line_of(&starts, 0));
    try std.testing.expectEqual(@as(u32, 0), line_of(&starts, 3));
    try std.testing.expectEqual(@as(u32, 1), line_of(&starts, 4));
    try std.testing.expectEqual(@as(u32, 2), line_of(&starts, 99));
}

test "complexity counts decision points per function, apart from nested functions and tests" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn flat(a: u32) u32 {
        \\    return a + 1;
        \\}
        \\fn branchy(a: u32, b: ?u32, c: anyerror!u32) u32 {
        \\    if (a > 1 and a < 9 or a == 0) return 0 else if (a == 5) return 1;
        \\    var i: u32 = 0;
        \\    while (i < a) : (i += 1) {}
        \\    for (0..a) |_| {}
        \\    const d = b orelse 0;
        \\    const e = c catch 0;
        \\    return switch (a) {
        \\        1 => d,
        \\        2, 3 => e,
        \\        else => 7,
        \\    };
        \\}
        \\fn Outer(comptime n: u32) type {
        \\    return struct {
        \\        fn inner(x: u32) bool {
        \\            return x < n or x > 2 * n;
        \\        }
        \\    };
        \\}
        \\test "not a function" {
        \\    if (flat(1) == 2) {}
        \\}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"a.zig"}, &.{source});
    const functions = collection.functions.items;
    try std.testing.expectEqual(@as(usize, 4), functions.len);
    try std.testing.expectEqualStrings("flat", functions[0].name);
    try std.testing.expectEqual(@as(u32, 1), functions[0].complexity);
    // Two ifs, an and, an or, a while, a for, an orelse, a catch and three prongs.
    try std.testing.expectEqual(@as(u32, 1 + 11), functions[1].complexity);
    // `Outer` holds `inner`, whose `or` counts for `inner` alone.
    try std.testing.expectEqual(@as(u32, 1), functions[2].complexity);
    try std.testing.expectEqual(@as(u32, 2), functions[3].complexity);
    const file = collection.files.items[0];
    try std.testing.expectEqual(@as(u32, 1 + 12 + 1 + 2), file.complexity);
    try std.testing.expectEqual(@as(u32, 12), file.complexity_fn_max);
}

test "analyze_function counts asserts and detects direct recursion" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn walk(n: u32) u32 {
        \\    assert(n < 10);
        \\    if (n == 0) return 0;
        \\    return walk(n - 1);
        \\}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    const functions = collection.functions.items;
    try std.testing.expectEqual(@as(usize, 1), functions.len);
    try std.testing.expectEqual(@as(u32, 1), functions[0].asserts);
    try std.testing.expect(functions[0].recursive);
}

test "analyze_function counts std.testing expect calls as asserts, and not helpers named expect_" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn check(n: u32) !void {
        \\    try std.testing.expect(n < 10);
        \\    try testing.expectEqual(@as(u32, 1), n);
        \\    try expectError(error.A, f(n));
        \\    try expect_config_error(n);
        \\    try other.expect(n);
        \\    try expectation(n);
        \\}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    const functions = collection.functions.items;
    try std.testing.expectEqual(@as(usize, 1), functions.len);
    try std.testing.expectEqual(@as(u32, 3), functions[0].asserts);
}

test "analyze_function excludes nested methods from the outer function" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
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
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    const functions = collection.functions.items;
    try std.testing.expectEqual(@as(usize, 2), functions.len);
    try std.testing.expectEqualStrings("Queue", functions[0].name);
    try std.testing.expectEqual(@as(u32, 6), functions[0].lines);
    try std.testing.expectEqual(@as(u32, 1), functions[0].asserts);
    try std.testing.expectEqualStrings("push", functions[1].name);
    try std.testing.expectEqual(@as(u32, 5), functions[1].lines);
    try std.testing.expectEqual(@as(u32, 2), functions[1].asserts);
    try std.testing.expect(!functions[0].recursive);
    try std.testing.expect(!functions[1].recursive);
}

test "mutual recursion and self. calls are cycles; a leaf is not" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn even(n: u32) bool {
        \\    return if (n == 0) true else odd(n - 1);
        \\}
        \\fn odd(n: u32) bool {
        \\    return if (n == 0) false else even(n - 1);
        \\}
        \\fn leaf() void {}
        \\const Tree = struct {
        \\    fn visit(self: *Tree) void {
        \\        leaf();
        \\        self.visit();
        \\    }
        \\};
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    const functions = collection.functions.items;
    try std.testing.expectEqual(@as(usize, 4), functions.len);
    try std.testing.expect(functions[0].recursive);
    try std.testing.expect(functions[1].recursive);
    try std.testing.expect(!functions[2].recursive);
    try std.testing.expect(functions[3].recursive);
    const summary = summarize(collection.files.items, functions);
    try std.testing.expectEqual(@as(u32, 3), summary.recursive_fns);
}

test "calls through @import resolve to the imported file" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    // `parse` calling `b.parse` is a call to another function, not recursion; `ping` and `pong`
    // call each other across the two files; `cursor.parse(` is a method on a value: no edge.
    const a =
        \\const b = @import("b.zig");
        \\fn parse(cursor: *Cursor) void {
        \\    b.parse();
        \\    cursor.parse();
        \\}
        \\fn ping() void {
        \\    b.pong();
        \\}
    ;
    const b =
        \\const a = @import("./a.zig");
        \\fn parse() void {}
        \\fn pong() void {
        \\    a.ping();
        \\}
    ;
    const paths = [_][]const u8{ "dir/a.zig", "dir/b.zig" };
    const collection = try analyze_for_test(arena_state.allocator(), &paths, &.{ a, b });
    const functions = collection.functions.items;
    try std.testing.expectEqual(@as(usize, 4), functions.len);
    try std.testing.expect(!functions[0].recursive); // a.parse
    try std.testing.expect(functions[1].recursive); // a.ping
    try std.testing.expect(!functions[2].recursive); // b.parse
    try std.testing.expect(functions[3].recursive); // b.pong
}

test "scan_tokens counts unbounded loops, swallowed errors and allocations outside tests" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn run(gpa: Allocator) !void {
        \\    while (true) {}
        \\    while (true) {} // unbounded: the event loop
        \\    while (running) {}
        \\    step() catch {};
        \\    step() catch |_| {};
        \\    step() catch |err| return err;
        \\    const items = try gpa.alloc(u8, 16);
        \\    try list.append(gpa, 1);
        \\    _ = items.len;
        \\}
        \\test "tests may do anything" {
        \\    while (true) {}
        \\    step() catch {};
        \\    _ = try gpa.alloc(u8, 1);
        \\}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    const stats = collection.files.items[0];
    try std.testing.expectEqual(@as(u32, 1), stats.unbounded_loops);
    try std.testing.expectEqual(@as(u32, 2), stats.swallowed_errors);
    try std.testing.expectEqual(@as(u32, 2), stats.allocation_sites);
    try std.testing.expectEqual(@as(u32, 1), stats.tests);
    const summary = summarize(collection.files.items, collection.functions.items);
    try std.testing.expectEqual(@as(u32, 1), summary.alloc_untested_files);
}

test "allocation-failure and fuzz tests are counted, and cover a file that allocates" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn copy(gpa: Allocator, bytes: []const u8) ![]u8 {
        \\    return gpa.dupe(u8, bytes);
        \\}
        \\test "every allocation can fail" {
        \\    try std.testing.checkAllAllocationFailures(std.testing.allocator, copy_one, .{});
        \\}
        \\test "parse never panics" {
        \\    try std.testing.fuzz({}, parse_one, .{});
        \\    fuzz(1);
        \\}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    const stats = collection.files.items[0];
    try std.testing.expectEqual(@as(u32, 1), stats.alloc_failure_tests);
    try std.testing.expectEqual(@as(u32, 1), stats.fuzz_tests);
    const summary = summarize(collection.files.items, collection.functions.items);
    try std.testing.expectEqual(@as(u32, 0), summary.alloc_untested_files);
    try std.testing.expectEqual(@as(u32, 1), summary.fuzz_tests);
}

test "an allocating method counts only when it takes an allocator" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\const Ring = struct {
        \\    store: std.mem.Allocator,
        \\    fn fill(self: *Ring, history: *History, token: u32) !void {
        \\        history.append(token);
        \\        try self.items.append(self.store, token);
        \\        const arena = self.state.allocator();
        \\        _ = try std.fmt.allocPrint(arena, "{d}", .{token});
        \\        _ = try std.ArrayList(u8).initCapacity(std.testing.allocator, 4);
        \\        _ = try self.items.toOwnedSlice(size_of(arena));
        \\        const items = try self.pool.create(Node);
        \\        _ = items;
        \\    }
        \\};
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    // `self.store`, the bound `arena` and `std.testing.allocator`; not the ring's `append`, an
    // allocator nested in another call, or a `create` on a value that is no allocator.
    try std.testing.expectEqual(@as(u32, 3), collection.files.items[0].allocation_sites);
}

test "a test sibling's allocation-failure test covers the file it tests, and only that file" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const allocates =
        \\fn copy(gpa: Allocator, bytes: []const u8) ![]u8 {
        \\    return gpa.dupe(u8, bytes);
        \\}
    ;
    const covers =
        \\test "every allocation can fail" {
        \\    try std.testing.checkAllAllocationFailures(std.testing.allocator, copy_one, .{});
        \\}
    ;
    const covers_nothing =
        \\test "copies" {
        \\    try std.testing.expect(true);
        \\}
    ;
    const paths = [_][]const u8{
        "src/model/reference.zig", "src/model/reference_test.zig", // covered by its sibling
        "src/model/weights.zig", "src/model/weights_test.zig", // a sibling with no such test
        "src/cli/forward.zig", "src/model/forward_test.zig", // a test file in another directory
    };
    const sources = [_][:0]const u8{
        allocates, covers, allocates, covers_nothing, allocates, covers,
    };
    const collection = try analyze_for_test(arena_state.allocator(), &paths, &sources);
    const files = collection.files.items;
    try std.testing.expect(!files[0].alloc_untested);
    try std.testing.expect(files[2].alloc_untested);
    try std.testing.expect(files[4].alloc_untested);
    const summary = summarize(files, collection.functions.items);
    try std.testing.expectEqual(@as(u32, 2), summary.alloc_untested_files);
}

test "dead declarations are the private file-scope names nothing else in the file holds" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\const std = @import("std");
        \\const unused_alias = std.mem;
        \\const used = 4;
        \\pub const exported = 5;
        \\fn helper() u32 {
        \\    return used;
        \\}
        \\fn orphan() void {}
        \\pub fn run() u32 {
        \\    return helper();
        \\}
        \\var counter: u32 = 0;
        \\const width = 2;
        \\fn area(self: Shape) u32 {
        \\    return self.width;
        \\}
        \\export fn entry() void {}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    // `width` is held by a field access too, so it counts as used; `area` is dead.
    const expected = [_]struct { u32, []const u8 }{
        .{ 2, "unused_alias" }, .{ 8, "orphan" }, .{ 12, "counter" }, .{ 14, "area" },
    };
    try std.testing.expectEqual(expected.len, collection.dead.items.len);
    for (expected, collection.dead.items) |want, dead| {
        try std.testing.expectEqual(want[0], dead.line);
        try std.testing.expectEqualStrings(want[1], dead.name);
    }
    try std.testing.expectEqual(@as(u32, 4), collection.files.items[0].dead_declarations);
    const summary = summarize(collection.files.items, collection.functions.items);
    try std.testing.expectEqual(@as(u32, 4), summary.dead_declarations);
}

test "vacuous asserts are counted per file, by line" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const source =
        \\fn reset(count: *u32) void {
        \\    count.* = 0;
        \\    assert(count.* == 0);
        \\}
    ;
    const collection = try analyze_for_test(arena_state.allocator(), &.{"x.zig"}, &.{source});
    try std.testing.expectEqual(@as(u32, 1), collection.files.items[0].vacuous_asserts);
    try std.testing.expectEqual(@as(usize, 1), collection.vacuous.items.len);
    try std.testing.expectEqual(@as(u32, 3), collection.vacuous.items[0].line);
}

test {
    _ = layers;
    _ = mutants;
    _ = reach;
    _ = vacuous;
}

test "comment_of" {
    try std.testing.expectEqualStrings(" what it does", comment_of("x = 1; // what it does"));
    try std.testing.expectEqualStrings("", comment_of("const url = \"http://x\";"));
    try std.testing.expectEqualStrings(" c", comment_of("const q = '\"'; // c"));
    try std.testing.expectEqualStrings("", comment_of("    \\\\ a // b"));
    try std.testing.expectEqualStrings("/ doc", comment_of("/// doc"));
}

test "narrates_history" {
    try std.testing.expect(narrates_history(" kills the mutant that dropped the guard"));
    try std.testing.expect(narrates_history(" added for T-" ++ "023"));
    try std.testing.expect(narrates_history(" the three relations This Task names"));
    try std.testing.expect(narrates_history(" was `pub const tensor_count_max: u64 = 4096`"));
    try std.testing.expect(narrates_history(" Renamed from `acceptance_file`"));
    try std.testing.expect(narrates_history(" this used to be the acceptance file"));
    try std.testing.expect(!narrates_history(" the shard count is at most 8"));
    try std.testing.expect(!narrates_history(" a T-shaped split; LT-1234 is not an id"));
    try std.testing.expect(!narrates_history(""));
}

test "contains_marker" {
    try std.testing.expect(contains_marker("// TO" ++ "DO: later"));
    try std.testing.expect(!contains_marker("const todo_list = 1;"));
}
