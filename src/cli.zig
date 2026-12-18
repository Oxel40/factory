//! The area root of `src/cli/`: `src/main.zig`'s test block names this file, and this file names
//! every file of the area, so a file added under `src/cli/` is referenced here rather than in
//! `src/main.zig`. Zig analyzes only what it references: a file no other file names reaches the
//! build through the block below, and its tests run because of it. Nothing is
//! re-exported; the area's files are imported by path from the files above them.

test {
    _ = @import("cli/dequantize.zig");
    _ = @import("cli/forward.zig");
    _ = @import("cli/forward_fixture.zig");
    _ = @import("cli/forward_head_test.zig");
    _ = @import("cli/forward_image.zig");
    _ = @import("cli/forward_ple_test.zig");
    _ = @import("cli/forward_session_test.zig");
    _ = @import("cli/forward_test.zig");
    _ = @import("cli/forward_walk_test.zig");
    _ = @import("cli/inspect.zig");
    _ = @import("cli/report.zig");
    _ = @import("cli/run.zig");
}
