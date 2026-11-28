//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Zig analyzes only what it references: a file no other file names
//! reaches the build through the block below, and the tests of `src/model/` run because of it.
//! Nothing is re-exported; the area's files are imported by path from the files above them.

test {
    _ = @import("model/config.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
}
