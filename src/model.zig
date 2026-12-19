//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Nothing is re-exported; the area's files are imported by path.

test {
    _ = @import("model/config.zig");
    _ = @import("model/attention.zig");
    _ = @import("model/ffn.zig");
    _ = @import("model/image_writer.zig");
    _ = @import("model/output_head.zig");
    _ = @import("model/layer.zig");
    _ = @import("model/ple.zig");
    _ = @import("model/ple_test.zig");
    _ = @import("model/delta_net.zig");
    _ = @import("model/forward.zig");
    _ = @import("model/reference.zig");
    _ = @import("model/reference_test.zig");
    _ = @import("model/session.zig");
    _ = @import("model/config_rules.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/config_validate_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
}
