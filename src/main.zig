//! Product entry point. Placeholder until the first backlog task defines the product.

const std = @import("std");
const assert = std.debug.assert;

pub fn main(init: std.process.Init) !void {
    const message = "app: nothing built yet\n";
    var buffer: [256]u8 = undefined;
    comptime assert(message.len > 0);
    comptime assert(message.len <= buffer.len); // One write, never a partial flush.

    var stdout: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
    try stdout.interface.writeAll(message);
    try stdout.interface.flush();
}

test "the product builds and its test step runs" {
    try std.testing.expect(true);
}

test {
    _ = @import("gguf/cursor.zig");
}

test {
    _ = @import("gguf/header.zig");
}

test {
    _ = @import("gguf/metadata.zig");
}

test {
    _ = @import("gguf/tensor_type.zig");
}

test {
    _ = @import("gguf/tensor_info.zig");
}

test {
    _ = @import("gguf/builder.zig");
}

test {
    _ = @import("gguf/file.zig");
}

test {
    _ = @import("gguf/model_files.zig");
}

test {
    _ = @import("model/config.zig");
}
