//! The product's entry point, and nothing more: `main` takes the process's own inputs — its
//! argument vector, its `std.Io` and the allocator the process was started with — hands them to
//! `cli/run.zig`, and exits with the status that file answers. The commands live under `src/cli/`:
//! `cli/run.zig` decides what an argument list asks for, and `cli/inspect.zig` and
//! `cli/dequantize.zig` print the two reports.
//!
//! The exit status is the CLI's, not this file's: 0 when a command ran, 2 when the argument list
//! named no command, and 1 when a command could not finish: either the status `cli/run.zig`
//! answers for it, or an error out of `main`, which Zig answers with status 1. Neither is
//! swallowed here.

const std = @import("std");

const cli_run = @import("cli/run.zig");

pub fn main(init: std.process.Init) !void {
    // `toSlice` puts the program name first, and an empty command line has no entry at all: `run`
    // takes the whole vector and removes that name itself.
    const argv: []const [:0]const u8 = try init.minimal.args.toSlice(init.arena.allocator());
    std.process.exit(try cli_run.run(init.io, init.gpa, argv));
}

test {
    _ = @import("cli.zig");
    _ = @import("gguf.zig");
    _ = @import("model.zig");
    _ = @import("ops.zig");
    _ = @import("quant.zig");
}
