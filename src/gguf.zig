//! The area root of `src/gguf/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/gguf/` is referenced here rather
//! than in `src/main.zig`. Zig analyzes only what it references: a file no other file names
//! reaches the build through one of the blocks below, and its tests run because of them. Nothing
//! is re-exported: the area's files are imported by path from the files above them, and
//! `build.zig` hands `src/gguf/tensor_type.zig` to `tests/golden/` as a module of its own.

test {
    _ = @import("gguf/builder.zig");
}

test {
    _ = @import("gguf/cursor.zig");
}

test {
    _ = @import("gguf/file.zig");
}

test {
    _ = @import("gguf/fuzz.zig");
}

test {
    _ = @import("gguf/header.zig");
}

test {
    _ = @import("gguf/metadata.zig");
}

test {
    _ = @import("gguf/model_files.zig");
}

test {
    _ = @import("gguf/tensor_info.zig");
}

test {
    _ = @import("gguf/tensor_type.zig");
}

test {
    _ = @import("gguf/testing.zig");
}
