//! The fixture every area that opens a model file builds its tests on: one whole small GGUF shard
//! written by `gguf/builder.zig`, the tensor and shard names it carries, and the path a file
//! written into `std.testing.tmpDir` has when `gguf/model_files.zig`'s `open` resolves it against
//! the working directory. Tests are its only callers, as they are `gguf/builder.zig`'s: nothing in
//! the runtime imports this file, and the runtime reads model files through `file.zig` and
//! `model_files.zig`.

const std = @import("std");
const assert = std.debug.assert;

const gguf_builder = @import("builder.zig");
const gguf_file = @import("file.zig");

/// The one tensor of the shard `build_shard` below writes, and that shard's own name. Units of
/// `fixture_row_elements`: elements in that tensor's row.
pub const fixture_tensor_name: []const u8 = "t";
pub const fixture_row_elements: u64 = 12;
pub const fixture_shard_name: []const u8 = "model.gguf";

/// Where `std.testing.tmpDir` writes, relative to the process's working directory
/// (`std/testing.zig`, `tmpDir`), and the directory `gguf/model_files.zig`'s `open` resolves a
/// path against: the same working directory. Joining these names the file a test just wrote.
pub const tmp_subdirectory: []const u8 = ".zig-cache/tmp";

/// Test helper: the whole one-shard model of the calling test, built into `buffer` by
/// `gguf/builder.zig`: the 24-byte header, no metadata entries, one F32 tensor info of
/// `fixture_row_elements` elements at offset 0, padding out to the default alignment, then
/// `data`. A file with no `split.count` entry is a model of one shard, so `open` opens this path
/// and no other, and a file with no metadata entries has no `general.architecture`.
pub fn build_shard(buffer: []u8, data: []const u8) gguf_builder.Error![]const u8 {
    // Precondition: F32 prices four bytes an element, so this is the whole data section.
    assert(@as(u64, data.len) == fixture_row_elements * 4);
    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 1, 0);
    try builder.add_tensor(fixture_tensor_name, &.{ fixture_row_elements, 1, 1, 1 }, .f32, 0);
    return builder.finish(gguf_file.alignment_default, data);
}

/// Test helper: `buffer` filled with the path of `name` inside `tmp`, answered as a view into it.
/// The three parts are joined by two slashes, and nothing else is written.
pub fn tmp_path(buffer: []u8, tmp: *const std.testing.TmpDir, name: []const u8) []const u8 {
    assert(@as(u64, name.len) > 0); // Paired: an empty name would end in a slash.
    // The join's own length, from the three parts the writer below copies and the two slashes
    // between them: the precondition is on it, not on a caller's buffer size. Units: bytes.
    const join_bytes: u64 = @as(u64, tmp_subdirectory.len) + @as(u64, tmp.sub_path.len) +
        name.len + 2;
    assert(@as(u64, buffer.len) >= join_bytes); // Precondition: the buffer holds what is written.
    var written: u64 = 0; // units: bytes of `buffer` used
    for ([_][]const u8{ tmp_subdirectory, &tmp.sub_path, name }) |part| {
        if (written > 0) { // a slash between the parts, never before the first
            buffer[written] = '/';
            written += 1;
        }
        @memcpy(buffer[written .. written + part.len], part);
        written += @as(u64, part.len);
    }
    // Postconditions on the bytes just written: the count is the three parts and two slashes, and
    // the last byte is the name's, so a part dropped or reordered answers a different path.
    assert(written == join_bytes);
    assert(buffer[written - 1] == name[name.len - 1]);
    return buffer[0..written];
}
