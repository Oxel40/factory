## T-008: Model shards and memory mapping
status: in-progress

Milestone M0. Open the real model: two shards, memory-mapped read-only (`docs/GGUF.md`, "Split
files").

Add `src/gguf/model_files.zig`: `pub const ModelFiles` and
`pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !ModelFiles`:

- Memory-map `path` read-only (`std.Io.File.MemoryMap`) and parse it with T-007.
- If its metadata has `split.count` (u16) greater than 1, derive each sibling's path by replacing
  `-00001-of-0000N.gguf` with `-0000K-of-0000N.gguf` (5 digits, 1-based) and open those too. A
  path that doesn't end in that pattern while `split.count > 1` is `error.InvalidShardName`.
  More than `shard_count_max = 8` is `error.TooManyShards`.
- `pub fn find_tensor(files: *const ModelFiles, name: []const u8) ?Tensor`, where
  `Tensor = struct { info: TensorInfo, data: []const u8 }` (it searches every shard).
- `close(files: *ModelFiles, io)` unmaps everything.

### Acceptance
- Unit tests build the shard names from a path: valid names, a non-split name, and a malformed
  one. Opening files is covered by T-010's CLI against the real model, not by unit tests.

