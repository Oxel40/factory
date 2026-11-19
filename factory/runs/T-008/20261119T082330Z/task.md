## T-008: Model shard names and tensor lookup
status: in-progress

Milestone M0. The pure half of opening the real model (`docs/GGUF.md`, "Split files"). Split
from the original T-008, whose planner ran out of time: memory mapping is now T-018. Everything
here is unit-testable without touching a file.

Add `src/gguf/model_files.zig`:

- `pub fn shard_path(buffer: []u8, first: []const u8, index: u16, count: u16) ![]const u8`:
  given the first shard's path, return the path of shard `index` (1-based) by replacing
  `-00001-of-0000N.gguf` with `-0000K-of-0000N.gguf` (5 digits each). A path that doesn't end in
  that pattern while `count > 1` is `error.InvalidShardName`; `count` over
  `shard_count_max = 8` is `error.TooManyShards`; a `buffer` too short is `error.PathTooLong`.
- `pub const ModelFiles` holding up to `shard_count_max` parsed `File`s (T-007) with their bytes,
  and `pub fn find_tensor(files: *const ModelFiles, name: []const u8) ?Tensor`, where
  `Tensor = struct { info: TensorInfo, data: []const u8 }`. It searches every shard in order.
- No file I/O and no memory mapping in this task.

### Acceptance
- Tests for `shard_path`: shard 1 and shard 2 of a two-shard name, the last shard of an 8-shard
  name, a non-split name with `count == 1` returned unchanged, a malformed name, `count` 9, and a
  buffer one byte short.
- Tests for `find_tensor` over a `ModelFiles` of two shards built in memory with the T-006
  builder: a tensor found in each shard, its `data` slice is the right bytes, and a missing name
  is `null`.

