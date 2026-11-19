## T-018: Memory-map the model shards
status: in-progress

Milestone M0. The I/O half of the original T-008, on top of T-008's `shard_path` and
`ModelFiles`.

In `src/gguf/model_files.zig`, add
`pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !ModelFiles`:

- Memory-map `path` read-only (`std.Io.File.MemoryMap`) and parse it with T-007.
- If its metadata has `split.count` (u16) greater than 1, open and map each sibling from
  `shard_path` too.
- `close(files: *ModelFiles, io)` unmaps everything; on an error part-way through `open`, every
  shard mapped so far is unmapped.

### Acceptance
- Opening files is covered by T-010's CLI against the real model, not by unit tests. Plan only
  `open` and `close`: a signature and prose are enough, with no prototype or mutants for code no
  unit test can reach.

