## T-039: Test opening a two-shard model from a temporary directory
status: in-progress

`model_files.open` and `close` (`src/gguf/model_files.zig`) are covered only by the `inspect`
run on the real model, so 9 to 11 mutation survivors sit in `open` and `open_shard`: the mmap
options, the path ceiling, the loop that opens the sibling shards, and the unmapping on errors.
Unit tests may now use `std.Io` with a temporary directory (`std.testing.tmpDir`). They still
never read the real model.

- Build a two-shard model with the T-006 builder (`split.count = 2`, shard names from
  `shard_path`), write both shards into a temporary directory, then `open` the first one.
- Tests: a tensor found in each shard with its exact bytes; `close` twice is safe; a path over
  the length limit fails before any file is touched; a missing second shard is an error, the
  first shard is unmapped again, and the testing allocator reports no leak.

### Acceptance
- `fitness/mutate.sh` over `src/gguf/model_files.zig` leaves no survivor in `open`,
  `open_shard` or `close`. The implementer's report lists any that remain with one line on why
  no test can tell them apart.
- Only tests change; no product behaviour does.

