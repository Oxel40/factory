# T-018 round 1 — implementer

## Summary

Implemented the plan in one file: `src/gguf/model_files.zig` now owns the I/O half of opening a
model.

- `ModelFiles` gained `maps: [shard_count_max]?MemoryMap` and `allocator: ?std.mem.Allocator`,
  both defaulted, so the existing `.{}` fixtures still compile. Its doc comment states the
  invariant the plan names: `maps[0..shard_count]` hold the live maps of
  `files[0..shard_count]`, slot for slot; `maps[shard_count..]` are null.
- `path_bytes_max` (4096 bytes), `key_split_count` (`"split.count"`), `OpenError`
  (= `InvalidSplitCount` ∪ `Error` ∪ `gguf_file.Error` ∪ `File.OpenError` ∪ `File.StatError` ∪
  `MemoryMap.CreateError`), and the `comptime` block over the new constants.
- `open_shard(io, allocator, path, slot, map_slot)`: `cwd().openFile(io, path, .{
  .allow_directory = false })` → `errdefer handle.close(io)` → `stat` →
  `createMemoryMap` with `.protection = .{ .read = true, .write = false }` and
  **`.populate = false`** → `errdefer mapped.destroy(io)` → `gguf_file.parse` → the two asserts
  comparing `slot.bytes` with `mapped.memory` → `map_slot.* = mapped` last. The `errdefer`s are
  registered handle-then-map, so on any error the unmap runs before the close.
- `split_count`: absent key → 1; non-`uint16` or 0 → `InvalidSplitCount`; over
  `shard_count_max` → `TooManyShards`; no asserts (plan §4: each candidate would restate the
  guard two lines above).
- `open`: `PathTooLong` guard before anything is opened; `errdefer close(&files, io)`; shard 1
  first, then `for (2..(count + 1))` deriving each sibling with `shard_path` into a per-iteration
  `path_bytes_max` buffer; `shard_count` advanced only after a shard parsed whole; the two
  postcondition asserts.
- `close`: per slot, the pairing asserts, `mapped.file` read **before** `destroy`,
  `destroy` → `handle.close` → slot nulled; then `gguf_file.deinit` over
  `files.files[0..shard_count]` when an allocator was recorded; `shard_count = 0` last.
- Header paragraph rewritten: the "Nothing here opens a file … T-018's job" sentence and the
  "(a memory map, as of T-018)" sentence now describe what the code does.

No new test, no change to any other file, per the plan's §7 and the task's acceptance.

Beyond the plan's `zig build` / `zig build test` (see Deviations: those never analyze these
bodies), I built the file out-of-tree in `$TMPDIR` with a throwaway `main` that calls `open` and
`close`, and ran it against the real model. Everything §7 lists as negative space that a run can
reach came out as the plan says:

- 2 shards mapped, 54,817,524,224 and 28,800,138,432 bytes, `shard_count == 2`; shard 1 parsed
  1223 tensors / 67 entries, shard 2 1 tensor / 3 entries; `bytes` views equal `memory` in both.
- `find_tensor("per_layer_token_embd.weight")` resolved — the 28,800,138,240-byte tensor that
  only shard 2 declares — at offset 0, first byte read back 81.
- `close` → `shard_count == 0`, both map slots null, and `find_tensor` afterwards answers null.
- The second shard's own path as the argument → `error.InvalidShardName` (after shard 1 parsed),
  and `close`'s `errdefer` released shard 1: a `DebugAllocator` reported **no leaks**
  (`deinit() == .ok`) on that failure path and on the success path.
- A 5000-byte path → `error.PathTooLong`; a real directory → `error.IsDir` (from `openFile`,
  with `.allow_directory = false`); a missing file → `error.FileNotFound`; a **relative** path
  works (`cwd()` + `openFile`).
- Laziness: whole open+parse of the 83.6 GB model took ~30 ms. 3000 open/close rounds kept
  `/proc/<pid>/status` VmSize at 11 MB and the fd count at 3 — no leaked mapping, no leaked
  handle. With std's default `populate = true` this would have been minutes and tens of GB.

Scratch tree deleted afterwards; nothing outside the worktree's `src/` changed.

## Files changed

- `src/gguf/model_files.zig` (+148 / −8) — the only file touched.

## Deviations from the plan

1. **§4's `open` loop does not compile as written.** The plan has
   `for (2..(count + 1)) |number|` and passes `number` to `shard_path`'s `u16` index; in Zig 0.17
   a for-range loop variable is `usize`, so that is a hard compile error ("unsigned 16-bit int
   cannot represent all possible unsigned 64-bit values"). Closest correct thing, keeping the
   plan's arithmetic and its comment: name the loop variable `offset`, then
   `const number: u16 = @intCast(offset);` and `const slot: u16 = number - 1;`. `slot` is `u16`
   rather than the plan's implied integer so that `usize` is never named in code — naming it there
   moves the advisory `explicit-int-sizes` from 0 to 1 (observed).
2. **§6 step 6 and §8's "build/test pass" cannot show either of those.** Nothing references
   `open`, `close`, `open_shard` or `split_count` (no CLI until T-010, no test by §7), so Zig never
   analyzes their bodies: `zig build` and `zig build test` succeed whether or not that code
   compiles. §8's claim that the sketch "compiled" in a scratch copy is vacuous — the sketch, as
   written, does not. I therefore compiled the real file with its bodies instantiated, out of tree,
   and used the runs listed under Summary as the evidence §7 asks for. This is why I did not take
   the plan's green build as proof.
3. `path_bytes_max` and `key_split_count` are `pub`; the plan's constants table gives names but no
   visibility, and `file.zig` makes its one key (`key_general_alignment`) `pub`. Nothing else.

## Feedback addressed

Round 1 — none given.

## Fitness

`zig build`, `zig build test` (106 tests), `zig fmt src build.zig` (no changes needed), and
`fitness/run.sh . "$TMPDIR/fitness"`: **all gates pass**.

| metric | value | gate |
|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | pass |
| fn_lines_max | 40 (≤ 70) | pass — `open` 26, `open_shard` 22, `close` 17 |
| line_length_max | 98 (≤ 100) | pass; `awk 'length($0)>98'` finds nothing |
| assert_density | 2.56 (≥ 2) | pass; baseline 2.59, plan predicted 2.55 |
| recursive_fns | 0 | pass (`open → close` is one edge; `close` calls nothing here bare) |
| unbounded_loops / swallowed_errors / parse_errors / todo_count | 0 | pass |
| tests | 106 | pass — no test added or removed |
| usize_count | 0 | pass (advisory, no increase) |
| allocation_sites | 2 | unchanged |
| loc | 5159 | plan predicted 5150 |

## Concerns

- **The new functions are compiled by nothing in the tree.** Until T-010's CLI calls `open`, a
  broken body in `open`/`close`/`open_shard`/`split_count` passes `zig build` silently — that is
  how the plan's own sketch shipped a compile error. If the evaluator wants an anchor now, the
  cheapest one is a single test that calls `open` on a path that cannot exist and expects
  `error.FileNotFound`: no GGUF file on disk and no `gguf_builder` change, so it avoids both
  reasons §7 gives for not testing. I did not add it because §7 names no test declaration.
- `split_count`'s `InvalidSplitCount` / `TooManyShards` paths and the unmap-on-the-way-out for a
  *corrupt sibling* were reasoned about, not exercised: the real model's `split.count` is
  `uint16` 2, so only the happy path and the `shard_path` refusal could be run. Both share
  `open`'s single `errdefer`, which the failure-path leak check did cover.
- Only shard 1's `split.count` is read; a sibling declaring a different count is not cross-checked,
  and `split.no` / `split.tensors.count` are never read — §9 lists these as out of scope, and no
  error name exists for them.
- `OpenError` is wide (47 error names, mostly std's operating errors passed through unchanged, per
  plan assumption 3). T-010 will have to turn those into a message a human can act on.
- `close` tolerates a hand-assembled `ModelFiles` (null maps, no recorded allocator) rather than
  asserting on one, because the `find_tensor` tests in this file build exactly that. It is
  idempotent: slots are nulled and `shard_count` zeroed, so a second call releases nothing twice.
