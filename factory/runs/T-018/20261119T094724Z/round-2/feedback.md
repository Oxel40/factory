VERDICT: APPROVE

Round 2 ships the anchor round 1 asked for, and this time the compiler — and a run — read the
code. Everything the task and plan ask for is there, in one file, and every claim in plan §7's
negative space is reachable with real input. I killed 14 of 15 mutants I planted this session;
the one survivor is defensive code, not behaviour.

## Round-1 feedback: all four items addressed

1. **`:78` nothing referenced `open`/`close`** — `_ = &open; _ = &close;` is in the existing
   `comptime` block, and I measured its power myself in two scratch trees (worktree untouched):
   in a copy of round 1's tree, `mapped.destroy()` (in `close`), `handle.stat()` (in `open_shard`)
   and `value.nope` (in `split_count`) all leave `zig build test` **green**; in this round's tree
   all three fail, plus `openFile(io, path)` (arity), `.populated = false` (a made-up option
   field) and `gguf_file.deinit(shard)` (arity). 3/6 → 6/6. `open_shard` and `split_count` are
   reached through `open`, so one anchor covers the whole addition. It is not a test: 106 tests
   before and after, `loc` +13.
2. **`:321` `close`'s doc, closing once** — the sentence is there; `ModelFiles` is a value and a
   copy double-releases. No code change, correct call.
3. **weakest asserts** — `assert(files.shard_count >= 1)` is gone; the surviving
   `assert(files.shard_count == count)` is *load-bearing*, not decoration: with the shard-counter
   assignment pinned to 1, and with the loop range narrowed to `2..count`, the real-model run
   panics on it. `assert(key_split_count.len > 0)` stays, mirroring `file.zig:71`.
4. **`:300` `offset` renamed** to `number_from_range`; the `number → slot` arithmetic is
   unchanged and correct (`count` shards in slots `0..count-1`, number `n` in slot `n-1`, loop
   `2..count` runs `count-1` times; `count + 1` cannot overflow because `split_count` refused
   `> shard_count_max`).

## What I verified myself (scratch copies under `$TMPDIR`)

- `zig build test`: 106/106 in this tree.
- **Real model, shipped code**: `shard_count 2`; slot 0 = 54,817,524,224 bytes / 67 entries /
  1223 tensors, slot 1 = 28,800,138,432 / 3 / 1; both `bytes.ptr == maps[i].memory.ptr`;
  `find_tensor("per_layer_token_embd.weight")` → 28,800,138,240 bytes, first byte 81; whole open
  0.28 s — that is `.populate = false` (std's default is `true`, `MemoryMap.zig:57`). After
  `close`: `shard_count 0`, lookup null, second `close` a no-op.
- **Behaviour mutants against the real model**: slot `number - 1` → `number` (null map, leaked
  mapping); `shard_count = number` → `1`; range `2..(count + 1)` → `2..count`;
  `close`'s pairing assert reading `files.files[0]` instead of `[index]`; reading `mapped.file`
  *after* `destroy` — all five die, the last on std's own `EBADF` use-after-free check
  (`Threaded.zig:19963`), so the order fact in `close` is enforced by the run, not by the comment.
- **`split_count`'s guards, with synthetic GGUF files** (u64 key length + u32 type id, matching
  `metadata.zig:parse_entry`): no `split.count` → 1 shard, opened; `uint16 0` → `InvalidSplitCount`;
  `uint16 9` → `TooManyShards`; `uint16 65535` → `TooManyShards`; `uint32 2`, `int32 2`, `string "2"`
  → `InvalidSplitCount`. Deleting `count < 1` and deleting `count > shard_count_max` both end in an
  integer-overflow panic at `open:299` (`count + 1`), and moving the tag check below
  `value.uint16` panics with "access of union field 'uint16' while field 'uint32' is active".
  Every guard in `split_count` is load-bearing and every error name is reachable.
- **Corroboration of plan assumption 2** beyond the file on disk: the reference implementation
  writes `split.count` as u16 (`strata-llama/src/llama-quant.cpp:1118`, `gguf_set_val_u16`) and
  reads it into `uint16_t` (`llama-model-loader.cpp:595`). `uint16` is the format, not a lucky
  read of one file.
- **Cleanup on the failure path**: `split.count 2` with the sibling absent → `FileNotFound` with
  `VmSize` flat at 5,904 kB across the failure; a path naming shard 2 → `InvalidShardName`; a
  directory → `IsDir` (from `.allow_directory = false`, before any mapping); a 4097-byte path →
  `PathTooLong` before `openFile`; a 4096-byte path → std's `NameTooLong`, passed through, so
  `OpenError` covers what std actually reports. Deleting `errdefer close(&files, io)` from `open`
  makes `VmSize` climb 4 kB per failed open: the error-path unmap is observed, not asserted.
- `awk 'length($0)>98'` finds nothing in the changed file; the diff touches only
  `src/gguf/model_files.zig`; nothing outside the plan's path list changed; no new test, no
  builder change, no `main.zig` change.

## Metric-gaming check

The anchor is not a test and inflates no count: it exists so the compiler checks types, and I
measured that it does. No split functions to dodge `function-length` (max 40, unchanged), no
assertion added that restates a guard, `assert_density` 2.5467 is honest at 71 functions.

## Nits (non-blocking)

1. `src/gguf/model_files.zig:333` — `slot.* = null; // so a second 'close' releases nothing
   twice` overstates: `files.shard_count = 0` at the end is what makes a second `close` a no-op
   (dropping `slot.* = null` changed nothing across two `close` calls in a run). Keep the line —
   it maintains the doc's own invariant that `maps[shard_count..]` are null — and say that instead.
2. `:300` — `number_from_range` → `number` → `slot` is two `@intCast`s where plan §4 needed one.
   `for (1..count) |slot_index|` with `const number: u16 = @intCast(slot_index + 1);` keeps the
   index/count distinction the feedback asked for in one conversion. Cosmetic.
3. `:86` — the anchor is redundant the moment T-010's CLI calls `open`; delete it then rather
   than leaving a reference that looks like dead code.
4. `:83` `assert(key_split_count.len > 0)` fires only if the key literal becomes `""`. Consistent
   with `file.zig:71`, so fine as it stands.
5. Coverage boundary, for T-010 to inherit (task-sanctioned, not a REVISE item): no gate covers
   `.populate = false`, the read-only protection, or the unmap-before-close order — I checked
   those by hand this session. T-010's CLI must print `shard_count`, each shard's mapped length,
   and a tensor resolving in the last shard, and be run against the real model, or a future
   regression in exactly those three facts goes unnoticed.
