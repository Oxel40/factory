# T-018 round 1 — evaluator

VERDICT: REVISE

The implementation is correct: I ran it against the real model in a scratch copy and everything
the plan and the implementer claim holds. What fails is that **no compiler in this tree ever reads
the 148 added lines**, so this round ships 148 lines that every gate passes over. One small fix,
already measured, closes that.

## What I verified myself (scratch copy under `$TMPDIR`, worktree untouched)

- **It compiles** — with a reference taken to `open`/`close`, `zig build test` analyses
  `open → open_shard → split_count → close` and all 107 tests pass.
- **Real model, first shard**: `shard_count == 2`; slot 0 mapped 54,817,524,224 bytes / 67 entries
  / 1223 tensors, slot 1 mapped 28,800,138,432 / 3 entries / 1 tensor; both `bytes` views equal
  their `maps[i].memory`. `split.count` really is the `uint16` variant (`.{ .uint16 = 2 }`,
  `split.no` 0 and 1, `split.tensors.count` `.{ .int32 = 1224 }`), so plan assumption 2 is right
  and `split_count`'s type guard matches the file on disk.
  `find_tensor("per_layer_token_embd.weight")` resolves in slot 1, `data.len 28,800,138,240`,
  first byte 81. Whole open+parse: 0.27 s with 6 GB free RAM and VmSize 81.6 GB — that is
  `.populate = false` working; std's default would have been a hang.
- **Cleanup contract**: after `close`, VmSize drops to 6,480 kB (both mappings really gone), both
  map slots are null, `find_tensor` answers null, and a second `close` is a no-op. On the failure
  path (`…-00002-of-00002.gguf` as the argument → `error.InvalidShardName`, after shard 1 parsed)
  VmSize is back to 6,480 kB too: shard 1 is unmapped on the way out, as §7 claims.
- **Negative space reachable**: `error.PathTooLong` (4097-byte path), `error.FileNotFound`
  (missing), `error.IsDir` (the model directory, from `openFile` with `.allow_directory = false`).
- **Arithmetic is live**: planting the off-by-one `const slot: u16 = number;` at
  `src/gguf/model_files.zig:296` makes the real-model run crash — the mapping of shard numbers to
  slots (`n` → `n-1`, `count + 1` cannot overflow because `split_count` refused `> shard_count_max`,
  which also prevents the `u16` overflow panic in `count + 1`) is the right arithmetic and it is
  checked by a run.
- Guard order in `split_count` is real and needed: without `count < 1`, `open`'s own
  `assert(files.shard_count == count)` would panic on a `split.count` of 0 instead of returning
  `InvalidSplitCount`; without `count > shard_count_max`, `count + 1` would overflow-panic.

## Items to fix

1. **`src/gguf/model_files.zig:78` — nothing in the tree references `open`, `close`,
   `open_shard` or `split_count`, so Zig never analyzes their bodies; the whole addition is
   unchecked by every gate.** Demonstrated, not argued: in a copy of this tree, replacing
   `mapped.destroy(io)` with `mapped.destroy()` (a call-arity error in `close`), `handle.stat(io)`
   with `handle.stat()` (in `open_shard`), or `value.uint16` with `value.nope` (in `split_count`)
   leaves `zig build`, `zig build test` and all 17 fitness metrics green. The plan's §8 claim that
   its sketch "compiled" is vacuous for the same reason — that sketch did not compile — and the
   implementer caught it only by building out of tree, which nothing repeats.
   Fix, inside the existing `comptime` block at `:78`:

   ```zig
   // Nothing calls these until T-010's CLI, and Zig analyzes only what it references: take a
   // reference so the compiler reads the bodies of `open`, `close`, and what they call.
   _ = &open;
   _ = &close;
   ```

   Measured in a scratch copy with only those four lines added: each of the three planted errors
   above then fails `zig build test` (`close`, `open_shard` and `split_count` are all reached
   through `open`), and every gate stays green — 106 tests, `assert_density` 2.56,
   `fn_lines_max` 40, `recursive_fns` 0, `usize_count` 0, `loc` 5163. This is not a test, so it
   stays inside plan §7 and the task's acceptance ("covered by T-010's CLI, not by unit tests").
   Do not solve this by adding a test instead; the anchor is the part that is missing now, and
   T-010's CLI remains the behaviour coverage.

## Nits (non-blocking)

2. `src/gguf/model_files.zig:313` (`close`'s doc) — `ModelFiles` is a value: `open` returns one,
   and any copy of it holds the same mappings and the same two arrays. `close` zeroes the copy it
   is given, so closing two copies double-`munmap`s and double-frees `entries`/`tensors`. One
   sentence — "close the model once; a copy of a closed `ModelFiles` must not be closed" — is the
   whole fix; no code change wanted, the task fixes the signature.
3. `src/gguf/model_files.zig:83` `assert(key_split_count.len > 0)` and `:306`
   `assert(files.shard_count >= 1)` are the weakest of the new asserts: the first fires only if the
   key literal becomes `""` (file.zig:71 writes the same assert for its own key, so keeping it is
   consistent), and the second restates `:288` plus the loop's assignment. Keep or drop as the
   implementer prefers; the other seven are meaningful, and
   `assert(slot.bytes.ptr == mapped.memory.ptr)` / `.len` at `:255`-`:256`, paired with `close`'s
   at `:318`-`:319`, are the good ones — two different objects each, and they fire exactly on the
   copy-or-truncate refactor that would make `close` unmap someone else's bytes.
4. `src/gguf/model_files.zig:295`-`:296` — the loop variable is named `offset` and is then
   `@intCast` to `number`; `offset` reads as a byte index. `number_from_range`, or iterating
   `0..(count - 1)` and deriving `number = index + 2`, keeps TigerStyle's index/count distinction.
   The arithmetic itself is correct.
