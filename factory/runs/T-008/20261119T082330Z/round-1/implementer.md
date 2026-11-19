# T-008 round 1 — implementer

## Summary

Wrote `src/gguf/model_files.zig` to the plan: `shard_path` derives shard `index` (1-based) of a
`count`-shard model from the **first** shard's path inside the caller's buffer, with the guards in
the order `TooManyShards` → `InvalidShardIndex` → `PathTooLong` → `InvalidShardName`; the
`ModelFiles` struct (a `[shard_count_max]File` defaulted to `empty_file` plus a `u16` count); and
`find_tensor`, which searches the registered shards in order and returns `?Tensor` whose `data` is
a view into the shard that held the name. All constants from §3 exist and are read; the suffix
offsets are derived from the string literals and pinned by the comptime block (`assert(shard_suffix_bytes == 20)`).
The two rules the task left open are implemented as the plan decided them: only `-00001-` is a valid
input name, and the `-of-0000N` field is copied through and never compared with `count`. Nothing
opens a file; the only new module wired up is the `test { _ = @import("gguf/model_files.zig"); }`
line in `src/main.zig`.

Ten tests, named as §7 names them (7 for `shard_path`, 3 for `find_tensor`), with the two fixture
builders built through `gguf_builder` in memory: 207- and 184-byte info sections (residues 15 and
24), data sections at 224 and 192, `shared.weight` in both shards at offsets 384 and 96 with 102 and
34 bytes, and two byte-pattern salts (1 and 200) so a `data` slice from the wrong shard cannot match.

## Files changed

- `src/gguf/model_files.zig` — new, 626 lines: module doc, `shard_count_max`, the five suffix
  literals and four offsets, `Error`, `ModelFiles`, `Tensor`, `shard_path`, `write_shard_digits`,
  `find_tensor` (calling `gguf_file.find_tensor` / `gguf_file.tensor_data` through the aliases
  `find_tensor_info` / `find_tensor_data`, which is what keeps `no-recursion` at 0), the fixture
  constants and helpers, and the ten tests.
- `src/main.zig` — one added test import so the new file's tests compile.

## Deviations from the plan

1. **Fixture size, §6: `second_shared_offset` is 96, not 64.** With `embd_dims = {32, 4}` the
   embedding is four IQ4_NL blocks of 18 bytes = 72 bytes, so `builder.add_tensor` refuses an offset
   of 64 ("tensor 'shared.weight' is not aligned to 32 bytes"); the plan's "64 > 60 so that residue
   is padding" understated IQ4_NL. The smallest legal value is 96. Consequences: `second_data_bytes`
   130 (not 98), `embd_bytes` 72 (not 60), and test 9's "the other copy" asserts offset 96. Every
   §6/§7 claim that matters is unchanged: `second_infos_bytes` 184, `184 % 32 == 24`, and
   `second_file.data_start == 192`, which is still "at the first aligned byte after the info
   section"; `second_shared_offset` is still neither 0 nor the first shard's 384.
2. **`bias_info_bytes` is 40, not 44** (8 + 8 + 4 + 8 + 4 + 8). §6's comment says 44 while its
   arithmetic used 40 (the parts add to 207, which is the number §6 and the comptime assert state).
   No numeric change.
3. **Test 10's one-shard model registers shard 2 in the unused slot** (`only.files[1] = second_file`
   with `shard_count = 1`). The plan's version left that slot as the `empty_file` sentinel, so the
   loop bound was not pinned at all: `files.files[0..shard_count_max]` survived every test. With a
   real parsed shard sitting past the count, `find_tensor(only, embd_name) == null` is what makes
   `shard_count` the bound rather than the array's length (verified: that mutant now fails test 10).
4. **Two extra guard-ordering cases in tests 5 and 6.** §7's note says the order between the request
   guards and the capacity guard "cannot" be pinned; that is only true of the count guard against a
   path that cannot be a valid name. `shard_path(tiny_4_bytes, "model-00001-of-00002.gguf", 0, 2)`
   trips the index guard and the capacity guard at once and expects `InvalidShardIndex`, and
   `shard_path(buf, "model.gguf", 0, shard_count_max + 1)` trips both request guards and expects
   `TooManyShards`. Both mutants that swap those guards now fail (they did not before).
5. **One more name in test 4's malformed table: `"model-00001-of-00002.ggfx"`.** The plan expected
   its `model.ggufx.gg` to kill deletion of the `.gguf` clause, but that name is 14 bytes and is
   refused by the 20-byte-suffix rule first, so deleting the extension check survived all of the
   plan's tests. The new entry is 25 bytes with a correct `-00001-of-00002` and only a wrong
   extension; the mutant dies on it.
6. **`assert(shard_count_max <= std.math.maxInt(u16))` replaced with `assert(shard_count_max >= 2)`.**
   The plan's version can never fire — `shard_count_max` is declared `u16` — so it is an unfireable
   assert; the pair now bounds the ceiling from both sides (five digits above, "a split is a split"
   below, from `docs/GGUF.md`'s two-shard example).
7. **The plan's third alias `find_tensor_bytes = gguf_file.tensor_bytes` was dropped**: nothing in
   the code calls `tensor_bytes`, so the alias would have been inert. `find_tensor_info` and
   `find_tensor_data` are the two that are used.
8. **`first_bias_end` added** as a fixture constant (356) so test 8's bias slice ends at the last
   tensor byte rather than at the alignment boundary 384; the padding between 356 and 384 is then
   provably not part of `data`.

## Fitness

`zig build`, `zig build test` (106 tests, all pass), `zig fmt src build.zig`, and
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — **all gates pass**, at exactly the §6
prediction: build 1, tests 1, fmt 1, `fn_lines_max` 40 (≤ 70), `line_length_max` 98 (≤ 100, the
same as the rest of the tree), `assert_density` 2.591549295774648 (≥ 2; predicted 2.5915),
`recursive_fns` 0, `unbounded_loops` 0, `swallowed_errors` 0, `dependencies` 0, `parse_errors` 0,
tests 106 vs 95 (`no_decrease`), `usize_count` 0 (no_increase), `allocation_sites` 2 (both are the
`gguf_file.parse` calls in tests, tracked only), `todo_count` 0, `loc` 5001.

As a check on the plan's §7 kill claims (not as a substitute for the evaluator's pass), I planted
22 mutants in a scratch copy under `$TMPDIR`, never in the worktree: guard deletions, off-by-one
boundaries on all four guards, `index_field_offset` 1→0, writing `count` instead of `index`,
copy-before-capacity-check, moving a shape check above the request guards, deleting each name
clause, `data` from the wrong shard, stopping at the first shard, reversing the shard order, and
looping to `shard_count_max` instead of `shard_count`. Every one is now killed. Three of them
survived the plan's tests as written, and deviations 3–5 exist because of them.

## Concerns

- **`catch unreachable` on `tensor_data`** is the plan's judgment call (§3) and I implemented it. It
  turns a documented `gguf_file.Error` into a panic when a `File` was hand-assembled with bad
  offsets — `file.zig` says `tensor_data` re-checks precisely because a `File` can be assembled by
  hand, so that path is reachable for a `ModelFiles` that did not come from `parse`. The fallback
  the plan names (`catch continue`, i.e. "corrupt model" reported as "no such tensor") is one token
  away if the evaluator prefers no panic; widening the return type would break the task's API.
  `tensor_data`'s own alignment assert (`info.offset % file.alignment == 0`) is also inside that
  `catch`, so it fires before the `unreachable` for a misaligned hand-built info — worth knowing if
  a future test tries to reach this branch.
- **A refused name leaves the buffer holding a copy of the input.** The `@memcpy` happens after the
  capacity guard (so nothing is written when the buffer is too small, which the tests check byte by
  byte) but before the shape checks, because the copy *is* the answer. `InvalidShardName` therefore
  is not "wrote nothing". That matches §4's code; it is only surprising if a caller reuses a
  refused buffer, which no current caller does.
- `shard_count_max = 8` is a ceiling of this file's own, not the format's: the name field holds up
  to 99999 shards. `docs/GGUF.md`'s example and the real model are 2. If a bigger split shows up,
  this constant and `ModelFiles`' fixed array are the two places to change.
- Nothing here has touched the real 83.6 GB pair; `shard_path` has never been run against
  `...IQ3_S-00001-of-00002.gguf` itself (only against a 41-byte path of exactly that shape). T-018
  is where that happens.
