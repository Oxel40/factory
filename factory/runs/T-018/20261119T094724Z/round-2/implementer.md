# T-018 round 2 — implementer

## Summary

Round 1's code was right; what was missing was the anchor that makes the compiler read it. This
round adds that anchor plus the three nits. One file changed, `src/gguf/model_files.zig`, 13
insertions and 5 deletions.

- In the existing `comptime` block (`:78`): `_ = &open; _ = &close;` with the comment explaining
  that nothing calls them until T-010's CLI and Zig analyzes only what it references. That makes
  `open → open_shard → split_count → close` live for every gate, with no new test.
- `close`'s doc comment now says the model is closed once, and that a copy of a closed
  `ModelFiles` must not be closed.
- The sibling loop's variable is `number_from_range`, not `offset`.
- `assert(files.shard_count >= 1)` is gone (it restated `files.shard_count = 1` twelve lines
  above); `assert(files.shard_count == count)` stays, with the prose about the negative space moved
  to the line above it rather than tacked onto the return.

Verified in a scratch copy that the anchor does what the feedback measured: with only the two
references added, each of the three planted errors fails `zig build test` — `mapped.destroy()`,
`handle.stat()`, `value.nope`. In this tree as it stands, all three compile attempts error, so none
of them would have shipped.

Also re-ran the real-model path out of tree (scratch `src/check.zig`, nothing added to the
worktree): `shard_count 2`; shard 1 54,817,524,224 bytes / 67 entries / 1223 tensors, shard 2
28,800,138,432 / 3 / 1, both `bytes.ptr == maps[i].memory.ptr`;
`find_tensor("per_layer_token_embd.weight")` resolves with `data.len 28,800,138,240`, first byte
81; after `close`, `shard_count 0` and `find_tensor` answers null; a second `close` is a no-op;
`…-00002-of-00002.gguf` as the path answers `error.InvalidShardName` with shard 1 unmapped by
`open`'s `errdefer`. Whole run 0.26 s — `.populate = false` still doing its job.

## Files changed

- `src/gguf/model_files.zig` — the only file. Comptime reference anchor for `open`/`close`;
  `close`'s doc sentence about closing once; loop variable renamed; one redundant assert deleted.

## Deviations from the plan

- Plan §4 wrote `assert(files.shard_count >= 1)` in `open`; the evaluator called it the restatement
  of an assignment above it, and the project lessons say to delete those. It is gone. Plan §7's
  negative space ("over 0 is `InvalidSplitCount`") is still covered by `split_count`'s `count < 1`
  guard and named in the comment above the surviving assert.
- Plan §4 named the loop variable `offset`; feedback item 4 asked for a name that is not a byte
  index, so it is `number_from_range`. Plan §6 step 7's "no sanity run" is superseded by the
  out-of-tree run above; it added nothing to the tree.

## Feedback addressed

1. **`:78` nothing references `open`/`close`, so 148 lines were unchecked** — fixed as prescribed:
   `_ = &open; _ = &close;` in the existing `comptime` block, with the two-line comment. No test
   added. Re-measured the three planted errors in a scratch copy; each now fails `zig build test`.
2. **`:313` `close` doc, double-close of a copy** — one sentence added: close the model once;
   `ModelFiles` is a value, a copy holds the same mappings and arrays, closing a copy after the
   original releases them twice. No code change.
3. **`:83` and `:306`, weakest asserts** — `assert(files.shard_count >= 1)` deleted (it restated
   `files.shard_count = 1`). `assert(key_split_count.len > 0)` kept: it fires on a real edit (the
   key literal becoming `""`) and matches `file.zig:71`'s assert for its own key. The seven
   meaningful asserts, including the `bytes`/`memory` pairs in `open_shard` and `close`, are
   unchanged.
4. **`:295`-`:296` `offset` reads as a byte index** — renamed to `number_from_range`; the `number`
   → `slot` arithmetic (`slot = number - 1`) is untouched.

## Fitness

All gates pass. `zig build`, `zig build test` (106 tests, unchanged), `zig fmt src build.zig` clean,
no line over 98 columns.

```
build_ok 1 | test_ok 1 | fmt_ok 1 | fn_lines_max 40 (<=70) | line_length_max 98 (<=100)
assert_density 2.5467 (>=2) | recursive_fns 0 | unbounded_loops 0 | swallowed_errors 0
dependencies 0 | parse_errors 0 | tests 106 (no decrease) | usize_count 0 | allocation_sites 2
todo_count 0 | loc 5167
```

`assert_density` moved 2.56 → 2.5467 from the one deleted assert; still far above the 2.0 gate.

## Concerns

- The anchor is compile-time only: it makes the types of `open`, `close`, `open_shard` and
  `split_count` checked, not their behaviour. A semantic mutant inside them (e.g. `close` looping
  over `shard_count - 1`) still passes every gate — I confirmed one survives `zig build test`. That
  gap is the task's stated coverage boundary (T-010's CLI against the real model); the round-1
  evaluator's real-model run is what closes it, and nothing here repeats that in CI. T-010 should
  keep it: print `shard_count`, the mapped length of each shard, and a tensor that resolves in the
  last shard.
- The plan's §8 prediction of `assert_density` 2.55 is now 2.5467, purely from the deleted assert;
  nothing else moved off its prediction.
