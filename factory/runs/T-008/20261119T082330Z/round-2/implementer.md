# T-008, round 2 — implementer

## Summary

Round 1's code stood; round 2 fixed the two surviving mutants and the two unfireable asserts the
evaluator found, corrected the fixture map's wrong literal, and repaired the comments the nits
named. One file changed, `src/gguf/model_files.zig`: +36 / −18. Nothing outside it.

`zig build`, `zig build test` (106/106 pass), `zig fmt` (no change), and the fitness runner all
pass. I re-ran the evaluator's two surviving mutants in a scratch copy after these edits: both now
fail (see Fitness).

## Files changed

- `src/gguf/model_files.zig`
  - test "an index that is not a shard of this model is InvalidShardIndex" — the capacity-guard
    ordering case is now a loop over `[_]u16{ 0, 3 }`, one call per index guard, each with the
    4-byte buffer against the well-formed 25-byte name, each asserting `InvalidShardIndex` and
    `tiny[0] == 0xa5`; plus a new `count == 0` case (index 1, well-formed name, buffer that fits)
    expecting `InvalidShardIndex` and `zero[0] == 0xa5`.
  - fixture `comptime` block — `assert(first_data_bytes == 486)` and
    `assert(second_data_bytes == 130)` in place of the two asserts that restated the constants' own
    definitions a few lines above.
  - byte map — `second_data_bytes`' comment now reads 130 (it said 98, the plan's value with the
    superseded offset); `second_shared_offset`'s comment now gives the real reason for 96 (64 parses
    fine — `builder.add_tensor` writes any offset and `parse` only checks alignment — but it would
    overlap the 72-byte embedding, so two tensors would share bytes 64..72 and the byte-for-byte
    claims would weaken).
  - `find_tensor`'s doc comment — "a hand-assembled, corrupt `File` — a programmer error rather
    than an operating one", closing the "a error rather than an operating one" hole.
  - comments only: `write_data`'s doc and its call site now say the salts are defence in depth and
    that the pointer assertions are what pin which shard a slice came from; test 8's inline comment
    no longer credits the salt for catching a wrong-shard slice; the "One shard only" comment says
    the **second** shard's parsed file sits unregistered in the next slot.

No production code changed: `shard_path`, `write_shard_digits`, `find_tensor`, `ModelFiles`,
`Tensor`, the constants and the `comptime` block are byte-identical to round 1.

## Deviations from the plan

None new. Round 1's eight deviations stand; the one the evaluator corrected in its nits — the
stated reason for `second_shared_offset = 96` — is now written in the code comment with the right
reason (byte overlap with the embedding), not the wrong one (`parse` refusing 64).

## Feedback addressed

1. `InvalidShardIndex → PathTooLong` pinned for the **`index > count`** guard, not only
   `index < 1`: the existing index-0 case is kept, and the 4-byte-buffer case now runs for both
   indices (`for ([_]u16{ 0, 3 })`). Verified in a scratch copy: swapping `if (index > count)`
   below the capacity guard fails this test.
2. Both restatement asserts replaced with literals: `assert(first_data_bytes == 486)`,
   `assert(second_data_bytes == 130)`. Each now fires if any byte-map constant moves.
3. `second_data_bytes`'s `// 98` comment corrected to `// 130`, and the two new literal pins keep
   the map honest from here.
4. `count == 0` is now tested: `shard_path(&zero, "model-00001-of-00002.gguf", 1, 0)` →
   `InvalidShardIndex`, buffer still `0xa5`. Verified: weakening the guard to
   `index > count and count != 0` fails this test (the call answers a 25-byte path).
5. Nits, all taken: the `find_tensor` doc hole ("a programmer error"); the reversed "shard 1's
   parsed file … **not** registered" sentence; the real 96-not-64 reason moved into the code
   comment; the salts' comment no longer overstates ("defence in depth"; the pointer assertions are
   what pin the shard). `catch unreachable` — no action, as the feedback says.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**.

| metric | value | | previous |
|---|---|---|---|
| build_ok / test_ok / fmt_ok | 1 | == 1 | 1 |
| fn_lines_max | 40 | <= 70 | 40 |
| line_length_max | 98 | <= 100 | 98 |
| assert_density | 2.5915 | >= 2 | 2.5538 |
| recursive_fns / unbounded_loops / swallowed_errors / parse_errors / todo_count | 0 | 0 | 0 |
| tests | 106 | no_decrease | 95 |
| usize_count | 0 | no_increase | 0 |
| allocation_sites | 2 | track | — |
| loc | 5019 | track | 4370 |

Mutants re-run in `$TMPDIR/mut2` after these edits (`zig test src/gguf/model_files.zig`, 83 tests):
guard-order swap for `index > count` → FAIL; `index > count and count != 0` → FAIL. Both were the
round-1 survivors. `zig fmt src build.zig` reports no change and `awk 'length > 98'` prints
nothing.

## Concerns

- `find_tensor`'s `catch unreachable` remains the one judgment call in the file; the evaluator
  accepted it in round 1 with the precondition stated on `ModelFiles`. If a later round wants an
  error path, `?Tensor` forces it to `null`, which hides a corrupt model — T-018 may want to
  revisit the return type when it owns construction.
- The two fixture salts are decoration, as the evaluator says. Removing them would change nothing
  the tests pin; they stay because they are already written and cost one argument.
