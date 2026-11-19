VERDICT: REVISE

I read the code, not just the report, and ran mutation in `$TMPDIR/T008` (a copy of this tree,
`zig test src/gguf/model_files.zig`, 83 tests): 27 mutants planted, 24 killed, 1 equivalent
(`0..shard_digits - 1` in `write_shard_digits` — unkillable while `shard_count_max` is 8, since
the leading digit is always a pad zero). Two survivors are real behaviour changes no test sees;
both fixes below were verified in the scratch copy (83/83 pass on the unmutated file, each mutant
then fails).

1. `src/gguf/model_files.zig:441` (test "an index that is not a shard of this model…") — the
   documented guard order `InvalidShardIndex → PathTooLong` is pinned only for the `index < 1`
   guard. Move line 110 (`if (index > count)`) below line 111 (the capacity guard) and **all 83
   tests still pass**: a call that trips `index > count` *and* a too-small buffer now answers
   `PathTooLong` instead of `InvalidShardIndex`. Add, next to the existing index-0 case (keep it —
   it pins the other guard): a 4-byte buffer, the well-formed 25-byte `first`, `index 3, count 2`
   → `expectError(error.InvalidShardIndex, …)` and `expectEqual(@as(u8, 0xa5), tiny[0])`. That
   kills the mutant.
2. `src/gguf/model_files.zig:241` and `:243` — unfireable restatement asserts:
   `assert(first_data_bytes == first_shared_offset + first_shared_bytes)` restates line 214's own
   definition, and `assert(second_data_bytes == second_shared_offset + second_shared_bytes)`
   restates line 215's. Neither can ever fire; they are the "constant compared with its own value"
   shape the lessons name, and they sit beside item 3. Pin the values instead, independent of the
   definitions: `assert(first_data_bytes == 486); assert(second_data_bytes == 130);`
3. `src/gguf/model_files.zig:215` — the byte map's literal is wrong:
   `const second_data_bytes: u64 = second_shared_offset + second_shared_bytes; // 98`. After
   deviation 1 moved `second_shared_offset` to 96 this is **130**, not 98; the 98 is the plan's
   value with the superseded offset. A wrong number in the fixture map is what sent T-005's
   implementer debugging for a round. Fix the comment to 130 (item 2's literal pins keep the map
   honest from here).
4. `src/gguf/model_files.zig:417-443` — `count == 0` is untested. The guards handle it (any
   `index` is refused by `index < 1` or `index > count`), but that is not pinned: weakening line
   110 to `if (index > count and count != 0)` survives the whole suite, and `count 0, index 1`
   then reaches the digit rewrite for a well-formed name. Add one case to test 6:
   `shard_path(&buf, "model-00001-of-00002.gguf", 1, 0)` → `InvalidShardIndex`, buffer still `0xa5`.

Everything else holds up. Plan conformance is complete (all §6 steps, all eleven tests, nothing
beyond `model_files.zig` + the `main.zig` import; no I/O, no `ModelFiles.open`, no `deinit`), the
eight deviations are each a repair rather than scope creep, and the tests assert behaviour: exact
strings, exact pointers (`second_bytes.ptr + 192`, `first_bytes.ptr + 224`), exact byte ranges
against two different salts, both shard orders, the unregistered slot past `shard_count`, and
every buffer length `0..25` against the exact fit. Guard deletions and off-by-ones on all four
guards die, as do each name clause, `index_field_offset 1→0`, writing `count` instead of `index`,
digits written least-significant-first, info or `data` from the wrong shard, first-shard-only,
reversed shard order, and looping `0..shard_count_max` instead of `0..shard_count`.

## Nits (non-blocking)

- `src/gguf/model_files.zig:171-172`: doc sentence has a hole — "means a hand-assembled, corrupt
  `File`, a error rather than an operating one"; it wants "a programmer error".
- `src/gguf/model_files.zig:613`: "shard 1's parsed file sits in the next slot but is **not**
  registered" says the opposite of the code: `files[1]` holds the **second** shard's file.
- Implementer report, deviation 1's stated reason is wrong: `builder.add_tensor`
  (`src/gguf/builder.zig:209`) writes any offset it is handed and `parse` only checks alignment,
  so 64 is never refused — I ran the plan's `second_shared_offset = 64` in a scratch copy (with
  this file's own `embd_bytes < second_shared_offset` assert dropped) and all 83 tests passed.
  96 is still the right choice, for the real reason: 64 would overlap the 72-byte embedding, so
  two tensors would share bytes 64..72 and the "byte for byte" claims would weaken. Put that
  reason in the code comment, where it is the thing that keeps the fixture honest.
- The two fixture salts are defence in depth, not load-bearing: setting both to 1 survives. The
  pointer asserts in test 8 are what pin the right shard; the comment at line 482 overstates what
  the salts do.
- `find_tensor`'s `catch unreachable` (line 182) is accepted: the task fixes the return type at
  `?Tensor`, the precondition is stated on `ModelFiles`, and the alternative (`catch continue`)
  hides a corrupt model behind a missing name. Noted for the record, no action wanted.
