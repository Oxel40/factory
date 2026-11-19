# T-024 round 1 — implementer

## Summary

All five nits fixed, exactly as the plan specifies, with no product line changed. Every edit sits
inside a `test` block or is a comment, plus the two `expectEqual` casts of §4.4 and the
`plain_bytes` comment line of §4.3. One new test (`model_files.zig`) spends the one `std.Io` call
the nits say the three path-length survivors cost: a 4097-byte path → `error.PathTooLong` (this
file's guard) and a 4096-byte path → `error.NameTooLong` (std's path conversion, reached only when
the guard accepts). No file is opened, created or mapped by it.

Test count 123 → 124; `All 124 tests passed`, three consecutive runs, no flake, no leak from
`std.Io.Threaded` under `std.testing.allocator`.

## Files changed

- `src/gguf/model_files.zig` — +17: new test
  `"open refuses a path longer than path_bytes_max before it opens anything"`, inserted verbatim
  from §4.1 between the `PathTooLong`-buffer test and `"the count field of a shard name only has
  to be digits"` (now `:629`). Nothing else in the file moved; the guard at `:277` and
  `path_bytes_max` at `:59` are untouched.
- `src/gguf/metadata.zig` — −3/+1: in
  `"a nested array is refused before its element count is read"`, deleted the two restated
  `position == 0` checks (`cut.position`, `flat.position`) and the sentence tail
  `" And it consumes nothing, guard or no guard"`. Both `expectError` lines
  (`NestedArray` on the count-less buffer, `Truncated` on the same buffer with a flat element id)
  remain. The rewind stays pinned by the siblings: `:437` (`InvalidValueType`), `:451`, `:463`
  and `:470`/`:478` (the `NestedArray` test: zero position, and the shifted cursor at 6), `:513`
  (`ArrayTooLong`).
- `src/model/config.zig` — the duplicated inline comment on `parse_fixture`'s `plain_bytes`
  (`:426`) deleted; the `build_fixture` copy (`:409`) stays, so
  `grep -c "the third key a test may rewrite"` → `1`. In
  `"two broken relations report the first one: head count before experts"`, added
  `try std.testing.expectEqual(@as(u32, 512), model.expert_count);` and reworded the two-line
  comment above it to name the number it pins. That test now pins 24 / 10 / 512, so the second
  replacement (`expert_count → 1`, against the fixture's 10 used experts) is visibly what breaks
  the second relation.
- `src/gguf/file.zig` — the two noise `@as(u64, …)` casts on the second argument dropped
  (`empty.bytes.len`, `slice.len`); the first arguments' `@as(u64, …)` and the trailing comments
  stay. `@intCast` was **not** written, per §2.
  `grep -n "@as(u64, empty.bytes.len)\|@as(u64, slice.len)"` prints nothing.

`git diff -U0 -- src` (checked as step 8 asks): no `pub` line, no constant, no error set, no doc
comment appears; every hunk header names a `test` block except the two lines above.

## Deviations from the plan

None. The test was pasted verbatim from §4.1 and compiles and runs as written.

## Fitness

All gates pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`):

- `build_ok 1`, `test_ok 1`, `fmt_ok 1`
- `tests 124` (previous 123, gate `no_decrease`), `loc 6019` (previous 6003)
- `vacuous_asserts 0` (`no_increase` from 0) — no `assert(` added anywhere; the new test's
  4097/4096 are literals compared against `open`'s answer, never against `path_bytes_max`
- `assert_density 2.4642857142857144` (unchanged), `fn_lines_max 40`, `line_length_max 98`
- `recursive_fns 0`, `unbounded_loops 0`, `swallowed_errors 0`, `parse_errors 0`,
  `dependencies 0`, `todo_count 0`, `usize_count 0`, `allocation_sites 2`

Every number matches the plan's §8 prediction. `mutation_score` reports `-` (advisory, no base).
`zig fmt src build.zig` changed nothing after the edits.

## Concerns

- The three `path_bytes_max` survivors — the deleted guard at `model_files.zig:277`
  (`@as(u64, path.len) > path_bytes_max`), the same `>` at `:277`, and the limit at `:59` — are
  now killed by the new test's pair of inputs: 4097 bytes must answer `PathTooLong` and 4096 must
  answer `NameTooLong`. Guard-delete answers `NameTooLong`; `>` → `>=` answers `PathTooLong` for
  the 4096-byte path; `path_bytes_max` 4096 → 4097 answers `NameTooLong` for the 4097-byte path;
  4096 → 4095 answers `PathTooLong` for the 4096-byte path. Per the plan I did **not** run a
  mutation pass — the evaluator does.
- The remaining `open`-side survivors keep the reason that is actually true of them, not the one
  T-022's report gave for these three: `model_files.zig:235` `allow_directory`, `:243`
  `read`/`write`, `:244` `populate`, `:288-290` the sibling-shard loop, and `main.zig:70`
  `argv.len == 0` need a real file, a real mapping or a real command line — not merely a
  `std.Io`. They belong to the file-I/O backlog task; this round wrote no test that creates a
  file.
- The new test is Linux-only in the same way the rest of the tree is: `error.NameTooLong` at the
  4096-byte path comes from std's `pathToPosix` (`file_path.len >= buffer.len`, `buffer` being
  `[posix.PATH_MAX]u8`), before any `openat`. It uses `std.Io.Threaded`, the first use in `src/`,
  so the test binary now starts worker threads; three clean runs showed no flake and no leak. If
  a future run reports a leak there, the cause is `Threaded`'s own allocations — say so rather
  than swapping the allocator silently.
