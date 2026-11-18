# T-002 round 1 — implementer report

## Summary

Implemented the fixed 24-byte GGUF header parser on top of T-001's `Cursor`, exactly as planned:
`src/gguf/header.zig` with the named error set, the five public constants (`magic_gguf`,
`version_supported`, `header_size_bytes`, `tensor_count_max`, `metadata_count_max`), the
comptime relationship asserts, the three-field `Header`, `parse` (32 lines, all-or-nothing via one
`errdefer` rewind), the test helper `write_header`, and the 8 tests of plan §7. `src/main.zig`
gained the second import test so Zig compiles the new file's tests. 21 tests pass (12 before).

## Files changed

- `src/gguf/header.zig` (new, 257 lines incl. tests) — §5's template verbatim plus the 8 tests
  laid out from §7.
- `src/main.zig` (+4 lines) — `test { _ = @import("gguf/header.zig"); }`.
- Nothing else: `src/gguf/cursor.zig`, `build.zig`, `build.zig.zon`, `fitness/`, docs and
  `BACKLOG.md` are untouched (`git status`: `M src/main.zig`, `?? src/gguf/header.zig`).

## Deviations from the plan

None in behaviour or API. Three cosmetic ones:

- In `test "the first broken field is the one reported"` the third case's two over-limit counts
  are held in `const over_tensors` / `const over_metadata`; the inline call was 103 columns and
  `zig fmt` refuses to wrap it, so the `line-length` gate needed named locals (plan §8 flagged
  this exact risk).
- Also in that test, one plan comment ("only the version is broken") was reworded — in that case
  every field after the magic is broken, and the comment said otherwise.
- The unused `cursor.position = 6;` reassignment that §7's last case implied was dropped; the
  case uses a fresh `short` cursor starting at 6, so the assignment would have been dead code.
- Measured `loc` is 641 against the plan's predicted 647 (line-count drift in the tests only);
  every other predicted metric matches the scratch-tree prediction exactly.

## Fitness

`zig build`, `zig build test` (21/21), `zig fmt --check` and
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` all pass — **all gates pass**.

| metric | value | threshold |
|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | == 1 |
| fn_lines_max | 32 | <= 50 |
| line_length_max | 98 | <= 100 |
| assert_density | 2.6 | >= 2.0 |
| recursive_fns | 0 | <= 0 |
| dependencies | 0 | <= 0 |
| parse_errors | 0 | <= 0 |
| tests | 21 | no_decrease (12) |
| usize_count | 0 | no_increase (0) |
| todo_count | 0 | no_increase (0) |
| loc | 641 | track |

## Concerns

- `tensor_count_max`/`metadata_count_max` are per-shard limits on the *declared* count; the real
  bound on memory arrives with T-005/T-008, where a declared count must also be checked against
  the file size. A header claiming 4,096 tensors in a 1 KB file parses fine here by design.
- `parse` validates in file order, so a file that is corrupt in the magic reports
  `InvalidMagic` even if its version is unsupported. That is deliberate (plan §2) and pinned by a
  test, but callers must not read "unsupported version" into every `InvalidMagic`.
