# T-003 round 1 — implementer report

## Summary

Created `src/gguf/metadata.zig` exactly as §5 of the plan specifies (copied verbatim): `Error`,
`ValueType` (13 ids of `docs/GGUF.md`, tag `u32`), `value_type_id_max`, `array_count_max`, the
private constants `element_size_bytes_max` / `entry_size_min_bytes` / `array_header_size_bytes`,
the comptime layout block, `Array`, `Value` (`union(ValueType)`), `Entry`, `parse_entry`
(all-or-nothing via `errdefer` rewind), `type_from_id` (switch over ids, no `@enumFromInt`),
`parse_value` (one line per variant), `parse_array` (nested array refused before the count, count
capped before any multiply/loop, fixed elements skipped in one `cursor.skip`, string elements
walked), the four test helpers, and the 13 tests.

Added the reachability import to `src/main.zig` so the new tests actually run.

## Files changed

- `src/gguf/metadata.zig` — new, 612 lines.
- `src/main.zig` — +4 lines: a `test { _ = @import("gguf/metadata.zig"); }` block.

Nothing else (`cursor.zig`, `header.zig`, `build.zig`, `fitness/`, `docs/` untouched;
`git status` shows only these two paths).

## Deviations from the plan

- Step 2 says to put the import "inside the existing `test { _ = @import("gguf/cursor.zig"); }`
  block". `src/main.zig` has one separate `test {}` block per area file, so I added a third block
  in the same shape rather than merging into an existing one — same effect (the file is reachable),
  and it matches the surrounding code.
- Step 5 says `zig build run` "still prints `1`". It prints `app: nothing built yet`, which is what
  `main` does today; behaviour of `main` is unchanged, as §9 requires.

Nothing else; no step skipped, nothing extra added.

## Fitness

All gates pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`):

build 1, tests 1, format 1, fn_lines_max 40 (≤50), line_length_max 98 (≤100), assert_density
2.722 (≥2.2), recursive_fns 0, dependencies 0, parse_errors 0, tests 35 (21 → 35, no decrease).
Advisory: usize_count 0 (unchanged), todo_count 0, loc 1254.

Every value matches the plan's §8 prediction exactly. `zig fmt` changed nothing in the new file
(`zig fmt --check` clean), `awk 'length > 98'` prints nothing, and `zig build test` reports
35/35 tests. Mutation spot-check: planting a wrong width (`uint16/int16 => 3`) in a scratch copy
fails 1 of the 35 tests, so the width table is pinned.

## Concerns

- `array_header_size_bytes` is declared and documented but not referenced by any code path (the
  array header is written by the cursor reads themselves). Zig allows an unused file-scope
  constant; the plan names it, so I kept it. If the evaluator dislikes it, deleting it is a
  one-line change and changes no behaviour.
- The plan's all-or-nothing rewind means `parse_entry` leaves `position` untouched on error. T-007
  must advance the cursor itself when it decides to skip a bad entry; that is per assumption 2.
