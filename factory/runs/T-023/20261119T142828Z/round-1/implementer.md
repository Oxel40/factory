# T-023 round 1 — implementer

## Summary

Executed the plan's steps 1–9 in order, in the worktree. All nine `vacuous_asserts` are gone
(9 → 0), both stale alias blocks are deleted, every `T-[0-9]{3}` reference and the review-history
phrases are out of `src/`, the two `open`/`close` anchors are gone (with the planted-identifier
check re-run to prove `open`/`close` are still analyzed), `main` is the first thing in
`src/main.zig`'s code section, and the `assert(path.len > 0);` under `main`'s `.inspect` arm is
deleted. No product behaviour changed: same guards, same error sets, same constants, same public
signatures, `tests` still 123.

The nine asserts, as §4.1:

| site | after |
|---|---|
| `src/gguf/file.zig:deinit` | postconditions replaced by preconditions `entries.len <= gguf_header.metadata_count_max`, `tensors.len <= gguf_header.tensor_count_max`, read before either `free`; the zeroing keeps one restated-line comment instead of two asserts |
| `src/gguf/file.zig` alignment test | one `assert(std.math.isPowerOfTwo(alignment_max));` (was `== 4_096` + `% 2 == 0`) |
| `src/gguf/file.zig` duplicate-keys test | `const dup_infos_end: u64 = 24 + 33 + 33 + 17 + 17 + 33 + 33;` declared before the block, then `assert(dup_infos_end == 190);`, `assert(dup_infos_end % 64 == 62);`, `assert(dup_infos_end % 32 == 30);`; `second_offset: u64 = 192` stays declared before it (declaration order as §4.1(c) writes it) |
| `src/gguf/header.zig:46` | `assert(header_size_bytes == 24);` with the "the constant adds up their widths" comment |
| `src/gguf/tensor_info.zig` exact-fit test | `assert(34 * exact_factor == std.math.maxInt(u64) - 17);` — the magic literal is now the test's own `exact_factor` binding, moved above the `comptime` block (it is also the fixture's runtime `element_count`) |
| `src/gguf/tensor_type.zig:59` | `assert(tensor_type_id_max == 42);` deleted; `assert(@backingInt(TensorType.q2_0) == tensor_type_id_max);` survives as the constant's only reader, comment rewritten |

Aliases: `file.zig` now calls `gguf_header.parse` / `gguf_tensor_info.parse` directly, next to the
`gguf_metadata.parse_entry` call that already had that shape; `model_files.zig:find_tensor` calls
`gguf_file.find_tensor` / `gguf_file.tensor_data` directly. `open`'s shard loop is
`for (1..count) |slot_from_range| { const slot: u16 = @intCast(slot_from_range); const number: u16
= slot + 1; … }` — one `@intCast`, over the range variable rather than derived from `number`.
`close`'s `slot.* = null;` comment now states the invariant (a non-null slot is a registered shard;
`maps[shard_count..]` stay null) instead of the second-`close` story.

## Files changed

`src/gguf/file.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`, `src/gguf/tensor_info.zig`,
`src/gguf/metadata.zig`, `src/gguf/builder.zig`, `src/gguf/model_files.zig`, `src/main.zig` — 8
files, `75 insertions(+), 87 deletions(-)`. Nothing else in the tree is modified
(`git status --short` lists exactly those eight); `build.zig`, `build.zig.zon`, `tests/`, `bench/`,
`src/gguf/cursor.zig`, `src/model/config.zig` untouched.

## Deviations from the plan

- `src/gguf/model_files.zig:114` — also reworded `// … the length of the name in that document,
  counted, not derived.` to `// … the whole length of the shard name that document spells out.`
  The task text names "counted, not derived" as review history to drop; §4.5's table does not list
  the line. The reason (the offsets are the shape `docs/GGUF.md` writes down, and a moved literal
  moves the length with it) is kept.
- `src/main.zig` — deleting the assert left one statement in the `.inspect` block, so the arm is
  now `.inspect => |path| try inspect(init.io, init.gpa, path),`. Required by the deletion; the
  block form would be an empty-scope lint.
- `src/gguf/tensor_info.zig` — §4.1(f)'s snippet shows the `comptime` block followed by the
  pre-existing `const exact_factor`; declaring it after its use does not compile. I moved the one
  existing declaration above the block instead of adding a second constant. `metadata.zig` and
  `tensor_info.zig` doc wording is a few words longer than the table's literal text so the lines
  stay ≤ 98 columns and read as prose (e.g. "`gguf_file.parse` calls this once per entry of the
  header's `tensor_count`").
- Left alone: `src/main.zig:44` "the task prescribes an exit status" and `src/gguf/builder.zig:237`
  "the two count asserts are the task's promise". Neither is a task id or review history (the grep
  in §3.5 is clean), §4.5's table does not list them, and §9 says not to churn comments that carry
  information. Flagged under Concerns in case the evaluator wants them gone.
- Plan's predicted diffstat was 80(+)/94(-) and `loc` 6000; actual 75(+)/87(-), `loc` 6003. Same
  shape, my rewordings run a little longer.

## Fitness

Ran in the worktree after the last edit:

- `zig build` — ok; `zig build test` — ok; `zig fmt src build.zig` — no changes left.
- `awk 'length > 98'` over every `src/*.zig` and `build.zig` — prints nothing.
- `grep -rnE 'T-[0-9]{3}' src` — nothing (exit 1). `grep -n 'parse_header\|parse_tensor_info'`
  in `file.zig`, `grep -n '_ = &\|find_tensor_info\|find_tensor_data'` in `model_files.zig`,
  `grep -n 'path.len > 0'` in `main.zig` — all nothing.
- Anchor check (§6 step 5): planted `const oops = nope.nope;` first line of `open` and of `close` —
  both `zig build` and `zig build test` failed (3 `error:` lines each); file restored from backup
  and verified identical.
- `zig build run --prefix "$TMPDIR/zig-out" -- inspect` → `usage: app inspect <path…>`, program
  exit status 2 (build step reports failure because the process exits 2); bare `app` likewise 2.
- Runtime check of the rewritten shard loop (plan §7): the built binary on the real first shard
  prints `shard_count = 2`, 1224 tensors, and the per-type GiB table (≈83 GiB total) — the loop
  body ran once for the sibling shard.
- `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**.
  `build 1`, `tests 1`, `format 1`, `function-length 40`, `line-length 98`, `assertion-density
  2.4642857142857144`, `no-recursion 0`, `bounded-loops 0`, `handled-errors 0`,
  **`no-vacuous-asserts 0`** (was 9), `zero-dependencies 0`, `parse-errors 0`,
  **`tests 123`** (unchanged), `usize_count 0`, `allocation_sites 2`, `todo_count 0`,
  `loc 6003` (was 6014). Every gated metric is at or better than baseline.
- `fitness/mutate.sh` not run, per §9.

## Concerns

- `deinit`'s two new preconditions cannot fire in the suite: every `File` the tests pass to
  `deinit` came from `parse`, which sizes both arrays from header counts that `header.parse`
  bounds. They are fireable by construction (a hand-built `File` with `entries.len` above
  `metadata_count_max`, or `tensors.len` above `tensor_count_max`), which is what §7 asks the
  evaluator to plant; I added no such test, since §9 forbids new fixtures.
- `for (1..count)` in `open` would hit Zig 0.17's "integer overflow" panic if `count` were 0
  (`1..0`). It cannot be: `split_count` refuses `count < 1` and `count > shard_count_max`, and the
  loop comment now states the bound (`slot` at most 7, so `slot + 1` cannot overflow). Expect
  mutation survivors on `for (1..count)`, `@intCast(slot_from_range)` and `slot + 1` — §7's
  verdict is *equivalent-by-construction*; the two forms agree for every legal `count` in 1..8 and
  the runtime run above exercises `count == 2`.
- `builder.zig:237`'s "the task's promise" and `main.zig:44`'s "the task prescribes" are the only
  remaining references to an external task document in `src/`. If the reviewer counts those as
  history, they are one-word rewrites (`init`'s promise / `usage`'s exit status) for round 2.
