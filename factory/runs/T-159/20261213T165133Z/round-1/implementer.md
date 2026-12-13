# T-159 round 1 — implementer

`plan.md` is `NEEDS_GUIDANCE`. The task is blocked until a human answers its three questions; the
worktree holds no product change.

## Summary

I made the whole move — all 33 `test` blocks and all 312 lines of capture fixtures of
`src/model/reference.zig` into `src/model/reference_test.zig`, registered in `src/model.zig` — in a
copy of the tree under `$TMPDIR`, and measured it there. It compiles, `zig build test` exits 0, and
one fitness gate fails:

```
| allocation-failure-tests | alloc_untested_files | 1 | <= 0 | 0 | yes | **FAIL** |

**allocation-failure-tests** offenders:
- `src/model/reference.zig allocates, and no test fails its allocations (checkAllAllocationFailures)`
```

`src/model/reference.zig` keeps 5 product allocation sites (`readFileAlloc` at 433, 571, 639;
`rows.append` at 513; `rows.toOwnedSlice` at 518) and its 3 `checkAllAllocationFailures` calls
(937, 1307, 1786) leave with the tests. `fitness/analyzer/src/main.zig:920` counts a file as
untested when `allocation_sites > 0` and `alloc_failure_tests == 0` **in that same file**, and
`fitness/evaluate.jq:61` lists the offender the same way, so the second acceptance bullet's two
halves — "`reference.zig` holds no `test` block and no fixture" and "every gate passes" — cannot
both hold while that file allocates. `fitness/` is outside the paths I may change
(`src/ tests/ bench/ build.zig build.zig.zon plan.md`), so the choice is a human one and the round
stops there rather than shipping a red gate or gaming the count.

The behaviour clause already holds for that move. Two `zig build --prefix` installs, two
`timeout 840 … forward --check /home/erik/.local/share/factory/reference/m3 --json` runs on the real
model, each exit 0, 214 lines each:

```
$ cmp "$TMPDIR/forward-base.jsonl" "$TMPDIR/forward-split.jsonl"; echo $?
0
$ sha256sum "$TMPDIR/forward-base.jsonl" "$TMPDIR/forward-split.jsonl"
94f429f167fd22ca3b5173946e81a740df7caa2e34b67da206439a64cd77f8d5  /home/erik/.local/state/factory/tmp/builder-20261213T165141Z/forward-base.jsonl
94f429f167fd22ca3b5173946e81a740df7caa2e34b67da206439a64cd77f8d5  /home/erik/.local/state/factory/tmp/builder-20261213T165141Z/forward-split.jsonl
```

The three questions, each with the answer I recommend:

1. Pair a product file with its `*_test.zig` sibling for `alloc_untested_files` (a few lines at
   `fitness/analyzer/src/main.zig:920`, the offender list at `fitness/evaluate.jq:61`, and the
   analyzer's tests at `main.zig:1138` and `main.zig:1169` extended by the sibling case)? **Yes.**
   Four such sibling pairs already exist (`src/model/config_test.zig`, `weights_test.zig`,
   `ple_test.zig`, `src/cli/forward_test.zig`); a file that allocates with no sibling, or with a
   sibling holding no such test, still fails. With it T-159 ships exactly as measured and every gate
   passes.
2. Or leave the three allocation-failure tests, with the fixtures they need, in `reference.zig`?
   **No**: only 8 of the 33 blocks call no fixture helper, so only 111 of the 1 125 test-region
   lines could leave and 25 blocks plus all 312 fixture lines stay — and the fixtures cannot leave
   while those tests stay, because `reference.zig` importing `reference_test.zig` back answers
   `import_cycles: 2` (measured with the analyzer over the moved copy, with the new file in its
   file list) and `no-import-cycles` (`<= 0`) fails. If this is the choice, `BACKLOG.md`'s entry
   should be re-scoped first.
3. Confirm the shape of the move in plan §2 — one new file, `reference.zig` down to 666 lines,
   eight private constants becoming `pub` (`checksum_list_bytes_max`, `node_index_bytes_max`,
   `node_type_f32`, `node_path_bytes_max`, `f32_bytes`, `routing_id_bytes`, `digest_hex_bytes`,
   `digest_name_separator_bytes`, T-108's "and only that"; all eight already carry a `///` line, so
   `pub_undocumented` stays 20), one `_ = @import(...)` line in `src/model.zig`, no test body
   changed? **Yes.**

## Files changed

- `factory/runs/T-159/20261213T165133Z/plan.md` — new, `NEEDS_GUIDANCE`.
- This report.
- `src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon`: nothing.
  `git status --short` prints only `?? factory/runs/T-159/20261213T165133Z/plan.md`, and
  `git diff --name-only db4e485c35ddda37c5281f0a0a67ab1fc0422e90 -- src tests bench build.zig
  build.zig.zon` prints nothing.
- The move and its diagnostics live in `$TMPDIR/tree` (a copy), not in the worktree.

## Deviations from the plan

None: the plan ships no change this round.

## Feedback addressed

Not applicable (round 1).

## Fitness

This round's tree is the task base, unchanged: `timeout 840 /home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness-base"` exited 0, `pass: true`, `### Fitness: all gates pass` — all 36 gated rows
pass of the table's 52 rows, with `tests` 780, `alloc_untested_files` 0, `allocation_sites` 21, `comment_ratio` 0.303,
`pub_undocumented` 20, `line_citations` 100, `fn_lines_max` 65, `assert_density`
2.007029876977153, `forward_ok` 1, `forward_layers` 36, `forward_routes_matched` 3.

`zig build` exit 0 (1.3 s). `zig fmt`: not run on the worktree — it holds no edit of mine.
Mutation, as the prompt gives it,
`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" db4e485c35ddda37c5281f0a0a67ab1fc0422e90`:

```
### Mutation: not applicable (no `.zig` file under src/ or tests/ changed since `db4e485c35dd`)
```

For the measured move (the copy, after `zig fmt`, so its `fmt_ok` is honest): `pass: false`, and
`allocation-failure-tests` is the only failing row. Every other row matches the base, including
`tests` 780 (no drop; 33 blocks in `reference_test.zig`, 0 in `reference.zig`),
`allocation_sites` 21, `comment_ratio` 0.303, `pub_undocumented` 20, `line_citations` 100,
`layer_violations` 0, `import_cycles` 0, `unregistered_files` 0, `fn_lines_max` 65,
`assert_density` 2.007029876977153, `forward_ok` 1, `forward_layers` 36, `forward_routes_matched`
3; `loc` 42968 → 43007.

## Concerns

- The same wall is already in front of the next such task: the analyzer records
  `src/cli/forward.zig` at `allocation_sites` 11 / `alloc_failure_tests` 1 while its sibling
  `src/cli/forward_test.zig` holds 3, so moving that file's tests out — the shape T-142 points at —
  fails the gate the same way. The only rounds in `factory/runs/` that ever printed
  `alloc_untested_files` above 0 are T-039, T-040 and T-052, all dated 2026-11-20, before T-053
  closed the last offender.
- If the round is retried without an answer to question 1, expect the same outcome: the move is
  deterministic and the gate is not in the paths I may change. With a "yes" to question 1, the next
  round is one pass: apply the move, then `zig build`, `zig build test`, `zig fmt src build.zig`,
  `run.sh` (3 m 56 s measured) and the mutation pass; the `cmp` of the two `forward --check --json`
  outputs is already measured equal and takes about 2 minutes per run.
- The `pub` of eight constants is the one place the move touches product text. It changes no
  behaviour (measured byte-identical `forward --check` output) but it does widen the module's
  visible names; if a reviewer prefers them private, the alternative is literals duplicated in the
  test file, which loses the `///`-documented bound each name carries.
- Nothing in this round was left unverified: every number above is pasted from a command run in this
  session (`$TMPDIR/fitness-base.json`, `$TMPDIR/fitness-split2.json`,
  `$TMPDIR/forward-base.jsonl`, `$TMPDIR/forward-split.jsonl`, the analyzer over `$TMPDIR/tree` and
  `$TMPDIR/tree_cyc`).
