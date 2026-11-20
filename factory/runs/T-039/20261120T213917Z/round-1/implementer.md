# T-039 round 1 — implementer report

## Summary

The four tests `task.md` asks for are in `src/gguf/model_files.zig`, appended after the last
existing test exactly as the plan's §10 dictates: the split-model byte-map constants and their
`comptime` block, three `/// Test helper:` functions (`build_split_first`, `build_split_second`,
`tmp_path`), and four `test` blocks. `tests/equivalent_mutants.jsonl` is new, with the plan's four
claims. No product line changed: `git diff --numstat` is `233  0  src/gguf/model_files.zig`, and
every line above 870 is byte-identical to the task base.

What the tests reach, and how it was measured:

- `open` (line 276) / `open_shard` (225) / `close` (313): a real two-shard model written into
  `std.testing.tmpDir`'s directory and opened through `open`'s own mmap. `fitness/mutate.sh` over
  the whole of this file plants 49 mutants — including line 277 (`path_bytes_max` boundary and
  guard-delete) and 290 (`slot + 1` → `slot - 1`, and → `slot`) in `open`, and 235/243/244 in
  `open_shard` — and the suite kills 45; the other 4 are claimed equivalent, none survives:

  ```
  ### Mutation: 45 of 49 mutants killed (lines changed since `HEAD`)
  9 did not compile and count for nothing; 45 s.
  No mutant survived.
  ```

  with `{"mutants_generated":58,"mutants_planted":49,"mutants_killed":45,"mutants_survived":0,
  "mutants_equivalent":4,"mutants_invalid":9,"mutation_score":1}` (full command and setup under
  `## Fitness`).

- The error path of `open`: with only shard 1 on disk and `split.count = 2`, `open` answers
  `error.FileNotFound`; the same path with the sibling present but 32 bytes short of the data its
  info prices answers `error.TensorOutOfBounds`, so the first refusal is provably the *sibling's*
  name and not the path. `std.testing.allocator` is the leak check for shard 1's two parsed arrays:
  deleting `open`'s `errdefer close(&files, io);` (line 279) in a scratch copy fails the suite —

  ```
  +- run test 198 pass (198 total); 4 leaks
  error: 'gguf.model_files.test.a declared second shard that is not there is refused, and the first is released' leaked 4 allocations:
  ...
  Build Summary: 5/7 steps succeeded (1 failed); 215/215 tests passed   (exit 1)
  ```

- `close` idempotence: closed twice in the body and a third time from the `defer`; after the first
  close `shard_count == 0`, both map slots are null and `find_tensor` answers null for both names.

`test "open on a directory is refused before anything is mapped"` covers the mmap option
(`error.IsDir` for `.zig-cache/tmp`, the directory `tmpDir` itself made). The four new tests run
and pass:

```
52/102 gguf.model_files.test.open maps a two-shard model, and each tensor's bytes come from its own shard...OK
53/102 gguf.model_files.test.close unmaps every shard, and a second close unmaps nothing...OK
54/102 gguf.model_files.test.a declared second shard that is not there is refused, and the first is released...OK
55/102 gguf.model_files.test.open on a directory is refused before anything is mapped...OK
```

## Files changed

- `src/gguf/model_files.zig` — +233 / −0 (870 → 1103 lines): §10.1 (81 lines, scratch 871–951),
  §10.2 (66), §10.3 (39), §10.4 (47). `grep -c '^test '` 13 → 17; longest line of the file 98
  columns. No line above 870 touched, so every product line number the plan cites still holds.
- `tests/equivalent_mutants.jsonl` — new, 4 lines (the plan's §11; claim 3's last sentence
  corrected, see Deviations).

Nothing else: `git status --short` is ` M src/gguf/model_files.zig` and
`?? tests/equivalent_mutants.jsonl`.

## Deviations from the plan

1. **§11 claim 3's last sentence was false, so it is rewritten.** The plan's reason ended "The
   pair is only reachable together at `count == 0, index == 0`, which answers `InvalidShardIndex`
   both ways." At `index == 0` the second guard is `0 > count`, which is never true of a `u16`
   `count`, so *no* input trips both guards — the pair is not reachable together at all. The
   replacement states that (`index < 1` means index 0, `0 > count` is never true, so at most one
   guard fires and both fire with the same code). The equivalence itself holds: the mutant
   survived the 49-mutant pass, and the `file`/`operator`/`original`/`mutated` fields are the
   plan's, matching what the tool prints (the run's `Claimed equivalent` bullets quote the reason
   as written).
2. **§6 step 7's scratch setup needed one extra detail.** `fitness/mutate.sh` mutates only the
   lines changed since the base, and this task changes only test/helper/comptime lines, so in the
   worktree a base-restricted pass plants nothing. To measure the acceptance ("`fitness/mutate.sh`
   over `src/gguf/model_files.zig`") I copied `src tests build.zig build.zig.zon` to
   `$TMPDIR/mfscratch`, committed them, and left `src/gguf/model_files.zig` *untracked* at that
   scratch `HEAD` — `mutate.sh`'s `untracked`/`tracked` pair then treats every line of that one
   file as changed and no other file is considered. `bash /home/erik/factory/fitness/mutate.sh
   "$TMPDIR/mfscratch" "$TMPDIR/mf-run2" HEAD` printed the 45-of-49 block quoted in Summary, with
   the four survivors listed and then claimed after the claims file was added (identical run,
   `No mutant survived.`).
3. **The round's own gated mutation pass plants nothing** (it is the base-restricted one, so only
   the appended lines count): `### Mutation: 0 of 0 mutants killed (lines changed since
   `ae0d423f589c`)` / `1 did not compile and count for nothing; 0 s.` / `No mutant survived.` The
   one generated mutant is `limit` on `const split_data_start_bytes: u64 = 160;` → `161`, which
   the file's own `comptime { assert(split_data_start_bytes % 32 == 0); }` rejects, so it is
   `invalid` and counts for nothing. Consequence: the four claims match nothing in that pass —
   they are the survivors of the per-file pass the acceptance names, and the first future task to
   touch this file's product lines will meet them.
4. **§7 overstates what the tool can plant in `close`.** It says the close test "kills the
   `guard`/`boundary` mutants on the two `close` loops (lines 315-320)". The generator produces no
   mutant anywhere in `close` (313–329): its branches are `assert`s (excluded), `if (slot.*)` and
   `if (files.allocator)`, which no operator touches. `mutants.zig`'s full list for this file
   contains no line in 313–329, so "no survivor in `close`" is vacuously true for the tool; the
   hand-planted `errdefer` deletion in Summary is the non-vacuous check of the release path.

## Feedback addressed

None — round 1, no feedback file was passed.

## Fitness

`zig build` exit 0; `zig fmt src build.zig` changed nothing (`git diff --numstat` still
`233  0  src/gguf/model_files.zig`); `zig fmt --check src build.zig` silent. Fresh caches, so the
numbers below are not cache hits:

```
ZIG_LOCAL_CACHE_DIR=$TMPDIR/zigfinal ZIG_GLOBAL_CACHE_DIR=$TMPDIR/zigglobalfinal zig build test --summary all
+- run test 198 pass (198 total) 27ms   +- run test 9 pass (9 total)   +- run test 8 pass (8 total)
test success   (exit 0)                     # 198 + 9 + 8 = 215
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **`### Fitness: all gates pass`**.
The rows that could move: `build 1`, `tests 1`, `format 1`, `fn_lines_max 48`,
`line_length_max 100`, `assert_density 2.1707317073170733` (previous 2.15),
`vacuous_asserts 0`, `tests 215` (previous 211), `usize_count 0`, `history_refs 0`,
`todo_count 0`, `inspect_real_ok 1`, `alloc_untested_files 2`, `allocation_sites 3`,
`layer_violations 0`, `import_cycles 0`, `loc 11466` (previous 11233).

With mutation, the gate run:

```
FITNESS_MUTATION_BASE=ae0d423f589c5d76e81436f049d5dba95db60c0e /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-mut"
### Fitness: all gates pass
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
```

The per-file pass over `src/gguf/model_files.zig` (setup in Deviations 2) is the one the task's
acceptance names: `mutants_planted 49`, `mutants_killed 45`, `mutants_survived 0`,
`mutants_equivalent 4`, `mutation_score 1` — no survivor in `open`, `open_shard` or `close`.

Claim 1's measurement was re-run here, not recalled:

```
openFile allow_directory=true ok, stat.size=4096
createMemoryMap -> IsDir
```

Plan §6 step 8 (`grep -nE 'T-[0-9]{3}|TODO|FIXME' src/gguf/model_files.zig
tests/equivalent_mutants.jsonl`) prints nothing. Every §6 `Check:` value the plan predicted came
out as predicted: 951 after step 1, 1103 after step 2, `grep -c '^test '` 17, longest line 98,
`wc -l tests/equivalent_mutants.jsonl` 4, and the §12 metric table matches the run above
(`tests 215`, `loc 11466`, `assert_density 2.1707`, `vacuous_asserts 0`).

## Concerns

- The tests reach the temporary directory through the literal `.zig-cache/tmp`, because `open`
  resolves a relative path against `Dir.cwd()` and `std.testing.tmpDir` creates its
  sub-directory under that same parent. If std ever moves that parent, `tmp_subdirectory` and the
  directory test move with it — one constant, read in `tmp_path` and in the `IsDir` case.
- The gated (`FITNESS_MUTATION_BASE`) pass is nearly empty for a test-only task, so the real
  signal for this change is the per-file pass; the round's repeat of the gated run will again
  report `0 of 0`. `mutants_equivalent` therefore reads 0 in `fitness/history.jsonl` even though
  the file's own pass reports 4 equivalent mutants; the claims file is the part of this diff a
  later task will actually exercise.
- `close`'s release order (destroy before close) and `open_shard`'s `errdefer mapped.destroy(io)`
  are not observable through `std.testing.allocator` (an mmap is not a GPA allocation), so nothing
  in this suite would notice their removal. The leak check that does exist covers the parsed
  arrays, which is what the task asks for.
