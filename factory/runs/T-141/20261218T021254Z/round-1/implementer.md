# T-141 round 1 — implementer report

## Summary

`src/model/testing.zig` (891 lines at the base `a09188c`) held two fixture families. The synthetic
model-image writer, its probe fixtures, its abort helper and its three tests are now in
`src/model/image_writer.zig` (343 lines); `src/model/testing.zig` keeps the config fixture alone
(566 lines). The move is byte-for-byte: the base's lines 573-891 against the new file's lines 25-343
print no difference, and every test block in the tree still runs.

```
$ diff <(sed -n '573,891p' <(git show a09188c:src/model/testing.zig)) <(tail -n +25 src/model/image_writer.zig) && echo MOVED-BLOCK-IDENTICAL
MOVED-BLOCK-IDENTICAL
```

What is not the move: five aliases in the new header for what it borrows from `testing.zig`, one
private name made public (`write_entry`), `src/model.zig`'s test-block registration line, and the
callers' import/qualification/comment prose. `testing.zig` no longer imports `model/weights.zig`,
holds no image-writer name, and holds no test block; `image_writer.zig` holds no config-fixture
name.

Acceptance, measured:

- No behaviour change. `app forward --check /home/erik/.local/share/factory/reference/m3` (plain,
  no `--json`), base binary from a `zig build --prefix "$TMPDIR/zig-out-base"` in a copy of
  `a09188c`, after binary from the same command in the finished worktree:
  ```
  base_exit=0
  after_exit=0
  12599 /tmp/.../forward-base.txt
  12599 /tmp/.../forward-after.txt
      0 /tmp/.../forward-base.err
      0 /tmp/.../forward-after.err
  TEXT_IDENTICAL
  STDERR_IDENTICAL
  7090546c2203f7fadfcb4a4cc2445c5ba20d5a1d99cbcf88db5f33a72c1c61d4  forward-base.txt
  7090546c2203f7fadfcb4a4cc2445c5ba20d5a1d99cbcf88db5f33a72c1c61d4  forward-after.txt
  ```
  The fitness run's own `--json` row is identical too: `forward_layers 36`,
  `forward_rel_l2_layer0 7.8104485826178E-8`, `forward_routes_matched 3` at the base and after.
- One family per file: `grep -c "image_file\|Image_row\|tiny_mixer\|probe_aborts" src/model/testing.zig`
  → `0`; `grep -c "build_fixture\|expect_config_error\|fixture_specs\|config_of" src/model/image_writer.zig`
  → `0`. The only remaining `image` in `testing.zig` is the metadata key `qwen4exp.ple.image_token_id`.
- Both files under 600 lines: `566` and `343`.
- Test count: `grep -rh '^test ' src tests | wc -l` 823 → 823; analyzer `tests 822 → 822`;
  `std.testing.fuzz` calls 9 → 9; the three blocks moved from `testing.zig` (3 → 0) to
  `image_writer.zig` (0 → 3).
- Every fitness gate passes (below).

## Files changed

`git diff --numstat a09188c` over the paths this round owns, plus the new file:

```
2	2	src/cli/forward.zig
21	20	src/cli/forward_test.zig
1	0	src/model.zig
1	326	src/model/testing.zig
6	6	src/model/weights_test.zig
```

- `src/model/image_writer.zig` — new, 343 lines: 24 lines of header, imports and five aliases, then
  the base's 319 image-writer lines verbatim, plus the file's 3 test blocks.
- `src/model/testing.zig` — `-326 +1`: the image-writer banner and family (319 lines), the banner's
  blank line, four module-header lines about that family, the `model/weights.zig` import, and
  `fn write_entry(` → `pub fn write_entry(`.
- `src/model.zig` — `_ = @import("model/image_writer.zig");` in the area root's test block.
- `src/cli/forward.zig` — the test-only import now names `../model/image_writer.zig` (placed where
  the file's alphabetical import order puts it), and the allocation test reads
  `model_image.tiny_mixer`.
- `src/cli/forward_test.zig` — imports `../model/image_writer.zig` as `model_image` beside
  `model_testing`; the 16 image-family uses qualify with `model_image`, the 14 config-fixture and
  metadata-entry uses keep `model_testing`; three comment sentences and the module header name the
  new file.
- `src/model/weights_test.zig` — its alias is `@import("image_writer.zig")` and its 3 uses, and its
  header, name the new file.

## Deviations from the plan

1. plan.md §6 step 1: "`and the base fitness run`" was to be the source of the base `forward
   --check` capture. It is not: `run.sh` builds into a temporary prefix and its `trap` removes it.
   The Revised note now in §6 says so — "`fitness/run.sh` removes its temporary worktree on exit,
   so both binaries came from separate `zig build --prefix` runs" — and the capture came from
   `$TMPDIR/zig-out-base` (copy of `a09188c`) and `$TMPDIR/zig-out-after` (finished worktree).
2. plan.md §8: "`every mutant on a changed line dies in the test that moved with it, or is claimed`".
   The tool plants almost nothing on this diff: `91 of the lines are in /// Test helper functions,
   which are never mutated (src/cli/forward_test.zig 5, src/model/image_writer.zig 83,
   src/model/weights_test.zig 3)` — the moved writer is a block of test helpers. §8's
   `Revised during the build:` paragraph now records that, and two hand plants stand in (Fitness
   below).
3. plan.md §3: "`the test-only import of `model/testing.zig` points at `model/image_writer.zig`,
   which is where the tiny mixer's counts now live`". The import was also *moved* within
   `src/cli/forward.zig`'s import block (from after `model_reference` to after `model_forward`) so
   the block stays alphabetical; the plan's row does not mention the position. Its trailing comment
   is unchanged.
4. plan.md §6 step 6 promised `cmp` prints nothing and the digests agree; it also promised §6 would
   paste both outputs. The plain report is 12599 bytes, so §6 now holds the exit codes, byte counts,
   empty-stderr counts, the shared sha256 and the first three / last three lines instead of 25 kB of
   prose.

## Fitness

`timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` on the finished worktree:
`EXIT=0` in 3m24s; 51 gate rows printed `pass`, none `fail`. `zig fmt src build.zig` rewrote nothing
(`fmt_ok 1`). Base comparison from the same runner on a copy of `a09188c` (`EXIT=0`):

| metric | base `a09188c` | finished |
|---|---|---|
| `build_ok`, `test_ok`, `test_releasesafe_ok`, `fmt_ok` | 1, 1, 1, 1 | 1, 1, 1, 1 |
| `tests` | 822 | 822 |
| `files` | 88 | 89 |
| `loc` | 45264 | 45285 |
| `fn_lines_max` | 70 | 70 |
| `assert_density` | 2.0067226890756302 | 2.0067226890756302 |
| `density_asserts` / `density_functions` | 1194 / 595 | 1194 / 595 |
| `usize_count`, `todo_count`, `recursive_fns` | 0 | 0 |
| `layer_violations`, `import_cycles`, `unreferenced_files`, `unregistered_files` | 0 | 0 |
| `comment_ratio` (ceiling 0.305) | 0.302 | 0.302 |
| `pub_undocumented` | 20 | 20 |
| `line_citations` | 100 | 100 |
| `citations_bad`, `symbols_bad` | 0, 0 | 0, 0 |
| `fuzz_ok`, `fuzz_tests` | 1, 6 | 1, 6 |
| `fuzz_edges` (advisory) | 845 | 867 |
| `golden_regen_ok` | 1 | 1 |
| `inspect_real_ok` | 1 | 1 |
| `forward_ok`, `forward_layers`, `forward_routes_matched` | 1, 36, 3 | 1, 36, 3 |
| `doc_lines_deleted` | null | null |
| `mutation_ok` | null | null |

`doc_lines_deleted` and every mutation metric are `null` in both runs because both left
`FITNESS_MUTATION_BASE` unset (`fitness/run.sh:479` gates the deletion audit on it, `:441` the
mutation pass). The round's own run sets it.

Mutation pass, the command the prompt gives:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 MUTANTS_OFFSET=0 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" a09188cafe8443424c3624bc903249bd0bfb637c
### Mutation: 3 of 3 mutants killed (lines changed since `a09188cafe84`)
1 did not compile and count for nothing; 73 s. 91 of the lines are in `/// Test helper` functions,
which are never mutated (`src/cli/forward_test.zig` 5, `src/model/image_writer.zig` 83,
`src/model/weights_test.zig` 3): only a hand plant tests them.
No mutant survived.
```

The pass reached the last mutant, so no further `MUTANTS_OFFSET=` slice exists. Because the tool
skips the moved helpers, two hand plants were run in a copy of the finished tree
(`$TMPDIR/plant`, nothing written in the worktree):

- `image_file`'s placement `const start: u64 = image_data_start(used, image.alignment_bytes);` →
  `const start: u64 = used;`: `zig build test` exits 1 —
  `error: 'model.image_writer.test.the image writer puts every tensor at the offset its own table prices' terminated with signal ABRT`,
  panicking at `src/model/image_writer.zig:146:11: in image_file` (the `assert(used == section_bytes)`
  pair). The moved tests still bite the moved writer.
- `image_row_bytes`'s `for (row.dims) |dimension|` → `for (row.dims[0..3]) |dimension|`: the suite
  stays green. Every fixture row in the tree has `dims = .{ rows, cols, 1, 1 }`, so no input makes
  the fourth dimension weigh anything — true of the base tree's fixtures too, so the move caused it.
  Not claimed in `tests/equivalent_mutants.jsonl`: the tool never plants it, and adding a row with
  four meaningful dimensions is out of scope (§9).

## Concerns

- The mutation signal for this round is thin by construction: 91 of the 1120 changed lines sit in
  `/// Test helper` bodies the tool never mutates. The round's own pass, with
  `FITNESS_MUTATION_BASE` set, will plant on the same three places and print the same note; if the
  helper-blind spot is to be covered at all, the dimension plant above is the case to add, and it
  needs a fixture row whose four dimensions are all > 1.
- The advisory `fuzz_edges` moved 845 → 867 between the two runs; `fuzz_coverage` is advisory and the
  fuzz step itself is unchanged by this diff, so that is run-to-run coverage wobble.
- An early `zig build test` in the worktree, run while the base tree's fitness run was compiling and
  testing at the same time, printed one failing CLI test (`slices differ` plus repeated `usage: app
  ...` text). The finished tree's own runs are green: `test_ok 1` (Debug) and `test_releasesafe_ok 1`
  in the fitness run, and the plant copy's clean `zig build test` exits 0. Not investigated — it is
  out of this task's scope, but two test runs at once may be the trigger and someone should know.
- `src/model/testing.zig` is still 566 lines, the bulk of it the PLE value arrays' literal rows. The
  task's second bullet ("the other half goes too" is not needed here) is satisfied, but if the split
  goal is a small config fixture, a follow-up must shrink the literal arrays, which §9 keeps out of
  this task.
