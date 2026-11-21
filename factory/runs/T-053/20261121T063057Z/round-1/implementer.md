# T-053, round 1 — implementer report

`factory/runs/T-053/20261121T063057Z/plan.md` is two lines long — `PLAN` and the task's title
heading — with no section bodies at all (`wc -l` prints `2`, and the file ends after the heading).
So there is no plan to follow: this change is implemented from `task.md` alone.

## Summary

One test, in the file that allocates, as the task asks: `parse` runs under
`std.testing.checkAllAllocationFailures` on the small two-tensor file of `src/gguf/builder.zig`,
so each of the parse's two array allocations is failed in turn. `parse` already frees what it
allocated on the way out (`errdefer` beside each `allocator.alloc`), so no product line needed
changing — the task's "if a failure leaks" clause does not apply, and the test proves it: with the
`errdefer` after the metadata array deleted in a scratch copy, the new test fails with a leak
(output pasted under Fitness).

The helper takes the allocator from its caller and releases a successful parse with `deinit`, so
the bytes counted in and out balance on every run of the checker. The file it parses is the
example file the tests already build (`build_example_file`: 3 entries, 2 tensors), because both
counts are non-zero — at the second allocation failure the entries array is allocated and already
holds three parsed entries, which is what a missing `errdefer` leaks.

## Files changed

- `src/gguf/file.zig` (+25 lines, nothing removed): `parse_with_allocator` (a `/// Test helper`
  function) and the test `each array allocation failing is OutOfMemory and frees what the parse
  already holds`, at the end of the file, next to the existing `deinit` test. It reuses the file's
  existing test helpers and byte-map constants (`build_example_file`, `write_pattern`,
  `example_file_bytes`, `example_data_bytes`) rather than building a new fixture.

`git diff --stat`:

```
 src/gguf/file.zig | 25 +++++++++++++++++++++++++
 1 file changed, 25 insertions(+)
```

## Deviations from the plan

The plan has no body to deviate from (see the first line of this report). From `task.md`:

- The task names "a small two-tensor file from the T-006 builder". The builder is
  `src/gguf/builder.zig`, and the file it writes here is the one the file's other tests already
  build — 3 metadata entries and 2 tensor infos — so no new fixture was written.
- No `errdefer` was added: `parse` already has both, and the test confirms they are load-bearing
  rather than decorative (scratch runs below).

## Feedback addressed

Round 1: no feedback file was passed.

## Fitness

`zig build && zig build test` — both exit 0. `zig build test` prints
`failed command: … --listen=-` because these tests write to stderr (the usage text of `main.zig`);
the exit status is 0, which is what the gate reads.

`zig fmt src build.zig` changed nothing; `zig fmt --check src build.zig` prints nothing.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`,
exit 0. The metrics this task moves, from `$TMPDIR/fitness.json`:

```
build_ok 1, test_ok 1, fmt_ok 1, tests 231 (was 230),
alloc_untested_files 0 (was 1), allocation_sites 3,
vacuous_asserts 0, history_refs 0, line_length_max 100, fn_lines_max 48,
assert_density 2.0930232558139537, usize_count 0, loc 12056
```

Acceptance `alloc_untested_files` is 0: the table line reads
`| allocation-failure-tests | alloc_untested_files | 0 | no_increase - | 1 | yes | pass |`.

Mutation, `FITNESS_MUTATION_BASE=99118ef5da2b6d4f2229becf49cbeccc32f49f02 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-mut2"`
→ `### Fitness: all gates pass`, exit 0, and its Mutation section:

```
### Mutation: not applicable (no mutable src/ line changed since `99118ef5da2b`)
```

`$TMPDIR/fitness-mut2.json` records `mutants_generated: 0, mutants_planted: 0,
mutants_killed: 0, mutants_survived: 0, mutants_equivalent: 0, mutation_ok: 1`, so
`no-surviving-mutants` and `mutation-runs` both pass. Nothing was planted because every line this
task added is inside a `test` block or inside a `/// Test helper` function, which
`fitness/mutate.sh` deliberately leaves alone. No claim was added to
`tests/equivalent_mutants.jsonl`; it is unchanged.

The acceptance's hand-planted mutant, run in a scratch copy of this tree (`$TMPDIR/finalA`, the
`errdefer allocator.free(entries);` line deleted from `parse`; fresh `ZIG_LOCAL_CACHE_DIR`):

```
scratchA exit=1
test
+- run test 213 pass, 1 fail (214 total); 641 leaks
error: 'gguf.file.test.each array allocation failing is OutOfMemory and frees what the parse already holds' failed:
       fail_index: 1/2
       allocated bytes: 168
       freed bytes: 0
       allocations: 1
       deallocations: 0
       allocation that was made to fail:
           .../finalA/src/gguf/file.zig:100:54: 0x126035d in parse (main.zig)
               const tensors: []TensorInfo = try allocator.alloc(TensorInfo, header.tensor_count);
```

That also pins the comment's ordering claim: at `fail_index` 1 the allocation made to fail is the
tensor array's, and the 168 bytes still held are the three entries allocated before it.

Second `errdefer` (`$TMPDIR/finalB`, `errdefer allocator.free(tensors);` deleted): the suite still
fails, but through the existing error-path tests rather than the new one —

```
scratchB exit=1
test
+- run test 214 pass (214 total); 466 leaks
error: 'gguf.file.test.a file cut at any length is Truncated before the infos, TensorOutOfBounds after' leaked 461 allocations:
error: 'gguf.file.test.a tensor offset past the data section is TensorOutOfBounds, before any subtraction' leaked 2 allocations:
error: 'gguf.file.test.general.alignment = 64 moves the data section and re-governs the offsets' leaked 1 allocations:
error: 'gguf.file.test.the alignment entry is refused before the first tensor info is parsed' leaked 1 allocations:
error: 'gguf.model_files.test.a declared second shard that is not there is refused, and the first is released' leaked 1 allocations:
```

`checkAllAllocationFailures` cannot reach that `errdefer`: it compares bytes allocated against
bytes freed only when the run returns `error.OutOfMemory`, and `parse` makes no allocation after
the tensor array is allocated, so no `fail_index` can fail one there. The tensor array's
`errdefer` matters only on a non-allocation failure (`TensorOutOfBounds`, `MisalignedTensor`,
`InvalidAlignment`), and those paths are already leak-checked against `std.testing.allocator` by
the tests named above — the `466 leaks` line is that check firing. Adding a duplicate test for it
would restate them, so it is not added; this is the one gap I know about, below.

## Concerns

- The new test kills the removal of the metadata array's `errdefer` directly; the tensor array's
  `errdefer` is covered only indirectly, by the existing error-path tests' leak reports
  (`scratchB exit=1`). That is a limit of `checkAllAllocationFailures`, not of this test, and the
  acceptance's "deletes one `errdefer`" case is the one the new test fails outright.
- `parse` is unchanged, so nothing in it is mutation-tested this round; the gate passes on 0
  planted mutants. If the evaluator wants a planted mutant in product code, the scratch runs above
  are the evidence for the two `errdefer` lines.
- Nothing else in `src/` allocates outside tests, so `alloc_untested_files` is 0 and stays 0 only
  if a future allocating file comes with its own checker test — which the manifest's
  `allocation-failure-tests` gate already enforces as `no_increase`.
