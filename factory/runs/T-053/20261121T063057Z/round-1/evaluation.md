VERDICT: APPROVE

## What was judged

The diff is +25 lines in one file, `src/gguf/file.zig`: a `/// Test helper` fn
`parse_with_allocator` (849) and one test (853). No product line changed — `parse` (93–102)
already pairs each `allocator.alloc` with an `errdefer …free`, so the task's conditional
("if a failure leaks … fix `parse`") does not apply and was not invented into a change.

Plan conformance is judged against `task.md`: `plan.md` is 2 lines (`PLAN`, the heading) and so is
`plan-attempt-1.md`; the planner wrote no body and the orchestrator logged it twice
(`orchestrator.md`: "planner attempt 1/2 wrote an incomplete plan: no fitness-prediction block"). The implementer said so in its first line rather than inventing a plan. Nothing in the
diff is beyond the task: one checker test, the two-tensor fixture the file already builds
(`build_example_file`: 3 entries, 2 tensors), no new fixture, no extra product code.

Acceptance is met and independently re-measured here:

- `alloc_untested_files` 0 (was 1) — earned, not gamed: `fitness/analyzer/src/main.zig:266`
  counts calls of `checkAllAllocationFailures`, and `src/gguf/file.zig:864` is a real one; the
  three product allocation sites are `src/gguf/file.zig:93`, `:101`,
  `src/cli/dequantize.zig:56`, and that last file already had its own checker test.
- The named plant (delete one `errdefer` in `parse`) fails the new test with a leak — my run
  below, not the implementer's.

## Correctness of the new test

`std.testing.checkAllAllocationFailures` (`/usr/lib/zig/std/testing.zig:1145`) requires the
helper's first parameter to be an `Allocator`, returns `SwallowedOutOfMemoryError` when a run
succeeds after an induced failure, `NondeterministicMemoryUsage` when the allocation count
changes, and compares `allocated_bytes` against `freed_bytes` on every run that returns
`error.OutOfMemory`. `parse` allocates exactly twice through the passed allocator and
`build_example_file` allocates nothing (fixed buffer), so `needed_alloc_count` is 2 and both
failures are reachable. `bytes` borrows the test's `buffer`, alive for all three runs. The helper
is referenced by the test, so it is compiled; no anchor needed.

The three claims the added comments make all held in a scratch run: at `fail_index` 1 the
allocation made to fail is `src/gguf/file.zig:101` (the tensor array), 168 bytes are still held
(the 3 entries allocated before it), and 0 were freed.

## Mutants (my runs, this session)

Scratch copies of `src tests build.zig build.zig.zon` under `$TMPDIR/T053-eval`, one plant per
command, `zig test src/main.zig` with a shared `ZIG_LOCAL_CACHE_DIR` (a copy, because `zig build
test` in the read-only tree reports `run test cached` and exits 0 having run nothing):

1. `errdefer allocator.free(entries);` (`file.zig:94`) deleted → the new test **FAILS**:
   `fail_index: 1/2`, `allocated bytes: 168`, `freed bytes: 0`, allocation made to fail at
   `file.zig:101:54 in parse`. This is the acceptance criterion, reproduced.
2. `errdefer allocator.free(tensors);` (`file.zig:101`) deleted → suite **red**, exit 1:
   `All 214 tests passed.` then `466 errors were logged` (SafeAllocator leak reports). Killed, by
   the pre-existing error-path tests, not by the new one — see Notes.
3. Helper's `deinit(&file, allocator);` replaced by zeroing the two lengths (a release that does
   not free) → exit 1, `2 errors were logged … 1 tests leaked memory`. The success run's balance
   is pinned. (Deleting the `deinit` line outright is not a clean plant: it leaves `file` unused
   and fails at compile time.)
4. Helper swallowing the failure (`_ = parse(allocator, bytes) catch return;`) → the new test
   **FAILS** with `SwallowedOutOfMemoryError`. The test pins that `error.OutOfMemory` is
   *returned*, not merely that no bytes leak.

4 planted, 4 killed. Tool mutants: 0 planted, correctly — `fitness/analyzer/src/mutants.zig:10,
383-390` skips test blocks and `/// Test helper` functions, and every line this task changed is
one or the other, so "not applicable" is the tool working, not a gap. No claim was added to
`tests/equivalent_mutants.jsonl`; none is needed.

## TigerStyle

The helper copies the pattern already in this tree (`src/cli/dequantize.zig:129`
`write_row_with_allocator` and its test at `:316`): same `*_with_allocator` name, same
`/// Test helper:` opening, same single-checker test. Naming, snake_case, explicit types, no
`usize`, longest added line 98 columns, `zig fmt --check` clean, no history references, no
asserts added (so none vacuous), no function split, one test added (231, up from 230). Comments
explain why and are true; the fixture is the file's existing example, whose non-zero counts are
what make the second failure carry 168 bytes. Negative space is covered: the failure paths are
the tested case.

## Nits (non-blocking)

- None

## Notes

- The empty `plan.md` is a factory fault, not a code one: the planner emitted a 2-line file twice
  and the loop proceeded past its own "incomplete plan" check. The task text was specific enough
  that this round lost nothing, but a round whose plan is empty makes the plan-conformance check
  — and the plan-owned vacuous-assert authoring — silently vacuous; worth the retro looking at why
  attempt 2 was accepted after being rejected.
- Coverage boundary worth recording, not worth a test: `checkAllAllocationFailures` can only fail
  an allocation that happens, and `parse` allocates nothing after the tensor array, so that
  array's `errdefer` (`file.zig:101`) is unreachable to this test. Plant 2 shows it is still
  load-bearing under the pre-existing error-path tests (`Truncated`, `TensorOutOfBounds`,
  `MisalignedTensor`, `InvalidAlignment`), which all run against `std.testing.allocator`. The
  implementer's report says the same and declined to add a restating test; that was the right
  call. One inaccuracy in the report: it says `parse` "makes no allocation after the tensor array
  is allocated, so no `fail_index` can fail one there" — correct — but its scratchB quotes
  per-test leak lines ("leaked 461 allocations") where my run of the same plant prints
  SafeAllocator leak lines with `All 214 tests passed`; the suite still exits 1 either way.
- The whole-test deletion (`try std.testing.checkAllAllocationFailures(...)` removed) would leave
  the suite green, as it must for a test-only change — the mutator does not plant inside test
  blocks, and there is no smaller product line to pin. Plants 1, 3 and 4 are the substitute
  evidence that this test is not vacuous.
