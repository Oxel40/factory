# T-142 round 1 — implementer

## Summary

Split `src/cli/forward_test.zig` (measured at the base: 3 185 lines, `grep -c '^test '` 39 — the task text's
2 642 / 32 do not match this tree) into six files by concern, no behaviour change:

| file | lines | `^test ` blocks | concern |
|---|---|---|---|
| `src/cli/forward_test.zig` (modified) | 838 | 14 | report rows, command reads and refusals, mixer/PLE run allocations |
| `src/cli/forward_fixture.zig` (new) | 283 | 1 | shared capture writers |
| `src/cli/forward_image.zig` (new) | 722 | 0 | model-image tables and shard writers |
| `src/cli/forward_walk_test.zig` (new) | 792 | 14 | `check_model` walks and capture-reader refusals |
| `src/cli/forward_ple_test.zig` (new) | 329 | 3 | PLE-injection walk |
| `src/cli/forward_head_test.zig` (new) | 340 | 8 | head answer and logits row |

All 39 base test blocks appear exactly once across the five test files; every file is under 1 000 lines. The
fixture allocation-failure block adds one test: the analyzer's `tests` metric moves 822 -> 823. `src/cli.zig`'s
test block imports all seven `cli/forward*.zig` modules. The 39 moved blocks' bodies are verbatim; only import
lists, `pub` markings, module-qualified call sites, and three re-wrapped >100-column lines changed.

Mutation pass:

```
### Mutation: 11 of 11 mutants killed (lines changed since `33e4209bfaea`)

2 did not compile and count for nothing; 229 s. 785 of the lines are in `/// Test helper` functions, which are never mutated (...)

No mutant survived.
```

One full pass reached the last mutant; no `MUTANTS_OFFSET` continuation was printed. No entries were appended to
`tests/equivalent_mutants.jsonl` (no survivors to claim).

## Files changed

`git diff --name-only 33e4209bfaeabb40d1e417ccb70f94846db6785e` over the allowed paths plus the new untracked files:

- `src/cli.zig` (+5)
- `src/cli/forward_test.zig` (+48 −2395)
- `src/cli/forward_fixture.zig` (new, 283 lines)
- `src/cli/forward_image.zig` (new, 722)
- `src/cli/forward_walk_test.zig` (new, 792)
- `src/cli/forward_ple_test.zig` (new, 329)
- `src/cli/forward_head_test.zig` (new, 340)
- `factory/runs/T-142/20261218T032822Z/plan.md` (plan, updated during the build)

`git diff --name-only` also lists `factory/runs/T-142/.../orchestrator.md` and `task.md`; I never wrote those —
they are the orchestrator's own files in the working tree.

## Deviations from the plan

1. Plan §4: "no new functions, types, constants or signatures. Every moved declaration keeps its exact text;
   only each file's import list and section headers change." `capture` in `forward_fixture.zig` now takes a
   leading `alloc: std.mem.Allocator` and its ten call sites pass `std.testing.allocator` (the allocator it
   hardcoded before). The `allocation-failure-tests` gate (`alloc_untested_files <= 0`) counts a file with
   allocation sites and no `checkAllAllocationFailures` call in the same file; that checker can only starve the
   allocator instance it hands its test function, so the shared writer had to name its allocator. `plan.md` §4
   carries the `Revised during the build:` note.
2. Plan §7: "`forward_fixture.zig` (0 test blocks — writers only; pinned by every test that calls them)." It now
   holds one test block, `every allocation of the capture writer failing is reported, and none of it leaks`
   (`checkAllAllocationFailures` over `capture` through `capture_with_allocator`). Test metric 822 -> 823; the
   gate is `no_decrease`. §7 and §8 carry `Revised during the build:` notes.
3. Plan §8 wrote "function_length max 80 -> unchanged". That line mistyped the base measurement: the base
   `fn_lines_max` is 70 and the shipped tree measures 70 (gate `<= 70`, pass). §8 carries the correction note.
4. Two line-wrap fixes touched moved text verbatim-ness minimally: three >100-column lines (a `pub const` with a
   trailing comment, `image_specs`' signature, a `const arrays` type) had their comment moved above the statement
   or the signature wrapped; the tokens are unchanged. A first wrap used `const arrays_len: usize = ...`, which
   tripped `explicit-int-sizes` (`usize_count` baseline 0); the shipped line is `const arrays_len = ...`.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness/new"` on the shipped tree exits 0 and prints
`### Fitness: all gates pass`. Key rows (value / threshold / result):

- `tests` 823 `no_decrease` (base 822) pass; `test_ok` 1, `build_ok` 1, `fmt_ok` 1, `test_releasesafe_ok` 1 pass
- `assert_density` 2.0050335570469797 `>= 2` pass; `density_functions` 596, `density_asserts` 1195
- `fn_lines_max` 70 `<= 70` pass; `line_length_max` 100 `<= 100` pass
- `usize_count` 0 `no_increase` pass; `alloc_untested_files` 0 `<= 0` pass
- `layer_violations` 0, `import_cycles` 0, `unreferenced_files` 0, `unregistered_files` 0 — all pass
- `pub_undocumented` 20 `no_increase` pass; `line_citations` 100 `no_increase` pass; `citations_bad` 0,
  `symbols_bad` 0 pass; `comment_ratio` 0.302 `<= 0.303` pass
- `forward_ok` 1 (`forward-check-runs-gate` == 1), `forward_layers` 36 `no_decrease`,
  `forward_rel_l2_layer0` 7.8104485826178E-8 `<= 0.001` — pass
- `fuzz_ok` 1, `fuzz_tests` 6 `no_decrease`, `golden_regen_ok` 1 — pass
- `no-surviving-mutants`: the separate `mutate.sh` pass killed 11 of 11 planted mutants (above); the run.sh
  table's mutation rows print `-` because that run had no `FITNESS_MUTATION_BASE`.

The plan's `fitness-prediction` fence is the `.metrics` object of this last `run.sh` JSON (verified equal to
`$TMPDIR/fitness/new.json`'s `.metrics` by a `json.loads` compare, not retyped).

## Concerns

- `capture`'s new allocator parameter is the only signature in the change; it is test-only surface in a
  fixture module, and every non-allocation call site passes `std.testing.allocator` explicitly.
- `ReleaseFast` was not compiled (the gates cover Debug tests and the `tests-releasesafe` step, which passed);
  an optimized-mode compile of these modules was not measured this round.
- `fuzz_edges` tracked 842 -> 846 and `loc` 45285 -> 45414 (+129 net: the split adds per-file import and section
  headers, and the new allocation-failure block); both are track-only rows.
- The mutation set is small (13 generated, 11 planted, 2 did not compile) because 785 changed lines sit in
  `/// Test helper` bodies and container-scope tables the tool never mutates; per the mutate.sh banner, only a
  hand plant would test those.
