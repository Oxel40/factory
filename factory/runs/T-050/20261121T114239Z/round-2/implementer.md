# T-050 round 2 — implementer report

## Summary

Round 1 failed only on `no-surviving-mutants` (3 survivors); the goldens, the generator and the
framing were already in the tree. Round 2 adds the inputs that kill those three survivors and
deletes one unreferenced helper. Nothing in the task's data or generator moved: re-running
`tests/golden/gen/run.sh` (29.5 s) reproduces every file byte for byte, so the checked-in
`tests/golden/ops/*.bin`, `tests/golden/ops/README.md` and `tests/golden/quant/` are unchanged by
this round.

## Files changed

`git diff --stat` for this round:

```
 tests/golden/ops_test.zig | 41 +++++++++++++++++++++++++++++++++++------
 tests/golden/sample.zig   |  7 -------
 2 files changed, 35 insertions(+), 13 deletions(-)
```

- `tests/golden/ops_test.zig`
  - new test helper `fits_budget(total: u64) bool` (`return total < op_file_bytes_max;`) next to
    the other test helpers; the budget check in `test "the op files fit their budget and each
    holds what its name says"` now calls it instead of `total <= op_file_bytes_max`, and that test
    now also pins the bound from both sides with `assert(fits_budget(1_048_575));` and
    `assert(!fits_budget(1_048_576));` (1 MiB = 1024 × 1024 = 1 048 576 bytes, and the bound is
    exclusive, like `framing_test.zig:195`'s `total < file_bytes_max`);
  - `op_file_bytes_max`'s line now carries `// one mebibyte, an exclusive bound`, which makes it a
    line changed since the task base again, so the mutation pass plants its `limit` mutant
    (round 1's survivor at the old line 24 was not re-planted when the line was untouched);
  - `test "a case header that is truncated or declares an empty section is refused"` gains
    `no_rows_past` = `header(0, case_vector_elements_max + 1, 0, 1)` and `no_output_past` =
    `header(0, case_vector_elements_max + 1, 1, 0)`: an element count past the element limit
    *and* an empty `row_count` / `output_values`, expected `EmptyCase`;
  - `test "a declared element or row count over the limit is refused before it is priced"` gains
    `both_past` = `header(0, case_vector_elements_max + 1, case_row_count_max + 1, 1)`, expected
    `TooManyElements`, with the two single-limit inputs beside it (one field past, the other
    legal) so the order of the two guards is pinned in both directions.
- `tests/golden/sample.zig`: the unreferenced `/// Test helper … fn drain_cases` (Appendix B's
  helper, 7 lines) is gone. Nothing called it — `ops_test.zig` has its own `drain` — and an
  unreferenced non-`pub` declaration is never analyzed, so it was dead code. `read_case`, `Cases`,
  the limits and `checksum` are untouched.

## Deviations from the plan

1. **Plan §4.6's checksum literals are not the generated files' FNV-1a.** Measured in this
   session over the checked-in bytes, with the same FNV-1a 64 (`fnv_offset_basis`
   14_695_981_039_346_656_037, `fnv_prime` 10_995_116_282_11) the tests use:

   ```
   rms_norm.bin 0xd40f567c6c36f3cc
   matvec.bin 0x3afbc8ac5820e07c
   swiglu.bin 0x7604e53fb22b2f79
   ```

   which are the literals the tree pins (`0x3f3a7e6142a749e7`, `0x6346c7428923d55e`,
   `0x14eca170388503d5` from §4.6 match nothing in the diff). The closest correct thing is what
   round 1 already did: pin the measured values. Per-case output-section checksums are pinned the
   same way, read off the generated file.
2. **§4.5's `read_case(bytes, expected: TensorType)` is `expected: ?TensorType` in the tree**
   (round 1). `matvec.bin` holds five different formats in one file, so one expected type per
   file cannot walk it — §7's own test 2 says as much ("one expected type per file is wrong and
   the table drives the walk case by case"), and no signature in §4.5 can do that with a
   non-nullable `TensorType`. `null` means "the file names no single format; every id the size
   table knows is accepted". The count error is `CasesCountTooLarge`, mirroring the existing
   `SampleCountTooLarge`.
3. **§4.6's constant name `ops_file_bytes_max` is `op_file_bytes_max` in the tree** (round 1),
   after `framing_test.zig:33`'s `file_bytes_max`. Kept; renaming churns an otherwise unchanged
   line.
4. **Appendix B's `drain_cases` in `sample.zig` is deleted** (Files changed above): it has no
   caller, and a declaration nothing references is not analyzed.
5. **§7's test list is 11 named tests; the tree has 13** in `tests/golden/ops_test.zig`
   (`grep -c '^test "' tests/golden/ops_test.zig` → `13`), covering §7's cases under different
   names plus the README-content test. Round 2 changed no test's identity, only its inputs, so
   `tests` never shrank (251, previous 238).
6. **§6 step 1's `wc -l` for `ops.c` says 602; the file is 716 lines** (`wc -l
   tests/golden/gen/ops.c` → `716`). The plan miscounted its own Appendix A fence; no gate reads
   the number.
7. **Round 2's additions are not in §7**: the two pair-guard inputs and the budget-boundary
   asserts, plus the `fits_budget` helper that lets the budget be pinned from both sides instead
   of a constant compared with its own value (a `no-vacuous-asserts` shape, and the analyzer's
   `own_definition` flags exactly that). §7 pins each limit guard *alone* — never two guards on
   one input — which is why `guard-swap` survived round 1.

## Feedback addressed

All three offenders from `round-1/feedback.md`. Each was re-planted by hand in a scratch copy
under `$TMPDIR/probe` (never in the worktree) and confirmed to fail; the scratch copy is deleted.

1. `tests/golden/ops_test.zig:24` `limit`:
   `const op_file_bytes_max: u64 = 1_048_576;` → `… = 1048577;` — killed by
   `assert(!fits_budget(1_048_576));`. Probe output:

   ```
   error: 'ops_test.test.the op files fit their budget and each holds what its name says' terminated with signal ABRT with stderr:
          thread 2317812 panic: reached unreachable code
          /usr/lib/zig/std/debug.zig:442:14: 0x1046e99 in assert (std.zig)
              if (!ok) unreachable; // assertion failure
              assert(!fits_budget(1_048_576)); // and a whole mebibyte does not
   Build Summary: 7/9 steps succeeded (1 failed); 44/45 tests passed (1 crashed)
   ```

2. `tests/golden/sample.zig:193` `guard-swap` (EmptyCase ⇄ TooManyElements) — killed by the
   `no_rows_past` / `no_output_past` pair in `test "a case header that is truncated or declares
   an empty section is refused"`. Probe output:

   ```
   +- run test 19 pass, 1 fail (20 total)
   error: 'ops_test.test.a case header that is truncated or declares an empty section is refused' failed:
   Build Summary: 7/9 steps succeeded (1 failed); 264/265 tests passed (1 failed)
   ```

3. `tests/golden/sample.zig:194` `guard-swap` (TooManyElements ⇄ TooManyRows) — killed by
   `both_past` in `test "a declared element or row count over the limit is refused before it is
   priced"`. Probe output:

   ```
   error: 'ops_test.test.a declared element or row count over the limit is refused before it is priced' failed:
   Build Summary: 7/9 steps succeeded (1 failed); 44/45 tests passed (1 failed)
   ```

No claim was made in `tests/equivalent_mutants.jsonl`; that file is untouched and does not exist
in the diff.

## Fitness

```sh
zig fmt --check src tests build.zig   # exit 0
zig build && zig build test           # exit 0
/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"
```

with `FITNESS_MUTATION_BASE=7630a8d2654b3b18d4a0df7ac1e8a09cd20da906`. Every gate passes:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1188811188811187 | >= 2 | 2.158273381294964 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 251 | no_decrease - | 238 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | 1 | no | pass |
| size | loc | 13218 | track - | 12502 | no | pass |
```

Mutation pass (`jq '.mutation' "$TMPDIR/fitness3.json"`), no whole-tree run:

```
### Mutation: 52 of 52 mutants killed (lines changed since `7630a8d2654b`)

2 did not compile and count for nothing; 42 s.

No mutant survived.
```

```json
{
  "base": "7630a8d2654b3b18d4a0df7ac1e8a09cd20da906",
  "mutants_generated": 54,
  "mutants_truncated": false,
  "mutants_planted": 52,
  "mutants_killed": 52,
  "mutants_survived": 0,
  "mutants_equivalent": 0,
  "mutants_invalid": 2,
  "seconds": 42,
  "survivors": [],
  "equivalents": [],
  "mutation_score": 1
}
```

The pass plants 54 mutants: 44 on the changed lines of `tests/golden/sample.zig` (the `read_case`
guards with their delete/swap pairs, the `Cases` guards, the `limit` mutants of
`case_header_bytes`, `case_row_count_max` and `case_count_max`, and the two FNV constants), 1 on
`tests/golden/ops_test.zig` (the `limit` mutant of `op_file_bytes_max`), and 9 `golden-byte`
mutants over the three new `.bin` files. `framing_test.zig` yields none: its only changed lines
are `sample.checksum` call sites inside test blocks. Two of the 54 do not compile, leaving the 52
planted above.

Acceptance check the plan's §6 step 3 names, run in this session after the round-2 edits —
`tests/golden/gen/run.sh` again, then:

```
$ git diff --exit-code tests/golden/ops tests/golden/quant
exit=0
$ wc -c tests/golden/ops/*.bin
229840 tests/golden/ops/matvec.bin
 30736 tests/golden/ops/rms_norm.bin
  7696 tests/golden/ops/swiglu.bin
$ du -cb tests/golden/ops/* | tail -1
273511	total
```

so the three `.bin` files (268 272 bytes) plus the README are 273 511 bytes, under the 1 MB
budget, and the regeneration is byte-for-byte.

## Concerns

- `line_length_max` sits exactly on the gate at 100 columns, on two round-1 doc comments
  (`tests/golden/sample.zig:232` and `:316`). The gate is `<= 100`, so it passes, but there is no
  headroom and `zig fmt` wraps nothing: anyone adding prose to those files must stay ≤ 99.
- The budget lives in a test file as a constant only `fits_budget` reads. A later task that adds
  a fourth op file has to grow the `@embedFile` list and the table in `ops_test.zig`; the
  boundary asserts will not notice a new file, only a budget constant that moved.
- Nothing in `src/` reads these goldens yet (§9 keeps it that way), so the goldens are only
  anchored by the framing tests and their checksums until an M2 op task consumes them.
- `tests/golden/gen/ops.c` is 716 lines, not the 602 §6 step 1 states; the number is prose only,
  but an evaluator grepping for it will find the mismatch.
