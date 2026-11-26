# T-089 round 1 — implementer

## Summary

The plan's one unwritten file is written: `src/ops/ple_rows.zig`, 555 lines, Appendix A byte for
byte plus a 17-line pair added to §7's item 11 (`diff -u` of Appendix A against the shipped file
prints one hunk of 17 added lines and nothing else). Appendices B, C and D were in HEAD before I
started and I did not rewrite them; I checked §6's checks against them. `zig build`, `zig build
test`, `zig fmt` and `/home/erik/factory/fitness/run.sh` are all green, and the mutation pass on
the lines changed since `eab755d10624` planted 64, killed 61, left 0 survivors and matched 3
claims of equivalent mutants.

Checks, with what the tree printed:

```
$ wc -l src/ops/ple_rows.zig
555 src/ops/ple_rows.zig
$ grep -c '^test "' src/ops/ple_rows.zig
11
$ git diff --numstat eab755d106248337d2d99848ef90555a4684ff04 -- src/ops.zig build.zig tests/golden/ple_rows_test.zig
1       1       build.zig
4       0       src/ops.zig
45      34      tests/golden/ple_rows_test.zig
$ grep -c ple_rows src/ops.zig
4
$ grep -c 'ops.ple_token_rows' tests/golden/ple_rows_test.zig
1
$ grep -n 'ple_rows_test' build.zig
90:        .{ .root = "tests/golden/ple_rows_test.zig", .takes_ops = true },
$ awk 'length>100 {print FILENAME":"FNR": "length}' src/ops/ple_rows.zig tests/golden/ple_rows_test.zig src/ops.zig
(no output)
$ zig build test >/dev/null 2>&1; echo $?
0
$ zig build test --summary all 2>&1 | grep -E 'Build Summary'
Build Summary: 29/29 steps succeeded
$ zig fmt src build.zig            # then git status: only the two files below
```

The op is what produces the golden's rows: I flipped one byte of
`tests/golden/ops/ple_rows.bin` at `size-6` and `zig build test` answered

```
error: 'ple_rows_test.test.every row equals the row the Zig port of Strata's loop computes' terminated with signal ABRT with stderr:
error: 'ple_rows_test.test.every row of every head lies inside that head's own range' terminated with signal ABRT with stderr:
Build Summary: 27/29 steps succeeded (1 failed); 213/216 tests passed (3 crashed)
```

The byte is restored: `sha256sum tests/golden/ops/ple_rows.bin` is
`f7934b60cff9a1b3a2f1d8515cbca97f881e96bbf1b4566e0305a3d14cc17660` before the probe and after the
restore, and `git status --short` lists no change to it.

## Files changed

- `src/ops/ple_rows.zig` — new, 555 lines, untracked. Appendix A's 538 lines verbatim, plus 17
  lines in the test `"a head with no rows, or a range past the int32 row index, is refused"`
  (see Deviation 1).
- `tests/equivalent_mutants.jsonl` — 3 lines appended, the claims below.
- In HEAD before I started, verified and left as shipped: `src/ops.zig` (+4 −0), `build.zig`
  (+1 −1), `tests/golden/ple_rows_test.zig` (+45 −34). Nothing else in `src/`, `tests/`, `bench/`
  or `build.zig` changed.

## Deviations from the plan

1. **The new file is 555 lines, not §3's `+538 −0` / §6 step 1's `wc -l` → `538`.** The 17 added
   lines are one accepted/refused pair inside §7 item 11's test, which Appendix A's fence omits.
   The first mutation pass listed this survivor:

   ```
   - `src/ops/ple_rows.zig:142` boundary: `if (vocab > row_index_max) return error.HeadRangeInvalid; // and its width` → `if (vocab >= row_index_max) return error.HeadRangeInvalid; // and its width`
   ```

   §7 item 11 promises "each of the three range comparisons is killed on both sides", and the
   fence puts a pair at `offset + vocab == row_index_max` and `+1` but no case with
   `head_vocab_sizes == row_index_max`, so that promise was unkept by the fence itself. Added:
   offsets `{0, 500, 1_000, 0}` with `head_vocab_sizes` `{7, 11, 13, 2_147_483_647}` accepted and
   its rows pinned (`out[3] == 846_224_184`, `out[2] == 1_001`), then the same with a modulus of
   `2_147_483_648` refused. The pinned row is the arithmetic, not a guess: with the window
   `13, 7, 248_044` of the call `token_rows(out[0..], 13, &.{7}, params)`, the mixed value of the
   3-gram order is `1_997_890_018_600_582_770` and `1_997_890_018_600_582_770 % 2_147_483_647 =
   846_224_184` (computed in `$TMPDIR/chk/m.zig` with the same `*%`/`^` chain the op holds).
   Planting that mutant by hand (file copied to `$TMPDIR/ple_rows.orig.zig`, restored with `cp`)
   made the suite fail, which is the kill:

   ```
   error: 'ops.ple_rows.test.a head with no rows, or a range past the int32 row index, is refused' failed:
          .../src/ops/ple_rows.zig:142:37: 0x125cafa in check_head_ranges (main.zig)
                  if (vocab >= row_index_max) return error.HeadRangeInvalid; // and its width
   Build Summary: 27/29 steps succeeded (1 failed); 297/298 tests passed (1 failed)
   ```

   Everything else in the file is Appendix A's text unchanged. §6 step 7's `loc 24422` is the
   same 17 lines: the shipped tree measures `loc 24422 + 17 = 24439`, and over the four product
   files the change is 555 + 4 + 1 + 45 = 605 insertions and 35 deletions, not §6 step 8's
   `588 insertions, 35 deletions`.
2. **`grep -c ple_rows src/ops.zig` prints `4`, §6 step 2 predicts `3`.** The file is Appendix B's
   patch as shipped, and all four lines it adds contain `ple_rows`
   (`const ple_rows_module = …`, both `pub const` lines, and the `_ = @import(...)`), so the
   prediction is one low. Quoted plan line: "Check: `git diff --numstat src/ops.zig` → `4  0`;
   `grep -c ple_rows src/ops.zig` → `3`;" (`plan.md:229`).
3. **§6 step 6's `Build Summary: 29/29 steps succeeded; 577/577 tests passed` is not what this
   tree prints.** A passing run prints no test count here; what `--summary all` prints is the
   single line pasted in the Summary section, and `zig build test` exits 0. A *failing* run does
   print counts (`27/29 steps succeeded (1 failed); 297/298 tests passed (1 failed)`), so the
   count is not suppressed by a test that writes to stderr — the passing form simply omits it.
4. **Appendix A's comment `// six refusals, and not one row written` was false as shipped and is
   true now.** Its fence held five `expectError` calls
   (`awk 'NR>=485' <Appendix A> | grep -c expectError` → `5`); the case I added is the sixth, so I
   left the comment untouched rather than "fixing" it to five.
5. **`tests/equivalent_mutants.jsonl` is not in §3's table.** The contract names it for equivalent
   claims and it is under `tests/`, so it is in the diff. §9's "no report file beyond the round's
   own" is respected; this is not a report.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`, exit 0.
The gates §8 names, as measured:

```
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.04296875 | >= 2 | 2.055776892430279 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 459 | no_decrease - | 448 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| size | loc | 24439 | track - | 23868 | no | pass |
```

Every value §8 predicted matches, except `loc` (24439 against 24422, Deviation 1's 17 lines).

Mutation, run twice — before and after the added case:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" eab755d106248337d2d99848ef90555a4684ff04
### Mutation: 60 of 64 mutants killed (lines changed since `eab755d10624`)
8 did not compile and count for nothing; 262 s.
… 4 survivors: boundary at :141 and :142, guard-swap at :140 and :141
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" eab755d106248337d2d99848ef90555a4684ff04
### Mutation: 61 of 64 mutants killed (lines changed since `eab755d10624`)
8 did not compile and count for nothing; 254 s.
No mutant survived.
```

`$TMPDIR/mutation2.json`: `{"mutants_generated":72,"mutants_planted":64,"mutants_killed":61,
"mutants_survived":0,"mutants_equivalent":3,"mutants_invalid":8,"mutation_score":1,"seconds":254}`,
`survivors: []`. The 3 equivalents are claimed in `tests/equivalent_mutants.jsonl`:

- `:141` boundary `offset > row_index_max` → `offset >= row_index_max`: the only input they
  disagree on is `offset == 2_147_483_647`, and the original refuses that too — a modulus of 0
  answers the same `HeadRangeInvalid` two lines earlier, and every other modulus is at least 1,
  so `offset + vocab ≥ 2_147_483_648` and the sum guard one line later answers it.
- `:140` guard-swap (`vocab == 0` ↔ `offset > row_index_max`) and `:141` guard-swap (`offset >
  row_index_max` ↔ `vocab > row_index_max`): all four guards of `check_head_ranges` return the
  same error, with no write to `out`, no assert, no allocation and no print between them, and the
  error leaves `token_rows` unchanged through its `try`, so no input tells the orders apart.

## Feedback addressed

Not applicable — round 1.

## Concerns

- The chain in `check_head_ranges` cannot be pinned further by tests: its four guards all answer
  `HeadRangeInvalid`, mirroring the reference's single four-condition `if`
  (`third_party/strata-llama/src/models/qwen4exp.cpp:116-119`), so their order is unobservable and
  one of its bound weakenings (`offset >= row_index_max`) is shadowed by the sum guard. That is a
  property of the ported guard set, not of a missing fixture; the `mutants_equivalent` claims carry
  the argument.
- The width guard refuses a head that could still store its rows in `int32_t`: `head_vocab_sizes =
  2_147_483_648` at `head_offsets = 0` has every row ≤ 2_147_483_647, and the op refuses it because
  the sum passes `row_index_max`. The reference does the same at `qwen4exp.cpp:119`, so the case is
  pinned as a refusal in the test I added rather than argued as a bug.
- `zig build test` prints `failed command: … --listen=-` for the golden test binaries that write to
  stderr while exiting 0 (AGENTS.md notes this). The exit code is checked separately:
  `zig build test >/dev/null 2>&1; echo $?` → `0`.
- Two §6 Check predictions are off without any code being wrong (Deviation 2's `3` against `4`,
  Deviation 3's missing test count). If §6's checks are re-run as acceptance evidence, those two
  lines will disagree with the tree.
