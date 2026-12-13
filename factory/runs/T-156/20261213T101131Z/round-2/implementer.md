# T-156 round 2 — implementer

Task base: `7848971c846adb8ef05e923a0e1ce499d542cb17`. Round-1 tree (HEAD): `4e85abf T-156: round 1 (REVISE)`.

## Summary

Round 1 failed one gate, `no-surviving-mutants` (`mutants_survived 1`, offender
`src/model/reference.zig:640 guard-swap`). Round 2 removes that mutant construct, kills the survivor
the round-2 pass then reported, writes the plan's §7 cases round 1 left out, and puts the equivalence
claim in the file the contract names.

This round's four changes:

1. `src/model/reference.zig:639-644` — `read_node_file`'s error handling. The two adjacent guards
   round 1 wrote (`catch |err| if (err == error.FileNotFound) return null;` then
   `if (err == error.StreamTooLong) return error.SizeMismatch;`) are now one `switch` over the read
   error. Answers and comments are unchanged; what is gone is the adjacent-guard pair the tool swaps.

   ```zig
   const bytes: []u8 = dir.readFileAlloc(io, sub_path, gpa, .limited(limit_bytes)) catch |err|
       switch (err) {
           error.FileNotFound => return null, // the capture holds no such file
           error.StreamTooLong => return error.SizeMismatch, // one bound, as the other lists
           else => return err, // the read stopped for another reason
       };
   ```

2. `src/model/reference.zig` — new test
   `"a bad row after a good one leaves the rows and both node lists to the refusal"`, the §7 case
   round 1 skipped ("A bad row after a good one in the index refuses the whole list"). It is the
   only input that reaches `parse_index`'s `errdefer rows.deinit(gpa)` and its pair of
   `errdefer free_read(...)` with all three allocations live, so it is what pins those statements
   against `statement-delete`.
3. `src/model/reference.zig` — new test
   `"open_into writes the directory its own call names into the caller's reference"`, added to kill
   the survivor this round's pass reported (§Feedback addressed). Not a plan §7 case.
4. `src/cli/forward_test.zig` — the refusal table went from 4 rows to 6: the two §7 captures round 1
   left out are now cases, the top-level digest list over `digest_list_bytes_max` and a top-level
   digest row naming a path with no digest before it; the table's comment now says six refused
   captures, which is what it holds.

Gates: `zig build` exit 0, `zig build test` exit 0, `zig fmt src build.zig` clean, and
`bash fitness/run.sh . "$TMPDIR/fitness"` exits 0 with `### Fitness: all gates pass`.
The mutation pass over the lines changed since the task base reports **no survivor**: 100 generated,
84 planted and killed, 15 did not compile, 1 claimed equivalent.

## Files changed

This round, `git diff HEAD --numstat`:

```
24	5	src/cli/forward_test.zig
46	5	src/model/reference.zig
```

The whole task diff, `git diff --numstat 7848971c846adb8ef05e923a0e1ce499d542cb17`, product paths:

```
555	3	src/cli/forward.zig
362	8	src/cli/forward_test.zig
39	2	src/cli/report.zig
26	5	src/model/ffn.zig
89	12	src/model/layer.zig
793	13	src/model/reference.zig
1	0	tests/equivalent_mutants.jsonl
```

That same command also lists `factory/runs/T-156/…` (the orchestrator's journals for this task,
already in HEAD); this round wrote no file outside `src/` except this report, and
`git status --short` after the last `zig fmt` lists only the two product files above.
`tests/equivalent_mutants.jsonl` gained one line by `cat >>`: line 46, the base file holding 45
(`git show 7848971…:tests/equivalent_mutants.jsonl | wc -l` → `45`; the file now holds 46).

## Deviations from the plan

1. **§4's `read_node_file` error handling is a `switch`, not two `if`s.** The plan's paste is:

   ```zig
   const bytes: []u8 = dir.readFileAlloc(io, sub_path, gpa, .limited(limit_bytes))
       catch |err| {
       if (err == error.FileNotFound) return null; // the capture holds no such file
       if (err == error.StreamTooLong) return error.SizeMismatch; // one bound, as the other lists
       return err; // the read stopped for another reason
   };
   ```

   Those two guards are the round-1 pass's only surviving mutant, reported as the pair-swapped
   `guard-swap` at `src/model/reference.zig:640` (see §Feedback addressed). A fixture cannot trip
   `FileNotFound` and `StreamTooLong` on one read, so no input separates the two orders. The
   `switch` answers the same three ways, with the same names and comments, and has no
   adjacent-guard pair to swap.
2. **§3's test-file column names `tests/forward_test.zig`; the tree's file is
   `src/cli/forward_test.zig`** (round 1's report recorded the same). This round's CLI cases went
   into that existing file.
3. **New, not in §7:** the test that kills `src/model/reference.zig:570`
   (`reference.* = .{ .dir = dir, .sums = undefined };`). The mutation pass named the survivor; §7
   has no case for it, so I added one and said so here.

Round 1's other deviations (the `open_into`/`digest_line`/`list_entries` shapes, `app` already in
`usage_text`, §6's line numbers) stand as its report states them; nothing this round changes them.

## Feedback addressed

Round 1's feedback opens `The evaluator did not run: fix these first.` and its only failing gate is
`no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL**`, with one offender and one
claim. There is no `round-1/evaluation.md` to read: `round-1/` holds `feedback.md`, `fitness.json`,
`fitness.md`, `implementer.md`. So the feedback is the gate table, and its items are:

1. **`no-surviving-mutants`, offender `src/model/reference.zig:640 guard-swap`** — the two adjacent
   `catch |err|` guards became the `switch` above. Re-run over the same base, both slices, no
   survivor (pastes in §Fitness).
2. **The claim was in the report, not in the file.** `src/model/reference.zig:544 guard-delete`
   (the seventh-field guard) is now the 46th line of `tests/equivalent_mutants.jsonl`, with the
   reason round 1 wrote; the appended line is the `1 0` in the numstat above.
3. **This round's own survivor, killed rather than claimed** — the offset-61 slice, run before the
   fix, reported:

   ```
   ### Mutation: 32 of 34 mutants killed (lines changed since `7848971c846a`)
   - `src/model/reference.zig:570` statement-delete: `reference.* = .{ .dir = dir, .sums = undefined };` → `(line deleted)`
   ```

   A caller can hand `open_into` a `Reference` that already holds another capture's directory, so
   this is not an equivalence: the new test (§Summary 3) hands over a directory holding no capture
   file and reads the residual after the call, which comes from the directory the call named.
   Hand plant in a `$TMPDIR` copy (`$TMPDIR/plant`, deleted; the worktree was never touched) — line
   570 of the copy deleted, `zig build test`:

   ```
   +- run test 605 pass, 1 fail (606 total)
   error: 'model.reference.test.open_into writes the directory its own call names into the caller's reference' failed:
       …/src/model/reference.zig:404:9: 0x155f424 in read_bytes (main.zig)
       …/src/model/reference.zig:300:29: 0x155efbf in residual (main.zig)
       …/src/model/reference.zig:740:5: 0x1578e33 in test.open_into writes the directory its own call names into the caller's reference (main.zig)
   exit=1
   ```

   With the line in place the same suite exits 0. The offset-61 slice re-run after the test:
   `### Mutation: 33 of 34 mutants killed … No mutant survived.`
4. **The gates that were already passing still pass**: `tests 778 → 780` against previous 761
   (`tests-never-shrink` pass), `comment_ratio 0.303 <= 0.307`, `line_citations 100 no_increase`,
   `citations_bad 0`, `symbols_bad 0`, `assert_density 2.0070 >= 2`, `line_length_max 100 <= 100`,
   `fn_lines_max 65 <= 70`.

## Fitness

`cd worktree && zig build` → exit 0. `timeout 400 zig build test` → exit 0.
`zig fmt src build.zig` → no file left unformatted (`fmt_ok 1`).
`timeout 840 bash fitness/run.sh . "$TMPDIR/fitness"` → exit 0, `### Fitness: all gates pass`.
Rows of the table (50 metric rows; every one `pass`, the failing gate of round 1 gone):

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.007029876977153 | >= 2 | 2.014787430683919 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 780 | no_decrease - | 761 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 21 | track - | 16 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | … | no | pass |
| forward-check-routes | forward_routes_matched | 3 | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 16 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 840 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 14 | no | pass |
| mutants-planted | mutants_planted | - | track - | 39 | no | pass |
| mutants-generated | mutants_generated | - | track - | 53 | no | pass |
| size | loc | 42966 | track - | 41145 | no | pass |
```

The `forward-check-layer0` row is elided with `…` in the paste above; its value is
`7.955551070242233E-8`, the same as round 1's.

The mutation rows are `-` above because this `run.sh` invocation has no `FITNESS_MUTATION_BASE`; the
pass itself is the `mutate.sh` command from the prompt, run in the foreground:

```
MUTANTS_OFFSET=0 MUTATION_JOBS=3 MUTATION_BUDGET_S=760 timeout 800 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutA" 7848971c846adb8ef05e923a0e1ce499d542cb17
### Mutation: 51 of 51 mutants killed (lines changed since `7848971c846a`)
10 did not compile and count for nothing; 764 s. 179 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 98, `src/model/reference.zig` 81): only a hand plant tests them. Only the first 61 of 100 ran. Run the same command with `MUTANTS_OFFSET=61` for the rest.
No mutant survived.

MUTANTS_OFFSET=61 MUTATION_JOBS=3 MUTATION_BUDGET_S=700 timeout 740 … "$TMPDIR/mutB" …   (before the :570 test)
### Mutation: 32 of 34 mutants killed (lines changed since `7848971c846a`)
5 did not compile and count for nothing; 540 s. … Only mutants 62 to 100 of 100 ran.
- `src/model/reference.zig:570` statement-delete: …   (one survivor)

MUTANTS_OFFSET=61 MUTATION_JOBS=3 MUTATION_BUDGET_S=600 timeout 650 … "$TMPDIR/mutC" …   (after the :570 test)
### Mutation: 33 of 34 mutants killed (lines changed since `7848971c846a`)
5 did not compile and count for nothing; 505 s. … Only mutants 62 to 100 of 100 ran.
No mutant survived.
Claimed equivalent (the evaluator judges each reason):
- `src/model/reference.zig:544` guard-delete: …
```

Totals for the tree as it stands: `mutants_generated 100`, `mutants_planted 84` (51 + 33), all 84
killed, `mutants_invalid 15` (10 + 5), `mutants_equivalent 1`, `mutants_survived 0`.

## Concerns

- **The claim at `src/model/reference.zig:544` is for the evaluator to judge.** Its reason is that
  the seventh field a row of seven fields leaves behind is read only by
  `std.fmt.parseInt(u64, extent, 10)`, which refuses a tab, so both forms refuse the same row with
  `error.BadIndexList`.
- **Test-helper lines are outside the tool.** The pass prints `179 of the lines are in
  /// Test helper functions, which are never mutated (src/cli/forward_test.zig 98,
  src/model/reference.zig 81): only a hand plant tests them`. The one hand plant I ran is the :570
  check above; the other helpers' statements (the fixture writers, `write_node_lists`,
  `digest_list`, `fixture_bytes`, `dot_refuses`) are pinned only by the asserts inside them and by
  the tests that call them, not by a planted mutant.
- **15 mutants did not compile** (10 in the offset-0 slice, 5 in the offset-61 slice) and count for
  nothing, as the pass says.
- **`zig build test` prints noise that is not a failure, and I checked instead of assuming.** Its
  output contains panic backtraces from forked children of `dot_refuses` in
  `src/ops/vec_dot_float.zig` (the harness forks so a refusing dot does not take the binary down),
  a fuzz test's own report (`expected 1, found 2`, slices `'a'` / `'b'`) printed by
  `gguf.fuzz.test.fuzz the GGUF writer through the parser`, and a `failed command: …/test
  --cache-dir=… --listen=-` line. The tree's test binary, 606 tests with all three of
  this round's cases, reports `All 606 tests passed.` and `6 fuzz tests found.` when run directly,
  and `zig build test` exits 0. The same binary, before this round's third test, was re-run six
  times directly, each `exit=0`
  (`$TMPDIR/cli1.log` … `cli6.log`).
- **Round 1's stopped-attempt diff is carried in HEAD**, so the task diff (`555/3` in
  `src/cli/forward.zig`, `793/13` in `src/model/reference.zig`) is larger than either round's own
  edit; this round touched only the two files in §Files changed.
- **`allocation_sites 21` (previous 16) and `doc_lines_deleted -` are `track` rows, not gates.**
  `run.sh` reported `doc_lines_deleted -` (no value) against previous 16 this time; every `yes` gate
  passed.
