# T-105 round 3 — implementer

## Summary

Round 3 is feedback item 1 and nothing else: the logits capture fixture stops sharing its file name
with the constant the product reads, so that constant becomes an input the suite can see.

`src/cli/forward_test.zig`, `walk_logits_capture` — the stage file and its digest-list row are now
written under the literal `"result_output.bin"` (the name the capture really records) instead of
`model_reference.logits_name`; the fixture's other names (`model_reference.residual_first_name`,
`model_reference.token_list_name`) are untouched, as the item says. `git diff --numstat` for this
round:

```text
2	2	src/cli/forward_test.zig
```

The name is the capture's own, re-measured in this session:

```text
$ grep -n result_output ~/.local/share/factory/reference/m3/SHA256SUMS
302:59d99ec755c31cec2c496401ebf5b194e1a4e608d502a581ba4fb29e405d87f2  ./result_output.bin
$ stat -c '%s' ~/.local/share/factory/reference/m3/result_output.bin
993280
$ grep -c result_output ~/.local/share/factory/reference/m3/nodes/index.tsv
0
```

The helper's doc comment at `src/cli/forward_test.zig:3015` already said "`expected_row` is written
as `result_output.bin`"; the code now does say that, and the comment is unchanged.

**The plant, re-run on this tree.** Copy of `src tests build.zig build.zig.zon` at
`$TMPDIR/t105r3` with its own `ZIG_LOCAL_CACHE_DIR`; one `sed` renames the constant's value at
`src/model/reference.zig:26` to `"logits_other.bin"`, fixture untouched. `zig build test` exits 1
with exactly four failures, the four tests that read that fixture:

```text
error: 'cli.forward_test.test.a capture that recorded the head's row measures it, and a match is the top ids alike' failed:
error: 'cli.forward_test.test.the same walk, with the capture's largest logit at the other end of the row, says differ' terminated with signal ABRT with stderr:
error: 'cli.forward_test.test.the same logits line as one JSON record, with the verdict under its own key' terminated with signal ABRT with stderr:
error: 'cli.forward_test.test.the JSON record of a head whose top id is not the capture's' terminated with signal ABRT with stderr:
```

and the first one's diff is the pinned logits line against the missing-checkpoint text:

```text
First difference occurs on line 8:
expected:
logits max_abs 8e0 rel_l2 1e0 kl 1.0418098099382345e0 top1 0 reference_top1 0 match
        ^ ('\x61')
found:
logits missing
        ^ ('\x69')
```

**The hole the item describes, re-measured closed and open.** In the same plant copy, with only
those two fixture sites put back on `model_reference.logits_name` (the constant still renamed),
`zig build test` answers `Build Summary: 31/31 steps succeeded` with exit 0 and `grep -c "^error: "`
of the log answers `0`. That is the round-2 behaviour; with this round's two lines it is the four
failures above.

No assertion was added or removed, so `assert_density` is unchanged at `2.0016835016835017` (the row
in the table below, this round's run). The product is untouched: `git diff --numstat 794e57917fee`
shows the same nine product/fixture files as round 2 and the same numbers except
`src/cli/forward_test.zig` (2 lines rewritten in place, `460` added either way).

The real-model logits line still prints, from this round's `run.sh` advisory section:

```text
logits max_abs 7.698652029037476 rel_l2 0.6459219603396198
routes: 48, matching the capture in order: 3
```

## Files changed

This round, `git diff --numstat HEAD`:

```text
2	2	src/cli/forward_test.zig
```

The task as a whole, `git diff --numstat 794e57917fee9192c3aac20743eaa33ee2f092d0 -- src tests bench
build.zig build.zig.zon`:

```text
270	10	src/cli/forward.zig
460	0	src/cli/forward_test.zig
57	3	src/cli/report.zig
50	11	src/cli/run.zig
1	0	src/model.zig
512	0	src/model/output_head.zig
5	0	src/model/reference.zig
126	0	src/ops/compare.zig
1	0	tests/equivalent_mutants.jsonl
```

Nothing outside `src/` changed this round, and `tests/equivalent_mutants.jsonl` still holds only
round 1's single claim (`src/cli/forward.zig:259`), unedited.

## Deviations from the plan

1. plan.md:130-132 (step 4) dictates "`app forward --check <m3> --json` and `app forward --json`,
   each timed with `/usr/bin/time -v` for wall time and peak memory, once cold and once warm."
   `/usr/bin/time` is not installed here (`ls: cannot access '/usr/bin/time': No such file or
   directory`), so rounds 1-2 timed with `date +%s.%N` and a `VmHWM` poller and evicted the shards
   with `posix_fadvise(POSIX_FADV_DONTNEED)`. The measured cold/warm table is in
   `round-2/implementer.md`; this round changed no product line, so it did not re-measure it.
2. plan.md:39 states "**The logits tolerance is the humans' to fix, and this plan proposes one.**";
   no number appears anywhere in the plan (`grep -n tolerance plan.md` → lines 39, 40, 133, 305).
   Nothing to carry; the report record is the measured line, and the bound stays the humans'.
   (Round 2's report cited this sentence at `plan.md:40`; the sentence is at 39 — corrected here.)
3. plan.md:96-97 is `pub const logits_name: []const u8 = "result_output.bin";` "— the name in the
   capture's own `index.tsv` row, `f32` `248320`." The `nodes/index.tsv` part is false:
   `grep -c result_output` of that file answers `0` (above), and the name is in the capture's
   top-level `SHA256SUMS` at row 302. The constant is right; the round-2 comment says what the read
   walks, and this round's fixture literal is the same name.
4. Round 1's deviations 2 and 4 (the `top_tokens` signature rewritten during the build, the
   capture's `tokens.txt` for the plan's `tokens.tsv`) still stand as written in
   `round-1/implementer.md` and restated in `round-2/implementer.md`; this round did not touch that
   code and did not re-measure them.

## Feedback addressed

1. **`src/model/reference.zig:26` — the one capture-file name no test pinned.** Done as the item
   prescribes: at `src/cli/forward_test.zig:3037` and `:3045` the logits stage file and its
   digest-list row are written under the literal `"result_output.bin"`, the other fixture names are
   left on their constants, and the plant is re-run: renaming the constant's value to
   `"logits_other.bin"` now fails the four tests that read that fixture — the pinned logits lines of
   `a capture that recorded the head's row measures it, and a match is the top ids alike`,
   `the same walk, with the capture's largest logit at the other end of the row, says differ`,
   `the same logits line as one JSON record, with the verdict under its own key` and
   `the JSON record of a head whose top id is not the capture's` — with the product printing
   `logits missing` where each expects its `logits …` line. The same rename against the round-2
   fixture answers `31/31 steps succeeded`, exit 0: the hole was real and is closed. Every existing
   assertion is kept; none was added, so `assert_density` is the round-2 value
   (`2.0016835016835017`) in this round's table. The item's citation of the capture re-measures in
   this session (`SHA256SUMS` row 302, `stat -c '%s'` → `993280`, `index.tsv` `grep -c` → `0`), and
   the helper's `result_output.bin` doc comment is now true of the code.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, verbatim:

### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0016835016835017 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 808 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 28 | track - | 21 | no | pass |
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
| forward-check-layer0 | forward_rel_l2_layer0 | 7.8104485826178E-8 | track - | 7.955551070242233E-8 | no | pass |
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
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 843 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 8 | no | pass |
| mutants-planted | mutants_planted | - | track - | 94 | no | pass |
| mutants-generated | mutants_generated | - | track - | 102 | no | pass |
| size | loc | 44588 | track - | 43130 | no | pass |

The run exited 0 in 227 s after the only edit (`time (timeout 840 /home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness" ...)` → `real 3m46.803s`, `RUN EXIT: 0`). `zig fmt src build.zig` needed no change
(exit 0, no files listed). `zig build && zig build test --summary all` answers

```text
Build Summary: 31/31 steps succeeded
```

with exit 0; zig served the last two test invocations from its build cache (`real 0m0.050s`), so the
evidence that this file's tests really run is the plant copy above, which was compiled cold and ran
them, and the `tests`/`test_ok` rows of the run above. The three mutation rows print `-` because that
`run.sh` had no `FITNESS_MUTATION_BASE`; the pass below is the one that ran them.

### Mutation

Four slices of the prompt's command, each to the `MUTANTS_OFFSET=` the previous one named, so every
mutant of the diff since `794e57917fee` ran. Verbatim footers:

```text
### Mutation: 29 of 30 mutants killed (lines changed since `794e57917fee`)

4 did not compile and count for nothing; 616 s. 113 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 93, `src/model/output_head.zig` 20): only a hand plant tests them. Only the first 34 of 121 ran. Run the same command with `MUTANTS_OFFSET=34` for the rest.

No mutant survived.
```

```text
### Mutation: 28 of 28 mutants killed (lines changed since `794e57917fee`)

7 did not compile and count for nothing; 619 s. ... Only mutants 35 to 69 of 121 ran. Run the same command with `MUTANTS_OFFSET=69` for the rest.

No mutant survived.
```

```text
### Mutation: 26 of 26 mutants killed (lines changed since `794e57917fee`)

7 did not compile and count for nothing; 620 s. ... Only mutants 70 to 102 of 121 ran. Run the same command with `MUTANTS_OFFSET=102` for the rest.

No mutant survived.
```

```text
### Mutation: 16 of 16 mutants killed (lines changed since `794e57917fee`)

3 did not compile and count for nothing; 374 s. ... Only mutants 103 to 121 of 121 ran.

No mutant survived.
```

121 mutants over the whole task diff: 99 killed, 21 did not compile, 0 survived, and 1 claimed
equivalent — the first slice printed it under "Claimed equivalent (the evaluator judges each
reason)", for `src/cli/forward.zig:259` `statement-delete` of `errdefer gpa.free(scratch);`, whose
round-1 claim line in `tests/equivalent_mutants.jsonl` this round left unedited (its reasoning is
about code this round did not touch, and the evaluator accepted it in round 2).

## Concerns

- This round's two lines sit in a `/// Test helper` body, which the mutation tool names in its own
  footer as never mutated (113 such lines, `src/cli/forward_test.zig` 93 of them). Their pin is the
  hand plant re-run above, not the table: a green `no-surviving-mutants` row says nothing about them.
- The four logits tests are now the only thing in the tree that pins `model_reference.logits_name`'s
  value; the other capture fixtures keep the constant, as the item asks. A rename of the constant is
  caught by those four tests and by the `logits_checkpoint` `null` path they show printing
  `logits missing` (the plant's `found:` text above), not by any gate: `fitness/run.sh`'s M3 pass
  tracks only `forward_ok`, `forward_layers`, `forward_rel_l2_layer0` and `forward_routes_matched`.
- The round-2 note about `src/cli/report.zig:210` `assert(numbers.diff.max_abs >= 0)` — dead because
  `src/ops/compare.zig` takes `@abs` before the running worst — was left alone: it is recorded as a
  gate note, not a finding, and `assert_density 2.0016835016835017` against a `>= 2` floor leaves no
  room for a test-only edit that also changes the assert count. This round added and removed no
  assert.
- Cold/warm wall time and peak memory remain round 2's numbers (no product line moved in round 3);
  the logits tolerance is still unset and nothing in the tree judges that line.
