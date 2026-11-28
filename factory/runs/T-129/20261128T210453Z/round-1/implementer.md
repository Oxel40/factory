# T-129 round 1 — implementer

## Summary

The plan's three appendices were already applied and committed by the orchestrator
(`f4448ec T-129: the plan's code, applied by the orchestrator`), so the sweep itself was in the
tree when I started: `ops_test.zig`, `conv1d_test.zig` and `gdn_step_test.zig` carry the
after-files of Appendices A–C. I checked that tree against every §7 acceptance check, and
corrected four comment claims the fences had carried over from the base and that are false. No
code changed: with comments stripped all three files are byte-identical to the task base
(`5e0ef74`), which also proves every string literal — every README needle — is unchanged.

Measured state at report time:

```
--- 1 citations (acceptance 1)
ops_test 0
conv1d_test 0
gdn_step_test 0
--- 2 comment-only lines, base -> after (acceptance 2)
ops_test 165 -> 65
conv1d_test 82 -> 38
gdn_step_test 126 -> 76
sums: base 373 after 179
--- 3 code identical (acceptance 3)
ops_test CODE IDENTICAL
conv1d_test CODE IDENTICAL
gdn_step_test CODE IDENTICAL
```

Acceptance 4: every gate passes, `comment_ratio` 0.336 → 0.330 and `line_citations` 122 → 117
(pastes under `## Fitness`).

Every function name the three files now cite in a doc comment exists in Strata. `grep -rlw` over
`/home/erik/Documents/gits/Strata` (`*.c *.cpp *.h *.hpp`):

```
ggml_ssm_conv                            .../strata-llama/src/models/qwen4exp.cpp ...
ggml_compute_forward_ssm_conv_f32        .../llama.cpp/ggml/src/ggml-cpu/ops.cpp ...
ggml_compute_forward_sum_rows_f32        .../llama.cpp/ggml/src/ggml-cpu/ops.cpp ...
ggml_fp32_to_fp16_row                    .../strata-llama/ggml/src/ggml.c ...
build_delta_net_autoregressive           .../strata-llama/src/models/delta-net-base.cpp ...
ggml_graph_plan                          .../strata-llama/ggml/src/ggml-cpu/ggml-cpu.c ...
```

`fitness/symbols.sh . /home/erik/Documents/gits/Strata` lists one bad name in the whole tree and
none in these files — the base's single one, outside this task:

```
symbols 885 bad 1
src/cli/inspect.zig:134	dual_hidden_size
=== names in the three files:
(none listed above means clean)
```

`ggml_scratch_save` and `ggml_scratch_load`, which the base conv1d doc comment named and which
exist nowhere (`grep -rn 'ggml_scratch' tests/golden/*.zig src/` now prints nothing in the tree
and finds no file in Strata), are gone with the sentences that held them.

## Files changed

`git diff --numstat 5e0ef74 -- tests/golden` (added, deleted, path):

```
17	61	tests/golden/conv1d_test.zig
29	79	tests/golden/gdn_step_test.zig
64	164	tests/golden/ops_test.zig
```

Nothing else. `git status --short`:

```
 M tests/golden/conv1d_test.zig
 M tests/golden/gdn_step_test.zig
 M tests/golden/ops_test.zig
```

My own edits since the plan's code was applied, `git diff --numstat HEAD -- tests/golden`:

```
1	3	tests/golden/conv1d_test.zig
1	1	tests/golden/gdn_step_test.zig
2	2	tests/golden/ops_test.zig
```

## Deviations from the plan

Four comment edits, all inside the §3 file list, all comment-only (each is listed with the
command that shows the base sentence false):

1. `tests/golden/ops_test.zig:11` — "The byte budget and the generated README's own count of the
   set are read from that table" → "The byte total and …". `op_file_bytes_max`, the budget, is
   defined on `ops_test.zig:36` of this file, not read from `ops_table.zig`; what the table holds
   is `total_bytes` (`ops_test.zig:132` `fits_budget(ops_table.total_bytes)`) and
   `total_sentence` (`:134`).
2. `tests/golden/ops_test.zig:461` — "the nine programs' ten stdouts" → "the ten programs' eleven
   stdouts". `tests/golden/gen/run.sh` builds the ops README from `ops_gen=( rms_norm matvec
   swiglu mrope router conv1d gdn_step dense_attn hc_mix ple_rows )` (run.sh:124, ten names) and
   appends a program stdout at run.sh:272 (a loop over `rms_norm matvec swiglu`), run.sh:275
   (`matvec --accuracy`) and run.sh:278 (a loop over `mrope router conv1d gdn_step dense_attn
   hc_mix ple_rows`): 3 + 1 + 7 = eleven stdouts.
3. `tests/golden/conv1d_test.zig` header — deleted "Four of its tests hand the same two cases to
   `src/ops/conv1d.zig` and compare its 128 outputs and the state it leaves with that record." Of
   the four tests that call it (`grep -n 'ops.conv1d(' tests/golden/conv1d_test.zig` → 362, 386,
   427, 452), the one at 411 ("a state read one column late answers nothing the record holds")
   reads case 1 only, not two cases, and only the one at 373 ("the state the op leaves …")
   compares the state the op leaves; 352 and 435 compare `made` against the output section and
   assert no slot agrees. Both clauses were false, so the sentence was deleted rather than
   reworded, as the task asks.
4. `tests/golden/gdn_step_test.zig:21` — dropped the trailing `// the three the shared harness
   holds` from `const ulp_difference = compare.ulp_difference;`. No three is on show there: the
   file imports `compare` and two of its names, and the comment carried no fact a reader could
   check.

Plan statements the tree disagrees with — recorded, not acted on, because none changes the code:

- plan §3 gives `conv1d_test.zig` as 645 lines; it is 643 after deviation 3 (its fence is 645).
- plan §4.3: "It keeps its measured worst (11 ulps in case 1's state section, 8 in case 0)". The
  file's own record is `const measured_ulp = [_]u32{ 8, 4_096 };` with
  `const measured_index = [_]u32{ 202, 80_049 };` (`gdn_step_test.zig:348-349`) and
  `gdn_ulp_max: u32 = 4_096` (`:60`): case 0's worst is 8 ulps at element 202, case 1's is 4 096
  at 80 049. The kept doc comment ("It is the worst the two cases measure, reached by case 1 in
  its state section") is true; the plan's "11" is not.
- plan §4.2 counts "the four copies of `// 4 097, one past the bound`"; the base holds five, in
  two wordings (`git grep -n '4 097, one past' 5e0ef74 -- tests/golden/ops_test.zig` → lines 312,
  319, 326, 369, 404). The after-file keeps one of each wording, at :250 and :255, in the two
  tests §7 items 8 and 9 name.
- plan §7.4's needles "`rms_norm.bin:27-32`, `q4_0.bin:54`, `q4_K_65536.bin:11500-11505` kept in
  `ops_table.zig`'s and this file's literals", and §7 item 4's `ops/conv1d.bin:26`, `:21`, exist
  nowhere: `git grep -n 'bin:[0-9]' 5e0ef74 -- tests/golden` prints no line at all, in any file,
  at the base or now. What the three files do hold in literals is what §7.4 also names —
  `"qwen4exp.cpp:822"`, `"ggml_v_expf` (ggml-cpu/vec.h:1278-1306)"`,
  `"ggml/src/ggml.c:5666"`, `"src/models/delta-net-base.cpp:289-371"`, and the six conv1d README
  needles — and all are unchanged, as the code-identity check shows.

## Feedback addressed

Not applicable: round 1.

## Fitness

`zig build` exit 0; `zig build test` exit 0;
`zig fmt --check tests/golden/ops_test.zig tests/golden/conv1d_test.zig tests/golden/gdn_step_test.zig`
exit 0 and `zig fmt --check src build.zig build.zig.zon` exit 0; `awk 'length > 100 …'` over the
three files prints nothing. `zig build test` prints, among its logs, the golden harness's own
diagnostics and `failed command: …` lines; that is the base's behaviour too — the binaries are
built from code identical to the base's — and the run's exit status is 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit3"` prints:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 117 | no_increase - | 122 | yes | pass |
| comment-ratio | comment_ratio | 0.330 | <= 0.34 | 0.336 | yes | pass |
```

Mutation pass, run against the task base as the prompt gives it:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 600 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" 5e0ef7480752ec00e6981a1f5d7d910a5fadf800
### Mutation: not applicable (no src/ or tests/ line changed since `5e0ef7480752` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
mutate exit 0
```

It plants nothing, because every changed line is a comment: there is no survivor to kill and no
equivalent mutant to claim, so `tests/equivalent_mutants.jsonl` is untouched.

## Concerns

- `line_citations` is still 117 tree-wide. With string literals blanked, the remaining `path:N`
  citations in comments sit in the other golden test files — 7 in `dense_attn_test.zig`, 5 in
  `ple_rows_test.zig`, 3 in `mrope_test.zig`, 2 in `hc_mix_test.zig` — plus the `src/` ones.
  Those files are outside T-129's list; the next task in this area has them.
- The three files now hold 9 `path:N` occurrences between them (3 each), all inside the README
  needle literals that pin the generated `tests/golden/ops/README.md`. A later change to a
  generator's printed source citation must change those literals in the same task, and no gate
  says so — `citations_bad` is 0 and `line_citations` only checks the count.
- `comment_ratio` passed at 0.330 against a 0.34 ceiling with 0.010 to spare. Another comment
  sweep in `src/` has room, but less than the table suggests if it adds tests.
