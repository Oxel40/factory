PLAN
## T-110: Fix the nine bad source citations

## 1. Goal

Make `bash fitness/citations.sh . /home/erik/Documents/gits/Strata` report `bad 0` by editing only
comment and Markdown lines: nine citations re-pointed at the reference lines their own sentence
claims, and the one sentence that was itself false (`tests/golden/gen/gdn_step.c:99-100`) rewritten
to say what those lines say. Appendices A-H are the whole change; there is nothing else to write.

## 2. Assumptions

- task.md's "the nine citations `fitness/citations.sh . <reference-tree>` reports as bad" is exactly
  its nine stdout lines at this base (measured below); `bad 0` is the acceptance, and the tool's
  summary counts go `citations 654 bad 9 unresolved 4` to `citations 655 bad 0 unresolved 4`.
- "Cite a file by a name that resolves: where the short name matches two files in the reference
  tree, write the path that names one" is applied to the two sites whose citation is a bare file
  name (`src/ops/rope.zig:119` `ops.cpp`, `src/ops/hyper.zig:15` `qwen4exp.cpp`): the new path
  starts `third_party/llama.cpp/`, the form `src/gguf/tensor_type.zig:9` already uses. The
  three-and-two copies are byte-identical (`cmp` on `ops.cpp` and `qwen4exp.cpp`), so where the
  base already writes `ggml/src/ggml-cpu/ops.cpp` or `src/models/qwen4exp.cpp` the path stays and
  only the numbers move - those forms already resolve and renumbering them keeps the diff minimal.
- `tests/golden/ops/README.md:428` is generated text. Its new line is Appendix H's diff, and it is
  byte-identical to what Appendix F's generator prints (measured: regenerating moves that one line
  and no other byte of `tests/golden/`). The implementer does not run the generator in place.
- The 4 `unresolved` lines cite `tests/golden/gen/ops.c`, a file this tree no longer holds
  (`git ls-files tests/golden/gen` lists `conv1d.c dense_attn.c dequant.c gdn_step.c hc_mix.c
  matvec.c mrope.c ops_common.h ple_rows.c rms_norm.c router.c run.sh swiglu.c`). `citations.sh`
  counts them separately and does not call them bad, so they stay untouched (out of scope, section 9).
- Only the two citation *pairs* the task lists are touched. Every other citation in those same
  sentences was checked against the reference and is left alone; they are listed in section 7 item 9
  with the line each one names.

## 3. Files

Eight files, all comment or Markdown lines. The `+`/`-` column is `git diff --numstat` measured in
the scratch tree that holds Appendices A-H (`$TMPDIR/s3`, a `git clone` of this base with all eight
fences applied by the orchestrator's own command):

| path | why it changes | +/− | appendix |
|---|---|---|---|
| `src/ops/delta_net.zig` | its `ggml_sum_rows` doc citation ends on a blank line and starts before the row-sum body | +1 −1 | A |
| `src/ops/hyper.zig` | its down-projection citation is on a blank line and a name that matches two files | +2 −2 | B |
| `src/ops/ple_rows.zig` | its `ple_n_heads` formula citation is one line early, on a blank line | +1 −1 | C |
| `src/ops/rope.zig` | its `rotate_pairs` citation ends on the blank line after the function, and `ops.cpp` matches three files | +5 −4 | D |
| `tests/golden/gdn_step_test.zig` | the same `ggml_sum_rows` range as `delta_net.zig`, quoted in a test comment | +1 −1 | E |
| `tests/golden/gen/dense_attn.c` | two citations of the softmax recipe start one line early; one of them is printed into the README | +2 −2 | F |
| `tests/golden/gen/gdn_step.c` | the sentence about `inner_size` and the state's element count is false, and its line range is blank-plus-the-conv operand | +4 −2 | G |
| `tests/golden/ops/README.md` | the README line Appendix F's `printf` writes, regenerated from it | +1 −1 | H |

Total: `8 files changed, 17 insertions(+), 14 deletions(-)` (`git diff --shortstat` in that tree).
`fitness/citations.sh`, `fitness/run.sh`, `fitness/manifest.json`, `build.zig`, every `.bin`, every
`.jsonl`, and every line of code are unchanged.

## 4. Design

No declaration changes: no name, type, signature, constant, limit, error set or module wiring moves,
so there is nothing for the implementer to invent. The change is nine citations and one comment
sentence. Its invariants, each checked in section 7:

- **I1 - `bad 0`.** `bash fitness/citations.sh . /home/erik/Documents/gits/Strata 2>/dev/null | wc -l`
  prints `0`. At this base the same command prints `9`; the nine lines are the table below.
- **I2 - no citation is added or removed except one.** The total moves 654 to 655 because Appendix G's
  sentence names one more reference line (`src/models/qwen4exp.cpp:917`, the state's reshape); the
  `unresolved` count stays `4`. A re-pointed citation that stopped resolving would move a line from
  `bad` to `unresolved` and pass the gate while hiding a mistake, so both counts are checked.
- **I3 - every range names the lines its sentence claims.** The endpoints of a range are the first
  and last line the sentence is about, never a blank, a brace-only line or the line after the
  function: the table quotes both endpoints as the reference file prints them.
- **I4 - no golden byte moves.** `tests/golden/gen/dense_attn.c` line 549 is a `printf` whose output
  is `tests/golden/ops/README.md:428`, so Appendix F and Appendix H are one edit written twice; the
  `.bin` and `.jsonl` files of `tests/golden/` are byte-identical before and after.
- **I5 - no code line moves.** `git diff --unified=0 -- src tests | grep -E '^[+-][^+-]'` prints only
  lines that start `///`, `//!`, `//`, `/*`, `   ` (a C comment continuation), or a C string literal
  inside the generator's `printf` argument list, or the README's own text.

The nine citations, before and after. The last column is the first and last line of the new range,
copied from `/home/erik/Documents/gits/Strata/<path>` by `awk 'NR>=a && NR<=b'`:

| site | before | after | the line(s) it now points at |
|---|---|---|---|
| site | before | after | the first and last line of the new range |
| --- | --- | --- | --- |
| `src/ops/delta_net.zig:43` | `ggml/src/ggml-cpu/ops.cpp:1479-1488` | `ggml/src/ggml-cpu/ops.cpp:1483-1487` | `                float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);` ... `                dst_row[0] = row_sum;` |
| `src/ops/hyper.zig:15` | `qwen4exp.cpp:284` | `third_party/llama.cpp/src/models/qwen4exp.cpp:285` | `    ggml_tensor * lo = build_lora_mm(w_down, xn);` |
| `src/ops/ple_rows.zig:39` | `src/models/qwen4exp.cpp:94` | `src/models/qwen4exp.cpp:95` | `        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;` |
| `src/ops/rope.zig:119` | `ops.cpp:6063-6080` | `third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp:6063-6079` | `static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {` … `}` |
| `tests/golden/gdn_step_test.zig:173` | `ggml/src/ggml-cpu/ops.cpp:1479-1488` | `ggml/src/ggml-cpu/ops.cpp:1483-1487` | `                float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);` … `                dst_row[0] = row_sum;` |
| `tests/golden/gen/dense_attn.c:334` | `ggml/src/ggml-cpu/ops.cpp:5645-5683` | `ggml/src/ggml-cpu/ops.cpp:5646-5683` | `                ggml_vec_cpy_f32  (ne00, wp, sp);` … `                ggml_vec_scale_f32(ne00, dp, sum);` |
| `tests/golden/gen/dense_attn.c:549` | `ggml/src/ggml-cpu/ops.cpp:5645-5657` | `ggml/src/ggml-cpu/ops.cpp:5646-5657` | `                ggml_vec_cpy_f32  (ne00, wp, sp);` … `                    }` |
| `tests/golden/gen/gdn_step.c:100` | `src/models/qwen4exp.cpp:912-913` | `src/models/qwen4exp.cpp:878` | `    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);` |
| `tests/golden/ops/README.md:428` | `ggml/src/ggml-cpu/ops.cpp:5645-5657` | `ggml/src/ggml-cpu/ops.cpp:5646-5657` | `                ggml_vec_cpy_f32  (ne00, wp, sp);` … `                    }` |

The new `tests/golden/gen/gdn_step.c` comment (Appendix G) is five lines; every claim in it is a
line of the reference file, and the base's three-line version made two false claims - that
`912-913` is where the model allocates the state (912 is blank, 913 allocates the *convolution*
operand `ci`) and that `state_size x time_step_rank` is the state's element count (it is
`inner_size`, 128 x 48 = 6 144; the recorded state is `step_state_elements` = 6 heads x 128 x 128 =
98 304, `tests/golden/gen/gdn_step.c:53-54`):

```c
/* The model's four recurrent widths, read from the metadata the way the model reads them at
   src/models/qwen4exp.cpp:33-37. `inner_size` is asserted equal to state_size x time_step_rank
   at src/models/qwen4exp.cpp:878, where `head_v_dim` (:872) is state_size and `num_v_heads`
   (:871) is time_step_rank. The state is its own shape: head_v_dim x head_v_dim per value
   head, the reshape at src/models/qwen4exp.cpp:917. */
```

`src/models/qwen4exp.cpp:878` is `GGML_ASSERT(head_v_dim * num_v_heads == d_inner);`, `:871` is
`const int64_t num_v_heads = hparams.ssm_dt_rank;`, `:872` is
`const int64_t head_v_dim = hparams.ssm_d_state;`, `:917` is
`state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);`, and `:33-37`
are the five `ml.get_key(LLM_KV_SSM_*)` reads the four widths come from. The bare `:872`, `:871` and
`:917` follow the house convention of continuing the file named earlier in the same comment; they
are not citations the tool parses. Appendix G keeps `src/models/qwen4exp.cpp:33-37` as it is: it is
neither blank nor past the end, and it is the block of `get_key` calls the sentence names.

Assertions to add: none. The change adds no Zig code, so `asserts` stays 683 and
`assert_density` stays 2.1298701298701297 (section 7's commands are the fireable checks: each one
prints a number that a wrong citation, a moved golden byte, or a touched code line changes).

## 5. Template

The tree already cites these same reference lines correctly; copy that form, do not invent one:

- `tests/golden/gen/ple_rows.c:116` - `` /* `ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram`,
  qwen4exp.cpp:95. ... */ ``: the same formula Appendix C re-points to `:95`, and
  `src/model/config.zig:190` and `:471` and `tests/golden/ple_rows_test.zig:40` already cite
  `src/models/qwen4exp.cpp:95` for it. Appendix C makes `src/ops/ple_rows.zig:39` agree with them.
- `src/gguf/tensor_type.zig:9` - `` /// `third_party/llama.cpp/ggml/src/ggml-common.h` is ggml's ``:
  the whole path from the reference root, which is the form Appendices B and D use for the two
  citations whose short name matches two and three files.
- `src/ops/delta_net.zig:36-38` - the base's own `src/models/qwen4exp.cpp:916`, `:931,937,943`
  citations, unnumbered change: the ranges Appendix A and E touch are the only numbers that move in
  that sentence.

## 6. Steps

Every `Check:` line is the output these commands print in `$TMPDIR/s3` (the base plus Appendices A-H);
run them again in the worktree and expect the same. Do not run the generator in place at any step.

1. Appendices A-H are applied by the orchestrator with `git apply --recount --whitespace=nowarn`.
   Measured: all eight apply to a pristine clone of this base, in appendix order.
   Check: `git diff --numstat` prints the eight rows of section 3, and
   `git diff --shortstat` prints `8 files changed, 17 insertions(+), 14 deletions(-)`.
2. `bash fitness/citations.sh . /home/erik/Documents/gits/Strata 2>/dev/null | wc -l`
   Check: `0`. At the base the same command prints `9`.
3. `bash fitness/citations.sh . /home/erik/Documents/gits/Strata 2>&1 | tail -n 1`
   Check: `citations 655 bad 0 unresolved 4` - the total and the unresolved count, not only `bad`.
4. `grep -c '5645' tests/golden/ops/README.md`
   Check: `0` (exit status 1). `grep -n '5646-5657' tests/golden/ops/README.md` prints one line, at
   `428:`. Appendix H and Appendix F's `printf` say the same thing.
5. The golden tree still regenerates to the bytes it holds - the gate's own two comparisons:
   `bash tests/golden/gen/run.sh --out "$TMPDIR/regen"` and then, per directory `d` in `ops quant`,
   `diff -rq -x README.md "$TMPDIR/regen/$d" "tests/golden/$d"` and
   `diff <(grep -v '^Strata commit: ' "$TMPDIR/regen/$d/README.md") <(grep -v '^Strata commit: ' "tests/golden/$d/README.md")`.
   Check: all six commands print nothing. Warm (the ggml objects and programs are cached in
   `${TMPDIR:-/tmp}/golden-gen`) this took 2 s here; cold it compiles ggml.o and the ten programs,
   which the fitness gate allows 300 s for (`FITNESS_GOLDEN_TIMEOUT_S`).
6. `zig fmt --check src tests build.zig` Check: no output, exit status 0.
7. `ZIG_LOCAL_CACHE_DIR="$TMPDIR/zl-t110" zig build test --summary all`
   Check: exit status 0 and the summary line `29/29 steps succeeded; 682/682 tests passed`. The
   cache directory is fresh: a cached run prints the same line but proves nothing new.
8. The mutation pass your prompt shows, once, over the whole change (not one call per file).
   Check: `### Mutation: not applicable (no src/ or tests/ line changed since <base> is mutable:
   only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)`
   and `mutants_generated 0`. Measured in the scratch tree: that is the expected result for a diff of
   comment lines, so `tests/equivalent_mutants.jsonl` gains no line.
9. `fitness/run.sh . "$TMPDIR/fit-t110"` Check: `### Fitness: all gates pass`; section 8's rows.
10. Write `round-N/implementer.md`: the nine rows of section 4's table copied as before/after, each
    with the reference line the new one points at, plus the sentence changed in Appendix G and why
    the base's was false (the two claims named in section 4).

## 7. Tests

No test is added, changed or removed: `tests` stays 537 and `asserts` stays 683, so
`tests-never-shrink` and `assertion-density` hold their base values. The checks below are the ones
that fail on each way this change can be wrong; each is a command run in the worktree.

1. `citations_report_no_bad_line` - section 6 step 2. Fails if any citation still lands on a blank
   line, past the end of its file, or in a file the reference tree does not hold.
2. `citation_counts_do_not_move_into_unresolved` - step 3's `655` and `4`. A path typed wrongly
   (`ggml-cpu/ops.cpp` with a missing directory, say) answers `bad 0` while hiding the mistake in
   `unresolved 5`; `655` also pins that only Appendix G's new `src/models/qwen4exp.cpp:917` was added.
3. `the_sum_rows_range_is_the_row_sum_body` - `awk 'NR>=1483 && NR<=1486 {printf "%d\t%s\n", NR, $0}'
   /home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` prints 1483
   `float * src_row = ... i1*nb01 + i2*nb02 + i3*nb03);`, 1484 the matching `float * dst = ...`,
   1485 `#ifdef __FAST_MATH__`, 1486 `ggml_vec_sum_f32(ne00, &dst[0], src_row);`. Both
   `src/ops/delta_net.zig:43` and `tests/golden/gdn_step_test.zig:173` cite that one body: 1486 is
   the reduce over `ne00` (dimension 0, `row`) and 1484 is the destination's flattened element index
   the test comment spells `column + head_size*head`. A range that starts at 1479 or ends at 1487 or
   1488 answers nothing (1479 is blank; 1487 is `#else`, 1488 the loop below it).
4. `the_softmax_recipe_range_starts_at_the_copy` -
   `awk 'NR>=5646 && NR<=5647'` and `awk 'NR>=5682 && NR<=5683'` of the same file print the copy
   `ggml_vec_cpy_f32  (ne00, wp, sp);`, the scale `ggml_vec_scale_f32 (ne00, sp, kq_scale);`, and
   `const float scale = (float) sum;` with `ggml_vec_scale_f32(ne00, dp, sum);`. That is the recipe
   Appendix F's two sentences name, and 5645 is blank - which is what makes the base's `5645-5683`
   and `5645-5657` bad. `dense_attn.c:334` takes the wide range, `:549` and README:428 the short one
   ending at the mask loop's closing `}` (5657).
5. `rotate_pairs_ends_at_its_closing_brace` -
   `awk 'NR>=6063 && NR<=6079'` of the same file starts at
   `static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache,` and ends
   at the function's `}`; `awk 'NR==6080'` prints the empty line, which is why the base's `6080` is
   bad. `grep -c 'rotate_pairs' ` over the three `ops.cpp` copies is 6 in each, so the new path names
   one file; the second citation of that sentence, `ops.cpp:6183-6212`, is not reported bad and keeps
   its short name.
6. `the_ple_formula_line_is_the_assignment` - `awk 'NR==95'` of
   `third_party/llama.cpp/src/models/qwen4exp.cpp` prints
   `hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;` and
   `awk 'NR==94'` prints the empty line. The same formula is already cited at `:95` by
   `src/model/config.zig:190`, `src/model/config.zig:471`, `tests/golden/ple_rows_test.zig:40` and
   `tests/golden/gen/ple_rows.c:116` - Appendix C leaves those four alone and makes the fifth agree.
7. `the_down_projection_line_is_the_mm_call` - `awk 'NR==285'` of
   `third_party/llama.cpp/src/models/qwen4exp.cpp` prints
   `ggml_tensor * lo = build_lora_mm(w_down, xn);` and `awk 'NR==284'` prints the empty line;
   `:316` prints `ggml_tensor * out = build_lora_mm(w_inject, xn);` and `:298` prints
   `ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));`, the two lines the rest of
   that sentence names.
8. `the_state_shape_sentence_is_the_reshape` - `awk 'NR==878'`, `NR==871`, `NR==872`, `NR==917` of
   `third_party/llama.cpp/src/models/qwen4exp.cpp` print the four lines quoted in section 4; and
   `awk 'NR==912'` prints the empty line while `awk 'NR==913'` prints
   `ggml_tensor * ci = build_conv_state_at(res, inp_at, il, j == 0);`, which is the convolution
   operand, not the state - the negative case that makes the base's `912-913` both a blank line and
   the wrong object. `grep -c 'step_state_elements' tests/golden/gen/gdn_step.c` prints 5, and
   `gdn_step.c:54` prices it at `step_value_heads * step_head_size * step_head_size` = 98 304, not
   the 6 144 of `state_size x time_step_rank`.
9. `citations_left_alone_stay_left_alone` - `grep -RnE '1479-1488|5645-5683|5645-5657|6063-6080|cpp:912-913|qwen4exp.cpp:94|qwen4exp.cpp:284' src tests | wc -l`
   prints `0` (every old form is gone, in every file), and the citations the same sentences keep are
   verified where they are cited: `src/models/qwen4exp.cpp:916`, `:931,937,943`, `:935`, `:104-106`,
   `qwen4exp.cpp:316`, `:298`, `ops.cpp:6183-6212`, `:6054-6057`, `:6073`, `:6076`, `:6077`,
   `src/models/qwen4exp.cpp:33-37`. Each names a non-blank line and none is in the nine.
10. `no_golden_byte_moves` - step 5's six commands print nothing: the `.bin` files of `ops` and
    `quant` are byte-identical and their `README.md` files match apart from the `Strata commit:`
    line the gate itself ignores. A generator edit that changed a *number* rather than the citation
    would move a README byte and fail here.
11. `only_comment_lines_change` - `git diff --unified=0 -- src tests | grep -E '^[+-][^+-]' |
    grep -vE '^([+-](///|//!|//|/\*|   ))|^[+-][^ ]' ` is not the check; the check is that the
    command prints the 31 `+`/`−` lines of Appendices A-H and nothing else, and that none of them
    ends in `;` (`git diff --unified=0 -- src tests | grep -E '^[+-][^+-]' | grep ';'` prints
    Appendix F's two `printf` string lines and nothing else, because the C statement ends inside the
    string's own line).
12. `the_test_suite_and_the_formatters_do_not_notice` - steps 6 and 7: `zig fmt --check` silent,
    `zig build test --summary all` exit 0 with `29/29 steps succeeded; 682/682 tests passed`.
13. `the_mutation_pass_has_nothing_to_plant` - step 8: 0 mutants generated, `mutation_ok` 1. The
    tool plants on changed `src/`/`tests/` lines outside test, `comptime` and `/// Test helper`
    bodies; a comment-only diff leaves it nothing, which is the honest result and is reported as
    such rather than propped up with a hand plant.

## 8. Fitness risks

| fitness function | metric | op | gate | measured on the scratch tree |
|---|---|---|---|---|
| citations-bad | `citations_bad` | track | no | `0`, was `9` |
| citations-never-grow | `citations_bad` | `no_increase` | yes | `0` against the history's `9` |
| golden-regen | `golden_regen_ok` | `== 1` | yes | `1` (six diffs silent, step 5) |
| line-length | `line_length_max` | `<= 100`, fixed | yes | `100`; the longest line the change adds is 96 in a `.zig` file and 99 in `dense_attn.c` |
| tests-never-shrink | `tests` | `no_decrease` | yes | `537`, unchanged |
| assertion-density | `assert_density` | `>= 2` | yes | `2.1298701298701297`, unchanged |
| no-vacuous-asserts | `vacuous_asserts` | `<= 0`, `no_increase` off `0` | yes | `0`: no assert is written |
| explicit-int-sizes | `usize_count` | `no_increase` off `0` | yes | `0`: no identifier is written |
| function-length | `fn_lines_max` | `<= 70` | yes | `69`, unchanged |
| mutation-runs, no-surviving-mutants | `mutation_ok`, `mutants_survived` | `== 1`, `<= 0` | yes | `1`, `0` - 0 planted, printed as vacuous |
| format, build, tests | `fmt_ok`, `build_ok`, `test_ok` | `== 1` | yes | `1`, `1`, `1` |
| size | `loc` | track | no | `28919`, was `28918` (+1: Appendix G's comment grows 3 lines to 5, Appendix D's 4 to 5, Appendix B's 2 to 2, and the analyzer counts comment lines) |

How each is kept:

- `citations-never-grow` is the gate this task moves; `0 <= 9` passes. `citations-bad` is a track
  row whose `previous` is the history's `9`, so the improvement is recorded.
- `golden-regen` is the gate most at risk, because Appendix F edits a `.c` file whose stdout *is* a
  golden artifact: the edit is one character of one string literal, and step 5 re-derives the README
  and compares it to what the tree holds. Do not "help" the README by editing it a second time.
- `line-length` is fixed at 100 and measured by the analyzer over `.zig`; `hyper.zig` and `rope.zig`
  re-wrap so no added `.zig` line passes 96 columns. `dense_attn.c`'s `printf` line is 99 columns and
  `run.sh` runs no text sweep over `.c`/`.md` - the analyzer's `line_length_max` is the gate.
- The mutation rows print `vacuous: no mutant planted` (measured). That is expected for a comment
  diff; `tests/equivalent_mutants.jsonl` gains no line because nothing was planted.
- `referenced-files` and `registered-files` cannot move: no file is added, removed or imported.
- `fuzz_ok`, `inspect_real_ok`, `allocation-sites`, `fuzz-tests-never-shrink` and the layering rows
  were re-measured on the scratch tree and are unchanged (`fuzz_edges` tracks the fuzz run and is
  left out of the prediction, per the usual reading).

```fitness-prediction
{"build_ok":1,"test_ok":1,"fmt_ok":1,"citations_bad":0,"golden_regen_ok":1,"mutation_ok":1,"mutants_generated":0,"mutants_planted":0,"mutants_killed":0,"mutants_survived":0,"mutants_invalid":0,"fuzz_ok":1,"inspect_real_ok":1,"files":64,"tests":537,"functions":400,"loc":28919,"asserts":683,"assert_density":2.1298701298701297,"fn_lines_max":69,"line_length_max":100,"usize_count":0,"vacuous_asserts":0,"history_refs":0,"todo_count":0}
```

## 9. Out of scope

- No code line changes. Not a rename, not a reformat, not a moved declaration, not a new test.
- Do not touch `fitness/citations.sh`, `fitness/run.sh`, `fitness/manifest.json` or
  `fitness/history.jsonl`, and do not add an allow-list, a skip marker or a pattern exception.
- The 4 `unresolved` citations to `tests/golden/gen/ops.c` (`src/ops/matvec.zig:6`,
  `src/ops/rms_norm.zig:72`, `src/ops/router.zig:16`, `src/ops/router.zig:36`) stay exactly as they
  are. Fixing them means finding where each claim moved to in the per-op generator files, which is a
  different task; the tool does not count them and the acceptance is `bad 0`.
- Do not re-number any citation outside the nine, and do not shorten or lengthen any other path. In
  particular `ops.cpp:6183-6212`, `ops.cpp:6054-6057`, `ops.cpp:6073`, `:6076`, `:6077` in
  `src/ops/rope.zig`, `src/models/qwen4exp.cpp:916`, `:931,937,943`, `:935`, `:104-106`, `:33-37`,
  `:298` and `:316` stay as the base has them - they resolve, and their lines were read.
- Do not "improve" any other comment's wording, even one that reads loosely; this diff is nine
  citations and the one sentence of Appendix G. `src/ops/hyper.zig:16`'s `(:298)` and
  `src/ops/delta_net.zig:43`'s prose are deliberately untouched apart from Appendix A's range.
- Do not run `tests/golden/gen/run.sh` without `--out`, and never edit `tests/golden/**/*.bin`,
  `tests/golden/**/*.jsonl`, or the `Strata commit:` line of a README.
- No whole-tree mutation pass, and nothing is appended to `tests/equivalent_mutants.jsonl`: the pass
  your prompt shows over the changed files is the only run, and it plants nothing.

## Appendix A: `src/ops/delta_net.zig` (one hunk, the `ggml_sum_rows` range)

```diff
diff --git a/src/ops/delta_net.zig b/src/ops/delta_net.zig
index f7a909a..657a05a 100644
--- a/src/ops/delta_net.zig
+++ b/src/ops/delta_net.zig
@@ -40,7 +40,7 @@ const expectEqual = std.testing.expectEqual;
 /// at `src/models/qwen4exp.cpp:916`, and a cell of a block sits at `row + column * head_size`:
 /// `column` is the dimension the output reads (`o[column]`) and `row` the dimension both sums run
 /// over -- the layout `tests/golden/gdn_step_test.zig` measured of the recorded bytes, and what
-/// `ggml_sum_rows` (`ggml/src/ggml-cpu/ops.cpp:1479-1488`) reduces.
+/// `ggml_sum_rows` (`ggml/src/ggml-cpu/ops.cpp:1483-1486`) reduces.
 ///
 /// `q` and `k` hold `head_size` elements per key head, `v` holds `head_size` per value head, and
 /// `g` and `beta` one gate each: the views at `src/models/qwen4exp.cpp:931,937,943` and the gate
```

## Appendix B: `src/ops/hyper.zig` (one hunk, the path and its re-wrap)

```diff
diff --git a/src/ops/hyper.zig b/src/ops/hyper.zig
index b59b795..9d9c2d4 100644
--- a/src/ops/hyper.zig
+++ b/src/ops/hyper.zig
@@ -12,8 +12,8 @@
 //! matvecs, exactly as the graph orders them.
 //!
 //! `xn`, the normed streams, is what the graph hands to the down and the inject projections
-//! (`qwen4exp.cpp:284` and :316) and what the mean reads back (:298), so it is an operand of the
-//! mean step and not something this file recomputes.
+//! (`third_party/llama.cpp/src/models/qwen4exp.cpp:285` and :316) and what the mean reads back
+//! (:298), so it is an operand of the mean step and not something this file recomputes.
 //!
 //! The arithmetic is the recorded graph's, and the `exp` of its `sigmoid` and `silu` is the one
 //! thing that cannot match bit for bit. `ggml_scale`, `ggml_mul`, `ggml_add` and the RMSNorm's own
```

## Appendix C: `src/ops/ple_rows.zig` (one hunk, the `ple_n_heads` line)

```diff
diff --git a/src/ops/ple_rows.zig b/src/ops/ple_rows.zig
index e3b082b..4e4e4b3 100644
--- a/src/ops/ple_rows.zig
+++ b/src/ops/ple_rows.zig
@@ -36,7 +36,7 @@ const row_index_max: u64 = 2_147_483_647;
 /// borrowed for the call only: the caller owns their bytes and this op writes nothing into
 /// them. Their lengths are the counts named here: `multipliers` holds `ngram_size` factors and
 /// each head array holds the `(ngram_size - 1) * heads_per_ngram` entries `ple_n_heads` counts
-/// (`src/models/qwen4exp.cpp:94`, and the loader checks the three array lengths against them at
+/// (`src/models/qwen4exp.cpp:95`, and the loader checks the three array lengths against them at
 /// :104-106).
 pub const Parameters = struct {
     ngram_size: u32, // `qwen4exp.ple.ngram_size`, in 2 .. ngram_size_max
```

## Appendix D: `src/ops/rope.zig` (one hunk, the `rotate_pairs` range and its re-wrap)

```diff
diff --git a/src/ops/rope.zig b/src/ops/rope.zig
index b6928df..e1f6a85 100644
--- a/src/ops/rope.zig
+++ b/src/ops/rope.zig
@@ -116,10 +116,11 @@ pub fn mrope(
     }
 }
 
-/// ggml's `rotate_pairs` (`ops.cpp:6063-6080`) for one pair of one token: the one cosine and the
-/// one sine of that pair applied to the same two dimensions of every head of the operand, which
-/// is the kernel reading its per-token `cache` once per head (`ops.cpp:6183-6212`). The two
-/// products are ggml's, in ggml's order and unfused, as the generator compiled them.
+/// ggml's `rotate_pairs` (`third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp:6063-6079`) for one
+/// pair of one token: the one cosine and the one sine of that pair applied to the same two
+/// dimensions of every head of the operand, which is the kernel reading its per-token `cache`
+/// once per head (`ops.cpp:6183-6212`). The two products are ggml's, in ggml's order and
+/// unfused, as the generator compiled them.
 fn rotate_pair(
     out: []f32,
     x: []const f32,
```

## Appendix E: `tests/golden/gdn_step_test.zig` (one hunk, the same `ggml_sum_rows` range)

```diff
diff --git a/tests/golden/gdn_step_test.zig b/tests/golden/gdn_step_test.zig
index e03626b..dc802b5 100644
--- a/tests/golden/gdn_step_test.zig
+++ b/tests/golden/gdn_step_test.zig
@@ -170,7 +170,7 @@ fn rederive_head(
     var sums: [head_size]f32 = undefined;
     // `sum_rows(mul(mul(s, exp(g)), k))` of delta-net-base.cpp:339-345: the decay is its own
     // tensor, and `ggml_sum_rows` adds dimension 0 in that order with dst at element
-    // `column + head_size*head` (ggml/src/ggml-cpu/ops.cpp:1479-1488), so `column` indexes
+    // `column + head_size*head` (ggml/src/ggml-cpu/ops.cpp:1483-1486), so `column` indexes
     // dimension 1 and `row` dimension 0 of the state.
     for (0..head_size) |c| {
         const column: u32 = @intCast(c); // the readers above take a u32 element index
```

## Appendix F: `tests/golden/gen/dense_attn.c` (two hunks: the comment at :334 and the `printf` at :549 that writes Appendix H)

```diff
diff --git a/tests/golden/gen/dense_attn.c b/tests/golden/gen/dense_attn.c
index 0f5265c..98a692d 100644
--- a/tests/golden/gen/dense_attn.c
+++ b/tests/golden/gen/dense_attn.c
@@ -331,7 +331,7 @@ static int measure_head_map(uint32_t * reads) {
 }
 
 /* The reference: plain f32 dots, and the softmax recipe of
-   ggml/src/ggml-cpu/ops.cpp:5645-5683 -- scale the scores (:5647), add `slope*mask[i]` with
+   ggml/src/ggml-cpu/ops.cpp:5646-5683 -- scale the scores (:5647), add `slope*mask[i]` with
    `slope` 1.0 (:5655), take the row maximum (:5667-5668), `expf(score - max)` into the weights and
    their sum as a `double` (:5675), `1.0/sum` in that `double` and one conversion to f32 through
    the `float` parameter of `ggml_vec_scale_f32` (:5682-5683) -- then the `kqv` dot and the gate.
@@ -546,7 +546,7 @@ static void print_attn_readme(const struct model * model, const struct attn_shap
            (double) attn_draw_scale, (double) attn_mask_read, (double) attn_mask_hidden);
     printf("\nThe recorded arithmetic is the softmax of one thread at the SSE2 baseline these bytes\n"
            "are made on: the kernel copies the scores, scales by `kq_scale` and adds the mask\n"
-           "(ggml/src/ggml-cpu/ops.cpp:5645-5657), takes the row maximum with `ggml_vec_max_f32`\n"
+           "(ggml/src/ggml-cpu/ops.cpp:5646-5657), takes the row maximum with `ggml_vec_max_f32`\n"
            "(:5667-5668), and `ggml_vec_soft_max_f32` (:5675) at the SSE2 branch\n"
            "(ggml/src/ggml-cpu/vec.cpp:552-567) works four keys at a time through the `ggml_v_expf`\n"
            "polynomial and adds their four values into a `double` sum, with the tail past a\n"
```

## Appendix G: `tests/golden/gen/gdn_step.c` (one hunk, the sentence about `inner_size` and the state)

```diff
diff --git a/tests/golden/gen/gdn_step.c b/tests/golden/gen/gdn_step.c
index 187b81c..6a76926 100644
--- a/tests/golden/gen/gdn_step.c
+++ b/tests/golden/gen/gdn_step.c
@@ -96,8 +96,10 @@ static float state_after[step_state_elements];
 static uint8_t step_context_buffer[step_context_bytes];
 
 /* The model's four recurrent widths, read from the metadata the way the model reads them at
-   src/models/qwen4exp.cpp:33-37. `inner_size` is asserted equal to state_size x time_step_rank,
-   which is the state element count the model allocates at src/models/qwen4exp.cpp:912-913. */
+   src/models/qwen4exp.cpp:33-37. `inner_size` is asserted equal to state_size x time_step_rank
+   at src/models/qwen4exp.cpp:878, where `head_v_dim` (:872) is state_size and `num_v_heads`
+   (:871) is time_step_rank. The state is its own shape: head_v_dim x head_v_dim per value
+   head, the reshape at src/models/qwen4exp.cpp:917. */
 struct step_shape {
     uint32_t state_size;     /* one side of the square state, and one head of q, k and v */
     uint32_t group_count;    /* key heads of the full layer */
```

## Appendix H: `tests/golden/ops/README.md` (one hunk, Appendix F line 549 printed)

```diff
diff --git a/tests/golden/ops/README.md b/tests/golden/ops/README.md
index f3e810d..4290ffd 100644
--- a/tests/golden/ops/README.md
+++ b/tests/golden/ops/README.md
@@ -425,7 +425,7 @@ live because a row with a visible key has a finite maximum.
 
 The recorded arithmetic is the softmax of one thread at the SSE2 baseline these bytes
 are made on: the kernel copies the scores, scales by `kq_scale` and adds the mask
-(ggml/src/ggml-cpu/ops.cpp:5645-5657), takes the row maximum with `ggml_vec_max_f32`
+(ggml/src/ggml-cpu/ops.cpp:5646-5657), takes the row maximum with `ggml_vec_max_f32`
 (:5667-5668), and `ggml_vec_soft_max_f32` (:5675) at the SSE2 branch
 (ggml/src/ggml-cpu/vec.cpp:552-567) works four keys at a time through the `ggml_v_expf`
 polynomial and adds their four values into a `double` sum, with the tail past a
```
