# T-110 round 1 — implementer

## Summary

The plan's eight files were already in the tree (commit `01137db` "T-110: the plan's code, applied
by the orchestrator" = Appendices A–H). I changed nothing: every step of §6 left for me is a check,
and each one passes. I re-derived all nine citations against `/home/erik/Documents/gits/Strata` by
hand and every one of them names a line that says what its sentence claims.

Before (a fresh `git clone` of the task base `5af92f386329fa1520bf38b94f170710d0a5a1f6` in
`$TMPDIR/basewt`, `bash fitness/citations.sh . /home/erik/Documents/gits/Strata`):

```
src/ops/delta_net.zig:43	ggml/src/ggml-cpu/ops.cpp:1479-1488	line 1479 is blank
src/ops/hyper.zig:15	qwen4exp.cpp:284	line 284 is blank
src/ops/ple_rows.zig:39	src/models/qwen4exp.cpp:94	line 94 is blank
src/ops/rope.zig:119	ops.cpp:6063-6080	line 6080 is blank
tests/golden/gdn_step_test.zig:173	ggml/src/ggml-cpu/ops.cpp:1479-1488	line 1479 is blank
tests/golden/gen/dense_attn.c:334	ggml/src/ggml-cpu/ops.cpp:5645-5683	line 5645 is blank
tests/golden/gen/dense_attn.c:549	ggml/src/ggml-cpu/ops.cpp:5645-5657	line 5645 is blank
tests/golden/gen/gdn_step.c:100	src/models/qwen4exp.cpp:912-913	line 912 is blank
citations 654 bad 9 unresolved 4
tests/golden/ops/README.md:428	ggml/src/ggml-cpu/ops.cpp:5645-5657	line 5645 is blank
```

After (the worktree; `2>/dev/null | wc -l` prints `0`, and `grep -c '5645' tests/golden/ops/README.md`
prints `0` with exit status 1):

```
citations 655 bad 0 unresolved 4
```

The nine citations, before → after, each with the reference line the new range names
(`awk 'NR==n'` of `Strata/third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` = `ops.cpp`,
of `Strata/third_party/llama.cpp/src/models/qwen4exp.cpp` = `qwen4exp.cpp`):

| site | before | after | the line(s) it now points at |
|---|---|---|---|
| `src/ops/delta_net.zig:43` | `ggml/src/ggml-cpu/ops.cpp:1479-1488` | `ggml/src/ggml-cpu/ops.cpp:1483-1486` | 1483 `float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);` … 1486 `ggml_vec_sum_f32(ne00, &row_sum, src_row);` |
| `src/ops/hyper.zig:15` | `qwen4exp.cpp:284` (284 is blank; the bare name matches two files) | `third_party/llama.cpp/src/models/qwen4exp.cpp:285` | 285 `    ggml_tensor * lo = build_lora_mm(w_down, xn);` |
| `src/ops/ple_rows.zig:39` | `src/models/qwen4exp.cpp:94` (94 is blank) | `src/models/qwen4exp.cpp:95` | 95 `        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;` |
| `src/ops/rope.zig:119` | `ops.cpp:6063-6080` (6080 is blank) | `third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp:6063-6079` | 6063 `static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {` … 6079 `}` |
| `tests/golden/gdn_step_test.zig:173` | `ggml/src/ggml-cpu/ops.cpp:1479-1488` | `ggml/src/ggml-cpu/ops.cpp:1483-1486` | 1483 `float * src_row = …i1*nb01 + i2*nb02 + i3*nb03);` … 1486 `ggml_vec_sum_f32(ne00, &row_sum, src_row);` (1484 is the `dst->data + i1*nb1 + i2*nb2 + i3*nb3` the comment spells `column + head_size*head`) |
| `tests/golden/gen/dense_attn.c:334` | `ggml/src/ggml-cpu/ops.cpp:5645-5683` (5645 is blank) | `ggml/src/ggml-cpu/ops.cpp:5646-5683` | 5646 `                ggml_vec_cpy_f32  (ne00, wp, sp);` … 5683 `                ggml_vec_scale_f32(ne00, dp, sum);` |
| `tests/golden/gen/dense_attn.c:549` | `ggml/src/ggml-cpu/ops.cpp:5645-5657` | `ggml/src/ggml-cpu/ops.cpp:5646-5657` | 5646 `                ggml_vec_cpy_f32  (ne00, wp, sp);` … 5657 `                    }` (the mask block's closing brace) |
| `tests/golden/gen/gdn_step.c:100` | `src/models/qwen4exp.cpp:912-913` (912 is blank) | sentence rewritten; now cites `src/models/qwen4exp.cpp:878`, `:872`, `:871`, `:917` | 878 `    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);` (867 `const int64_t d_inner      = hparams.ssm_d_inner;`), 872 `    const int64_t head_v_dim   = hparams.ssm_d_state;`, 871 `    const int64_t num_v_heads  = hparams.ssm_dt_rank;`, 917 `    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);` |
| `tests/golden/ops/README.md:428` | `ggml/src/ggml-cpu/ops.cpp:5645-5657` | `ggml/src/ggml-cpu/ops.cpp:5646-5657` | 5646 `                ggml_vec_cpy_f32  (ne00, wp, sp);` … 5657 `                    }` — the text `dense_attn.c:549`'s `printf` prints, verified byte-identical by regenerating (§Fitness) |

The one sentence that was false, `tests/golden/gen/gdn_step.c:98-100`. The base said
`inner_size` "is asserted equal to state_size x time_step_rank, which is the state element count the
model allocates at src/models/qwen4exp.cpp:912-913". Both halves are wrong in this checkout:

- 912 is blank and 913 is `    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,`
  (its argument list continues at 914) — the convolution operand, not the state.
- `state_size x time_step_rank` is `inner_size` (128 × 48 = 6 144; the generator itself refuses a
  file whose `inner_size` is not that, `gdn_step.c:133`), and that is not the recorded state's
  element count: `step_state_elements` (`gdn_step.c:53-54`) is `step_head_size * step_head_size`
  per value head times `step_value_heads` = 128 × 128 × 6 = 98 304.

The five new lines (Appendix G) say instead that the assert sits at `:878`, that `head_v_dim`
(`:872`) is `state_size` and `num_v_heads` (`:871`) is `time_step_rank`, and that the state's own
shape is `head_v_dim x head_v_dim` per value head at the reshape `:917`. Each quoted reference line
is above. The bare `:872`, `:871`, `:917` are not citations the tool parses (it needs `path.ext:N`),
which is why the total moved 654 → 655: the sentence gained exactly one parsed citation, `:878`, and
lost one, `912-913`.

## Files changed

None by me. `git status --short` prints nothing; `HEAD` is still `01137db`. The eight files below
are the orchestrator's commit, and `git diff --numstat 5af92f3 HEAD -- src tests` prints:

```
1	1	src/ops/delta_net.zig
2	2	src/ops/hyper.zig
1	1	src/ops/ple_rows.zig
5	4	src/ops/rope.zig
1	1	tests/golden/gdn_step_test.zig
2	2	tests/golden/gen/dense_attn.c
4	2	tests/golden/gen/gdn_step.c
1	1	tests/golden/ops/README.md
```

`git diff --shortstat` prints `8 files changed, 17 insertions(+), 14 deletions(-)`, matching §3.
Only comment/Markdown lines moved: `git diff --unified=0 5af92f3 HEAD -- src tests |
grep -E '^[+-][^+-]' | grep -vE '^([+-](///|//!|//|/\*|   ))|^[+-][^ ]'` prints nothing. Longest
line the change adds is 99 columns (the `dense_attn.c` `printf` string); the longest added `.zig`
line is 96 (`ple_rows.zig`), so `line_length_max` stays 100.

## Deviations from the plan

1. plan.md:84 and :88 (§4's table) give `ggml/src/ggml-cpu/ops.cpp:1483-1487` for the two
   `ggml_sum_rows` sites, quoting `dst_row[0] = row_sum;` as the range's last line; plan.md:320
   (Appendix A) and :401 (Appendix E) write `1483-1486`. I kept the appendices — they are the code
   the plan dictates and the tree holds them — and 1486 (`ggml_vec_sum_f32(ne00, &row_sum, src_row);`)
   is the line that *reduces*, which is what both sentences name; 1487 is the store.
2. plan.md:188 and :192 (§7 item 3) describe reference lines this checkout does not hold: 1485 is
   `                float row_sum = 0;` (not `#ifdef __FAST_MATH__`), 1486 is
   `                ggml_vec_sum_f32(ne00, &row_sum, src_row);` (not `&dst[0]`), 1487 is
   `                dst_row[0] = row_sum;` (not "`#else`") and 1488 is `            }` (not "the loop
   below it"). The chosen range is unaffected; no tree change follows from this.
3. plan.md:222 (§7 item 8) quotes `:913` as `ggml_tensor * ci = build_conv_state_at(res, inp_at, il, j == 0);`.
   The reference prints `    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,`.
   The claim it stands for — 913 builds the convolution operand, not the state — is true.
4. plan.md:224 (§7 item 8): `grep -c 'step_state_elements' tests/golden/gen/gdn_step.c` prints `10`,
   not `5`, and `:54` is `#define step_state_elements  (step_value_heads * step_state_head_elements)`;
   the `step_head_size * step_head_size` product is on `:53`.
5. plan.md:204 (§7 item 5): `grep -c rotate_pairs` over the three `ops.cpp` copies is `4` in each,
   not `6`. The point stands — `find` lists three copies of `ops.cpp`, all identical under `cmp`, so
   the longer path is what names one (there are two identical `qwen4exp.cpp` copies).
6. plan.md:239 (§7 item 11): `git diff --unified=0 5af92f3 HEAD -- src tests | grep -E '^[+-][^+-]' |
   grep ';'` prints nothing, not "Appendix F's two `printf` string lines" — neither changed line in
   `dense_attn.c` contains a `;`.
7. §6 step 7's `Check:` line prints as predicted only with a fresh cache:
   `ZIG_LOCAL_CACHE_DIR="$TMPDIR/zl-t110" zig build test --summary all` prints
   `Build Summary: 29/29 steps succeeded; 682/682 tests passed` (exit 0), while a warm cached run
   prints only `Build Summary: 29/29 steps succeeded`. Both exit 0.
8. No step of §6 needed anything the tree did not already hold, so I wrote no line. §9's exclusions
   (the 4 `unresolved` citations to `tests/golden/gen/ops.c`, the kept citations, `:298`) were checked
   and left alone; `tests/equivalent_mutants.jsonl` gained no line (nothing was planted).

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → exit 0, `### Fitness: all gates pass`.
The rows this task moves, as printed:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 69 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1298701298701297 | >= 2 | 2.1298701298701297 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 537 | no_decrease - | 537 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 9 | no | pass |
| citations-never-grow | citations_bad | 0 | no_increase - | 9 | yes | pass |
| fuzz-coverage | fuzz_edges | 825 | track - | 842 | no | pass |
| size | loc | 28919 | track - | 28918 | no | pass |
```

Every §8 prediction matches, including `loc 28919`. `zig fmt --check src tests build.zig` is silent
(exit 0); `zig build test` exits 0.

Golden bytes (step 5): `bash tests/golden/gen/run.sh --out "$TMPDIR/regen"` exits 0, and all six
commands print nothing —

```
== ops ==      bin_diff_exit=0   readme_diff_exit=0
== quant ==    bin_diff_exit=0   readme_diff_exit=0
```

so `README.md:428` is exactly what Appendix F's `printf` writes, and the `.bin`/`.jsonl` files are
untouched. The generator was never run in place.

Mutation pass, run once with the task base:

```
MUTATION_BUDGET_S=600 timeout 800 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 5af92f386329fa1520bf38b94f170710d0a5a1f6
### Mutation: not applicable (no src/ or tests/ line changed since `5af92f386329` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
mutate_exit=0
```

0 mutants generated — expected for a diff of comment lines (§7 item 13), and per §9 no
`tests/equivalent_mutants.jsonl` line was appended. There is therefore no survivor to kill.

## Concerns

- The mutation gate is vacuous for this task: nothing in `tests/` pins any of the nine numbers, so
  the only thing that re-checks them is `fitness/citations.sh` itself (the `citations-never-grow`
  gate, now floored at 0). A citation re-pointed at a *non-blank but unrelated* line stays invisible
  to every machine — that part was my reading of the nine sentences against the reference, and it is
  the thing a reviewer should re-check.
- `tests/golden/ops/README.md:428` is generated text. It stays consistent only while
  `tests/golden/gen/dense_attn.c:549` prints the same range; I verified that equality by regenerating
  into `$TMPDIR/regen` and diffing, and no one edits the README by hand.
- `src/ops/hyper.zig:16`'s bare `(:298)` was checked and left alone (plan §9 names it). The
  reference line is `        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));` and
  the mean over the streams reads `gated` at `:301-311`, so that line names where `xn` enters the
  operand the mean collapses, not the mean itself. It is loose prose, not a bad citation: the tool
  parses only `path.ext:N`, and a bare `:298` is not one of the 655 counted.
- `fuzz_edges` tracked 842 → 825 (tracked, not gated; corpus warmth — the fuzz run itself is
  `fuzz_ok 1`).
