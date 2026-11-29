# T-121, round 1 — implementer

## Summary

Appendices A-D were already in the tree from the orchestrator's commit `0494951`; I did not rewrite
them. What I did: verified every §6/§7 measurement on the applied fences, re-derived every citation
and every number in the comments the sweep keeps, made one 5-line re-wrap in
`tests/golden/ple_rows_test.zig` (§2), and ran the gates and the mutation pass. All gates pass.

Comment-only lines (`grep -c '^[[:space:]]*//'`), task acceptance's own grep:

| file | base | after | file lines base → after |
| --- | --- | --- | --- |
| `tests/golden/mrope_test.zig` | 201 | 105 | 732 → 635 |
| `tests/golden/ple_rows_test.zig` | 124 | 59 | 539 → 474 |
| `tests/golden/matvec_test.zig` | 62 | 25 | 293 → 256 |
| `tests/golden/dequantize_test.zig` | 62 | 26 | 254 → 218 |
| sum | 449 | 215 | 1 818 → 1 583 |

215 of 449 is a fall of 234 (52.1%); the task asks for half (at most 224).

Citations. The acceptance grep, per file — blanked-literal count, then raw count:

```
tests/golden/mrope_test.zig 0 0 105
tests/golden/ple_rows_test.zig 0 2 59
tests/golden/matvec_test.zig 0 0 25
tests/golden/dequantize_test.zig 0 0 26
```

0 for all four under the acceptance grep. The two raw hits are the README needle literals, at
`ple_rows_test.zig:449` (`qwen4exp.cpp:85`) and `:453` (`src/llama-hparams.h:322-323`) - the fence
lines §7 item 3 names. They are byte for byte the base's: `diff` of the base's and the current
`const needles = [_][]const u8{ ... }` block prints nothing (`NEEDLES IDENTICAL`).

No code changed. For all four files
`diff <(git show c0a79ee:tests/golden/<f> | sed -E 's#[[:space:]]*//.*##' | grep .) <(sed -E
's#[[:space:]]*//.*##' tests/golden/<f> | grep .)` prints nothing (`identity=OK` ×4). Test and
declaration counts are the base's: `grep -c '^test "'` 18, 9, 4, 6; `grep -c '^fn '` 8, 7, 3, 2 -
37 test declarations, all still running. `zig ast-check` exits 0 on each of the four. A scan of
every comment-only run in the four files (40, 28, 10, 11 runs) printed 0 runs whose last line lacks
closing punctuation. No line over 100 columns in any of the four.

Every reference name the sweep writes was grepped in `/home/erik/Documents/gits/Strata` this session:

- `ggml_rope_impl` - `third_party/strata-llama/ggml/src/ggml.c:4266 static struct ggml_tensor *
  ggml_rope_impl(`; the "four values per token" claim it now cites is that function's own
  `GGML_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope expecting 4 position ids per token`, which is
  line 4289, the line the base cited.
- `ggml_rope_multi` takes `int sections[GGML_MROPE_SECTIONS]` (`ggml.c:4335,4341`), and
  `#define GGML_MROPE_SECTIONS 4` is `ggml.h:256` - so `scale_count`'s doc holds.
- `rotate_pairs` (`ggml-cpu/ops.cpp:6063`) holds exactly the two products the doc names
  (`x0*cos_theta - x1*sin_theta`, `x0*sin_theta + x1*cos_theta`); `ggml_compute_forward_rope_flt`
  (`ops.cpp:6082`) is the function with the fill loop.
- `build_inp_ple` (`src/models/qwen4exp.cpp:1185`) is where `ggml_get_rows` is called
  (`ggml_get_rows(ctx0, model.per_layer_tok_embd, rows)`); `load_arch_hparams` is
  `qwen4exp.cpp:26` and holds `(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram`;
  `llm_graph_input_ple::set_input` is `qwen4exp.cpp:1066` and writes `idx[i * n_heads + h_i]`;
  `LLAMA_MAX_PLE_HEADS 64` and `LLAMA_MAX_PLE_NGRAM 8` are `src/llama-hparams.h:14,13`, matching the
  two limits the file pins.
- `mrope.c` holds `rope_head_elements`, `rope_token_count`, `rope_scale_count` and
  `rope_rot_dimensions`; `ops_common.h` holds `largest_relative_difference`.

The numeric claims in the kept comments were recomputed, not copied: 256 x 24 = 6 144;
192 x 26 x 4 + 64 x 26 = 19 968 + 1 664 = 21 632; 16 + 4 + 512 x 4 = 2 072 and 513 x 4 = 2 052;
99 585 is one past `op_element_count_max = 99_584` and 99 073 one past
`op_output_count_max = 99_072` (`sample.zig:220,230`); 16 + 8 x (1 + 8 + 2 x 64) + 4 x 4 096 +
4 x 4 096 x 64 = 16 + 1 096 + 1 064 960 (`ple_rows_test.zig:154-155`); the worst query element
20 504 lands at token 3, head 8, channel 24 of the 6 144-value token sections, i.e. pair 24 of the
chain whose position is 131 071, and 64 + 6 = 70 differences over the three pairs 3, 18, 24;
`op_case_count_max = op_case_count + 1 = 3` matches "three cases" / "the four cases above".

## Files changed

Diff against the task base `c0a79ee` (`git diff --name-only c0a79ee` lists only these four Zig
files, plus the orchestrator's own `factory/runs/…` files):

```
16	52	tests/golden/dequantize_test.zig
12	49	tests/golden/matvec_test.zig
31	128	tests/golden/mrope_test.zig
22	87	tests/golden/ple_rows_test.zig
```

My own edit, against the orchestrator's commit `0494951`, is 5 lines of one doc comment in
`tests/golden/ple_rows_test.zig` (`git diff --numstat HEAD` → `5 5`): the `ple_rows` helper's
`///` block re-wrapped so the hyphenated word is not split. No other file changed, nothing in
`src/`, `bench/`, `build.zig` or `build.zig.zon`.

## Deviations from the plan

1. Appendix B's fence broke the hyphenated word `newest-first` across two comment lines
   (`... then its predecessors newest-` / `/// first, a missing one ...`). I re-wrapped that block
   onto the same seven lines so the word is whole:

   ```
   /// `llm_graph_input_ple::set_input`. The window rule (the token, then its predecessors
   /// newest-first, a missing one or an EOS and everything before it reading as the EOS id), the
   ```

   §2 allows exactly this ("a kept clause may be re-wrapped onto different lines") and no word of
   the sentence changed. Measured after the re-wrap: comment-only count still 59, `awk
   'length > 100'` prints nothing, `zig fmt --check` on the four files exits 0, the code-identity
   diff still prints nothing, and the punctuation scan still prints `ple_rows_test runs 28 bad 0`.
   Nothing else in the four fences is changed from what the orchestrator wrote.

2. Not a change I made, but a §3 column worth measuring: its "Line citations base → after" column
   reads `7 → 2` for `ple_rows_test.zig`, which is the *raw* grep, while §6 step 3 asks for the
   acceptance grep and prints `0` for all four. Both hold on this tree (the paste in Summary), so I
   acted on neither number.

## Feedback addressed

Round 1 - no feedback file.

## Fitness

`zig build` exit 0; `zig build test` exit 0 (cold `ZIG_LOCAL_CACHE_DIR`, 2026-11-29); `zig fmt src
build.zig` exit 0 and `zig fmt --check` on the four files exit 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` exits 0:

```
### Fitness: all gates pass
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 108 | yes | pass |
| comment-ratio | comment_ratio | 0.313 | <= 0.33 | 0.319 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| size | loc | 26878 | track - | 27113 | no | pass |
```

The only cited name that resolves nowhere is the base's, outside §3's files:

```
src/cli/inspect.zig:134	dual_hidden_size
```

Every number §8's after column predicts is what the run prints: `comment_ratio` 0.313,
`line_citations` 100, `loc` 26878, `tests` 538, `assert_density` 2.0923566878980893,
`fn_lines_max` 65, `symbols_bad` 1, `citations_bad` 0.

Mutation pass, the prompt's command, run once over all four files against the task base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" c0a79ee53c5db044026ac6680101e887f1ade106
### Mutation: not applicable (no src/ or tests/ line changed since `c0a79ee53c5d` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

Zero mutants generated, so zero survivors to kill: every changed line in the diff is a comment. No
entry was added to `tests/equivalent_mutants.jsonl` - claiming equivalence needs a planted mutant,
and none exists.

## Concerns

- The mutation gate carries no information this round: a comment-only diff generates nothing, so
  `mutation_ok` / `no-surviving-mutants` pass by having nothing to run. What actually guards this
  sweep is the code-identity diff of §7 item 1 (pasted above, identical for all four) plus the 37
  test declarations in these files still passing, and the `golden-regen` and needle-table checks
  that would fail if a README needle literal had moved.
- `zig build test` exits 0 but prints, for two test binaries, a line of the form
  `failed command: …/test --cache-dir=… --listen=-`, interleaved with the mismatch reports the
  golden tests print on purpose (`golden output[0] 3f800000 is 3 ulps from 3f800003, 2 of 3
  differ`). Reproduced on the tree as the orchestrator committed it, before my edit, and `test_ok`
  is 1 in every fitness run here. It is pre-existing and this task changed no code; someone should
  find out why the runner reports those two steps as failed while the build succeeds.
- `line_citations` can go no lower than 100 with these four files untouched elsewhere: the base is
  108 and the fall of 8 is exactly the eight comment citations the four files held. The remaining
  two in `ple_rows_test.zig` are the README needles at 449 and 453; removing them means regenerating
  `tests/golden/ops/README.md`, which §9 puts out of scope.
- The other `path:N` hits the raw grep over `tests/golden/` prints (`conv1d_test.zig`,
  `dense_attn_test.zig`, `gdn_step_test.zig`, `ops_test.zig`, `router_test.zig`) are all inside
  needle string literals and all outside §3's four files: the next sweep in this area owns them.
- `symbols_bad` 1 (`src/cli/inspect.zig:134 dual_hidden_size`) is still there, still out of scope
  per §9, and is the only thing that would make a future sweep of `src/cli/` non-trivial.
