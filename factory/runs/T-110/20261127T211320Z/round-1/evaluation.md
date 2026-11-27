VERDICT: APPROVE

## Plan conformance

The applied diff is byte-identical to the plan's eight appendix fences: I extracted all eight
```` ```diff ```` blocks from `plan.md` and compared them line-for-line with
`git diff 5af92f3 -- src tests` — 8/8 `SAME`, no extra hunk, no file outside the eight
(`git diff --name-only 5af92f3` adds only the run journal under `factory/runs/`). `--numstat` and
`--shortstat` print exactly §3's rows and `8 files changed, 17 insertions(+), 14 deletions(-)`.
Nothing was added beyond the plan; the implementer wrote no line and deviated only by *reporting*
plan errors.

## Correctness (each citation re-read against the reference tree)

I read the reference lines myself, not the report's table. All nine new citations name lines that
say what their sentence claims, in `/home/erik/Documents/gits/Strata/third_party/llama.cpp/…`
(the three `ggml/src/ggml-cpu/ops.cpp` copies are identical under `md5sum`, as are the two
`src/models/qwen4exp.cpp`):

- `ops.cpp:1483-1486` — `src_row`, `dst_row = dst->data + i1*nb1 + i2*nb2 + i3*nb3`, `row_sum = 0`,
  `ggml_vec_sum_f32(ne00, &row_sum, src_row)`: the row-sum body, including the dst stride
  arithmetic `gdn_step_test.zig:173` spells `column + head_size*head` (dst element
  `i1*1 + i2*ne1`, so `column` is dim 1 and the reduced `row` dim 0 — matches lines 174, 180).
- `qwen4exp.cpp:285` `build_lora_mm(w_down, xn)` beside the kept `:316` `build_lora_mm(w_inject, xn)`
  and `:298` `ggml_mul(ctx0, xn, ggml_sigmoid(...))` — the three operands hyper.zig names.
- `qwen4exp.cpp:95` `hparams.ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;`, with the
  kept `:104-106` = the three `qwen4exp_require_arr_len` calls.
- `ops.cpp:6063-6079` — `rotate_pairs` from its signature to its closing `}` (6080 blank), and the
  new path names one of the three copies.
- `ops.cpp:5646-5683` / `5646-5657` — 5645 blank, 5646 `ggml_vec_cpy_f32  (ne00, wp, sp)`; every
  sub-citation in those sentences (5647, 5655, 5667-5668, 5675, 5682-5683) falls inside the range
  and prints what the sentence says.
- Appendix G's new five lines: 878 `GGML_ASSERT(head_v_dim * num_v_heads == d_inner);`, 872
  `head_v_dim = hparams.ssm_d_state`, 871 `num_v_heads = hparams.ssm_dt_rank`, 917
  `ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs)`. The base's claim was
  false in both halves, as the report says: 912 is blank and 913 is
  `ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,` (the conv
  operand), and 128×48 = 6 144 is `inner_size` (`gdn_step.c:133` refuses anything else) while the
  recorded state is `step_value_heads * step_head_size * step_head_size` = 98 304 (`:53-54`).

Acceptance measured by me: `bash fitness/citations.sh . <Strata>` prints `citations 655 bad 0
unresolved 4` and nothing on stdout; the same command in a scratch copy of `src tests build.zig
build.zig.zon fitness` reproduces it. `grep -c '5645' tests/golden/ops/README.md` → 0 (exit 1); the
`5646-5657` line is at `428:`. §9's exclusions held: the four `tests/golden/gen/ops.c` `unresolved`
lines are untouched, and `grep -RnE '1479-1488|5645-5683|5645-5657|6063-6080|cpp:912-913|qwen4exp\.cpp:94|qwen4exp\.cpp:284' src tests` → 0.

No code line moved: every `+`/`−` line from `git diff --unified=0` starts `///`, `//!`, `//`, `/*`
or `   ` (a C comment continuation) or is a `printf` string or README text; `grep ';'` over those
lines prints nothing. `zig fmt --check src tests build.zig` is silent. Longest added line is 99
columns (the `dense_attn.c` string); longest added `.zig` line 96. The generator was never run in
place, and `golden_regen_ok 1` in this round's fitness run is exactly the check that the committed
`ops/README.md:428` is what `dense_attn.c:549` prints (I read `fitness/run.sh:155-192`).

## Mutants

The tool planted 0 (`no-surviving-mutants` and `mutation-runs` are vacuous on a comment-only diff —
reported as such, correctly). I planted five by hand in a scratch copy (one `citations.sh` run
each): a `:917`→`:919` and a `6063-6079`→`6063-6080` regression are caught (`bad 1` each), and a
`:917`→`:916` / `:916`→`:920` re-point to a **non-blank but unrelated** line is invisible to every
machine (`bad 0` for both), as is a `.c` `printf` citation edited without the README (`bad 0`; only
`golden-regen` sees that drift, and it passed). So the load-bearing plants are covered, and the
blind spot is the two nits below.

## Nits (non-blocking)

- `src/ops/delta_net.zig:40` — the sentence Appendix A edited still says "the reshape at
  `src/models/qwen4exp.cpp:916`", but 916 is `ggml_tensor * state =
  build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);`; the reshape is
  `:917 ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs)`, which this very
  commit cites correctly at `tests/golden/gen/gdn_step.c:102`. Change `:916` to `:917`. Pre-existing
  at the base (`git show 5af92f3:src/ops/delta_net.zig | sed -n 40p`); `plan.md:298-299` (§9) names it as a citation to
  leave alone -- "`src/models/qwen4exp.cpp:916` … stay as the base has them - they resolve, and their
  lines were read" -- and `plan.md:229` (§7 item 9) lists it among the citations "verified where they
  are cited"; both are refuted by the line itself. Measured:
  `citations.sh` reports `bad 0` both before and after the plant (my P3), so no gate can see it.
- `tests/golden/gen/gdn_step.c:45` — "`ssm.group_count` for the key heads and
  `ssm.time_step_rank` for the value heads (src/models/qwen4exp.cpp:34,36)" maps `group_count` to
  34, but 34 is `ml.get_key(LLM_KV_SSM_INNER_SIZE, hparams.ssm_d_inner);`; `group_count` is read at
  `:37` (`LLM_KV_SSM_GROUP_COUNT, hparams.ssm_n_group`), as this tree's own
  `tests/golden/ops/README.md:252` already records ("group_count: `16` … read at
  src/models/qwen4exp.cpp:37"). Change the pair to `:37,36`. Lines 44-45 are a plain comment, not a
  `printf` argument, so regenerating leaves every golden byte identical. Pre-existing at the base
  (`git show 5af92f3:tests/golden/gen/gdn_step.c | sed -n '44,45p'`), invisible to the gate
  (P2/P3 above).

## Notes

- The `citations-never-grow` ratchet is still open to 9 in this round (`no_increase` against
  history's `9`, the last row of `fitness/history.jsonl`); the floor becomes 0 only when
  `factory/iterate.sh:1003-1009` appends this run's `0` on approval. The task's claim that this
  change floors it at 0 is therefore true *after* merge, not at this commit.
- `plan.md:84` and `:88` (§4's table) dictate `1483-1487` while `plan.md:320`/`:401` (Appendices A,
  E) dictate `1483-1486`. The tree holds the appendices, and 1486 (`ggml_vec_sum_f32`) is the line
  that reduces, so I judge the tree's range defensible and the *table* stale — no change asked for.
  Deviation 1 is the right call.
- Six measurements in §7 are wrong for this checkout, and the implementer's Deviations 2, 3, 5, 6
  refute them correctly (I re-ran each: 1485 is `float row_sum = 0;`, 1486 `&row_sum`, 1487
  `dst_row[0] = row_sum;`, 1488 `}`; `:913` is `conv_input = build_conv_state_at(inp,
  conv_states_all, qkv_mixed,`; `grep -c rotate_pairs` is 4 in each copy; the `;` grep prints
  nothing). One implementer number is itself off: Deviation 4 reports `grep -c
  'step_state_elements' tests/golden/gen/gdn_step.c` as `10`; measured here it is `14` (the plan's
  `5` is wrong too). Nothing in the tree depends on it.
- I did not re-run `zig build test` in a scratch copy: the diff moves no Zig token, the four
  `@embedFile("ops/README.md")` tests hold no needle over the changed README prose
  (`grep -rn '5645|5646-5657|copies the scores' tests` hits only the README and its generator), and
  this round's `test_ok 1` with `tests 537` and `assert_density` unchanged covers the rest. The
  mutation and test gates carry no information for this diff; the evidence is `citations.sh`
  measured twice, the hand plants above, and `golden_regen_ok 1`.
