# T-065 round 1 — implementer report

## Summary

`tests/golden/ops/conv1d.bin` exists: two cases of the DeltaNet depthwise causal conv1d, built and
run by `tests/golden/gen/ops.c` through `ggml_ssm_conv` (kernel size 4) on the model's own
`blk.0.ssm_conv1d.weight`, recording the first 128 of the 10 240 conv channels. Case 0 is one token
after a zero state, case 1 one token after three drawn state columns. Each case is
`{op_id, element_count, aux_count, output_count} = {2, 128, 512, 128}` — window (512 f32), kernel
rows of the same shape (512 f32), output (128 f32) — 4 624 bytes per case, 9 248 for the file.
`tests/golden/sample.zig` gains the third case kind of the second framing (`op_id_conv1d = 2`) and
the aux bound moved to 512; `tests/golden/conv1d_test.zig` (515 lines, 18 test blocks) reads it
through that framing and pins causality: the recorded output is the f32 dot of the four window
columns that end at the token, a value written after the token changes it not at all, the state
after is the window's columns 1..3 and not 0..2. `tests/golden/gen/run.sh` reproduces every golden
byte for byte, and the regenerated `tests/golden/ops/README.md` carries the parameter values and
the Strata/ggml citations. No file under `src/` changed.

Reproducibility (`tests/golden/gen/run.sh` run twice more, then a third time after the last C edit):

```
gen=0
0
f7fd2ca1d77fd4e35794492a952ec9e93f748fdf5bd8036893246381a6c58120  tests/golden/ops/conv1d.bin
```

(`0` is `grep -c '^warning:'` over the generator's combined output.) The other five op goldens are
untouched — `git status --short tests/golden/ops/` after a regeneration prints only:

```
 M tests/golden/ops/README.md
?? tests/golden/ops/conv1d.bin
```

and `sha256sum tests/golden/ops/*.bin` leaves `matvec.bin`, `mrope.bin`, `rms_norm.bin`,
`router.bin` and `swiglu.bin` at their committed digests.

## Files changed

`git diff --stat -- src tests build.zig` (plus the two new files):

```
 build.zig                    |  10 +
 tests/golden/gen/ops.c       | 444 +++++++++++++++++++++++++++++++++++++++++++
 tests/golden/gen/run.sh      |  25 +--
 tests/golden/mrope_test.zig  |  32 ++--
 tests/golden/ops/README.md   |  67 +++++--
 tests/golden/ops_test.zig    |  24 ++-
 tests/golden/router_test.zig |   8 +-
 tests/golden/sample.zig      |  41 ++--
 8 files changed, 584 insertions(+), 67 deletions(-)
```

- `tests/golden/ops/conv1d.bin` (new, 9 248 bytes, sha256 `f7fd2ca1d77fd4e35794492a952ec9e93f748fdf5bd8036893246381a6c58120`) — generator output, never hand-edited.
- `tests/golden/conv1d_test.zig` (new, 515 lines, 18 test blocks, 15 `assert`, 63 `std.testing.expect*`), registered in `build.zig` as its own test step (Appendix C.6).
- `tests/golden/gen/ops.c` (1 531 → 1 975 lines): the conv constants, `graph_conv1d`-equivalent graph (`ggml_reshape_3d` state, `ggml_concat` of the transposed token, `ggml_ssm_conv`, the `ggml_view_3d` + `ggml_cont` tail), `compute_conv_case`, `write_conv_case`, `write_conv_file`, `read_conv_parameters`, `read_conv_kernel`, `print_conv_readme`, and the `write_conv_file` call in `main`. Guards: the model's hparams must be 4 taps / 3 state columns / 128 state size / 10 240 channels; the kernel tensor must be f32 `{4, 10240}` of 163 840 bytes; every recorded kernel word must be finite; the graph must lay the window out channel-fastest with the token last (`laid_out == 512`) and its `cont` must hold the window's last three columns (`carried == 384`); a non-finite output refuses; the two cases' outputs must differ.
- `tests/golden/gen/run.sh` (Appendix C.1): the ops README section, the `conv1d.bin` line, and the two framing-table rows the conv kind made false (see Deviations).
- `tests/golden/sample.zig` (Appendix C.2): `op_id_conv1d: u32 = 2`, `op_aux_count_max` → `512`, doc text for the three case kinds.
- `tests/golden/mrope_test.zig`, `tests/golden/router_test.zig` (Appendix C.3, C.4): aux fixtures moved to the new bound, the rope one renamed `the position limit prices 512 values and refuses the 513th`.
- `tests/golden/ops_test.zig` (Appendix C.5): the third op file enters the byte budget; the total reads `494 960` of the `1_048_576` exclusive budget.
- `build.zig` (Appendix C.6): the `conv1d_test.zig` step.

Citations the README and the C comments state, each re-read in this session from
`/home/erik/Documents/gits/Strata/third_party/llama.cpp` (the ggml the generator compiles against):

```
33:    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
35:    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
37:    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
869:    const int64_t head_k_dim   = hparams.ssm_d_state;
870:    const int64_t num_k_heads  = hparams.ssm_n_group;
871:    const int64_t num_v_heads  = hparams.ssm_dt_rank;
872:    const int64_t head_v_dim   = hparams.ssm_d_state;
908:    const int64_t conv_kernel_size = conv_kernel->ne[0];
911:    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
913:    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
914:            conv_kernel_size - 1, conv_channels, il);
920:    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
923:    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
232:            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, 0);
1131:ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
1146:    GGML_ASSERT(state_cols * channels == row_total);
1154:    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
1157:    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
1167:        const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);
1169-1172: ggml_view_3d(ctx0, conv_input, state_cols, channels, n_seqs, nb[1], nb[2], ggml_row_size(..., s_idx))
1179:        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cont(ctx0, tail), dst));
ggml/src/ggml.c:5659-5683  ggml_ssm_conv (5666-5673: d_conv, d_inner, n_t, the ne asserts)
ggml/src/ggml-cpu/ops.cpp:9703 ggml_compute_forward_ssm_conv_f32; 9741-9750 the f32 sumf loop
  (9748: sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];)
src/llama-hparams.h:189    uint32_t ssm_d_conv  = 0;
```

## Deviations from the plan

1. **§6 step 4's `wc -l` and test count.** §6 predicts `wc -l tests/golden/conv1d_test.zig` → `320`
   and "17 test results"; Appendix B.1's own heading says 508 lines and its body holds 18 test
   blocks. I implemented Appendix B in full. The file is now 515 lines / 18 test blocks: 508 from
   the appendix plus the 7 lines of §7 item 10 that B.1 omits ("the real file walked with
   `expected = op_id_mrope` refuses at its first case"), added as
   `var other = try sample.OpCases.init(conv1d_bin, sample.op_id_mrope);` +
   `expectError(error.UnknownOp, other.next());`.
2. **§7 item 4's "count of zeros: literal `0`" is not in Appendix B.** B.1 counts the aux words whose
   23 mantissa bits are zero (`5`) instead, which does not imply "no zero word". I kept B.1's count
   and added the missing counter. Measured over the file's 512 kernel words of case 0:
   `zero_words=0 nonfinite=0`, and python agrees with the mantissa count:
   `words 512 zero 0 mantzero 5 exp255 0`.
3. **§6 step 1's `wc -l tests/golden/gen/ops.c` → 1961.** The file is 1 975 lines (`+444` by
   `git diff --stat`). The extra lines are the README wording: the per-case counts paragraph, and
   the citation/phrase fixes below, which §9's "the citations are output of this run" requires.
4. **Line numbers the appendix dictated were wrong and were corrected**, by reading the file the
   generator links (the grep table above is that reading): the hparams locals are 869–872 (not the
   appendix's numbers), the `build_conv_state_at` call is 913–914 with `state_cols =
   conv_kernel_size - 1`, the `ggml_ssm_conv` node is 920, the `ggml_silu` is 923 (`three lines
   later`, which the appendix's "two lines later" is not: 923 − 920 = 3), and the rollback offset is
   `ggml_row_size(type, ne[0] - state_cols - slot)` of :1167 **with `slot == 0`** — the appendix's
   README sentence dropped the `- slot`, which :1167 contains.
   `read_conv_parameters`'s assert reason cites :1146 (`state_cols * channels == row_total`), which
   is the line that says it.
5. **Two README framing-table rows the plan's C.1 kept are false now that a third kind uses the
   framing**, so `tests/golden/gen/run.sh` was edited beyond C.1: `element_count` reads "elements of
   the operand the op reads first: dims per head x heads x tokens of a rope case, the logits of a
   router case, the window values of a conv case", and `aux_count` reads "…`int32_t` values a rope
   or router case holds - four positions per token, or the expert ids it kept - or the f32 kernel
   rows of a conv case, taps x channels". The old wording ("dims per head x heads x tokens",
   "tokens x 4") is false for the router's 512 logits / 10 ids and for the conv's 512 window values.
   Same reason for `tests/golden/sample.zig`'s module doc, which said the second framing "covers the
   rope case of `tests/golden/ops/mrope.bin`"; it now names the three case kinds.
6. **One generator C line re-indented** (a stray 16-space `return 1;` in `read_conv_kernel`), and the
   longest added C line is 102 columns — §8 claims the generator's strings stay "under 90"; the base
   file's own longest line is 111 columns and no gate measures C.
7. **§8's predicted metrics are off**, measured on the final tree: `tests 331` (predicted 330),
   `loc 16363` (predicted 16174), `fn_lines_max 48` (predicted 51), `assert_density 2` (predicted
   2.011). §6 step 6's `tests → 330` is the same count, so it is 331, not 330.
8. Nothing else: every Appendix A/B/C block is applied, all 17 §7 cases plus the README-needle test
   are present under the appendix's names, and no `src/`, `bench/`, `fitness/` or `docs/` file
   changed.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

```
zig fmt --check src tests build.zig   → exit 0
zig build                             → exit 0
zig build test                        → exit 0
timeout 900 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass
```

Every gate row passes; the tracked ones:

```
| tests-never-shrink | tests | 331 | no_decrease - | 313 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| assertion-density | assert_density | 2 | >= 2 | 2.012121212121212 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| size | loc | 16363 | track - | 15830 | no | pass |
```

Mutation pass, run with the task base:

```
MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" b77349c45453eca795fb23dc47f55706669829c6
### Mutation: 12 of 12 mutants killed (lines changed since `b77349c45453`)

6 did not compile and count for nothing; 17 s.

No mutant survived.
```

`mutation.json`: `generated=18 planted=12 invalid=6 killed=12 survived=0 equivalent=0 score=1`. The
18 break down as 15 code mutants plus the 3 `golden-byte` mutants of the new golden (offsets 0,
4624, 9247 of the 9 248-byte file). The 15 code mutants are reproducible with the analyzer over the
changed lines of the five changed `.zig` files:

```
tests/golden/conv1d_test.zig 10
tests/golden/sample.zig 5
tests/golden/ops_test.zig 0
tests/golden/mrope_test.zig 0
tests/golden/router_test.zig 0
code mutants: 15
```

so 18 − 15 = 3 golden mutants, and since a flipped byte of a `.bin` always compiles, those 3 are
among the 12 planted — and all 12 planted were killed. No equivalent mutant is claimed.

## Concerns

- `tests/golden/gen/run.sh` needs the model files and Strata's ggml present (it reads
  `blk.0.ssm_conv1d.weight` from the 83.6 GB shards in place, never copies them); the checked-in
  `.bin` is what `zig build test` reads, so the tests themselves never touch the model.
- The golden records the conv's raw output, not `ggml_silu` (`:923`) — per §9 SiLU is the next op's
  golden. A later `src/ops/` conv implementation is the consumer of `conv1d.bin`; nothing in `src/`
  reads it yet, which is why the file is registered only in the test step.
- The generator's tail/laid-out guards are C `assert`s; `run.sh` compiles `ops.c` with `-UNDEBUG`, so
  they abort the generator rather than return 1 — the README's "refuses a tail that is not the
  window's last three columns" means that abort.
- `fuzz_edges` moved 699 → 683 (Zig's own count, tracked, not gated).
- One 101-column `//!` line in `sample.zig` was caught by `line-length` on an intermediate step and
  re-wrapped; the final tree's maximum is 100.
