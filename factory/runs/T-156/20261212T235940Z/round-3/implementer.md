# T-156 round 3 — implementer

## Summary

**No line of `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon` was changed this round.**
The work was measurement, and the measurement says the task's premise is wrong for the node the
task points at: the first block-1 node over `rel_l2 <= 1e-3` computes what ggml computes on its
inputs. What is left to fix is upstream of it, in a place the shipped report cannot currently
measure, and a change there did not fit in the remaining budget (a whole `app forward --check`
run is 129 s, and every candidate needed one). All probes were done in a copy under `$TMPDIR`; the
worktree is byte-identical to round 2.

### The first block-1 node over tolerance, in capture order

`0095-ffn_moe_out-1.bin`: `max_abs 2.382919192314148e-4 rel_l2 3.3908411403069526e-3`.
Block 1's node lines from `./zig-out/bin/app forward --check
/home/erik/.local/share/factory/reference/m3` (214 lines, exit 0, 2m9s):

```
node 0083-hc_mixed-1.bin max_abs 9.059906005859375e-6 rel_l2 2.4033590012786886e-6
node 0084-ffn_moe_logits-1.bin max_abs 2.6702880859375e-4 rel_l2 1.1586512231340393e-5
node 0085-ffn_moe_probs-1.bin missing
node 0086-ffn_moe_weights-1.bin missing
node 0087-ffn_moe_weights_sum-1.bin missing
node 0088-ffn_moe_weights_sum_clamped-1.bin missing
node 0089-ffn_moe_weights_norm-1.bin max_abs 1.3232231140136719e-5 rel_l2 5.3309275406918436e-5
node 0090-ffn_moe_gate-1.bin missing
node 0091-ffn_moe_up-1.bin missing
node 0092-ffn_moe_swiglu-1.bin missing
node 0093-ffn_moe_down-1.bin missing
node 0094-ffn_moe_weighted-1.bin missing
node 0095-ffn_moe_out-1.bin max_abs 2.382919192314148e-4 rel_l2 3.3908411403069526e-3
node 0096-ffn_gate-1.bin max_abs 4.4280290603637695e-4 rel_l2 3.2307077351059006e-4
node 0097-ffn_up-1.bin max_abs 5.365610122680664e-4 rel_l2 5.998172680596885e-4
node 0098-ffn_swiglu-1.bin max_abs 1.452416181564331e-4 rel_l2 5.120090745640949e-4
node 0099-ffn_shexp-1.bin max_abs 3.055557608604431e-4 rel_l2 3.249773931791966e-3
node 0100-shared_expert_gate-1.bin max_abs 2.9087066650390625e-5 rel_l2 1.9216279780213012e-5
node 0101-shared_expert_gate_sigmoid-1.bin max_abs 4.291534423828125e-6 rel_l2 2.3789541853073145e-5
node 0102-ffn_shexp_gated-1.bin missing
node 0103-ffn_out-1.bin max_abs 2.4104490876197815e-4 rel_l2 3.304540519137357e-3
node 0104-hc_inject-1.bin max_abs 6.4849853515625e-5 rel_l2 2.444228089943949e-6
node 0105-l_last-1.bin max_abs 1.61806121468544e-4 rel_l2 1.1942177019980756e-3
```

Nothing earlier in block 1 is over 1e-3: the largest earlier block-1 value is
`0084-ffn_moe_logits-1` at 1.16e-5. The two inputs of `0095` that the walk does compare are
within tolerance (`0083` 2.40e-6, `0089` 5.33e-5); its five per-expert inputs print `missing`
because `src/model/ffn.zig` keeps one row per stage, not one per kept expert.

### Probe 1 — the FFN on the capture's own input row (the decisive one)

In a `$TMPDIR/probe` copy, `src/cli/forward.zig` was patched so block 1's FFN reads the capture's
`0083-hc_mixed-1.bin` row instead of this build's mix row, and `src/model/ffn.zig`'s `step` takes
that row. Same model, same capture, one run (exit 0). Every block-1 FFN node collapses:

```
node 0083-hc_mixed-1.bin max_abs 9.059906005859375e-6 rel_l2 2.4033590012786886e-6
node 0084-ffn_moe_logits-1.bin max_abs 0e0 rel_l2 0e0
node 0089-ffn_moe_weights_norm-1.bin max_abs 1.4901161193847656e-8 rel_l2 5.853285212045974e-8
node 0095-ffn_moe_out-1.bin max_abs 7.450580596923828e-9 rel_l2 6.743710144345391e-8
node 0096-ffn_gate-1.bin max_abs 0e0 rel_l2 0e0
node 0097-ffn_up-1.bin max_abs 0e0 rel_l2 0e0
node 0098-ffn_swiglu-1.bin max_abs 2.9802322387695312e-8 rel_l2 5.738790885569522e-8
node 0099-ffn_shexp-1.bin max_abs 0e0 rel_l2 0e0
```

So the routed path (`ffn_gate_inp` BF16 @2560, `ffn_gate_exps`/`ffn_up_exps` IQ2_S @2560, swiglu,
`ffn_down_exps` Q2_0 @640, the per-expert weights and the order the answers are summed) and the
shared path (IQ4_XS @2560 gate/up, IQ4_NL @640 down, `ffn_gate_inp_shexp` BF16 and its sigmoid)
answer the capture's bytes when handed the capture's input. `0095-ffn_moe_out-1` is the first node
over 1e-3 and it is **not** the node that computes it differently.

### Probe 2 — the per-expert rows, which the report prints `missing`

`src/model/ffn.zig` gained a probe array of the ten kept experts' `gate`, `up`, `swiglu`, `down`
and weighted rows, and the probe `record_nodes` compared them row by row against
`0090`–`0094`. Worst rows (of 10 each): gate 6.6e-4 max_abs / 6.3e-4 rel; up 9.0e-4 / 9.1e-4;
swiglu 9.9e-4 / 1.0e-3; down 1.76e-3 / 6.8e-3; weighted 2.68e-4 / 6.8e-3. No stage explodes —
each is the input difference carried through one requantization of the operand.

### Where the walk actually leaves the capture first

Block 0, not block 1. In capture order the whole walk is bit-exact up to
`0004-linear_attn_qkv_mixed-0.bin max_abs 0e0 rel_l2 0e0`; the next measurable node is

```
node 0005-conv_output_raw-0.bin missing
node 0006-conv_output_silu-0.bin max_abs 2.384185791015625e-7 rel_l2 3.575652698213046e-8
```

The capture holds `conv_output_raw` but the walk keeps no buffer for it, so the first non-zero
node of the whole run is the SiLU's answer, and the raw side of that pair is the one measurement
that would say whether the conv or the SiLU moves first. At position 0 the convolution's state is
all zeros (`model_delta_net.zero_state` before every block), so `conv1d` answers one product per
channel, `qkv[c] * kernel[c*taps + taps-1]`, over operands that node 0004 says are identical —
which leaves `src/model/delta_net.zig`'s `silu` (over `src/ops/exp.zig`'s `ggml_v_expf` port) as
the first element the two runs disagree on. I could not pin that this round: it needs the raw
buffer kept as a comparable node, and a per-element check of that capture pair, and the round's
clock did not survive to `zig build test` + a forward run + fitness after that change.

### Probe 3 — FMA in the convolution is not the seed

`src/ops/conv1d.zig`'s three `sum += state[...] * kernel[...]` became
`sum = @mulAdd(f32, ...)`. All 214 report lines came back with byte-identical numbers (e.g.
`0006` still `2.384185791015625e-7 / 3.575652698213046e-8`, `layer 1` still
`1.1942177019980756e-3`), which is what position 0 predicts: with a zero state the accumulation
this changes never runs.

### Why block 1 is where it shows

`0056-hc_gate-1` already carries `max_abs 4.8828125e-4` (`rel_l2 8.335663374033286e-6`) and
`0083-hc_mixed-1` `2.4033590012786886e-6`, and the FFN's projections requantize that row to
Q8_0/BF16 before the dot — one flipped quant is a whole quant step, which is why a 2.4e-6
relative input difference answers 3.4e-3. Block 0's BF16 projections absorb the same size
difference instead (`0026-hc_norm-0` 1.67e-7 → `0027-hc_gate-0` `0e0`).

### Weight formats the goldens cover at model row lengths

`tests/golden/ops/README.md` prices every matvec case at `vector_elements 2560`
(`qwen4exp.embedding_length`), 16 rows, and covers `q4_K`, `q6_K`, `q5_K`, `q2_0`, `iq2_s`,
`iq3_xxs`, `iq3_s`, `iq4_xs`, `iq4_nl`, `bf16`. The row lengths the model actually reads are 2560
(every `ffn_gate_*`/`ffn_up_*`, `hc_*`, `ffn_gate_inp*`), **640** (both `ffn_down_exps` and
`ffn_down_shexp`, all blocks) and **6144** (`attn_output`, `ssm_out`). So 640 and 6144 are the
uncovered lengths, and the formats uncovered *at* those lengths include Q2_0 and IQ4_NL at 640
(the block-1/0 FFN down projections) and Q5_K/Q6_K/IQ2_XXS at 6144. Probe 1 shows the 640 paths
answering the capture on the capture's input, so they are uncovered but not shown wrong; adding
those cases (generator, `run.sh` prose about `vector_elements`, `compare.zig`'s case table,
`sample.zig`'s limits, the test, and a cold ggml rebuild) did not fit the remaining budget.

### Round 2's mutation survivors are still there

The pass ran 47 of 152 mutants over the diff since `39207b2`; 2 killed, 45 survivors listed
(guard-swap/guard-delete over the `stem`→slot chain in `src/cli/forward.zig:627-682`, the
`node_name`/`node_occurrence` parsing lines, and the `missing` prints in `src/cli/report.zig`).
None were killed or claimed this round. `MUTANTS_OFFSET=47` covers the rest.

## Files changed

None. In the worktree:

```
$ git status --short src tests bench build.zig build.zig.zon
(no output above: no file changed this round)

$ git diff --name-only 39207b222e9490aa70068aac675c75cc08fe8ceb -- src tests bench build.zig
src/cli/forward.zig
src/cli/forward_test.zig
src/cli/report.zig
src/model/ffn.zig
src/model/layer.zig
src/model/reference.zig
```

Those six are round 1 and 2's committed work; this round adds only this report. Every probe file
lives under `/home/erik/.local/state/factory/tmp/implementer-20261213T034442Z/probe/` and is not
in the diff.

## Deviations from the plan

I did not execute the plan's implementation steps: they are written for a block-1 FFN/matvec
defect, and Probe 1 measures that the FFN's outputs are the capture's bytes when handed the
capture's input row, so there was no defect at those steps to fix. I am not citing a plan section
for that — the steps were followed only as far as reproducing the node lines they describe. The
task's own fallback clause ("if the first node over it computes what ggml computes on its inputs")
is what the measurements land on, and this report is that answer with the numbers attached.

## Feedback addressed (round 3)

- *Find the first block-1 node over `rel_l2 <= 1e-3` while its inputs are within it*: done, with
  the node lines pasted above — `0095-ffn_moe_out-1` at 3.39e-3, inputs 2.40e-6 and 5.33e-5.
- *Fix the code that computes it*: not done. The evidence that it is not the code that computes
  that node is Probe 1 (the same code answers 6.74e-8 on the capture's own input row). The
  candidate owner named above — the first element the two runs disagree on, block 0's
  `conv_output_silu`/`silu` — is not fixed.
- *Print `missing` for nodes the walk has no buffer for, and name each node*: already in round 2's
  tree; the lines above show both (`node 0090-ffn_moe_gate-1.bin missing`).
- *Check node files against `nodes/SHA256SUMS`*: round 2's tree does this in `record_nodes` via
  `reference.node_values`; unchanged, and the run exits 0 over the whole capture.
- *Uncovered golden formats at model row lengths*: identified (640 and 6144, list above); the
  cases were not added.
- *Layers 0, 1, 2 within tolerance*: not met. `layer 0` 7.96e-8, `layer 1` 1.19e-3, `layer 2`
  3.31e-3; routes 3 of 3 recurrent blocks match in order.
- *Round 2's mutation survivors*: not killed, not claimed (see above).

## Fitness

`zig fmt --check src build.zig` clean, `zig build` clean, and
`zig build test --summary all` exit 0 (761 test blocks).
`timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` →

```
### Fitness: all gates pass
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.001788908765653 | >= 2 | ... | yes | pass |
| tests-never-shrink | tests | 761 | no_decrease - | 761 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| comment-ratio | comment_ratio | 0.304 | <= 0.307 | 0.305 | yes | pass |
```

(all 49 rows `pass`; `allocation_sites 21` against previous 16 is a tracked advisory, not a gate.)

One earlier fitness run in this round printed
``### Goldens: `tests/golden/gen/run.sh --out` failed`` with
`.../golden-gen/ggml-version.h: Read-only file system`: that run had `$TMPDIR/golden-gen` as a
symlink into another run's read-only generator cache. The symlink was removed and the run above is
the one with a cold generator cache; `golden_regen_ok` is 1 there.

Mutation pass, as the prompt gives it:

```
env MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
  "$TMPDIR/mutation" 39207b222e9490aa70068aac675c75cc08fe8ceb
### Mutation: 2 of 47 mutants killed (lines changed since `39207b222e94`)
0 did not compile and count for nothing; 602 s. ... Only the first 47 of 152 ran.
```

So `no-surviving-mutants` would fail with 45 named survivors (the rest of the 152 unmeasured).

## Concerns

- The round is measured against an empty `src/` diff. Its value is the two probe measurements,
  which redirect the task: the fix is not in `src/model/ffn.zig`, `src/ops/matvec.zig` or the
  640-element Q2_0/IQ4_NL dots.
- The measurement the next round needs first is `0005-conv_output_raw-*`: keep the raw
  convolution output as a comparable node, then the `raw → silu` pair of block 0 gives a
  reference input and output for `delta_net.zig`'s `silu` straight out of the capture, at the
  exact elements the walk disagrees on. A test that pins `silu(raw)` to the capture's
  `conv_output_silu` row element-for-element fails before any such fix and passes after.
- Second, the report should say why the five per-expert FFN nodes print `missing`: one buffer per
  stage, not per kept expert. Probe 2 shows what it would take to compare them (ten rows per
  stage); until then the FFN's own error budget is unmeasurable from the shipped report, and the
  guard-swap mutants on that `stem`→slot chain will keep surviving because no fixture hands the
  walk those rows.
- The 640 and 6144 row lengths stay unpinned by goldens. Probe 1 says they answer the capture
  today; nothing in the tree keeps them that way.
- Layer 1 sits at 1.19e-3 and layer 2 at 3.31e-3, so the acceptance target (all three of layers
  0–2 within 1e-3) still needs the upstream seed, not a threshold change.
- The 45 mutation survivors from round 2 are now also round 3's; they are mechanical
  (one fixture per `stem`→slot pair, and a fixture that reaches each `missing` print through a
  real file-backed writer) but they were not attempted inside this budget.
