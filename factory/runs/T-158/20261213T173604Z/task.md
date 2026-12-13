## T-158: Match ggml bit for bit where block 1 drifts
status: in-progress

Milestone M3. T-156's node table (humans read it on 2026-12-13, from T-156's branch) shows block 0
almost bit-exact: every matvec node equals the capture exactly, and the only nodes off, by about
1e-7, are the elementwise ones: `conv_output_silu`, `q_conv`/`k_conv`, `gate`, `new_state`,
`final_output`, `hc_combine`, `hc_norm`, `ffn_swiglu`. In block 1 the error grows by matvecs that
round their input first: `hc_norm-1` is 1.1e-7 off and `hc_gate-1` (a BF16 matvec, its input
rounded to bf16) 8.3e-6; `hc_mixed-1` is 2.4e-6 off and the shared expert's `ffn_gate-1` (IQ4_XS,
its input quantized to Q8_K) 3.2e-4; `ffn_moe_out-1` 3.4e-3. A tiny difference in a matvec's input
flips the rounding of some of its elements to the next quantization step, so each such matvec
multiplies the error. The humans' reading, to be checked, not assumed: the ops are right and the
seeds are the cause. The product's silu (`src/ops/hyper.zig`, `src/ops/swiglu.zig`) and softmaxes
(`src/ops/router.zig`, `src/ops/attention.zig`) use Zig's `@exp`, where ggml's x86-64 baseline
build takes `ggml_v_expf` and `ggml_v_silu` (`ggml-cpu/vec.h`), and a norm may sum in another
order than ggml's.

1. **Prove the ops.** For each op of block 1 whose output node is off while it computes on
   quantized input (`hc_gate-1`, `ffn_moe_logits-1`, the shared expert's `ffn_gate-1` and
   `ffn_up-1`, and the routed experts), run the product's op on the capture's own input node and
   compare with the capture's output node. Equal bits mean the op is right. An op that is not equal
   on the capture's own input is a bug: fix it, with a test that fails before.
2. **Remove the seeds.** Port `ggml_v_expf` and `ggml_v_silu` (the SSE2 path the capture's build
   takes; see `tests/golden/gen/run.sh` for the flags), and use them wherever the capture's graph
   does. Make each norm sum the way ggml's does. Each change gets a unit test against values the
   plan computes from ggml's code.
3. Keep `ops/exp.zig`'s `expf`, the scalar `libm` port, where the graph calls `expf`.

### Acceptance
- **Every compared node of block 0 equals the capture bit for bit (`max_abs 0e0`)**, and
  `app forward --check` reports layers 0, 1 and 2 within `rel_l2 <= 1e-3`. Paste the node lines of
  blocks 0 and 1 before and after.
- The plan's step 1 table: each op, its input node, and `max_abs` on the capture's own input.
- If every op is bit-exact on the capture's own input and a node of block 0 still is not, or layers
  1 and 2 stay over the tolerance with block 0 exact, answer `NEEDS_GUIDANCE` with the node table.

