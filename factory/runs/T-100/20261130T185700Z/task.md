## T-100: The MoE FFN for one token
status: in-progress

Milestone M3. Port `build_layer_ffn` (`qwen4exp.cpp:988`) for one token, reusing the M2 ops:
1. The router picks 10 of 512 experts (`ops.route`).
2. Each chosen expert's gate, up and down rows go through `ops.matvec` and `ops.swiglu`.
3. The expert outputs are summed with the router weights.
4. The shared expert is added, scaled by its sigmoid gate (`ffn_gate_inp_shexp`).

Read only the 10 chosen experts' rows of the expert stacks, never the whole stack.

### Acceptance
- Unit tests on synthetic weights of a few experts, including two experts with equal scores.
- On the real model, layer 0's routing for `hc_init.bin`'s first stream (ten expert ids and ten
  weights) is pinned in a test as a regression line: our output, not the reference's. The equality
  with the reference's routing dump is T-102's (`factory/questions/T-100.md`).
- Wired into `app forward` so the next tasks can use it, even though no layer matches yet: one
  line per layer, `ffn <N> route <id> x 10`, after the input line and before the `layer` lines.

