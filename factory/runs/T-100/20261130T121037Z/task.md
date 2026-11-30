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
- On the real model, the experts chosen for layer 0 at position 0 equal the reference's routing
  dump (`fitness/holistic/m3/README.md`), given the reference's residual as input. The plan shows
  the probe.
- Wired into `app forward` so the next tasks can use it, even though no layer matches yet.

