## T-101: The DeltaNet mixer for one token
status: in-progress

Milestone M3. Port `build_layer_attn_linear` (`qwen4exp.cpp:861-987`) for one token from a zero
state: the qkv and gate projections, the causal conv1d over a zero history (`ops.conv1d`), the L2
norm of q and k, the dt/alpha/beta gates (T-098), `ops.recurrent_step`, the gated RMSNorm, and
the output projection. Keep the state in a struct the caller owns: M4 carries it between tokens.

### Acceptance
- Unit tests on synthetic weights of one small head, including a zero input.
- Wired into `app forward` for DeltaNet layers.

