## T-105: The output head: logits for the first token
status: in-progress

Milestone M3. Port the head (`qwen4exp.cpp:445-455`):
1. The final hyper-connection mix with `hc_head_*`, which is also the output norm.
2. The output projection to 248,320 logits (`output`, or the tied `token_embd`).

`app forward --check` compares the logits with the reference's.

### Acceptance
- **M3 is done:** for the reference token, the top-1 token equals the reference's and the logits are
  within the tolerance the humans fix (the plan reports the max absolute difference, and the KL
  divergence of the softmaxes).
- `app forward` without `--check` prints the top 10 tokens and their logits.
- The plan states the wall time and peak memory of one forward pass, cold and warm.

