## T-080: MoE router top-k reference op
status: in-progress

The fifth M2 op. Its golden is `tests/golden/ops/router.bin` (T-064). From 512 expert logits,
keep the top 10 by softmax probability and normalize their weights. The steps follow
`build_moe_ffn` (Strata's `src/llama-graph.cpp:2043-2149`), which the README section "MoE router
gating" lists step by step: softmax over all 512 logits, `ggml_argsort_top_k`, then get rows of
the kept experts, sum, clamp the sum to at least `6.10351562e-05`, and divide. There is no scale
step and no group path.

- `src/ops/router.zig`: `pub fn route(ids: []u32, weights: []f32, logits: []const f32,
  scratch: []f32) void`, or what fits. No allocation. `k` is `ids.len`.
- Ties: the second golden case has two equal logits, experts 9 and 10. The order must be the order
  `ggml_argsort_top_k` gives (`ggml-cpu/ops.cpp`). Read that order there and test it, don't assume
  it.

### Acceptance
- Both cases of `router.bin` match: the ids exactly, the weights bit for bit (or with a ULP bound
  for `exp`, as in T-079).
- Unit tests cover: `k` equal to the expert count, all logits equal, and one dominant logit.

