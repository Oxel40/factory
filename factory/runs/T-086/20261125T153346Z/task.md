## T-086: Golden data for the hyper-connection mix and combine
status: in-progress

Every block wraps its mixer and its FFN in hyper-connections. The residual is 4 streams of 2560
(`hyper_connection.count`, low rank 320). Record `build_hc_mix` (the non-fused path,
`src/models/qwen4exp.cpp:267-321`) and `build_hc_combine` (the non-fused path, `:323-350`) for
one token, with the real weights of `blk.0.hc_attn_*`. The mix does a grouped RMSNorm per stream
times `hc_attn_norm`, then a down projection, `silu(x / 4)`, an up projection, then gates each
stream with `sigmoid(gate)` and averages the 4 streams. It also outputs the `inject` projection.
The combine adds the block output to each stream, scaled by `2 × sigmoid(inject / 4)`.

- The projection weights are megabytes, too large for a golden. Record the values at the stage
  boundaries instead: the normed streams, the result of each `ggml_mul_mat`, the mixed vector,
  `inject`, and the combine's output. The op is tested on the elementwise steps between the
  matvecs, and T-058 already covers the matvecs.
- Also record the final mixer (`:448-452`), which has no inject and acts as the model's output
  norm.
- Generator and test placement as in T-082.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites each step, and the order in which the 4 streams are summed.

