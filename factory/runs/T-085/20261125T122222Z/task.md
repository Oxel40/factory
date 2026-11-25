## T-085: Gated dense attention reference op
status: in-progress

The op behind T-084's golden. `src/ops/attention.zig` computes one query token over `n_kv`
cached tokens: scores `Q·Kᵀ × scale` with the KV head mapping of T-084's README, a masked
softmax (with the max subtracted, as ggml's `soft_max` does), the weighted sum of V, and the
`sigmoid(gate)` multiply. The caller passes scratch for the scores. No allocation.

### Acceptance
- Every case of T-084's golden matches, bit for bit or within a ULP bound that the report
  justifies.
- Unit tests cover: `n_kv = 1` returns V times the gate, a masked token has no effect, and equal
  scores average V.

