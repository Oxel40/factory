## T-084: Golden data for gated dense attention, one query token
status: in-progress

The 12 full-attention layers attend densely in Strata whenever its sparse attention (QSA) would
select every cached token anyway. `build_qsa_top_k` keeps `min(n_kv, indexer_top_k + ratio - 1)`
tokens (`src/models/qwen4exp.cpp:682`), and `build_layer_attn` falls back to dense attention when
there is no indexer cache (`:786`). So M2 and M3 need only the dense path, and the indexer is M7
work. Record the core of that path for one query token: given Q (24 heads × 256) after its norm
and rope, and K and V (2 heads × 256 × `n_kv` tokens), compute the masked softmax of
`Q·Kᵀ × kq_scale`, multiply by V, then apply the output gate: multiply by `sigmoid(gate)`
(`qwen4exp.cpp:830-856`). `kq_scale` is `1/sqrt(256)` unless the metadata sets
`attention.scale`. Use the non-flash path of `build_attn_mha` (`src/llama-graph.cpp`) on f32 K
and V.

- Record which query head reads which KV head (24 over 2: the broadcast of `ggml_mul_mat`), and
  cite where that is decided.
- Cases: `n_kv` of 1 (the first token), a small `n_kv` such as 7 with the query at the last
  position, and one case where a mask hides the later tokens.
- The README also records, for M3, what Strata's serve profile uses: the K/V cache type and
  whether flash attention is on. M3's parity tolerance depends on both. Find them in
  `/home/erik/Documents/gits/Strata/strata-iq3_s.json` and Strata's defaults, and cite them.
- Generator and test placement as in T-082.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites the source lines of every step, the head mapping, and the profile's cache type
  and attention path.

