## T-064: Golden data for the MoE router's top-k gating
status: in-progress

The fifth M2 op golden, through the framing T-059 added. No op is added to `src/`.

The router is a BF16 matvec of the 2560-element hidden vector over all 512 experts, then the
gating. T-058 already covers the matvec, and the 512 × 2560 BF16 weight matrix (2.6 MB) fits no
golden budget, so this golden **starts from the 512 logits**: it records the logits, the 10
expert ids in order, and their weights. Follow the gating exactly as Strata applies it for
`qwen4exp`: `src/models/qwen4exp.cpp:989-1003`, and `llama-graph.cpp` around `:2043`
(`ggml_soft_max`), `:2109` (`ggml_argsort_top_k`), `:2123` (`ggml_get_rows`) and `:2137-2151`
(`sum_rows`, `clamp`, `div`, the optional scale). Check whether
`qwen4exp.expert_weights_scale` is present in the GGUF (`app inspect`); if it is absent, the
scale step does not apply, and the README says so.

- Case 0: the logits of a real token, computed by `ops.c` with ggml from the model's
  `blk.0.ffn_gate_inp.weight` and a hidden vector from the generator's splitmix64 stream. Record
  only the logits and the outputs, not the weights.
- Case 1: crafted logits with an exact tie between two experts at the boundary of the top 10.
  Record which one ggml keeps, and state it in the README.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte, and the op goldens stay under
  `op_file_bytes_max`.
- The README names the Strata source lines and every parameter's value and source (expert count
  512, experts used 10, gating function, normalization, scale).
- `ops.c` calls ggml for every value it writes.


