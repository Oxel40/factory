## T-059: Golden data for mRoPE, router top-k and causal conv1d
status: in-progress

The next three M2 ops, the same way T-050 did the first three: extend `tests/golden/gen/ops.c`
and check in the output under `tests/golden/ops/`, through the same layout, README and framing
test. No op is added to `src/`.

Find how Strata builds each op for this model before writing the generator: the graph-building
code for the `qwen4exp` architecture in Strata's llama.cpp (`src/models/` or `src/llama-model.cpp`)
gives the exact ggml calls, parameters and their order. Cite the file and lines in `ops.c` and
the README, and use the model's values from the GGUF metadata (`app inspect`).

- **mRoPE:** `ggml_rope_multi` as the attention layers call it: 64 rotary dims of a 256-dim head,
  sections 11/11/10, base 1e7, on a query of 24 heads and a key of 2 heads, at token positions 0,
  1, 4096 and 131071.
- **Router top-k:** the router's BF16 matvec of a 2560-element hidden vector over all 512
  experts, then the gating exactly as Strata applies it (softmax or sigmoid, top 10, any
  normalization or scale of the weights), recording the logits, the 10 expert ids in order and
  their weights. Include one case with a tie between two logits and state which one ggml keeps.
- **Causal conv1d:** `ggml_ssm_conv` with kernel 4 over the DeltaNet's conv channels, for one
  token after a zero state and for one token after three earlier tokens, recording the state
  before and after.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte, and `tests/golden/` stays under
  1 MB in total.
- The README names, for each op, the Strata source lines it follows and every parameter's value
  and source.
- `ops.c` calls ggml for every value it writes; the evaluator checks this by reading it.


