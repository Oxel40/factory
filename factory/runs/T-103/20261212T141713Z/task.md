## T-103: PLE injection
status: in-progress

Milestone M3. Port `build_inp_ple` and `build_ple` (`qwen4exp.cpp:1185-1294`) for one token:
1. Look up the token's n-gram rows (`ops.ple_token_rows`), reading only those rows of
   `per_layer_token_embd` from the second shard.
2. Compute the key, value and gate.
3. Apply the grouped norms and the conv over a zero history.
4. Add the result to the residual before the layer's mixer, at every layer `injects_ple` names.

### Acceptance
- `app forward --check` reports every layer up to the first attention layer within the tolerance
  in `fitness/holistic/m3/README.md`, and every route `match`es. Paste the whole output.
- The plan states how many bytes of the PLE shard one token reads.
- Unit tests on a synthetic table of a few rows.

