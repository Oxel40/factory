## T-088: Golden data for the PLE n-gram row lookup
status: in-progress

The model's per-layer embedding (PLE) gathers 16 rows per token from the 28.8 GB second shard.
Which rows it gathers is pure integer arithmetic over the token ids: n-grams of the previous
tokens, multiplied by the layer multipliers, combined with xor, taken modulo each head's vocab
size, plus the head's offset. Sequence starts are padded with the EOS token. See
`src/models/qwen4exp.cpp:1038-1130` and the metadata read at `:65-126`. Record token sequences
and the row indices Strata computes for them. No weights are needed.

- Cases: a sequence shorter than the n-gram size (padding), a long one, and token ids near the
  vocabulary's top.
- Every metadata value used (n-gram size, heads per n-gram, the multipliers, head offsets and vocab
  sizes, the EOS id) is read from the GGUF and cited. The multipliers and per-head arrays are
  recorded in the golden itself, so the test does not read the model.
- Generator and test placement as in T-082. If this is simpler in C without ggml, call Strata's
  function or port it into the generator, and say which.

### Acceptance
- `tests/golden/gen/run.sh` reproduces every file byte for byte.
- The README cites the source lines and every metadata value.

