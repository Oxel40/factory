## T-145: PLE across tokens: the n-gram predecessors and the conv history
status: in-progress

Milestone M4. T-103 injects PLE for one token at position 0, with no predecessors and a zero conv
history. From position 1 on, both come from the tokens before it. Port the rules of
`build_inp_ple` (`qwen4exp.cpp`) and `llama_kv_cache::get_prev_tokens` (`llama-kv-cache.cpp`):

1. **Predecessors.** The n-gram of token `t` is `t` and the `ple_ngram_size - 1` tokens before it,
   newest first. A predecessor before the start of the sequence reads as `ple_eos_token_id`.
   An EOS among the predecessors cuts the window: it and everything older read as EOS. The
   token's own EOS does not cut its own n-gram.
2. **Conv history.** The PLE conv is depthwise, causal and dilated by `ple_ngram_size`: tap `k`
   reads `(kernel - 1 - k) * ngram_size` positions back. Keep the last
   `(kernel - 1) * ngram_size` inputs of every PLE layer in a caller-owned ring, zero at the
   start of a sequence.

Both are state the caller owns and resets, next to the DeltaNet and KV state.

### Acceptance
- Unit tests with a synthetic table: the n-gram rows looked up at positions 0, 1, 2 and 5; an EOS
  as the token itself, as its first predecessor and as its second; the conv history after more
  tokens than it holds (the oldest input drops out at the right position).
- Position 0 still gives T-103's bytes: `app forward --check` prints the same output before and
  after. Paste both.

