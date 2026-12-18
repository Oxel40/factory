## T-146: A session: the whole model for one token at the next position
status: in-progress

Milestone M4. Gather every piece of per-sequence state into one struct the caller owns: the
DeltaNet conv and recurrent state of the 36 DeltaNet layers, the KV cache of the 12 attention
layers (T-144), the PLE predecessors and conv history (T-145), and the next position. Its
memory is allocated once, at init, for a capacity of positions (TigerStyle: no allocation after
init).

`Session.forward(token)` runs the embedding, every layer and the head (T-105) for that token at
the session's next position, returns the logits and advances the position. `Session.reset()`
starts a new sequence. `app forward` runs through it.

### Acceptance
- The plan states the bytes of state per layer kind and the total for the capacity it picks.
- A unit test on the synthetic model image (T-133): feeding tokens `a, b` to one session gives,
  for `b`, logits different from `b` at position 0 of a fresh session, and after `reset()`
  feeding `a` gives the same logits as the first time, bit for bit.
- A test that a session at full capacity refuses the next token with an error, and keeps its
  state.
- `app forward --check` on the real model prints the same output as before. Paste it.

