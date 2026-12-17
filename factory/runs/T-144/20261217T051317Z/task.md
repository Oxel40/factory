## T-144: The attention mixer at any position: a KV cache that grows
status: in-progress

Milestone M4. T-104 runs the attention mixer at position 0 over one cached token. Generation runs
it at every position `p`, so the mixer must:
1. Rotate q and k with partial mRoPE at position `p` (for text, every mRoPE section takes the
   same position `p`).
2. Write the token's k and v into row `p` of the layer's KV cache, as f32: the M4 reference keeps
   them unrounded (`fitness/holistic/m4/README.md`).
3. Attend over rows `0..p` (`ops.attention`, causal: row `p` is the newest key).

The cache lives in the caller-owned struct T-104 gave, allocated once for a fixed capacity
(`max_positions`, chosen at init). QSA selects every token below
`top_k + compress_ratio - 1` = 2051 (`docs/ROADMAP.md`), so dense attention is exact there: refuse a
capacity above 2051 with an error that names M7, and refuse a position at or past the capacity.

### Acceptance
- Unit tests on synthetic weights of one query head and one KV head, run over at least 3
  positions: position `p`'s output equals attention recomputed by hand over the `p + 1` cached
  rows, and row `p` of the cache holds the rotated k of token `p`.
- Tests cover: the last position the capacity allows, the position past it (error), and a
  capacity of 2052 (error).
- Position 0 still gives T-104's bytes: `app forward --check` prints the same output before and
  after. Paste both.

