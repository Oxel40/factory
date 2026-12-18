## T-161: The attention mixer refuses a step before it changes the cache
status: in-progress

From the 2026-12-18 review. `step` in `src/model/attention.zig` writes the token's key and value
row into the cache and increments `cache.written` before it calls `ops_attention.attention`,
which can fail (`error.AllKeysMasked` for a mask that hides every key). A failed step leaves the
cache one row ahead of the session, and a retry of the same position then fails with
`PositionOutOfOrder`. T-146's session promises that a refused token keeps its state.

Check everything that can refuse first (position, mask, capacity), and change the cache only once
nothing can fail; or write the row and advance `written` only after the attention succeeded.

### Acceptance
- A test: a step whose mask hides every key returns the error, and afterwards `cache.written` and
  every byte of the cache equal what they were before the call; the same position then steps
  successfully with a valid mask.
- The existing attention tests and goldens pass unchanged.

