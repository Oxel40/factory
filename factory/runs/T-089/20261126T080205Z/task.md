## T-089: PLE n-gram row lookup reference op
status: in-progress

The op behind T-088's golden. `src/ops/ple_rows.zig` computes the 16 row indices of one token
from that token and the tokens before it, given the PLE parameters as a struct that the model
area fills from the metadata. It uses integer arithmetic only, with the overflow behaviour of
Strata's `uint64_t` (wrapping multiply, xor, modulo), written explicitly with Zig's wrapping
operators.

### Acceptance
- Every case of T-088's golden matches exactly.
- Unit tests cover: the first token of a sequence (padding), every index stays inside its head's
  range, and the largest token id.

