## T-139: `app forward` runs every layer: the attention mixer in the walk
status: in-progress

Milestone M3. Wire T-104's attention mixer into the layer (T-102) and into `app forward`'s
walk, so every layer of the model runs for one token at position 0. Keep the KV cache in the
struct T-104 gives the caller.

### Acceptance
- **`app forward --check` reports all 48 layers within the tolerance in
  `fitness/holistic/m3/README.md`, and every route `match`es.** Paste the whole output.
- A unit test runs an attention layer on the synthetic model image (T-133).
- `write_report`'s `assert(checkpoints.len <= 48)` (`src/cli/forward.zig`) panics on a number
  read from the model file. When the walk reads every block, a model with more blocks than the
  capture records is refused with an error that names both counts, and a test covers it.
- `attention.cache_elements` is `pub` and asserts `rows >= 1`, so a caller's 0 stops the process.
  Where the walk passes it a row count read from the model or chosen by a caller, that case is an
  error with a test; otherwise it loses `pub` and stays internal to `attention.zig` (T-104 retro).

