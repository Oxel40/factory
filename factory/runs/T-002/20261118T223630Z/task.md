## T-002: GGUF header
status: in-progress

Milestone M0. Parse the fixed GGUF header (`docs/GGUF.md`, "Layout") with the cursor from T-001.

Add `src/gguf/header.zig`: `pub const Header = struct { version: u32, tensor_count: u64,
metadata_count: u64 }` and `pub fn parse(cursor: *Cursor) !Header`.

- The magic is the 4 bytes `G G U F` (`u32` 0x46554747): otherwise `error.InvalidMagic`.
- `version` must be 3: otherwise `error.UnsupportedVersion`.
- Limits: `tensor_count_max = 4096` (our model has 1,223), `metadata_count_max = 1024` (it has
  67). Over a limit: `error.TooManyTensors` or `error.TooManyMetadata`.
- Truncated input passes `error.Truncated` through from the cursor.

### Acceptance
- Tests: a valid header built byte by byte in the test; a wrong magic; version 2; each count at
  its limit and one over; input truncated inside each field.

