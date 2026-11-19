## T-004: GGUF tensor types
status: in-progress

Milestone M0. The tensor types our model uses, and their exact block sizes.

Add `src/gguf/tensor_type.zig`:

- `pub const TensorType = enum(u32)` with exactly the 13 types in the table in `docs/GGUF.md`
  ("Tensor types in our model"), with those ids. `pub fn from_u32(id: u32) !TensorType` returns
  `error.UnsupportedTensorType` for any other id.
- `pub fn block_elements(t: TensorType) u32` and `pub fn block_bytes(t: TensorType) u32`: the
  values from that table, copied exactly.
- `pub fn row_bytes(t: TensorType, elements: u64) !u64`: `elements` must be a multiple of
  `block_elements` (otherwise `error.NotBlockAligned`).
- Add `comptime` assertions for the layouts the sizes come from, e.g. Q8_0 = 2 + 32,
  Q4_K = 2 + 2 + 12 + 128, Q2_0 = 2 + 64 / 4.

### Acceptance
- Tests: every type's block elements and bytes against the table; `row_bytes` for a 2560-element
  row of Q4_K (1440 bytes) and of Q8_0 (2720 bytes); a non-multiple; unknown ids 2 and 43.

