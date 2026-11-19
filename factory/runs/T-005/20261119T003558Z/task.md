## T-005: GGUF tensor infos
status: in-progress

Milestone M0. Parse one tensor info (`docs/GGUF.md`, "Layout").

Add `src/gguf/tensor_info.zig`:

- `pub const TensorInfo = struct { name: []const u8, dimensions: [4]u64, dimension_count: u8,
  tensor_type: TensorType, offset: u64 }`. Unused dimensions are 1.
- `pub fn parse(cursor: *Cursor, alignment: u32) !TensorInfo`: a dimension count outside 1-4 is
  `error.InvalidDimensionCount`; a zero dimension is `error.ZeroDimension`; an offset that is
  not a multiple of `alignment` is `error.MisalignedTensor`.
- `pub fn element_count(info: *const TensorInfo) u64` and `pub fn byte_count(info: *const
  TensorInfo) !u64`: `row_bytes(type, dimensions[0])` times the product of the other dimensions,
  with overflow checked (`error.Overflow`).
- `pub fn data_start(position: u64, alignment: u32) u64`: `position` rounded up to a multiple of
  `alignment`.

### Acceptance
- Tests: a 2-D Q4_K tensor `[2560, 512]` (byte count 737,280); a 3-D expert tensor
  `[2560, 640, 512]` IQ3_S (`2560 / 256 × 110 × 640 × 512` bytes); each error; `data_start` at,
  just below and just above a multiple of 32.

