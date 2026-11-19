## T-006: GGUF test builder
status: in-progress

Milestone M0. Later tests need small but complete GGUF files in memory. Add a writer that
builds them, used only by tests.

Add `src/gguf/builder.zig`: `pub const Builder` that writes into a caller-provided buffer
(`[]u8`; no allocation) and returns `error.BufferFull` when it runs out:

- `init(buffer: []u8, tensor_count: u64, metadata_count: u64)` writes the header.
- `add_u32(key, value)`, `add_string(key, value)`, `add_string_array(key, values: []const []const u8)`.
- `add_tensor(name, dimensions: []const u64, tensor_type: TensorType, offset: u64)`.
- `finish(alignment: u32, data: []const u8) ![]const u8` pads to the alignment, appends `data`,
  and returns the written bytes.
- It asserts that exactly `metadata_count` entries and `tensor_count` tensors were added before
  `finish`.

### Acceptance
- Tests round-trip through the parsers of T-002, T-003 and T-005: a file with 3 metadata entries
  (one a string array) and 2 tensors parses back to the same values, and the data section starts
  at a multiple of the alignment. `error.BufferFull` when the buffer is one byte short.

