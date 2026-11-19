## T-007: GGUF file
status: in-progress

Milestone M0. Parse a whole GGUF file from bytes, and look things up in it.

Add `src/gguf/file.zig`: `pub const File` and
`pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !File`. It allocates the arrays of
`Entry` and `TensorInfo` once, sized by the header counts, and never again.

- Alignment is `general.alignment` (u32) when present, otherwise 32.
- `pub fn find_metadata(file: *const File, key: []const u8) ?Value` and
  `pub fn find_tensor(file: *const File, name: []const u8) ?TensorInfo`.
- `pub fn tensor_data(file: *const File, info: *const TensorInfo) ![]const u8`: the slice of the
  tensor's bytes. Data beyond the end of `bytes` is `error.TensorOutOfBounds`, checked for every
  tensor in `parse`.
- `deinit(file: *File, allocator)`.

### Acceptance
- Tests, with files from the T-006 builder: lookups of present and missing keys and tensors; a
  custom `general.alignment = 64`; a tensor whose bytes run past the end; `tensor_data` returns
  exactly the bytes the builder wrote.

