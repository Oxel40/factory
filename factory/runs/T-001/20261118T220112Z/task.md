## T-001: GGUF byte cursor
status: in-progress

Milestone M0 (GGUF loading); see `docs/ROADMAP.md` and `docs/GGUF.md`. Every GGUF parser in the
following tasks reads through this cursor, so it must be bounds-checked and simple.

Add `src/gguf/cursor.zig` with `pub const Cursor = struct { bytes: []const u8, position: u64 }`
and these methods, all little-endian:

- `read_u8`, `read_u16`, `read_u32`, `read_u64`, `read_i8`, `read_i16`, `read_i32`, `read_i64`,
  `read_f32`, `read_f64`
- `read_bool`: one byte; 0 is false, 1 is true, anything else is `error.InvalidBool`.
- `read_string`: a `u64` length, then that many bytes, returned as a slice into `bytes` (no
  copy). Longer than `string_length_max = 1 << 20` is `error.StringTooLong`.
- `skip(count: u64)`

When fewer bytes remain than a read needs, it returns `error.Truncated` and **leaves `position`
unchanged**, for every method. Reference this file from the test block in `src/main.zig`.

### Acceptance
- Tests: a sequence of mixed reads at known offsets; `error.Truncated` for every width when one
  byte is missing, with `position` unchanged afterwards; an empty string; a string at exactly
  `string_length_max` and one byte over; `read_bool` with 0, 1 and 2.

