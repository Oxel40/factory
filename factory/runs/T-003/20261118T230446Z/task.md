## T-003: GGUF metadata entries
status: in-progress

Milestone M0. Parse one metadata entry: a key and a typed value (`docs/GGUF.md`, "Metadata value
types").

Add `src/gguf/metadata.zig`:

- `pub const ValueType = enum(u32)` with the 13 ids from `docs/GGUF.md` (0 = uint8 ... 12 =
  float64). An unknown id is `error.InvalidValueType`.
- `pub const Value = union(enum)` with one variant per scalar type, `string: []const u8`, and
  `array: Array`, where `Array = struct { element_type: ValueType, count: u64, bytes: []const u8 }`.
  An array is **not decoded**: `bytes` is the raw slice of its elements, so the 248,320-entry
  tokenizer arrays cost nothing to parse.
- `pub const Entry = struct { key: []const u8, value: Value }` and
  `pub fn parse_entry(cursor: *Cursor) !Entry`.
- To find an array's end: fixed-size element types take `count × size` bytes; for string
  elements, walk each one (`u64` length plus bytes). A nested array is `error.NestedArray`.
  More than `array_count_max = 1 << 24` elements is `error.ArrayTooLong`.

### Acceptance
- Tests: one entry of every scalar type; a string; an array of u32 and an array of strings,
  checking `count` and that `bytes` covers exactly the elements; the cursor's position after
  each entry; an unknown type id; a nested array; truncation inside an array of strings.

