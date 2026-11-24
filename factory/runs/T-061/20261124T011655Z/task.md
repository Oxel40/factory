## T-061: Fuzz the GGUF writer through the parser
status: in-progress

`src/gguf/fuzz.zig` fuzzes the parsers with bytes. The writer, `src/gguf/builder.zig`, is
checked only by the examples its tests chose. Fuzz it the other way round: let
`std.testing.fuzz` choose a file's shape (entry count, metadata value types and lengths, tensor
count, dimensions, tensor types, alignment), build it with `Builder` into a fixed buffer, and parse
it back with `gguf/file.zig`'s `parse`.

- A shape the writer accepts must parse, and every entry, tensor info and offset must read back
  as written. A shape it refuses must fail with `error.BufferFull` or a writer error, never an
  assertion.
- Bound every count and length with a named constant, the way `fuzz.zig` does.
- Show that the inputs reach the code: print the `Coverage:` line of `zig build fuzz` before and
  after in the report, and pin each kind of shape with a counter asserted above 0 (see the T-054
  lesson in `factory/lessons.md`).

### Acceptance
- `zig build fuzz` runs the new test and `fuzz_tests` goes up by at least one.
- Deleting the round-trip comparison of one field (for example the tensor offset) makes the fuzz
  step fail. The evaluator checks this by planting it.
- Only `src/gguf/` and `build.zig` change.

