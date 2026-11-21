## T-060: One GGUF test fixture for every area that opens a model file
status: in-progress

`src/cli/inspect.zig` and `src/cli/dequantize.zig` each hold a byte-identical copy of the
one-shard fixture: `fixture_tensor_name`, `fixture_row_elements`, `fixture_shard_name`,
`tmp_subdirectory` and `build_shard`. `src/gguf/model_files.zig` holds a third
`tmp_subdirectory`, and the next CLI command would add a fourth copy of all of them. The fixture
builds a GGUF file, so it belongs to the `gguf` area, which every area that opens a model may
import.

- Add `src/gguf/testing.zig`, referenced from `src/gguf.zig` like the area's other files, holding
  the fixture: the constants, `tmp_subdirectory`, `build_shard`, and the path join that
  `model_files.zig`'s tests use to name a file under `std.testing.tmpDir`.
- The three files use it and lose their copies. No test changes what it asserts, and no product
  line changes.
- Its declarations are test helpers: nothing outside test code references them (say so in the
  file's `//!` comment, the way `src/gguf/builder.zig` does).

### Acceptance
- `grep -n 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/` finds one definition of
  each, in `src/gguf/testing.zig`.
- The `tests` count does not drop, and every fitness gate passes.
- Only `src/gguf/testing.zig`, `src/gguf.zig`, `src/gguf/model_files.zig`, `src/cli/inspect.zig`
  and `src/cli/dequantize.zig` change.

