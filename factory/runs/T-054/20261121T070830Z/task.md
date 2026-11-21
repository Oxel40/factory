## T-054: Fuzz the GGUF parser
status: in-progress

The GGUF parser reads an 83.6 GB file that nobody checked by hand, and its tests only feed it
inputs someone thought of. Fuzzing feeds it inputs nobody thought of. The `fuzz` fitness function
runs a `zig build fuzz` step whenever the product has one, with a fixed number of inputs per fuzz
test (`--fuzz=50K`), and fails on any crash.

- Add a `fuzz` step to `build.zig` whose test artifact is built with `.use_llvm = true`: Zig's
  own x86 backend emits no fuzzing coverage, and the fuzzer then fails with "pcs_len was zero".
  Its root is `src/gguf.zig` (T-052), so the step runs only the parser's tests.
- Fuzz tests (`std.testing.fuzz`, inputs from `std.testing.Smith`) for: the cursor's reads,
  `header.parse`, `metadata.parse_entry`, `tensor_info.parse` and `file.parse` on arbitrary
  bytes. Each asserts what must hold for every input: it returns an error or a value, never
  panics, and a cursor's position never passes the end of its bytes.
- Seed each fuzz test's corpus with one valid input from the T-006 builder, so the fuzzer starts
  from a real file shape.
- `zig build test` keeps running each fuzz test once on its corpus, as it does today for any test.

### Acceptance
- `zig build fuzz --fuzz=50K` passes, and `fuzz_tests` is at least 5.
- The evaluator removes the bounds check of one cursor read in a scratch copy and shows
  `zig build fuzz --fuzz=50K` crashing on it.

