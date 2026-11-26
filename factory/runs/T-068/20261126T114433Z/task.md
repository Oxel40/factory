## T-068: Kill or claim every surviving mutant in the GGUF cursor, header and tensor types
status: in-progress

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/gguf/cursor.zig src/gguf/header.zig src/gguf/tensor_type.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Also pin the shared fixture's element type (T-060 proposal 1): changing `.f32` to `.f16` in
  `src/gguf/testing.zig`'s `build_shard` passes every test today, because each test that uses the
  fixture asserts a refusal. Add one test that opens the shard through `model_files.open` and
  asserts the tensor's type and the length of its bytes. A gguf test cannot decode values: quant
  sits above gguf in the layering.
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/gguf/cursor.zig`, `src/gguf/header.zig`, `src/gguf/tensor_type.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files and of `src/gguf/testing.zig`, and
  `tests/equivalent_mutants.jsonl` change (or the product fix the report names).


