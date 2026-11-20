## T-052: Each area registers its own tests
status: in-progress

Today every new file adds a line to the test block of `src/main.zig`, so 10 of the last 20
tasks changed `main.zig`, and it changed together with `src/quant/dequantize.zig` in 7 of them
(`factory/hotspots.sh report`). A new file should change only its own area.

- Each area gets a root file next to its directory that references every file in the area from
  one `test { ... }` block: `src/gguf.zig` for `src/gguf/`, `src/quant.zig` (which exists: add
  the block, keep its re-exports) for `src/quant/`, and `src/model.zig` for `src/model/`.
- The test block of `src/main.zig` references only those area roots.
- Nothing else changes: no product behaviour, no file moves.

### Acceptance
- `zig build test` runs exactly the tests it ran before: the `tests` metric is unchanged, and
  the report shows the test count of `zig build test --summary all` before and after.
- `grep -c '_ = @import' src/main.zig` equals the number of areas.
- The evaluator adds a file with one failing test to `src/quant/` in a scratch copy, references
  it only from `src/quant.zig`, and shows `zig build test` failing on it.

