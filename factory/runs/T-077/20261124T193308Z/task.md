## T-077: One golden generator file and one golden test file per op
status: in-progress

The CPU op goldens are the tree's top hotspots: `tests/golden/gen/ops.c` (1975 lines, about 430
new lines per op golden), `tests/golden/ops_test.zig` (9 of the last 20 tasks),
`tests/golden/sample.zig` (8), and `build.zig`, which changed together with each of them in 4 to 7
tasks (`factory/hotspots.sh report . 20`). Every new op golden edits all four. Split them so the
next op golden adds its own files and one `build.zig` entry. This is a pure refactor: no golden
byte changes.

- `tests/golden/gen/ops.c` becomes one C file per op (`rms_norm.c`, `swiglu.c`, `matvec.c`,
  `mrope.c`, `router.c`, `conv1d.c`) over one shared helper file for gguf reading and README
  writing. `tests/golden/gen/run.sh` builds and runs each of them.
- Each op's sections of `tests/golden/ops_test.zig`, and the framing code of
  `tests/golden/sample.zig` that only that op uses, move into that op's own `*_test.zig`. Only
  what two or more ops share stays in `sample.zig` and `compare.zig`.
- `build.zig` declares the golden test modules from one list (name, root file, imports) and
  loops over it, instead of one near-identical block each (T-066 proposal 3).

### Acceptance
- `tests/golden/gen/run.sh` regenerates every `.bin` under `tests/golden/ops/` byte for byte
  (`git status --porcelain tests/golden/ops/` is empty after a run), and the README's numbers
  are unchanged.
- `zig build test` runs the same number of golden tests as before, or more. The report gives
  both counts.
- No `tests/golden/gen/*.c` file is over 600 lines, and `tests/golden/ops_test.zig` holds only
  tests that cover more than one op (or is gone).
- `src/` does not change.

