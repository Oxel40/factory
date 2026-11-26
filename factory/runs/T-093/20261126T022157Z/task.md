## T-093: `run.sh` writes the goldens into an output directory
status: in-progress

Prerequisite for a `golden_regen_ok` fitness function (retros of T-077, T-062, T-084): a gate
that regenerates every golden in a scratch directory and compares it with the committed tree.
Today `tests/golden/gen/run.sh` writes straight into `tests/golden/ops/` and
`tests/golden/quant/`, and it truncates `tests/golden/ops/README.md` before the generator loop,
so a generator that aborts leaves a damaged committed file (T-084). A `"wb"` open before a
`return 1` in `ops_common.h` does the same to a `.bin` (T-077 nit).

- `run.sh --out DIR` writes the whole generated tree (`ops/*.bin`, `ops/README.md`,
  `quant/*.bin`, `quant/README.md` if any) under `DIR` with the same relative paths. Without
  `--out` it behaves as today.
- In both modes everything is generated into a temporary directory first and copied into place
  only after every generator exited 0. A failing run leaves the destination unchanged and exits
  non-zero, naming the generator that failed.
- Compiled objects stay cached where they are cached today, so a second run is as fast as now.

### Acceptance
- `bash tests/golden/gen/run.sh --out "$TMPDIR/golden" && diff -r "$TMPDIR/golden/ops"
  tests/golden/ops && diff -r "$TMPDIR/golden/quant" tests/golden/quant` is silent; the report
  shows it and the wall time of a warm run.
- With one generator made to fail (in a scratch copy), `git status --porcelain tests/golden/` stays
  empty after `run.sh` with and without `--out`, and the exit status is non-zero.
- The T-077 nits in T-090 about `ops_common.h` opening `<op>.bin` too early are fixed here, and
  the report says so (T-090 then drops them).

