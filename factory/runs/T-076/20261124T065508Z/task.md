## T-076: Kill or claim every surviving mutant in the `inspect` and `dequantize` commands
status: in-progress

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/cli/inspect.zig src/cli/dequantize.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/cli/inspect.zig`, `src/cli/dequantize.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).
