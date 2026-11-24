## T-072: Kill or claim every surviving mutant in the float, Q8_0, Q2_0 and K-quant dequantizers
status: in-progress

The `no-surviving-mutants` gate mutates only the lines a task changes. These files were written
before the statement-delete, limit, guard-swap, shift, mask and endian operators existed
(`8fff92a`), so those operators have never run on them. T-055 did the same for
`src/quant/dequantize.zig`; follow it.

- Run `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/float.zig src/quant/q8_0.zig src/quant/q2_0.zig src/quant/k_quants.zig` with a `timeout` of its own (about 100 s per file).
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents. A claim needs a reason a
  reader can check, not "no test reaches it".
- Tests and the claims file change; product code does not, unless a survivor shows a real bug.
  Then fix the bug, and say so first in the report.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/quant/float.zig`, `src/quant/q8_0.zig`, `src/quant/q2_0.zig`, `src/quant/k_quants.zig`. The report quotes the
  run's summary line and lists every claim with its reason, and the evaluator checks each one.
- Only `tests/`, the test blocks of the named files, and `tests/equivalent_mutants.jsonl` change
  (or the product fix the report names).


