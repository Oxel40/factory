## T-055: Kill or claim every surviving mutant in `src/quant/dequantize.zig`
status: in-progress

The `no-surviving-mutants` gate mutates only the lines a task changes, so survivors in code
written before the gate existed stay hidden until a later task edits next to them, and that task
then fails on a mutant it did not cause. T-038's evaluator already judged two of them in
`src/quant/dequantize.zig` equivalent: the `run_end <= data_end` postcondition in
`dequantize_rows`, and `@divExact` → `/` on the row count under its `%` guard. Neither is claimed.

- Run `fitness/mutate.sh` with the whole of `src/quant/dequantize.zig` counted as changed: name the
  file after the base, `fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`.
- Kill each survivor with a test, or claim it in `tests/equivalent_mutants.jsonl` with a reason
  that names the mechanism, the way `fitness/mutate.sh` documents.
- Tests and the claims file change; product code does not.

### Acceptance
- The same mutation run leaves no unclaimed survivor in `src/quant/dequantize.zig`. The report
  lists every claim with its reason, and the evaluator checks each one.
- Only `tests/` and the test blocks of `src/quant/dequantize.zig` change.

