## T-095: One list of golden test modules, and one case-record prefix
status: in-progress

Two pieces of the golden test area still have to be edited by hand for every new golden op, and
the hotspot report shows it: `build.zig` changes together with `tests/golden/ops_test.zig` and
`tests/golden/sample.zig` in 7 of the last 20 tasks, and `dense_attn_test.zig`, `gdn_step_test.zig`
and `hc_mix_test.zig` (5 tasks, 700-1 000 lines each) top the churn table. The M3 layer goldens
will copy whatever pattern is here, so fix it before they start (T-092 proposal 4, T-094
proposal 3).

1. **The module list.** `build.zig`'s `golden_modules` (`build.zig:77-91`) lists every
   `tests/golden/*_test.zig` by hand with a `takes_ops` flag. Give the list one owner, so a new
   golden test is one new file plus at most one row next to the op's own table entry
   (`tests/golden/ops_table.zig`). For example, every golden test module may get the `ops`
   module, or the list may come from a table that `build.zig` imports. Choose what keeps the
   `registered-files` and `referenced-files` gates meaningful: a test file that no root reaches
   must still fail them.
2. **The case record.** `dense_attn_test.zig:143`, `gdn_step_test.zig:72` and
   `hc_mix_test.zig:103` each declare a private `const Case` that starts with the same
   `first_byte: u64, last_byte: u64`, and each walks it with its own copy of the byte-range
   check. Move the shared part, the fields and the walk, into `tests/golden/compare.zig` or
   `sample.zig`, whichever already owns the byte ranges, and leave only the op-specific fields
   in each test file.

No test may lose a check: every assertion a golden test makes today is still made, against the
same bytes.

### Acceptance
- Adding a golden op test needs no edit to `build.zig` beyond at most one row, and the plan shows
  this with the diff a hypothetical new op would need.
- No `tests/golden/*_test.zig` declares `first_byte`/`last_byte` fields of its own or its own copy
  of the byte-range walk.
- `zig build test` runs the same number of tests or more, and `golden-regen` still passes.
- `registered-files` and `referenced-files` still fail for a golden test file nothing reaches
  (the plan shows the probe: add an unreferenced `tests/golden/probe_test.zig` and see the gate
  fail).

