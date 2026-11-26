## T-092: One table for the golden op set
status: in-progress

Refactoring (hotspots: `tests/golden/ops_test.zig` changed in 11 of the last 20 tasks,
`tests/golden/sample.zig` in 8, both coupled to `build.zig`; retros of T-082 and T-084). A new
golden op file today is registered by hand in `tests/golden/gen/run.sh`, `build.zig`'s
`golden_modules`, an `op_id_*` constant in `sample.zig` or in the op's own test file,
`ops_test.zig` (an `@embedFile`, a length assert, a term of the byte total, README needles),
and a byte total typed into a C `printf` (`tests/golden/gen/hc_mix.c:569`, "2 837 244 bytes in
all") that the README then repeats. T-084 needed four rounds because one of these was missed.

Put the set in one table, `tests/golden/ops/ops.zig` or a file beside `compare.zig` (reached by a
relative `@import`, see "A file belongs to one module" in `AGENTS.md`). Each entry has the op's
name, its `op_id`, its embedded bytes and its expected length. Then:

- `ops_test.zig` checks the lengths, the byte budget and the README needles with one loop over
  the table, and no longer names any op file itself.
- Every `op_id_*` constant (`sample.zig`, `router_test.zig`, `conv1d_test.zig`,
  `gdn_step_test.zig` and the rest) is read from the table.
- The README's byte total is computed, not typed: `run.sh` sums the `.bin` sizes it just wrote
  (`wc -c` or `stat`) and writes that sentence, and no generator prints a total any more.

### Acceptance
- Adding a golden op means a row in the table, a name in `run.sh`'s `ops_gen` list and a row in
  `build.zig`'s `golden_modules`, and no change to `ops_test.zig` or `sample.zig`. The report
  lists the places, checked by `grep`ping a new op name through the tree.
- `grep -rn '2 837 244\|2_837_244' tests/` finds one owner at most (the generated README).
- `bash tests/golden/gen/run.sh` still reproduces every `.bin` byte for byte (show the
  sha256s before and after), and the README differs only in the generated total sentence, if at
  all.
- `zig build test` passes with the same test count or more.

