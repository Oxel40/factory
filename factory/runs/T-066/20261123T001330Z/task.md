## T-066: One golden test file per op
status: in-progress

`tests/golden/ops_test.zig` is the second hotspot of the last 20 tasks (1 073 lines, five tasks),
because every M2 op task appends its comparison tests to it. Three more op goldens come next
(T-059, T-064, T-065). Split the file before they land, so that an op task changes its own test
file plus, at most, one shared helper.

- `tests/golden/ops_test.zig` keeps what is about the op files as files: the case tables, the
  byte budget, the framing refusals, the bit-for-bit pins of files and output sections, and the
  README checks.
- Each op's comparison tests move to its own file: `tests/golden/rms_norm_test.zig`,
  `tests/golden/swiglu_test.zig`, `tests/golden/matvec_test.zig`.
- The comparison helpers they share (`f32_values`, `count_differences`, `unwritten`,
  `ulp_order`, `ulp_difference`, `worst_ulp_difference`, `UlpReport`, and whatever else more
  than one op file uses) move to one shared file, `tests/golden/compare.zig`, reached by a
  relative `@import` (see the module notes in `AGENTS.md`).
- Move the code; do not rewrite it. Every test keeps its name and its body, apart from the
  imports and the names of helpers that become `pub`.
- While here: the op case header's `output_values` has no named limit (T-050 proposal). It is
  safe today because it is widened to `u64` and then bounded by the buffer. Give it a named
  maximum in `tests/golden/sample.zig` like `case_row_count_max`, refuse a larger value before it
  is used, and test both sides of the bound.

### Acceptance
- `zig build test` passes, and the `tests` metric goes up only by the new bound tests: no test
  is lost or counted twice.
- No op's comparison test is left in `tests/golden/ops_test.zig`, and no op test file defines a
  helper that another op test file also needs.
- Only `tests/golden/` and `build.zig` change.


