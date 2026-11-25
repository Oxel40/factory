## T-091: One ULP comparison harness for every golden op test
status: in-progress

Refactoring (hotspots and four retros: T-080, T-082, T-083, T-085). Six golden test files each
define their own copy of the same harness: `ulp_order`, `ulp_difference`, `within_ulp_bound`,
a `Report`/`UlpReport` struct and `worst_ulp_difference` (`swiglu_test.zig`, `mrope_test.zig`,
`router_test.zig`, `gdn_step_test.zig`, `dense_attn_test.zig`, `hc_mix_test.zig`, and any
golden test file added since). Each new op copies it again, and with it the same defects: a
`print` behind `if (report.worst_ulp > <op>_ulp_max)` that can never run because an assert or `expect` fires first (T-079, T-080 nits),
and `Report` fields nobody reads (T-086 nit).

Move one copy into `tests/golden/compare.zig`, which already holds `f32_at`, `f32_values`,
`unwritten` and `count_differences` for the whole area:

- `pub fn ulp_difference(made: f32, golden: f32) u32` (with `ulp_order` private or public, as
  the tests need) and `pub const Report = struct { worst_ulp: u32, worst_index: u32,
  differing_elements: u32 }`.
- `pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report`. When it reports
  anything it prints *before* any assertion, so a drifting element is named. The bound is the
  caller's: each test keeps its own `<op>_ulp_max` constant and its comment, and compares
  `report.worst_ulp` against it after the call.
- Each of those files calls these and deletes its copy. A test that pins `worst_index` or
  `differing_elements` keeps pinning it; a test that pins neither does not need to.

Keep every bound, measured literal and expected value unchanged: this task moves code, it does
not re-measure anything.

### Acceptance
- `grep -n 'fn ulp_order\|fn ulp_difference\|fn worst_ulp_difference' tests/golden/` finds only
  `compare.zig`.
- `zig build test` runs the same number of tests or more, and every golden test that failed on a
  flipped golden bit before still fails (the report shows one flipped bit per file, measured in
  a scratch copy).
- Tests in `compare.zig` cover `ulp_difference` across -0.0/+0.0 (1), adjacent floats (1),
  a sign change, and a NaN against a finite value (over two billion).
- `usize_count` does not rise.

