## T-094: Explicit integer sizes in the golden test files
status: in-progress

`usize_count` went from 0 to 189 in five tasks (T-082 to T-086), all of it in
`tests/golden/gdn_step_test.zig`, `tests/golden/dense_attn_test.zig` and
`tests/golden/hc_mix_test.zig`, copied from one file to the next. `src/` has none. TigerStyle prefers explicitly sized integers, and `usize` belongs only
where std forces it at an API boundary. `explicit-int-sizes` is now a gate (`no_increase`), so
this task brings the count back down and keeps it there.

Replace each `usize` in those files (and in any golden test file added since) with `u32` or
`u64`, whichever the value's range calls for, and convert with `@intCast` at the one place a
slice index or std API needs `usize`. Do not change any value, bound or expected result.

### Acceptance
- `usize_count` is 0, or each remaining site is listed in the report with the std API that forces
  it.
- `zig build test` passes with the same test count.

