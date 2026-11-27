## T-109: One `Config.validate` that every consumer of a `Config` can rely on
status: in-progress

`Config` is documented as a plain struct a caller may build by hand (`config.zig:33`), but its
range checks run only inside `from_metadata`: the PLE head ranges (`check_ple_head_ranges`), the
PLE lengths and counts, and the three relations of the private `validate`. So every consumer that
indexes an array by a config count, or multiplies counts into a dimension, has to repeat those
guards or panic. T-097's `Binder.derived()` (`src/model/weights.zig`) repeated part of them, and
both nits of its approval are the part it missed. Measured at T-097's base: a hand-built `Config`
with PLE `head_count = 100` panics with `index out of bounds: index 64, len 64`, and
`head_offsets[0] = maxInt(u64)` panics with `integer overflow`. The MoE, DeltaNet and PLE tasks
ahead (T-100 to T-103) all consume a `Config`, so settle this before them.

- Make `pub fn validate(config: *const Config) Error!void` the one place every relation and range
  of a `Config` is checked: the three relations it checks today, plus every check
  `from_metadata`'s helpers make on values after they are read (PLE head count against the array
  lengths, head ranges, ngram size, PLE layer index against `block_count`). Checks of the file's
  shape (a missing key, a wrong type, a value no `u32` holds) stay where they are.
- `from_metadata` calls it last, as now, so a `Config` it returns has passed it.
- `weights.zig`'s binder calls `validate` before `derived()` prices anything, and drops each guard
  of its own that `validate` now covers. It keeps `dimension_range` and `product`: those price a
  tensor, which is the binder's concern.
- Every operating error stays an error; no new `@intCast` on a config count without a guard
  before it.

### Acceptance
- Tests build a `Config` by hand (no GGUF), call `validate`, and get the named error, never a panic,
  for each check: the two measured inputs above, PLE `head_count` one past the arrays, a head
  range whose sum wraps `u64`, a PLE layer at `block_count`, and each of today's three relations.
  A valid hand-built `Config` passes.
- `derived()` on a `Config` that `validate` refuses is never reached in the binder; a test shows
  the binder answering `validate`'s error.
- The two T-097 nits in T-090 (`ple_dim` and `ple_conv_kernel` priced with a bare `@intCast`) are
  fixed by this task; say so in the report, and T-090 drops them.
- Only `src/model/` and `tests/equivalent_mutants.jsonl` change.

