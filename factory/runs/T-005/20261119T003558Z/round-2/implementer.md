# T-005 implementer, round 2

## Summary

Both blocking items from `round-1/feedback.md`, and nothing else. The module's behaviour is
unchanged: one new test case that the shipped implementation already handled, and one assertion
moved onto the range that pins the spare-slot contract instead of the range the read guards already
covered. 17 insertions, 4 deletions, all inside `src/gguf/tensor_info.zig`.

## Files changed

- `src/gguf/tensor_info.zig`
  - test `"a dimension product over element_count_max is refused; the product, not each
    dimension"` (now :477..:488): added the feedback's `wrap` case —
    `{ element_count_max, element_count_max }`, a true product of 2^90, past `u64` rather than
    merely past the limit — expecting `error.TooManyElements` and `cursor.position == 0`.
  - `read_dimensions` (:135): the postcondition loop is now
    `for (dimensions[dimension_count..]) |dimension| assert(dimension == 1);`, with a comment
    saying why that range is independent of the per-read guards.
  - `read_dimensions`' doc comment: "so no arithmetic here can overflow" → "…even when the
    dimensions' true product is far past `u64`", the claim the new case pins. Line rewrapping only
    (max line length stayed 98).

No other file touched; `git status` shows one modified file. No public surface changed, no test
deleted or weakened, no new dependency.

## Deviations from the plan

None new. The round-1 deviations (the plan's `493_297` factor, its non-1 spare slots in
`element_count`'s infos, its `data_start` rounding expectations) stand as reported in round 1 and
were confirmed by the evaluator.

## Feedback addressed

1. **:130, "division before the multiply" untested** — added the case the feedback specified, at
   the place it specified (after the `over_limit` case). Verified in a scratch copy
   (`$TMPDIR/t5mut3`): replacing the cap with the multiply-first form
   (`product *= dimension; if (product > element_count_max) …`) now dies —
   `run test 55 pass, 1 crash (56 total)`, `panic: integer overflow` — while the shipped
   division-before-multiply form returns `error.TooManyElements` and rewinds the cursor to 0,
   which the added `expectEqual(@as(u64, 0), cursor.position)` pins. Before this case the same
   mutant passed all 56 tests.
2. **:134, postcondition loop restates the guard above it** — took the feedback's second option
   and moved it to `dimensions[dimension_count..]` with `== 1`, the slots the reads never touch.
   It fires on `@splat(0)` (scratch copy `$TMPDIR/t5mut2`: 8 crashes) and on any write that
   reached past `dimension_count`; it no longer re-asserts `>= 1` over the slots that
   `if (dimension == 0) return error.ZeroDimension` already refused.

Nits (all marked non-blocking) left as they are, deliberately: the `alignment` precondition is
T-007's task text, outside the paths I may change; `element_count`'s bound stays prose, as the
feedback says is fine today, and no test calls it on an over-limit hand-built info; the two
negative-space asserts at :346 and :381 stay (removing them buys a metric, not a kill); the
`byte_count` zero-row asymmetry is plan-specified and tested at :551.

## Fitness

`zig build` ok, `zig build test` ok (56 tests, none removed), `zig fmt src build.zig` clean,
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**.

| gate | value | threshold |
|---|---|---|
| build_ok | 1 | == 1 |
| test_ok | 1 | == 1 |
| fmt_ok | 1 | == 1 |
| fn_lines_max | 40 | <= 50 |
| line_length_max | 98 | <= 100 |
| assert_density | 2.903 | >= 2.2 |
| recursive_fns | 0 | <= 0 |
| dependencies | 0 | <= 0 |
| parse_errors | 0 | <= 0 |
| tests | 56 | no_decrease (42) |
| usize_count | 0 | no_increase (0) |
| todo_count | 0 | no_increase (0) |
| loc | 2212 | track |

## Concerns

- **The moved postcondition is still behaviour-neutral in the suite.** Deleting it changes no
  test outcome, because no test feeds `read_dimensions` a spare slot that is not 1 — the same
  property the feedback used to judge the old loop. The difference is that it can now fire at all
  (`@splat(0)`, a read past `dimension_count`) while the old one could not. A test could not
  distinguish the two without a death test; if the evaluator prefers the first option, deleting
  it costs one assert and `assert_density` drops to ~2.87, still over the gate.
- **The `wrap` case pins the guard's form, not the limit's value.** It expects `TooManyElements`
  for a product of 2^90; an implementation that refused on a *different* overflow rule would also
  pass it. The `at_limit` / `over_limit` pair above it is what pins the limit itself.
- Unchanged from round 1: `alignment == 0` is a panic here and T-007 must refuse it first (the
  feedback's first nit asks for that in T-007's task text); `byte_count` excludes inter-tensor
  padding until T-009 adds it.
