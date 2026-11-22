VERDICT: APPROVE

Round 2 touches only the four false comments the feedback named, the one helper signature that
makes a fifth claim checkable, and one constant. Every feedback item is addressed, each fix is a
claim I re-measured in a scratch copy, and no product line changed since round 1, where 15 hand
plants had already failed on the op itself.

## Feedback addressed (all five, re-measured this round)

1. `src/ops/matvec.zig:35-36` now says "both refused after the row's own price (`row_bytes`) and
   before any of its bytes are read". True, and pinned: `try tensor_type_module.row_bytes(...)`
   sits at lines 46-48, the two buffer guards at 51-52, and the first read of `tensor.data` at
   `dequantize_rows`, line 62. I moved those two guards above the price in a scratch copy and two
   tests fail — `expected error.NotBlockAligned, found error.ScratchTooSmall` and `expected
   error.TooManyElements, found error.VectorLengthMismatch` (265/267) — so the order the comment
   states is what the suite holds.
2. `src/ops/matvec.zig:253-257` now names the crash as the killer. Re-measured: weakening the
   guard at line 51 to `<` gives `panic: for loop over objects with non-equal lengths` at line 64
   and `266/267 tests passed (1 crashed)`. One exception to the sentence, see the nit.
3. `tests/golden/ops_test.zig:842` reads "six significant digits", matching `%.6g` at line 847
   (I read `tests/golden/gen/ops.c:699` myself: its last format segment is `` "`%.6g` ``" followed by `\n`) and line 994. The
   README's five figures (`tests/golden/ops/README.md:76-80`) match the table constants.
4. Pinned, as the feedback's second option: the helper returns `.{ largest, compared }`
   (`tests/golden/ops_test.zig:916,927`) and the caller carries
   `try std.testing.expectEqual(one.row_count, measured[1]);` (line 1001). The uncheckable
   `assert(compared >= 1)` is gone. Killing power measured: moving `compared += 1;` inside the
   `if (difference > largest)` branch fails with `expected 16, found 5`.
5. iq4_xs `rounding` is now `5.0e-8`, so all five entries follow the field's stated rule (half the
   place `%.6g` rounds to): 0.0426469, 0.0938878, 0.0325599, 0.027051 lie in [0.01, 0.1) → 10⁻⁷;
   0.00478936 in [0.001, 0.01) → 10⁻⁸. The measured deviations sit inside: 4.63e-8, 1.79e-8,
   4.79e-8, 4.84e-9 against 5.0e-8, and 3.68e-9 against 5.0e-9. The constant is load-bearing from
   below too: setting iq4_xs to `5.0e-10` fails with `matvec iq4_xs: ggml differs by
   0.027051004843220046, the bound is 0.027051`.

## Plan conformance

Product diff since `86715f4` is comments plus the helper/caller lines above; `src/ops.zig`,
`build.zig`, `tests/golden/sample.zig` and every golden file are untouched since round 1, where
Appendices A-E were verified byte-identical and every §6 check was measured. Nothing outside
`build.zig`, `src/ops.zig`, `src/ops/matvec.zig`, `tests/golden/ops_test.zig`,
`tests/golden/sample.zig` changed; no new test, no new area, no allocation, `src/main.zig`
untouched. `tests/equivalent_mutants.jsonl` has an empty diff, matching `mutants_equivalent 0` —
no claim to judge.

Round 2's own deviations are the plan lines feedback items 3-5 ordered changed — `plan.md:826`
("seven significant digits"), `plan.md:832` (the `rounding` field comment), `plan.md:838`
(`.rounding = 5.0e-7`), `plan.md:899` (the `f64` return) and `plan.md:910`
(`assert(compared >= 1)`) — and the §6 line predictions move as a result: `plan.md:180` predicts
`386 src/ops/matvec.zig` (actual 388) and `plan.md:192` predicts `1069 tests/golden/ops_test.zig`
(actual 1073). I grepped each of those six plan lines; all exist and say what the report claims.
The report's heading calls this "Deviations from the plan: None this round" and then discloses the
line counts, so the record is confusing but not false in substance. See Notes.

## Correctness (re-read, unchanged code)

Guard chain unchanged from round 1: `row_elements == 0` before the divide, `row_bytes` priced
before the buffer guards, `first_row > rows_in_data` then `rows > rows_in_data - first_row`
(no underflow, no overflow behind them), rows counted from `tensor.data.len`, one-row window
reused, `f64` products and `f64` total with a single `@floatCast`. No loop unbounded, no
allocation, errors not assertions. The new count assertion is not a restatement of the guard
above it: it compares the header's `row_count` with a count of values the helper's zero skip
left, which is a fact about the fixture.

## Mutation (this session)

The tool's pass (`round-2/fitness.md`) planted 28 of 31 generated (3 rejected by the build),
killed 28, 0 survived, 0 equivalent claims — informative, but the same 28 as round 1, because this
round's product edits are comments and its real changes sit where the tool does not plant (a
`/// Test helper:` body and test-block lines). So the evidence for this round is hand plants: a
copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR`,
baseline `292/292 tests passed`, one plant per command. 4 planted, 4 killed:

- P1 `x.len != row_elements` → `<` → 1 crashed, `panic: for loop over objects with non-equal
  lengths` (kills the item-2 comment's claim if it were false).
- P2 buffer guards moved above the `row_bytes` price → 2 tests fail (kills item 1's rewritten
  order claim).
- P3 `compared += 1` into the max branch → `expected 16, found 5` (shows line 1001 is not inert).
- P4 iq4_xs `rounding` 5.0e-8 → 5.0e-10 → bound test fails (shows the table constant is tight).

## TigerStyle

100-column limit: longest added line 99. `fn_lines_max` 48. Comments explain why and describe the
code as it is; `no-history-comments` 0, and the new comments name no task, round or mutant id.
`assertion-density` 2.065 (the removed `assert` was replaced by an assertion the density metric
does not count, which is the right trade: the replacement can actually fail).

## Nits (non-blocking)

- `src/ops/matvec.zig:256-257`: "No other input in the suite hands `matvec` an `x` longer than one
  row" is false as written — `matvec(&made, empty_row, 0, &short_x, &empty)` at
  `src/ops/matvec.zig:318` hands a 7-element `x` to a tensor whose rows hold 0 elements. The
  conclusion survives, so state that instead: no other input *reaches the length comparison* with
  a long `x`, because that call is answered `NotWholeRows` at line 40, before line 51. Suggested
  wording: "No other input in the suite reaches that comparison with an `x` longer than one row -
  the zero-element row case is refused as `NotWholeRows` first - so this test's crash is what
  kills the weakening."

## Notes

- The plan's §4.3 table (`plan.md:141-145`) states the `|measured − figure|` column wrong by
  10-1000×: it lists 4.63e-11, 1.79e-9, 4.79e-9, 4.84e-10, 3.68e-10 for values that are actually
  4.63e-8, 1.79e-8, 4.79e-8, 4.84e-9, 3.68e-9 (the implementer's PROBE lines and my own bound-test
  failure agree). The code and this round's report carry the right numbers; the plan's column is
  stale, and it is the origin of round 1 feedback's "4.84e-10". Worth knowing before a future task
  copies the plan's table instead of measuring.
- iq3_s sits at 4.79e-8 against a 5.0e-8 tolerance, 4% headroom. That is intended tightness (the
  README figure is `%.6g`), not slack, but regenerating `matvec.bin` with different data would
  break it; a regeneration task must re-measure all five entries, not reuse them.
- The count assertion proves no *computed* value of `rows` is zero; equality between `rows` and the
  golden exact half is pinned in the sibling test two above it, so the file's claim "no exact value
  these five cases hold is zero" rests on both tests together. Accurate in context, so not a nit.
- The helper's `struct { f64, u32 }` return is read positionally (`measured[0]`, `measured[1]`);
  named fields would read better. A cycle for taste, so left as an observation.
- The round-2 report's pasted fitness table differs from the round's own `fitness.md` in two
  trend rows (`fuzz_edges` 676 vs 641, `loc` 14365 vs 14364): it is a paste of the implementer's
  own run, not of the harness run. Every gate row and threshold matches.
