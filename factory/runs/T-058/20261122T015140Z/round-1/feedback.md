VERDICT: REVISE

The op is right and the tests are real: I read `src/ops/matvec.zig` line by line and planted 15
mutants of my own in a scratch copy, and every one that changes behaviour was caught. What is
wrong is four comments this change ships — three of them copied verbatim from the plan — that
state orders and outcomes the code does not have. They are the contract M5's kernel authors will
read, and one of them contradicts a passing test in the same change.

1. `src/ops/matvec.zig:35` (doc comment of `matvec`, from `plan.md:385`): "`x` of any other
   length is `VectorLengthMismatch` and a `scratch` shorter than one row `ScratchTooSmall`, both
   refused **before a byte of the tensor is priced**." False: `try tensor_type_module.row_bytes(...)`
   at `src/ops/matvec.zig:46` prices the row *before* both guards at lines 51–52, and this same
   change pins that order — test `the buffer guards run before the range guard, and the row price
   before both` (`src/ops/matvec.zig:288`) and the `TooManyElements` test both pass with the price
   first. Write instead: "both refused after the row's own price and before any of its bytes are
   read." (In this repo "price" is `row_bytes`: `tests/golden/sample.zig:11`, `src/ops/matvec.zig:25`.)
2. `src/ops/matvec.zig:253-255`: "a guard that refused only the short side would answer the long
   vector with row 0's dot, 36.0, and both the second refusal below and the untouched buffer would
   catch that it was taken." Measured, it does neither: with the guard weakened to
   `if (@as(u64, x.len) < row_elements) return error.VectorLengthMismatch;` the call reaches
   `for (one_row, x)` with lengths 8 and 9 and dies —
   `panic: for loop over objects with non-equal lengths`, test
   "`x` one element short and one element long are both refused`" crashed, 266/267 passed. No value
   is produced, and this one test is the only thing that catches that weakening. Say so: the panic
   is what kills it, not the refusal or the `unwritten` buffer.
3. `tests/golden/ops_test.zig:842` (from `plan.md:826`): "written to the **seven** significant
   digits the README prints". The README is printed `%.6g` (`tests/golden/gen/ops.c:699`, quoted
   correctly two lines below at `tests/golden/ops_test.zig:847`), and line 994 of the same file
   says "six significant digits". Six. Fix the sentence so the file stops contradicting itself.
4. `tests/golden/ops_test.zig:~1010` ("The five cases hold 80 exact values and none of them is
   zero, which the helper's own count checks before it returns, so the bound below compares all
   80"): the fact is true — planting `assert(want != 0.0)` in place of the skip at line 921 passes
   267/267, so no exact value is zero — but the helper checks no such thing: it asserts only
   `compared >= 1` (line 926). Either make the comment state what is checked ("the helper asserts
   at least one value survived the skip"), or pin the claim: return `compared` from
   `largest_relative_difference` and `try expectEqual(bound.row_count, compared)` in the loop.
5. `tests/golden/ops_test.zig:862`: the iq4_xs `rounding = 5.0e-7` is the only entry not equal to
   half the width of the last *significant* digit of its figure — under `%.6g` (6 sig digits)
   `0.027051` has its sixth at 10⁻⁷, so the same rule as the other four gives `5.0e-8`. Measured:
   `5.0e-8` keeps 267/267 green (the largest deviation is 4.84e-10 below the figure), so the five
   entries can share one rule. Optional consistency; the current value is not false under the
   "last printed column" reading of line 848.

## Plan conformance

`§6` checks, all measured in the tree: `src/ops/matvec.zig` 386 lines; `src/ops.zig` 36;
`build.zig:103` is the changed `addImport`; `tests/golden/sample.zig:164` is
`pub const Case = struct {`; `tests/golden/ops_test.zig` 1069 lines with 3 new tests; 11 new unit
tests (counted by name, matching §7's list) and 278 tests total. Appendix A is byte-identical to
the plan except the two comment fixes in Deviation 3; Appendices B and C byte-identical; Appendix D
byte-identical from line 837, with a blank line and the two `@import("ops")` consts before it.
Nothing outside `build.zig`, `src/ops.zig`, `src/ops/matvec.zig`, `tests/golden/ops_test.zig`,
`tests/golden/sample.zig` changed; no allocation, no new area, `src/main.zig` untouched.

All five deviations grepped against `plan.md`: D1 real — the Appendix D block is 233 lines and §3
and §6.5 ask for +236 and `wc -l` 1069, and the 3 extra lines are required (deleting the two consts
gives 4 compile errors, plant P9). D2 real — the base header's "`matvec.bin` is the golden of the
one op that `src/ops/` does not have yet" becomes false the moment the op lands. D3 real — both
plan sentences are false, though the replacement for the second is false in a new way (item 2).
D4 no code effect (the prompt ordered the mutation pass, §9 forbade it; it ran at base
`b5403b7`). D5 verified: `zig fmt` dropped one blank line inside Appendix D. No phantom citations.

## Correctness

Guards run in the order §4.1 states; the range chain cannot underflow (`rows_in_data >= first_row`
after guard 5, `>= 1` after guard 6); `first_row + index` cannot overflow behind guard 6;
`@intCast(row_elements)` in the slice is guarded by `ScratchTooSmall` first; the dot is `f64`
product and `f64` total with one `@floatCast`; rows are counted from `tensor.data.len`, never from
`dimensions[1]`; every loop is bounded by `out.len` and `row_elements`. `dequantize_rows`'s own
bounds re-checked at `src/ops/matvec.zig:62` are redundant but harmless. No postcondition loop over
`rows_in_data * row_stride_bytes` was added, as §4.1 requires.

## Mutation and plants (this session)

Tool pass in `round-1/fitness.json`: 31 generated, 3 did not compile, 28 planted, 28 killed, 0
survivors, 0 equivalent claims — so there were no claims to judge, and the gate was informative,
not vacuous. I enumerated them with `analyzer --mutants`: 21 in `src/ops/matvec.zig`, 10 in
`tests/golden/ops_test.zig` — all 10 inside `matvec_sections`, because its `/// Test helper:` line
attaches to the `const MatvecSections` struct above the `fn`, not to the `fn`, so the tool treats
that body as product code. `matvec_operand_a`, `largest_relative_difference` and `untouched` are
excluded, so I planted there by hand. Scratch copy of `src tests build.zig build.zig.zon` under
`$TMPDIR`, baseline 292/292 with a forced recompile, one build per plant:

- P1 hoist `sum` out of the row loop → 5 tests fail. P2 `first_row - index` → `first_row` → 5 fail.
- P3 swap the `.ggml`/`.exact` halves → 3 fail. P4 swap the two arguments of
  `largest_relative_difference` → bound test fails. P5 loosen iq4_xs bound to 0.05 → bound test fails.
- P6 swap `dimensions[0]`/`dimensions[1]` in `matvec_operand_a` → 4 fail.
- P7 whole dot in f32 → the f64 bit asserts panic + exact and bound tests fail. P8 f32 products with
  an f64 total → same (this is the accumulation width the task's second acceptance item rests on, and
  the mutation tool cannot reach it: no operator touches `f64` or `sum`'s initialiser).
- P9 delete the two `@import("ops")` consts → 4 compile errors (Deviation 1 is necessary).
- P10 x-length guard weakened to `<` → 1 crashed (see item 2). P11 iq4_xs rounding 5.0e-8 → passes.
- P12 delete the `want == 0.0` skip → nothing changes; P13 delete `compared += 1;` → compile error;
  P14 skip also drops positives → bound test fails; P15 `assert(want != 0.0)` → passes (no zero).

## Nits (non-blocking)

- None

## Notes

- The three golden-bound `comptime` asserts (`relative_max > 0.0`, `rounding < relative_max/100`)
  only sanity-check the hand-written table; the second implies the first. Not worth a cycle.
- The `want == 0.0` skip in `largest_relative_difference` (line 921) is unreachable on these five
  cases (P15) — inherited from `ops.c:380`, harmless, and pre-existing in shape at the base.
- The layering gate prints "0 violations (30 files)" while §6.4 predicts "one new import edge"; the
  gate counts violations, not edges. Same measure before and after.
