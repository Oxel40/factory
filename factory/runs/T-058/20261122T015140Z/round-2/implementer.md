# T-058 round 2 — implementer

## Summary

Round 1's op and tests stand; round 2 changes only the four comments the feedback called false
plus one assertion that makes a fifth claim checkable. All five feedback items are addressed.
`zig build`, `zig build test`, `zig fmt` and every fitness gate pass, and the mutation pass over
the lines changed since `b5403b7c8baf` kills 28 of 28 with no survivors.

## Files changed

- `src/ops/matvec.zig` — doc comment of `matvec` (item 1) and the comment in
  `test "\`x\` one element short and one element long are both refused"` (item 2). No code line
  changed; 388 lines (round 1: 386).
- `tests/golden/ops_test.zig` — "seven significant digits" → "six" (item 3); the iq4_xs
  `rounding` and the `rounding` field's comment (item 5); `largest_relative_difference` now
  returns `.{ largest, compared }` and the bound test asserts the count (item 4).
  1073 lines (round 1: 1069).

Nothing else in the tree is modified: `git status --short` prints exactly

```
 M src/ops/matvec.zig
 M tests/golden/ops_test.zig
```

## Feedback addressed

1. `src/ops/matvec.zig:35-36` now reads "both refused after the row's own price (`row_bytes`) and
   before any of its bytes are read." The price is `try tensor_type_module.row_bytes(...)` at
   `src/ops/matvec.zig:46`, above the two buffer guards at lines 51-52, and no byte of
   `tensor.data` is touched until `dequantize_rows` at line 62 — the order the existing test
   "the buffer guards run before the range guard, and the row price before both" pins.
2. `src/ops/matvec.zig:253-257` now says the crash is what kills the weakening, and it is the
   crash I measured. Re-measured in this round, on a copy of the current tree under `$TMPDIR`
   with `!=` weakened to `<` at the `x`-length guard:

   ```
   error: 'ops.matvec.test.`x` one element short and one element long are both refused' terminated with signal ABRT with stderr:
          thread 2730304 panic: for loop over objects with non-equal lengths
          .../plant2/src/ops/matvec.zig:64:23: 0x1257991 in matvec (main.zig)
   Build Summary: 7/9 steps succeeded (1 failed); 291/292 tests passed (1 crashed)
   ```

   Line 64 is `for (one_row, x) |row_value, x_value| {`; `one_row` is 8 long and the `long`
   fixture 9, so no value is produced. The comment's other claim — that no other input hands
   `matvec` an `x` longer than one row — holds: `matvec` is called only from
   `src/ops/matvec.zig` and `tests/golden/ops_test.zig` (`grep -rln "matvec" src tests --include=*.zig`
   prints `src/ops.zig`, `src/ops/matvec.zig`, `tests/golden/ops_test.zig`,
   `tests/golden/sample.zig`; the last two mention the golden file, not a call), and the only
   over-long `x` anywhere is that test's `long: [9]f32`.
3. `tests/golden/ops_test.zig:842` says "six significant digits", matching `%.6g` at line 847 and
   line 995.
4. The claim is now pinned rather than asserted in prose. `largest_relative_difference` returns
   `struct { f64, u32 }` (line 916, `return .{ largest, compared };` line 927) and the bound test
   carries `try std.testing.expectEqual(one.row_count, measured[1]);` (line 1001), so every row
   of every case must survive the zero skip; the uncheckable
   `assert(compared >= 1); // 16 rows of real weights never all dot to zero` is gone, and the
   comment above the new assertion states what it checks. Its killing power, measured by planting
   `compared += 1;` inside the `if (difference > largest)` branch in a scratch copy:

   ```
   error: 'ops_test.test.the matvec op matches ggml's own rows within the bound its README records' failed:
          expected 16, found 5
   Build Summary: 7/9 steps succeeded (1 failed); 25/26 tests passed (1 failed)
   ```

   The fact itself is also measured directly — a scratch copy printing the helper's two fields per
   case:

   ```
   PROBE q4_k difference=0.042646946267869384 compared=16 row_count=16
   PROBE q6_k difference=0.09388781787200448 compared=16 row_count=16
   PROBE iq3_s difference=0.0325599478673135 compared=16 row_count=16
   PROBE iq4_xs difference=0.027051004843220046 compared=16 row_count=16
   PROBE bf16 difference=0.004789363677546729 compared=16 row_count=16
   ```

5. `.{ .kind = .iq4_xs, .relative_max = 0.027051, .rounding = 5.0e-8 }` (line 854): the five
   entries now share one rule, and the field's comment says that rule —
   `// half the width of the place that `%.6g` rounds to, in relative units`. The measurements
   above sit inside it for all five: 4.63e-8, 1.79e-8, 4.79e-8, 4.84e-9 against 5.0e-8, and
   3.68e-9 against 5.0e-9. (The feedback's "4.84e-10 below the figure" is a factor of 100 off —
   `0.027051004843220046 - 0.027051 = 4.84e-9` — the conclusion is unchanged.)

## Deviations from the plan

None this round. One note about the feedback itself: item 4's quotation does not exist in the
tree, in round 1's tree or in the plan —

```
$ grep -rn "The five cases hold\|helper's own count" tests/ src/ ; echo exit=$?
exit=1
```

The line numbers it cites (921, 926) are the helper's skip and its `assert(compared >= 1)`, and
the substance — the helper checked only `compared >= 1` while the prose claimed all 80 values were
compared — is real, so item 4 was implemented as its second option (pin the count).

Line counts moved past the plan's §6 predictions because of these fixes: `src/ops/matvec.zig` 388
(§6.2 says 386) and `tests/golden/ops_test.zig` 1073 (§6.5 says 1069). The extra lines are the
five-line replacement comment (was three) and the new assertion plus its two comment lines.

## Fitness

```
$ zig build && zig build test --summary all
Build Summary: 9/9 steps succeeded; 292/292 tests passed
$ zig fmt src build.zig            # no changes
$ /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass
```

Full table from that run (all 32 rows `pass`, exit 0); values that moved from round 1 are marked:

```
| fitness function | metric | value | threshold | previous | gate | result |
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.064516129032258 | >= 2 | 2.1140939597315436 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 278 | no_decrease - | 264 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 676 | track - | 639 | no | pass |
| size | loc | 14365 | track - | 13722 | no | pass |
```

`assertion-density` fell from 2.114 to 2.065 (still `>= 2`) because the uncheckable
`assert(compared >= 1)` was replaced by the caller's `expectEqual`, which the density metric does
not count. No line I wrote exceeds 98 columns; the gate's `line_length_max` 100 is the pre-existing
`tests/golden/ops_test.zig:653/668/669`, unchanged since before this round.

Mutation pass, one run with the task base:

```
$ FITNESS_MUTATION_BASE=b5403b7c8baf4335b3a76dd5c34a5100581e45fe /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass
### Mutation: 28 of 28 mutants killed (lines changed since `b5403b7c8baf`)

3 did not compile and count for nothing; 21 s.

No mutant survived.
```

`mutants_survived 0`, `mutants_equivalent 0`; no equivalent-mutant claim is made. This round's
edits are comments, the helper body (excluded from planting as a `/// Test helper:` function) and
test-block lines, so the planted set is the same 28 as round 1.

## Concerns

- The plants that would test round 2's work are hand plants, because the mutation tool does not
  reach test-block lines or the helper: the two measurements above (the `<` weakening crashing,
  and `expected 16, found 5`) are the inputs that kill the weakenings item 2 and item 4 are about.
  If the evaluator wants them permanent, they belong as a `tests/equivalent_mutants.jsonl`-style
  note only in this report — no mutants were planted in the tree.
- `assertion-density` at 2.065 has less headroom than round 1's 2.114. If a later task removes
  more asserts from this area, the 2.0 gate is the first one that would bite.
- The `want == 0.0` skip in the helper stays unreachable (round 1's plant P15); it is inherited
  from `tests/golden/gen/ops.c:380` and now provably inert for these five cases through the new
  `expectEqual`, so it needs no further work.
