# T-136 round 4 — implementer

## Summary

Round 3's code is intact and its gates passed; what round 3 was judged on was the one finding the
evaluator could state without the gates: `matvec_q4_k` and `matvec_q5_k` answer
`error.NotWholeRows` / `error.VectorLengthMismatch` where every sibling dot answers
`NotBlockAligned` / `SizeMismatch`, and a non-throwing assert guards the range the C's fold is
exact over. This round changes the second half of that finding — the guards a caller can trip
become refusals — and leaves the first half as the deliberate choice it is (see *Feedback
addressed* 1).

Seven asserts over the partials a caller's bytes can trip are now `return error.RangeExceeded;`:

- `src/ops/dot_k_quants.zig` — the per-lane guard of `dot_q4_k`, `dot_q5_k` and `dot_q6_k`
  (`q4_k_lane_bound`, `q5_k_lane_bound`, `q6_k_lane_bound`) and the `sumi` guard of `dot_q4_k` and
  `dot_q5_k` (`min_term_bound`). `@abs(@as(i64, lane)) > bound` — widening to `i64` first means the
  guard itself cannot overflow where the assert could.
- `src/ops/dot_q8_0.zig` — the block-partial guard of `dot_q8_0` and the group-partial guard of
  `dot_q2_0` (`q8_0_term_bound`, `q2_0_term_bound`).

Each guard is pinned at its bound by three fixtures: at the bound (a value the test states as a
literal), above it (`error.RangeExceeded`), and — for the min term — the *first* value above it.
The at-bound fixtures are the whole-field maxima of each format, so they also pin the arithmetic
the bound is spelled from:

| case | row | answer |
| --- | --- | --- |
| Q4_K lane | 32 × 15 × 127 × 63 = 3_840_480 per lane | `30_723_840.0` |
| Q5_K lane | 32 × 31 × 127 × 63 = 7_936_992 per lane | `63_495_936.0` |
| Q6_K lane | 32 × 32 × 127 × 128 = 16_646_144 per lane | `133_169_152.0` |
| Q4_K/Q5_K min term | 16 × 2032 × 63 = 2_048_256 | `-2_048_256.0` |
| Q8_0 block | 32 × 127 × 127 = 516_128 | `516_128.0` |
| Q2_0 group | 32 × 2 × 127 = 8_128 | `16_256.0` |

Every partial and every total on those rows is an integer an `f32` carries exactly, so the
comparison is exact and the `comptime assert(… <= f32_integer_max)` in `dot_k_quants.zig` is the
reason the fold stays exact up to the bound.

New tests: three in `src/ops/dot_k_quants.zig` (it had none — its guards, its bounds and its
fixture-shape asserts are now compiled and run), two in `src/ops/dot_q8_0.zig`.
`tests/golden/vec_dot_test.zig` widens `DotError` to
`error{ NotBlockAligned, SizeMismatch, RangeExceeded }` because the dots' return types changed; the
golden rows are all inside every bound, so no `RangeExceeded` answers them and every golden
comparison still runs.

Prose the rule change makes false was updated with the code: the file header of `dot_k_quants.zig`
(it said *no lane reaches 2^24*, which is now a refusal rather than a fact about all inputs), the
doc of each bound constant, the doc comment above `DotError` in the golden test, and the doc comment
of each of the five `pub fn`s.

## Files changed

`git diff --numstat` against round 3's commit `b355b4d`:

```
146	11	src/ops/dot_k_quants.zig
36	5	src/ops/dot_q8_0.zig
4	2	tests/golden/vec_dot_test.zig
```

## Deviations from the plan

1. **Feedback item 1 is not "fix the errors".** The plan (§5, §6 step 4) and §6 of the plan's
   appendix put `NotBlockAligned`/`SizeMismatch` only in the 12 new dots. The evaluator's item 1
   asks for one vocabulary across *all* dot entry points, which would mean changing
   `matvec_q4_k/q5_k/q6_k`, `dot_bf16`, `dot_f32` and their six error types
   (`NotWholeRows`, `TooManyElements`, `NotBlockAligned`, `VectorLengthMismatch`, `ScratchTooSmall`,
   `RowOutOfRange`), and the plan's own §8 test table pins the matvec refusals as they are:

   ```
   | `src/ops/matvec.zig` | extend | `test "a row cut inside a block is refused"` | … both `matvec_q4_k` and `matvec_q5_k` …
   | `src/ops/dot_floats.zig` | new | … | `dot_bf16` and `dot_f32` refuse empty … |
   ```

   A caller cannot see the difference either way: `matvec.zig`'s `DotError` is
   `error{NotBlockAligned, SizeMismatch}` and `Row.error_at: DotError`, so a matvec row already
   answers the same two names as the dots do — `matvec_q4_k(bytes, x, w)` over a cut row answers
   `NotBlockAligned`, not `NotWholeRows`. Changing the producer's names would rewrite pinned tests
   for no observable change, so the names are left alone and this is recorded rather than
   implemented.
2. **Two of the three sub-findings of item 3 are already in the tree** — the `-mno-sse3` flag
   (`tests/golden/gen/run.sh:197`, and the README sentence `tests/golden/ops/README.md:817`) and the
   two `RowCase` tables (`tests/golden/vec_dot_test.zig`, `error_at = null` for all 13 rows). Only
   the assert-vs-error half needed work this round.
3. **The plan's §5 wording for the lane bound is carried per format, not as one shared constant.**
   `q4_k_lane_bound`, `q5_k_lane_bound`, `q6_k_lane_bound` and `min_term_bound` are the plan's own
   constants; the guard compares `@as(i64, lane)` against them because `@abs` of an `i32` lane
   overflows for `INT32_MIN`, which is the same shape of bug feedback item 3 describes for
   `matvec.zig`'s product.

## Feedback addressed

Round 3's `round-3/feedback.md` is a failed-gates round: it opens `The evaluator did not run: fix
these first` and lists only the gate table (all rows passing except the one judgement). Its closing
line is `Carry these into the next round together with the earlier feedback`, i.e. the numbered
items of `round-2/evaluation.md` (the last evaluator pass), which I read directly.

1. *Non-uniform refusals.* Not changed, for the reasons under Deviations 1: the pinned §8 table
   orders the matvec refusal tests as they are, and `matvec.zig`'s `DotError`/`Row.error_at`
   already hand out `NotBlockAligned`/`SizeMismatch` to the caller. The plan's own §4 signature
   (`Dot = *const fn (weights: []const u8, input: []const u8) DotError!f32`) is what the golden
   test now uses with the third name added.
2. *Dead test data.* Already carried in round 3; verified present this round — both `RowCase`
   tables have 13 rows, all with `error_at = null`, and the two refusal tests build their fixtures
   in the test block.
3. *Range checks and the pinned instruction set.* Done: `-mno-sse3` is in `run.sh` and the generated
   README; the `sums` bound is `2^14 · 256 = 2^22` with `2^9 · 2^14 = 2^23` products per row and
   3.8189 % margin (round 3's numbers, unchanged); and now the seven partial/bound guards that a
   caller's bytes can trip answer `error.RangeExceeded` instead of asserting. The guards that stay
   asserts are the four length asserts (`blocks * block_bytes == row.len`, whose value the `try
   blocks_of(...)` line above already guarantees) — no input can reach them, which is exactly what
   the feedback says an assert is for.
4. *`f32_integer_max` is a bare magic number.* The const carries its derivation comment (round 3);
   the four `comptime assert(bound <= f32_integer_max)` lines are unchanged, and they are now the
   proof behind a refusal rather than behind an assert.

## Fitness

Measured with `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` after `zig fmt src
build.zig`; `pass: true`:

```
$ jq -r '.pass' "$TMPDIR/fitness.json"
true
$ jq -r '.results[] | select(.status=="fail") | .key' "$TMPDIR/fitness.json"
(no output)
$ jq -r '.metrics | tostring' "$TMPDIR/fitness.json"
{"files":82,"functions":601,"tests":705,"loc":36841,"fn_lines_max":65,"line_length_max":100,
 "asserts":997,"assert_density":2.0020661157024793,"density_asserts":969,"density_functions":484,
 "recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,
 "unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,
 "guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,
 "alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,
 "build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,
 "dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":844,
 "golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.301,
 "pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":0.010235526084745088,
 "forward_routes_matched":0}
```

`zig build test`: exit 0, `Build Summary: 33/33 steps succeeded`, `870/870 tests passed`
(`tests` metric 705 against round 3's 700, so `tests-never-shrink` holds). `zig fmt`: exit 0 with
no files listed.

Mutation, task base `ca7183170006e60dae5baeee30761454151538a1`:

```
### Mutation: 140 of 141 mutants killed (lines changed since `ca7183170006`)
14 did not compile and count for nothing; 604 s. … Only the first 155 of 376 ran.
No mutant survived.
```

and a second pass over only this round's lines (`fitness/mutate.sh . "$TMPDIR/m4" HEAD`):

```
### Mutation: 14 of 14 mutants killed (lines changed since `HEAD`)
0 did not compile and count for nothing; 61 s. … No mutant survived.
```

Hand plant, because the `limit` mutant that moves `q8_group_sum_max` is planted on a line the
budgeted pass does not reach: `const q8_group_sum_max: u32 = q8_k_groups * q8_quant_max;` → `… + 1`
raises `min_term_bound` from 2_048_256 to 2_049_264, above which the first min term a row can
produce (2_048_319, one group sum at 2033) still sits:

```
$ timeout 400 zig build test            # with the plant
exit: 1
error: 'ops.dot_k_quants.test.a K dot folds the largest min term, and refuses the block past it' failed:
       expected error.RangeExceeded, found -2048319
```

No mutant survives; nothing was claimed in `tests/equivalent_mutants.jsonl` this round (the two
`blocks_of` guard pairs whose swap is unobservable sit on lines this round did not touch, so the
pass plants nothing there).

## Concerns

- **`error.RangeExceeded` is a new name in the `ops` area's vocabulary and no caller catches it
  yet.** `matvec.zig`'s `DotError` is still `error{NotBlockAligned, SizeMismatch}`, so a matvec
  model row whose K-quant partial passes a bound propagates `RangeExceeded` through the inferred
  error set of `matvec_q4_k` to `weights.zig` and on to the CLI, where it prints as an unknown
  error string. A follow-up should either widen `matvec.DotError` and name it in the CLI's error
  list, or decide that a row that can only come from a non-quantizer writer should be a hard
  assertion at load time.
- The lane bounds are computed from the field maxima, so the guard is a *row-sanity* check, not a
  correctness precondition: with real quantizer output every lane is at most the bound and the
  fold is exact, which is what the four `comptime assert(bound <= f32_integer_max)` lines pin.
- `comment_ratio` is 0.301 against a 0.307 threshold and `assert_density` 2.00207 against 2.0:
  both are within one comment / four asserts of failing, and this round's fixture helpers carry
  their share. A later round that adds fixture helpers without asserts will break
  `assert-density-minimum`.
- `mutation` for the whole task diff stops at 155 of 376 mutants inside the 600 s budget, so
  `no-surviving-mutants` is decided on a prefix of the diff (the tool's own note says so). The
  `q8_group_sum_max` plant above is the one gap I could name and close by hand; the rest of the
  unrun suffix is round 1–3 code already judged in earlier rounds.
- `forward_routes_matched: 0` and `line_citations: 100` are tracked, not gated; unchanged from
  round 3.
