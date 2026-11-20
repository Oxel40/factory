# T-048 round 2 — implementer

## Summary

Round 1's edit set is unchanged; this round adds the three boundary/order inputs the evaluation
named, all in `tests/golden/dequantize_test.zig`, and nothing else. No `src/` line changed this
round (`git diff --stat` below). The suite is the same 8 golden-file tests — no test declaration
was added, moved or weakened — and the fitness table is unchanged except `loc`.

```
$ git diff --numstat HEAD -- src tests build.zig build.zig.zon
21	0	tests/golden/dequantize_test.zig
```

## Files changed

- `tests/golden/dequantize_test.zig` (+21, −0):
  - in "a file that stops inside a sample is refused, not read past its end", after the existing
    `elements = 0`, `byte_count = 0` case: a second empty case with `byte_count = 8` expecting
    `EmptySample`, and a third case — the same empty header with type id 0 (F32, a walked golden
    format) — expecting `TypeMismatch`;
  - in "a file with more samples than the limit is refused, not walked to its end", after the
    six-sample `samples_f16 ++ samples_f16` case: `const quad = samples_q4_k ++ samples_q4_k;`
    (74 816 bytes, four well-formed samples) expecting `SampleCountTooLarge`. The six-sample case
    is kept.

## Deviations from the plan

None new. The plan's §10 appendix is still what the tree holds (plus round 1's one declared
deviation line, `src/quant/k_quants.zig:649`); the three additions here come from
`round-1/feedback.md`, which post-dates the plan. As feedback item 3 instructs, I added **no** case
for the plan's claim that the empty guard runs "before the element limit": `elements == 0` and
`elements > element_count_max` cannot both hold, so that ordering has no input.

## Feedback addressed

1. **`SampleCountTooLarge` boundary unpinned** (`>` and `== sample_count_max + 1` survived). Added
   the four-sample input. Verified in scratch copies of this tree, one mutant each; both now fail
   in that test with the walk returning a `Walk` instead of refusing:

   `walked.samples > sample_count_max` (`zig build test`, exit 1):
   ```
   +- run test 7 pass, 1 fail (8 total)
   error: 'dequantize_test.test.a file with more samples than the limit is refused, not walked to its end' failed:
          expected error.SampleCountTooLarge, found .{ .samples = 4, .elements = 16384 }
              try std.testing.expectError(error.SampleCountTooLarge, check_file(quad, .q4_k, true));
   ```
   `walked.samples == sample_count_max + 1` (exit 1) — same two lines:
   ```
          expected error.SampleCountTooLarge, found .{ .samples = 4, .elements = 16384 }
              try std.testing.expectError(error.SampleCountTooLarge, check_file(quad, .q4_k, true));
   ```
   The six-sample case stays, and it is what pins the guard firing at 3 rather than later: with
   `>` it is the *only* input that refuses at all.

2. **`EmptySample` guard survives weakening to `elements == 0 and byte_count == 0`.** Added the
   `elements = 0`, `byte_count = 8` case; its comment states what the weakened guard answers, and
   that is measured. Weakened guard, fresh copy, exit 1:
   ```
   +- run test 7 pass, 1 fail (8 total)
   error: 'dequantize_test.test.a file that stops inside a sample is refused, not read past its end' failed:
          expected error.EmptySample, found error.ByteCountMismatch
              if (byte_count != block_bytes) return error.ByteCountMismatch;
   ```
   `:286-288` (the 0/0 pair) is kept, as asked — its comment's counterfactual, a `Walk` of one
   empty sample, needs that pair.

3. **Empty guard movable above the type check.** Added one input tripping both: 16-byte header,
   type id 0 (F32, foreign to the `.f16` asked for but walked as its own golden file), `elements =
   0`, `byte_count = 0`, expecting `TypeMismatch`. With `if (elements == 0) return
   error.EmptySample;` moved above `if (kind != expected) return error.TypeMismatch;`, exit 1:
   ```
   +- run test 7 pass, 1 fail (8 total)
   error: 'dequantize_test.test.a file that stops inside a sample is refused, not read past its end' failed:
          expected error.TypeMismatch, found error.EmptySample
              if (elements == 0) return error.EmptySample;
   ```
   I planted no further mutants; running them is the evaluator's job.

## Fitness

`zig build && zig build test` exit 0; a green run prints no mismatch lines:

```
$ zig fmt --check src tests build.zig; echo $?
fmt exit 0
$ ZIG_LOCAL_CACHE_DIR="$TMPDIR/lc5" zig build test > "$TMPDIR/t_r2c.log" 2>&1; echo $?
test exit 0
log lines: 0
mismatch lines: 0
$ grep -c '^test ' tests/golden/dequantize_test.zig
8
$ grep '^+' <diff> | awk '{print length-1}' | sort -n | tail -1   # longest added line
98
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit3"` — exit 0, **all gates pass**:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1964285714285716 | >= 2 | ... | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 202 | no_decrease - | 201 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| size | loc | 10580 | track - | 10507 | no | pass |
```

`line_length_max` is still 100: the only lines over 98 in the golden file are `:32` and `:218`,
both pre-existing at the task base. `tests` stays 202 (no declaration added or removed); `loc`
moved 10559 → 10580, the 21 added test lines.

## Concerns

- The `quad` case adds a 74 816-byte comptime array to the test binary (the `doubled` f16 case
  already adds 98 484). No gate measures binary size; worth knowing if these fixtures grow again.
- The fourth survivor from round 1 — the walk test's `false` at `check_file(file.bytes, file.kind,
  false)` flipped to `true` — is left as the evaluation judged it: equivalent for tests, because
  nothing in the suite can read the binary's stderr. I added no test for it.
