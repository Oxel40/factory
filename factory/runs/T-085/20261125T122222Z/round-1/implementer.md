# T-085 round 1 — implementer

## Summary

The plan's five changes are in: `src/ops/attention.zig` (Appendix A, the op, its four-name error
set and its six unit tests), the three lines of Appendix B in `src/ops.zig`, `takes_ops = true` on
`build.zig:88`, `tests/golden/dense_attn_test.zig` replaced by Appendix D (two helpers, three
measured constants, three golden tests), and one claimed-equivalent guard-swap appended to
`tests/equivalent_mutants.jsonl`.

Every §6 Check passes as the plan states, except the line counts that my two deviations move
(under `## Deviations from the plan`):

```
$ grep -c usize src/ops/attention.zig
0
$ wc -l src/ops/attention.zig
474 src/ops/attention.zig
$ grep -n dense_attn_test build.zig
88:        .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
$ grep -n attention src/ops.zig
30:const attention_module = @import("ops/attention.zig");
41:pub const attention = attention_module.attention; // one query token, gated
51:    _ = @import("ops/attention.zig");
```

§6 step 5, with a fresh `ZIG_LOCAL_CACHE_DIR`:

```
$ ZIG_LOCAL_CACHE_DIR=$TMPDIR/freshcache ZIG_GLOBAL_CACHE_DIR=$TMPDIR/freshcache zig build test
exit 0
dense attention op case 0: 5910 of 6144 values exact, worst 3 ulps at element 240
dense attention op case 1: 3653 of 6144 values exact, worst 3760 ulps at element 4814
dense attention op case 2: 4115 of 6144 values exact, worst 3985 ulps at element 3179
```

Those three lines are the printed form the plan predicts, and they equal the values the base file
already measures for its own re-derivation of the same cases. The op is bit for bit that
re-derivation in all three cases (`bits_apart(&out, &made) == 0`).

## Files changed

```
$ git status --short
 M build.zig
 M src/ops.zig
 M tests/equivalent_mutants.jsonl
 M tests/golden/dense_attn_test.zig
?? src/ops/attention.zig
$ git diff --numstat
1	1	build.zig
3	0	src/ops.zig
1	0	tests/equivalent_mutants.jsonl
259	0	tests/golden/dense_attn_test.zig
$ git diff --no-index --numstat /dev/null src/ops/attention.zig
474	0	/dev/null => src/ops/attention.zig
$ wc -l src/ops/attention.zig src/ops.zig build.zig tests/golden/dense_attn_test.zig tests/equivalent_mutants.jsonl
  474 src/ops/attention.zig
   52 src/ops.zig
  106 build.zig
 1037 tests/golden/dense_attn_test.zig
    9 tests/equivalent_mutants.jsonl
```

## Deviations from the plan

1. **Appendix A's header sentence is written twice.** plan.md:416 and plan.md:418 are the same
   line,

   ```
   //! One query token's gated dense attention over the keys it has cached.
   ```

   separated by one `//!` at plan.md:417. I kept one copy and the blank `//!` after it. That is the only cut in the file: Appendix A's 474
   fenced lines minus the duplicate line and one separator, plus one line the rewrite in item 4
   adds, lands back at `474 src/ops/attention.zig`, so §6 step 1's `wc -l` still reads 474.
2. **Appendix A's mask-test comment states a value the fixture does not produce.** §7 item 4 and
   Appendix A both say a mask the op ignored "would answer 4.2, not 1" at `out[0]`. Run through the
   op's own arithmetic order with that fixture (`q_pair` {3,1}, `k_four`, `v_four`, `scale` 1,
   `gate` 0) and every mask entry 0, the scores are 5, 5, 6, 9 and the answer is 94.370636:

   ```
   $ zig run $TMPDIR/calc/main.zig
   scores 5 5 6 9 -> out[0] = 94.370636 (bits 42bcbdc4), weights 0.016858736 0.016858736 0.045826793 0.92045575
   ```

   The comment now names the fixture's own numbers and that measurement: the hidden rows "dot to 6
   and 9 where the visible two both dot to 5, and their value rows hold 100 and 200 where the
   visible ones hold 1 and 3, so with every mask entry 0 the first output element is 94.4, not the
   1 this call answers." The masked call's `out[0]` stays pinned at `0x3F80_0000` as before.
3. **Appendix A's boundary-test comment names the wrong query.** It described `k_rows`/`v_rows` as
   "a query of 1, 1 that dots both rows to 1"; the query in that scope is the file-level `q_pair`,
   `{3, 1}`, so the two dots are 3 and 1. Rewritten to the operands that are actually there (rows
   `1, 0` and `0, 1`, values `2, 0` and `0, 4`, dots 3 and 1, rows differing in both operands).
4. **Two inline guard comments restated their guard.** Appendix A had `// the softmax below divides
   by their count` on the `NoCachedKeys` guard (the softmax divides by a sum, not a count) and
   `// every key hidden, see below` on `AllKeysMasked` (nothing is below to see). They now say what
   each guard protects: `// with no key the sum below is 0 and its assert fires` and
   `// every key hidden, or one +inf` — the second names both inputs that make `mask_top`
   non-finite. The error-set docs are unchanged.
5. **Appendix D's padding test read operands it never wrote, so its three literals measured
   uninitialized memory.** `case_operands(0, …)` fills `kv_head_count * n_kv * head_elements` = 512
   values of `k` and `v` for case 0 (`n_kv` is 1), but the padded call is handed
   `k[0 .. kv_values]` / `v[0 .. kv_values]`, 3 584 values: rows 1..6 of both KV heads were read
   from `undefined` slots. Appendix D verbatim, run in `$TMPDIR/t085/scratch` with one added print,
   reproduces the plan's three constants out of those slots:

   ```
   PADDED 5631 2179618277 2430
   ```

   A worst distance of 2 179 618 277 ulps is not a distance between recorded values. The record
   does hold those rows, and the generator says what they are (`tests/golden/gen/dense_attn.c:428-
   429`: "The padding rows of K and V beyond the case's `n_kv` are zeros, not drawn"). So the test
   now copies the seven recorded rows into the buffers before the padded call — with `keys == rows`
   the file's kv-head-major order is already the order the op reads, so it is a straight copy, 8
   added lines — and the three constants are re-measured from the record. The first run of that
   version fails its own pins, which is how the new numbers were read:

   ```
   PADDED 5127 628424783 6010
   expected 5631, found 5127
   .../tests/golden/dense_attn_test.zig:999:5: 0x12521ba in test.the op reads the rows a case declares and not the padding the file records (dense_attn_test.zig)
       try expectEqual(padded_differing_values, padded.differing_values); // pinned to this measurement
   ```

   The file now holds `padded_differing_values = 5_127`, `padded_worst_ulp = 628_424_783`,
   `padded_worst_index = 6_010`; `assert(padded_worst_ulp > dense_attn_ulp_max)` still holds
   (628 424 783 > 3 985). That is the whole line-count difference in the numstat above: 259 added
   against the plan's 251, and `loc` 21 978 against its 21 970.
6. **Two more Appendix D comments overstated what their assert pins.** The constant block said
   "5 631 of the 6 144 values move" — with the recorded padding it is 5 127. The swap test's
   `try expect(swapped.differing_values > 6_000)` was commented "every head of the second group
   moves"; a count above 6 000 of 6 144 says that more than half the values move, hence heads of
   both groups, not every head of one — the comment now says that. And the padding test's "this is
   the refusal of a reader that took the file's width for the case's count" describes no refusal:
   that reader gets an answer, a wrong one. Rewritten accordingly.
7. **Appendix E's reason text is mine, not the plan's.** The plan's line cites "the run that
   planted it left every one of the 408 tests at the same verdict"; the mutation tool prints a
   killed/planted count, not a per-test verdict, so I did not measure that sentence. The claim in
   the file argues the equivalence and states what I did measure — the two guards exchanged by hand
   (restored from a `$TMPDIR` copy, not `git checkout`), `zig build test` at exit 0:

   ```
   zig build test exit with planted swap: 0
   ```

   Its `original`/`mutated` strings carry the comments of item 4, which is what the tool prints for
   those two lines now.

## Feedback addressed

Not applicable — round 1.

## Fitness

`zig fmt src build.zig` changes nothing after the edits. `/home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness"` at 14:15 UTC, after the last edit: **all gates pass**. The rows that move
against the task base:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0418410041841004 | >= 2 | 2.0084745762711864 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 408 | no_decrease - | 399 | yes | pass |
| explicit-int-sizes | usize_count | 135 | no_increase - | 123 | no | warn |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 902 | track - | 844 | no | pass |
| size | loc | 21978 | track - | 21241 | no | pass |
```

`assert_density`, `tests`, `usize_count`, `fn_lines_max` and `line_length_max` are the values §8
predicts; `loc` is 8 higher for the reason in item 5. `usize_count` is `warn`, not a gate, and
`src/ops/attention.zig` holds no `usize` (`grep -c usize` above prints 0).

Mutation, with the round's base:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" fc86e675f77f8812625977b44095b6da9f61a78c
### Mutation: 46 of 47 mutants killed (lines changed since `fc86e675f77f`)

8 did not compile and count for nothing; 138 s.

No mutant survived.
```

The one non-killed mutant is the `NoCachedKeys`/`ScratchTooSmall` guard-swap of §7 item 12, claimed
equivalent in `tests/equivalent_mutants.jsonl` (the tool prints it under "Claimed equivalent").
Before the claim was written the same pass reported it as the single survivor, which is how the
claim was checked rather than assumed.

## Concerns

- The three `padded_*` constants are equalities to a measurement of `tests/golden/ops/dense_attn.bin`
  (as §8 says). After item 5 they measure the record's own zero padding instead of uninitialized
  stack, so a regenerated `.bin` still moves them loudly, but they now mean what the test's prose
  says they mean.
- The `AllKeysMasked` guard fires whenever the mask's maximum is not finite, so it also refuses a
  row masked with `+inf`; the error-set doc names only the all-hidden case, and no fixture feeds a
  non-`-inf` infinite mask value. A `NaN` mask value is not refused at all (`@max` skips NaN), and
  no fixture feeds one either. Left exactly as the plan wrote it — widening the guard is out of
  scope in §9.
- `usize_count` 123 → 135 is the advisory §8 expects; it is all in the new test code, which copies
  the file's existing `usize` style.
- One test binary writes to stderr, so `zig build test` prints `failed command: … --listen=-` while
  still exiting 0 (pre-existing, and the case AGENTS.md warns about). The exit code and the fresh-
  cache summary above are what I read.
