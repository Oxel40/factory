# T-136 round 3 — implementer

## Summary

Round 2's only failing gate was `no-surviving-mutants`:
`src/ops/vec_dot_k_quants.zig:311 limit` (`const f16_zero: u16 = 0x0000; // f16 0.0` →
`const f16_zero: u16 = 1; // f16 0.0`). No input in the tree read `f16_zero` as a value, so no
mutant could be told apart. I added the fixtures that read it, plus the two unit fixtures the
round-1 evaluation still held open, in one file: three new test blocks and two new asserts in
existing blocks in `src/ops/vec_dot_k_quants.zig` (+88/-2). No product line moved: every changed
line is in a `test` block or is a test-only constant/doc comment.

What the new fixtures pin:

- `test "a K-quant block subtracts dmin times the sums the Q8_K row stores for its groups"` —
  a hand-built scale/min table (`.{ 0x01, 0x01, 0x01, 0x01, 0x7F, 0x7F, 0x7F, 0x7F, 0xF1, 0xF1,
  0xF1, 0xF1 }`) that answers scale 1 and min 63 in all eight sub-blocks, against a Q8_K block
  whose stored group sums are 100 and 50: `-18470.0` for Q4_K and for Q5_K (430.0 of lanes minus
  `dmin 2.0 * 9450`), and `430.0` for the same bytes with `dmin = f16_zero`. That last assert is
  the one that reads `f16_zero`, and it is what kills the survivor.
- `test "a block's eight lane sums are kept apart and begin again at every block"` — the §7
  lane fixture (`plan.md:147-150`): a saturated two-block Q4_K row (every code 15, every Q8_K
  quant 127, scales 63/62/61/60 and 15/14/13/12, so every lane's `aux32` is the same 2286000)
  with `d` 1.1 and 0.9, asserting `36567072.0`.
- Q5_K and Q6_K each get a two-block row whose first block stores nothing, so the last block —
  Q6_K's 208-byte super-block, the widest of the three — has to be reached: `101.0` and `3.0`.
- `sums_zero`, the 16 zero group sums of an all-zero Q8_K block, used by both tail rows.

## Files changed

```
$ git diff --numstat HEAD            # round 3, against the round-2 commit
88	2	src/ops/vec_dot_k_quants.zig
$ git diff --numstat 797251a97c4bea0f08492364619819bc26f1af93   # the whole task
15	0	src/ops.zig
199	0	src/ops/vec_dot_float.zig
581	0	src/ops/vec_dot_k_quants.zig
291	0	src/ops/vec_dot_q8_0.zig
1	1	src/quant/float.zig
2	2	src/quant/k_quants.zig
3	0	tests/equivalent_mutants.jsonl
115	0	tests/golden/matvec_test.zig
(plus the factory/runs/T-136/… journals, which the orchestrator writes)
```

Plan §3's file table is covered by the task diff above; `tests/equivalent_mutants.jsonl` is
unchanged this round (the three claims from round 2 still hold; the pass planted two of them).

## Deviations from the plan

1. `plan.md:151-153` — "sizes: an odd-length row, and a row/input block count that disagrees …
   each answered by the assert firing under `std.testing.expectPanics`". Zig 0.17 has no
   `expectPanics`: `grep -c "pub fn expectPanics" /usr/lib/zig/std/testing.zig` prints `0`. Round
   2's fork-based `dot_refuses` (a child that returns instead of dying reports 0) stands and is
   the closest correct thing; it reaches all ten size asserts in the three new files.
2. `plan.md:154-155` is wrong arithmetic, and this is the correction round-1 item 4 asked for
   (round 1's Deviation 5 named three fixture expectations the plan never wrote —
   `grep -nE "75|14\.0|140\.0|4200|120\.0|70 quants" plan.md` exits 1 and prints nothing). What
   the plan does write:

   ```
   $ sed -n '154,155p' plan.md
   - the Q2_0 code order: the four 2-bit codes map to -1, 0, +1, +2 against a Q8_0 row of 1s, so the
     row of codes `00 01 10 11` sums to 3 quants; a bias of 8 (the older Q2_0 layout) answers -10.
   ```

   Codes 0,1,2,3 stand for -1, 0, 1, 2 and sum to **2** quants, not 3; and the shipped test
   (`src/ops/vec_dot_q8_0.zig:189` and `:195`) answers `2.0` and `-64.0` (a block of 0x00 code
   bytes is 64 elements of -1 against a row of 1s). Nothing in the tree answers 3 or -10.
3. `plan.md:147-150` asks for "a fixture where only the 8-lane split of `sums`/`aux32` gives the
   recorded value — the negative case is that an accumulator carried across blocks instead of reset
   per block moves the answer". The fixture and *both* negative variants are pinned, and both
   numbers in its comment are measured by planting the variant, not by arithmetic (see Fitness).

## Feedback addressed

Round-2 feedback failed one gate; the round-1 evaluation's four items were carried forward.

1. **Gate `no-surviving-mutants`, `vec_dot_k_quants.zig:311` limit** — killed. The new dmin test's
   third assert passes `f16_zero` as the block's min, so `f16_zero = 1` moves the answer. Planting
   that exact mutant and running `zig build test`:

   ```
   error: 'ops.vec_dot_k_quants.test.a K-quant block subtracts dmin times the sums the Q8_K row stores for its groups' failed:
          expected 430, found 429.99945
   ```

   The tool's own pass over this round's diff planted 72 mutants and reports `No mutant survived.`
2. **Round-1 item 1 (per-file unit fixtures in `vec_dot_k_quants.zig`)** — the file now has eight
   test blocks (`grep -n 'test "'`): the code-width asserts, the hand-built one-block dots for
   Q4_K/Q5_K/Q6_K with scales 1.0, Q4_K's tail/head three-block rows and its three-scale total
   (round 2), the Q5_K and Q6_K two-block tail rows (new), the dmin/min-term test (new, covering
   Q4_K and Q5_K) and the lane fixture (new).
3. **Round-1 item 2 (size asserts reached)** — done in round 2 and re-verified in the tree this
   round: `dot_refuses` tests at `src/ops/vec_dot_float.zig:129`, `src/ops/vec_dot_q8_0.zig:267`
   and `src/ops/vec_dot_k_quants.zig:563` (the last one per K-quant dot: a row one byte past a
   whole block, an input one Q8_K block too few, and one too many). Deviation 1 above is the only
   gap, and it is the plan naming a std function that does not exist.
4. **Round-1 item 3 (the golden negative test)** — done in round 2, present:
   `tests/golden/matvec_test.zig:589` "no matvec vec_dot row answers the exact dot of the same
   row", with the per-format count asserted.
5. **Round-1 item 4 (Deviation 5)** — corrected in Deviation 2 above.
6. **Nit `vec_dot_float.zig:103-105` (an assert repeating line 100)** — fixed in round 2 and
   re-read this round: the second assert is now the reversed-byte case,
   `dot_f16(&.{ 0x40, 0x00 }, &.{ 0x3C, 0x00 })` against `@bitCast(@as(u32, 0x2D70_0000))`.
7. **Nit `vec_dot_k_quants.zig:2-3` (a caller not in the tree)** — fixed in round 2 and re-read:
   line 2 now says "a caller would hand these a row of the input quantized by `quant/q8_k.zig`".

## Fitness

```
$ zig build && zig build test      # after the last plant was reverted
EXIT=0                             # re-run at report time, also exit 0; a fully cached run
                                   # prints nothing at all, and one that re-runs the test steps
                                   # prints only the advisory lines named under Concerns
$ zig fmt src build.zig            # changed nothing outside my edits
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` prints `### Fitness: all gates pass`, with
the changed and boundary metrics:

```
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0020964360587 | >= 2 | 2.008695652173913 | yes | pass |
| tests-never-shrink | tests | 713 | no_decrease - | 691 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.302 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 847 | track - | 844 | no | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| size | loc | 36821 | track - | 35617 | no | pass |
```

That run printed `mutation_ok -`: without `FITNESS_MUTATION_BASE` the mutation gates did not run,
so I ran the pass my prompt gives, against the task base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 797251a97c4bea0f08492364619819bc26f1af93
### Mutation: 70 of 72 mutants killed (lines changed since `797251a97c4b`)

9 did not compile and count for nothing; 603 s. 44 of the lines are in `/// Test helper` functions,
which are never mutated (`src/ops/vec_dot_float.zig` 10, `src/ops/vec_dot_k_quants.zig` 16,
`src/ops/vec_dot_q8_0.zig` 18): only a hand plant tests them. Only the first 81 of 226 ran.

No mutant survived.
```

`mutation.json`: `mutants_generated 226, mutants_truncated true, mutants_planted 72, mutants_killed
70, mutants_survived 0, mutants_equivalent 2, mutants_invalid 9, mutation_score 1`. The two
equivalent claims that were planted are the round-2 pair at `:147` (`q6_ql_at` is 0); the
`q6_scale_max` claim at `:69` was not reached by this truncated pass and its claim stays in
`tests/equivalent_mutants.jsonl`.

Because the tool plants nothing on `assert` lines or inside `test` bodies, and skipped 44
test-helper lines, I hand-planted the three variants the new fixtures claim to separate. Each
plant went into the worktree file, `zig build test` ran, and the file was restored from
`$TMPDIR/orig_kquants.zig` (not `git checkout`), with the last run green:

```
plant 1  sed 's/^const f16_zero: u16 = 0x0000; \/\/ f16 0.0$/const f16_zero: u16 = 1; \/\/ f16 0.0/'
         311:const f16_zero: u16 = 1; // f16 0.0          zig build test -> EXIT=1
error: 'ops.vec_dot_k_quants.test.a K-quant block subtracts dmin times the sums the Q8_K row stores for its groups' failed:
       expected 430, found 429.99945

plant 2  vec_dot_k_quants.zig:265 `sums[lane] += d * …` -> `sums[0] += d * …`   EXIT=1
error: 'matvec_test.test.the eight vec_dot ports write ggml's half of their matvec cases bit for bit' failed:
       expected 3200304578, found 3200304580
error: 'ops.vec_dot_k_quants.test.a block's eight lane sums are kept apart and begin again at every block' failed:
       expected 36567070, found 36567064

plant 3  aux32 carried across blocks instead of reset per block (acc[lane] += block's lanes,
         then the carried array is scaled by this block's d)                       EXIT=1
error: 'ops.vec_dot_k_quants.test.the last K-quant block of a row is dotted and each block keeps its own scale' failed:
       expected 43, found 129
error: 'ops.vec_dot_k_quants.test.a block's eight lane sums are kept apart and begin again at every block' failed:
       expected 36567070, found 53024484
```

So the two numbers in the lane fixture's comment ("all sixteen into one accumulator … answers
36567064.0, and a lane sum carried … answers 53024484.0") come from those two planted runs, and
the evaluator's round-1 plant of `sums[lane]` → `sums[0]` — which round 1 caught only in the
golden test — now fails a unit test as well. Restoring and re-running: `zig build test` exit 0.

## Concerns

- The 600 s budget truncated the pass: 81 of 226 generated mutants were considered, 72 planted.
  Round 2 planted 151, so this pass did not necessarily re-plant `:311`; the kill is pinned by the
  plant-1 paste above, and the round's own run (which reached 151) should now kill it.
- The runner prints an f32 with eight digits: the lane assert's literal is `36567072.0` and the
  plant logs print `expected 36567070`. The literal, not the print, is what the test compares; the
  clean tree passes it.
- `zig build test` on a green tree still prints advisory lines — `failed command:` for test steps
  and golden `N ulps from` notes, and inside the fork-based refusal fixtures
  `expected error.TooManyExperts, found void` and `expected 1, found 2` appear in the green log
  too (6 matches). They are not failures: the exit code was 0 and no
  `error: '<test>' failed:` line appears.
- `assert_density` sits at 2.0020964360587 against a floor of 2.0 and did not move with my 88
  added lines; `line_length_max` sits at the 100 ceiling, unchanged, and
  `awk 'length > 100' src/ops/vec_dot_k_quants.zig` prints nothing. Nothing else in this task
  should add code lines without asserts.
