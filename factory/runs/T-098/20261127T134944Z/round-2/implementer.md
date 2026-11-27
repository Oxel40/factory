# T-098, round 2 — implementer

## Summary

All three feedback items are addressed, and nothing else in the tree changed.

1. `src/ops/l2_norm.zig:106-108` — the counterfactual comment now carries the bits a run of that
   variant prints. The line now reads:

   ```zig
   // Dividing that sum by a count of 5 while the epsilon and the row scale keep 4 leaves a mean
   // of 6.0 (0x40C0_0000), a scale of 0.40824828 (0x3ED1_05EB) and a last element of 0.81649655
   // (0x3F51_05EB), not the pinned 0.73029673 (0x3F3A_F4BA).
   ```

   Measured by running the variant (`sum_squares / @as(f64, 5.0)` with `epsilon / n` and
   `row_scale` still at `n = 4`) in a copy of the tree under `$TMPDIR` — a temporary `test` block
   printing the values, which lives only in that copy, never in the worktree. Its output:

   ```
   PROBE div5 mean 40c00000 6
   PROBE div5 scale 3ed105eb 0.40824828
   PROBE div5 last 3f5105eb 0.81649655
   PROBE div5 first 3e5105eb 0.20412414
   PROBE pinned mean 40f00000 7.5
   PROBE pinned 3e3af4ba 0.18257418
   PROBE pinned 3ebaf4ba 0.36514837
   PROBE pinned 3f0c378c 0.5477226
   PROBE pinned 3f3af4ba 0.73029673
   ```

   So the mean is 6.0 exactly (`0x40C0_0000`), the scale is `0x3ED1_05EB` = 0.40824828 (not the
   0.4 the plan and round 1 printed), and the last element is `0x3F51_05EB` = 0.81649655 (not
   0.8 / `0x3F4C_CCCC`). The pinned fourth element is `0x3F3A_F4BA` = 0.73029673; the pattern
   `0x3FE4_F92E` round 1's sentence pointed at appears nowhere in the file, and neither does
   plan.md:414's pair — `sed -n '413,414p'` prints

   ```
       // Out of order for a row that divides its sum by the wrong count: with the sum of 30 divided by
       // 5, the mean is 6 and the last element answers 0x3F2D_166C, 0.6776.
   ```

   That mutant is pinned by the existing range assert on the next line; hand-planting
   `sum_squares / @as(f64, 5.0)` in the copy fails four tests, the row-of-four one among them:

   ```
   error: 'ops.l2_norm.test.a row of four is normalized on the length of four' failed:
          expected 1044051130, found 1045497323
   Build Summary: 27/29 steps succeeded (1 failed); 668/669 tests passed (1 failed)
   ```

2. `src/ops/l2_norm.zig:112-125` — a new test, `each element takes the norm's scale before the
   row scale`, pins the order of the two multiplies and their non-fusion on the row `{2, 3, 6}`
   with `epsilon_model`. Pins: `0x3E92_4924, 0x3EDB_6DB7, 0x3F5B_6DB7`, measured on this tree:

   ```
   PROBE assoc_real 3e924924
   PROBE assoc_real 3edb6db7
   PROBE assoc_real 3f5b6db7
   PROBE assoc_swap 3e924924
   PROBE assoc_swap 3edb6db6
   PROBE assoc_swap 3f5b6db6
   PROBE assoc_fused 3e924924
   PROBE assoc_fused 3edb6db6
   PROBE assoc_fused 3f5b6db6
   PROBE mean 4182aaab 16.333334
   PROBE scale 3e7d5fd1 0.24743582
   PROBE row_scale 3f13cd3a 0.57735026
   ```

   Both hand plants — the feedback's `out[index] = (value * row_scale) * scale;` and the fused
   `out[index] = value * (scale * row_scale);` — are now killed in the copy (each plant restored
   from the worktree before the next):

   ```
   error: 'ops.l2_norm.test.each element takes the norm's scale before the row scale' failed:
          expected 1054567863, found 1054567862
   Build Summary: 27/29 steps succeeded (1 failed); 668/669 tests passed (1 failed)
   PLANT_SWAP_EXIT 1
   ```

   ```
   error: 'ops.l2_norm.test.each element takes the norm's scale before the row scale' failed:
          expected 1054567863, found 1054567862
   Build Summary: 27/29 steps succeeded (1 failed); 668/669 tests passed (1 failed)
   PLANT_FUSED_EXIT 1
   ```

   (1054567863 = 0x3EDB_6DB7, found 1054567862 = 0x3EDB_6DB6: the second element is where the
   three spellings first part.)

3. `src/ops/ple_gate.zig:46` — `ggml_sign` → `ggml_sgn`. The one token; the file's other three
   mentions (`:12`, `:40`, `:65`) already said `ggml_sgn`, and `grep -rn 'ggml_sign' src tests`
   now returns nothing. Checked against the reference: `sed -n '1231p'
   /home/erik/Documents/gits/Strata/third_party/llama.cpp/src/models/qwen4exp.cpp` prints

   ```
       ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
   ```

   and `grep -rn 'ggml_sign' src/models/qwen4exp.cpp` there returns 0 lines.

## Files changed

`git diff --numstat HEAD` (round 2 against the round-1 commit):

```
18	2	src/ops/l2_norm.zig
1	1	src/ops/ple_gate.zig
```

`git diff --numstat c1097f3 -- src tests bench build.zig build.zig.zon` (the whole task, limited to
the allowed product paths; the same command without that limit also lists the run's own
`factory/runs/T-098/...` journal files, which are the orchestrator's, not mine):

```
14	0	src/ops.zig
183	0	src/ops/delta_net_gates.zig
181	0	src/ops/l2_norm.zig
181	0	src/ops/norm_gated.zig
156	0	src/ops/ple_gate.zig
1	0	tests/equivalent_mutants.jsonl
```

No file under `tests/`, `bench/`, `build.zig` or `build.zig.zon` changed this round; the probe test
block and the three hand plants live only in a scratch copy at `$TMPDIR/t098`, never in the
worktree, and `git status --short` after this
report prints only those two modified files plus this report's own directory:

```
 M src/ops/l2_norm.zig
 M src/ops/ple_gate.zig
?? factory/runs/T-098/20261127T134944Z/round-2/
```

## Deviations from the plan

- plan.md:414 dictates the numbers this round's item 1 fixes: it states `0x3F2D_166C, 0.6776` for
  the wrong-divisor variant, and running that variant answers `0x3F51_05EB` / 0.81649655 (paste
  above). The comment carries the measured values instead of the plan's.
- §7 lists 22 tests and none of them separates `(value * scale) * row_scale` from
  `(value * row_scale) * scale` or from one fused scale; the round-1 feedback (item 2) requires
  the extra row, so a 23rd test was added. It is the only test added beyond §7.

## Feedback addressed

1. Fixed — comment at `src/ops/l2_norm.zig:106-108` rewritten with the values the variant prints
   (`0x40C0_0000`, `0x3ED1_05EB`/0.40824828, `0x3F51_05EB`/0.81649655) and with the pin it
   actually contradicts (`0x3F3A_F4BA`/0.73029673). Neither the plan's numbers nor round 1's are
   copied; both were run down. Evidence above.
2. Fixed — new test at `src/ops/l2_norm.zig:112-125`; the swap plant and the fused plant are both
   killed, and the pinning is on element 2 and 3, one ulp apart. Evidence above.
3. Fixed — `ggml_sign` → `ggml_sgn` at `src/ops/ple_gate.zig:46`; the reference's token at
   qwen4exp.cpp:1231 is `ggml_sgn` (paste above).
- The round-1 Notes' margin worry (`assert_density` close to 2) is untouched by this round's
  change, which adds no product assert: the run below measures 2.035830618892508.

## Fitness

`zig build` exit 0; `zig build test --summary all` prints `Build Summary: 29/29 steps succeeded`
(exit 0 — the `failed command: ... --listen=-` line in the log is `model_files.zig`'s known
tmpDir/stderr artifact); `zig fmt --check src build.zig` exits 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` — `### Fitness: all gates pass`, exit 0.
Rows that moved or that carry the gate evidence:

```
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.035830618892508 | >= 2 | 2.006644518272425 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 524 | no_decrease - | 501 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 9 | no_increase - | 9 | yes | pass |
| size | loc | 28454 | track - | 27735 | no | pass |
```

Longest line in the two changed files is 100 columns (gate `<= 100`); my new lines are at most 97
(`awk 'length > 98'` on the two files prints only pre-existing lines at 99 and 100).

Mutation pass, one call over the whole task diff since the task base:

```
### Mutation: 35 of 36 mutants killed (lines changed since `c1097f33d511`)

8 did not compile and count for nothing; 144 s.

No mutant survived.
```

with the one claimed equivalent left as round 1 wrote it (`src/ops/delta_net_gates.zig:84`,
`>` → `>=` at 20, already in `tests/equivalent_mutants.jsonl`, judged sound by the round-1
evaluator). Nothing appended this round — the new test kills what the feedback hand-plants, so
there is nothing new to claim. No test was deleted or weakened: `tests` 523 → 524.

## Concerns

- The multiply order is pinned only by bit patterns of one row; the mutation operators do not
  permute the operands of a `*`, so only a hand plant exercises the new test. That is why the
  plant's output is pasted above.
- The test at `src/ops/l2_norm.zig:97-100` still lists its four answers as 8-decimal
  "x/5.477226" values (`0.36514836`, `0.54772256`, `0.73029672`) while the f32 answers print
  0.36514837 / 0.5477226 / 0.73029673. The round-1 evaluator checked that paragraph and did not
  flag it, it is outside the three feedback items, and rewriting it would be a new claim, so I
  left it. If it is taken up, the fix is to quote the printed f32 values.
- `assert_density` rose from 2.006644518272425 (the last history entry) to
  2.035830618892508 with no assert added by this round, so I cannot account for the move from the
  analyzer's own rules (only named `fn_decl`s with ≥ 5 lines are counted). Not a risk to any gate
  here — it is further above the threshold than before — but nobody should read the margin as
  settled from the two numbers.
