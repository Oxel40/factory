# T-136 round 2 — implementer

Cut at the stop-editing line (3603 s of 4800 s) with one gate still failing. Everything below is
the tree as it stands at report time, measured by the commands pasted here.

## Summary

All eight dots are implemented, in the three planned files, and they reproduce ggml's generic
output **bit for bit on the real golden data**: the new test in
`tests/golden/matvec_test.zig` dots every row of every one of the 8 matvec cases whose format has a
dot (q4_k, q5_k, q6_k, q8_0, q2_0, f32, f16, bf16) with that case's own `vec_dot` section and
compares with the **ggml half** of the case's output section, bit for bit — 128 values, 8 formats ×
16 rows, all equal. `zig build test` exits 0, and the fitness run passes every gate except
`assertion-density`.

The round-1 blockers are all fixed: `test_ok` 1, `fmt_ok` 1, `line_length_max` 100, `usize_count` 0,
`history_refs` 0. The one gate still failing is `assertion-density` 1.886 (needs ≥ 2): the three new
files add 40 functions of ≥ 5 lines and only 19 asserts inside them (base 924/460 = 2.0087, now
943/500 = 1.886). Reaching 2.0 needs ~57 more asserts inside those functions (or ~29 fewer helper
functions); that work was not started, because the round was already past the stop-editing line and
any such change has to be re-verified against every gate and the mutation pass.

Round-1 layout bug: the K-quant block offsets were an upstream layout, not this fork's
`ggml-common.h`. The three block layouts are now written as named byte offsets with
`comptime` asserts tying each block size to `src/gguf/tensor_type.zig`
(`assert(q4_k_block_bytes == tensor_type_module.block_bytes(.q4_k));` and the same for q5_k, q6_k,
and `q8_k_block_bytes == 4 + 256 + 32`), and the golden test above is what pins them: a wrong
offset or a wrong scale rule answers different bits for all 16 rows of that case.

## Files changed

`git diff --numstat 4f577b66b42eefca354d63ed824d28eaa37bd11f -- src tests build.zig` (pasted):

```
15	0	src/ops.zig
216	0	src/ops/vec_dot_float.zig
239	0	src/ops/vec_dot_q8_0.zig
532	0	src/ops/vec_dot_q8_k.zig
1	1	src/quant/float.zig
116	0	tests/golden/matvec_test.zig
```

- `src/ops/vec_dot_q8_k.zig` — `dot_q4_k`, `dot_q5_k`, `dot_q6_k` against a Q8_K row, ported from
  `ggml_vec_dot_q4_K_q8_K_generic`, `ggml_vec_dot_q5_K_q8_K_generic`,
  `ggml_vec_dot_q6_K_q8_K_generic` (`ggml-cpu/quants.c`): the eight integer lanes carried across the
  blocks of a row, the 6-bit scale/min pairs, the fifth-bit array of Q5_K, the signed 6-bit scales
  and `ql`/`qh` split of Q6_K, and the Q8_K stored group sums. Tests: one block, two live blocks,
  three live blocks, last block of the row only, none live, and a Q5_K block whose fifth bits are
  all zero.
- `src/ops/vec_dot_q8_0.zig` — `dot_q8_0` and `dot_q2_0` from `ggml_vec_dot_q8_0_q8_0_generic`,
  `ggml_vec_dot_q2_0_q8_0_generic`. Tests: the same six shapes per format, plus a Q8_0 row of three
  blocks whose dot equals the sum of its three one-block rows (a Q8_0 block carries no state across
  blocks, unlike the K-quants), a Q8_0 input quant read as `-127`, and a Q2_0 byte `0x87` whose four
  2-bit codes are all different.
- `src/ops/vec_dot_float.zig` — `dot_f32`, `dot_f16`, `dot_bf16` from `ggml_vec_dot_f32`,
  `ggml_vec_dot_f16`, `ggml_vec_dot_bf16` (`ggml-cpu/vec.cpp`): a `f64` accumulator
  (`ggml_float`), narrowed to `f32` at the store. Tests: rows of length 1, 2 and 16…20, the last
  element only, a zero input, and the f32-taken-in-f32 identity.
- `src/ops.zig` — the three modules and the eight `pub const dot_*` re-exports.
- `src/quant/float.zig` — `bf16_to_f32` made `pub` (the BF16 dot reads a stored pattern through it).
- `tests/golden/matvec_test.zig` — the golden test described above, with the structural asserts the
  plan names: each case's `a` section is a whole number of rows of whole blocks of its type
  (`quant.row_bytes`), and its `vec_dot` section is one row of the type its header names; the counts
  `dotted_cases 8`, `other_cases 5` (iq3_s, iq4_xs, iq4_nl, iq3_xxs, iq2_s have no dot here),
  `dotted_rows 128`, and 16 rows per format.

Expected values for the in-file unit tests were taken from a C probe that calls the generic ggml
dot functions directly, built `-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3
-ffp-contract=off` — the same flags `tests/golden/gen/run.sh` uses. The probe lives outside the tree
(`$TMPDIR/implementer-20261202T171841Z/probe/vdot.c`), nothing diagnostic was left in the worktree.

## Deviations from the plan

1. The plan's Appendix for the K-quant block layout was not copied: its offsets are the upstream
   (newer) `block_q4_K`/`block_q5_K`/`block_q6_K` order, not this fork's
   `ggml/src/ggml-common.h`. Rewritten from that header, with the `comptime` asserts named above.
   This is why round 1's two unit tests crashed at 43AF1F01 against the golden 45CC… values.
2. `src/quant/float.zig` is touched (1 line, `bf16_to_f32` → `pub`). The plan's file table does not
   list it; `src/ops/vec_dot_float.zig` may import only its own area and below, so the BF16 shift
   cannot be re-declared there.
3. Line-number citations the plan dictated for the ported functions are replaced by
   file-and-function doc comments (`Ported from ggml-cpu/quants.c,
   ggml_vec_dot_q4_K_q8_K_generic.`), per `docs/TIGER_STYLE.md` and `AGENTS.md`. `line_citations`
   stayed at 100 (no increase).

## Feedback addressed

Round 1's feedback was only the fitness table ("The evaluator did not run: fix these first"), whose
five failing gates are now:

- `tests` → `test_ok 1` (the two crashing Q4_K/Q5_K tests pass; the layout rewrite above is the fix).
- `format` → `fmt_ok 1`.
- `line-length` → `line_length_max 100` (was 144). `awk 'length>100'` over
  `git ls-files 'src/*.zig' 'tests/*.zig' build.zig` prints nothing.
- `explicit-int-sizes` → `usize_count 0` (was 34): the three new files and the test addition hold no
  `usize` token; indices are `u32`/`comptime_int`.
- `assertion-density` → **still failing**, 1.886 vs ≥ 2. Not fixed; see Summary and Concerns.

`no-history-comments` was passing in round 1 and I re-broke it while writing the golden test (two
`this task` phrases); both comments were rewritten and it is back to `history_refs 0`.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` → exit 1. `zig build` ok;
`zig build test` exit 0; `zig fmt src tests build.zig` prints nothing (clean). Every gate passes
except one. The failing row, pasted:

```
| assertion-density | assert_density | 1.886 | >= 2 | 2.008695652173913 | yes | **FAIL** |
```

Every other row of the table is `pass`; the tracked/advisory values worth recording:

```
| function-length | fn_lines_max | 65 | <= 70 |          pass
| tests-never-shrink | tests | 700 | no_decrease | 691  pass
| explicit-int-sizes | usize_count | 0 | no_increase | 0 pass
| comment-ratio | comment_ratio | 0.299 | <= 0.307 |    pass
| citations-never-grow | citations_bad | 0 | <= 0 |     pass
| symbols-never-grow | symbols_bad | 0 | <= 0 |        pass
| line-citations-never-grow | line_citations | 100 | no_increase | 100  pass
| golden-regen | golden_regen_ok | 1 | == 1 |           pass
| fuzz | fuzz_ok | 1 | == 1 |   fuzz-coverage fuzz_edges 846 (base 844)
| real-model-inspect | inspect_real_ok | 1 | == 1 |    pass
| size | loc | 36738 | track | 35617
```

The analyzer's density numbers: `density_asserts 943`, `density_functions 500`. At the task base
4f577b6 (measured with the same analyzer over a clean copy): `924 / 460 = 2.008695652173913`.

**Mutation: not green.** `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 700
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
4f577b66b42eefca354d63ed824d28eaa37bd11f` exit 0, and its header, pasted:

```
### Mutation: 111 of 115 mutants killed (lines changed since `4f577b66b42e`)

49 did not compile and count for nothing; 600 s. 27 of the lines are in `/// Test helper`
functions, which are never mutated (`tests/golden/matvec_test.zig` 27): only a hand plant tests
them. Only the first 164 of 521 ran.
```

Four survivors are named and **none of them is killed or claimed yet**; `no-surviving-mutants` would
fail if the gate ran (in the run above `mutation_ok`, `mutants_survived` and `mutation_score` are
`-`, because `FITNESS_MUTATION_BASE` was not set in that call — the separate `mutate.sh` call above
is the measurement):

- `src/ops/vec_dot_float.zig:84` negate: `const sign: u32 = if (index & 1 == 1) 0x8000_0000 else 0;`
  → `… if (index & 1 != 1) 0x8000_0000 else 0;`
- `src/ops/vec_dot_float.zig:95` negate: `const sign: u16 = if (index & 1 == 1) 0x8000 else 0;` →
  `… if (index & 1 != 1) 0x8000 else 0;`
- `src/ops/vec_dot_q8_0.zig:110` mask: `return @as(u16, @truncate(seed + 0x0100 * index)) & 0x7FFF;`
  → `… & 0x3fff;`
- `src/ops/vec_dot_q8_0.zig:125` guard-delete: `if (!live) return block;` → `if (!live) {}`

All four sit in fixture-builder code (`f32_bits`, `half_bits`, `delta_bits`, `q8_0_block`), which
the tests pin only *through* a dot value, and the pass stopped at the 600 s budget after 164 of 521
candidates — so the survivor list is almost certainly incomplete. Each needs a fixture-shape assert
inside the builder it belongs to (a checksum or a named byte written at a named offset), which is
also the honest way to lift `assert_density`.

## Concerns

1. `assertion-density` fails and the mutation pass is not green; the round must be re-measured.
   Both have the same fix: ~2 asserts per new function, put as fixture-shape asserts inside the
   builders the four survivors sit in, then re-run `mutate.sh` to the end of its 521 candidates.
2. Because the mutation pass ran out of budget at 164 of 521 candidates, the four survivors are a
   floor, not the full list.
3. The unit-test expectations are pinned to values from my own C probe of ggml's generic dots, not
   to a file in the tree. The `tests/golden/matvec_test.zig` test is the tree-internal pin (it
   compares against `matvec.bin`'s ggml half), and it is what makes me confident the dots are right
   even though the probe output was never committed. If the probe's rule is wanted as a second
   golden, the plan's file table has no generator for it — worth a follow-up task.
4. `src/ops/matvec.zig` is untouched, as the task requires; switching matvec's exact half to these
   dots is later work, and until then the dots are reached only by the new golden test and their own
   unit tests.
