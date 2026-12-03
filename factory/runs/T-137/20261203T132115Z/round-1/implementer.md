# T-137 round 1 — implementer

## Summary

The five ggml `vec_dot_type` dot products for the IQ weight formats are ported into one new ops
file, `src/ops/vec_dot_iq.zig`: `dot_iq4_nl_q8_0` (IQ4_NL against a Q8_0 input row, ggml's
`vec_dot_type` for that format) and `dot_iq4_xs_q8_K`, `dot_iq3_xxs_q8_K`, `dot_iq3_s_q8_K`,
`dot_iq2_s_q8_K` (against a Q8_K input row). Each follows its `*_generic` kernel in
`ggml-cpu/quants.c` instruction for instruction: integer sub-block sums in `i32`, one float
multiply per sub-block (IQ4_XS) or per block (the other four), and the trailing `0.25` / `0.125`
of IQ3_XXS and IQ2_S applied once to the finished row. No second copy of a grid or sign table is
added: `iq3xxs_grid`, `iq3s_grid`, `iq2s_grid`, `kmask_iq2xs`, `ksigns_iq2xs` come from
`src/quant/iq_tables.zig`, `kvalues_iq4nl` from `src/quant/iq4.zig`, the Q8_0 block readers from
`src/ops/vec_dot_q8_0.zig` and the Q8_K ones from `src/ops/vec_dot_k_quants.zig`.

The task's acceptance clause — the T-134 input, quantized by T-135 and dotted row by row, equal to
ggml's golden output bit for bit — is the existing golden test
`tests/golden/matvec_test.zig:"the thirteen vec_dot ports write ggml's half of their matvec cases bit for bit"`,
which `vec_dot_ports` now walks with the five IQ dots added: 16 rows of each IQ case compared with
the `u32` bits of that case's ggml half. Its sibling
"no matvec vec_dot row answers the exact dot of the same row" pins 16 differing rows per new port,
so a fallback to the exact f64 arithmetic cannot pass either. Both ran green:

```
Build Summary: 31/31 steps succeeded
```

(`zig build test --summary all`, exit 0; the last non-cached run of this session's tree printed
`Build Summary: 31/31 steps succeeded; 875/875 tests passed`, and the three plant logs below each
print `874/875 tests passed (1 crashed)` for the same 875 total.)

Unit tests: 10 blocks in the new file (`grep -c '^test ' src/ops/vec_dot_iq.zig` = 10, the
`tests` metric 713 → 723), covering one block per format, the last block of a two-block row and a
four-block row, plus sub-block-3, nibble-order, sign-byte, index-bit and refusal fixtures.

This is the resumed attempt: the product diff of `origin/factory/T-137-20261203T081254Z`
(`git diff 038896326ad7 origin/factory/T-137-20261203T081254Z -- src tests bench build.zig
build.zig.zon`, applied with `git apply` after `git apply --check` passed) is the starting point,
and the previous attempt's round-3 REVISE items are folded into it: the missing "one Q8 block too
many" refusal for every entry point, guards proven alive by hand plant, and the fixture-arithmetic
comments re-derived.

## Files changed

`git diff --numstat 7de7e4055cba -- src tests build.zig` (tracked files):

```
7	0	src/ops.zig
7	5	src/ops/vec_dot_k_quants.zig
3	3	src/ops/vec_dot_q8_0.zig
4	4	src/quant/iq4.zig
2	0	tests/equivalent_mutants.jsonl
21	9	tests/golden/matvec_test.zig
```

plus one new file (`git ls-files --others --exclude-standard src tests` → `src/ops/vec_dot_iq.zig`,
`wc -l` 908, `grep -c 'assert('` 137).

Purpose of each:

- `src/ops/vec_dot_iq.zig` (new): block-layout constants tied to `gguf/tensor_type.zig` by
  `comptime assert`, the scanned grid maxima and the `i32` sum bounds built from them, the shared
  readers (`grid_byte`, `entry_byte`, `weight_scale`, `sign_factor`, `iq3s_index`, `iq2s_index`,
  `iq3_pair_sum`, `iq2s_index_sum`, `iq4_pair`), the five dots, and the unit tests.
- `src/ops.zig`: imports the file, re-exports the five `dot_*` names, registers it in the area's
  test block.
- `src/ops/vec_dot_k_quants.zig`: `q8k_scale`, `q8k_quant`, `q8k_block_bytes` and `Dot` become
  `pub` (with the doc comment `pub` needs) so the four K-sized dots read the Q8_K layout from its
  owner and reuse the forked-child `dot_refuses` helper.
- `src/ops/vec_dot_q8_0.zig`: `block_scale`, `block_quant`, `q8_block_bytes` become `pub` for the
  Q8_0 side of IQ4_NL.
- `src/quant/iq4.zig`: `kvalues_iq4nl` becomes `pub`.
- `tests/golden/matvec_test.zig`: `vec_dot_ports` 8 → 13 entries (2920 input bytes for the four
  Q8_K formats, 2720 for IQ4_NL), the port-count and `want_differs` counters, and the prose that
  states the port count.
- `tests/equivalent_mutants.jsonl`: appended only, two entries (below).

## Deviations from the plan

1. plan.md:35 `sum is 8 * 31 * 32 * 255 * 127 = 256,983,040, inside `i32`.` — that product is
   wrong (8 * 31 * 32 * 255 * 127 = 257,007,360, `awk 'BEGIN{print 8*31*32*255*127}'`) and it is
   not the bound the code asserts, because the grids' widest bytes are not 255: the shipped
   `comptime` block scans them and asserts 62 (`iq3xxs_grid`), 15 (`iq3s_grid`), 43 (`iq2s_grid`)
   and 127 (`kvalues_iq4nl`). The bounds that ship are
   `iq4_block_sum_max` = 8 * 32 * (32 * 127 * 127) = 132,128,768,
   `iq3_block_sum_max` = 8 * 31 * (4 * (2 * 4 * 62 * 127)) = 62,488,064 and
   `iq2s_block_sum_max` = 8 * 2 * 31 * (2 * (8 * 43 * 127)) = 43,338,496 (each from
   `awk 'BEGIN{...}'`). A `Revised during the build:` note records this in §2.
2. §3 `(`grid_byte`, `weight_scale`, `index_with_extra_bit`, `sign_factor`, `aux_scale`)` — the
   shipped helper set is different: `index_with_extra_bit` and `aux_scale` do not exist; the IQ3_S
   and IQ2_S index assembly is `iq3s_index` / `iq2s_index`, and the IQ3_XXS aux word's scale field
   and sign codes are read inside that dot's own sub-block loop. Revised note in §3.
3. §4 `sub_blocks` per format: 8 for IQ4_XS, 8 for — IQ4_NL has no 2 sub-blocks: it is one block
   of 32 elements looped as `iq4_quant_bytes` = 16 code bytes, and `subblock_count` = 8 applies to
   the four K-sized formats only. Revised note in §4, together with the shipped offset names
   (`iq4_nl_quants_at`, `iq3_xxs_aux_at`, `iq3_s_qh_at`, …) in place of the plan's bare `qs_at`,
   `qh_at`, `aux_at`.
4. §7 ``ksigns_iq2xs[1]` is 130, bits 1 and 7` — measured `0x81` (129), bits 0 and 7; the shipped
   test asserts `tables.ksigns_iq2xs[1] == 0x81` and expects 252.0 for that aux word and 308.0 once
   its scale field is set to 1.
5. §7 `IQ2_S `256.0` before the trailing 0.125 factor` — 256.0 is the value *after* the factor
   (0.125 × 2048); the test asserts 256.0.
6. §7 `an input row holding 1 at exactly those elements` — the index-bit case ships as two tests
   over an all-ones quant row: "the qh byte adds one bit per IQ3_S index to the grid entry"
   (`iq3s_grid[256] == 0x0509_0507`, 278.0) and "the qh byte adds two bits per IQ2_S index to the
   grid entry" (`iq2s_grid[768] == 0x192b_0808_1908_2b08`, 269.0).
7. §7 `the last block of a row is dotted and no other block is skipped` and §7 `a four-block row
   per format with` — these ship as "the last block of a row of two is dotted with its own input,
   and so is the first" (zero-`d` block first then mirrored, second input block's quants doubled:
   -8128.0 / 2,080,768.0 / 512.0 / 512.0 / 512.0, mirrored half that) and "a row of four blocks
   scales each block by its own d and its own sub-block scales" (`d` 1.0, 2.0, 0.5, 1.0 with one
   block's first-sub-block scale field set: -18,288.0 / 4,677,664.0 / 2,112.0 / 3,072.0 / 2,112.0).
   "sub-block 3 is priced by its own code bytes, scale fields, qh byte and sign bytes" keeps its
   name and now walks all four K-sized formats (786,429.0, 320.0, 308.0, 278.0, 320.0, 254.0,
   269.0, 288.0). Two further tests ship that §7 does not list: "an IQ4 code byte's low nibble is
   the first element of its pair and its high nibble the 17th" (-478.0, 15,296.0) and "the stored
   sign bytes flip their own index's elements and one scales byte prices one half" (2.0, -3.0).
   Revised note in §7.

Equivalent-mutant claims (appended to `tests/equivalent_mutants.jsonl`, as `mutate.sh` printed
them): the `arithmetic` mutant `row[at + d_at ..]` → `row[at - d_at ..]` and the `operand` mutant
`row[at + d_at ..]` → `row[at ..]` at `src/ops/vec_dot_iq.zig:314`, both because the offset they
differ over is declared `const d_at: u32 = 0;`, so every one of the three reads the same two bytes.

## Fitness

```
### Fitness: all gates pass
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` exit 0 (last run 14:22 UTC, after the
final edit). Gates pass, including the ones this diff can move: `tests` 713 → 723,
`assert_density` 2.0020964360587 → 2.028747433264887, `comment_ratio` 0.303 (≤ 0.307),
`line_length_max` 100, `fn_lines_max` 65, `line_citations` 100 (unchanged), `symbols_bad` 0,
`pub_undocumented` 20 (unchanged), `unregistered_files` 0, `test_releasesafe_ok` 1.
`loc` 36821 → 37751 (track). `plan.md`'s `fitness-prediction` fence is the `.metrics` object of
that run — verified equal to it (`FENCE_MATCHES_LAST_RUN True`).

The product also builds in both shipping modes: `timeout 300 zig build -Doptimize=ReleaseFast` and
`-Doptimize=ReleaseSmall` exit 0 (12.5 s and 2.7 s).

Mutation, `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh
. "$TMPDIR/mutation" 7de7e4055cba7f7c33ab0022da6ae5ca5c9fe110`:

```
### Mutation: 32 of 34 mutants killed (lines changed since `7de7e4055cba`)

20 did not compile and count for nothing; 606 s. Only the first 54 of 300 ran.

No mutant survived.
```

and again with 6 jobs and an 800 s budget (`$TMPDIR/mutation2`):

```
### Mutation: 50 of 52 mutants killed (lines changed since `7de7e4055cba`)

20 did not compile and count for nothing; 808 s. Only the first 72 of 300 ran.

No mutant survived.
```

Guard aliveness, proved by hand plant in a `$TMPDIR` copy of the tree (never the worktree):

- `input.len ==` → `input.len >=` at `src/ops/vec_dot_iq.zig:322` (IQ4_NL) →
  `Build Summary: 29/31 steps succeeded (1 failed); 874/875 tests passed (1 crashed)`.
- the same at line 429 (IQ3_S) → same summary.
- IQ3_XXS's whole block-count guard (lines 385-386) deleted → same summary, in
  `a cut IQ weight row or a mismatched input row is refused for every format`.

Each entry point is refused four ways through `vec_dot_k_quants.zig`'s forked-child `dot_refuses`:
a row one byte over a whole block, one Q8 block too few, one Q8 block too many, and one matched
pair asserted `!dot_refuses`.

## Concerns

- The mutation pass is truncated, not complete: `mutate.sh` generated 300 mutants for this diff and
  the budget ran 54 of them (600 s, 2 jobs) and 72 of them (800 s, 6 jobs); 228 were never planted.
  0 survived among those that ran. The truncation is the tool's budget, not the diff's size: each
  mutant costs a fresh link of every test binary (~11 s), and a single command cannot run past the
  900 s idle limit. If the round's own run reaches deeper lines, the classes it can reach there are
  the same arithmetic and offset lines the 72 covered.
- The five dots are not wired into the forward pass: `src/ops/matvec.zig` still dequantizes and
  dots in f64, and nothing in `src/model/` calls them. plan §9 puts that out of scope, so the entry
  points are reached only from their own tests and the golden matvec ports table. The advisory
  `app forward --check` numbers are unchanged from the base (`forward_layers` 36,
  `forward_rel_l2_layer0` 0.010235526084745088).
- `assert(row.len % block_bytes == 0)` and the exact input-length `assert` are panics, not errors,
  matching the sibling Q4_K/Q5_K/Q6_K dots; `referenced-files` and `registered-files` keep the new
  file inside the `ops` module, so no caller can hand it a length through the public CLI.
