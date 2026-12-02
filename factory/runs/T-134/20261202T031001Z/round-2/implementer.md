# T-134 round 2 — implementer

## Summary

Round 1's generator work (13 matvec cases, the `vec_dot_type_id` header field, the fourth
`vec_dot` section, the regenerated data and README) was already committed; what round 1 never
finished was the Zig side, so round 2 is the golden test harness reading the new layout. Every
`matvec` case now walks its `vec_dot` section, the pinned case table pins that section's id,
length and checksum, and the per-format accuracy bounds moved to the 13 formats the regenerated
README records. `tests/golden/gen/run.sh` reproduces every golden file byte for byte, `zig build
test` is green (675 tests), and every fitness gate passes — including `test_ok` and
`test_releasesafe_ok`, the two round 1 failed.

Case order in `tests/golden/ops/matvec.bin`, and the `vec_dot_type` each case declares (read from
`ggml_get_type_traits_cpu(type)->vec_dot_type` by the generator, not hand-copied):

```
q4_K q8_K | q6_K q8_K | iq3_s q8_K | iq4_xs q8_K | bf16 bf16 | iq4_nl q8_0 | iq3_xxs q8_K
iq2_s q8_K | q2_0 q8_0 | q5_K q8_K | q8_0 q8_0 | f16 f16 | f32 f32
```

Sizes and the one sentence the README's total grew to:

```
742844 tests/golden/ops/matvec.bin
 40980 tests/golden/ops/rms_norm.bin
 10260 tests/golden/ops/swiglu.bin
The 10 .bin files this run writes cost 3365496 bytes in all.
```

The framing test reads the new layout, and the existing matvec goldens still pass over 13 cases:
the exact half bit for bit, ggml's half inside the new per-format bound.

`bash tests/golden/gen/run.sh` re-ran after the last edit and rewrote nothing —
`md5sum -c` over the 10 `.bin` files and `tests/golden/ops/README.md` printed only `: OK` lines
(`rc=0`), and `git status --short tests/golden/` lists only the eight `.zig` files below.

## Files changed

This round's diff (`git diff --numstat HEAD`, against the round-1 commit `9493b26`):

```
35	19	tests/golden/compare.zig
193	15	tests/golden/matvec_test.zig
1	1	tests/golden/ops_table.zig
121	63	tests/golden/ops_test.zig
1	1	tests/golden/ple_rows_test.zig
2	2	tests/golden/rms_norm_test.zig
36	7	tests/golden/sample.zig
2	2	tests/golden/swiglu_test.zig
```

No `src/`, `build.zig` or `bench/` line changed. Against the task base
`fa75bed04b27d4c9f4f3242ebcfa5a3087b6a2f1` the task also holds round 1's generator and data work
(`tests/golden/gen/*.c`, `tests/golden/gen/ops_common.h`, `tests/golden/gen/run.sh`, the three
`.bin` files, `tests/golden/ops/README.md`).

What each file does now:

- `tests/golden/sample.zig` — the case header is five `u32` counts
  (`type_id, vector_elements, row_count, out_vector_count, vec_dot_type_id`, 20 bytes); a `Case`
  carries `vec_dot_type_id` and `vec_dot_bytes`. `vec_dot_row_bytes` prices that section: normal
  tensor ids go through `quant.row_bytes`, and id `15` (`q8_K`, `block_q8_K` of `ggml-common.h`:
  256 elements, `4 + 256 + 16*2 = 292` bytes per block) is priced in the test reader, with a
  non-block-aligned width refused as `NotBlockAligned`. Comptime asserts pin
  `vec_dot_row_bytes(15, 2560) == 2920`, `vec_dot_row_bytes(8, 2560) == 2720` and that id `2`
  (`q4_0`) is refused.
- `tests/golden/compare.zig` — every case of the three case-framing files gained
  `vec_dot_type_id`, `vec_dot_bytes` and `vec_dot_checksum`; the byte lengths and file checksums
  moved to the regenerated files (`rms_norm.bin` 40 980, `matvec.bin` 742 844).
- `tests/golden/ops_test.zig` — the framing tests check the declared `vec_dot_type_id`, the priced
  `vec_dot_bytes` and the section's checksum, and every walk sum now carries
  `vec_dot_bytes`. New test `a case header that declares a vec_dot type its file does not hold is
  refused`: id `2` answers `UnsupportedTensorType`, Q8_K with 128 elements answers
  `NotBlockAligned`, a 16-byte (old-size) header answers `TruncatedCase`, and a file cut one byte
  short of its first case answers `TruncatedCase`. The README test gained the framing rows
  (`vec_dot_type_id`, the `vec_dot_bytes` formula, the `vec_dot` section row), three accuracy rows
  (`iq2_s`, `q8_0`, `f32`) and the 13 tensor names. `matvec.bin`'s case-count test now walks 13
  cases and refuses 14.
- `tests/golden/matvec_test.zig` — 13 `MatvecBound` rows, each `relative_max` the README's figure
  and `rounding` half the width of its last printed digit (`q4_K 0.0426469/5.0e-8`,
  `q6_K 0.118054/5.0e-7`, `iq3_s 0.0740405/5.0e-8`, `iq4_xs 0.121816/5.0e-7`,
  `bf16 0.00682631/5.0e-9`, `iq4_nl 0.0387928/5.0e-8`, `iq3_xxs 0.0201616/5.0e-8`,
  `iq2_s 2.8083/5.0e-5`, `q2_0 0.153269/5.0e-7`, `q5_K 0.0271635/5.0e-8`,
  `q8_0 0.161054/5.0e-7`, `f16 0.0154996/5.0e-8`, `f32 3.85626e-06/5.0e-12`), with the comptime
  row-set assert. New `test "the vec_dot section of every matvec case is operand b in the type its
  header names"`: for the ten Q8 cases, block by block, the delta is that block's absmax over 127,
  the quants reach 127 and never pass it, `|quant * delta − value| ≤ 0.53` of a step, and Q8_K's
  `bsums` equal each 16 quants added up; the F16 and BF16 sections equal the operand narrowed (BF16
  by the round-to-nearest-even top-16-bits rule of `from_float` in `ggml-cpu/ggml-cpu.c`); the F32
  section is operand b itself. The two guard tolerances are pinned to this data's measured worst,
  `0.524447` steps and `3.77459e-4` relative. New
  `test "the quantized input vector is not the vector itself, except where ggml keeps it"`: exactly
  one of the 13 sections is byte-identical to its operand (the F32 case, whose id the test also
  pins to `0`) and 12 are not. `the two output halves of every matvec case differ byte for byte`
  now pins 16 moving rows per case and 5 for the F32 case.
- `tests/golden/rms_norm_test.zig`, `tests/golden/swiglu_test.zig`,
  `tests/golden/ops_table.zig`, `tests/golden/ple_rows_test.zig` — the output section starts after
  the `vec_dot` section, the walk sums carry it, and the two byte totals
  (`rms_norm.bin` 40 980, the run's 3 365 496) moved.

## Deviations from the plan

1. Plan §7 names the refusal for an unknown vec-dot id as `UnknownTensorType`:

   ```
   - `a case header that declares a vec_dot type its file does not hold is refused` — an id outside
     the 13 answers `UnknownTensorType`; a `vec_dot` width that is not a whole number of blocks of
   ```

   The product has no such error. `src/gguf/tensor_type.zig:105` answers
   `else => return error.UnsupportedTensorType,`, and that is what the test pins
   (`try std.testing.expectError(error.UnsupportedTensorType, ...)` for id `2`).
2. Plan §7 names a test `the case framing prices the quantized input vector of every matvec case`.
   No test carries that name. Its content is pinned in the extended
   `every case is framed as its op and shaped as its header says`, which for each of the 13 cases
   compares `got.vec_dot_type_id` with the pinned table, `got.vec_dot_bytes` with the priced value
   (`2920` for a Q8_K row of 2560, `2720` for Q8_0, `5120` for a half, `10240` for F32) and the
   section's checksum with `want.vec_dot_checksum`, and in the comptime asserts of
   `tests/golden/sample.zig`.
3. Plan §7 names a test `matvec per-format bounds`. That name does not exist either; the 13-row
   table is the `matvec_bounds` array read by
   `the matvec op matches ggml's own rows within the bound its README records`, with the comptime
   block asserting one bound per case, in the order `matvec_cases` holds them.
4. The plan's §4 framing keeps `vec_dot_type` a raw id; so does the implementation. `q8_K` is not
   added to `src/gguf/tensor_type.zig::TensorType` (the 13 model formats only), so its block size is
   priced in `tests/golden/sample.zig::vec_dot_row_bytes`. `src/` is unchanged.
5. Plan §7's negative-space sentence says a skipped `from_float` "fails F32's equality". The F32
   equality is the section being operand b; the 12 non-equalities are pinned by the separate
   `the quantized input vector is not the vector itself, except where ggml keeps it` named above.
   Both halves are pinned.

## Feedback addressed

Round 1's feedback is the fitness table alone ("The evaluator did not run: fix these first"), with
one failing gate:

- `tests | test_ok | 0 | == 1 | 1 | yes | **FAIL**` — round 1's tree had 11 test steps failing to
  compile and 2 failing assertions (`expected 1, found 2`, a `slices differ. first difference
  occurs at index 0`), all of them stale golden tables. Fixed: the case reader, the pinned case
  tables, the byte totals, the checksums and every walk sum now match the regenerated files. `fitness3`
  reports `test_ok 1` and `tests 675` (`no_decrease` from 672), and `tests-releasesafe` reports
  `test_releasesafe_ok 1`, which round 1 could not measure (`-`).

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` — `### Fitness: all gates pass`, exit 0,
no failing `.results` row. Selected rows:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.010989010989011 | >= 2 | 2.0022075055187636 | yes | pass |
| tests-never-shrink | tests | 675 | no_decrease - | 672 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 903 | track - | 841 | no | pass |
```

The real-model forward check ran inside that pass and printed 36 layers and
`routes: 48, matching the capture in order: 0`.

Mutation, run against the task base as the prompt gives it
(`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 800 fitness/mutate.sh . "$TMPDIR/mutation2" fa75bed04b27d4c9f4f3242ebcfa5a3087b6a2f1`),
after the last edit and after `zig build test` was green:

```
### Mutation: 25 of 25 mutants killed (lines changed since `fa75bed04b27`)

6 did not compile and count for nothing; 120 s.

No mutant survived.
```

`mutants_generated 31, mutants_planted 25, mutants_killed 25, mutants_survived 0,
mutants_invalid 6, mutants_equivalent 0, mutation_score 1, zig_files_changed 8`. Nothing is claimed
in `tests/equivalent_mutants.jsonl`; it is untouched.

Other commands run: `zig build` exit 0; `zig build test` exit 0; `zig fmt --check src tests
build.zig` exit 0; `zig build -Doptimize=ReleaseFast` exit 0 and
`zig build -Doptimize=ReleaseSmall` exit 0 (product only, no `src/` line changed).

## Concerns

- `iq2_s`'s largest relative difference is `2.8083` — the operand's `q8_K` rewrite moves that
  format's rows by more than the exact dot itself. The bound is the measured value, and M2's matvec
  tolerance has to be at least that wide; the number is a property of the fixture's operand, not of
  the format's usual error.
- The F32 case stores operand b twice (a 10 240-byte `b` section and an equal 10 240-byte `vec_dot`
  section), which is what `vec_dot_type == type` means for F32; `matvec.bin` therefore holds 10 240
  duplicated bytes. The test asserts the equality rather than skipping the section, so the framing
  stays uniform.
- The mutation tool mutates only `tests/` code outside `test` blocks, so round 2's new guards — the
  `0.53`-step and `0.001`-relative per-block guards and the Q8_K `bsums` equality in
  `check_q8_section` — are reached by no planted mutant. They are pinned instead by the two
  measured-worst asserts (`0.524447`, `3.77459e-4`) that follow the walk: loosen a guard and the
  pinned worst still passes, but a wrong byte in a `vec_dot` section moves the worst and the file
  checksum asserts fire.
- `zig build test` runs 675 test blocks against round 1's 672; the two new matvec tests and the new
  refusal test account for the three.
- The delta of a `q8_K` block can be negative in this data (`absmax/127` in magnitude, sign
  opposite for some blocks). `check_q8_section` multiplies the signed quant by the signed delta and
  compares the step with `@abs(delta)`; a reader that assumed a non-negative delta would assert
  `miss ≤ 0.53·step` on the wrong product — that is why the helper keeps both names.
