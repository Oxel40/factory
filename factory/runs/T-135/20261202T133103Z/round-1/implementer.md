# T-135 round 1 — implementer

## Summary

ggml's two input-vector quantizers are in `src/quant/`: `quantize_q8_0` in `src/quant/q8_0.zig`
beside the dequantizer it pairs with, and `quantize_q8_k` with its `nearest_int` in the new
`src/quant/q8_k.zig`. Both take a caller-owned `[]u8` and allocate nothing; both refuse a row that
is not a whole number of blocks (`error.NotBlockAligned`) and a buffer that is not exactly the row's
price (`error.SizeMismatch`). The arithmetic order is the reference's, not the same-valued one:
Q8_0 divides the magnitude by 127 and takes its reciprocal once; Q8_K divides 127 by the *signed*
largest element, inverts that product to get the stored `f32` scale, and rounds each element with
the magic-constant add, so a tie goes to the even neighbour where Q8_0's `@round` sends it away from
zero. Every byte either writer lays down is pinned against `quantize_row_q8_0_ref` /
`quantize_row_q8_K_ref` compiled out of the reference tree with the same flags the golden generator
uses (`-O2 -mno-avx -mno-fma -ffp-contract=off`).

The byte-for-byte tie to the goldens is one new test in `tests/golden/matvec_test.zig`: for each of
the 13 `matvec.bin` cases it reads that case's operand b, quantizes it by the format its recorded
`vec_dot_type_id` names, and compares the whole written window with the case's own `vec_dot`
section. 7 cases go through `quantize_q8_k`, 3 through `quantize_q8_0`, and the 3 whose operand b
reaches the dot as F32/F16/BF16 are counted as untouched. All 13 sections match byte for byte, so
the 176 Q8_K sums and all 10 Q8_K blocks per case are pinned without being read field by field.

Measured in this session: `zig build test` exit 0; `zig fmt src build.zig` clean; `fitness/run.sh`
prints `### Fitness: all gates pass`; `fitness/mutate.sh . "$TMPDIR/mutation" 4511e927ee0571c2146472a2976239ad23149b76`
prints `### Mutation: 66 of 69 mutants killed (lines changed since ...)` and `No mutant survived.`
Test blocks: 675 → 691 (`tests` metric), 16 new (`src/quant/q8_0.zig` 3 → 10, `src/quant/q8_k.zig`
8 new, `tests/golden/matvec_test.zig` 6 → 7). `assert_density` 2.008771929824561 → 2.008695652173913
(924 asserts over 460 density functions). `line_length_max` 100, `fn_lines_max` 65, `usize_count` 0,
`comment_ratio` 0.302, `loc` 34930 → 35617, `forward_rel_l2_layer0` unchanged at
0.010235526084745088, `golden_regen_ok` 1.

## Files changed

`git diff --numstat 4511e927 -- src tests build.zig`, plus the one new file:

| file | +/- | what it holds |
| --- | --- | --- |
| `src/quant/q8_k.zig` | new, 363 lines | Q8_K block layout constants, `nearest_int`, `quantize_q8_k`, 8 tests and the file-local block readers they use |
| `src/quant/q8_0.zig` | 261 / 0 | `quantize_q8_0` beside the existing dequantizer, its `quant_max`/`scale_divisor` pair, 7 new tests, two file-local readers |
| `src/quant.zig` | 5 / 0 | imports and re-exports the two writers, registers `quant/q8_k.zig` in the area's test block |
| `src/ops.zig` | 4 / 0 | re-exports both writers under the name the golden modules import as `quant` |
| `tests/golden/matvec_test.zig` | 53 / 0 | the byte-for-byte golden test and the row-buffer capacity constant |
| `tests/equivalent_mutants.jsonl` | 3 / 0 | the three claimed equivalent mutants (appended, not rewritten) |

`build.zig`, `build.zig.zon`, `bench/` and every golden file are untouched: `git status --short`
shows only the six paths above.

## Deviations from the plan

1. **The Q8_K zero block writes its sums too.** The plan's §4 says the function "scales by
   `-127/largest` (a block whose largest magnitude is 0 stores a zero scale and zero quants, exactly
   as ggml's `_ref` does)" and §7's bullet said "scale, quants and sums all zero". Measured against
   the reference: `quantize_row_q8_K_ref` writes 292 zero bytes only when the output buffer was
   already zero — its sums are read out of the output and the reference never writes them for a
   block of scale 0 (a 0xFF-filled output comes back with `bsums` at `-1`). The Zig writer zeroes
   the block, so a zero block is 292 zero bytes without depending on the caller's memory. §7 carries
   the drafted bullet with a `Revised during the build:` note beside it.
2. **The first Q8_K scale test uses largest magnitude 11.0, not the drafted 127.0.** §7 drafted
   "256 values with `largest = 127.0`: the four scale bytes pinned by bit pattern". At 127.0 the two
   orders for the stored scale — `1/(-127/largest)` and `|largest|/127` — agree bit for bit, so that
   byte assert would pin nothing; at 11.0 they are `0xBDB162C5` and `0xBDB162C6`, and the reference
   answers the first. Same bullet, revised note beside it.
3. **Two Q8_0 test names are shorter than drafted.** §7's §Tests row for them is now "Two
   `src/quant/q8_0.zig` names are shorter than the ones drafted above"; the shipped names are `amax
   over 127 becomes the f16 scale, and every value is rounded against its reciprocal` and `a Q8_0 row
   of two blocks costs 68 bytes, and a short row or buffer is refused`. The drafted spellings were
   104 and 102 columns, and `line-length` caps every line — a test name included — at 100.
4. **The row buffer's capacity is pinned from both sides.** §7 drafted the matvec buffer only as
   "prefilled with `0xFF`". The shipped test sets `quant_row_bytes_max` to 2921 — one byte past the
   widest row it writes — asserts the byte just after each written row is still `0xFF`, and asserts
   that the widest row the walk wrote plus that byte equals the capacity. Without the last assert the
   capacity is loose and `mutate.sh`'s `limit` plant on it (`2920` → `2921`) survived.
5. **The fixture readers carry two different names per file** rather than one shared pair. §3's row
   for the test helpers already decided they stay inside their file; the split names (`stored_quant`
   / `stored_sum` / `stored_scale_bits` in `src/quant/q8_k.zig`, `block_scale` / `block_quant` in
   `src/quant/q8_0.zig`) are forced: Zig rejects a function-scope constant that shadows a
   file-scope declaration, and `q8_0.zig`'s existing dequantizer already names a local
   `stored_scale`.

Nothing else departs: no new `TensorType` entry or `row_bytes` price for Q8_K, no `ops` change, no
allocation, no SIMD, no golden or README touched.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness/final"` on the finished tree: **all 47 gates
pass** (`FIT_EXIT=0`). Base and after columns for every row are in `plan.md` §8, with the
`fitness-prediction` fence pasted from that same run.

Mutation, the pass the prompt gives (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 4511e927ee0571c2146472a2976239ad23149b76`):
69 mutants planted on the changed lines, 66 killed (21 of them by not compiling), **no survivor**.
Three are claimed in `tests/equivalent_mutants.jsonl`, all the same shape — `if (magnitude > x) x =
magnitude;` → `>=` at `src/quant/q8_0.zig:84`, `src/quant/q8_0.zig:98` and `src/quant/q8_k.zig:105`:
the branch assigns the operand it compares, so a tie leaves the maximum unchanged and every reader
(the scale, the reciprocal, the quants, the one `assert`) answers the same. The first element of an
equal magnitude *is* pinned, and killed the mutant on the Q8_K scan line: that branch assigns both
the magnitude and the element, and the test with `-127.0` then `127.0` against `127.0` then `-127.0`
answers the other scale bits.

## Concerns

- **The two shipping optimize modes were not built** (`ReleaseFast`, `ReleaseSmall`): `not run`. The
  gates only compile the default mode plus ReleaseSafe tests, and nothing here is
  `runtime_safety`-dependent, but T-135's writers have never been compiled by LLVM.
- **Neither writer has an allocation test** because neither allocates; the `allocation-sites` metric
  stayed at 14. If a later task makes `ops/matvec.zig` own a row buffer, that file needs the
  `checkAllAllocationFailures` test, not these.
- **A non-finite input panics, as the reference does.** `@intCast` of the rounded product and the
  `assert` inside `nearest_int` both fire for an infinity, and a NaN element never wins the
  magnitude scan, so a row of all NaNs quantizes to a zero block. That is the reference's behavior
  (`GGML_ASSERT` inside `nearest_int`), and no product path feeds these writers yet; if T-138 wires
  them into `ops`, the caller may want an error for a non-finite activation instead.
- **The clamp ggml writes in `quantize_row_q8_K_ref` is not ported**, as planned. The bound is real
  (`|value| ≤ amax` and `|iscale| = 127/amax`, so the product never leaves 127.00001), and the
  golden test runs ten blocks per case times seven cases through that `@intCast` with no trap in
  Debug. `@intCast` is checked in Debug, so an unported clamp would fail loudly rather than silently
  if that reasoning ever broke.
- The Q8_0 golden cases exercise 34-byte rows of 80 blocks (2720 bytes) and the Q8_K cases 292-byte
  rows of 10 blocks; no *short* row from the goldens reaches either writer, so the `NotBlockAligned`
  refusals are pinned only by the unit tests.
