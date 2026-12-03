VERDICT: REVISE

The eight ports are correct: I read all of them against the C kernels and the block structs
(`ggml-common.h`, `ggml-cpu/quants.c`) and they match field-for-field and step-for-step, and 128
golden rows come out bit for bit. What is missing is the unit-test half of the task's acceptance
line and two of plan §7's test rows.

1. `src/ops/vec_dot_k_quants.zig:294` - the file has **one** test block, and it asserts two
   constants, not behaviour. Plan §7 (`plan.md:139` "Unit, in each new `src/ops/` file:", `:141`
   one block, `:144` the last block of a row, `:147-150` "for the K-quants a fixture where only
   the 8-lane split of `sums`/`aux32` gives the recorded value") asks for per-file fixtures, and
   the task's acceptance line ("Unit tests cover one block, the last block of a row, and a row of
   several blocks") is unmet for 3 of the 8 ports. The implementer's Deviation 3 says §7's unit
   list "is written for Q8_0/Q2_0 and the floats only" - it is not: `plan.md:139` says *each* new
   file. Write, in `src/ops/vec_dot_k_quants.zig`: a hand-built Q4_K (and Q5_K, Q6_K) block with
   scales of 1.0 against a hand-built Q8_K block, asserting the exact `f32`; a row whose only
   non-zero weight block is the last one, answering that block's value and not 0; three blocks
   with different scales asserting the exact total; and the §7 lane fixture - one where a single
   accumulator carried across blocks instead of `aux32` reset per block and `sums` kept across
   blocks answers something else. (My plant of `sums[lane] += ...` -> `sums[0] += ...` is caught
   only by the golden test today: it failed
   `matvec_test.test.the eight vec_dot ports write ggml's half of their matvec cases bit for bit`
   and nothing else, `854/855 tests passed`.)
2. Plan §7's `sizes` row (`plan.md:151-153`) is unwritten for all three new files, so no input
   reaches the ten size asserts. Measured in a scratch copy: replacing every one of them
   (`src/ops/vec_dot_float.zig` 4, `src/ops/vec_dot_q8_0.zig` 4, `src/ops/vec_dot_k_quants.zig` 2)
   with `if (true) {} else assert(...)` gives `Build Summary: 31/31 steps succeeded; 855/855 tests
   passed` - the mutation tool plants nothing on `assert` lines, so a wrong guard is invisible.
   Add `std.testing.expectPanics` cases per dot: a row one byte short of a block, and an `input`
   with one Q8_K/Q8_0 block too few and one too many (`dot_q2_0`'s two-blocks-per-block relation
   and the floats' `row.len == input.len` included). Do **not** delete asserts to make room:
   `assert_density` is 2.0021 against a floor of 2.0.
3. `tests/golden/matvec_test.zig` - plan §7's second golden test, `no matvec vec_dot row equals
   the exact dot of the same row` (`plan.md:132-136`), is not written (Deviation 2 admits it). The
   argument that the bit-for-bit comparison against `at.ggml` already covers the negative space is
   true - I read the golden's Q8_K sections and their `bsums` are 160/160 non-zero, so the `dmin`
   term is exercised - but the plan's own assertion is not in the tree. Write it: for each of the
   eight ports at least one row's bits differ from `at.exact` (`matvec_sections` already returns
   both halves, `tests/golden/matvec_test.zig:108-109`), with the per-format count asserted.
4. `round-1/implementer.md:76-80` (Deviation 5) - fix in the round-2 report. It corrects "three
   §7/§4 fixture expectations" that the plan never wrote: `grep -nE "75|14\.0|140\.0|4200|120\.0|70
   quants" plan.md` prints nothing. The plan's real wrong fixture arithmetic is
   `plan.md:155` ("the row of codes `00 01 10 11` sums to 3 quants; a bias of 8 ... answers -10"),
   which the shipped test answers `2.0` and `-64.0` (`src/ops/vec_dot_q8_0.zig:189,195`) - name
   that line instead, or record `Deviations from the plan` for it.

## Nits (non-blocking)

- `src/ops/vec_dot_float.zig:103-105` - the comment claims the byte order is pinned and then
  repeats the *identical* call and expectation from line 100 (`dot_f16(&.{0x00,0x40},
  &.{0x00,0x3C})` == 2.0 twice), so the second assert pins nothing. Either drop lines 103-105, or
  make the claim a test: `dot_f16(&.{0x40,0x00}, &.{0x3C,0x00})` answers
  `0x2D70_0000` = `1.3642420526593924e-11` (measured with the cast, not by arithmetic), which is
  what the comment says the reversed read gives.
- `src/ops/vec_dot_k_quants.zig:2-3` - "`ops/matvec.zig`'s caller hands these a row of the input
  quantized by `quant/q8_k.zig`" names a caller that is not in the tree: `grep -rn "dot_q4_k" src/`
  reaches only `src/ops.zig:70` (the re-export) and the golden test, and plan §2 puts the model
  layer's dispatch at T-138. Reword to name the producer without asserting a caller ("a caller
  would hand these a row quantized by `quant/q8_k.zig`"), or drop the clause.

## Notes

- Plan conformance was grepped, not remembered. Deviations 1 (`plan.md:66` "two of them per Q2_0
  block"), 2 (`plan.md:132`), 3 (`plan.md:151`) and 4 (`block_lanes` appears nowhere in plan.md)
  cite real plan text; Deviation 5 does not (item 4 above). Deviation 4's split is legitimate:
  `fn_lines_max` is 65 against a 70 gate.
- Mutation gate was informative this round, unlike a comment-only diff: `mutants_planted 156,
  153 killed, 0 survivors, 3 claimed equivalent, 61 invalid`, and all three claims hold when
  checked against the structs - `q6_ql_at` is 0 (`block_q6_K` puts `ql` first: `ggml-common.h`
  `uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; ggml_half d;`, matching
  `q6_ql_at = 0`, `q6_qh_at = 128`, `q6_scales_at = 192`, `q6_d_at = 208`), and `q6_scale_max`
  127 -> 128 is unreachable because the scale is read `@as(i8, @bitCast(byte))`, in -128..127, and
  that assert is its only reader.
- Hand plants I ran in a scratch copy (`src tests build.zig build.zig.zon`, own
  `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`): clean tree `31/31 steps succeeded`; K-quant lane
  collapse -> 1 failure (the new golden test), `854/855`; ten size asserts neutered -> 0 failures,
  `855/855` (item 2); one bit flipped in the ggml half of `tests/golden/ops/matvec.bin` (byte
  36220, q4_k case) with `.zig-cache` and both caches removed -> 3 failures, `852/855`, the new
  test among them, so the new test does read the golden bytes and fails when they move. The value
  at that offset is `-0.30913808941841125`, the Q4_K number the implementer's report quotes.
- Faithfulness I checked line by line against the reference, since no mutant reaches it:
  `block_q8_K` is `{float d; int8_t qs[256]; int16_t bsums[16];}` -> `q8k_scale_bytes = 4`,
  `q8k_quants_at = 4`, `q8k_sums_at = 260` are right, and the golden's stored `bsums` equal the
  group sums of its `qs` for all 160 fields; `sumi += bsums[j] * mins[j/2]`, `d = f16(x.d) * y.d`,
  `sums[l] += d * aux32[l]`, `sumf -= dmin * sumi` per block and `sumf += sums[l]` after the loop
  match `ggml_vec_dot_q4_K_q8_K_generic` and `_q5_K_` exactly, with no min term for Q6_K;
  Q2_0 matches `ggml_vec_dot_q2_0_q8_0_generic`'s `qs[k*8 + b]`, `qy[b*4 + c]`, bias 1, `sumi +=
  d1 * sumi_block`, `sumf += d0 * sumi`; Q6_K's `ql`/`qh` indexing (`half*64 + (quarter%2)*32`,
  shift `2*quarter`, bias -32) matches the repack loop; Q5_K's 16's bit is bit `index/32` of
  `qh[index%32]`, matching `m` doubling per sub-block.
- The ten "cannot fire for any well-formed block" bound asserts (`scale <= 63`, `code <=
  weight_max(kind)`, `aux32[lane] <= k_aux32_max`, ...) are the pattern `src/quant/` already uses
  and are the reason `assert_density` sits at 2.0021; they stay.
