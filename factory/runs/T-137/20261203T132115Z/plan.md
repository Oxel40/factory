PLAN
## T-137: ggml's dot product for the IQ formats

## 1. Goal

Port the five ggml `_generic` dot kernels for the IQ weight formats - IQ4_NL against a Q8_0 input
row, and IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S against a Q8_K row - so that each matvec golden case's
ggml half is reproduced bit for bit by Zig code that reuses the existing IQ grids and sign tables.

## 2. Assumptions

- The task started from the aborted attempt's product diff (`git diff 038896326ad7
  origin/factory/T-137-20261203T081254Z -- src tests bench build.zig build.zig.zon`), which
  `git apply --check` accepts at this base unchanged; the last round of that attempt was REVISE on
  measured items, and this plan folds those fixes into the shipped change rather than deferring
  them to a later round.
- The input rows are the matvec case's own `vec_dot` sections, written by the generator's
  `quantize_row_q8_0_ref` / `quantize_row_q8_K_ref`: Q8_0 blocks of 34 bytes (f16 scale, 32 int8
  quants) and Q8_K blocks of 292 bytes (f32 scale at byte 0, 256 int8 quants at byte 4, 16 i16
  group sums at byte 260). No new input format is needed.
- "Do not add second copies" covers the grids, `kmask_iq2xs`/`ksigns_iq2xs` and `kvalues_iq4nl` as
  well as the Q8_0/Q8_K block layouts: those are reached through their owners
  (`quant/iq_tables.zig`, `quant/iq4.zig`, `ops/vec_dot_q8_0.zig`, `ops/vec_dot_k_quants.zig`),
  whose layout names become `pub`. The IQ block byte counts stay local constants tied to
  `gguf/tensor_type.zig` by a `comptime` assert, the pattern of `ops/vec_dot_k_quants.zig`.
- All five kernels are ported whole, including the trailing factor (`0.25` for IQ3_XXS, `0.125`
  for IQ2_S, none for IQ3_S and the two IQ4 formats) and the exact integer/float split: integer
  sums inside a block, one float multiply per block against an f32 accumulator, ggml's
  `(int)(d * in_d)` product rounded back through the f16 scale where ggml rounds it.
  Revised during the build: the float multiply lands once per sub-block for IQ4_XS (ggml's
  `sumf += d1 * (sumi1 + sumi2)` with `d1` a per-sub-block float) and once per block for the other
  four; the shipped file's header states it that way.
- The `i32` accumulator cannot overflow for these formats: the widest grid byte is 255, the widest
  Q8 quant 127, the widest scale field 31 and a block holds 256 elements, so the widest K-block
  sum is 8 * 31 * 32 * 255 * 127 = 256,983,040, inside `i32`. Each dot asserts that bound on its
  accumulator, as `vec_dot_q8_0.zig` and `vec_dot_k_quants.zig` do.
  Revised during the build: the grids' widest bytes are measured, not assumed at 255. The new
  file's `comptime` block scans all three grids and asserts 62 (`iq3xxs_grid`), 15 (`iq3s_grid`)
  and 43 (`iq2s_grid`), and 127 for `kvalues_iq4nl`; the bounds the dots assert are built from
  those maxima: `iq4_block_sum_max` 8 * 32 * (32 * 127 * 127) = 132,128,768, `iq3_block_sum_max`
  8 * 31 * (4 * (2 * 4 * 62 * 127)) = 62,488,064 and `iq2s_block_sum_max`
  8 * 2 * 31 * (2 * (8 * 43 * 127)) = 43,338,496, each inside `i32`. The 255 above is the widest a
  `u8` byte could be and the product typed above reproduces neither it (8 * 31 * 32 * 255 * 127 =
  257,007,360) nor the bound the code asserts.

## 3. Files

- `src/ops/vec_dot_iq.zig` (new): the five dots, their block-layout constants, the shared helpers
  (`grid_byte`, `weight_scale`, `index_with_extra_bit`, `sign_factor`, `aux_scale`), the comptime
  layout asserts, and the unit tests for one block, the last block of a row, and a row of several
  blocks. Revised during the build: the helpers that ship are `grid_byte`, `entry_byte`,
  `weight_scale`, `sign_factor`, `iq3s_index`, `iq2s_index`, `iq3_pair_sum`, `iq2s_index_sum` and
  `iq4_pair`; there is no `index_with_extra_bit` and no `aux_scale` - the aux word's scale field
  and its four 7-bit sign codes are read where IQ3_XXS's own sub-block loop reads them.
- `src/ops.zig`: import the new file, re-export the five `dot_*` names, and register the file in
  the area's test block.
- `src/quant/iq4.zig`: `kvalues_iq4nl` becomes `pub` (already documented) so the two IQ4 dots read
  the table from its owner.
- `src/ops/vec_dot_q8_0.zig`: `block_scale`, `block_quant` and `q8_block_bytes` become `pub`, the
  Q8_0 layout readers the IQ4_NL dot uses.
- `src/ops/vec_dot_k_quants.zig`: `q8k_scale`, `q8k_quant` and `q8k_block_bytes` become `pub`, the
  Q8_K layout readers the four K-block dots use; `Dot` gains the doc comment its new `pub` needs.
- `tests/golden/matvec_test.zig`: add the five IQ formats to `vec_dot_ports` (input section bytes
  2920 for the four Q8_K formats, 2720 for IQ4_NL), so the existing bit-for-bit and
  "not-the-exact-dot" tests walk thirteen ports; update the two counters and the `want_differs`
  row counts those tests print, and the prose that states the port count.
- `tests/equivalent_mutants.jsonl`: append only, for a mutant no input can separate.

## 4. Design

New file's public API, all with the same shape as the existing dots:

```zig
pub fn dot_iq4_nl_q8_0(row: []const u8, input: []const u8) f32  // 18-byte blocks, 34-byte input
pub fn dot_iq4_xs_q8_K(row: []const u8, input: []const u8) f32  // 136 / 292
pub fn dot_iq3_xxs_q8_K(row: []const u8, input: []const u8) f32 // 98 / 292
pub fn dot_iq3_s_q8_K(row: []const u8, input: []const u8) f32   // 110 / 292
pub fn dot_iq2_s_q8_K(row: []const u8, input: []const u8) f32   // 82 / 292
```

Each asserts that the row is a whole number of its blocks and that the input row holds exactly the
matching number of Q8_0 / Q8_K blocks (`input.len == blocks * q8_block_bytes`), then returns the
sum. Inputs and outputs are byte slices; `row` holds one format's blocks contiguously, `input` one
row of input blocks, so a caller hands one weight row and one input row.

Layout constants of the new file (units last): `block_elements` 256 elements (`QK_K`),
`iq4_nl_elements` 32 elements, and one `*_block_bytes` per format tied by `comptime assert` to
`gguf/tensor_type.block_bytes`; the field offsets of each block as the ggml structs lay them out,
each named (`d_at`, `qs_at`, `qh_at`, `signs_at`, `scales_at`, `scales_l_at`, `scales_h_at`,
`aux_at`), and the per-format maxima that bound each integer sum, derived by arithmetic from the
grid widths and the Q8 quant range rather than typed. `sub_blocks` per format: 8 for IQ4_XS, 8 for
the three IQ3 and IQ2_S, 2 for IQ4_NL. Revised during the build: `subblock_count` is 8 and applies
to the four K-sized formats only; IQ4_NL is one block of 32 elements, looped as 16 code bytes
(`iq4_quant_bytes`), not two sub-blocks. The offsets ship as `d_at`, `iq4_nl_quants_at`,
`iq4_scales_h_at`, `iq4_scales_l_at`, `iq4_xs_quants_at`, `iq_codes_at`, `iq3_xxs_aux_at`,
`iq3_s_qh_at`, `iq3_s_signs_at`, `iq3_s_scales_at`, `iq2_s_signs_at`, `iq2_s_qh_at` and
`iq2_s_scales_at`.

Invariants, each pinned by a comptime assert:
- every block byte count equals `tensor_type.block_bytes` for that type, and equals the field sizes
  the ggml `static_assert` decomposes it into (d + scales + qs, no padding);
- the four grids and `kmask_iq2xs` are indexed inside their bounds: `iq3xxs_grid` with an 8-bit
  index, `iq3s_grid` with a 9-bit index, `iq2s_grid` with a 10-bit index, `kmask_iq2xs` one bit per
  element of an 8-element group;
- the extra index bit of IQ3_S and the two extra bits of IQ2_S sit above the code bits, pinned by
  an assert that `code | (extra << shift) == code + (extra << shift)` and that the assembled index
  stays inside the grid;
- each integer accumulator bound equals the arithmetic that derives it from field max, sub-block
  count, grid byte max and quant max, and the same bound is asserted at run time on the block sum.

Per-kernel arithmetic, ggml's exactly, in ggml's order:
- IQ4_NL/Q8_0: per block `d = f16(input.d) * f16(row.d)`, integer `sumi1` over the 16 quant bytes
  with the low nibble against input elements 0..15 and `sumi2` with the high nibble against 16..31,
  then `sumf += d * float(sumi1 + sumi2)`.
- IQ4_XS/Q8_K: `d = f16(row.d) * input.d` (the Q8_K scale is an f32), and for each of the eight
  `scales_l` nibbles a 6-bit scale, the low nibble or'ed with `(h << 4) & 0x30` and the high nibble
  with `(h << 2) & 0x30` of the shifting `scales_h`, each priced `d * (code - 32)` back through the
  rounded scale, one integer sum of 32 products per sub-block, `sumf += d * float(sumi1 + sumi2)`,
  with `h >>= 4` after each pair of sub-blocks; the sub-block's 16 code bytes come from
  `qs_at + 16 * sub`, ggml's `qs += 16` stride.
- IQ3_XXS/Q8_K: one aux u32 per sub-block, little-endian; its top 4 bits give `ls = 2 * field + 1`,
  its four 7-bit codes index `ksigns_iq2xs` for the four index pairs; each grid byte is the unsigned
  magnitude and bit `j` / `j + 4` of the signs byte flips it; `bsum += sumi * ls` per sub-block,
  `sumf += d * float(bsum)` per block, and `0.25 * sumf` once at the end.
- IQ3_S/Q8_K: 9-bit index `qs[i] | ((qh[g] << (8 - 2 * l)) & 256)` for the low index of a pair and
  `... << (7 - 2 * l) ...` for the high; the group's signs byte is stored, not looked up; two
  sub-blocks share one scales byte (low nibble first); `sumf += d * float(bsum)`, no trailing
  factor.
- IQ2_S/Q8_K: 10-bit index `qs[l] | ((qh[g] << (8 - 2 * l)) & 0x300)`; one group's two scales
  nibbles price its first and second half of 16 elements; `bsum += ls1 * sumi1 + ls2 * sumi2`;
  `sumf += d * float(bsum)`, and `0.125 * sumf` once at the end.

Assertions per function (at least two each): the whole-block and exact-input-count asserts of every
dot, the accumulator bound, and in the helpers an assert that the quants a pair reads lie inside
one input block.

## 5. Template

`src/ops/vec_dot_k_quants.zig` - the same shape for the Q8_K dots: block-layout constants tied to
`tensor_type`, three small input accessors, one `pub fn` per format with a block loop, an integer
block sum and one float multiply per block, comptime asserts, the `dot_refuses` forked-child helper
reused for the refusal cases, then fixtures. `src/ops/vec_dot_q8_0.zig` for the Q8_0 side of
IQ4_NL.

## 6. Steps

1. Apply the aborted attempt's product diff; `git apply --check` accepts it at this base. Check:
   `zig build test` exits 0 (that diff's last round was green on every gate).
2. Make `kvalues_iq4nl`, the Q8_0 accessors and the Q8_K accessors `pub`, and give `pub const Dot`
   its doc comment. Check: `zig build test` green, `pub_undocumented` back at the base value.
3. Read the five dots against the `*_generic` kernels in `ggml-cpu/quants.c` and the grids in
   `src/quant/iq_tables.zig`, and check each fixture's expected value against the table constants
   its own comment derives. Check: `zig build test` green.
4. Add the refusal inputs the previous attempt's evaluation measured as unpinned: per entry point,
   the over-long input row (one Q8 block too many) and the pair that answers. Check: each `==` to
   `>=` weakening of the input-length assert, and a deletion of that guard, makes
   `zig build test` fail.
5. Fix the comments the evaluation measured as false against their own asserts (the IQ2_S
   four-block sum, the IQ3_S `qh` sum, the sentence about the quant fixture rows). Check: each
   comment's arithmetic re-added by hand equals the asserted value.
6. Extend `vec_dot_ports` in `tests/golden/matvec_test.zig` to thirteen entries and fix the two
   counters and `want_differs` there. Check: the bit-for-bit test passes for all five new formats.
7. `zig fmt src build.zig`, `fitness/run.sh`, `mutate.sh`; kill survivors, re-paste the fence.
   Check: every gate passes, `mutants_survived` 0.

## 7. Tests

Golden (`tests/golden/matvec_test.zig`, existing test blocks, five new `vec_dot_ports` rows):
- "the thirteen vec_dot ports write ggml's half of their matvec cases bit for bit" - 16 rows per IQ
  format compared with the `u32` bits of the ggml half. A port that fell back to the exact f64
  arithmetic lands on `at.exact` and fails here.
- "no matvec vec_dot row answers the exact dot of the same row" - each new port's 16 rows differ
  from `exact_dots`; `want_differs` gains five 16s.
- the comptime row over `vec_dot_ports` keeps its "every ported format has a matvec case" assert and
  the port count assert moves from 8 to 13.

Unit (`src/ops/vec_dot_iq.zig`; values below are the ones the shipped tests assert, each re-derived
in the test comment from the grid/scale constants the same test re-pins):
- "one block of each IQ format dots its whole block against an all-ones input row" - a weight block
  of zero codes and `d = 1.0`, an input block of scale 1.0 and quants 1. Measured: IQ4_NL
  `-4064.0` (32 codes of `kvalues_iq4nl[0]`, -127), IQ4_XS the same -4064 per sub-block priced by
  scale code `0 - 32`, IQ3_XXS `256.0` (grid entry 0 is four bytes of 4, `ls = 1`, then
  the trailing 0.25), IQ3_S `256.0`, IQ2_S `256.0` before the trailing 0.125 factor. A missing
  trailing factor, an unfactored grid magnitude, or a scale field read as `field` rather than
  `2 * field + 1` moves one of these.
  Revised during the build: the test ships as "one block of each IQ format dotted with the all-ones
  input row", and its five asserted values are -4064.0, 1,040,384.0, 256.0, 256.0 and 256.0; the
  IQ2_S 256.0 is the value after the trailing 0.125, where the bullet above says before.
- "the sign of an IQ3_XXS element comes from its code in `ksigns_iq2xs`" - the aux word holding code
  1 for sub-block 0: `ksigns_iq2xs[1]` is 130, bits 1 and 7, so elements 1 and 7 of that sub-block
  flip against the same fixture with code 0. The same fixture with the code read from the wrong
  7-bit window answers something else.
  Revised during the build: `ksigns_iq2xs[1]` is `0x81` (129), bits 0 and 7, and the shipped test
  "an IQ3_XXS sign code flips its own pair's elements and its scale field prices one sub-block"
  asserts `grid[0] == 4`, `grid[1] == -4`, `ksigns_iq2xs[1] == 0x81`, expects 252.0 for that aux
  word and 308.0 once the same word's scale field is set to 1. It also covers the code read from
  the wrong window: sub-block 1's aux word holds code 1 and the row of all-zero codes answers 4.0.
- "the 9th and 10th index bits come from `qh`" - an IQ3_S block whose `qh` bit 0 is set (index 256,
  whose grid bytes are 7, 5, 9, 5) against an input row holding 1 at exactly those elements, and an
  IQ2_S block with the `0x300` half of the index set. Each asserts a value no index-bit-free read
  answers.
  Revised during the build: these ship as two tests over an all-ones quant row - "the qh byte adds
  one bit per IQ3_S index to the grid entry" (`iq3s_grid[256] == 0x0509_0507`, expects 278.0) and
  "the qh byte adds two bits per IQ2_S index to the grid entry"
  (`iq2s_grid[768] == 0x192b_0808_1908_2b08`, expects 269.0), each setting `qh[0]` alone so the
  other seven sub-blocks stay at code 0.
- "the last block of a row is dotted and no other block is skipped" - for each of the five formats a
  two-block row whose first block has `d = 0.0` and whose second is the fixture above: the answer is
  that fixture's value, and the mirrored row (non-zero first, zero second) answers the same. A loop
  that stopped one block short, or whose stride was one byte off, answers 0.0 or a different number.
- "a row of several blocks adds one float term per block" - a four-block row per format with
  distinct `d`, `qh`, `signs` and `scales` per block and matching Q8_K blocks: the expected value is
  the sum of the four per-block terms, so a block that reads another block's scale answers
  differently.
- "sub-block 3 is priced by its own code bytes, scale fields, qh byte and sign bytes" - a fixture
  that puts the sub-block under test in the middle of the block, so a stride of 1 code byte instead
  of 16, or a scale nibble taken from another sub-block, answers differently.
- "a cut IQ weight row or a mismatched input row is refused for every format" - through the
  `dot_refuses` helper `vec_dot_k_quants.zig` already has, four pairs per entry point: a row one
  byte over a whole block; a row of whole blocks against one Q8 block too few; the same row against
  one Q8 block too many (`&input ++ &input`); and one well-matched pair that answers, asserted with
  `!dot_refuses`. The too-many pair and the answering pair are what pin `input.len == …` against a
  weakening to `>=` and against deleting the guard whole - the sibling Q4_K/Q5_K/Q6_K test in
  `vec_dot_k_quants.zig` already carries that shape and kills the same plant there.
  Revised during the build: three tests of the list above ship under longer names and with their
  fixtures written out - "the last block of a row of two is dotted with its own input, and so is the
  first" (the zero-`d` block first, then mirrored, the second input block's quants doubled, so the
  answer is -8128.0 / 2,080,768.0 / 512.0 / 512.0 / 512.0 and the mirrored row half that);
  "a row of four blocks scales each block by its own d and its own sub-block scales" (zero codes,
  `d` 1.0, 2.0, 0.5 and 1.0 in order, one block carrying a non-zero first-sub-block scale field,
  against four identical input blocks - -18,288.0 / 4,677,664.0 / 2,112.0 / 3,072.0 / 2,112.0); and
  "sub-block 3 is priced by its own code bytes, scale fields, qh byte and sign bytes" keeps its
  name and now walks all four K-sized formats: 786,429.0 for IQ4_XS, 320.0 and 308.0 for IQ3_XXS,
  278.0 / 320.0 / 254.0 for IQ3_S, 269.0 / 288.0 and a signs-byte case for IQ2_S. Two tests the list
  above does not name also ship: "an IQ4 code byte's low nibble is the first element of its pair and
  its high nibble the 17th" (IQ4_NL -478.0, IQ4_XS 15,296.0) and "the stored sign bytes flip their
  own index's elements and one scales byte prices one half" (IQ3_S 2.0 with `signs[0] = 0x01` and
  `scales[0] = 0x10` and quants at elements 0 and 32, IQ2_S -3.0 with `signs[0] = 0xFF` and
  `scales[0] = 0x01` and a quant at element 0, and `kmask_iq2xs[0] == 0x01` re-pinned).

## 8. Fitness risks

| function | op | measured after the change |
| --- | --- | --- |
| tests | no_decrease | 713 base, 723 measured; the new file's 10 blocks are added, none removed |
| assertion-density | >= 2 | base 2.0020964360587, measured 2.028747433264887 (`asserts` 1017, `density_asserts` 988 over `density_functions` 487) |
| comment-ratio | <= 0.307 | base 0.303, measured 0.303 |
| line-citations-never-grow | no_increase | base 100, measured 100; new comments cite file and function only |
| symbols-never-grow | <= 0 | base 0, measured 0; every ggml name grepped in the checkout |
| line-length | <= 100 | base 100, measured 100 |
| pub-documented | no_increase (warn) | base 20, measured 20; the new `pub` names carry doc comments |
| function-length | <= 70 | base 65, measured 65 (`fn_lines_max`) |
| mutation | track | 300 mutants generated for the diff, 72 ran in 808 s at 6 jobs, 20 did not compile, 52 planted, 50 killed, 2 claimed equivalent, 0 survived |

```fitness-prediction
{
 "files": 82,
 "functions": 627,
 "tests": 723,
 "loc": 37751,
 "fn_lines_max": 65,
 "line_length_max": 100,
 "asserts": 1017,
 "assert_density": 2.028747433264887,
 "density_asserts": 988,
 "density_functions": 487,
 "recursive_fns": 0,
 "usize_count": 0,
 "todo_count": 0,
 "history_refs": 0,
 "parse_errors": 0,
 "unbounded_loops": 0,
 "swallowed_errors": 0,
 "allocation_sites": 14,
 "vacuous_asserts": 0,
 "guarded_asserts": 0,
 "layer_violations": 0,
 "import_cycles": 0,
 "unlisted_areas": 0,
 "alloc_untested_files": 0,
 "fuzz_tests": 6,
 "unreferenced_files": 0,
 "unregistered_files": 0,
 "build_ok": 1,
 "test_ok": 1,
 "test_releasesafe_ok": 1,
 "doc_lines_deleted": null,
 "fmt_ok": 1,
 "dependencies": 0,
 "inspect_real_ok": 1,
 "mutation_ok": null,
 "fuzz_ok": 1,
 "fuzz_edges": 845,
 "golden_regen_ok": 1,
 "citations_bad": 0,
 "symbols_bad": 0,
 "line_citations": 100,
 "comment_ratio": 0.303,
 "pub_undocumented": 20,
 "forward_ok": 1,
 "forward_layers": 36,
 "forward_rel_l2_layer0": 0.010235526084745088,
 "forward_routes_matched": 0
}
```

## 9. Out of scope

- Wiring these dots into the forward pass (`ops/matvec` callers, the graph, the dequantize path):
  the task's acceptance is the matvec parity and the unit tests, so the new entry points are
  reached only from the golden matvec test and their own tests.
- Any SIMD/vec_dot width change, any new quantizer, any new golden generator or golden byte: the
  inputs are the matvec cases T-134 wrote and the quantizers T-135 shipped.
- The IQ grid and sign tables themselves (`src/quant/iq_tables.zig`) and the IQ block writers: they
  are read as they are, never copied.
- A repo-wide split of `assert(a and b)` into two asserts; that is a human-ordered sweep, and this
  change matches the convention of the files it sits beside.
