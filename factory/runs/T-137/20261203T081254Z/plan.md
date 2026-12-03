PLAN
## T-137: ggml's dot product for the IQ formats

## 1. Goal

Port the five ggml `_generic` dot kernels for the IQ weight formats - IQ4_NL against a Q8_0 input
row, and IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S against a Q8_K row - so that each matvec golden case's
ggml half is reproduced bit for bit by Zig code that reuses the existing IQ grids and sign tables.

## 2. Assumptions

- The input rows are the matvec case's own `vec_dot` sections, written by the generator's
  `quantize_row_q8_0_ref` / `quantize_row_q8_K_ref`: Q8_0 blocks of 34 bytes (f16 scale, 32 int8
  quants) and Q8_K blocks of 292 bytes (f32 scale at byte 0, 256 int8 quants at byte 4, 16 i16
  group sums at byte 260). No new input format is needed.
- "Do not add second copies" covers the grids, `kmask_iq2xs`/`ksigns_iq2xs` and `kvalues_iq4nl` as
  well as the Q8_0/Q8_K block layouts: those are reached through their owners
  (`quant/iq_tables.zig`, `quant/iq4.zig`, `ops/vec_dot_q8_0.zig`, `ops/vec_dot_k_quants.zig`),
  whose layout names become `pub`. The IQ block byte counts stay local constants tied to
  `gguf/tensor_type.zig` by a `comptime` assert, the pattern of `ops/vec_dot_k_quants.zig`.
- All five kernels are ported whole, including the trailing factor (`0.25f` for IQ3_XXS, `0.125f`
  for IQ2_S, none for IQ3_S and the two IQ4 formats) and the exact integer/float split: integer
  sums inside a block, one float multiply per block against an f32 accumulator.
- The `i32` accumulator cannot overflow for these formats: the widest grid byte is 255, the widest
  Q8 quant 127, the widest scale field 31 and a block holds 256 elements, so the widest block sum
  is 8 * 31 * 32 * 255 * 127 = 256,983,040, inside `i32`. Each dot asserts that bound on its
  accumulator, as `vec_dot_q8_0.zig` and `vec_dot_k_quants.zig` do.

## 3. Files

- `src/ops/vec_dot_iq.zig` (new): the five dots, their block-layout constants, the shared helpers
  (`grid_byte`, `sign_factor`, `pair_sum`, `iq2s_index_sum`), the comptime layout asserts, and the
  unit tests for one block, the last block of a row, and a row of several blocks.
- `src/ops.zig`: import the new file, re-export the five `dot_*` names, and register the file in
  the area's test block.
- `src/quant/iq4.zig`: `kvalues_iq4nl` becomes `pub` (already documented) so the two IQ4 dots read
  the table from its owner.
- `src/ops/vec_dot_q8_0.zig`: `block_scale`, `block_quant` and `q8_block_bytes` become `pub`, the
  Q8_0 layout reader the IQ4_NL dot uses.
- `src/ops/vec_dot_k_quants.zig`: `q8k_scale`, `q8k_quant` and `q8k_block_bytes` become `pub`, the
  Q8_K layout readers the four K-block dots use.
- `tests/golden/matvec_test.zig`: add the five IQ formats to `vec_dot_ports` (input section bytes
  2920 for the four Q8_K formats, 2720 for IQ4_NL), so the existing bit-for-bit and
  "not-the-exact-dot" tests walk thirteen ports; update the two counters and the
  `want_differs` row counts those tests print, and the prose that states the port count.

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
matching number of Q8_0 / Q8_K blocks, then returns the sum. Inputs and outputs are byte slices;
`row` holds one format's blocks contiguously, `input` one row of input blocks, so a caller hands
one weight row and one input row.

Layout constants of the new file (units last): `block_elements` 256 elements (`QK_K`),
`iq4_nl_elements` 32 elements, `iq4_nl_block_bytes` 18 bytes, `iq4_xs_block_bytes` 136 bytes,
`iq3_xxs_block_bytes` 98 bytes, `iq3_s_block_bytes` 110 bytes, `iq2_s_block_bytes` 82 bytes,
`half_bytes` 2 bytes, `grid_entry_bytes` 4 bytes for the u32-packed IQ3 grids and 8 for the
u64-packed IQ2_S grid, `iq4_quant_bytes` 16 bytes per sub-block, `sign_code_bits` 7 bits,
`nibble_bits` 4 bits, `scale_bias` 32 quant steps (IQ4_XS), `scale_field_max` 31,
`byte_mask` 0xff, `block_sum_max` 256,983,040 quants, `iq4_block_sum_max` 516,128 quants.
Offsets per format, as the structs of `ggml/src/ggml-common.h` lay them out: IQ4_XS `scales_h` at
byte 2, `scales_l` at 4, `qs` at 6; IQ3_XXS indices at 2 and the 8 aux words at 66; IQ3_S `qs` at
2, `qh` at 66, `signs` at 74, `scales` at 106; IQ2_S indices at 2, the sign masks at 34 (ggml's
`qs + QK_K/8`), `qh` at 66, `scales` at 74.

Invariants, each pinned by a comptime assert:
- every block byte count equals `tensor_type.block_bytes` for that type, and equals the field sizes
  the ggml `static_assert` decomposes it into (d + scales + qs, no padding);
- the four grids and `kmask_iq2xs` are indexed inside their bounds: `iq3xxs_grid.len` 256 with an
  8-bit index, `iq3s_grid.len` 512 with a 9-bit index (`grid_index_bits`), `iq2s_grid.len` 1024
  with a 10-bit index, `kmask_iq2xs.len` 8 one bit per element of an 8-element group;
- `2 * sign_code_bits + scale_field_bits + 1 == 32`, the aux word of IQ3_XXS holds four 7-bit sign
  codes and one 4-bit scale field and nothing else;
- `block_sum_max == 8 * scale_field_max * 32 * byte_mask * 127` and the per-dot accumulator
  asserts hold the same bound at run time.

Per-kernel arithmetic, ggml's exactly, in ggml's order:
- IQ4_NL/Q8_0: per block `d = f16(input.d) * f16(row.d)`, integer `sumi1` over the 16 quant bytes
  with the low nibble against input elements 0..15 and `sumi2` with the high nibble against 16..31,
  then `sumf += d * float(sumi1 + sumi2)`.
- IQ4_XS/Q8_K: `d4d8 = f16(row.d) * input.d` (the Q8_K scale is an f32), and for each of the four
  `scales_l` bytes two 6-bit scales, the low nibble or'ed with `(h << 4) & 0x30` and the high nibble
  with `(h << 2) & 0x30` of the shifting `scales_h`, each `d4d8 * (ls - 32)`, one integer sum of 32
  products per sub-block, `sumf += d * float(sumi1 + sumi2)`, with `h >>= 4` after each pair.
- IQ3_XXS/Q8_K: one aux u32 per sub-block, little-endian; its top 4 bits give
  `ls = 2*field + 1`, its four 7-bit codes index `ksigns_iq2xs` for the four index pairs; each grid
  byte is the unsigned magnitude and bit `j` / `j+4` of the signs byte flips it;
  `bsum += sumi * ls` per sub-block, `sumf += d * float(bsum)` per block, and `0.25f * sumf` once at
  the end.
- IQ3_S/Q8_K: 9-bit index `qs[i] | ((qh[g] << (8-2*l)) & 256)` for the low index of a pair and
  `... << (7-2*l) ...` for the high; the group's signs byte is stored, not looked up; two sub-blocks
  share one scales byte (low nibble first); `sumf += d * float(bsum)`, no trailing factor.
- IQ2_S/Q8_K: 10-bit index `qs[l] | ((qh[g] << (8-2*l)) & 0x300)`; one group's two scales nibbles
  price its first and second half of 16 elements; `bsum += ls1*sumi1 + ls2*sumi2`;
  `sumf += d * float(bsum)`, and `0.125f * sumf` once at the end.

Assertions per function (at least two each): the whole-block and matching-input-count asserts of
every dot, the accumulator bound, and in the helpers an assert that the eight quants a pair reads
lie inside one input block.

## 5. Template

`src/ops/vec_dot_k_quants.zig` - the same shape for the Q8_K dots: block-layout constants tied to
`tensor_type`, three small input accessors, one `pub fn` per format with a block loop, an integer
block sum and one float multiply per block, comptime asserts, then fixtures and a refusal test.
`src/ops/vec_dot_q8_0.zig` for the Q8_0 side of IQ4_NL.

## 6. Steps

1. Make `kvalues_iq4nl`, the Q8_0 accessors and the Q8_K accessors `pub`; `zig build test` stays
   green with no other edit.
2. Write `src/ops/vec_dot_iq.zig`: constants and comptime asserts, then `dot_iq4_nl_q8_0` and
   `dot_iq4_xs_q8_K`. Check: `zig build test` green after registering the file in `src/ops.zig`.
3. Add `dot_iq3_xxs_q8_K`, `dot_iq3_s_q8_K`, `dot_iq2_s_q8_K` and the shared helpers.
   Check: `zig build test` green.
4. Add the unit tests of the new file (one block, last block, several blocks, refusal of a cut row).
   Check: `zig build test` prints its new test count and exits 0.
5. Extend `vec_dot_ports` in `tests/golden/matvec_test.zig` to thirteen entries and fix the two
   counters and `want_differs` there. Check: the bit-for-bit test passes for all five new formats.
6. `zig fmt src build.zig`, `fitness/run.sh`, `mutate.sh`; kill survivors, re-paste the fence.
   Check: every gate passes, `mutants_survived` 0.

## 7. Tests

Golden (`tests/golden/matvec_test.zig`, existing test blocks, five new `vec_dot_ports` rows):
- "the thirteen vec_dot ports write ggml's half of their matvec cases bit for bit" - 16 rows per IQ
  format compared with `u32` bits of the ggml half; `pinned_rows` 13*16 = 208. A port that fell back
  to the exact f64 arithmetic lands on `at.exact` and fails here.
- "no matvec vec_dot row answers the exact dot of the same row" - each new port's 16 rows differ
  from `exact_dots`; `want_differs` gains five 16s.
- the comptime row over `vec_dot_ports` keeps its "every ported format has a matvec case" assert and
  the port count assert moves from 8 to 13.

Unit (`src/ops/vec_dot_iq.zig`). Each fixture is hand-built and its expected value is derived in the
comment from the table constants the test re-pins with `comptime assert`s:
- "one block of each IQ format dots its whole block against an all-ones input row" - a weight block
  of zero codes and d = 1.0, an input block of scale 1.0 and quants 1. Asserts the five answers
  1016.0 (IQ4_NL: 32 codes of table entry 0, -127, times both 1.0 scales), 1040384.0 (IQ4_XS: the
  same -4064 per sub-block scaled by `0 - 32`), 256.0 (IQ3_XXS: grid entry 0 = four bytes of 4,
  `ls` 1, then the trailing 0.25), 256.0 (IQ3_S: entry 0 = four bytes of 1), 32.0 (IQ2_S: entry 0,
  then 0.125). A missing trailing factor, an unfactored grid magnitude, or a scale field read as
  `field` rather than `2*field + 1` moves one of these.
- "the sign of an IQ3_XXS element comes from its code in `ksigns_iq2xs`" - aux word with the code 1
  for sub-block 0: `ksigns_iq2xs[1]` is 130, bits 1 and 7, so elements 1 and 7 of that sub-block
  flip and the answer is 28.0 instead of 32.0 (per-sub-block) - the same fixture with the code read
  from the wrong 7-bit window answers something else.
- "the 9th and 10th index bits come from `qh`" - an IQ3_S block with `qh` bit 0 set (index 256 =
  grid bytes 7, 5, 9, 5) against an input row holding 1 at exactly those elements, and an IQ2_S
  block with the `0x300` half of the index set. Each asserts a value that no index-bit-free read
  answers.
- "the last block of a row is dotted and no other block is skipped" - for each of the five formats a
  two-block row whose first block has d = 0.0 and whose second is the fixture of the first test: the
  answer is that fixture's value, and the mirrored row (non-zero first, zero second) answers the
  same. A row whose loop stopped one block short, or whose stride was one byte off, answers 0.0 or
  a different number.
- "a row of several blocks adds one float term per block" - a four-block IQ3_S row with d = 1.0,
  2.0, 4.0 and 0.0 and the matching four Q8_K blocks with d = 1.0, 1.0, 2.0, 1.0: the expected value
  is the sum of the four per-block terms, with each block reading its own `d`, `qh`, `signs` and
  `scales`.
- "a dot refuses a cut row and an input row of another block count" - each of the five dots, through
  the forked-child helper `vec_dot_k_quants.zig` already has: a row one byte over a whole block, a
  row of whole blocks against one Q8 block too few and one too many, and one priced pair that
  answers.

## 8. Fitness risks

| function | op | measured after the change |
| --- | --- | --- |
| tests | no_increase | 713 -> the new file's blocks plus none removed |
| assertion-density | >= 2 | base 2.0020964360587, new code asserts >= 2 per function |
| comment-ratio | <= 0.307 | base 0.303, new file kept under 0.30 |
| line-citations-never-grow | no_increase | base 100, new comments cite file and function only |
| symbols-never-grow | <= 0 | base 0, every ggml name grepped in the checkout |
| function-length | <= 70 | the five dots stay under the cap; base 65 |
| assertion-density risk | - | the golden file's `vec_dot_ports` rows add no asserts of their own, so the new src file carries the density |
| mutation (not a gate) | track | not run yet at plan time |

```fitness-prediction
{
  "files": 81,
  "functions": 601,
  "tests": 713,
  "loc": 36821,
  "fn_lines_max": 65,
  "line_length_max": 100,
  "asserts": 984,
  "assert_density": 2.0020964360587,
  "density_asserts": 955,
  "density_functions": 477,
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
  "fuzz_edges": 822,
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
