VERDICT: APPROVE

## 1. Plan conformance

Every §3–§7 step is done, and the diff touches exactly the files §3 names: `src/ops/vec_dot_iq.zig`
(new, 908 lines), `src/ops.zig` (import, five exports, one test-import anchor line),
`src/ops/vec_dot_q8_0.zig` / `src/ops/vec_dot_k_quants.zig` / `src/quant/iq4.zig` (visibility only —
`q8_block_bytes`, `block_scale`, `block_quant`, `q8k_block_bytes`, `q8k_scale`, `q8k_quant`, `Dot`,
`dot_refuses`, `kvalues_iq4nl`, `scale_low_bits`, `scale_bias`, `scale_code` become `pub`; no product
line changed behaviour), `tests/golden/matvec_test.zig` (five new `vec_dot_ports` rows, `8 → 13`,
`want_differs` gains five 16s, two comments), `tests/equivalent_mutants.jsonl` (two appends). No
forward-pass wiring, no new area, no second copy of a grid or sign table: the dots read
`quant/iq_tables.zig`, `quant/iq4.zig` and the two sibling block layouts. Nothing beyond the plan.

All seven `## Deviations from the plan` items were grepped in `plan.md` (the ones I read at the cited
lines: `plan.md:35` `8 * 31 * 32 * 255 * 127 = 256,983,040`; `:49`/`:53` the helper list; `:91`
`sub_blocks`; `:190` `ksigns_iq2xs[1]` is 130; `:183` IQ2_S `256.0` before the factor; `:199`,
`:207`, `:211` the three test names). None is a phantom, and the two that dispute a number are right
and I re-measured them:

- `awk 'BEGIN{print 8*31*32*255*127}'` → `257007360`, not the plan's `256,983,040`; and the shipped
  bounds are the measured-grid ones: `awk` reproduces 132,128,768 / 62,488,064 / 43,338,496, which
  are exactly what `src/ops/vec_dot_iq.zig:104-115` computes.
- `ggml-common.h:513` `GGML_TABLE_BEGIN(uint8_t, ksigns_iq2xs, 128)` starts
  `0, 129, 130, 3, …`, so entry 1 is 129 = `0x81` (bits 0 and 7); the plan's 130 is entry **2**.

## 2. Correctness

Read against the reference, not the report. `ggml/src/ggml-cpu/quants.c`'s five `_generic` kernels,
printed in full, match the Zig field by field:

- Block layout (`ggml-common.h` structs read this session): `block_iq4_nl` 2+16 = 18,
  `block_iq4_xs` 2+2+4+128 = 136, `block_iq3_xxs` 2+96 = 98, `block_iq3_s` 2+64+8+32+4 = 110,
  `block_iq2_s` 2+64+8+8 = 82 — the Zig offsets at `:67-79` and the `comptime` asserts at `:133-141`
  reproduce them, including ggml reading IQ2_S signs as `qs + QK_K/8` inside the 64-byte `qs` run.
- Index-bit maps: C `(qh << (8-2*l)) & 256` / `(qh << (7-2*l)) & 256` are bits `2l`, `2l+1`
  (`iq3s_index`, `:250-257`); C `(qh << (8-2*l) & 0x300)` is bits `2l`, `2l+1` (`iq2s_index`,
  `:262-269`). Sign indexing `signs[sub*4 + pair]` matches C's `signs += 4` per sub-block.
- Arithmetic order, which is the bit-exactness crux: C `sumf += d * (sumi1 + sumi2)` for IQ4 (exact
  i32 either way), C `d4d8 = FP16(x.d)*y.d`, `d1 = d4d8*(ls-32)`, `sumf += d1*(sumi1+sumi2)` is
  `d4d8 * @floatFromInt(code - 32)` then `sumf += scale * @floatFromInt(sumi)` (`:351-373`) — same
  association; `sumf += d * bsum` per block for the other four, with `*s = 0.25f * sumf` /
  `0.125f * sumf` only at the end (`:416`, `:513`) and no factor for IQ3_S/IQ4_NL.
- `iq4.scale_code` (`src/quant/iq4.zig:122-136`) gives sub-block *s* the high bits `scales_h`
  bits `2s+2, 2s+3`, which is C's `((h << 4) & 0x30)` / `((h << 2) & 0x30)` with `h >>= 4` per pair.

I hand-derived the shipped expected values rather than trusting the comments: −4064, 1,040,384,
256, 256, 256 (one block); −18,288 = −4064 × 4.5; 4,677,664 = 1,040,384 + 2,080,768 +
(125,984 + 7 × 130,048) + 520,192; 2,112 = 0.25 × (3,584 + 4,864); 3,072 = 896 + 1,984 + 192;
2,112 = 0.125 × (7,168 + 7,936 + 1,792); 278 = 26 + 4 + 3 × 8 + 7 × 32; 269, 252, 308, 320, 254,
288, −3, −478, 15,296 all reproduce from the table entries the tests re-pin. Every i32 accumulator
has a named bound and the run-time asserts are valid (not tight-but-wrong): 516,128 ≤ 8 × 32 ×
516,128 = 132,128,768 < 2³¹, etc.

Acceptance item: `tests/golden/matvec_test.zig` compares `port.dot(...)` against the stored ggml
half bit for bit (`@bitCast(got) == @bitCast(f32_at(at.ggml, …))`) for 16 rows per IQ format, pins
`walked_rows == 16` per port and `pinned_rows == 13 * case_row_count_max`, and the companion test
asserts 16 of 16 rows differ from `exact_dots` — so it is not the op compared with itself.

## 3. TigerStyle (evaluator checklist)

Loops are all `for (0..named_const)` with named limits; no recursion, no allocation, no `usize`
(`grep -c usize` over the new file: 0), no line-number citation added (`line_citations` 100,
unchanged), `fn_lines_max` 65, 100 columns. Asserts pair a comptime bound with a runtime one and
bound arguments, results and invariants; the refusal asserts are paired with `!dot_refuses` on the
matched pair, which is what stops the negative-space test being one-sided. Compound asserts use
`and`, matching the sibling files (`vec_dot_k_quants.zig:143,151,152`). Names are snake_case
(`dot_iq4_xs_q8_K` keeps ggml's `Q8_K`, consistent with the port). Panicking on a cut row is a
programmer-error assert, matching the area's existing dots, and no CLI path reaches these.
Two comment clauses are wrong — in `## Nits`.

## 4. Mutants

The tool ran 108 of 300 planted mutants, 86 of 88 killed, 20 never compiled, 0 survived; it is
budget-truncated, so I planted by hand in a copy of `src tests build.zig build.zig.zon` under
`$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`. Control, fresh caches:
`Build Summary: 31/31 steps succeeded; 875/875 tests passed`, exit 0. Eight plants, one per bash
call, each reverted (the copy was `diff`-identical to the worktree afterwards):

| # | plant | result |
|---|---|---|
| A | `:518-519` IQ2_S `scales & 0x0f` ↔ `scales >> 4` (two same-typed scales swapped) | `28/31 steps; 873/875 (1 failed, 1 crashed)` |
| B | `:465` IQ3_S signs index `sub*4+pair` → `sub+pair*4` | `28/31; 873/875` |
| C | `:190` `grid_byte` byte order reversed (`3 - index`, endianness of the u32 grids) | `29/31; 874/875` — golden test only |
| D | `:452/459` IQ3_S `qh` bit index swapped between a pair's two code bytes | `29/31; 874/875` — golden only |
| F | `:406-407` IQ3_XXS pair's two grid entries swapped (`code_at` ↔ `code_at + 1`) | `29/31; 874/875` — golden only |
| E | `:396` IQ3_XXS aux word read `.big` (endianness) | `28/31; 871/875 (1 failed, 3 crashed)` |
| G | `:484` IQ2_S `input.len ==` → `>=` (guard weakening, the plan's §6 step 4 plant) | `29/31; 874/875 (1 crashed)` |
| H | `:88` `sign_code_mask 0x7f` → `0xff` | `28/31; 870/875 (5 crashed)` |

8 of 8 killed, so every plant I could design for this diff dies; C, D and F die only in the golden
matvec test, which is the layer that pins them (real quantized rows carry asymmetric grid entries and
non-zero `qh`), so I do not file them as gaps.

Both `## Deviations` equivalent-mutant claims are judged **valid**: the differing operand is the
declared `const d_at: u32 = 0;` (`:67`) and `at` is `u64`, so `at + d_at`, `at - d_at` and `at` are
the same byte index for every input — no test can separate them.

## 5. Metric gaming

None found. The unit tests assert derived constants (each expected value is reproducible from the
table entries the same test re-pins), not restated guards; nothing was split to dodge the 70-line
limit; `tests` 713 → 723 are real blocks; the new file is anchored (plants E and G failed in
`ops.vec_dot_iq.test.…`, so its code is compiled and run).

## Nits (non-blocking)

- `src/ops/vec_dot_iq.zig:37` — the doc comment over `subblock_count` says "every IQ4 and IQ3 format
  keeps two indices per quant byte, IQ2_S one per element". False for both named formats: the code
  and C consume 16 code bytes per 32-element IQ4 sub-block (2 indices/byte), 8 per IQ3_XXS and IQ3_S
  sub-block (`sub * (2 * iq3_pair_count)` at `:403`, `:445`; C `q3 += 8`, `qs += 8`) and 4 per IQ2_S
  (`sub * iq2s_index_count` at `:493`; C `qs += 4`), so IQ3 keeps one index per code byte (4 elements
  each) and IQ2_S one per code byte (8 elements each). State those three counts, or drop the clause:
  a next-task implementer porting IQ2_XS/IQ1_S reads strides off this sentence.
- `src/ops/vec_dot_iq.zig:426` — "IQ3_S ends without the trailing factor IQ3_XXS and IQ2_S end with,
  as its two `*_generic` kernels do." ggml has exactly one IQ3_S generic kernel
  (`grep -rn "ggml_vec_dot_iq3_s_q8_K_generic" ggml/src` → one definition in `ggml-cpu/quants.c`, the
  rest are callers), and the other reading (the two IQ3 kernels) is false too, because
  `ggml_vec_dot_iq3_xxs_q8_K_generic` ends `*s = 0.25f * sumf`. Cite the one kernel: "as
  `ggml_vec_dot_iq3_s_q8_K_generic` does, where IQ3_XXS and IQ2_S end with `0.25f` and `0.125f`".

## Notes (retro-facing, no action)

- The `no-surviving-mutants` gate was **partially informative** this round: `mutate.sh` reported
  "Only the first 108 of 300 ran" (the implementer's two earlier runs reached 54 and 72, cut by the
  900 s idle ceiling). Green here means 88 ran, not 300. The eight hand plants above are what cover
  the unrun two thirds (the IQ3_S/IQ2_S bodies and the test bodies, which the tool never plants in).
- One `Revised during the build` note in `plan.md` §7 over-claims coverage: it says the IQ3_XXS sign
  test "also covers the code read from the wrong window: sub-block 1's aux word holds code 1 and the
  row of all-zero codes answers 4.0". No such assert ships (the test has 252.0 and 308.0 only), and
  `4.0` is not the value any such fixture answers. The thing it describes *is* pinned: plant H
  (`sign_code_mask 0x7f → 0xff`) crashes 5 tests, and the 252.0 assert kills the `* pair` window
  stride. Plan-file text is not editable by an implementer, so this is not a nit.
- The `row.len % block_bytes == 0` guard is not separable from the `@divExact` on the next line — any
  non-whole row panics either way — so deleting it changes only the panic message. Harmless and
  matching the sibling dots; not filed.
- `fuzz_edges` 845 → 824 (`track`) is within the historical band of this fuzzer (821 at T-132,
  821–871 over the last 10 entries) and the change touches nothing the fuzz step compiles.
- The runtime asserts on grid-byte magnitudes (`:218-220`, `:231`, `:246`) restate facts the same
  file's comptime scans already prove; they are defensive rather than false, and `assert_density`
  sits at 2.0287 over a floor of 2 (≈14 asserts of headroom), so ordering them out would spend that
  margin for no gain.
