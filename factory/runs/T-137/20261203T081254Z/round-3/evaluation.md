VERDICT: REVISE

Round 2's two failing gates are both fixed, the five dots match ggml's operation order, and the
golden parity is pinned bit-for-bit and alive (I broke a golden byte and the test failed). One
plan-mandated refusal input is missing, and the tests do not pin the input-block-count guard of any
of the five new dots; three of my hand plants there survive.

Measurements for this verdict are from a copy of `src tests build.zig build.zig.zon` at
`$TMPDIR/evaluator-T-137-20261203T081254Z-3/HEAD`, one `zig build test --summary all` per plant with
a shared `$TMPDIR` cache. Base copy, no plants: `Build Summary: 31/31 steps succeeded; 875/875 tests
passed`, exit 0 — which is also how the round's own run looks (the `panic: reached unreachable code`
frames in that output all come from `dot_refuses`' forked child, pre-existing at
`src/ops/vec_dot_k_quants.zig:552`).

1. **The input-block-count guard of all five new dots is unpinned — the plan's "one Q8 block too
   many" refusal case was dropped.** `src/ops/vec_dot_iq.zig:715` (`"a cut IQ weight row or a
   mismatched input row is refused for every format"`) has exactly two pairs per entry point: a cut
   row and *too few* input blocks. plan.md:170-173 asks for "a row of whole blocks against one Q8
   block **too few and one too many**, and one priced pair that answers". Measured, in the copy:
   - `src/ops/vec_dot_iq.zig:429` `assert(input.len == …)` → `>=`: `875/875 tests passed`, exit 0.
   - `src/ops/vec_dot_iq.zig:322` `assert(input.len == …)` → `>=`: `875/875 tests passed`, exit 0.
   - the whole guard at `src/ops/vec_dot_iq.zig:385-386` (IQ3_XXS) deleted: `875/875 tests passed`,
     exit 0 — the too-few pair still "refuses", because `dot_refuses` only sees that the child died,
     and with the guard gone the read runs off the end of `input` and dies the same way.
   - control, same weakening at the sibling `src/ops/vec_dot_k_quants.zig:236`: `874/875`, exit 1 —
     killed by that area's own refusal test. So this is a missing input, not an unpinable guard.
   Do: in that test add, per entry point, the over-long input pair the sibling test at
   `src/ops/vec_dot_k_quants.zig:581` already uses for Q4_K/Q5_K/Q6_K — e.g.
   `const two_nl_input = &nl_input ++ &nl_input;` and
   `assert(dot_refuses(dot_iq4_nl_q8_0, &nl, two_nl_input));` (and the `k_input` twin for the four
   Q8_K dots) — plus the plan's "one priced pair that answers", the sibling's
   `assert(!dot_refuses(dot_iq4_nl_q8_0, &nl, &nl_input));` shape. Then re-run the two `==` → `>=`
   plants and the guard deletion above and show each fails. Update the test's comment, which
   currently says "the pairs stay to the two each entry point has".

2. **`src/ops/vec_dot_iq.zig:714`: the arithmetic comment under the IQ2_S four-block assert does not
   sum to the asserted value.** `// 0.125 * (2048 + 4096 + 1024 + (2*31*128 + 6*256))` = 2080; the
   assert says `2112.0` and the code answers 2112. Only sub-block 0 of the last block is re-priced by
   `s2_scales[0]`, so the other **seven** stay at 256: write `7*256` (2048+4096+1024+7936+1792 =
   16896, × 0.125 = 2112). Compare the IQ3_S comment at `:684` (`2*31*32 + 6*32`), which is correct
   because there two sub-blocks are re-priced.

3. **`src/ops/vec_dot_iq.zig:768`: the IQ3_S `qh` comment under-counts the other pairs.** `//
   (7+5+9+5) plus (1+1+1+1) for pair 0's 26+4, the 3 other pairs of 4 each, 7 sub-blocks of 32.` Each
   of those pairs holds **two** grid entries of 4, i.e. 8, so the sum as written is 266 against the
   asserted `278.0`. Write "the 3 other pairs of 8 each" (30 + 24 + 224 = 278).

4. **`src/ops/vec_dot_iq.zig:580`: false claim about the quant fixture.** "The quant rows are what
   `quantize_q8_0` and `quantize_q8_k` answer for an all-ones and an all-twos input" — measured with
   a probe over `src/quant/q8_0.zig` and `src/quant/k_quants.zig`: `quantize_q8_0` of all-ones gives
   scale bits `2008` (0.007873535) and quants all 127, all-twos scale bits `2408` and quants all 127;
   `quantize_q8_k` of all-ones gives scale bits `0204`, `bsum` 1, quants `188 129 129 …`. The fixture
   instead holds scale 1.0 with quants 1 and 2, which *dequantize* to all-ones and all-twos rows.
   Restate it that way (the sentence is a claim about two named product functions, and it is wrong
   about both).

5. **Round 3's `## Deviations from the plan` cites a plan artifact this run does not have.** All three
   items cite "the plan's Appendix A paste"; `grep -n "Appendix"
   factory/runs/T-137/20261203T081254Z/plan.md` prints nothing, and `grep -n
   "xs_l\|xs_h\|iq4_xs_quants_at" plan.md` prints nothing (the run directory holds only
   `task.md`, `plan.md`, `orchestrator.md` and the round directories). The two changes themselves are
   in scope and correct (the IQ4_XS fixture bytes now match the test's own comment and the suite
   passes; re-wrapping brought `line_length_max` to 100), but the approved record must not attribute
   them to a plan section that is not there. Re-cite each deviation against plan.md as shipped
   (§3/§5/§6-§7), or write what was actually deviated from (the round-1 prompt's paste) with the grep
   that shows it is not in the record — as the first item already does.

## Mutants this change claims — both accepted

`tests/equivalent_mutants.jsonl` lines 42-43 (`fitness.md`: `mutants_planted 90`, 70 checked,
`2 did not compile`, `88 of 90 killed`, `mutants_equivalent 2`): `row[at + d_at ..]` → `row[at - d_at
..]` (arithmetic) and → `row[at ..]` (operand) at `src/ops/vec_dot_iq.zig:314`. `d_at` is
comptime-known `0` (`src/ops/vec_dot_iq.zig:67`) and `at` is `u64`, so all three spellings denote the
same byte index for every row and every `at`, and no underflow is reachable; the layout constants
derive from `d_at` and a `comptime assert` at `:133` keeps them consistent if it ever moves. Accepted.

## Plant tally for this session (copy, one `zig build test` each)

Killed/crashed — 19: IQ3_XXS trailing `0.25` → `0.5` (864/875); IQ3_XXS grid arguments swapped
(872/875); IQ3_XXS aux word read `.big` (exit 1); IQ2_S `qh` pair shift `→3` (874/875); IQ2_S scales
pair shift `→4` (874/875); IQ2_S `ls2` mask `0x0F` (874/875); IQ2_S first/second sum swapped
(874/875); IQ3_S high-nibble shift `→2` (874/875); IQ4_NL `d * in_d` → `d + in_d` (874/875);
IQ4_NL nibble → element `16 - ix` (874/875); IQ4_XS scale folded into the integer sum, i.e. ggml's
rounding removed (exit 1); IQ3_S per-pair order reversed (state carried across pairs, 874/875);
`tests/golden/ops/golden_f32.bin` byte 12 `3c→3d` (874/875 — the bit-for-bit comparison is live);
plus five earlier in this session: IQ3_S scale-nibble swap, IQ2_S scale-product swap, IQ2_S `qh`
single-bit extraction, IQ4 element-half swap, IQ3_S first-index `qh` bit — all killed or crashing.
Survived — 3: items 1's two `==` → `>=` weakenings and the IQ3_XXS guard deletion. Control — 1: the
same weakening in `vec_dot_k_quants.zig` is killed.

## Plan conformance

`grep`ed all five Deviations items against plan.md (item 5 above). §3 files ✓ (`vec_dot_iq.zig` new,
five `pub` exports in `src/ops.zig` + its `test {}` registration, layout accessors made `pub` in
`vec_dot_k_quants.zig`/`vec_dot_q8_0.zig`/`iq4.zig`). §4 order of operations ✓ — each dot reproduces
its `*_generic` kernel in `third_party/llama.cpp/ggml/src/ggml-cpu/quants.c` (IQ4_XS `qs += 16`
stride, IQ3_XXS `ql += 2`/`aux32` 4-bit fields, IQ3_S `scales[ib/2]` nibbles and the `qh + (qh >> 1)`
extra-bit trick, IQ2_S two-bit `qh`, IQ4_NL low/high nibble pairing), including ggml's `(int)(d *
in_d)` f32 product rounded back through the f16 scale — and the golden rows confirm it bit-for-bit.
§7 golden items ✓ all three (13 ports, `want_differs` 13 entries, comptime port assert). §7 unit
items ✓ all five shipped, but the plan's expected numbers for IQ4_NL (`1016.0`) and IQ2_S (`32.0`)
are wrong: measured here, one zero-code block with d = 1.0 answers `-4064.0` (32 × `kvalues[0]` =
−127) and 256.0 for IQ2_S; the shipped asserts hold the correct values, and the plan's do not appear
in the tree. §7's refusal item is the one gap (item 1). Nothing in the diff is out of scope.

## Notes

- The `no-surviving-mutants` gate ran 110 of 300 mutants (`Only the first 110 of 300 ran`, 1201 s) and
  20 did not compile, so its green is thinner than the table looks; the implementer's own Concerns
  say so and its 34 hand plants are credible (I re-ran several shapes of the same families above).
  The three survivors I found are not in the operator set: the pass has no `==` → `>=` weakening and
  its statement-delete of a guard leads to another trap, so `dot_refuses` cannot see the difference.
  That is item 1.
- TigerStyle's "Prefer `assert(a); assert(b);` to `assert(a and b);`" is not the convention of this
  tree: `git grep -c "assert(.* and " <rev> -- src | awk -F: '{s+=$NF} END {print s}'` gives **150**
  at base `0388963` and **167** at HEAD, the 17 new ones all in `vec_dot_iq.zig` (range pins such as
  `assert(sumi >= -iq4_subblock_sum_max and sumi <= iq4_subblock_sum_max)`), matching the family they
  sit in — `vec_dot_k_quants.zig`, `vec_dot_q8_0.zig` and the plan's §4/§5 template use the same
  shape, and §5 tells the implementer to match the neighbouring files. Splitting them is a repo-wide
  sweep for the humans to order, not a round item here; with `assert_density` at 2.0287 over a floor
  of 2, a mechanical split would also push density up and is not free.
- `assert(input.len == …)` / `assert(row.len % block == 0)` as panics rather than errors follows the
  five existing dot entry points and plan §4; I did not treat it as an invalid-input-at-a-boundary
  violation, and I did not ask for those asserts deleted (no headroom question, no density cost).
- `assert(extra << iq3s_extra_bit == result - code)` at `src/ops/vec_dot_iq.zig:257` is not a restated
  assignment: it is a disjointness postcondition on `result = code | (extra << shift)` and fires if
  the shift ever overlaps the code bits. Fine as is.
- `iq2s_grid_entries` and `iq3s_grid_entries` (new in `src/ops/vec_dot_iq.zig`) are read only by
  that file's `test` bodies, and `fitness.md:50` records that the analyzer reaches them nowhere else,
  but they are not in the run's unreachable-declaration finding list. Left alone; not worth a round.

## Nits (non-blocking)

- None
