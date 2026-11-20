VERDICT: APPROVE

## Plan conformance

Every §3 file and every §7 case is present, and nothing else in the tree moved
(`git status` lists only `src/main.zig`, `src/quant/{dequantize,float,q8_0,q2_0}.zig`,
`tests/golden/dequantize_test.zig`; `tests/golden/quant/*.bin` are untouched at 41 504 and
35 104 bytes).

- §4.3 and §4.4 are verbatim: I diffed each plan code block against the file line by line — the
  only differences are the added `unwritten` sentinel and the function doc comments.
- `float.zig:68` gained one word (`pub`); `main.zig` gained the two `_ = @import(...)` anchors;
  `dequantize.zig` has the two imports, two switch arms above `else`, the two `cases` rows deleted
  and `assert(cases.len == 8)` (13 table formats − 5 arms = 8 ✓); the golden table has 5 entries
  with the two length asserts, and the walk test is retitled as §4.7 dictates.
- The three declared deviations all check out and each is the *better* choice:
  1. the `unwritten` NaN sentinel is what makes the plan's "every element of `out` is written"
     assertions real instead of luck-dependent (see nit 1);
  2. §4.7's "scale 2.0 (`0x4000` at 19..20)" is wrong — block 1's own bytes are 18..35, so its
     scale word is bytes 18 and 19, and the implementation's `blocks[18]=0x00; blocks[19]=0x40` is
     what the plan's own `blocks[20]=0x03` and element-64 `= +4` require;
  3. `// Q2_0's block: 64 elements, the most of any arm's block` is true (arms are f32/f16/bf16 =
     1, q8_0 = 32, q2_0 = 64), whereas the plan's "widest block format" comment was false — Q6_K
     is 256 elements.
- Nothing beyond the plan: no CLI change, no other format, no `@mulAdd`, no lookup table, no test
  file added, no existing test removed (148 → 155 = seven new `test` declarations).

## Correctness

- Cited sources verified in Strata's tree: `dequantize_row_q8_0` at `ggml-quants.c:553`,
  `dequantize_row_q2_0` at `:439`, `block_q8_0` at `ggml-common.h:252`, `block_q2_0` at `:188`.
  Strata's Q2_0 loop is `bit_offset = (j % 4) * 2`, `q = (qs[byte_index] >> bit_offset) & 0x03`,
  `y = ((int)q - 1) * d` — low bits first, integer bias before the float, exactly the port.
  Q8_0 is `x[i].qs[j]*d` after `GGML_FP16_TO_FP32(x[i].d)`; the port's `quant * scale` is the same
  single multiply (commutative, no rounding difference), one scale per block.
- I checked the dictated patterns by hand: f16 `0x2E66` = 1.599609375 × 2⁻⁴, so its f32 word is
  `(0x7B<<23) | (614<<13)` = `0x3DCC_C000`, `×2` → `0x3E4C_C000`, `-128·d` → `0xC14C_C000`,
  `127·d` → `0x414B_2680`. All match the tests; f16→f32 is exact and the products carry at most
  19 mantissa bits, so no rounding choice exists in this pair.
- Bit-exactness against ggml is proven, not asserted: instrumented a scratch copy of
  `check_file` to print per-format mismatch counts and the walk gives `q8_0 mismatches=0` and
  `q2_0 mismatches=0` over 8 192 elements each (128 and 64 blocks per sample, so the 34- and
  18-byte strides and the per-block scale are exercised by real model bytes).
- Guard order is right: `out.len % block_elements == 0` precedes the `@divExact` in both row
  functions (no integer-overflow panic at `out.len == 0`), `blocks.len` is pinned to an exact
  multiple so no read runs past the slice, and `dequantize` prices the row before the switch, so
  the row asserts are unreachable from the entry point.

## Mutation (this session)

- Tool, re-run against `fed72241`: `15 of 15 mutants killed`, 16 generated (6 in `q8_0.zig`, 10 in
  `q2_0.zig`, none in `dequantize.zig`/`float.zig` — their changed lines hold no plantable token),
  1 did not compile, 0 survived, 32 s.
- The operators cannot reach stride, endianness, per-block state or casts, so I planted 18 in a
  scratch copy: big-endian scale in each format, one scale read for the whole row in each format,
  block stride 2 instead of 34/18, unsigned Q8_0 quant, f16 conversion skipped, quant loop one
  element short, write one element late, high-bits-first extraction, shift off by one bit, code not
  truncated to 2 bits, one quant byte short, `code_bias` dropped, the two dispatch arms swapped,
  and the Q8_0 arm replaced by an `.iq4_nl` arm. **17 killed, 1 invalid**: the last one — deleting
  `if (blocks.len != expected_bytes) return error.SizeMismatch;` — left `expected_bytes` unused and
  failed to compile, so it tested nothing; the ordering claim is instead pinned by the existing
  q4_k `SizeMismatch` case plus the new 33/35 and 17/19 cases, and those refuse rather than panic.
- Data mutants (the tool plants none in `tests/`): flipping one byte in the middle of each new
  golden (offset 20 000 in `q8_0.bin`, 17 000 in `q2_0.bin`, inside the block section of sample 1)
  makes the walk test fail with `sample 0 element 3908: expected 3bd3f801, dequantized 3bd3f800`.
- No survivor to rule on. Tests assert real behaviour: every value is a `u32` bit pattern
  independent of the fixture's bytes, the negative-space loops are backed by the `unwritten`
  sentinel, and no new assert restates a guard or a constant that defines it
  (`assert(block_bytes == scale_bytes + block_elements)` and
  `assert(elements_per_byte * bits_per_element == 8)` each fire when one constant is edited alone,
  and both constants are read by the loops).

## TigerStyle

Bounds and named limits everywhere; no allocation; `void` row functions like `float.zig`'s, with
their argument preconditions stated in the doc comment and asserted rather than answered with an
error — the existing pattern in this area, and unreachable from `dequantize`. Names carry units
(`scale_bytes`, `elements_per_byte`, `bits_per_element`, `code_bias`); indices are `*_index`,
counts are `*_count`; `@divExact` shows intent. Lines ≤ 98, `zig fmt --clean` passes, no history
reference in any comment. The claims in the new comments hold: the ggml line numbers above, "code
`01`'s zero is positive zero", "+2 of a block is the same mantissa one exponent up"
(`0x3DCC_C000 + 0x0080_0000 == 0x3E4C_C000`), and "a stride other than 18 moves element 127 while
leaving 63 alone" (confirmed by the stride mutant: it moves 64, 65 and 127 and not 63).

## Nits (non-blocking)

- `src/quant/q8_0.zig:37` and `src/quant/q2_0.zig:48` — `const unwritten: f32 = ...` sits at
  container scope in product code but is read only by the tests below it. Open its doc comment with
  `Test helper:` (the marker the analyzer's product/test split already knows) or move the
  declaration into the file's first test, so a reader of the product section sees no constant that
  product logic never touches.
- `tests/golden/dequantize_test.zig:105` (`compare_sample`, printing at `:112`) — the two corrupt-input tests print
  every mismatch they *expect*: a green `zig build test` writes 81 `sample N element M: expected
  …` lines to stderr, which is what made this round's implementer report a false "Concerns" entry
  and takes real instrumentation to attribute. Give `compare_sample` a `quiet: bool` (true for the
  flipped-value and flipped-block tests, which assert only that *some* value disagrees) so only the
  walk test prints.
