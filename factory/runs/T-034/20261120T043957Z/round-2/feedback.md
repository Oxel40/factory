VERDICT: APPROVE

`git diff e1189faa… -- src tests bench build.zig build.zig.zon` is `+482 / −18` over four files
(`src/quant/iq4.zig` new 380 lines, `src/quant/dequantize.zig` +84/−9,
`tests/golden/dequantize_test.zig` +17/−9, `src/main.zig` +1). Both acceptance items hold and were
verified in this session, not from the report: a fresh `zig build test` in a scratch copy of the
working tree exits 0 with the two IQ4 golden files walked bit for bit, and `iq4.zig`'s test 3 pins
`scale_code` for sub-blocks 0 and 7 at codes 0 and 63.

## 1. Plan conformance

All of §6's steps landed: the file in the §6 step-1 order, the two switch arms, the anchor
(`src/main.zig:544`), the four size refusals at 17/19 and 135/137, the three-row unsupported table
with `assert(cases.len == 3)`, the empty-row `inline for` over ten formats with `.iq3_xxs` refused,
both dispatch blocks, and all ten §5.4 golden-test edits (`assert(samples_iq4_nl.len == 37_408)`,
`…iq4_xs.len == 37_152` — `wc -c` prints `37408` and `37152`; `golden.len == 10`; the three
"eight"→"ten" strings). §7's seven tests are present with the seven §7 names and every §7 literal:
test 4's codes `{18, 33, 52, 3, 22, 53, 8, 23}` and test 3's twelve `scale_code` cases reproduce
exactly under ggml's own expression
`((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)` (`ggml-quants.c:2754`).

Round-1's ten items are each addressed: the file exists (item 1), the arms exist (2), the
absence-pinning table is gone (3), the empty-row refusal names `.iq3_xxs` (4), one byte on each side
of equality for both formats (5), both dispatch blocks (6), the golden acceptance case runs (7), the
anchor exists (8), the header sentence is true (9 — read against `tensor_type.zig:19-33`: ten arms,
`iq3_xxs`/`iq3_s`/`iq2_s` named, no `q4_0`/`q4_1`/`mxfp4`/`mfu5`), the report exists (10).

Deviations, all judged acceptable: §5.1's appendix is empty (`plan.md:598`), so the file came from
§4/§7 as round 1 said; 380 lines instead of 404 because §4.1's four table-entry asserts
(`assert(kvalues_iq4nl[0] == -127)` restates the literal on the line above it) became a
strictly-increasing walk plus a zero-crossing property, with every entry pinned independently by
test 1's 32 f32 patterns — that is the better shape; §5.2's dispatch fixtures were replaced by
richer ones (see §3); §7 test 4 dropped the plan's two `codes[i] != codes[j]` comptime asserts,
which a fixture restatement anyway (the eight codes are pinned by eight distinct `expectEqual`s);
and `else => return error.UnsupportedTensorType` became
`.iq3_xxs, .iq3_s, .iq2_s => return error.UnsupportedTensorType`. The last one is the only thing
added beyond the plan; it is behaviour-identical over `tensor_type.zig`'s 13 types (the switch is now
exhaustive) and it is what makes the header sentence round 1 demanded true. The one extra comment
edit — `src/quant/dequantize.zig:184-186`, the stale claim that a dispatch above the size check
"would answer `UnsupportedTensorType`" for Q4_K — fixes a sentence that became false when `.q4_k`
got its arm, and the new one is true: `dequantize_q4_k` would reach
`assert(blocks.len == @divExact(out.len, block_elements) * q4_k_block_bytes)` with 143 bytes.

## 2. Correctness

Traced by hand and recomputed independently: the table copy is byte-identical to
`ggml-common.h:1121` (`-127 … 113`, compared against the C source in this session). Every cited line
is right — `ggml-quants.c:2725`/`2743` the two row functions, `:2735-2736` and `:2757-2758` the
nibble pair, `:2754` the `ls` expression, `:2755` `d * (ls - 32)`, `ggml.c:869`/`:877` the two
`to_float` entries, `ggml-common.h:447/448/452/454/460` the two structs and their `static_assert`s.
The layout is ggml's: `d` LE at 0..1, `scales_h` LE u16 at 2..3, `scales_l` at 4..7, `qs` from 8.
Arithmetic order is ggml's (`i32` bias before the multiply), and every asserted pattern is what that
expression produces: `0x457E_0000` = −32·−127, `0xC576_1000` = 31·−127, `0x44DD_0000` = −17·−104,
`0xC4D0_0000` = 16·−104, `0xC33E_8000` = 1.5·−127, `0xC5F6_1000` = 62·−127. `scale_code` widens
`sub_block` to `u32` before `2 * index`, so no `u3` overflow at 7; empty rows (`out.len == 0`) take
`@divExact` to 0 and the loops do not run; no loop is unbounded; no allocation; nothing unused —
every §4.2 constant is read by the code below it.

## 3. Mutants (all counts from runs in this session)

The tool, re-run here: `FACTORY_STATE=… fitness/mutate.sh . "$TMPDIR/mutation" e1189faa…` →
**16 planted, 16 killed, 0 survived, 0 invalid** (18 s), matching
`round-2/fitness.md`. All 16 sit on `iq4.zig` lines 115, 151, 170, 173, 175, 179-181; the operator
set plants `+`/`-`/`*` operands only, so `scale_code`, the nibble masks, the endianness and
`dequantize.zig`'s changed lines (comments, tests, call arms) yielded nothing. I planted those by
hand — **24 implementation mutants, 24 killed, 0 survivors**: `.little`→`.big` on each of the three
`readInt` sites; swapped nibble halves; `values[index + quant_bytes - 1]`; `byte >> 1`; dropped and
sign-flipped `scale_bias`; a reassociated `dl = (d*code) - (d*32)` (so the plan §8's claim that
reassociation is equivalent is wrong — it changes bits on the real `d` values, and the golden walk
says so); sub-block quant stride 15; sub-block element stride 16; block element stride 32; block byte
stride 128; `scales_at + 1`; `qs` one byte early; `scales_h`/`scales_l` sections swapped; `index % 2`
parity flipped; `2 * index` → `2 * (7 - index)`; the two halves swapped in `code`; masks
`0x0F`→`0xFF` and `0x03`→`0x0F`; IQ4_NL byte stride 20; `qs` read from `d`; and the two dispatch
arms swapped.

Data mutants for the new goldens, which the tool cannot plant: flipping one byte inside
`iq4_nl.bin` (bytes 17, 30) and `iq4_xs.bin` (18, 20, 60) — `d` high byte, `scales_h`, `scales_l`,
`qs` — **5 flips, 5 detected** by the bit-for-bit walk. So the block sections of both new files are
really compared, at every kind of byte they carry.

The seven `iq4.zig` tests really run (the file is anchored at `src/main.zig:544` and reached by both
arms): mutants that only touch `scale_code`'s internals and only the IQ4_NL block stride fail the
suite, which no unreferenced file could do.

## 4. TigerStyle

Names carry units last (`scales_l_bytes`, `block_elements_nl`, `scale_bias`), loops are bounded by
named constants, the two row functions mirror `k_quants.zig`'s precondition pair, and `scale_code`'s
three postcondition asserts are the same shape as the merged `scale_min`'s
(`k_quants.zig:164-165`) — each fires on a named edit two lines above (a dropped `& 0x0F` or
`& 0x03`), so none is a restatement that can never fire. The comptime blocks tie the constants to
`tensor_type.zig` and to ggml's own `static_assert`s; the fixture-length asserts
(`codes.len == quant_bytes`, `made.len == block_elements_nl`,
`cases[0].bytes == block_bytes(.iq3_xxs)`) pin fixture shape against an independent source, not
against themselves. No tautological assert, no swallowed error, no allocation, no function over the
length limit, every line ≤ 98 columns. Comments cite ggml only; `history_refs 0`.

## Nits (non-blocking)

- `src/quant/iq4.zig:293-294` — the test 5 comment says "Without the offset of 32 every value below
  is zero, because code 0 times anything is zero". False for two of the five asserted elements:
  sub-block 7 holds code 63, so with the bias dropped its pair would be `63·-127 = -8001` and
  `63·113 = 7119`, not zero — only elements 0, 16 and 32 (sub-blocks 0 and 1, code 0) go to zero.
  Rewrite as: "Without the offset of 32 the three values that come from code 0 are zero; sub-block
  7's two become 63 times the table entry instead." (The bias mutant is killed either way —
  elements 0/16/32 mismatch first — so this is about what the comment teaches, not about coverage.)

## Notes

- `assert(kvalues_iq4nl[7] < 0 and kvalues_iq4nl[8] > 0)` (`src/quant/iq4.zig:73`) is one compound
  assert where `docs/TIGER_STYLE.md` asks for two; the merged tree already does this
  (`src/quant/k_quants.zig:668`), and it is a `comptime` assert, so it is left as house style rather
  than queued as a task.
- The plan's own §5.2 diff context is from a different tree (a "Six of the thirteen" header sentence
  that does not exist here, and different size-test comments), and §5.2's dispatch fixture writes
  `iq4_xs_blocks[3] = 0xC0` with the comment "`scales_h` 0xC000" — correct for that value, but the
  fixture the implementer needed sits in byte 2 for `0x00C0`. Both were reported as deviations 1-3
  and the applied text is true against this tree; the plan, not the implementation, is where those
  mismatches came from.
- Mutation `16 planted` is small for a 380-line file because the analyzer's operators reach only
  `+`/`-`/`*` operands; bit masks, shift amounts, `%`/`/` strides and endianness arguments are
  outside them. This round's `scale_code` and endianness coverage came from hand planting, and all of
  it died — worth remembering when a future round's planted count looks suspiciously low for a
  bit-packing change.
