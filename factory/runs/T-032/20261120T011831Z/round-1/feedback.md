VERDICT: APPROVE

## What was checked

**Plan conformance.** `src/quant/k_quants.zig`, `src/quant/dequantize.zig`, `src/main.zig` and
`tests/golden/dequantize_test.zig` are exactly the four files §3 names; nothing else in `src tests
bench build.zig build.zig.zon` moved. I diffed the plan's §5.1.1 block (207 lines) and §5.1.2 block
(299 lines) against the file: the product code differs only in three comment rewraps and one comment
the implementer corrected for truth ("the block's last four bytes" → "the scale section's last four
bytes", `k_quants.zig:47-50`, which is right: the shared bytes are block bytes 12..15 of 144). The
tests differ only in the four comment fixes reported and one assert swap (§5.1.2's
`assert(packed_scales[11] == 0xE4)` compared a fixture element with the literal two lines above it;
the pairwise-distinctness loop that replaces it pins a fixture property the test's prose relies on —
the 12 bytes really are 12 different values, verified distinct here: C1 82 43 04 C5 86 47 08 21 52 83
E4). Deletion of the plan's assert changes no test, so the swap is the right call. Both acceptance
items hold: the golden test compares `q4_k.bin` and `q5_k.bin` bit for bit (2 samples x 4096
elements, type ids 12 and 13, `byte_count` 2304 = 16 x 144 and 2816 = 16 x 176, read off the files),
and the scale unpacking is unit-tested alone for all 8 sub-blocks at 0 and at 63.

**Correctness, read against ggml.** `scale_min` is `get_scale_min_k4` (`ggml-quants.c:880-886`)
token for token, including `(q[j-0] >> 6) << 4` for the min of sub-blocks 4..7. Both row functions
match `dequantize_row_q4_K` (`ggml-quants.c:1529`) and `dequantize_row_q5_K` (`:1731`): `is` advances
by 2 per 64-element group, `qs` by 32 bytes, and Q5_K's `u1 <<= 2; u2 <<= 2;` is
`first_bit = 2g`, `second_bit = 2g + 1` over the same 32 `qh` bytes. Float order is
`d1 = d * sc`, `m1 = dmin * m`, `d1 * q - m1`, no `@mulAdd`; the 5th bit is added to the integer
quant before conversion. Bounds traced by hand: Q4_K reads at most `base + 143` of a 144-byte block,
Q5_K at most `base + 175` of 176; `scale_min` at sub-block 7 reads bytes 11 and 7 of the 12.

Traced two fixtures end to end: the Q4_K two-block test's element 256 = `(2.0 * 2) * 15 - (0.5 * 1)`
= 59.5 = `0x426E_0000` from block byte 160 = block 1's `quant_base` (144 + 16), and the Q5_K qh
test's element 161 = 16.0 from `qh[1] = 0x30` bit 5 with `qs[113]` high nibble 0. Every expected bit
pattern in the nine tests reproduces by hand. The golden samples do exercise the tricky packing: over
the 32 blocks per file the six-bit codes span 18..63 (scales) and 10..63 (mins), and all 256
high-sub-block cases per file have non-zero top-2 bits, so the golden agreement is not vacuous for
the `j >= 4` branch.

**Mutants.** The tool's pass over this task's changed `src/` lines (re-run in this session against
`4901d31`): 75 generated, 71 planted, **71 killed, 0 survived**, 4 did not compile, 94 s. Its
operators reach only `+ - < <= == != and or` and guards, so I planted 20 of my own in a scratch copy
— `.little` → `.big` on the `d` read of Q4_K and the `dmin` read of Q5_K, `0x3F` → `0x7F`, `>> 4` →
`>> 5`, scale/min byte-index swaps in both branches of `scale_min`, min built from the low nibble,
low nibble read as the high one, `qh` bit indices exchanged in both loops, `extra << 4` → `<< 3`,
`qh` pointing at the `qs` section, the group's quant stride and the group's output stride, skipping a
sub-block's last element, writing only the first block of a row, the two new switch arms swapped, and
the two new golden-table kinds swapped. All 20 were killed by a failing test (the `unwritten`
sentinel catches the "never written" ones). No survivor, so no missing test to name.

**Judgment.** No allocation, no unbounded loop, no recursion; longest function 48 lines; the two
asserts of each row function check the caller's price, matching `q8_0.zig`/`q2_0.zig`, and the
operating errors stay errors in `dequantize`. No function split to dodge the length cap. The
`_ = @import("quant/k_quants.zig")` at `src/main.zig:544` is the anchor, and both row functions are
called from `dequantize.zig:42-43` anyway, so everything new compiles. The extra `.q4_k`/`.q5_k`
cases added to the byte-count refusal test are a small addition beyond §3 but of the kind §3's own
logic asks for (they pin that the size answer, not the row assert, is what refuses a wrong count for
a supported format); not scope creep.

## Nits (non-blocking)

1. `src/quant/dequantize.zig:150-151` — the comment "A dispatch above the size check would answer
   `UnsupportedTensorType` here instead" became false in this very change: `.q4_k` now has an arm, so
   a dispatch above the size check would call `dequantize_q4_k`, whose assert on `blocks.len` panics
   on 143 bytes. Say that, or use `.q6_k` (256 elements price 210 bytes, so `blocks[0..143]` is
   still a wrong count) if the intent is to keep the format refusal as the wrong alternative.
2. `src/quant/k_quants.zig:440` — "Adding the 5th bit after the multiply would give 53.5 instead of
   76.75" omits this fixture's own `m1 = 0.25 * 3 = 0.75`: the element under that mutation is
   `37.5 + 16 - 0.75 = 52.75`. Write 52.75, or name 53.5 as the product before `m1` is subtracted.
3. `src/quant/k_quants.zig:500` — `// group 1 has no qs byte of its own` is false: every group owns
   32 bytes of `qs` (group 1's are block bytes 80..111); the fixture merely leaves them zero. Write
   "0.0: element 64 reads qs byte 80, which is zero, and qh[0] bit 2 is clear".
4. `src/quant/k_quants.zig:352-353` — rewrap left a doubled word: "Block 1 starts at / at byte 144".
   Drop one "at".
5. `src/quant/k_quants.zig:211-212, 253-254, 289-290, 328-330` — these fixture comments name
   scale-section offsets ("bytes 0..3", "bytes 4..7", "bytes 8..11") while the code they describe
   writes block bytes 4..7 and 12..15, and the same words in `scale_min`'s own doc
   (`:83`) do mean section bytes. Give one of them the second coordinate once ("scale bytes, 4 on in
   the block"), or set the fixtures through `blocks[2 * half_bytes ..][0..scale_min_bytes]` so
   comment and code count from the same byte.

## Notes (not follow-up work)

- `plan.md` is truncated: it ends at line 697 with the §5.1.2 fence, and §5.2, §5.3, §5.4, §6 and §7
  do not exist in the file even though §3 cites "Exact diff in §5.3"/"§5.4" and §5.1.2 cites §7 for
  what each test pins. The implementer worked from §3's prose, which does state the two non-
  `k_quants` changes completely, so nothing here was left unimplemented — but the plan's per-test
  rationale and its predicted greps were never written, and that is a planner/orchestrator output
  problem, not a code one.
- Plan §2 line 28 dictates "(Q4_K = id 10, 144 bytes, 256 elements and Q5_K = id 11, 176 bytes, 256
  elements …)". The real ids are 12 and 13 (`src/gguf/tensor_type.zig:23-24`, and the two golden
  samples declare 12 and 13). The implementer's deviation note is correct; no code followed from the
  sentence.
- `assertion-density` moved 2.2474 → 2.24 because the new file's three functions carry two asserts
  each over longer bodies; that is the metric behaving as `fitness/manifest.json` describes, not
  thinning.
