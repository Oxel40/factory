VERDICT: APPROVE

Round 3 changes one file, `src/ops/vec_dot_k_quants.zig` (+88/-2), all of it in `test` blocks or
test-only constants and doc comments: no product line moved. It closes the one failing gate and
the round-1 items that round 2 left open. All measurements below ran in a copy of
`src tests build.zig build.zig.zon` under `$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR` /
`ZIG_GLOBAL_CACHE_DIR`; the clean copy is `Build Summary: 31/31 steps succeeded; 865/865 tests
passed`, exit 0.

## 1. Plan conformance

- §6/§7 rows are all in the tree now. `grep -n 'test "' src/ops/vec_dot_k_quants.zig` gives eight
  blocks: one hand-built block per K-quant, the last block of a row (Q4_K from round 2, Q5_K and
  Q6_K added this round), a row of several blocks with different scales, the §7:147-150 lane
  fixture, the dmin/min-term test, the code-width asserts and the fork-based size refusals. The
  task's acceptance line ("one block, the last block of a row, a row of several blocks") now holds
  for all eight ports, not three.
- Deviations 1 and 2 check out against the files, not from memory. `grep -c "pub fn expectPanics"
  /usr/lib/zig/std/testing.zig` prints `0` (and no `expectPanic*` at all), so the plan's
  `std.testing.expectPanics` (`plan.md:153`) cannot be written; the fork substitute is the closest
  correct thing. Deviation 2's grep `grep -nE "75|14\.0|140\.0|4200|120\.0|70 quants" plan.md`
  exits 1 and prints nothing, and `sed -n '154,155p' plan.md` returns the two lines it quotes
  verbatim, so round 1's Deviation 5 was fiction and this round names the real wrong arithmetic
  (codes 0,1,2,3 → -1,0,1,2 sum to 2, and the shipped test answers `2.0` / `-64.0`).
- Deviation 3's two comment numbers are not arithmetic: I planted both variants (§5 below) and the
  printed values match the comment exactly.
- Nothing was added beyond the plan and the two carried items. One wrinkle, in `## Notes` rather
  than as a nit: `src/quant/float.zig:95` makes `bf16_to_f32` `pub`, a file §3's table does not
  list (it lists only `src/quant/k_quants.zig` and `src/ops.zig` as modified). It is the one word
  `dot_bf16` needs and it is visible in the report's files table; it is not scope creep.

## 2. Round-2 feedback, item by item

1. `no-surviving-mutants` / `vec_dot_k_quants.zig:311` — **killed, measured**. Planting exactly
   that mutant (`const f16_zero: u16 = 1;`) in the copy gives
   `error: 'ops.vec_dot_k_quants.test.a K-quant block subtracts dmin times the sums the Q8_K row
   stores for its groups' failed` and `864/865 tests passed (1 failed)`. The new third assert
   passes `f16_zero` as a block's `dmin` against stored sums of 100 and 50, so one bit of that
   zero subtracts `9450 * 2^-24`: measured `429.99945` (bits `43d6ffee`) instead of `430`.
2. Round-1 item 1 (per-file unit fixtures) — met, and load-bearing. Round 1's plant
   `sums[lane] += …` → `sums[0] += …` used to fail only the golden test; it now fails the new lane
   unit test as well (`expected 36567070, found 36567064`).
3. Round-1 item 2 (size asserts reached) — present and live: deleting
   `src/ops/vec_dot_k_quants.zig:245`'s input-block-count assert fails the size test; deleting
   `src/ops/vec_dot_float.zig:45`'s length-equality assert fails the float size test.
4. Round-1 item 3 (golden negative test) — present at `tests/golden/matvec_test.zig:589` with the
   per-format counts (`want_differs = {16,16,16,16,16,5,16,16}`).
5. Round-1 item 4 — corrected (Deviation 2, grepped above).
6. Round-1 nit `vec_dot_float.zig` duplicated assert — fixed: the second assert is now the
   reversed-byte pair against `0x2D70_0000`.
7. Round-1 nit `vec_dot_k_quants.zig:2-3` (caller not in the tree) — fixed: "a caller would hand
   these a row of the input quantized by `quant/q8_k.zig`".

## 3. Correctness of the new fixtures

Traced by hand and confirmed by probe. With `scales_min = {0x01×4, 0x7F×4, 0xF1×4}`,
`scale_min` answers scale 1 / min 63 for sub-blocks 0..3 and 1 / 31 for sub-blocks 4..7; only
groups 0 and 2 hold stored sums, so `sumi = 63*100 + 63*50 = 9450`, the eight lanes answer 430, and
`d = 1.0`, `dmin = 2.0` gives `430 - 18900 = -18470` as asserted, for Q4_K and (same scale bytes,
`qh` zero) the same number for Q5_K. In the lane fixture, `scale_min` on
`{63,62,61,60,0,0,0,0,15,14,13,12}` answers scales 63,62,61,60,15,14,13,12 and mins 0 (probe:
`sb4..7 = 15/0 14/0 13/0 12/0`, `sum 300`, lane `2286000`), so the comment's 2 286 000 is right and
the assert's `36567072.0` is not a guess: the computed value and the literal share bits
(`0x4c0b7e08`). The stored group sums `0x07F0 = 2032` equal the sum of 16 quants of 127, so the
fixture is internally consistent, and 2 286 000 stays inside `k_aux32_max`.

## 4. Equivalence claims (all three hold)

- `:147` arithmetic (`+ q6_ql_at` → `- q6_ql_at`) and `:147` operand (drop it): `q6_ql_at` is 0
  (`vec_dot_k_quants.zig:58`, and `q6_qh_at = q6_ql_at + 128`), so all three spellings read
  `row[at + half*64 + (quarter%2)*32 + position]`. Byte-identical for every input.
- `:69` limit (`q6_scale_max` 127 → 128): the only reader is the assert at `:199`, on
  `@as(i8, @bitCast(byte))`, which is in -128..127 for every byte, so no input can cross either
  bound. Grep confirms no other use (`q6_aux32_max`'s comptime uses the literal 128, not the
  constant). No test can tell them apart; the claim is not over-permissive.

## 5. Hand plants (this session, in the copy; one per command)

| plant | result |
|---|---|
| `f16_zero` 0x0000 → 1 (`:311`, the round-2 survivor) | **killed** — dmin test fails, 864/865 |
| `sums[lane] += …` → `sums[0] += …` (lane collapse) | **killed** — golden test + lane test (`found 36567064`) |
| one accumulator instead of eight (`sumf += d*aux` per block, lane adds dropped) | **killed** — lane test `found 36567064`, exactly the comment's claim |
| lane sum carried across blocks instead of reset per block | **killed** — lane test `found 53024484`, exactly the comment's claim; Q4_K tail test `43 → 129` |
| row loop stops one block short | **killed** — 7 failures incl. the new Q5_K (`101 → 0`) and Q6_K (`3 → 0`) asserts |
| only the first block of a row is dotted | **killed** — the single-block asserts pass and the new Q5_K/Q6_K tail asserts fail (`101 → 0`, `3 → 0`): the round-3 additions are load-bearing, not redundant |
| delete `assert(input.len == @divExact(row.len, block_bytes) * q8k_block_bytes)` | **killed** — size test fails |
| delete `assert(row.len == input.len)` in `dot_f32` | **killed** — float size test fails |
| delete `assert(row.len % q8_block_bytes == 0)` in `dot_q8_0` | survives, unpinable by construction (`## Notes`) |

Eight of nine killed; the ninth cannot be pinned by any test. The mutation pass in `round-3` was
informative but truncated (150 of 226 generated planted, 47 rejected by the build, 147 of 150
killed and the three claims above accounted for), and the survivor kill in `:311` is proven by the
first plant here rather than by the pass, whose budget may not have reached that line again.

## 6. Metric gaming

None. `tests` 711 → 713 is two real blocks; no product function was split or added; the new
asserts compare against hand-derived literals (`-18470.0`, `430.0`, `36567072.0`, `101.0`, `3.0`)
that a broken implementation cannot match by luck, and no new assert restates a guard above it.
`assert_density` did not move (2.0021, floor 2.0), and `line_length_max` is unchanged with nothing
in the file past 100 columns (`awk 'length > 100'` prints nothing).

## Nits (non-blocking)

- `src/ops/vec_dot_k_quants.zig:380-382` — the comment's parenthetical is false as written:
  "bytes 4..7 give those sub-blocks their mins (0x7F keeps 63 and, in its top two bits, the 48 that
  sub-blocks 4..7 add)". A byte of 0x7F has top two bits `01`, and `scale_min` shifts them
  `(0x7F >> 6) << 4 = 16` (probe: sub-blocks 4..7 answer min 31 = 0xF | 16 for this fixture), so
  the contribution is 16, never 48 — 48 would need a byte ≥ 192, which a 6-bit field never is.
  Rewrite the clause to give the measured figure ("… the 16 that lift sub-blocks 4..7's mins to
  31") or drop the number; the fixture's expected values are unaffected because those mins multiply
  groups 8..15, whose stored sums are 0.

## Notes

- The unpinable deletion: with `assert(row.len % q8_block_bytes == 0)` removed from `dot_q8_0`, the
  copy reports `Build Summary: 31/31 steps succeeded`, exit 0 — any row length that fails that
  assert also fails `@divExact(row.len, q8_block_bytes)` with a safety panic in Debug and
  ReleaseSafe, so `dot_refuses` sees a dead child either way. The same argument covers the
  whole-block/whole-element asserts in all three new files (10 of them). They are still pinned
  against *loosening* by the `!dot_refuses(...)` positive cases, and the count/length asserts next
  to them are pinned against deletion (plants above). This is not over-permissiveness: no input
  distinguishes them, and the round's own test comment ("a row one byte over a whole block fires
  the whole-block assert") is true of the shipped tree.
- Zig's `{d}` prints the f32 literal `36567072.0` (bits `0x4c0b7e08`) as `36567070`, so the
  `expected …, found …` lines in failure logs are approximate while the assert compares bits of
  exactly-computed values; the implementer's Concern about this is accurate and measured
  (`dec=36567070 literal_bits=4c0b7e08`).
- The golden test is live on the stored bytes, not on the ports: it failed under five of the nine
  plants above while the `at.exact` comparison test stayed green, so the bit-for-bit comparison is
  not a comparison of the ports with themselves.
- `src/quant/float.zig:95` (`bf16_to_f32` → `pub`) is a §3-unlisted file the plan implies
  (§4: "the conversions are the ones `quant/float.zig` already reproduces"); it is one word, it is
  reported, and no code change would make it conform better. Not queued.
