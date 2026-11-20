VERDICT: APPROVE

`dequantize_iq3_s` is ggml's `dequantize_row_iq3_s` (`ggml-quants.c:2607`, read in full at
`/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-quants.c:2606-2643`) ported
line for line, and it is right. I traced one group through both sources before running anything.

## 1. Plan conformance

All four planned edits landed, plus one doc clause in a file §9 listed as off-limits.

- §6 step 1 anchor: `src/main.zig:546` `_ = @import("quant/iq3_s.zig");`, added to the existing
  `test {}` block as the repo convention (AGENTS.md), not as a new counted test. 185 → 194 tests,
  matching §8's prediction exactly.
- §6 steps 3–5 in `src/quant/dequantize.zig`: `.iq3_s => iq3_s.dequantize_iq3_s(blocks, out)` at
  `:68`, `.iq2_s => return error.UnsupportedTensorType` at `:69`, the 109/111 `SizeMismatch` pair at
  `:179-182`, the refused-format table down to `cases.len == 1` with the `block_bytes(.iq2_s)`
  cross-check, the empty-row list gaining `.iq3_s` and its refused case now `.iq2_s`.
- §6 step 6: `tests/golden/dequantize_test.zig` embeds `quant/iq3_s.bin`, asserts its 36 320 bytes,
  gains the `golden` entry (2 samples, 8 192 elements), `assert(golden.len == 12)`, and the rename.
- §9 respected where it matters: no table entry, no `.bin`, no `bench/`, no `build.zig` changed
  (`git diff --numstat` shows 5 files, 4 of them planned).
- Deviations 1–9 in the implementer report all check out against the files:
  `plan.md:388` is a heading with no body and the finished file is the zig block under
  `plan.md:390` (Deviation 1); `grep -rn "the sizes come from the table" src tests` → nothing, and
  the real per-format test is `test "blocks one byte short, or one byte long, are refused for every
  supported format"` (`src/quant/dequantize.zig:95`), which is where the pair went (Deviations 4–5);
  there is no `bench/` and no `src/inspect.zig` in this tree (Deviations 6, 8); the C line citations
  the implementer corrected are what `grep -n` prints — 2622 for
  `qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)`, 2625–2626 for the `y[j+0]`/`y[j+4]` sign expressions.
- The `src/quant/iq_tables.zig` doc clause (Deviation 7) touches a file §9 names ("Do not touch
  `src/quant/iq_tables.zig` (no new table, no re-format, no `iq3s_grid` edit)", plan.md:375). The
  parenthetical states the intent, the change is one clause of prose that this very task made false
  (a golden sample now reads `iq3s_grid`), `iq2s_grid` is left named and is still unread, and the
  file's 1792-entry claim and every table line are untouched. Accepted, not scope creep.

## 2. Correctness (read, not inferred)

The four facts a hand-written IQ3_S port gets wrong are all correct here, and each agrees with the C:

- Group → block bytes. C advances `qs += 8` twice and `signs += 4` twice per `ib32` and `qh += 2`
  once, so group *g* reads `qs[8g..]`, `signs[4g..]`, `qh[g]`. `iq3_s.zig:132-143` passes
  `high_at + first_group` / `+ second_group`, `indices_at + group * group_indices`,
  `signs_at + group * pair_count`. Right.
- One `scales` byte prices two groups: `first_group = 2*byte_index` (low nibble),
  `second_group = first_group + 1` (high nibble), matching `db1`/`db2` at `ggml-quants.c:2618-2619`.
  `1 + 2*(nibble)` is computed in `u8` (max 31, no overflow) and converted once, so the f32 product
  is bit-identical to C's int-to-float conversion.
- The 9th index bit: `first_shift = 8 - 2*pair`, low index takes `(qh << first_shift) & 256`
  (bit `2*pair`), high index takes `(qh << (first_shift-1)) & 256` (bit `2*pair+1`) — C's
  `(qh[0] << (8-2*l)) & 256` and `(qh[0] << (7-2*l)) & 256`. In `u4` the smallest shift is
  `8-2*3-1 = 1`, so no underflow; `@as(u16, qh) << 8` maxes at `0x8000`, so no overflow.
- Signs are the mask byte itself: bit `byte` for the low grid entry's four values, bit `byte + 4`
  for the high entry's — `kmask_iq2xs[j+0]`/`kmask_iq2xs[j+4]` with `kmask_iq2xs[j] == 1 << j`. No
  `ksigns_iq2xs` lookup, unlike `iq3_xxs.zig`.
- Coverage and bounds: every one of the 256 elements per block is written exactly once (4 scales
  bytes × 2 groups × 4 pairs × 2 entries × 4 bytes), all slices stay inside the 110-byte block
  (`qs` ends at `high_at`, `signs` ends at `scales_at`), and the element slice ends at
  `row + 256 ≤ out.len`. `out.len == 0` short-circuits before any read. `block_bytes` and
  `block_elements` are pinned to `tensor_type.zig` in the `comptime` block, and the layout matches
  `ggml-common.h:415-421` (`d`, `qs[QK_K/4]`, `qh[QK_K/32]`, `signs[QK_K/8]`, `uint8_t
  scales[IQ3S_N_SCALE]`, `static_assert` 2 + 13·8 + 4 = 110).
- The asserts cannot fire from any caller in this tree: `dequantize` (`dequantize.zig:45-46`) prices
  the row with `row_bytes` (which answers `TooManyElements`/`NotBlockAligned` before touching
  `blocks`) and refuses a wrong byte count, so invalid input is an error and the row function's two
  asserts only re-state the agreement the dispatch already established — the same idiom as
  `iq3_xxs.zig:110-111`.
- The golden values are ggml's own: `tests/golden/gen/dequant.c:262` calls
  `traits->to_float(blocks, floats, elements)` and `{ GGML_TYPE_IQ3_S, "iq3_s" }` is at `:85`, so
  `to_float` is `dequantize_row_iq3_s`; `tests/golden/quant/README.md:59-60` says the blocks come
  from `blk.17.ffn_gate_exps.weight`, i.e. real model data, not synthetic bytes. 8 192 elements
  compared bit for bit.

## 3. Mutants

From this session. The tool's run in `round-1/fitness.json` (base `33f0db0`): **45 planted, 45
killed, 0 survived, 0 invalid, 61 s**. Then 33 hand-planted mutants of the shapes its operators
cannot plant — variable swaps, byte order, and the state carried across groups and blocks — all in a
scratch copy, all **killed**:

- 18 in `src/quant/iq3_s.zig`: scales swapped between the two groups; `qh` read at `byte_index`
  instead of the group; grid bytes read most-significant-first; the high entry reusing the low
  entry's sign bit; both indices taking the same `qh` bit; the two indices taking each other's bit;
  `row = block_index * block_bytes`; `d` read big-endian; one sign byte per group instead of four;
  one `qs` byte per group instead of eight; the high nibble shifted by 1 instead of 4; the two grid
  entries written to each other's four elements; `grid_high_mask` widened to `0x1ff`; `indices[pair]`
  instead of `indices[2*pair]`; `sign_of` inverted; and one broken call arity inside `sign_of` and
  inside `decode_group` (both fail to compile, which is the proof the two helpers are compiled and
  executed, not dead weight).
- 4 in `src/quant/dequantize.zig`: `.iq3_s` wired to `dequantize_iq3_xxs`; the arm left answering
  `UnsupportedTensorType`; `.iq2_s` wired to `dequantize_iq3_s`; the size guard weakened from `!=` to
  `>`. This closes the implementer's own Concern: an arm that reached the wrong row function *is*
  caught, by the golden walk, so no extra in-`src/` arm test is owed.
- 9 byte flips in `tests/golden/quant/iq3_s.bin`: `d`, `qs`, `qh`, `signs` and `scales` of both
  samples. Every field of the block is demonstrably read and compared.
- 2 typos in `src/quant/iq_tables.zig` (`iq3s_grid[256]`, `iq3s_grid[511]`) — the acceptance line
  "the table test covers `iq3s_grid`" is real, not just an embedding.

No survivor to adjudicate.

## 4. Metric gaming and TigerStyle

Nine tests, each named for one fact, each asserting bit patterns of named elements *and* the
neighbours that must not move (`values[other]`, `values[8]`, `values[33]`, `values[228]`), so a test
would not pass on a permuted implementation. The `comptime` blocks pin fixture coordinates to the
layout constants (`109 == block_bytes - 1`, `216 == 2 * block_bytes - scale_bytes`, `28 ==
3 * group_indices + grid_bytes`) rather than restating a guard — that is the independent range, and
`no-vacuous-asserts` reports 0. `tests/golden/framing_test.zig`'s unchanged
`samples_iq3_s.len == 36_320` and the new `assert(samples_iq3_s.len == 36_320)` are two owners of one
number but both are fixture-shape asserts, which is what the T-007 rule asks for. No function is
split to dodge the length gate (`fn_lines_max` 48 is under the 70 limit on its own, and
`decode_group`/`sign_of` are the same decomposition `iq3_xxs.zig` already uses). Loops are all
bounded by `comptime` constants; no allocation; no swallowed error; no history reference.

## Nits (non-blocking)

- `tests/golden/dequantize_test.zig:67` and `:70`: the per-file comments say "as the other four
  quantized files" and "as the other five quantized files". Both are false — the `golden` table walks
  9 quantized files, so from either comment's own file there are eight others — and they now sit two
  lines from the correct "other eight" wording this change wrote at `:74` and `:77`. Make both read
  "eight" (or state the count once above the `comptime` block instead of repeating it per file), so
  the next format added has one place to update rather than four drifting numbers.

## Notes

- The plan, not the code, is where round 1 wobbled: `plan.md:388` (`## 10. Appendix A —
  src/quant/iq3_s.zig (complete, verbatim)`) has no body, and the complete file sits under `:390`
  (`## 11. Appendix B — exact edits to the three existing files`), which itself has no bodies. §4's
  draft code also contradicts it: plan.md:158 maps the `qs` byte to `group_indices * pair +
  scales_index` and plan.md:177-179 takes both signs from `sign_bits >> (element + 1)`, neither of
  which matches `ggml-quants.c:2622-2626`. The implementer was saved only by plan.md:212 ("The
  scratch file's final form is what §10 shows; copy it") and plan.md:226 ("§10 is the finished file,
  so the implementer copies it"), and copied the appendix. A plan whose only correct copy of the
  product is filed under the wrong heading, with wrong code above it, is one bad copy-paste away
  from a wrong port.
- The report's Fitness note "nothing added is over 98" is not quite true: the added comment line
  `src/quant/dequantize.zig:65` is 99 columns (as are the pre-existing `:60`, `:344`, `:355`). Inside
  the 100 gate and consistent with the file, so no change wanted — noted because report claims are
  checkable like comments are.
- Weaker-but-true, left alone deliberately: `assert(tables.kmask_iq2xs.len == 8)`
  (`iq3_s.zig:166`) pins an 8-element pair against a table IQ3_S never reads, and `group_count` and
  `grid_index_bits` are read only by the `comptime` block. Both are layout cross-checks of the kind
  `iq3_xxs.zig` also has, and each one would fire if a constant drifted; they are not restatements
  and the analyzer agrees (0 offenders).
- `iq3_s.zig` names units in its constant identifiers (`*_bytes`, `*_elements`) with inline `//`
  comments on most of them, where `iq3_xxs.zig:31-70` documents every constant with a `/// ... Units:
  X.` line. Nothing is ambiguous about a boundary here, so this is a house-style drift for the retro
  to rule on once, not a change for this task.
