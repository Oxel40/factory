# Evaluation — T-134 round 3

VERDICT: APPROVE

Round 2's six items are all addressed, and each fix is pinned by a test I broke on purpose.
Measured in a copy of `src tests build.zig build.zig.zon` at `$TMPDIR/t134r3` (fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`); the worktree was never written to and never built in.

## Round-2 items, checked

1. **False seed paragraph (blocker) — fixed, and the new sentence is true of the bytes.**
   `tests/golden/gen/ops_common.h:143-147` names the three operand-b streams as macros, `case_spec`
   carries `vector_stream` (`ops_common.h:618`), every first-framing row passes one
   (`rms_norm.c:18`, all 13 `matvec.c:30-42`, `swiglu.c:20`), and `run_first_frame()` refuses a row
   outside `[first_framing_case_count, 2 * first_framing_case_count)` (`ops_common.h:644-647`).
   I re-derived the streams myself from the C's splitmix64 (`ops_common.h:108-115`) in Python:
   `rng_seed + 8` reproduces matvec operand b's first eight f32 exactly
   (`0.8815099596977234, -0.1939305067062378, -0.38439828157424927, …`), `rng_seed + 7` reproduces
   rms_norm operand b (`-630.5729370117188, 538.1884765625, …`), `rng_seed + 6` and `rng_seed + 13`
   reproduce swiglu operands a and b. So `7 / 8 / 13` in the README describes the committed bytes,
   not just what the `printf` prints. The old `case_index + case_count` sentence is gone from both
   the heredoc and the generated file.
2. **All 13 accuracy rows pinned.** `grep -c "matvec.bin | " tests/golden/ops_test.zig` = 13, one
   whole-row needle per format (`ops_test.zig:896-913`) plus the two seed needles (`916-919`).
3. **Stale cross-reference** — `ops_common.h:124-126` now says "the `first_framing_row_count` cases
   of the first framing (RMSNorm, the 13 `matvec.c` rows and SwiGLU)"; grepped, and the doc comment
   no longer claims a five-case matvec run.
4. **"that constant" named; the count is computed** — `first_framing_row_count (1u + matvec_format_count
   + 1u)` (`ops_common.h:140`) is used in the guard `ops_common.h:651`, so the literal `15` is gone.
5. **Shared operand b pinned** — `tests/golden/matvec_test.zig:444-456`. I checked the claim
   independently by walking the framing from the pinned `compare.zig` sizes: all 13 operand-b
   sections are byte-identical, the `vec_dot` sections are identical for only 7 of 13 (the q8_K
   ones) and the output sections for 1, so no other section could satisfy the pin by accident.
6. **Report** — `## Deviations from the plan` records the one real deviation (item 1), with plan lines.

## Plants I ran (one per bash call, in the copy)

| Plant | Result |
|---|---|
| README q6_K figure `0.118054` → `0.118055` | `ops_test.test.the README names the tensors, the metadata and the ggml build the run recorded` fails (1 of 29 in that step) |
| README seed "`8` for each of the 13" → "`9` …" | same test fails — the printed stream numbers are pinned |
| README f16 row's `vec_dot_type` cell `f16` → `q8_0` | same test fails — every cell of each whole-row needle is load-bearing, including the column §7's item 2 was about |
| one bit flipped at `matvec.bin` offset 23572 (inside case 0's operand-b section) | `matvec_test.test.the quantized input vector is not the vector itself, except where ggml keeps it` fails at `matvec_test.zig:453` with `expected 13, found 1`, plus the whole-file checksum pin |
| generator: iq4_xs row given `matvec_vector_stream + 1u`, then `run.sh --out` | 6 tests fail — the shared-vector pin, `every case is framed as its op and shaped as its header says`, both checksum pins, the README needles (the row's figure moves `0.121816` → `0.0188116`) and the ggml bound test |

The README edits do force a recompile of the `@embedFile`ing test steps in my copy, so these are
runs, not cached no-ops (a later identical restore printed `run test cached`, which is how I know
the steps key on content).

## Acceptance item 1, run by me

In the copy: `bash tests/golden/gen/run.sh --out $TMPDIR/regen1` (24 s, warm objects under
`$TMPDIR/golden-gen`) exited 0, and `diff -rq` against the committed tree shows **no** difference in
`tests/golden/ops` or `tests/golden/quant`, README included down to the unchanged
`Strata commit: c77572806996349b49995e4f98d41b5294d36a21` line. `run.sh` refused nothing, and the
whole-tree diff stays within `tests/golden/`.

## Other checks

- **Plan conformance:** the round-3 diff is the two feedback fixes plus the generator macros that
  keep the printed sentence from drifting; nothing else was added. `src/`, `bench/`, `build.zig` are
  untouched. The three new macros are each used by a generator *and* printed, so none is inert.
- **Deviations audited (all three grepped, not sampled).** Deviation 1 quotes real plan text:
  `plan.md:30-32` is "`first_framing_case_count` (the seed layout: operand a from
  `rng_seed + case_index`, operand b from `rng_seed + case_index + first_framing_case_count`, the
  second framing at `2 * first_framing_case_count + k`)" and `plan.md:42` "`first_framing_case_count`
  defined from it". Its point holds: that §2 sentence says "all ten `.bin` files … change" while the
  same plan sets `1 + 13 + 1 = 15` first-framing rows, so round 2's citation of §9 ("Out of scope",
  `plan.md:174`) for that sentence was loose. Deviation 2 is true — my regeneration printed 7/8/13 and
  reproduced the committed README byte for byte. Deviation 3 is true: `plan.md` §7 names
  `the case framing prices the quantized input vector of every matvec case`,
  `the cases of a file are bounded by the limit, not by the file` and `matvec per-format bounds`, and
  none of those three strings exists in `tests/` (grep); the *content* behind them is present —
  13 pinned `vec_dot` sections with per-case checksums, `more cases than the limit are refused, not
  walked to their end`, and the 13 accuracy needles. Plan names, not behaviour.
- **Pinned table vs plan §4:** parsed `compare.zig`'s 13 `matvec_cases` rows and compared with §4 —
  format, `vec_dot_type_id` (15 q8_K, 8 q8_0, 30 bf16, 1 f16, 0 f32) and `vec_dot_bytes`
  (2920/2720/5120/10240) all match, and the README's `vec_dot_type` column matches the same ids.
  `vec_dot_row_bytes` prices exactly the five ids those rows use; `sample.zig`'s comptime block
  asserts the q4_0 refusal (id 2 is indeed neither a tensor type of the 13 — `src/gguf/tensor_type.zig`
  holds 0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42 — nor any of their `vec_dot_type`s).
- **Mutants:** `fitness.json` reports 31 generated, 25 planted, 25 killed, 0 survived, 6 not
  compiled, and the footer is informative (mutants ran, tests ran). `tests/equivalent_mutants.jsonl`
  is unchanged from the base (35 lines), so **no equivalence claim was added for me to judge**; the
  three claims this task carries were judged in round 2 and are untouched by this round.
- **Metric gaming:** none seen. The new pins compare real embedded bytes and each failed under a
  plant; no test was split or added to move a metric. `assert_density 2.0088` sits just above the 2.0
  floor, so nothing here may trade asserts away later.
- **Not re-measured by me:** the model's 13-format list from `app inspect` (round 2 measured it at
  this base; `src/` is unchanged, and the tree's `tensor_type.zig` knows exactly those 13 ids) and
  the q8_K/q8_0 block-layout re-derivation of `check_q8_section` (round 2 read `ggml-common.h` and
  confirmed both layouts, including the int16 `bsums[]` width).

## Nits (non-blocking)

- None

## Notes

- `first_framing_case_count` (7) is no longer a count of cases: the first framing now holds
  `first_framing_row_count` (15) rows, and the 7 is only the stream base and the width of the
  operand-b stream range `[7, 14)`. The name is stale in a way the new sibling constant makes
  visible; `ops_common.h:136-142` states the number's role and warns that raising it regenerates
  seven files, so a reader is told. I deliberately filed no nit: renaming a C macro across the eight
  first-framing generators changes no golden byte and no product line — the T-026 shape of cycle.
- The rewritten README paragraph prints the three operand-b streams but not the SwiGLU row's
  `case_index` (6), the one row that draws operand a, and the case table has no `case_index` column —
  so "`rng_seed` plus the `case_index` of its row of that table" is true but not directly readable.
  Not filed: round 2 asked for the three stream numbers, and they are now printed and verified.
- Widening the guard from `case_index < 7` to `case_index < first_framing_row_count` (15) makes
  `case_index == 14` legal, and `rng_seed + 14` is `rope_stream_base`, the second framing's first
  stream. No shipped row reaches it (only the SwiGLU row, `case_index` 6, draws operand a), and if a
  future row did, the pinned checksums, the framing table and the README needles all move — the
  collision would be caught, just without a refusal message. Not worth a cycle for a nicer error.
- `vector_section`'s `assert(case.range.last_byte <= file.bytes.len)` restates an invariant
  `compare.zig`'s `cover_of` already establishes at comptime; harmless, and deleting it would spend
  the thin `assert_density` margin.
- Two of the new needles (`ops_test.zig:916-919`) span the paragraph's line wraps
  ("`8` for each of the 13"\n"`matvec rows`", "`13` for the\n"`SwiGLU row`"), so they pin the
  heredoc's exact wrapping as well as its numbers. The implementer flagged this in `Concerns`; the
  wrapping of the whole paragraph is pinned either way, and both plants above show the needles fire.
