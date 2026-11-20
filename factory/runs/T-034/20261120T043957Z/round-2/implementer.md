# T-034 round 2 — implementer

## Summary

IQ4_NL and IQ4_XS are now dequantized. `src/quant/iq4.zig` holds the `kvalues_iq4nl` table, the
shared `decode_subblock`, the IQ4_XS scale reconstruction `scale_code`, and the two row functions
`dequantize_iq4_nl` / `dequantize_iq4_xs`; `dequantize` dispatches both formats to them, and the
golden walk opens `iq4_nl.bin` and `iq4_xs.bin` and compares all 8192 values of each sample by f32
bit pattern. Built in the §6 step order (file doc comment, imports, table + its comptime block,
constants + the layout comptime block, `decode_subblock`, `scale_code`, the two row functions, then
the seven §7 tests), from §4's prose and §7's literals — §5.1's appendix is empty at `plan.md:598`,
as round 1's feedback says, so nothing was pasted from it.

ggml's arithmetic order is kept: `scale: i32 = @as(i32, code) - scale_bias` before the multiply,
`dl = d * @as(f32, @floatFromInt(scale))`, and each value `dl * @as(f32, @floatFromInt(table[c]))`.
No `@mulAdd`, no reassociation. `sub_block: u3` is widened to `u32` before `2 * index` (§4.4).

Public names are `dequantize_iq4_nl` / `dequantize_iq4_xs`, not ggml's `_row_` names;
`kvalues_iq4nl`, `decode_subblock` and `scale_code` stay private; `src/quant.zig` gained no export.

Commands run, with what they printed:

```
$ zig build -p "$TMPDIR/zig-out"        # exit 0, no output
$ zig build test -Doptimize=ReleaseSafe # exit 0
  mismatch_prints=870                   # the deliberate prints of the two flipped-byte golden
                                        # tests; `failed command: … --listen=-` appears in the
                                        # same log and the step still exits 0 (AGENTS/lessons)
$ zig fmt src build.zig tests           # exit 0; a python pass over every src/ and tests/ line
                                        # prints `long lines: []` (nothing over 98 columns)
```

`-Doptimize=ReleaseSafe` is there because a plain `zig build test` reports `run test cached` and
prints nothing; the ReleaseSafe invocation recompiles and so really re-runs all three test
binaries (167 → 174 tests, see Fitness).

## Files changed

- `src/quant/iq4.zig` (new, 380 lines): the two ports of `dequantize_row_iq4_nl`
  (`ggml-quants.c:2725`) and `dequantize_row_iq4_xs` (`ggml-quants.c:2743`); the table of
  `ggml-common.h:1120`; the §4.2 constants, each read by the code below it; two comptime blocks
  (table shape, block layout cross-checked against `gguf/tensor_type.zig`'s `block_bytes` /
  `block_elements`); `decode_subblock`; `scale_code` with its three postcondition asserts; the two
  row functions, two asserts each; the seven tests of §7 with the names §7 gives and every bit
  pattern §7 lists.
- `src/quant/dequantize.zig` (+93/−18): `const iq4 = @import("iq4.zig");`; the two arms after
  `.q6_k` and, in place of `else`, `.iq3_xxs, .iq3_s, .iq2_s => return error.UnsupportedTensorType`
  so the switch names every format; the header sentence rewritten (item 9); the four new size
  refusals (17/19 for a 32-element `.iq4_nl` row priced 18, 135/137 for a 256-element `.iq4_xs` row
  priced 136); the no-dequantizer table down to three rows with `assert(cases.len == 3)` and each
  fixture's byte count pinned against `block_bytes`; the empty-row `inline for` over all ten
  supported formats with the refused one now `.iq3_xxs`; two new dispatch blocks; and the stale
  comment at the `q4_k` wrong-count case (it said a dispatch above the size check "would answer
  `UnsupportedTensorType` here", which became false the moment `.q4_k` got an arm — it now reaches
  Q4_K's row function and asserts).
- `tests/golden/dequantize_test.zig` (+26/−8): the two `@embedFile`s, the two `golden` rows
  (`.samples = 2, .elements = 8_192`), `assert(samples_iq4_nl.len == 37_408)` /
  `assert(samples_iq4_xs.len == 37_152)` — checked, not copied:
  `wc -c tests/golden/quant/iq4_nl.bin tests/golden/quant/iq4_xs.bin` prints
  `37408` and `37152` — the "eight" → "ten" strings, and the header file list.
- `src/main.zig` (+1): `_ = @import("quant/iq4.zig");` in the test block, between `float.zig` and
  `k_quants.zig`.

Untouched, as §9 requires: `src/quant.zig`, `src/gguf/tensor_type.zig`, `build.zig`,
`build.zig.zon`, `bench/`, every `.bin`, `tests/golden/framing_test.zig`,
`tests/golden/quant/README.md`, `tests/golden/gen/dequant.c`. `git status --short` shows exactly
the four files above.

## Deviations from the plan

1. **§5.2's header-comment replacement does not apply to this tree.** The real
   `dequantize.zig:1-5` has no "Six of the thirteen … (`q8_0`, `q4_0`, `q4_1`, …)" sentence, so
   there was nothing to keep or move; and §9 says not to touch the lists beyond moving the names.
   I wrote the sentence round 1's item 9 asks for, read off the enum and the switch: ten of the
   thirteen reach f32 here, seven by dequantization (`q8_0`, `q2_0`, `q4_k`, `q5_k`, `q6_k`,
   `iq4_nl`, `iq4_xs`), three that need no table (`f32`, `f16`, `bf16`), and the three left
   (`iq3_xxs`, `iq3_s`, `iq2_s`) are named by the switch itself.
2. **§5.2's diff context is from a different tree** (different size-test comments, an `else` arm
   where the base has one but the surrounding text differs). Every hunk was applied by matching the
   real text, not the quoted one; the substance — arms, four refusals, three-row table, `.iq3_xxs`
   as the refused empty-row format, two dispatch blocks — is all there.
3. **The dispatch fixtures differ from §5.2's, and cover its cases.** The IQ4_NL block uses §5.2's
   `0xC1` byte (codes 1 and 12 → `0xC2D0_0000`, `0x4254_0000`) plus `0xF0` in the last quant byte
   (`0xC2FE_0000` at element 15, `0x42E2_0000` at element 31). The IQ4_XS block uses `scales_h`
   `0x00C0` and `scales_l` `00 0F 00 00` instead of `0xC000` alone, because that pins a *sub-block*
   scale built from each half on its own: element 0 `0x457E_0000` (−32·−127), element 16
   `0x4550_0000` (−32·−104, the high nibble of the same byte), element 64 `0x44DD_0000` (−17·−104,
   sub-block 2), element 96 `0xC4D0_0000` (+16·−104, sub-block 3) and element 224 `0x457E_0000`
   (sub-block 7 back at −32). §5.2's `0xC4FE_0000` (+16·−127) is not asserted in
   `dequantize_test`/`dequantize.zig`; the same +16 scale against the same table entry appears as
   `0xC4D0_0000`, and `scales_h` `0xC000` itself is pinned in `iq4.zig` test 3
   (`scale_code(7, …, 0xC000) == 48`) and test 5 (sub-block 7 at code 63).
4. **`kvalues_iq4nl`'s comptime block asserts a property, not four table entries.** §4.1's shape
   would have restated `-127`, `113`, `-10` and `1` from the literal table beside them. Kept: the
   length against `1 << scale_low_bits`, the strictly-increasing walk, and
   `kvalues_iq4nl[7] < 0 and kvalues_iq4nl[8] > 0` (the table straddles zero between its 8th and
   9th entry). Every entry is pinned independently by test 1's 32 f32 patterns.
5. **`assert(kvalues_iq4nl.len == @as(usize, 1) << scale_low_bits)` became `@as(u32, 1) << …`.**
   The `usize` token put `usize_count` at 1 against a baseline of 0 (an advisory `no_increase`,
   but §8 predicts 0 and it is avoidable at the same size).
6. Three of the plan's dictated comment lines were false or broken and were rewritten rather than
   copied: "74 fewer than Q6_K's and 8 fewer than Q2_0's 64-element block scaled up to 256" (136
   is 8 fewer than Q4_K's 144, and 64 fewer than Q2_0 scaled to 256 elements, `4 × 18 = 72`);
   "the narrowest quantized row here" (Q2_0's 64-element row is also 18 bytes — the true
   comparison the plan gives); and §7 test 3's "Either half alone gives the code, because the
   zero." Also the `scales_h` little-endian byte in the dispatch fixture is byte 2, not byte 3 as
   §5.2 writes it — byte 3 is the *high* byte, so §5.2's `blocks[3] = 0xC0` with its comment
   "`scales_h` 0xC000" is self-consistent but the `0x00C0` fixture I needed sits in byte 2.

## Feedback addressed

1. *`src/quant/iq4.zig` was never written* — written, in the §6 step-1 order, from §4/§7 without
   the empty appendix. Cites `ggml-quants.c:2725`/`2743` for the row functions, `:2735-2736` and
   `:2757-2758` for the shared nibble pair, `:2754` for `ls` and `:2755` for `d * (ls - 32)`,
   `ggml-common.h:1120` for the table, `:447` `QK4_NL`, `:89` `QK_K`, `:448`/`:454` for the two
   structs, `:452`/`:460` for their `static_assert`s — every one of those line numbers read out of
   the ggml source with `grep -n` before it was written, not from memory.
2. *No `.iq4_nl` / `.iq4_xs` arms* — both arms added after `.q6_k`, with the import.
3. *The no-dequantizer test pinned the absence* — both rows dropped, `assert(cases.len == 3)`, and
   each remaining fixture's byte count now asserted against `tensor_type_module.block_bytes` so the
   `UnsupportedTensorType` path stays reachable at the exact row size.
4. *Empty-row refusal still named `.iq4_nl`* — the `inline for` now lists all ten supported formats
   including both IQ4 ones, and the refused case is `.iq3_xxs`.
5. *Four size refusals, one byte on each side of equality* — `blocks[0..17]`/`blocks[0..19]` for
   `.iq4_nl` at `values[0..32]`, `blocks[0..135]`/`blocks[0..137]` for `.iq4_xs` at
   `values[0..256]`, all four `expectError(error.SizeMismatch)`.
6. *Dispatch blocks* — added; see Deviation 3 for how they differ from §5.2 and where §5.2's own
   values are covered instead. Swapping the two arms cannot produce these nine patterns: an
   18-byte row into the IQ4_XS arm is refused as a size by `dequantize` before any row function
   runs, and each asserted value carries its sub-block's own scale.
7. *The golden acceptance case never ran* — both files embedded, both rows in `golden`,
   `assert(golden.len == 10)`, the two pinned file lengths verified with `wc -c` (printed above),
   and the three "eight" → "ten" strings changed. All three walks (bit-for-bit, flipped value byte,
   flipped block byte) loop over `golden`, so both new files get all three.
8. *No `quant/iq4.zig` anchor in `src/main.zig`* — added; the file's seven tests run in the main
   test binary (the test count went 167 → 174, exactly +7).
9. *Header comment must state what the switch holds* — rewritten as described in Deviation 1; no
   `q4_0`, `q4_1`, `mxfp4` or `mfu5` appears anywhere in it.
10. *Report missing* — this file, with the §8 predictions against what actually printed below.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness5"` → **all gates pass**, exit 0:

```
| build               | build_ok          | 1                    | == 1        | 1                 | yes | pass |
| tests               | test_ok           | 1                    | == 1        | 1                 | yes | pass |
| format              | fmt_ok            | 1                    | == 1        | 1                 | yes | pass |
| function-length     | fn_lines_max      | 48                   | <= 70       | 48                | yes | pass |
| line-length         | line_length_max   | 98                   | <= 100      | 98                | yes | pass |
| assertion-density   | assert_density    | 2.2285714285714286   | >= 2        | 2.237623762376238| yes | pass |
| no-recursion        | recursive_fns     | 0                    | <= 0        | 0                 | yes | pass |
| bounded-loops       | unbounded_loops   | 0                    | <= 0        | 0                 | yes | pass |
| handled-errors      | swallowed_errors  | 0                    | <= 0        | 0                 | yes | pass |
| no-vacuous-asserts  | vacuous_asserts   | 0                    | <= 0        | 0                 | yes | pass |
| zero-dependencies   | dependencies      | 0                    | <= 0        | 0                 | yes | pass |
| parse-errors        | parse_errors      | 0                    | <= 0        | 0                 | yes | pass |
| tests-never-shrink  | tests             | 174                  | no_decrease | 167               | yes | pass |
| explicit-int-sizes  | usize_count       | 0                    | no_increase | 0                 | no  | pass |
| allocation-sites    | allocation_sites  | 2                    | track       | 2                 | no  | pass |
| no-history-comments | history_refs        | 0                    | <= 0        | 0                 | yes | pass |
| real-model-inspect  | inspect_real_ok   | 1                    | == 1        | 1                 | yes | pass |
| todo-markers        | todo_count        | 0                    | <= 0        | 0                 | yes | pass |
| mutation-score      | mutation_score    | -                    | track       | 1                 | no  | pass |
| size                | loc               | 8808                 | track       | 8343              | no  | pass |
```

Against §8's predictions: `tests 174` ✓, `assert_density 2.2285714285714286` ✓ (exactly),
`vacuous_asserts 0` ✓, `line_length_max 98` ✓, `usize_count 0` ✓, `history_refs 0` ✓,
`fn_lines_max 48` ✓, `loc 8808` against 8809 (one line short — the table's four entry asserts of
§4.1 became one property assert, Deviation 4). No gate warns.

## Concerns

- `mutation_score` printed `-` for this run: the pass is the evaluator's and the base is
  `e1189faa31f8`, so this round finally gives it mutable `src/` lines. The inputs §8 names for the
  expected mutants are all present: 17/19 and 135/137 for the two size guards, the eight-distinct
  `codes` table for `scale_code`'s `index % 2` / `index / 2` / `2 * index` strides, `0xF0` at
  `qs[112]` for the 16-byte sub-block stride, `0xC33E_8000` at element 32 for the IQ4_NL block
  stride, and the dispatch patterns for an arm swap.
- Two asserts in the extended no-dequantizer test compare a fixture literal against
  `block_bytes(.iq3_xxs/.iq3_s/.iq2_s)`. They fire if a fixture byte count is edited; the mechanical
  gate counts none, but if the evaluator judges them restatements they can go without touching a
  test.
- `zig build test` on a warm cache prints nothing and reports `run test cached`; a green round
  should be judged from a run that recompiled (here `-Doptimize=ReleaseSafe`), not from the cached
  step.
