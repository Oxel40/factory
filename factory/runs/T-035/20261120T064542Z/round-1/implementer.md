# T-035 round 1 — implementer report

## Summary

IQ3_XXS now dequantizes to f32, through checked lookup tables.

- `src/quant/iq_tables.zig`: `kmask_iq2xs` (8 × `u8`), `ksigns_iq2xs` (128 × `u8`),
  `iq3xxs_grid` (256 × `u32`), `iq3s_grid` (512 × `u32`), `iq2s_grid` (1024 × `u64`), copied entry
  for entry out of ggml's own arrays, plus `first_difference(comptime T, zig, golden) ?u32`.
  Array bodies were written by the §5.4 Python over the bytes `tests/golden/gen/run.sh` emits, not
  typed by hand; `zig fmt --check src` is silent on the file and `awk '{if(length>m){m=length}}'`
  reports its longest line as 99 columns.
- `src/quant/iq3_xxs.zig`: `dequantize_iq3_xxs(blocks, out)`, `decode_group`, `sign_of` — a port of
  `dequantize_row_iq3_xxs` (`ggml/src/ggml-quants.c:2575`) that keeps ggml's float order
  (`d * (0.5 + (aux32 >> 28)) * 0.5`, then `scale * byte * sign`, no `@mulAdd`, no reassociation,
  the two `0.5` factors unfolded). Eight tests, every expected bit pattern of §7 as written.
- `src/quant/dequantize.zig`: `.iq3_xxs => iq3_xxs.dequantize_iq3_xxs(blocks, out)`; the refusal arm
  is now `.iq3_s, .iq2_s`; doc-comment counts are eleven of thirteen / eight by dequantization /
  two left. The four existing tests changed as §7 names: the 97/99-byte pair, the refusal list down
  to 2 cases, the empty-row list up to 11 with `.iq3_s` refused, and the dispatch arm's five values
  (`0xBF80_0000, 0x3F80_0000, 0x3F80_0000, 0xBF80_0000, 0x3F80_0000` at elements 0,1,6,7,8).
- `tests/golden/gen/`: `dequant.c` includes `ggml-common.h` with the three defines and writes the
  five IQ arrays as raw little-endian files under `tests/golden/quant/tables/`; `run.sh` makes that
  directory. The ten existing sample `.bin` files did not change by one byte.
- `tests/golden/dequantize_test.zig`: five `@embedFile`s, the two table tests of §5.3, the
  `samples_iq3_xxs` row, and the walk test renamed to "all samples of the eleven walked formats…".

Acceptance, each checked in this tree:

1. Golden test bit-for-bit — the walk now covers `iq3_xxs.bin` (2 samples, 8 192 elements), and
   `zig build test` exits 0. A whole-entry change to `iq3xxs_grid` proves the comparison is real:
   mutating entry 99 to `0x14040c0d` gave
   `+- run test 3 pass, 3 fail (6 total)` /
   `sample 0 element 604: expected bc2f5fc0, dequantized bc3dfd10` and `zig build test` exit 1.
2. Table test fails on a changed Zig entry — mutating `iq2s_grid` entry 500
   (`0x190808082b2b0819` → last nibble flipped), a table no product code reads, gave
   `+- run test 4 pass, 2 fail (6 total)` with
   `error: 'dequantize_test.test.every entry of every IQ lookup table is the entry ggml's own array holds' failed:`
   and `error: 'dequantize_test.test.one changed table entry is reported at its own index, at both ends of the widest grid' failed:`,
   exit 1. `ksigns_iq2xs[1]` 129→128 additionally failed the walk test (signs moved).
3. `tests/golden/gen/run.sh` reproduces `tests/golden/quant/` byte for byte: re-ran it and compared
   md5s of all 18 files (13 samples + 5 tables) before and after —
   `diff` printed nothing, `GOLDEN DIR REPRODUCED BYTE FOR BYTE`. `ls -l tests/golden/quant/tables/`
   prints `iq2s_grid.bin 8192`, `iq3s_grid.bin 2048`, `iq3xxs_grid.bin 1024`, `kmask_iq2xs.bin 8`,
   `ksigns_iq2xs.bin 128`.
4. Every fitness gate passes (table below).

Test counts on the final tree (`zig build test` exit 0):

```
All 170 tests passed.        (src/main.zig step — 161 before, +8 iq3_xxs, +1 iq_tables anchor)
All 9 tests passed.          (tests/golden/framing_test.zig step, untouched)
All 6 tests passed.          (tests/golden/dequantize_test.zig step — 4 before, +2 table tests)
```

The analyzer's `tests` metric is 185 declarations (base 174), because the §5.1 anchor
`test { _ = &first_difference; _ = &iq2s_grid; }` is itself a declaration.

## Files changed

- `src/quant/iq_tables.zig` (new, 442 lines) — five IQ lookup tables, `first_difference`,
  `comptime` size/entry asserts, the reference anchor.
- `src/quant/iq3_xxs.zig` (new, 357 lines) — the dequantizer, 17 named constants, eight tests.
- `src/quant/dequantize.zig` (42+/13−) — import, `.iq3_xxs` arm, refusal arm, doc counts, four
  existing tests, IQ3_XXS short/long size pair.
- `src/quant.zig` (8+/1−) — the five table re-exports plus `first_difference` for the test module;
  its header sentence now says "nothing below re-declares a type, a function or a table of entries".
- `src/main.zig` (2+) — `_ = @import("quant/iq3_xxs.zig");` and `_ = @import("quant/iq_tables.zig");`
  in the test block, so both files are compiled and their tests run.
- `tests/golden/gen/dequant.c` (87+) — `ggml-common.h` include, `table_spec`/`TABLE_SPEC`/
  `tables[table_count]`, `emit_tables`, `assert(table_count == 5);`, README table section.
- `tests/golden/gen/run.sh` (3+/3−) — `mkdir -p … "$out/tables"` and the header comment.
- `tests/golden/quant/README.md` (17+) — `## Lookup tables` with the ggml array, element type,
  entry count and byte size of each file.
- `tests/golden/quant/tables/*.bin` (5 new generated files, 8/128/1024/2048/8192 bytes).
- `tests/golden/dequantize_test.zig` (61+/4−) — five `@embedFile`s, two table tests, the
  `samples_iq3_xxs` row with `assert(samples_iq3_xxs.len == 35_936)`, `assert(golden.len == 11)`,
  renamed walk test.

## Deviations from the plan

1. **§7 item 12's `assert(256 == block_elements)` is refused by the `no-vacuous-asserts` gate.**
   With it as dictated, `fitness/run.sh` failed:
   ```
   | no-vacuous-asserts | vacuous_asserts | 1 | <= 0 | 0 | yes | **FAIL** |
   **no-vacuous-asserts** offenders:
   - `src/quant/iq3_xxs.zig:349 assert can never fire (own_definition)`
   ```
   `256` is the literal that defines `block_elements`, so the assert restates a definition. Written
   `assert(at[2] == block_elements);` — the same fact about the fixture (index 255 is the checked
   position before block 1, index 256 is block 1's first element) — the gate is back to 0 and the
   test still fails if either side moves.
2. **ggml line numbers cited in §4.2/§4.3 are up to four lines off in Strata's vendored ggml**, so
   the comments carry the measured ones. From
   `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-quants.c`:
   ```
   2589:         const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
   2590:             for (int l = 0; l < 4; ++l) {
   2591:                 const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
   2595:                     y[j+0] = db * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
   2596:                     y[j+4] = db * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
   ```
   So `& 127` is 2591 (plan said 2587), `-1.f`/`1.f` are 2595–2596 (plan said 2590–2591), and the
   inner two loops are 2590–2599 (plan said 2586–2595). `dequantize_row_iq3_xxs` at 2575,
   `to_float`'s `GGML_TYPE_IQ3_XXS` at `ggml.c:829`, `QK_K` at `ggml-common.h:89`,
   `block_iq3_xxs` at 407, and the five table lines 509/513/758/1017/1052 were checked and are the
   plan's numbers.
3. **§6 step 1's `git diff --numstat tests/golden/gen/run.sh` is `3 3`, not `4 2`:**
   ```
   3	3	tests/golden/gen/run.sh
   ```
   (two header-comment lines rewrapped, one `mkdir -p` line). Nothing else in the step differs: the
   run exited 0, the five table files have the sizes above, and `git diff --stat
   tests/golden/quant/` lists only `README.md`.
4. **§7's count check predicted "the `src/main.zig` test step runs 180 tests"; it runs 170**, and
   there are three test steps, not two (main 170, framing 9, golden dequantize 6). The analyzer's
   declaration count is 185, matching §8's "base 174" plus the 8 `iq3_xxs` tests, the 2 golden table
   tests and the 1 `iq_tables` anchor test.
5. **`line_length_max` measured 100, not the predicted 99.** Two doc-comment lines in
   `src/quant/iq3_xxs.zig` land at exactly 100 after `zig fmt` re-wraps the `//!` prose (fmt does
   not break a trailing word back). The gate is `<= 100`, so it passes; `awk 'length>100'` over
   `src` and `tests` prints nothing.
6. **§5.4's printed entries lose their leading zero, and one of its pasted bytes is wrong.** The
   script was run over the generated files in this tree:
   ```
   iq3xxs[0]=0x4040404 iq3xxs[255]=0x3e341c04
   iq3s[0]=0x1010101 iq3s[511]=0xf0f0101
   iq2s[0]=0x808080808080808 iq2s[1023]=0x2b2b2b2b2b2b2b2b
   kmask=[1, 2, 4, 8, 16, 32, 64, 128]
   ksigns[0..3]=[0, 129, 130, 3] ksigns[126..128]=[126, 255]
   ```
   `iq3xxs[0]` and `iq3s[511]` print without the leading zero the plan's paste kept
   (`0x04040404`, `0x0f0f0101`); the file and the asserts use the full width and the values agree.
   `ksigns[126..128]` is `[126, 255]` here, not the plan's `[254, 255]`: the last eight bytes of
   `tests/golden/quant/tables/ksigns_iq2xs.bin` are
   `78f9 fa7b fc7d 7eff` = 120, 249, 250, 123, 252, 125, 126, 255, which is the last row of the Zig
   table, and the golden test compares all 128 entries against ggml's array and passes.
7. Two §7 comments were rewritten because they were false as dictated, both in
   `src/quant/iq3_xxs.zig`: "a row stepped by 96 bytes … or a `d` reused across the row gives none
   of these six values" (a reused `d` still gives 1.0 at elements 0 and 255, so four of six change,
   which is what the comment now says), and in `src/quant/iq_tables.zig` "in a place no
   dequantization sample of `tests/golden/quant/` happens to touch" (the IQ3_XXS sample does touch
   many grid entries; the accurate claim is that the samples walk only part of the arrays and that
   none reads `iq3s_grid` or `iq2s_grid` yet).

## Fitness

`zig build` exit 0, `zig build test` exit 0, `zig fmt --check src build.zig tests` silent.
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — **all gates pass**:

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 98 | yes | pass |
| assertion-density | assert_density | 2.2037037037037037 | >= 2 | 2.2285714285714286 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 185 | no_decrease - | 174 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| size | loc | 9704 | track - | 8808 | no | pass |
```

`assert_density` fell from 2.2286 to 2.2037 — still above the 2.0 gate; the new
`decode_group`/`first_difference`/`sign_of` functions carry the asserts §8 names, and
`sign_of` (4 lines) is under `density_lines_min`.

## Concerns

- `assert(iq3xxs_grid.len + iq3s_grid.len + iq2s_grid.len == 1792)` in `iq_tables.zig` exists to
  tie the header comment's total to the three arrays. The mechanical checker does not flag it, but a
  reviewer may read it as a restatement; the entry asserts beside it (`iq3s_grid[511]`,
  `iq2s_grid[1023]`, …) are what actually catch a truncated body.
- `iq3s_grid` and `iq2s_grid` are read by no product code yet, only by the golden table test — as
  §9 requires. If the evaluator's mutator plants a change in those two arrays, only
  `test "every entry of every IQ lookup table…"` can kill it; the report above shows it does.
- `first_difference` returns `?u32` and casts an index with `@intCast`; that is safe for tables of
  at most 2³² entries, which covers ggml's largest grid (1024) by a wide margin.
- The generator's table emission depends on defining `GGML_COMMON_DECL_C`/`GGML_COMMON_IMPL_C`
  before `ggml-common.h`; if a future Strata checkout moves the IQ arrays out of that header,
  `run.sh` fails at compile time (`assert(table_count == 5)` plus the missing symbols), not silently.
