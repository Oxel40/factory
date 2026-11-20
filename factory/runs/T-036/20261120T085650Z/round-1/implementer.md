# T-036 round 1 — implementer

## Summary

`dequantize_row_iq3_s` (`ggml/src/ggml-quants.c:2607`) is ported into `src/quant/iq3_s.zig` as
`dequantize_iq3_s`, with the block walked as ggml walks it: four `scales` bytes, each pricing two
32-element groups (low nibble first), each group reading its own `qh` byte (`qh[g]`), its 8 `qs`
bytes at `qs[8g]`, and its 4 sign mask bytes at `signs[4g]`. A pair's two 9-bit indices take bits
`2*pair` and `2*pair+1` of that `qh` byte via `8 - 2*l` and `7 - 2*l`, exactly as `ggml-quants.c:2622`
and `:2623` write them, and each grid entry's four f32 values are read little-endian out of the u32
`iq3s_grid` entry. Signs are the mask byte itself (`signs[l] & (1 << j)`), not a `ksigns_iq2xs` code.
The value expression keeps ggml's order, `scale * grid_byte * sign`, with no reassociation.

The `.iq3_s` arm replaced the `error.UnsupportedTensorType` arm in `src/quant/dequantize.zig`
(`iq2_s` keeps it), and `tests/golden/dequantize_test.zig` now walks `quant/iq3_s.bin` through the
dispatch. Both samples of that file — 2 × 4096 elements, 8192 values total — compare bit for bit
with what ggml's own `to_float` wrote (`tests/golden/gen/dequant.c` calls `traits->to_float`, which
for type 21 is `dequantize_row_iq3_s`). The acceptance gate is the renamed golden test, which also
asserts the walked counts (`samples = 2`, `elements = 8_192`), and the per-file block-byte flip test
(`buffer[header_bytes] ^= 0xFF`) now covers `iq3_s.bin` too, so the blocks are demonstrably what is
read. Nine new tests in `src/quant/iq3_s.zig` pin: grid entry 0 → 1.0 everywhere; one `qs` byte →
four values at `4*byte`, including `qs[63]` at element 252; the 9th index bit's placement for pair 0
(bits 0, 1) and pair 3 (bits 6, 7) with the untouched neighbours staying 1.0; `qh[1]` → group 1 and
`qh[7]` → group 7; one `scales` byte pricing groups 0 and 1 at 5.0 and 3.0 (a swapped nibble reads
3.0 at element 0); `scales[3]` at block byte 109 pricing groups 6 (1.0) and 7 (31.0); `signs[0] =
0x02` flipping element 1 only, with `comptime { assert(tables.ksigns_iq2xs[2] == 130); }` pinning
the code IQ3_XXS *would* have read (130 = 0b1000_0010, which also flips element 7); `signs[3]`/
`signs[4]` straddling the group 0/group 1 boundary; and two blocks 110 bytes apart with their own
`d` and scales (62.0 at 256, 2.0 at 288).

## Files changed

```
$ git diff --numstat            # plus the new untracked src/quant/iq3_s.zig, 380 lines
1	0	src/main.zig
30	15	src/quant/dequantize.zig
2	2	src/quant/iq_tables.zig
16	11	tests/golden/dequantize_test.zig
```

- `src/quant/iq3_s.zig` (new, 380 lines, 9 `test` declarations): the port, its constants, the
  `comptime` block cross-checking them against `tensor_type.zig` and `iq_tables.zig`, and the nine
  tests. Copied from the plan's §10 verbatim except the two citation line numbers in Deviations 2.
- `src/quant/dequantize.zig`: doc now says twelve of thirteen, nine by dequantization (the list
  gains `iq3_s`), the one left `iq2_s`; `+ const iq3_s = @import("iq3_s.zig");`; `.iq3_s =>
  iq3_s.dequantize_iq3_s(blocks, out)` and `.iq2_s => return error.UnsupportedTensorType`; the
  size test gains the 109/111-byte pair against 256 elements, both `error.SizeMismatch`; the
  refused-format table drops to `iq2_s` alone with `assert(cases.len == 1);` and the single
  `block_bytes(.iq2_s)` cross-check; the empty-row test accepts `.iq3_s` and refuses `.iq2_s`.
- `src/main.zig`: `_ = @import("quant/iq3_s.zig");` added inside the existing
  `test { _ = @import("quant/…"); }` block (a new `test {}` block would have made the count 195,
  not §6 step 1's 194).
- `tests/golden/dequantize_test.zig`: `@embedFile("quant/iq3_s.bin")`,
  `assert(samples_iq3_s.len == 36_320); // 16 + 1760 + 16384, then 16 + 1760 + 16384`, the `golden`
  entry `.iq3_s, .samples = 2, .elements = 8_192`, `assert(golden.len == 12);`, and the doc/test
  name saying twelve.
- `src/quant/iq_tables.zig`: module doc only, one clause (see Deviation 7). No table line changed.

## Deviations from the plan

1. **§10 has no body; its content is the one `zig` block sitting under §11's heading.** That block
   is the complete file — module doc, the `pub fn dequantize_iq3_s` signature of §4, §7's nine test
   names verbatim — so it was used as §10 and copied, per §5 ("§10 is the finished file, so the
   implementer copies it"). §11's promised "exact edits to the three existing files" (§11.2, §11.3,
   §11.4) have no bodies either; those edits were written from §6 steps 3–5 and §7.
2. **Two C line citations in that block are off; corrected to what `grep -n` prints.**
   `grep -n "qs\[2\*l+0\] | ((qh\[0\]\|y\[j+0\] = db1 \* grid1\[j\]" …/ggml-quants.c`:
   ```
   2622:                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
   2625:                    y[j+0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
   ```
   The paste said `ggml-quants.c:2621` for the index expression (it is 2622) and
   `ggml-quants.c:2628` for the sign expression (2625 and 2626). `2607`, `ggml.c:837`,
   `ggml-common.h:415-421` and `ggml-common.h:1052` are right as pasted.
3. **§7's prose fixtures differ from §10's bodies for three tests; §10's were used.** §7 test 2
   says `qs[3] = 0xff` and `scales[0] = 0xf`, §10 writes `qs[0] = 1` and `qs[63] = 1` (which also
   pins the last index byte at element 252, and the grid-entry-1 byte split: `iq3s_grid[1] ==
   0x0101_0103`, measured from `tests/golden/quant/tables/iq3s_grid.bin` as bytes `3,1,1,1` →
   element 0 = 3.0, elements 1..3 = 1.0). §7 test 5 gives `scales[0] = 0x12` as in §10 ✓. §7 test 6
   says `blocks[109] = 0x02`; §10 writes `0xf0`, which covers the same group-6/group-7 split and
   additionally the widest nibble field (group 7 → 31.0, group 6 → 1.0).
4. **§6 step 4 names a test that does not exist**: `test "the element count and the byte count must
   agree, at every size the table allows"`. The per-format over/under test in that file is
   `test "blocks one byte short, or one byte long, are refused for every supported format"` — the
   IQ3_S 109/111 pair was added there, beside the IQ3_XXS 97/99 pair.
5. **§7's `the sizes come from the table, not from arithmetic in this file` test (with
   `row_bytes(.iq3_s) == 256 * 110 == 28_160`) does not exist** — `grep -rn "the sizes come from the
   table" src/ tests/` and `grep -rn "row_bytes(.iq3_xxs)" src/` both return nothing, and §6's step
   list does not mention it. Not added. The fact it wanted is pinned elsewhere by this change: the
   new 109/111-byte pair prices 256 IQ3_S elements at 110 bytes through `row_bytes`, and
   `iq3_s.zig`'s comptime block has `assert(block_bytes == tensor_type_module.block_bytes(.iq3_s));`
   (measured: `tensor_type.zig:143` gives 110, `:77` asserts `2 + 64 + 8 + 32 + 4`).
6. **§6 step 8's C-fixture cross-check is not runnable in this tree: there is no `bench/`.**
   `git ls-files | grep -c bench` → `0`, and `ls` at the root shows no `bench/`, so
   `bench/fixtures/iq3_s_fixture.h` and `bench/fixtures/gen_quant.py` are absent; §2's claim that
   they exist is wrong for this worktree. Nothing was regenerated. The equivalent comparison
   already runs as the acceptance test: the values in `tests/golden/quant/iq3_s.bin` come from the
   compiled C — `tests/golden/gen/dequant.c:262` `traits->to_float(blocks, floats, (int64_t)
   elements);` with `{ GGML_TYPE_IQ3_S, "iq3_s" }` at `:85`, and `tests/golden/quant/README.md:59-60`
   naming `ggml_get_type_traits(iq3_s)->to_float` as the writer of both samples. All 8192 of those
   values match bit for bit.
7. **`src/quant/iq_tables.zig` doc line changed, although §9 says not to touch that file.** §9's
   ban is on table changes ("no new table, no re-format, no `iq3s_grid` edit"); its own §8 warns
   that prose using a now-supported case as an example goes false. The module doc read "none of them
   reads `iq3s_grid` or `iq2s_grid` yet", and after this task the golden walk does read `iq3s_grid`
   (through `iq3_s.bin`). Only that clause was dropped (`iq2s_grid` remains unread); 2 added, 2
   removed lines, no table entry touched.
8. **§8/§9's `src/inspect.zig:316-319`, `src/inspect.zig:472-477` and `src/quant/inspect.zig` do not
   exist here**, so there is no "no entry point" wording left false and nothing to defer:
   `ls src` → `gguf  main.zig  model  quant  quant.zig`, and
   `grep -rn -iE "iq3_s" src/ tests/` finds no other prose claiming IQ3_S is unsupported.
9. **Line widths**: one line of the pasted §10 file was exactly 100 columns; it was re-wrapped to
   ≤ 98 (the file's max is now 98). §3's line counts are approximate: the new file is 380 lines, not
   378, and the numstat above differs from §3's by a line or two per file because of that rewrap and
   the doc rewrapping in Deviations 4/7.

## Feedback addressed

Round 1 — none given.

## Fitness

```
$ zig build && echo ok
zig build -> ok
$ zig build test; echo exit=$?
zig build test exit=0            # 1388 stderr "sample N element …" lines: the byte-flip tests'
                                 # own diagnostics, as §7 predicts; exit code stays 0
$ zig fmt src build.zig; echo exit=$?
zig fmt exit=0                   # and `zig fmt --check src tests build.zig` exits 0
$ fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.2 | >= 2 | 2.2037037037037037 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 194 | no_decrease - | 185 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| size | loc | 10106 | track - | 9704 | no | pass |
```

Every gate passes. `tests` 185 → 194 and `vacuous_asserts` 0 match §8; `line_length_max` is 100
because `tests/golden/dequantize_test.zig:28` (pre-existing, unchanged) is 100 wide — nothing added
is over 98. `loc` came out 10106 against §8's 10103 (the 380-line file and the rewraps).

## Concerns

- `tests/golden/dequantize_test.zig`'s `iq4_nl` length comment says "the same 4096 elements … as
  the other five quantized files"; there are now nine quantized golden files. That staleness
  predates this task (the count drifted when `iq4_xs.bin` and `iq3_xxs.bin` were added); I fixed
  only the one the change made false, the `iq3_xxs` comment (`seven` → `eight`). Worth one nit pass
  over those per-file counts if the evaluator wants them exact.
- `dequantize.zig`'s `test "the dispatch runs the block formats' own dequantizers"` still exercises
  only `q8_0`, `q2_0`, `iq4_nl`, `iq4_xs` and `iq3_xxs`: nothing there runs the `.iq3_s` arm on a
  non-empty row inside `src/` (the plan does not ask for one, and ponytail says the golden walk does
  it). If the evaluator wants an in-`src/` arm check, one 110-byte block with `signs[0] = 0x02`
  (element 1 → -1.0, elements 0, 2 and 7 → +1.0) would kill an arm that reached the wrong row
  function.
- `iq2_s` remains the only format without a dequantizer, and `iq2s_grid` is still read by no test
  other than the table comparison — the backlog's next task, presumably.
- I did not run mutants (the evaluator's job per the guidance); the plan's §8 "mutation exposure"
  claims are therefore unverified by me.
