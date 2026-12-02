# T-135 round 1 — implementer

## Summary

Ported the two `from_float` quantizers ggml-cpu runs on a matvec's input vector: `quantize_q8_k` in
the new `src/quant/q8_k.zig` (with the private `nearest_int` magic-add round-half-to-even) and
`quantize_q8_0` beside the existing dequantizer in `src/quant/q8_0.zig`. Arithmetic order is
ggml's: Q8_0 prices a block by its unsigned widest magnitude over 127, stores that scale narrowed to
f16 and rounds each value with `@round` (half away from zero); Q8_K keeps a *signed* widest value
from one scan, uses `iscale = -127.0 / signed_max`, caps each quant at 127 after `nearest_int`
(half to even), writes the 16 sums of 16 quants each, and stores `1.0 / iscale`. No SIMD, no
allocation — the caller owns the output row.

The change was checked against T-134's goldens before it was written: a scratch program
(`$TMPDIR/f16check/q.zig`) reproduced every Q8 `vec_dot` section of `tests/golden/ops/matvec.bin`
from the case's operand b and printed `cases 13 q8k 7 q80 3` with `case 9: type 13 -> vec_dot 15
bytes 2920 equal=true` and `case 8: type 42 -> vec_dot 8 bytes 2720 equal=true`. The shipped golden
test repeats that comparison inside `zig build test`: for all 13 cases the `vec_dot_type` picks the
quantizer and the produced bytes are compared with `expectEqualSlices`, with 7 Q8_K sections, 3
Q8_0 sections and 3 non-Q8 sections counted.

Refusals, in the order a caller can reach them: `error.NotBlockAligned`, `error.SizeMismatch`,
`error.NotFinite`, `error.ScaleNotFinite`. Both sides of the tiny-scale boundary are tested: a block
of `1e-37` is refused (its reciprocal scale overflows f32; the measured boundary is
`127.0 / std.math.floatMax(f32)` = `3.732194788068517e-37`) and a block of `1e-36` is written —
for Q8_0 with a stored f16 scale of `0x0000` and quants of `0x7F`, for Q8_K with scale bits
`0x8055BD8E`, quants `0x81` and sums `-2032`. The four required unit cases are present: an all-zero
block (Q8_K all 292 bytes zero, scale bits `0x00000000`; Q8_0 34 zero bytes, scale `0x0000`), a
block whose widest magnitude is negative (two blocks of `-8.0, 8.0` and `8.0, -8.0`, scales
`0x3D810204` and `0xBD810204` differing in the sign bit alone, quants `0x81, 0x7F`), values that
round to exactly ±127 (`126.6`/`-126.6` with scale `0x3C00`, and the block's own pricing value),
and an input that is not a whole block refused with an error (255 and 31 elements), with the exact
block-sized input accepted one line later. `zig build test` passes; `zig fmt` reports no change.

## Files changed

`git diff --numstat 8d4822ffcee81b36b6db54fd6e9918b96754cd40 -- src tests`, plus the new file:

```
4	0	src/ops.zig
5	0	src/quant.zig
193	0	src/quant/q8_0.zig
1	0	tests/equivalent_mutants.jsonl
51	0	tests/golden/matvec_test.zig
```

`src/quant/q8_k.zig` is new and untracked: 331 lines, 6 of them `test` blocks.

- `src/quant/q8_k.zig` (new): the `block_q8_K` layout constants pinned by a `comptime` block,
  `quantize_q8_k`, and `nearest_int`.
- `src/quant/q8_0.zig`: `quantize_q8_0`, the `quant_limit`/`scale_limit` constants, two added
  header sentences, 6 test blocks (the file now holds 9).
- `src/quant.zig`: imports both files, re-exports `quantize_q8_0` / `quantize_q8_k`, registers
  `quant/q8_k.zig` in the area's test block.
- `src/ops.zig`: the same two re-exports, for the reason in Deviation 1.
- `tests/golden/matvec_test.zig`: one new test (the file now holds 7) plus the `vec_dot_bytes_max`
  buffer and its `comptime` block.
- `tests/equivalent_mutants.jsonl`: one appended claim (line 36).

## Deviations from the plan

1. Plan §3 lists the re-export file as `- `src/quant.zig`: re-exports `quantize_q8_k` /
   `quantize_q8_0` and imports the new file for tests.` and names no change to `src/ops.zig`. That
   is not enough for a golden test to call either quantizer: `build.zig`'s golden loop gives every
   `tests/golden/` module the same module under both names
   (`golden_tests.root_module.addImport("quant", ops_module)`), and that module is rooted at
   `src/ops.zig`, so the first build of the new golden test failed with `root source file struct
   'ops' has no member named 'quantize_q8_k'`. `src/ops.zig` therefore gains the two re-exports too.
   Plan §3 now carries a `Revised during the build:` row saying so.
2. Plan §7 names the golden test
   `the two Q8 quantizers reproduce every matvec case's vec_dot bytes` and ends it `Also asserts
   the quantizer's own refusal for a 2 559-element input, so the golden path shows what the refusal
   is not.` The test ships as `the vec_dot section of every matvec case is what these quantizers
   write, byte for byte`, and no refusal is asserted inside the golden walk: every case's operand b
   is a whole number of 256- and 32-element blocks, and the non-Q8 sections (f32 at 10 240 bytes and
   f16 at 5 120 for a 2 560-element case) are wider than the Q8 buffer, so the row is sliced only in
   the two Q8 prongs. The refusal of a non-whole-block input is asserted in both unit files instead
   (255 elements for Q8_K, 31 for Q8_0), each against the exact block-sized input that succeeds.
   Plan §7 now carries a `Revised during the build:` row for this.
3. Plan §4's constant list omits the `scale_limit: f32 = 127.0` that both files use as the divisor
   and as the f32 form of the quant limit (`comptime { assert(scale_limit == @as(f32,
   @floatFromInt(quant_limit))); }` pins it to `quant_limit`).
4. `line_length_max` measured 100, unchanged from the base, not the 98 columns plan §8 aimed at:
   the base already holds lines of 100 columns, and the gate is `<= 100`. The longest line the diff
   adds is 100 columns (`src/quant/q8_k.zig:293`, a comment).

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` on the finished tree: `### Fitness: all
gates pass` (exit 0). The two rows that moved and the ones the plan called risks:

| gate | metric | base | measured |
| --- | --- | --- | --- |
| assertion-density | assert_density >= 2 | 2.008771929824561 | 2.0065359477124183, with `asserts` 950 and `density_functions` 459 |
| tests-never-shrink | tests | 675 | 688 |
| size | loc | 34930 | 35515 |
| function-length | fn_lines_max <= 70 | 65 | 65 |
| line-length | line_length_max <= 100 | 100 | 100 |
| comment-ratio | comment_ratio <= 0.307 | 0.302 | 0.302 |
| line-citations-never-grow | line_citations <= 100 | 100 | 100 |
| symbols-never-grow | symbols_bad <= 0 | 0 | 0 |
| explicit-int-sizes | usize_count no_increase | 0 | 0 |
| registered/referenced-files | unregistered/unreferenced <= 0 | 0 / 0 | 0 / 0 |
| golden-regen | golden_regen_ok == 1 | 1 | 1 |
| fmt | fmt_ok == 1 | 1 | 1 |
| fuzz-coverage | fuzz_edges | 844 | 845 |
| pub-undocumented | pub_undocumented no_increase | 20 | 20 |

`usize_count` was 2 in an earlier run of this session — two `usize` casts of my own — and was fixed
to 0 by using the plain `block_count * block_bytes` compare `q8_0.zig` already uses and a `[_]u32`
fixture table.

Mutation, `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh
. "$TMPDIR/mutation2" 8d4822ffcee81b36b6db54fd6e9918b96754cd40`:

```
### Mutation: 74 of 75 mutants killed (lines changed since `8d4822ffcee8`)

16 did not compile and count for nothing; 601 s. Only the first 91 of 95 ran.

No mutant survived.
```

The first pass (before the claim, `$TMPDIR/mutation`) left one survivor,
`src/quant/q8_0.zig:94` boundary `if (magnitude > largest) largest = magnitude;` → `>=`. It is
claimed equivalent in `tests/equivalent_mutants.jsonl`: the assignment stores `magnitude` itself,
so a tie rewrites the value already there; no signed value is kept beside `largest` in Q8_0 (unlike
the same compare in `quantize_q8_k`, whose swap the tests kill), and a non-finite input is refused
by the guard one line above. The second pass reports `No mutant survived` and lists the claim under
`Claimed equivalent`.

## Concerns

- `assert_density` passed at 2.00654 against a gate of 2.0, and the base was 2.00877: the diff adds three
  density functions and their asserts, and the ratio fell. The metric's own terms are not the two
  columns above it: `awk 'BEGIN{print 921/459}'` answers 2.0065359477124183, so its numerator is 921
  (the base's was 916 over 456, `awk 'BEGIN{print 916/456}'` = 2.008771929824561). One assert short
  it stays above the gate: `awk 'BEGIN{print 920/459}'` answers 2.0043572984749454 — a later round should not trim asserts to recover headroom.
- The mutation pass ran 91 of 95 planted mutants inside `MUTATION_BUDGET_S=600`; the four it did not
  reach are the tail of the same diff, and this round cannot say what they would have done. The
  orchestrator's own run may order them differently.
- `nearest_int` asserts `@abs(value) <= 4194303.0`, the bound ggml asserts for its own magic
  constant. For an accepted Q8_K block the product `iscale * value` is at most 127 by the range
  assert above the cap, so the bound is not reachable from `quantize_q8_k`; it is there because the
  helper is a port of a function that states it.
- Nothing in `src/` calls the two quantizers yet: the forward path that builds a `vec_dot` operand
  itself is out of scope for this task (plan §9), so today their only product-visible callers are
  the re-exports and the golden test.
