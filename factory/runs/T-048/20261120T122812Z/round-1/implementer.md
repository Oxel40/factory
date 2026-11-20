# T-048 round 1 — implementer

## Summary

The plan's §10 appendix applied to the task base (`e57909f`) with `git apply --check` clean
(`APPLY_OK`), so the change is the plan's edit set verbatim plus one extra comment fix listed
under Deviations. Item 1 first: `compare_sample` and `check_file` take `quiet: bool`, the walk
test passes `false` and every corrupt-input call site passes `true`, with `mismatches += 1` above
the skip so a quiet call still counts and still returns `error.ValueMismatch`. A green
`zig build test` now prints nothing. Every nit from T-030 … T-036 is fixed except T-032 nit 1,
which is already fixed at this base; the acceptance criterion and each of the four counterfactuals
shipped in comments were re-measured in this session (outputs below).

Acceptance, both sides measured here (the second run is the base file restored from `e57909f` and
put back afterwards; `git apply -R --check` then printed `TREE_MATCHES_PLAN_DIFF`):

```
base test exit 0
base log lines: 1645
base mismatch lines: 1641
```

```
test exit 0
mismatch lines: 0
```

The four counterfactuals the new test comments claim (each guard removed one at a time in
`tests/golden/dequantize_test.zig`, file restored after each; all four match the plan's §2/§4.2
measurements, and the task text's two wrong predictions about nits 4 and 5 are the plan's, not
mine):

```
--- A: EmptySample guard deleted
       expected error.EmptySample, found .{ .samples = 1, .elements = 0 }
--- B: TooManyElements guard deleted
       thread 1585177 panic: index out of bounds: index 4097, len 4096
--- C: != becomes >
       expected error.ByteCountMismatch, found error.TruncatedSample
--- D: SampleCountTooLarge guard deleted
       expected error.SampleCountTooLarge, found .{ .samples = 6, .elements = 16398 }
```

The arithmetic inside the comment fixes was checked independently of the plan:

```
-8001 0xc5fa0800      (63 * -127, sub-block 7, element 224)
7119  0x45de7800      (63 * 113,  sub-block 7, element 240)
-3937 0xc5761000      (31 * -127, the value with the bias in place)
4064  0x457e0000      (-32 * -127)
52.75 0x42530000      (37.5 + 16 - 0.75, the Q5_K reassociated mutant)
76.75 0x42998000      (2.5 * 31 - 0.75, the correct element 0)
```

and `0x0080 >> 7 == 1` → `0x0080_0000` = 2⁻¹²⁶ (bf16's and f32's smallest normal), `0x0001` →
`0x0001_0000` = 2⁻¹³³ subnormal; the fixture's sixth stored value really is `0x0001`
(`blocks` bytes 10–11) and its sixth `made` entry is `0x0001_0000`.

## Files changed

`git diff --numstat e57909f -- src tests build.zig build.zig.zon` at the moment of reporting:

```
5	3	src/quant/float.zig
4	2	src/quant/iq4.zig
0	4	src/quant/iq_tables.zig
41	36	src/quant/k_quants.zig
2	2	src/quant/q2_0.zig
2	2	src/quant/q8_0.zig
68	21	tests/golden/dequantize_test.zig
```

- `tests/golden/dequantize_test.zig` — `quiet: bool` through `compare_sample` and `check_file` and
  all 9 call sites (T-031 nit / task item 1); the reworded flipped-value comment (T-030 nit 2);
  three new refusal inputs and two new test declarations: `byte_count = 8_192 - 1` →
  `ByteCountMismatch`, a 16-byte header of 0 elements → `EmptySample`, `samples_f32` with a first
  header declaring 4_097 elements and 16_388 block bytes → `TooManyElements`, `samples_f16 ++
  samples_f16` (98 484 bytes, six samples, limit 3) → `SampleCountTooLarge` (T-030 nits 3–5);
  the four "as the other four/five/nine quantized files" counts replaced by "as every other
  quantized file" with the shared fact stated once above the `comptime` block (T-036). 6 → 8
  `test` declarations in this file.
- `src/quant/float.zig` — `0x0100`/"smallest normal bf16 … 2⁻¹²⁶" replaced by `0x0080` and its
  exponent-field-1 explanation, pointing at the fixture's `0x0001` as the subnormal one; the local
  `subnormal` renamed `smallest_normal` (T-030 nit 1).
- `src/quant/iq4.zig` — test 5's "without the offset of 32 every value below is zero" replaced by
  the three code-0 elements going to signed/unsigned zero and sub-block 7's two becoming 63 times
  their table entry, with both patterns (T-034).
- `src/quant/k_quants.zig` — `/// Test helper:` on `unwritten` (T-031); 52.75 counterfactual
  (T-032 nit 2); "group 1 has no qs byte of its own" → "0.0: qs byte 80 is zero, qh[0] bit 2 is
  clear" (T-032 nit 3); the doubled "at byte 144" (nit 4); three Q4_K fixtures now writing the
  scale section through `const scales = blocks[2 * half_bytes ..][0..scale_min_bytes];` so comment
  and code count from the same byte, plus one clause in the `packed_scales` test (nit 5); the
  duplicated `seen` argument cut to the one sentence about how the check works, and the Q6_K doc
  comment rewrapped at a clause boundary (T-033).
- `src/quant/q2_0.zig`, `src/quant/q8_0.zig` — `/// Test helper:` on `unwritten` (T-031).
- `src/quant/iq_tables.zig` — the four-line `test { _ = &first_difference; }` deleted (T-035);
  `src/main.zig:546`'s `@import` left alone as the nit says.

Nothing else in the tree changed (`git status --short` lists exactly those seven files).

## Deviations from the plan

One, and it is a comment the plan left in place:

- `src/quant/k_quants.zig`, the Q6_K distinctness test's opening comment still read "no two of the
  256 products are equal, which the comptime block below checks rather than argues". With the T-033
  nit applied, that clause is the tree's only statement of what checks the claim, and it names the
  wrong mechanism: the `comptime { … }` block below asserts only facts about `scales` and `quants`
  (`scale >= 43`, `scale % 2 == 1`, pairwise `other != scale`); the products' distinctness is
  established by the runtime `seen` loop and `expectEqual(@as(u32, block_elements), distinct)`. I
  kept the sentence's length and shape and wrote the thing that does it: "which the `distinct`
  count below checks rather than argues". Same column count as before (the file's longest line is
  still 98: `awk 'length > 98'` prints nothing). That is the +1/−1 the §3 table does not list
  (src is `+54 −49` here against the plan's `+53 −48`; tests is `+68 −21`, as predicted) and
  `loc` is unchanged at 10559.

Plan claims I checked rather than took on trust, all confirmed as written: §4.2's four
counterfactuals (outputs above), the hex/decimal values in the `iq4.zig` and `k_quants.zig`
comments (arithmetic above), `src/quant/k_quants.zig`'s Q5_K element 64 reading block byte
`quant_base + group * subblock_elements = 48 + 32 = 80` with `first_bit = 2` into `qh[0]`, and
that T-032 nit 1 is already fixed at this base — `src/quant/dequantize.zig:203-206` reads:

```
    // 256 Q4_K elements price 144 bytes, and 143 of them is the wrong count for that row. A
    // dispatch above the size check would reach Q4_K's own row function with 143 bytes and assert
    // there, so this refusal says the byte count is priced before the format is chosen.
    const wrong_count = dequantize(.q4_k, blocks[0..143], values[0..256]);
```

so nothing there is dropped-with-a-reason except that it needs no change. §6's greps all printed
what the plan predicted:

```
ByteCountMismatch,check_file: 2      EmptySample: 1        header f16 true: 4
TooMany: 1                          SampleCountTooLarge: 1
^test : 8                           other N quantized: 0   other quantized file: 4
0x0100: 0                           53.5: 0               group1 no qs: 0
at byte 144: 0                      first_difference anchor: 0   Test helper: 3
```

and a whole-tree sweep for the nits' phrases (`grep -rnE 'other [a-z]+ quantized' src tests bench`,
`0x0100`, `no qs byte`, `at byte 144`, `times anything is zero`) now returns nothing anywhere.

## Feedback addressed

Round 1; no prior-round feedback file. The task's own item order was kept (item 1 first).

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/final2"` — **all gates pass**, including the real
model gate (this run used the real shards, no `FITNESS_MODEL` override):

```
### Fitness: all gates pass
build_ok 1 | test_ok 1 | fmt_ok 1 | fn_lines_max 48 | line_length_max 100 |
assert_density 2.1964285714285716 | recursive_fns 0 | unbounded_loops 0 | swallowed_errors 0 |
vacuous_asserts 0 | dependencies 0 | parse_errors 0 | tests 202 (prev 201) | usize_count 0 |
allocation_sites 2 | history_refs 0 | inspect_real_ok 1 | todo_count 0 |
mutation_score - (mutation: null) | loc 10559 (prev 10507)
```

`zig build` exit 0, `zig build test` exit 0 with zero expected-mismatch lines, and
`zig fmt --check src tests build.zig` exits 0 with no output. Every number matches §8's prediction
(`tests` 202 = 201 + 3 − 1, `loc` 10559, `history_refs` 0, `vacuous_asserts` 0, density unchanged).
No mutation sweep was run, per §9; the four guard probes above were single-line plants in the test
file, restored after each, and the tree afterwards re-matched the plan's diff byte for byte
(`git apply -R --check` → clean).

## Concerns

- Two comment claims in this task's own fixture prose rest on values I verified by arithmetic
  rather than by running the mutant: `0x8000_0000` for element 0 and `0x0000_0000` for element 16
  with `scale_bias` at 0 (the signed zero from `0.0 * -127` and `0.0 * 113`). The magnitudes are
  right and the plan measured this mutant directly; if the sign of zero ever differs, those two
  patterns in `src/quant/iq4.zig:293-295` are the line to correct.
- `tests/golden/dequantize_test.zig` still has two 100-column lines (the gate is ≤ 100). They are
  pre-existing; §6 step 6 says so, and no new line exceeds 98.
- The new `SampleCountTooLarge` case builds a 98 484-byte `const doubled` on the test's stack and
  walks six samples through `check_file`'s `[4096]f32 out`. It passes in under a second; a later
  format with larger golden files would make that buffer the thing to revisit, not this test.
