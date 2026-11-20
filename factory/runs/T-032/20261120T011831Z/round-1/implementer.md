# T-032 round 1 — implementer

## Summary

Q4_K and Q5_K now reach f32. `src/quant/k_quants.zig` holds a port of ggml's `get_scale_min_k4`
(`ggml/src/ggml-quants.c:880`, checked against the source: `if (j < 4) { *d = q[j] & 63; *m =
q[j + 4] & 63; } else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); *m = (q[j+4] >> 4) | ((q[j] >>
6) << 4); }`), plus `dequantize_row_q4_K` (`ggml-quants.c:1529`) and `dequantize_row_q5_K`
(`ggml-quants.c:1731`) in ggml's operation order (`d1 = d * sc`, `m1 = dmin * m`, `d1 * q - m1`; no
`@mulAdd`, no reassociation, the 5th bit added to the *integer* quant). `quant/dequantize.zig`
dispatches `.q4_k` and `.q5_k`; the golden test embeds `q4_k.bin` and `q5_k.bin` and compares 2 ×
4096 elements of each bit for bit. Nine new tests, all in the plan's §5.1.2 form: two on the
12-byte scale packing alone (all 8 sub-blocks, and 0 and 63 in every position), and seven on the
row functions — sub-block reach, nibble placement, the float order of each format, the 144/176-byte
block stride, and Q5_K's `qh` bit indexing (`qh` does not advance with `qs`).

## Files changed

- `src/quant/k_quants.zig` (new, 512 lines) — the two row dequantizers, the shared `scale_min`,
  the layout constants and their `comptime` cross-checks against `gguf/tensor_type.zig`, the
  `unwritten` sentinel, and the nine tests. Longest function 48 lines.
- `src/quant/dequantize.zig` — `.q4_k` / `.q5_k` switch arms and the import; the refusal table
  dropped those two formats (8 cases → 6) and its empty-row example moved to `.q6_k`; `.q4_k` and
  `.q5_k` added to the empty-row list and to the short/long byte-count refusals (144 ± 1, 176 ± 1);
  that test's `values` buffer grew from 64 to 256 elements, the widest arm's block.
- `src/main.zig` — `_ = @import("quant/k_quants.zig");` in the existing test-reference block.
- `tests/golden/dequantize_test.zig` — two `@embedFile`s, their byte lengths pinned in the existing
  `comptime` block (37 408 = 2 × (16 + 2304 + 16384), 38 432 = 2 × (16 + 2816 + 16384)), two
  `golden` entries (2 samples, 8 192 elements each), `golden.len == 5` → `== 7`, and the file's own
  counts reworded (doc comment lists seven files; the walk test's name says seven).

## Deviations from the plan

1. **The plan document is truncated.** `plan.md` ends at §5.1.2 (line 697): §5.2, §5.3, §5.4, §6 and
   §7 do not exist in the file, although §3 refers to "Exact diff in §5.3" and §5.1.2 refers to "see
   §7". I implemented the two non-`k_quants` changes from §3's prose, which states them completely.
2. **Extra refusals for the two new arms** (§3 does not list them). The test named "blocks one byte
   short, or one byte long, are refused for every supported format" now covers `.q4_k`
   (`blocks[0..143]`, `blocks[0..145]` with 256 elements) and `.q5_k` (`blocks[0..175]`,
   `blocks[0..177]`), both `error.SizeMismatch`; without them no input separates Q5_K's row price
   from its arm, since the pre-existing ordering test only uses `.q4_k`. This required the 64-element
   `values` buffer there to become 256 elements. Test count is unchanged by this (it is inside an
   existing test).
3. **Three plan-dictated comments are false and were rewritten**, since a dictated comment is a
   claim:
   - Q5_K two-block test, element 320: the plan wrote `// 63.5, group 2 reading qh[0] still`. Local
     element 64 is group **1**'s first element (groups are 64 elements each), and that is what the
     test's own header comment says ("one group further in"). Now `group 1 reading qh[0] still`.
   - Q5_K `qh` test header: the plan wrote that `qh[1] = 0x30` has "bits 4 and 5, so only groups 2
     and 3 lift their element 1". Bits 4 and 5 are both group 2's (bit `2g` for the low sub-block,
     `2g + 1` for the high one), so group 3's element 1 (193) is *not* lifted — which the expected
     bits in the table already show (193 is 1.0). Reworded to name group 2 alone.
   - Q4_K nibble test, element 223: the plan wrote `// every element of a group all of whose bytes
     are 0`, but that fixture sets `blocks[112] = 0x12`, which is one of group 3's 32 quant bytes.
     Now `// 0.0: group 3's own last quant byte is zero` (byte 143, the byte element 223 comes from).
4. **One plan-dictated `comptime` assert cannot fire**, so it is gone: `assert(packed_scales[11] ==
   0xE4);` compares a `const` array element with the literal two lines above it; deleting it changes
   no test. In its place the same block asserts what the test's prose claims and the code cannot
   restate — that all 12 fixture bytes are pairwise different, so a wrong byte offset in `scale_min`
   reads a different value. The `assert(packed_scales.len == scale_min_bytes)` cross-check stayed.
5. **§2's format ids are wrong**: it says "Q4_K = id 10 … Q5_K = id 11". `src/gguf/tensor_type.zig`
   has `q4_k = 12` and `q5_k = 13`, and the golden files declare those ids. No change followed from
   the sentence either way (`tensor_type.zig` was not touched).
6. Cosmetic: the plan's text had ten lines of 99–100 columns (its own §5.1 says "no line over 100
   columns", but the tree's measured maximum is 98), so those comment lines were rewrapped; the
   measured `line_length_max` is back to 98. `k_quants.zig` is 512 lines, not the 507 §3 claims (the
   distinctness loop and the rewrapping).

All 9 tests of §5.1.2 were written as named, and every expected bit pattern in them passed unchanged
— no fixture value needed correcting.

## Fitness

```
zig build test --summary all
Build Summary: 7/7 steps succeeded; 155/155 tests passed
test success
+- run test 151 pass (151 total) 26ms MaxRSS:22M
|  +- compile test debug native success 315ms MaxRSS:160M
+- run test cached
|  +- compile test debug native cached 13ms MaxRSS:49M
+- run test 4 pass (4 total) 6ms MaxRSS:4M
   +- compile test debug native success 253ms MaxRSS:151M
test exit 0
```

(The test binary prints the mismatch lines of the two intentional flip tests, 577 `sample … element
…` lines; `zig build test` still exits 0. The exit code is what is read.)

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 40 | yes | pass |
| line-length | line_length_max | 98 | <= 100 | 98 | yes | pass |
| assertion-density | assert_density | 2.24 | >= 2 | 2.247422680412371 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 164 | no_decrease - | 155 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| size | loc | 7986 | track - | 7450 | no | pass |
```

Every gate passes. `tests` went 155 → 164: the nine new ones, none removed or weakened.

As an independent check that the two golden files really hold ggml's Q4_K/Q5_K values (and so that
the golden test's agreement means something), I dequantized their block sections in Python with the
same ggml formulas and f32 rounding, and compared against the stored value sections:

```
q4_k.bin sample 0 type 12 elems 4096 mismatches 0
q4_k.bin sample 1 type 12 elems 4096 mismatches 0
q5_k.bin sample 0 type 13 elems 4096 mismatches 0
q5_k.bin sample 1 type 13 elems 4096 mismatches 0
```

## Concerns

- `assertion-density` slipped from 2.2474 to 2.24 (still ≥ 2). The K-quant row functions carry the
  two size asserts each that §4.3 dictates — the same count as `q8_0.zig` and `q2_0.zig` — so the
  drop is the file's length, not thin asserts.
- The scale section's byte indices are relative to `scales`, not to the block: `scale_min`'s table
  speaks of "bytes 0..3" where the row functions read block bytes 4..7. Every fixture here sets
  block bytes, so the two conventions sit next to each other in the tests; only the prose in §4.2
  keeps them apart. A name like `scale_section_bytes` would settle it, but the plan's wording is what
  the tests' comments were written from.
- `fitness/history.jsonl` still records `mutation_score` 1 as `previous`; the runner left the metric
  empty in this round because `FITNESS_MUTATION_BASE` was not set here, so mutation survival on the
  new lines is the evaluator's to measure.
