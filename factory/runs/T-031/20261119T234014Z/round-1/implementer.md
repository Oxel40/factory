# T-031 round 1 — implementer

## Summary

Implemented the plan as written: two new block-format dequantizers, reached through
`quant.dequantize`, proven against the two existing golden files plus the hand-built unit tests
§7 names.

- `src/quant/q8_0.zig` — port of `dequantize_row_q8_0` (`ggml-quants.c:553`, `block_q8_0` at
  `ggml-common.h:252`): 34-byte block, f16 scale read little-endian and converted once per block
  by `float.f16_to_f32`, then `@as(f32, @floatFromInt(quant)) * scale` per element, `quant` an
  `i8` bit-cast of the stored byte. Three tests (signed byte −128…127; the scale's four products
  plus the sign-bit-only XOR; three blocks at 0/34/68 with their own scales).
- `src/quant/q2_0.zig` — port of `dequantize_row_q2_0` (`ggml-quants.c:439`, `block_q2_0` at
  `ggml-common.h:188`): 18-byte block, 16 quant bytes, 4 elements per byte from the low bits up
  (`u3` shift, `u2` truncate), code biased by `code_bias` in integer arithmetic before any float.
  Three tests (0xE4 and 0x1B put each of the four codes in each of the four positions; the scale's
  four products plus `plus_one + 0x0080_0000 == plus_two` and `!signbit` of code `01`; two blocks
  at 0 and 18).
- `src/quant/float.zig` — `fn f16_to_f32` → `pub fn f16_to_f32` (one word, nothing else).
- `src/quant/dequantize.zig` — two imports, two switch arms above the `else`, the two rows deleted
  from the unsupported-case table (`cases.len == 8`), the size test widened to `[64]f32` with the
  four §7 item-8 cases (33/35 for Q8_0, 17/19 for Q2_0), `.q8_0`/`.q2_0` added to the empty-row
  `inline for`, and the new `test "the dispatch runs the block formats' own dequantizers"`.
- `tests/golden/dequantize_test.zig` — the two `@embedFile`s, the two length asserts
  (`41_504`, `35_104`), the two `golden` entries, `golden.len == 5`, the walk test retitled and the
  module comment re-wrapped. No golden bytes touched.
- `src/main.zig` — two `_ = @import(...)` lines in the test block so Zig compiles the new files.

## Files changed

```
2	0	src/main.zig
56	6	src/quant/dequantize.zig
1	1	src/quant/float.zig
18	9	tests/golden/dequantize_test.zig
153 (new)	src/quant/q8_0.zig
161 (new)	src/quant/q2_0.zig
```

## Deviations from the plan

1. **A `unwritten` sentinel const in each new file** (not in §4.3/§4.4). The plan's tests 2, 4, 5,
   6 and 7 assert that the elements no case names are still written; with `undefined` or
   zero-filled `out` that assertion is luck-dependent, so both files hold
   `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));` and every test's `values` starts as
   that NaN, which no quant or code of these blocks can produce.
2. **§4.7's block-1 scale offset is off by one.** The plan writes "Block 1 at byte 18: scale 2.0
   (`0x4000` at 19..20)". Block 1's own bytes are 18..35, so its scale word is bytes **18 and 19**
   and its first quant byte is 20 — which is what the plan's own `blocks[20] = 0x03` and
   element-64 `= +4` require. The test sets `blocks[18] = 0x00; blocks[19] = 0x40;`.
3. **§7 item 8's dictated comment is false as written.** `// wide enough for one block of the
   widest block format` on `var values: [64]f32` — the widest block in the size table is Q6_K, 256
   elements and 210 bytes. The line reads
   `// Q2_0's block: 64 elements, the most of any arm's block`.
4. **§7 test 7's comment claim trimmed.** "a stride of 16 or 20 bytes, or one scale kept for both
   blocks, breaks these two" is not true of element 63: block 0 is read correctly under a wrong
   stride, so only elements 64, 65 and 127 move. The comment in the test says which ones move.
5. **Line counts differ slightly from §3's numstat** (same files, retyped comments plus the
   sentinels): q8_0 153 vs 164, q2_0 161 vs 164, dequantize 56/6 vs 47/5, golden 18/9 vs 16/9;
   `float.zig` 1/1 and `main.zig` 2/0 match. `loc` measured 7450 vs the predicted 7454.

Everything else — the two row functions, all eleven §7 cases, the two comptime assert blocks, the
`[_]u8` index tables in tests 4 and 7 — is the plan's.

## Fitness

`zig build` ok; `zig build test` exit code 0; `zig fmt --check` clean; `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`, exit 0.

```
| build              | build_ok          | 1               | == 1             | 1                 | yes | pass |
| tests              | test_ok           | 1               | == 1             | 1                 | yes | pass |
| format             | fmt_ok            | 1               | == 1             | 1                 | yes | pass |
| function-length    | fn_lines_max      | 40              | <= 70            | 40                | yes | pass |
| line-length        | line_length_max   | 98              | <= 100           | 98                | yes | pass |
| assertion-density  | assert_density    | 2.247422680412… | >= 2             | 2.252631578947… | yes | pass |
| no-recursion       | recursive_fns     | 0               | <= 0             | 0                 | yes | pass |
| bounded-loops      | unbounded_loops   | 0               | <= 0             | 0                 | yes | pass |
| handled-errors     | swallowed_errors  | 0               | <= 0             | 0                 | yes | pass |
| no-vacuous-asserts | vacuous_asserts   | 0               | <= 0             | 0                 | yes | pass |
| zero-dependencies  | dependencies      | 0               | <= 0             | 0                 | yes | pass |
| parse-errors       | parse_errors      | 0               | <= 0             | 0                 | yes | pass |
| tests-never-shrink | tests             | 155             | no_decrease      | 148               | yes | pass |
| explicit-int-sizes | usize_count       | 0               | no_increase      | 0                 | no  | pass |
| allocation-sites   | allocation_sites  | 2               | track            | 2                 | no  | pass |
| no-history-comments| history_refs      | 0               | <= 0             | 0                 | yes | pass |
| real-model-inspect | inspect_real_ok   | 1               | == 1             | 1                 | yes | pass |
| todo-markers       | todo_count        | 0               | <= 0             | 0                 | yes | pass |
| mutation-score     | mutation_score    | -               | track            | 0.8               | no  | pass |
| size               | loc               | 7450            | track            | 7073              | no  | pass |
```

Test binaries, run directly to separate the exit code from the stderr noise:

```
All 142 tests passed.     (src/main.zig module, includes the 6 new src/quant tests)
All 4 tests passed.       (tests/golden/dequantize_test.zig, now 5 golden entries)
```
plus the unchanged 9 in `tests/golden/framing_test.zig` → 155, the metric above.

Step 6 and 9 checks, run as the plan states:

```
41504 tests/golden/quant/q8_0.bin
35104 tests/golden/quant/q2_0.bin
76608 total
$ grep -n "T-" src/quant/q8_0.zig src/quant/q2_0.zig
(no output)
$ find src tests -name '*.zig' | xargs awk 'length > 98 {print FILENAME":"FNR}'
(no output)
```

No mutation *pass* was run (no `FITNESS_MUTATION_BASE`; the runner leaves `mutation_score` unset,
as the plan expects). I did plant thirteen single-line mutants in a throwaway copy under `$TMPDIR`
to check that the §7 cases and my own comments' claims hold: Q8_0 stride 32, unsigned Q8_0 quant,
big-endian scale in each format, one scale kept for a whole row, the f16 conversion skipped,
`code_bias` 0, high-bits-first extraction, Q2_0 stride 20, one-quant-byte/one-quant-element short
loops, the two switch arms swapped, and the size check moved below the switch. Every one failed a
test (the swapped arms and the moved size check panic the row-function asserts, as §7 item 8 says
they should); a thirteenth, `byte_index * elements_per_byte + sub_index` for
`sub_index + byte_index * elements_per_byte`, is the same expression and survived. The scratch copy
was deleted; the worktree was untouched by it.

## Concerns

- `zig build test` prints `failed command: …/test --cache-dir=… --seed=… --listen=-` and ~79
  `sample 0 element N: expected …, dequantized …` lines while **exiting 0**. Those lines are the
  two corrupt-input golden tests printing the mismatches they expect; the mechanism predates this
  task and the walk test itself prints nothing (`--test-name-filter` on the walk test alone gives
  zero mismatch lines and exit 0). Now that five files instead of three carry those tests, the
  noise is larger.
- `unwritten` is a container-scope const referenced only from tests. It compiles in both the test
  and the exe module; if the evaluator calls a test-only constant in a product file a smell, the
  alternative is a local `const` per test (six copies).
- The golden Q8_0/Q2_0 samples are model bytes only (2 samples, 4096 elements each, no synthetic
  sample), so the special-pattern coverage of those two formats — an f16 scale of zero, infinity,
  or a subnormal scale — rests on the unit tests, not on the goldens. The plan put none in scope.
