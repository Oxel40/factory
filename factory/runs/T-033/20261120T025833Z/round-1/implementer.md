# T-033 round 1 — implementer

## Summary

`dequantize_q6_k` is in `src/quant/k_quants.zig` with the plan's 15 `q6_*` constants, its 9 new
`comptime` layout asserts and the plan's three tests; the `.q6_k` arm is in the `dequantize`
dispatch with its two `SizeMismatch` cases (209 and 211 bytes for a 256-element row), `.q6_k`
joined the empty-row list with `.iq4_nl` taking over the refused case there, and
`fixture_block_bytes` is `block_bytes_max + 1`. `tests/golden/dequantize_test.zig` embeds
`quant/q6_k.bin` (39_520 bytes, asserted), walks its two samples of 4096 elements through the
golden table (`golden.len == 8`), and the flipped-value and flipped-block tests now run over it
too. All 167 tests pass and every fitness gate passes.

The two acceptance items hold: the golden walk compares 8192 values of `q6_k.bin` bit for bit with
zero mismatches (a mismatch returns `error.ValueMismatch` and the test would fail), and test
"a Q6_K element's value names its own index: 256 different products of scale and quant" builds one
block whose 256 outputs are pairwise different — the test itself computes `distinct` and expects
`block_elements`, which it gets.

## Files changed

- `src/quant/k_quants.zig` (+356 −12): module doc comment (see Deviations), 15 `q6_*`
  constants after `subblocks_in_a_byte`, 9 asserts at the end of the existing `comptime` block,
  `pub fn dequantize_q6_k` after `dequantize_q5_k`, and the three new tests at the end. The Q4_K
  and Q5_K code and tests are untouched.
- `src/quant/dequantize.zig` (+18 −10): `.q6_k` arm before `else`; `fixture_block_bytes` =
  `block_bytes_max + 1` with `assert(fixture_block_bytes == 211)`; the two `.q6_k` size refusals;
  the refused-format table 6 → 5 cases; the empty-row loop now `.q6_k`-inclusive with `|kind|` and
  `.iq4_nl` as the refused format.
- `tests/golden/dequantize_test.zig` (+9 −4): `samples_q6_k` embed, its length assert, the
  `golden` table row, `golden.len == 8`, and the doc-comment/test-name wording for eight files.

Nothing else changed: `git status --porcelain` prints exactly those three `M` lines, and
`git diff --numstat` is

```
18	10	src/quant/dequantize.zig
356	12	src/quant/k_quants.zig
9	4	tests/golden/dequantize_test.zig
```

## Deviations from the plan

1. **`ggml-common.h` line for `block_q6_K`: 362, not 361.** In this checkout 361 is the struct's
   own `// Effectively 6.5625 bits per weight` comment and 362 is the `typedef struct {`, which is
   the convention the file already uses (`block_q4_K` cited at 327, `block_q5_K` at 344, both
   typedef lines):

   ```
   $ grep -n "typedef struct" ggml-common.h | awk -F: '$1>315 && $1<370'
   327:typedef struct {
   344:typedef struct {
   362:typedef struct {
   $ grep -n "block_q4_K;\|block_q5_K;\|block_q6_K;" ggml-common.h
   337:} block_q4_K;
   355:} block_q5_K;
   367:} block_q6_K;
   ```

2. **The module doc comment of `k_quants.zig` was updated.** The plan lists no change to it, but
   its first words were "The two 256-element K-quant formats", which this change makes false, and
   no other task owns it. It now names three formats, cites `dequantize_row_q6_K`
   (`ggml-quants.c:1939`, the real line: `grep -n "dequantize_row_q6_K" ggml-quants.c` →
   `1939:void dequantize_row_q6_K(...)`), says `block_q6_K` is 16 groups of 16 elements with one
   signed 8-bit scale each and no min, restricts "the 12 scale bytes" sentence to "those first two
   formats", and adds Q6_K's `d * sc * q` with its `code - 32`. No Q4_K/Q5_K sentence changed its
   meaning.
3. **Two golden-test comment counts/wordings the plan dictates are false.** Its new length assert
   says "the same 4096 elements of 16_384 value bytes as the other **five** quantized files": the
   walked table holds five quantized files *including* `q6_k.bin` (q8_0, q2_0, q4_k, q5_k, q6_k),
   so it reads "the other four". Its doc-comment hunk turned "Every sample of … is walked, its
   block bytes" into "… are walked, their block bytes"; the sentence's subject is still "Every
   sample", so the original singular is kept.
4. **One fixture comment in test 3 is false and was rewritten.** The plan's comment says "Element
   35 reads the low 4 bits of `ql[35]` and element 67 the high 4 bits of that same byte". Element
   35 does read `ql[35]` (`32 * (quarter % 2) + position` with `quarter = 1`, `position = 3`), but
   element 67 is `quarter = 2, position = 3` and reads the high nibble of `ql[3]` — the byte the
   line above (`blocks[3] = 0xF0`) writes — not `ql[35]`. The comment now names both bytes; every
   asserted value is the plan's (`0xC33A0000` at 35 and 67).
5. **One function-doc clause is false and was rewritten.** "the 16 elements that share those two
   terms are one scale group": sharing only `8 * half` and `position / 16` is 64 elements spread
   over four different scale indices (`2 * quarter` also enters). It now says the 16 elements that
   share a `quarter` and a `position / 16` are one scale group, and that 4 quarters × 2 groups ×
   2 halves is the block's 16 scales.
6. **The new `comptime` block's first comment opens "`ggml-common.h`'s own `static_assert(...)`"
   instead of the plan's "is that header's `static_assert(...)`**, which starts mid-sentence; this
   is the wording the Q4_K assert above it already uses.
7. **Step 5's `grep -c '^sample '` is not 0, and is not a usable signal in this tree.** Two
   reasons. First, `zig build test` caches the run step: with nothing recompiled the redirect is
   empty (`wc -c` on the log printed `0`), which is a false 0. With a genuinely fresh cache dir the
   count is nonzero both before and after this change, because the flipped-value and
   flipped-block golden tests *print every mismatch they expect* — an open nit of T-031, backlog
   T-042 item 2, not yet applied. The real comparison:

   ```
   $ # unmodified HEAD tree, fresh cache dir
   $ zig build test --summary all --cache-dir "$TMPDIR/zc-before" >"$TMPDIR/test-before.log" 2>&1
   exit=0; grep -c '^sample ' → 577; 164/164 tests passed
   $ # this tree, fresh cache dir
   $ zig build test --summary all --cache-dir "$TMPDIR/zc-f3" >"$TMPDIR/final-test.log" 2>&1
   exit=0; grep -c '^sample ' → 580; 167/167 tests passed
   ```

   580 − 577 = 3, which is `q6_k.bin`'s own corrupt-input output: one line from the flipped value
   byte and two from the flipped block byte (`sample 0 element 0: expected 3b617800, dequantized
   3be17800` and `sample 0 element 64: expected 3c7d3800, dequantized 3b7d3800`). The walk test
   itself prints nothing, i.e. zero mismatches over its 8192 elements.
8. **§2's `dequantizer_exists` does not exist in the tree**: `grep -rn dequantizer_exists src/
   tests/` prints nothing, so there was nothing to keep true. The facts it stands for are already
   right (`src/gguf/tensor_type.zig:141` `.q6_k => 210`, `:25` `q6_k = 14`), and that file did not
   change, as §9 requires. The new `assert(q6_k_block_bytes == tensor_type_module.block_bytes(.q6_k))`
   ties the two together.
9. **Metric numbers moved slightly from §8's prediction**, all of it from the comment fixes above:
   `loc` 8343 (predicted 8335), `line_length_max` 98, `fn_lines_max` 48, `assert_density`
   2.237623762376238, `tests` 167. §5.1's "every line is already at most 98 columns" held for the
   code but not for two of my rewritten doc-comment lines, which first measured 99 and were
   rewrapped; `awk 'length > 98'` now prints nothing for the three files.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit3"` → `### Fitness: all gates pass`, every gate
`pass`:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 98 | <= 100 | 98 | yes | pass |
| assertion-density | assert_density | 2.237623762376238 | >= 2 | 2.24 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 167 | no_decrease - | 164 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| size | loc | 8343 | track - | 7986 | no | pass |
```

`zig build` exits 0. `zig build test --summary all` (fresh cache dir) exits 0:

```
Build Summary: 7/7 steps succeeded; 167/167 tests passed
test success
+- run test 154 pass (154 total) 21ms MaxRSS:22M
|  +- compile test debug native success 337ms MaxRSS:164M
+- run test 9 pass (9 total) 3ms MaxRSS:5M
|  +- compile test debug native success 278ms MaxRSS:157M
+- run test 4 pass (4 total) 7ms MaxRSS:5M
   +- compile test debug native success 277ms MaxRSS:157M
```

(the `failed command: … --listen=-` line in that log is the test binary writing to stderr, and the
exit code is 0). No line in the three files exceeds 98 columns; `zig fmt src tests
build.zig` changed nothing after the rewrap.

## Concerns

- `src/quant/dequantize.zig:150-151` is stale in the current tree, and this change does not touch
  it: "A dispatch above the size check would answer `UnsupportedTensorType` here" describes
  `.q4_k`, which has an arm and would assert on 143 bytes instead. That is backlog T-044 (nits of
  T-032) item 1, whose suggested alternative is exactly the `.q6_k` case this task added
  (`blocks[0..143]` is still the wrong count for 256 Q6_K elements). I left it to that task rather
  than half-edit another task's nit.
- The function's exactness comment is the plan's and is a loose bound: "11 + 7 + 6 = 24 of f32's
  24". The tightest count is 11 (f16 `d`) + 7 (`|scale| ≤ 127`) + 5 (`|quant| ≤ 31`) = 23 bits, so
  "never rounds" is right and the sum is only generous. Kept verbatim from the plan; the golden
  walk is the real evidence (8192 bit-exact values per sample).
- The `sample …` prints from the two corrupt-input golden tests are pre-existing noise (577 lines
  on unmodified HEAD) and made this round's step-5 check misleading; T-042 item 2 would silence
  them.
- No mutation pass was run, per §9.
