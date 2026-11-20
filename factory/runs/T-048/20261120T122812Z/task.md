## T-048: Fix the evaluator nits from T-030 to T-036
status: in-progress
origin: nits of T-030, T-031, T-032, T-033, T-034, T-035, T-036

The evaluator approved each of these tasks with non-blocking nits. One task for all of them,
because a cycle per comment fix costs more than the fixes. Do item 1 first: it is the only
nit that changes what a check can measure. Then fix the others that still hold, and drop the
rest with a reason. Line numbers are from when each nit was written, and later tasks moved
them: find each place by its text, not its number.

1. The `quiet` flag (from T-031): give `compare_sample` in `tests/golden/dequantize_test.zig`
   a `quiet: bool`, true for the corrupt-input tests that assert only that *some* value
   disagrees, so a green `zig build test` prints no `sample N element M:` lines.

### Nits from T-030 (Dequantize F32, F16 and BF16, and the golden harness)

> 1. `src/quant/float.zig:172` — false fact: `0x0100` is not bf16's smallest normal and is not 2⁻¹²⁶.
>    bf16's exponent field is bits 14..7, so `0x0100` carries exponent field 2 → `0x0100_0000` →
>    2⁻¹²⁵; the smallest normal bf16 is `0x0080` → `0x0080_0000` → 2⁻¹²⁶. Rewrite the clause, or
>    switch the case to `0x0080` and its literal. Rename the local at `src/quant/float.zig:177`
>    `subnormal`: `0x0100` has a nonzero exponent field, so it is subnormal in neither format (the
>    `0x0001` row of §4.5, `0x0001_0000`, is the subnormal one).
> 2. `tests/golden/dequantize_test.zig:171-173` — the comment claims "a printed mismatch names the
>    format it was made from". It does not: `compare_sample` prints sample index, element index and
>    both patterns only (`sample 0 element 12: expected 3af30000, dequantized 3af20000`). Reword to
>    say that the loop walks each file as the kind its name names, or pass `file.kind` into
>    `compare_sample` and print it.
> 3. `tests/golden/dequantize_test.zig:83` — `byte_count != block_bytes` survives becoming `>`. Add
>    to test 14 a header with `elements = 4096` (`.f16`) and `byte_count = 8_191`, one short of
>    `row_bytes(.f16, 4096) = 8_192`, expecting `error.ByteCountMismatch`; with `>` that input falls
>    through to `error.TruncatedSample` instead.
> 4. `tests/golden/dequantize_test.zig:78,79` — two refusals no input reaches. Add both to test 14:
>    a 16-byte header with `elements = 0`, `byte_count = 0` → `error.EmptySample` (without the guard
>    the walk returns `Walk{ .samples = 0, .elements = 0 }`); and a copied buffer long enough that
>    only the limit refuses — e.g. `samples_f32` in a `[file_bytes_max]u8` with its first header
>    rewritten to 4097 elements and `byte_count = 16_388` — → `error.TooManyElements` (without the
>    guard the same input walks past it and answers `TruncatedSample` or `ValueMismatch`).
> 5. `tests/golden/dequantize_test.zig:126` — `error.SampleCountTooLarge` is never reached. Walk a
>    four-sample buffer, e.g. `const doubled = samples_f16 ++ samples_f16;` (98 368 bytes, static)
>    with `check_file(&doubled, .f16)` → `error.SampleCountTooLarge`; without the guard that input
>    returns a walk of six samples.

### Nits from T-031 (Dequantize Q8_0 and Q2_0)

> - `src/quant/q8_0.zig:37` and `src/quant/q2_0.zig:48` — `const unwritten: f32 = ...` sits at
>   container scope in product code but is read only by the tests below it. Open its doc comment with
>   `Test helper:` (the marker the analyzer's product/test split already knows) or move the
>   declaration into the file's first test, so a reader of the product section sees no constant that
>   product logic never touches.
> - `tests/golden/dequantize_test.zig:105` (`compare_sample`, printing at `:112`) — the two corrupt-input tests print
>   every mismatch they *expect*: a green `zig build test` writes 81 `sample N element M: expected
>   …` lines to stderr, which is what made this round's implementer report a false "Concerns" entry
>   and takes real instrumentation to attribute. Give `compare_sample` a `quiet: bool` (true for the
>   flipped-value and flipped-block tests, which assert only that *some* value disagrees) so only the
>   walk test prints.

### Nits from T-032 (Dequantize Q4_K and Q5_K)

> 1. `src/quant/dequantize.zig:150-151` — the comment "A dispatch above the size check would answer
>    `UnsupportedTensorType` here instead" became false in this very change: `.q4_k` now has an arm, so
>    a dispatch above the size check would call `dequantize_q4_k`, whose assert on `blocks.len` panics
>    on 143 bytes. Say that, or use `.q6_k` (256 elements price 210 bytes, so `blocks[0..143]` is
>    still a wrong count) if the intent is to keep the format refusal as the wrong alternative.
> 2. `src/quant/k_quants.zig:440` — "Adding the 5th bit after the multiply would give 53.5 instead of
>    76.75" omits this fixture's own `m1 = 0.25 * 3 = 0.75`: the element under that mutation is
>    `37.5 + 16 - 0.75 = 52.75`. Write 52.75, or name 53.5 as the product before `m1` is subtracted.
> 3. `src/quant/k_quants.zig:500` — `// group 1 has no qs byte of its own` is false: every group owns
>    32 bytes of `qs` (group 1's are block bytes 80..111); the fixture merely leaves them zero. Write
>    "0.0: element 64 reads qs byte 80, which is zero, and qh[0] bit 2 is clear".
> 4. `src/quant/k_quants.zig:352-353` — rewrap left a doubled word: "Block 1 starts at / at byte 144".
>    Drop one "at".
> 5. `src/quant/k_quants.zig:211-212, 253-254, 289-290, 328-330` — these fixture comments name
>    scale-section offsets ("bytes 0..3", "bytes 4..7", "bytes 8..11") while the code they describe
>    writes block bytes 4..7 and 12..15, and the same words in `scale_min`'s own doc
>    (`:83`) do mean section bytes. Give one of them the second coordinate once ("scale bytes, 4 on in
>    the block"), or set the fixtures through `blocks[2 * half_bytes ..][0..scale_min_bytes]` so
>    comment and code count from the same byte.

### Nits from T-033 (Dequantize Q6_K)

> - `src/quant/k_quants.zig:658-661`: the comment above `seen` restates the test's opening comment
>   almost word for word ("3 times the smallest scale here, 129, is past any int8 scale" appears at
>   :640 and again at :660). Keep one: leave :636-644 as the argument and cut :658-661 down to the
>   sentence that says how the check works ("`seen` is indexed by the product itself, so `distinct`
>   counts the different products").
> - `src/quant/k_quants.zig:279`: the doc comment wraps mid phrase — "…is the block's 16 scales. A
>   code is" / "read as `code - 32`, so both factors…". Rewrap the sentence to a break at a clause
>   boundary (the line has 47 columns of slack); `zig fmt` will not do it.

### Nits from T-034 (Dequantize IQ4_NL and IQ4_XS)

> - `src/quant/iq4.zig:293-294` — the test 5 comment says "Without the offset of 32 every value below
>   is zero, because code 0 times anything is zero". False for two of the five asserted elements:
>   sub-block 7 holds code 63, so with the bias dropped its pair would be `63·-127 = -8001` and
>   `63·113 = 7119`, not zero — only elements 0, 16 and 32 (sub-blocks 0 and 1, code 0) go to zero.
>   Rewrite as: "Without the offset of 32 the three values that come from code 0 are zero; sub-block
>   7's two become 63 times the table entry instead." (The bias mutant is killed either way —
>   elements 0/16/32 mismatch first — so this is about what the comment teaches, not about coverage.)

### Nits from T-035 (Dequantize IQ3_XXS, with checked lookup tables)

> - `src/quant/iq_tables.zig:439-442` — `test { _ = &first_difference; _ = &iq2s_grid; }` is a dead
>   declaration: the file is already reachable from product code (`iq3_xxs.zig:31` imports it, and
>   the tables are read at `iq3_xxs.zig:71,84,85`), so the anchor pins nothing, and it counts as one
>   of the 185 `tests` (`tests-never-shrink`'s new floor) while asserting nothing. Verified in
>   scratch: deleting those four lines leaves `zig build test` exit 0, and moving the two
>   `_ = &…;` lines into the existing `comptime` block at `:417` also leaves it exit 0. Do the move
>   (the lesson's rule is that an anchor is not a test), or delete them; leave
>   `src/main.zig:546` alone, that import is AGENTS.md's house rule for a new file.

### Nits from T-036 (Dequantize IQ3_S)

> - `tests/golden/dequantize_test.zig:67` and `:70`: the per-file comments say "as the other four
>   quantized files" and "as the other five quantized files". Both are false — the `golden` table walks
>   9 quantized files, so from either comment's own file there are eight others — and they now sit two
>   lines from the correct "other eight" wording this change wrote at `:74` and `:77`. Make both read
>   "eight" (or state the count once above the `comptime` block instead of repeating it per file), so
>   the next format added has one place to update rather than four drifting numbers.

### Acceptance
- A passing `zig build test` prints no expected-mismatch lines.
- Every other nit above is fixed, or dropped with a reason in the report.

