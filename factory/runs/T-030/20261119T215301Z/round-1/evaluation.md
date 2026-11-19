VERDICT: APPROVE

## 1. Plan conformance

Diff touches exactly plan §3's six files (`build.zig`, `src/main.zig`, `src/quant.zig`,
`src/quant/dequantize.zig`, `src/quant/float.zig`, `tests/golden/dequantize_test.zig`);
`src/gguf/tensor_type.zig`, `tests/golden/framing_test.zig`, `tests/golden/quant/*`,
`tests/golden/gen/*`, `docs/`, `fitness/` are untouched. No scope creep, no extra format, no
allocation, no CLI change.

- §4.1 `float.zig`: the three widths + their `comptime` block, three row functions each with the
  one `assert(blocks.len == out.len * <t>_element_bytes)`, `f16_to_f32` line-for-line against
  `ggml_compute_fp16_to_fp32`, `bf16_to_f32` the one shift, the two paired exponent asserts.
  Imports are `std` + `assert` only.
- §4.2 `dequantize.zig`: body in the dictated order — `row_bytes` first, then
  `if (blocks.len != expected_bytes) return error.SizeMismatch`, then the dispatch with
  `else => return error.UnsupportedTensorType`; no runtime assert, with the reason in a comment;
  the cross-table `comptime` block and the `fixture_block_bytes == 210` /
  `block_bytes(.q6_k) == 210` pair.
- §4.3 `src/quant.zig`: four re-exports, no logic (13 lines, not 9 — tracked `loc`, not a gate).
- §4.4 the golden harness: same constants, same guard order, same error names as
  `framing_test.zig`; `read_sample` → `compare_sample` → `check_file`; `out` owned by `check_file`.
- §7: all 14 test names verbatim (`diff` of the plan's quoted names against the tree is empty;
  5 + 5 + 4), plus the `src/main.zig` anchor after the `gguf/tensor_type.zig` block. §9's
  "no asserts beyond §4's" holds — the two the implementer first added and removed are gone.

## 2. Correctness (read the code, not the green suite)

- **The F16 port is bit-exact, checked independently of this suite.** I dumped the conversion for
  all 65 536 stored patterns and compared against an IEEE reference written from the binary
  layout: **0 differences among every finite pattern** (±0, all subnormals, all normals, 65504),
  and the only 1 022 differences from the naive reference are stored *signaling* NaNs, which come
  out quieted with the payload's low bits kept (`0x7C01 → 0x7FC0_2000`) — exactly what the C
  magic-multiply path does on this hardware, and what the golden file's own NaN agrees with.
  `+%` for C's `w + w`, `0xE0 << 23`, `0x1.0p-112`, `126 << 23`, `0.5`, `1 << 27`, `sign |` all
  match `ggml-impl.h:396-416` operation for operation.
- **Citations are real.** `ggml.c:449` `ggml_fp16_to_fp32`, `ggml.c:459` `ggml_bf16_to_fp32`,
  `ggml-impl.h:396` `ggml_compute_fp16_to_fp32`, `:448` `GGML_FP16_TO_FP32`, `:606`/`:611`
  `ggml_compute_bf16_to_fp32`, `:639` `GGML_BF16_TO_FP32`, and `ggml.c:663`'s `GGML_TYPE_F32`
  entry really does set no `to_float` (F16's at `:674` does) — the wording avoids T-028's error.
- **Acceptance criterion verified in a scratch copy**, beyond test 12's last byte: I flipped one
  *middle* value byte of `tests/golden/quant/f16.bin` (offset 8258, first model sample) →
  `zig build test` exits 1 and prints `sample 0 element 12: expected 3af30000, dequantized
  3af20000`. A flipped block byte and the walk's element counts are pinned the same way (mutants
  §4).
- **Harness arithmetic traced.** `f32.bin` = 2 × (16 + 16384 + 16384) = 65 568 with 8 192
  elements; `f16.bin`/`bf16.bin` = 2 × (16 + 8192 + 16384) + 58 = 49 242 with 8 199; the 58-byte
  tail is 16 + 14 + 28. `read_sample`'s `bytes.len - header_bytes` is guarded by the line above
  it; slicing uses the table's `block_bytes`, never the file's `byte_count`; the walk advances by
  a whole sample and stops only at `rest.len == 0` or `sample_count_max`. `compare_sample` reads
  exactly `elements × 4` value bytes, so no stale `out` slot is ever compared.
- The implementer's worry #1 is right and harmless: the `failed command: …test --listen=-` line
  appears on an unmodified tree too (it is what the build runner prints when a test binary writes
  to stderr). A genuinely failing test does fail the build — I planted `expectEqual(1, 2)` and got
  `exit=1` with `Build Summary: 5/7 steps succeeded (1 failed)`.
- Guard-order claims are true, not decorative: `dequantize(.q4_k, 143 bytes, 256 elements)` →
  `SizeMismatch`, and with the size check moved below the dispatch the same call answers
  `UnsupportedTensorType` (hand mutant, killed by test 8).

## 3. TigerStyle

Bounds named (`element_count_max`, `sample_count_max`, `file_bytes_max`, `fixture_block_bytes`);
no recursion; every loop over a bounded collection; no allocation; errors for operating faults and
asserts for programmer faults, with `dequantize` deliberately assert-free and saying why; names
carry units last (`f32_element_bytes`, `expected_bytes`, `block_bytes`); no `usize`; ≤98 columns;
the two `f16_to_f32` asserts are a real pair (input class against output class, not a restatement
of the line above). Comments explain why and describe the code as it is — except the two false
claims listed under Nits.

Tests assert real behaviour, including invalid input and limits: a walk that compared one value per
sample fails on `walked.elements`; `@memcpy`-corrupting tests fail if the walk stops reporting;
an empty row succeeds for the three floats and is refused as a *format* for Q4_K.

## 4. Mutants (this session only)

Tool pass, against the task base — `FACTORY_STATE="$TMPDIR/state" fitness/mutate.sh .
"$TMPDIR/mutation" dbce53c1be19`: **11 generated, 5 planted, 4 killed, 6 did not compile, 1
survived, 7 s.**

- `src/quant/float.zig:79` `twice < denormalized_cutoff` → `<=` — **equivalent mutant, proven
  rather than argued**: I ran both variants over the full 65 536-pattern domain and diffed their
  outputs; **0 differences**. At the boundary (`twice == 1 << 27`, stored `0x0400`/`0x8400`) the
  denormalized path computes `0x3F00_0400 − 0.5 = 2⁻¹⁴`, bit-identical to the normalized path. No
  test can tell it apart.

The tool plants only in changed `src/` lines, so I planted the rest by hand (endianness, shift
amounts, magic constants, dispatch arms and order, and everything in `tests/`): **37 planted, 26
killed, 5 did not compile, 6 survived.** Killed included: `.little` → `.big` in all three row
functions and in `compare_sample`; `twice >> 4`/`>> 17` off by one; `0xE0 << 23`, `126 << 23`,
`0x1.0p-112`, `wide +% wide`; `base = index`; bf16's `<< 16`; a row loop writing only element 0;
`.f32 => {}`; `.f16`/`.bf16` arms swapped; `UnsupportedTensorType` → `SizeMismatch`; size check
`!=` → `>`; size check after the dispatch; `out.len == 0` refused; blocks read from the value
section; `compare_sample` returning 0; the truncation guard `>` → `>=`; the header guard `<` →
`<=`; `walked.elements += 1`; `byte_count` checked with `>`.

The six survivors, each with its verdict:

1. `tests/golden/dequantize_test.zig:78` `EmptySample` — missing test (Nit 4).
2. `tests/golden/dequantize_test.zig:79` `TooManyElements` — missing test (Nit 4).
3. `tests/golden/dequantize_test.zig:126` `SampleCountTooLarge` — missing test (Nit 5).
4. `tests/golden/dequantize_test.zig:83` `byte_count != block_bytes` → `>` — missing test (Nit 3).
5. `src/main.zig` anchor deleted — **equivalent**: both new files are already referenced by the
   `quant` module the golden test binary imports, so removing the anchor changes nothing
   observable. The anchor is belt-and-braces for the next tasks, not load-bearing now.
6. `src/quant/float.zig:44` `assert(blocks.len == out.len * f16_element_bytes)` deleted —
   **equivalent in practice**: `dequantize` prices the row before calling, and a violated assert
   is a panic no in-process test can catch. It guards the hand-assembled call the plan §2 allows.

## 5. Metric gaming

Nothing checks nothing. `tests` 133 → 148 is the 14 named tests plus the anchor block, which is
the pattern already in `main.zig` and asserts nothing by design (it is an analysis anchor, not a
test of behaviour). `comptime { assert(golden.len == 3); }` is what stops a golden file being
dropped from the table — the per-file count asserts alone would not. Fixture-shape asserts pin file
lengths and the widest block, which no code in this diff derives. No function is split to dodge
the length limit (`fn_lines_max` stays 40, in pre-existing code). `vacuous_asserts` 0, and I found
no assert that restates a guard a few lines above it.

## Nits (non-blocking)

1. `src/quant/float.zig:172` — false fact: `0x0100` is not bf16's smallest normal and is not 2⁻¹²⁶.
   bf16's exponent field is bits 14..7, so `0x0100` carries exponent field 2 → `0x0100_0000` →
   2⁻¹²⁵; the smallest normal bf16 is `0x0080` → `0x0080_0000` → 2⁻¹²⁶. Rewrite the clause, or
   switch the case to `0x0080` and its literal. Rename the local at `src/quant/float.zig:177`
   `subnormal`: `0x0100` has a nonzero exponent field, so it is subnormal in neither format (the
   `0x0001` row of §4.5, `0x0001_0000`, is the subnormal one).
2. `tests/golden/dequantize_test.zig:171-173` — the comment claims "a printed mismatch names the
   format it was made from". It does not: `compare_sample` prints sample index, element index and
   both patterns only (`sample 0 element 12: expected 3af30000, dequantized 3af20000`). Reword to
   say that the loop walks each file as the kind its name names, or pass `file.kind` into
   `compare_sample` and print it.
3. `tests/golden/dequantize_test.zig:83` — `byte_count != block_bytes` survives becoming `>`. Add
   to test 14 a header with `elements = 4096` (`.f16`) and `byte_count = 8_191`, one short of
   `row_bytes(.f16, 4096) = 8_192`, expecting `error.ByteCountMismatch`; with `>` that input falls
   through to `error.TruncatedSample` instead.
4. `tests/golden/dequantize_test.zig:78,79` — two refusals no input reaches. Add both to test 14:
   a 16-byte header with `elements = 0`, `byte_count = 0` → `error.EmptySample` (without the guard
   the walk returns `Walk{ .samples = 0, .elements = 0 }`); and a copied buffer long enough that
   only the limit refuses — e.g. `samples_f32` in a `[file_bytes_max]u8` with its first header
   rewritten to 4097 elements and `byte_count = 16_388` — → `error.TooManyElements` (without the
   guard the same input walks past it and answers `TruncatedSample` or `ValueMismatch`).
5. `tests/golden/dequantize_test.zig:126` — `error.SampleCountTooLarge` is never reached. Walk a
   four-sample buffer, e.g. `const doubled = samples_f16 ++ samples_f16;` (98 368 bytes, static)
   with `check_file(&doubled, .f16)` → `error.SampleCountTooLarge`; without the guard that input
   returns a walk of six samples.

## Observations (not follow-ups)

- The tool planted only 11 mutants across 341 new product lines because the operators hit
  comparison/arithmetic tokens: `>> 4`, `<< 16`, `.little`, `|`, `switch` arms and the whole test
  harness are outside its reach. Hand-planting those 37 killed 26; the four golden-test additions in
  Nits 3-5 close the only gaps that a plantable operator could reach.
- The `src/main.zig` anchor is not what makes `float.zig`/`dequantize.zig` analyzed this round —
  `src/quant.zig` (imported by the golden test binary) already pulls in both, and six mutants
  inside those bodies failed compilation. It earns its keep only if the golden test module ever
  stops importing them.
- `zig build test` prints `failed command: …test --listen=-` while exiting 0 whenever a test
  binary writes to stderr — reproduced on this tree with no mutant. Tests 12/13 print their
  expected mismatches, so the line will appear in every log of this task. The exit code beside it
  is the fact; a real failure exits 1 and prints a `Build Summary` line.
