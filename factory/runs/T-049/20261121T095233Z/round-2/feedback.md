VERDICT: APPROVE

One shared reader exists, it holds every guard, every guard is reached by an input, and the
framing of a golden file is now checked by one body of tests in both golden binaries.

## Plan conformance

All nine §6 steps are done and the greps print what the plan predicted, with the numbers
re-measured here: `grep -rn 'fn read_sample' tests/` is one line
(`tests/golden/sample.zig:70`), `grep -c '^test '` is 5 / 6 / 7, `tests` is 238, and
`git diff 8545c7d -- src bench tests/golden/quant` is empty, so no product line and no golden
byte moved. Nothing was added beyond §3's four paths; `drain` (`tests/golden/sample.zig:134`)
is the only new name outside the plan and it is a `/// Test helper` the refusal tests need
because `read_sample` stayed private — which is what keeps the acceptance grep at one hit.

Round 1's four failing items are all addressed: `test_ok` (both named inputs now reach their
guard, and the fix to the second — walking the 31-byte tail instead of asking `read_sample`
about it — is right, since `read_sample` only ever reads the sample at the front), `fmt_ok`
(the scratch `probe.zig` is gone, not reformatted; `zig fmt --check src tests build.zig`
exits 0), `line-length` (max 100, and `awk 'length > 100'` over `tests/golden/*.zig
src/*.zig src/*/*.zig` prints nothing here), and `usize_count` back to 0.

The four documented deviations all hold up. Deviation 1 (one `quant_module` for both golden
test modules instead of the plan's `addImport("tensor_type", …)`) is not a preference, it is
forced: applying §6 step 3 literally in a scratch copy — `dequantize_tests.root_module.
addImport("tensor_type", tensor_type_module);` with the shared file importing the table —
fails to compile with `src/gguf/tensor_type.zig:1:1: error: file exists in modules 'quant'
and 'tensor_type'`. Deviation 2 corrects §7's arithmetic the right way: §7's
"`q4_k_sample_bytes` ends at 2_336" is wrong (16 + 2_304 + 4_096 × 4 = 18_704, twice that is
`q4_k.bin`'s 37_408 bytes, which `sample.zig:45` pins), so a flip at 100 is a block byte and
the value flip belongs at 2_400. Deviation 3 is the contract's own requirement. Deviation 4
is a real plan bug and the fix is the one §4.4 supports.

One deviation is undocumented and harmless: §4.1 dictated
`assert(element_count_max % tensor_type_module.block_elements_max == 0)`, which the file does
not carry — `src/quant.zig` re-exports `TensorType`, `from_u32` and `row_bytes` but not
`block_elements_max`, and `src/` is out of scope. What replaces it is stronger for this file:
`assert((quant.row_bytes(.q4_k, element_count_max) catch 0) == 2_304)` and the 8_192 twin
(`tests/golden/sample.zig:41,43`) pin the exact block-section length every corrupt buffer
copies, not just divisibility.

## Correctness

Traced by hand, not by the suite. `q4_k.bin` = 37_408 = 2 × 18_704; `f16.bin` = 49_242 =
2 × 24_592 + 58, so its third sample is the 7-element synthetic one and `samples_f16[0..
49_239]` leaves that sample 39 of its 42 bytes — the walk reads two whole samples and refuses
the third. The `many` buffer is 3 × 18_704 + 16, so `next()` returns three samples and answers
`SampleCountTooLarge` on the fourth call with 16 unread bytes in hand, which is what pins the
guard *before* the read. Arithmetic is safe where the guard chain says it is: after
`element_count > element_count_max` and `byte_count == row_bytes(kind, element_count)`, both
terms of `byte_count + value_bytes` are at most 16_384 (F32 at 4096 elements), so the sum
cannot wrap and `bytes.len - header_bytes` is already non-negative. All eight codes the
reader can answer — `TruncatedSample`, `UnsupportedTensorType`, `TypeMismatch`, `EmptySample`,
`TooManyElements`, `NotBlockAligned`, `ByteCountMismatch`, `SampleCountTooLarge` — have an
input in the file; `read_sample` and `Sample` are private so no caller can skip the guards.

Both binaries really run the shared tests, which is the load-bearing assumption of §2: running
the compiled artifacts directly gives `All 12 tests passed` for `framing_test` (5 + 7) and
`All 13 tests passed` for `dequantize_test` (6 + 7), with `sample.test.*` named in both. The
file is anchored through those imports, so nothing needs an anchor.

## Mutants

The tool's claim: 39 planted on the changed `tests/` lines, 38 killed, 1 claimed equivalent,
4 invalid. The claim at `tests/golden/sample.zig:77` (swap `element_count == 0` and
`element_count > element_count_max`) **holds**: the predicates are disjoint over `u32` with
`element_count_max = 4_096`, the two lines are adjacent returns, and nothing observable (no
assert, slice, allocation or print) sits between them, so no input can tell the orders apart.

Hand plants for what the operators do not reach, each in a copy of `src tests build.zig
build.zig.zon` under `$TMPDIR` with its own `ZIG_LOCAL_CACHE_DIR`, one `zig build test` per
plant — **8 planted, 8 killed** (each fails in both golden binaries):

1. `self.walked == sample_count_max` → `>` : fails the sample-limit test.
2. `sample_count_max = model_sample_count + 2` : fails the sample-limit test (the doubled
   `q4_k` file, which has no fifth sample to refuse).
3. delete `if (all.len == 0) return error.TruncatedSample;` : fails the empty-file case.
4. `byte_count != table_bytes` → `>` : fails the byte-count test (the `2_304 - 1` and
   `8_192 - 1` headers).
5. `bytes.len < header_bytes` → `<=` : fails three tests — the type test, the over-limit test
   and the empty-sample test, all of which hand a buffer of exactly 16 bytes.
6. delete `self.walked += 1;` (state carried between calls) : fails the sample-limit test and
   the walk-count test.
7. swap the two fields' slices (`.block_bytes` ↔ `.value_bytes`, same type, so it compiles) :
   five tests abort.
8. `rest = bytes[header_bytes + byte_count + value_bytes ..]` → drop `value_bytes` : fails the
   framing walk, the F32 rule, three shared tests and all three dequantize walks.

Acceptance flips, both run myself in that scratch copy with the goldens restored after each
(one differing byte per flip, confirmed by `cmp -l`): offset 2400 of `q4_k.bin` (a value byte
of the first sample, inside 2_320..18_703) exits 1 with
`expected 3c9e3dff, dequantized …` plus the checksum test, and offset 8 (the low byte of
`byte_count`) exits 1 with 13 failing tests across both binaries, including
`sample.test.truncation inside a sample is refused`. The worktree's goldens are untouched:
`git diff 8545c7d -- tests/golden/quant` is empty.

## TigerStyle

`next()`'s guard-then-postcondition pair matches the style doc's own `RingBuffer.push`
example, and the limits are named constants (`element_count_max`, `sample_count_max`) rather
than literals at the comparison. The negative space is the body of the new file: every one of
its seven tests is a refusal, and the fixture shapes are pinned (`q4_k_sample_bytes * 2 ==
samples_q4_k.len`, `samples_f16.len > f16_sample_bytes`, `stored == 8_192`, `priced ==
16_388`), so a corrupt-input test cannot silently be measuring a different sample. Every
comment I checked against the code it sits on is true, including the two that name a boundary
(`element_count_max × 4` as the cap on both terms of the truncation sum, and
`row_elements_max` making `row_bytes`' `TooManyElements` unreachable). No function split to
dodge the length limit: `read_sample` is 30 lines of one guard chain, `Samples.next` is 8.

## Nits (non-blocking)

- None

## Notes

- `tests/golden/framing_test.zig:196` (`expectEqual(file.samples, walked)`) restates the trip
  count of the `for (0..file.samples)` loop above it: if the walk ran short the `?` unwrap at
  line 185 would already have panicked. It is true and it was dictated by §4.5, so it costs
  nothing to leave; it is the one assertion in the diff I would not write myself.
- `build.zig:64-65` ("The same samples, read by a test module rooted in `tests/golden/` …") now
  repeats what the new five-line comment above `quant_module` says. Both are true; the second
  is the one that explains the wiring.
- The plan's §4.1 `block_elements_max` divisibility assert is unreachable from a test helper
  that may only import `src/quant.zig`. If a later task wants that invariant asserted again,
  the cheap route is re-exporting `block_elements_max` from `src/quant.zig`, not a second
  module.
- `largest_file_bytes = 65_568` stays a manual edit if `f32.bin` is ever regenerated; its
  comptime upper-bound assert (`tests/golden/dequantize_test.zig:154`) turns that into a
  compile error rather than a silent overrun, which is the right shape.
