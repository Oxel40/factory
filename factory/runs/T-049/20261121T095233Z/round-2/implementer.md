# T-049 round 2 — implementer

## Summary

One shared golden-sample framing now exists: `tests/golden/sample.zig` holds the sample header
layout, the `Sample`/`Progress` shapes, the single `read_sample`, the `Samples` walk and the seven
refusal tests that reach every guard by input. Both golden test modules reach it by the relative
`@import("sample.zig")`, so it is not a module of its own and its tests run in both binaries.
`grep -rn 'fn read_sample' tests/` prints exactly one line. No file under `src/` changed.

Round 2's own diff (on top of round 1) fixes the three failing gates: the two broken refusal tests,
the formatter, the 117-column line, and the surviving mutant.

Per-file test declarations: `framing_test.zig` 5, `dequantize_test.zig` 6, `sample.zig` 7 — the
plan's 5 + 6 + 7, and the `tests` metric goes 237 → 238.

Commands run in the worktree before reporting:

```
zig build                                  -> build_ok=0
zig build test          (> /dev/null)      -> test_exit=0
zig fmt src build.zig                      -> fmt_ran=0
zig fmt --check src tests build.zig        -> fmt_exit=0
awk 'length > 100' tests/golden/*.zig src/*.zig src/*/*.zig   -> no output
```

The §6/§7 greps, and what they print here:

```
--- grep -rn 'fn read_sample' tests/ ---
tests/golden/sample.zig:70:fn read_sample(bytes: []const u8, expected: TensorType) !Progress {
--- @import("sample.zig") ---
tests/golden/framing_test.zig:14:const sample = @import("sample.zig"); // the header reader and the walk over a file
tests/golden/dequantize_test.zig:17:const sample = @import("sample.zig"); // the sample header reader, shared with the framing tests
--- test counts ---
tests/golden/framing_test.zig:5
tests/golden/dequantize_test.zig:6
tests/golden/sample.zig:7
--- Sample struct ---
tests/golden/sample.zig:55:const Sample = struct {
--- build.zig tensor_type ---
(grep exit 1)
--- tests importing tensor_type ---
(grep exit 1)
```

`grep -n 'fn read_sample' tests/` as §6 step 6 writes it needs `-r` here (`grep: tests/: Is a
directory`); with `-r` it prints the single line above, `N` = 70.

## Files changed

Against the task base `8545c7d` (`git diff --stat 8545c7d -- src tests build.zig bench`):

```
 build.zig                        |  21 +--
 tests/equivalent_mutants.jsonl   |   1 +
 tests/golden/dequantize_test.zig | 170 ++++-------------------
 tests/golden/framing_test.zig    | 195 ++++----------------------
 tests/golden/sample.zig          | 292 +++++++++++++++++++++++++++++++++++++++
 5 files changed, 355 insertions(+), 324 deletions(-)
```

- `tests/golden/sample.zig` (new, 292 lines): `header_bytes`, `element_count_max`,
  `f32_bytes_per_element`, `sample_count_max` (derived as §4.1 says), the `Sample`, `Progress`,
  `read_sample` and `pub const Samples` of §4.3/§4.4, the comptime layout asserts, and the seven
  §7 tests. Every guard — header length, unknown id, foreign format, empty, over-limit,
  `row_bytes`' `NotBlockAligned`, byte-count `!=` on both sides, truncation in the blocks, in the
  values, in a trailing half-header, the sample limit, and the empty file — is reached by an input.
- `tests/golden/framing_test.zig`: keeps its 5 tests, keeps `file_bytes_max = 1_048_576`, imports
  the shared file, no copy of `Sample`, `read_sample`, the walk or the guards.
- `tests/golden/dequantize_test.zig`: keeps its 6 tests, `check_file` now drives
  `sample.Samples`, its 65 568 buffer constant is named `largest_file_bytes` (§2) and the framing
  copies are gone.
- `build.zig`: one `quant_module` (root `src/quant.zig`) handed to both golden test modules; the
  comment says why both need it (the shared reader's guards call `from_u32` and `row_bytes`).
- `tests/golden/probe.zig`: **deleted** (38 lines, see Feedback addressed).
- `tests/equivalent_mutants.jsonl`: one claim added, for the one survivor.
- Untouched: `src/`, `bench/`, every `tests/golden/quant/` golden (verified — the worktree's
  `git status --porcelain` lists only the four paths above).

## Deviations from the plan

1. **`build.zig` shape (§6 step 3, §7 grep).** The plan adds
   `dequantize_tests.root_module.addImport("tensor_type", tensor_type_module);` and expects
   `grep -n 'tensor_type' build.zig` to show that added line. What the tree does instead — and what
   round 1 already shipped, which the round-1 feedback did not ask to change — is one module rooted
   at `src/quant.zig` imported as `quant` by *both* golden test modules; `tensor_type_module` is
   gone. Evidence, printed above: `grep -n 'tensor_type' build.zig` and
   `grep -rn '@import("tensor_type")' tests/` both exit 1 (no output). The reason it is correct:
   `src/quant.zig` re-exports `TensorType`, `from_u32` and `row_bytes` from
   `src/gguf/tensor_type.zig`, which it already imports by path, so a second module rooted there
   would put one file in two modules; one shared `quant_module` instance also keeps
   `sample.Samples`' format and `quant.dequantize`'s parameter the same type in the dequantize
   binary. It is one fewer module and one fewer import than the plan's wiring.
2. **§7's byte-flip arithmetic is wrong, so its flip offset is a block byte, not a value byte.**
   §7 says "`q4_k_sample_bytes` ends at 2_336 and the first sample's values run 2_320..2_335".
   `q4_k_sample_bytes = 16 + 2_304 + 4_096 × 4 = 18_704`, and two of them are the whole file:
   `18_704 × 2 = 37_408`, the length `q4_k.bin` has on disk and what
   `sample.zig:45 assert(q4_k_sample_bytes * 2 == samples_q4_k.len)` pins. So the first sample's
   value section runs **2_320..18_703** and `seek=100` would flip a *block* byte. The acceptance's
   "one byte in sample values" was done at offset **2_400** instead (see Fitness); the header flip
   stayed at offset 8.
3. **`tests/equivalent_mutants.jsonl` is changed, and a mutation run was done, though §9 lists both
   as out of scope.** The contract's mutant instruction names that exact file for an equivalent
   mutant and the prompt orders the run with `FITNESS_MUTATION_BASE`; §9's "No mutation run" cannot
   hold alongside it. One line added, no existing claim touched.
4. **§7 item 5's third case cannot be answered by `read_sample` alone.** "one whole sample plus a
   header one byte short (31 bytes) → `TruncatedSample`" — `read_sample` on that buffer returns the
   whole sample at the front and never looks at the 15 bytes after it, so it returns no error. That
   is what made the round-1 test fail. The case is kept and reaches the guard through the walk
   (§4.4's `Samples`), which is the thing that reads the short header; the comment in the test says
   so. See Feedback addressed.

## Feedback addressed

1. **`tests.test_ok = 0` (gate FAIL).** Four failures, two per golden binary, both in shared tests.
   The feedback names them:

   ```
   sample.zig:159:5: ... in test.a sample that declares another format or an id outside the table is refused (framing_test.zig)
       try std.testing.expectError(error.TruncatedSample, read_sample(&header, .q4_k));
   error: 'sample.test.truncation inside a sample is refused' failed:
       .../std/testing.zig:634:9: ... return error.TestExpectedError;
   sample.zig:232:5: ... in test.truncation inside a sample is refused (dequantize_test.zig)
       try std.testing.expectError(error.TruncatedSample, read_sample(tail, .q4_k));
   ```

   Both were inputs that did not reach the guard they named.
   - Item 1: after the `type_id = 0` case the header still held id 0, so the last assertion asked
     for `TruncatedSample` of a header whose format guard fires first and answered `TypeMismatch`.
     The input now writes `12` (Q4_K, the format asked for) back before the length case, so type and
     count pass and only the buffer's length refuses — which is what the §7 item says it pins.
   - Item 2: `read_sample(tail, .q4_k)` hands back the whole first sample; `testing.zig:634`
     `error.TestExpectedError` is the tool saying no error came back. The 31-byte-after-one-sample
     buffer is now walked: `Samples.init(tail, .q4_k)`, one `next()` for the whole sample, then the
     next `next()` reads the 15-byte header and answers `TruncatedSample`.

   Now: `zig build test` → `test_exit=0` and `Build Summary: 7/7 steps succeeded`
   (`zig build test --summary all`), and the fitness run reports `test_ok 1`.
2. **`format.fmt_ok = 0` (gate FAIL).** The offender was `tests/golden/probe.zig`, a 38-line
   unreferenced scratch probe (it printed diagnostics through `sample.Samples`; nothing imports it,
   so nothing of it was compiled into a test, and it is not in §3's file list). Deleted rather than
   reformatted. `zig fmt --check src tests build.zig` exits 0.
3. **`line-length.line_length_max = 117` (gate FAIL).** Both named offenders are gone:
   `tests/golden/probe.zig:12` (117 columns) went with the file, and
   `tests/golden/sample.zig:284` (101) was shortened to
   `try std.testing.expectEqual(file.samples, walk.walked); // the walk counts its samples` (94
   columns). `awk 'length > 100'` over `tests/golden/*.zig src/*.zig src/*/*.zig` prints nothing;
   the gate reports `line_length_max 100`.
4. **`explicit-int-sizes.usize_count = 3` (warn).** All three were in `probe.zig`; with it deleted
   the metric is back to `0`, `no_increase` pass.
5. **`no-surviving-mutants` (unmeasured in round 1).** Ran the mutation pass on the task base; one
   survivor, `tests/golden/sample.zig:77 guard-swap`, claimed as equivalent — the two predicates
   are disjoint (`element_count == 0` can never be `> element_count_max`), nothing observable sits
   between the two returns, and every input answers the same error in either order. No input can
   kill it, so no test was added for it.

## Fitness

`FITNESS_MUTATION_BASE=8545c7d16359388232947837449a89b1a7be27f7 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`

```
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.158273381294964 | >= 2 | 2.1285714285714286 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 238 | no_decrease - | 237 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| mutation-score | mutation_score | 1 | track - | - | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| size | loc | 12502 | track - | 12472 | no | pass |

### Mutation: 38 of 39 mutants killed (lines changed since `8545c7d16359`)

4 did not compile and count for nothing; 42 s.

No mutant survived.
```

Before the claim was added, the same pass reported the one survivor:

```
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
- `tests/golden/sample.zig:77` guard-swap: `if (element_count == 0) return error.EmptySample; ⏎ if (element_count > element_count_max) return error.TooManyElements; // before any multiply` → `if (element_count > element_count_max) return error.TooManyElements; // before any multiply ⏎ if (element_count == 0) return error.EmptySample;`
```

Byte flips, in a scratch copy at `$TMPDIR/T-049-scratch` (the worktree's goldens are untouched —
the `cmp`/restore lines below, and `git status --porcelain`, which lists only the four changed
paths). Each flip XORs one byte with 0xFF and shows the number of differing bytes against the
pristine copy:

```
baseline (no flip):        zig build test -> exit 0

flipped offset 2400 from 0 to 255      # a value byte of the first Q4_K sample (2_320..18_703)
1                              # bytes differing from the pristine copy
error: 'dequantize_test.test.all samples of the thirteen walked formats dequantize to the values ggml wrote, bit for bit' failed:
       sample 0 element 20: expected 3c9e3dff, dequantized 3c9e3d00
error: 'framing_test.test.every golden file holds the bytes the generator wrote' failed:
       expected 8566362613445300560, found 1685581895454528179
23/25 tests passed (2 failed)
+- run test 11 pass, 1 fail (12 total)
+- run test 12 pass, 1 fail (13 total)
exit=1

flipped offset 8 from 0 to 255         # a header byte: the low byte of `byte_count`
error: 'dequantize_test.test.a flipped block byte is a mismatch too, so the blocks really are what is read' failed:
error: 'dequantize_test.test.a flipped value byte is a mismatch, and the walk names the format it belongs to' failed:
error: 'dequantize_test.test.all samples of the thirteen walked formats dequantize to the values ggml wrote, bit for bit' failed:
error: 'framing_test.test.every golden file holds the bytes the generator wrote' failed:
error: 'framing_test.test.every golden file is whole samples of the format its name names' failed:
error: 'sample.test.a file with more samples than the limit is refused, not walked to its end' failed:
error: 'sample.test.a sample that declares another format or an id outside the table is refused' failed:
error: 'sample.test.the walk covers a file exactly, and an empty file is refused' failed:
error: 'sample.test.truncation inside a sample is refused' failed:
+- run test 6 pass, 6 fail (12 total)
+- run test 6 pass, 7 fail (13 total)
exit=1
restored
```

(The scratch runs print `usage: app inspect …` and a `failed command: … --listen=-` line while
still exiting 0; the exit code is the gate's, per the project note.)

## Concerns

- The single `equivalent_mutants.jsonl` claim is the only reason `no-surviving-mutants` passes; if
  the evaluator rejects the reason, that gate fails and no test can rescue it — the two guards are
  disjoint by their own predicates.
- `sample.zig` is imported by both test roots, so its 7 tests execute twice at run time (12 tests
  in the framing binary, 13 in the dequantize one) while the `tests` metric counts 18 declarations.
  That is the cost of §2's measured decision not to make it a module of its own.
- The framing binary now compiles the whole `quant` area (it imports the `quant` root, which
  re-exports the dequantizers) rather than only the size table. Nothing reads those functions there;
  it is a few milliseconds of compile time, and it is what sharing one module instance buys.
- `largest_file_bytes` (65 568) is asserted as an upper bound on every golden file in
  `dequantize_test.zig`'s comptime block, so growing `f32.bin` requires editing that constant; the
  assert names the dependency.
