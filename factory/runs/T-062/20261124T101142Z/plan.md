PLAN
## T-062: Fix the evaluator nits of recent tasks

Every nit of the eight tasks still holds at this base; all eight groups are fixed. The
measurements below come from a scratch copy of this tree at `$TMPDIR/work` (base copy at
`$TMPDIR/base`), where every diff in the appendices is applied, `zig build test` exits 0 and
`fitness/run.sh` passes every gate.

## 1. Goal

Make the eight evaluator nits unfalsifiable in the tests that shipped with their tasks: pin the
RMSNorm epsilon against the generated record, pin the SwiGLU worst-ulp index, correct the matvec
comment's claim about guard order, correct the two false sentences the golden generator prints,
pin the conv1d paragraph's own numbers, delete the two asserts that can never fire, and make the
GGUF fuzz section's comparison helpers and corpus entry do what their comments say.

## 2. Assumptions

- The task text's line numbers are stale; each target was found by its text. The nit's file
  `tests/golden/ops_test.zig` still exists, but the RMSNorm epsilon constant now lives in
  `tests/golden/rms_norm_test.zig` (T-065's per-op split), and `ops_readme` is embedded only by
  `ops_test.zig`, `conv1d_test.zig` and `router_test.zig`. So the epsilon pin needs its own
  `@embedFile("ops/README.md")` in `rms_norm_test.zig`, copied from `conv1d_test.zig`.
- The README of `tests/golden/ops/` is the generator's stdout and `tests/golden/gen/run.sh` writes
  it: the two text nits are fixed in the generator (`run.sh`, `ops.c`), and the README is
  regenerated, never hand-edited.
- Every golden `.bin` stays byte-identical. Measured: `md5sum -c` over the 19 files
  `tests/golden/ops/*.bin tests/golden/quant/*.bin` prints 19 `OK` after a full regeneration with
  the two generator edits applied.
- Zig 0.17's `std.testing.expectEqualSlices` answers `error.TestExpectedEqual`, not
  `error.TestExpectedEqualSlices` (measured: the task's suggested line fails with
  `expected error.TestExpectedEqualSlices, found error.TestExpectedEqual`). Both helper pins use
  `error.TestExpectedEqual`.
- `tests/golden/gen/run.sh` needs the Strata checkout at
  `/home/erik/Documents/gits/Strata` to regenerate; it is present, and the run took under a minute
  in the scratch copy.

## 3. Files

| file | change | diff lines (Appendix) |
|---|---|---|
| `tests/golden/rms_norm_test.zig` | `+33 -1` embed the README, add `recorded_epsilon`, add the epsilon pin test | 56 (Appendix A) |
| `tests/golden/swiglu_test.zig` | `+4 -0` pin `report.worst_index` | 13 (Appendix B) |
| `src/ops/matvec.zig` | `+4 -2` correct the guard-order comment | 15 (Appendix C) |
| `tests/golden/gen/run.sh` | `+11 -6` rewrite the SIMD-width paragraph | 26 (Appendix D) |
| `tests/golden/ops_test.zig` | `+4 -0` four README needles | 13 (Appendix E) |
| `tests/golden/gen/ops.c` | `+1 -1` the `n_rot` call-site citation `:823` to `:824` | 11 (Appendix F) |
| `tests/golden/mrope_test.zig` | `+15 -0` the three-case drain | 24 (Appendix G) |
| `tests/golden/router_test.zig` | `+0 -2` delete the two asserts that cannot fire | 18 (Appendix H) |
| `tests/golden/conv1d_test.zig` | `+18 -4` the paragraph's own numbers as needles | 31 (Appendix I) |
| `src/gguf/fuzz.zig` | `+46 -9` counted byte comparison, helper pins, corpus alignment word, corpus length asserts | 106 (Appendix J) |
| `tests/golden/ops/README.md` | `+12 -7` regenerated stdout of the two generator edits, never hand-edited | 35 (Appendix K) |

No other file changes. `build.zig` and `build.zig.zon` are untouched: no new file, no new module.

## 4. Design

### 4.1 The epsilon's independent source (T-056)

`tests/golden/rms_norm_test.zig` gains, next to its other imports:

```zig
const ops_readme: []const u8 = @embedFile("ops/README.md"); // the record of the run that wrote it
```

and one test helper plus one test, with the exact signature

```zig
fn recorded_epsilon() !f32
```

The helper is marked `/// Test helper:` so the mutation tool leaves its body alone (it is a helper,
not product code). Its asserts, all four of which can fire:

1. `assert(std.mem.count(u8, ops_readme, open) == 1);` - fires if the generator prints the `Epsilon:
   `` ` `` key twice or drops it (`open` is the literal `"Epsilon: `" `` ` `` prefix).
2. `assert(found != null);` - the precondition of the two dereferences below; fires when the record
   states no epsilon at all.
3. `assert(std.mem.indexOf(u8, ops_readme[0 .. found.?], heading) != null);` - fires when the value
   moves out of the `## Model metadata and inputs` section, which is the section the record lists
   what the run read out of the shard.
4. `assert(close != null);` - fires when the spelled value is not closed by its own backquote.

The test compares bits, not values, so a different f32 with the same shortest decimal spelling is
refused:

```zig
    const recorded: f32 = try recorded_epsilon();
    try std.testing.expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)));
```

No `usize` appears in the helper: `std.mem.indexOf` and `indexOfScalar` results are taken with
inferred types, because the tree measures `usize_count 0` and the `explicit-int-sizes` gate is
`no_increase`.

The comment above `rms_norm_epsilon` is extended to say that the test below reads the recorded value
back, "because nothing else in this file can say whether the constant moved". Measured insensitivity
of the golden: with the constant changed to `1.0e-4` (100x the recorded value) `zig build test`
fails on exactly one test, `8/9 tests passed (1 failed)` in that step - the bit-for-bit output
comparison passes, so the output really is insensitive, and the new test is what fails.

### 4.2 The worst-ulp index (T-057)

In `tests/golden/swiglu_test.zig`, inside
`test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound"`, the new
pin sits beside the two existing ones:

```zig
        try std.testing.expectEqual(@as(u32, 585), report.worst_index);
```

`worst_ulp_difference` keeps its `if (apart > report.worst_ulp)`; the pin is what makes that `>`
checkable, and the comment says so: `>=` reports the last of the elements tied at 3 ulps rather than
the first, which is not the element the two existing comments name.

### 4.3 The matvec comment (T-058)

`src/ops/matvec.zig`: the comment's "No other input in the suite hands `matvec` an `x` longer than
one row" becomes "No other input in the suite reaches that comparison with an `x` longer than one
row - the 7-element `x` of the zero-element row case below is answered `NotWholeRows` by the
`row_elements == 0` guard, which runs before the length comparison - so this test's crash is what
kills the weakening." Comment only: no line of code moves, and `row_elements == 0` is the guard the
file's own `error.NotWholeRows` return produces before the length comparison.

### 4.4 The two false sentences the generator prints (T-063, T-059)

`tests/golden/gen/run.sh`'s SwiGLU paragraph states which overloads the pinned target compiles, with
the reference's line numbers, and says which pair is another polynomial. The paragraph is one C
string literal spanning lines; Appendix D is the whole change. It states, verbatim in the printed
README: the `__m128` `ggml_v_expf` at `ggml-cpu/vec.h:1278-1306` and the `__m128` `ggml_v_silu` at
`:1309-1316`; `MADD128`/`NMADD128` expanding to `_mm_add_ps(_mm_mul_ps(x, y), z)` and
`_mm_sub_ps(z, _mm_mul_ps(x, y))` at `:1270-1271` rather than the fused pair of the `__FMA__` branch
at `:1267-1268`; the `__m256` pair at `:1215-1252` and `:1255-1262` being "the same eight hex
coefficients in the same order, fused"; and the `__m512` pair at `:1172` and `:1200` being
"another polynomial: `_mm512_scalef_ps` (:1190)". Every one of those line numbers is the number
`grep -n` prints in the pinned reference checkout
(`c77572806996349b49995e4f98d41b5294d36a21`), not a remembered one.

`tests/golden/gen/ops.c`'s `n_rot` line changes its citation from `src/models/qwen4exp.cpp:823` to
`src/models/qwen4exp.cpp:824`: line 824 of that file is
`n_rot, n_head, n_min, n_ctx, n_ctx_orig, freq_base, freq_scale,` - the line that passes `n_rot` -
while 823 passes the three `mrope_section_*` arguments. The other citations of that section were
re-read the same way and are correct (`ggml.c:4336`, `qwen4exp.cpp:822-825` for the call,
`llama-model.cpp:1380`), so they stay.

`tests/golden/ops_test.zig`'s existing README needle list gains four needles, each on one printed
line of the regenerated README, so the new sentences' numbers are read by a test:
`"src/models/qwen4exp.cpp:824)"`, `"ggml_v_expf` (ggml-cpu/vec.h:1278-1306)"`,
`"_mm_sub_ps(z, _mm_mul_ps(x, y))"`, and `"another polynomial: `_mm512_scalef_ps` (:1190)"`.

### 4.5 The case limit from the accepted side (T-059)

`tests/golden/sample.zig` bounds the walk with `if (self.walked == op_case_count_max) return
error.OpCaseCountTooLarge;` (`op_case_count: u32 = 2`, `op_case_count_max: u32 = op_case_count + 1`,
so 3). `tests/golden/mrope_test.zig`'s
`test "a case after the last one is refused, not walked"` currently feeds 2 cases (must drain) and 4
cases (must refuse); nothing lands on 3. The test gains a third input built from the file plus a copy
of its own first case:

```zig
    var three: [mrope_bin.len + cases[0].last_byte]u8 = undefined;
```

213 152 + 196 688 = 409 840 bytes, pinned by `assert(three.len == 409_840);` against a measured
literal. It must drain: `handed`, `at_limit.walked` and `sample.op_case_count_max` all equal 3, and
`at_limit.rest.len == 0` (the file is covered, so no tail is left to refuse). Together with the
existing inputs this pins the guard at each junction: `walked == op_case_count_max - 1` refuses the
three-case file and fails `handed == 3`; `walked >= op_case_count_max` refuses it too;
`walked == op_case_count_max + 1` walks the four-case file and fails the existing
`expectError(error.OpCaseCountTooLarge, drain(&doubled, sample.op_id_mrope))`.

### 4.6 The conv1d paragraph's own numbers (T-065)

`tests/golden/conv1d_test.zig`'s README test keeps its `needles` list and gains a second list,
`numbers`, of six needles taken verbatim from the regenerated README, and the two lists are walked by
one `inline for (.{ needles, numbers }) |list|` over the same body. The second list is a separate
array because `zig fmt` aligns the entries of one list into columns and a single list pushes the
padding past the 100-column line gate. The needles:

```zig
        "section holds the 512 values of the window ggml read",
        "the second the 512 kernel values of",
        "the third the 128 values ggml wrote",
        "four columns of `128` channels,",
        "the state's `3` columns",
        "| conv1d.bin | ssm_conv | `128` | `4` | `512` | `512` | `f32` |",
```

Each appears exactly once in the regenerated README except the table row, which appears twice (both
cases). The first three are the arguments of the same `printf` whose tuple the existing needle pins,
so the plant of the nit - that `printf`'s fifth argument becoming `conv_head_channels` - now answers
`the README does not name ...` and a failed test.

### 4.7 The fuzz section's helpers, counters and corpus entry (T-061)

Four changes in `src/gguf/fuzz.zig`, all in the test-harness file of the `gguf` area:

1. `compare_data`'s byte loop becomes one counted call per byte, so the counter and the comparison
   cannot be pulled apart and the `Counts` doc comment's "Every counter moves inside the same call as
   the comparison it belongs to" becomes true for `data_bytes`:
   `try compare_u64(&counts.data_bytes, data_byte(item.offsets[index] +% at), byte);`
2. The two comparison helpers are pinned at one call site each, at the top of
   `test "fuzz the GGUF writer through the parser"`, before `run_sweep()`, into a local counter named
   `pinned` so no `expect_counted` below reads them:
   `try std.testing.expectError(error.TestExpectedEqual, compare_u64(&pinned, 1, 2));` and the same
   error name for `compare_bytes(&pinned, "a", "b")`. A helper neutered to
   `expectEqual(expected, expected)` stops raising, and the `expectError` fails.
3. The corpus entry's alignment word becomes the container-scope constant

   ```zig
   const corpus_alignment_word: u64 = 17; // the word `draw_shape` reads, not the alignment
   ```

   `draw_shape` takes its declared arm only when the word's bit 0 is set, and takes the shift from
   `(@as(u64, alignment_shift_max) + 1)` of the rest of the same word; `alignment_shift_max` is
   `std.math.log2_int(u64, gguf_file.alignment_max)` = 12 because `src/gguf/file.zig:60` is
   `pub const alignment_max: u32 = 4_096;`, so `(17 >> 1) % 13 == 8` and the entry declares
   `1 << 8` = 256. `ShapeEntry.alignment`'s field comment is restated to say the field holds the
   *word*, and the entry's doc comment's "and an alignment entry" is now true. Three asserts pin it:
   `assert(corpus_alignment_word & 1 == 1);`,
   `assert((corpus_alignment_word >> 1) % (@as(u64, alignment_shift_max) + 1) == 8);`,
   and in the test body `try std.testing.expectEqual(@as(u64, 1 << 8), corpus_shape.alignment);`
   after `draw_shape(&raw, &corpus_shape)` reads the corpus payload back into a `Shape`; then
   `try expect_shape(&corpus_shape, false);` writes and re-parses that file in full.
4. `prepare`'s `for (0..array_count_max) |element| assert(item.lengths[index][element] <=
   string_bytes_max);` loop is deleted: it runs before this entry's lengths are written, so it judges
   the previous entry's lengths and never the last entry's. The claim it documents is carried by
   `element_length`'s `@min`, whose doc comment already says so. What the corpus's own lengths do is
   pinned instead, inside the corpus's existing `comptime` block, by reading the words back out of
   `shape_corpus.bytes` (an entry's length is its third word, after the three header words) and
   asserting each `<= string_bytes_max`. That reads the bytes rather than repeating the formula that
   wrote them, so it fires for a hand-written corpus entry with an over-long string.

## 5. Template

- `tests/golden/conv1d_test.zig` for the embedding and the needle loop: its
  `const ops_readme: []const u8 = @embedFile("ops/README.md");` and its
  `test "the README names the sources and every parameter the case is built from"` are the shape
  `rms_norm_test.zig`'s embed and `conv1d_test.zig`'s second needle list copy.
- `tests/golden/ops_test.zig:530`,
  `test "the README names the tensors, the metadata and the ggml build the run recorded"`, for the
  four new needles: same list, same `std.mem.indexOf` body, one trailing comment per entry.
- `src/gguf/fuzz.zig`'s own `expect_counted` and `compare_u64` for the helper pins and the counted
  byte loop: the helper pin calls the helpers the section already routes everything through.
- `tests/golden/mrope_test.zig`'s existing `drain(&doubled, sample.op_id_mrope)` case in the same
  test for the three-case input's construction (`@memcpy` of the file, then of a slice of it).

## 6. Steps

Apply the generator edits first, regenerate, and only then edit the Zig files: the Zig needles read
the regenerated README, and `zig build test` regenerates it and fails if the committed file is not
the one the run wrote.

1. Apply Appendix F (`tests/golden/gen/ops.c`) and Appendix D (`tests/golden/gen/run.sh`).
   Check: `grep -n "qwen4exp.cpp:824" tests/golden/gen/ops.c` prints
   `466:        " (src/llama-model.cpp:1380, passed at src/models/qwen4exp.cpp:824)\n");`
2. Run the generator: `bash tests/golden/gen/run.sh`. It prints its own progress and writes
   `tests/golden/ops/README.md`. Check: `diff -u <(git show HEAD:tests/golden/ops/README.md)
   tests/golden/ops/README.md` equals Appendix K, `+12 -7`.
3. Check the goldens did not move: `git status --porcelain 'tests/golden/ops/*.bin'
   'tests/golden/quant/*.bin'` prints nothing. Measured in the scratch copy by hashing the 19 files
   before and after the regeneration: `md5sum -c` printed 19 `OK`.
4. Apply Appendix A (`rms_norm_test.zig`) and Appendix B (`swiglu_test.zig`).
   Check: `zig build test` exits 0; the failing-plant check of Appendix A's test is §4.1's measurement,
   not a step to run.
5. Apply Appendix C (`src/ops/matvec.zig`, comment only). Check: `git diff --stat src/ops/matvec.zig`
   reports 4 insertions and 2 deletions.
6. Apply Appendix G (`mrope_test.zig`) and Appendix H (`router_test.zig`).
   Check: `grep -c "is_kept" tests/golden/router_test.zig` prints 3 - the definition and the two real
   uses at 321 and 389 - so the helper is not left unread.
7. Apply Appendix I (`conv1d_test.zig`) and Appendix E (`ops_test.zig`).
   Check: `awk 'length > 98 {print FILENAME":"FNR}' tests/golden/conv1d_test.zig
   tests/golden/ops_test.zig` prints only lines already at or under 100 columns.
8. Apply Appendix J (`src/gguf/fuzz.zig`). Check: `grep -c "counts.data_bytes += 1" src/gguf/fuzz.zig`
   prints 0 and `grep -n "corpus_alignment_word" src/gguf/fuzz.zig` prints 4 lines.
9. `zig fmt src tests/golden` then `zig fmt --check src tests/golden` prints nothing, and
   `zig build test` exits 0 (measured: `exit=0`; one test binary writes CLI usage to stderr and still
   exits 0, so read the exit code).
10. `fitness/run.sh . "$TMPDIR/fit"` passes every gate. Measured values are in §8.
    Not run here: the mutation pass (`fitness/run.sh` reported
    `mutation_score -`, `mutation_ok -` in the scratch copy, which is not a git worktree). §7 names
    the input that kills each weakening instead.

## 7. Tests

Nine of the ten files' changes are tests; each is named here with what it pins and the input that
kills the weakening it exists for.

1. `the epsilon handed to the op is the one the generated record states` (new,
   `rms_norm_test.zig`) - `@bitCast` of `rms_norm_epsilon` equals `@bitCast` of `parseFloat` of the
   README's single ``Epsilon: `...` `` value. Kills the constant plant: measured, `1.0e-4` fails this
   test alone (the golden's output tests pass, so the output really is blind to the parameter). Kills
   too a generator edit that moves the recorded value out of the `## Model metadata and inputs`
   section or duplicates the key (asserts 1 and 3 of `recorded_epsilon`).
2. `the SwiGLU op reproduces the output of its golden case within the pinned ulp bound` (extended,
   `swiglu_test.zig`) - `report.worst_index == 585` beside the existing `worst_ulp == 3` and
   `differing_elements == 12`. Kills `if (apart > report.worst_ulp)` becoming `>=` (which reports a
   later tie, not 585) and any write to `worst_index` that is not the element the report names.
3. `a case after the last one is refused, not walked` (extended, `mrope_test.zig`) - the 409 840-byte
   three-case file drains with `handed == 3`, `walked == 3` and `rest.len == 0`, while the existing
   2-case file drains and the existing 4-case doubled file answers `error.OpCaseCountTooLarge`. One
   input per side of `op_case_count_max == 3`, and the fixture's byte length is pinned against the
   measured literal 409 840, not against the sum of the constants that define it.
4. `the README names the sources and every parameter the case is built from` (extended,
   `conv1d_test.zig`) - the six needles of §4.6 appear verbatim in the embedded README. Kills the
   nit's plant (the `printf`'s fifth argument switched to `conv_head_channels`, which prints "the
   first section holds the 128 values") and the `channels`/`columns`/state-columns/table-row numbers
   of the same paragraph.
5. `the README names the tensors, the metadata and the ggml build the run recorded` (extended,
   `ops_test.zig`) - the four needles of §4.4. Kills reverting the `:824` citation and kills a
   regenerated README whose SIMD paragraph no longer states the overload ranges, the non-FMA macro
   expansion, or which pair is another polynomial.
6. the two helper pins at the top of `fuzz the GGUF writer through the parser` (`src/gguf/fuzz.zig`) -
   `compare_u64(&pinned, 1, 2)` and `compare_bytes(&pinned, "a", "b")` both raise
   `error.TestExpectedEqual`. Kills neutering either helper to `expectEqual(expected, expected)`,
   which is what silently takes every numeric and byte round-trip of the 1 642-line file down.
7. the corpus shape pins in the same test (`src/gguf/fuzz.zig`) - `corpus_shape.alignment == 1 << 8`
   after `draw_shape` reads the corpus payload, and `expect_shape(&corpus_shape, false)` writes and
   re-parses that file. Kills an even alignment word (which declares no alignment entry, leaving
   `alignment_keys`, `alignment_values` and `declared_alignments` pinned by the sweep alone) and kills
   a word whose shift leaves the drawable range.
8. the corpus `comptime` block (`src/gguf/fuzz.zig`) - `corpus_alignment_word & 1 == 1`, its shift
   landing on 8, and each entry's length word read back out of `shape_corpus.bytes` being
   `<= string_bytes_max`. The third is the replacement for `prepare`'s deleted loop and fires for a
   corpus entry whose declared string length is over the bound `prepare` writes into.
9. `every kept id is an expert, kept once, and the id bytes are the table's ids` (shortened,
   `router_test.zig`) - the range pins (`id >= 0`, `id < expert_count`) and the pairwise-distinctness
   loop carry this test; the deleted `is_kept` assert could never fire because `id` is an element of
   the array `is_kept` scans, and the deleted first-versus-last distinctness assert was entailed by
   the pairwise loop above it. No new test: this is a deletion, and `is_kept` keeps its two real uses.
10. `src/ops/matvec.zig`'s comment (no test) - the existing length-mismatch test is unchanged; its
    comment now names which guard answers the 7-element `x` of the zero-element row case first.

## 8. Fitness risks

- `assertion-density` (gate `>= 2`): the change adds 3 asserts (4 in `recorded_epsilon`, 1 in the
  mrope fixture, 3 in the corpus block, minus the 2 deleted in `router_test.zig`, minus the 5-statement
  loop deleted in `prepare`'s `assert`) and 1 function (`recorded_epsilon`), so the ratio rises
  rather than falls. Measured: 2.0104166666666665 to 2.0155440414507773. No restatement was written
  to reach it.
- `no-vacuous-asserts` (gate, `no_increase` off 0): every new assert is listed in §4 with the edit
  that makes it fire. The two asserts the T-064 nit calls unfireable are deleted, which is the
  direction that gate likes. Measured `vacuous_asserts 0` before and after.
- `line-length` (gate `<= 100`): the README needles are the risk, because `zig fmt` aligns a needle
  list into columns and one long needle pads every entry in its group; that is why §4.6 uses a second
  list. Measured `line_length_max 100`, unchanged.
- `explicit-int-sizes` (`usize_count`, `no_increase` off 0): writing `const at: usize = ...` in the
  helper or the corpus loop takes this to 4 and prints a `warn`. Measured 0 with the inferred types
  the appendices paste.
- `tests-never-shrink` and `fuzz-tests-never-shrink`: one new `test` declaration, so 333 to 334;
  `fuzz_tests` stays 6.
- `function-length`: the only new function is 13 lines; `fn_lines_max` stays 56.
- The golden `.bin` files are unchanged, so no `golden-byte` mutant changes meaning; the regenerated
  README is the only golden *text* that moves, and it moves exactly as Appendix K.
- `tests/golden/ops/README.md` is printed by the C generator, so its numbers are only pinned by
  needles: the four of §4.4 and the six of §4.6 are the ones the two text nits showed missing.
- `fuzz_edges` tracks Zig's own edge count and moves by noise (844 measured on the base, 882 on the
  final scratch tree); it is a `track` metric and is left out of the prediction block.
- Not run in the scratch copy: the mutation pass (see §6 step 10).

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 56, "line_length_max": 100, "assert_density": 2.0155440414507773, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "tests": 334, "usize_count": 0, "allocation_sites": 3, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "inspect_real_ok": 1, "todo_count": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "fuzz_ok": 1, "loc": 17666, "files": 44, "functions": 248, "density_functions": 193, "asserts": 397}
```

## 9. Out of scope

- No `.bin` byte may change. Do not commit a regenerated `tests/golden/ops/*.bin` or
  `tests/golden/quant/*.bin` whose hash moved; if one moves, the generator edit is wrong.
- Do not edit `tests/golden/ops/README.md` by hand; regenerate it with `tests/golden/gen/run.sh`.
- Do not touch `tests/golden/gen/run.sh`'s `-mno-avx ... -ffp-contract=off` baseline flags or its
  macro guard: the T-057 `-mcpu=baseline` nit moved to T-063 and is already merged.
- Do not add a `test` declaration to anchor the new helper: `recorded_epsilon` is called by its own
  test. Do not add an `expect_counted` entry or a new counter in `src/gguf/fuzz.zig`.
- Do not delete `is_kept`, `element_length`, `expect_counted`, or the corpus entry's tensors and
  entries: only the four items §4 lists are deleted.
- No new file, no `build.zig` change, no new area, no change to `src/` beyond the `src/ops/matvec.zig`
  comment and the four edits of §4.7 in `src/gguf/fuzz.zig`.
- No whole-tree mutation run; that is the harness's pass, not a step here.
- Do not fix citations other than the one nit names: `ggml.c:4336`, `qwen4exp.cpp:822-825`,
  `qwen4exp.cpp:920`, `qwen4exp.cpp:911` and `llama-model.cpp:1380` were re-read and are correct.

## Appendix A: `tests/golden/rms_norm_test.zig` (exactly 56 lines, the measured diff)

```diff
--- ../base/tests/golden/rms_norm_test.zig	2026-11-24 11:11:47.627037900 +0100
+++ tests/golden/rms_norm_test.zig	2026-11-24 11:51:11.215151629 +0100
@@ -6,10 +6,13 @@
 //! file embeds the bytes, so nothing here opens a file or reads the model.
 
 const std = @import("std");
+const assert = std.debug.assert;
 const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
 const compare = @import("compare.zig"); // the case tables and the shared comparison helpers
 const rms_norm = @import("ops").rms_norm; // `build.zig` points this at `src/ops.zig`
 
+const ops_readme: []const u8 = @embedFile("ops/README.md"); // the record of the run that wrote it
+
 const files = compare.files; // this golden is the first file of the table
 const rms_norm_cases = compare.rms_norm_cases;
 const f32_values = compare.f32_values; // the helpers an op test file besides this one needs
@@ -19,9 +22,38 @@
 // The epsilon the RMSNorm golden was computed with: `README.md` records it as the f32 the model's
 // metadata holds under `qwen4exp.attention.layer_norm_rms_epsilon`, written 9.99999997e-07, which
 // is the f32 0x3586_37bd. An op case's header carries no epsilon of its own, so the op is handed
-// the value `ops.c` handed ggml, and the golden's output is what that value produced.
+// the value `ops.c` handed ggml, and the golden's output is what that value produced. The test
+// below reads that recorded value back out of the README and compares bits, because nothing else
+// in this file can say whether the constant moved.
 const rms_norm_epsilon: f32 = 9.99999997e-07;
 
+/// Test helper: the epsilon the generated record states for this case, as the f32 its decimal
+/// spelling parses to. The record is `ops/README.md`, the stdout of the run that wrote
+/// `ops/rms_norm.bin`; its one `Epsilon: ` line is under `## Model metadata and inputs`, the
+/// section that lists what the run read out of the shard, and it holds the `%.9g` the generator
+/// printed for the f32 the model's metadata carries.
+fn recorded_epsilon() !f32 {
+    const open: []const u8 = "Epsilon: `";
+    const heading: []const u8 = "## Model metadata and inputs";
+    assert(std.mem.count(u8, ops_readme, open) == 1); // one epsilon in the whole record
+    const found = std.mem.indexOf(u8, ops_readme, open); // the one line, or null
+    assert(found != null); // precondition: the record states an epsilon at all
+    assert(std.mem.indexOf(u8, ops_readme[0..found.?], heading) != null); // stated in that section
+    const value: []const u8 = ops_readme[found.? + open.len ..];
+    const close = std.mem.indexOfScalar(u8, value, '`');
+    assert(close != null); // the spelled value is closed by its own backquote
+    return try std.fmt.parseFloat(f32, value[0..close.?]);
+}
+
+test "the epsilon handed to the op is the one the generated record states" {
+    // The golden's output is insensitive to this parameter for this row - `epsilon / mean` is
+    // around 3e-12 against values around a thousand, four variants of it measured in the plan - so
+    // no comparison of the op's output with the output section can fail for a changed epsilon.
+    // Bits, not values, so that a different f32 with the same shortest spelling is refused.
+    const recorded: f32 = try recorded_epsilon();
+    try std.testing.expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)));
+}
+
 test "the RMSNorm op reproduces the output of its golden case bit for bit" {
     // `rms_norm.bin`, the first of the three: its one case names f32, so `Cases.init` refuses the
     // file unless every case is f32, and its element count is inside the limit that makes the three
```

## Appendix B: `tests/golden/swiglu_test.zig` (exactly 13 lines, the measured diff)

```diff
--- ../base/tests/golden/swiglu_test.zig	2026-11-24 11:11:47.627037900 +0100
+++ tests/golden/swiglu_test.zig	2026-11-24 11:33:07.958446874 +0100
@@ -150,6 +150,10 @@
         assert(within_ulp_bound(report.worst_ulp));
         try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
         try std.testing.expectEqual(@as(u32, 12), report.differing_elements);
+        // The element the two comments above name, and the one the failure print of
+        // `worst_ulp_difference` reports: `>` rather than `>=` in its `if` is what picks the first
+        // of the elements that tie at 3 ulps, and `>=` answers 640-style later ties instead.
+        try std.testing.expectEqual(@as(u32, 585), report.worst_index);
         const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
             one.output_bytes;
         position += consumed;
```

## Appendix C: `src/ops/matvec.zig` (exactly 15 lines, the measured diff)

```diff
--- ../base/src/ops/matvec.zig	2026-11-24 11:11:47.622037342 +0100
+++ src/ops/matvec.zig	2026-11-24 11:33:07.958513752 +0100
@@ -253,8 +253,10 @@
     // One row is eight elements, so seven and nine sit on either side of the comparison. Weaken
     // it to `<` and the long vector is no longer refused: it reaches `for (one_row, x)` with
     // lengths 8 and 9 and dies with `panic: for loop over objects with non-equal lengths`, so no
-    // value is produced for the untouched buffer to report. No other input in the suite hands
-    // `matvec` an `x` longer than one row, so this test's crash is what kills the weakening.
+    // value is produced for the untouched buffer to report. No other input in the suite reaches
+    // that comparison with an `x` longer than one row - the 7-element `x` of the zero-element row
+    // case below is answered `NotWholeRows` by the `row_elements == 0` guard, which runs before
+    // the length comparison - so this test's crash is what kills the weakening.
     const short: [7]f32 = @splat(1.0);
     const long: [9]f32 = @splat(1.0);
     try std.testing.expectError(
```

## Appendix D: `tests/golden/gen/run.sh` (exactly 26 lines, the measured diff)

```diff
--- ../base/tests/golden/gen/run.sh	2026-11-24 11:11:47.623926448 +0100
+++ tests/golden/gen/run.sh	2026-11-24 11:29:50.739729449 +0100
@@ -135,12 +135,17 @@
 -mno-avx512f -mno-fma -mno-sse3`, requires `__SSE2__` - the SIMD macro every x86-64 target
 defines - and refuses to write anything when the compiler also defines a wider SIMD macro that
 ggml branches on. So `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp` takes its `__SSE2__` branch, and
-all 640 words of `swiglu.bin` come from the `__m128` `ggml_v_expf` and `ggml_v_silu` of
-`ggml-cpu/vec.h`. Had `__AVX512F__` and `__AVX512DQ__` been defined it would take the `__m512`
-pair of those overloads, and with `__AVX2__` and `__FMA__` defined the `__m256` pair; each pair is a
-different polynomial, so the words depend on the target the compiler was given. `GGML_SIMD` of
-`ggml-cpu/simd-mappings.h` is defined only in its x86-64 `__AVX512F__`, `__AVX__` and `__SSE3__`
-branches, none of which is defined here, so it is off.
+all 640 words of `swiglu.bin` come from the `__m128` `ggml_v_expf` (ggml-cpu/vec.h:1278-1306) and
+the `__m128` `ggml_v_silu` (:1309-1316) that calls it - the overload `vec.h` compiles when
+`__SSE2__` is the widest SIMD macro it defines, and there `MADD128` and `NMADD128` expand to
+`_mm_add_ps(_mm_mul_ps(x, y), z)` and `_mm_sub_ps(z, _mm_mul_ps(x, y))` (:1270-1271) rather than
+to the fused pair of the `__FMA__` branch (:1267-1268). Define `__AVX2__` and `__FMA__` and the
+`__m256` pair is compiled instead (:1215-1252 and :1255-1262): the same eight hex coefficients in
+the same order, fused. Define `__AVX512F__` and `__AVX512DQ__` and the `__m512` pair is (:1172 and
+:1200), and that one is another polynomial: `_mm512_scalef_ps` (:1190) where the `__m128` one
+scales by `k`, `s1` and `s2`. `GGML_SIMD` of `ggml-cpu/simd-mappings.h` is defined only in its
+x86-64 `__AVX512F__`, `__AVX__` and `__SSE3__` branches, none of which is defined here, so it is
+off.
 
 The one value not made by ggml is the second output array of a matvec case: each of its rows is
 dequantized with ggml's `ggml_get_type_traits(type)->to_float` and then dotted with the input
```

## Appendix E: `tests/golden/ops_test.zig` (exactly 13 lines, the measured diff)

```diff
--- ../base/tests/golden/ops_test.zig	2026-11-24 11:11:47.624701251 +0100
+++ tests/golden/ops_test.zig	2026-11-24 11:50:01.487590273 +0100
@@ -549,6 +549,10 @@
         "GGML_ROPE_TYPE_IMROPE", // the rope type this architecture is given
         "ggml_rope_multi", // the op whose node made the rope bytes
         "qwen4exp.cpp:822", // the model's own call of that op
+        "src/models/qwen4exp.cpp:824)", // the line that passes `n_rot` to it
+        "ggml_v_expf` (ggml-cpu/vec.h:1278-1306)", // the overload that made these words
+        "_mm_sub_ps(z, _mm_mul_ps(x, y))", // how its MADD128/NMADD128 expand with no `__FMA__`
+        "another polynomial: `_mm512_scalef_ps` (:1190)", // the pair that is not the same one
         "mrope.bin", // the rope file the run wrote
         "conv1d.bin", // the conv file the run wrote
         "qwen4exp.ssm.conv_kernel", // the width the conv cases declare
```

## Appendix F: `tests/golden/gen/ops.c` (exactly 11 lines, the measured diff)

```diff
--- ../base/tests/golden/gen/ops.c	2026-11-24 11:11:47.623926448 +0100
+++ tests/golden/gen/ops.c	2026-11-24 11:29:50.739961022 +0100
@@ -463,7 +463,7 @@
            "the two\n`ggml_rope_multi` calls of the model's own graph builder. The nine parameters "
            "of that call, in\nits order, as this run read them:\n\n", architecture);
     printf("n_rot: `%" PRIu32 "`, `%s.rope.dimension_count` (src/llama-model.cpp:1380, passed at "
-           "src/models/qwen4exp.cpp:823)\n", rope->n_rot, architecture);
+           "src/models/qwen4exp.cpp:824)\n", rope->n_rot, architecture);
     printf("sections: `%" PRId32 ", %" PRId32 ", %" PRId32 ", %" PRId32 "`, "
            "`%s.rope.dimension_sections` (src/models/qwen4exp.cpp:31)\n", rope->sections[0],
            rope->sections[1], rope->sections[2], rope->sections[3], architecture);
```

## Appendix G: `tests/golden/mrope_test.zig` (exactly 24 lines, the measured diff)

```diff
--- ../base/tests/golden/mrope_test.zig	2026-11-24 11:11:47.623926448 +0100
+++ tests/golden/mrope_test.zig	2026-11-24 11:34:11.812439857 +0100
@@ -518,6 +518,21 @@
     // On the other side of that limit: the file as it is drains, twice in a row.
     try drain(mrope_bin, sample.op_id_mrope);
     try drain(mrope_bin, sample.op_id_mrope);
+    // The limit itself, from the accepted side: three cases, exactly `op_case_count_max`, and the
+    // walk hands out all three. The file plus a copy of its first case, 213 152 + 196 688 bytes.
+    // A guard of `walked == op_case_count_max - 1` refuses this input on its third case, which is
+    // what the two lines below say, and one of `walked == op_case_count_max + 1` walks the four
+    // cases above instead.
+    var three: [mrope_bin.len + cases[0].last_byte]u8 = undefined;
+    @memcpy(three[0..mrope_bin.len], mrope_bin);
+    @memcpy(three[mrope_bin.len..], mrope_bin[0..cases[0].last_byte]);
+    assert(three.len == 409_840); // 213 152 + 196 688: both cases of the file, then the first again
+    var at_limit = try sample.OpCases.init(&three, sample.op_id_mrope);
+    var handed: u32 = 0;
+    while (try at_limit.next()) |_| handed += 1;
+    try std.testing.expectEqual(@as(u32, sample.op_case_count_max), handed);
+    try std.testing.expectEqual(@as(u32, sample.op_case_count_max), at_limit.walked);
+    try std.testing.expectEqual(@as(u64, 0), at_limit.rest.len); // covered: no tail left to refuse
 }
 
 test "the mRoPE case sections are pinned by their checksums" {
```

## Appendix H: `tests/golden/router_test.zig` (exactly 18 lines, the measured diff)

```diff
--- ../base/tests/golden/router_test.zig	2026-11-24 11:11:47.627037900 +0100
+++ tests/golden/router_test.zig	2026-11-24 11:34:22.958164520 +0100
@@ -257,7 +257,6 @@
         for (ids) |id| {
             try std.testing.expect(id >= 0); // an expert number, never a negative index
             try std.testing.expect(id < @as(i32, @intCast(expert_count)));
-            assert(is_kept(ids, id)); // each id of the section is one of the ten
         }
         for (0..experts_used) |first| {
             for (first + 1..experts_used) |second| assert(ids[first] != ids[second]); // kept once
@@ -265,7 +264,6 @@
         for (0..experts_used) |at| {
             try std.testing.expectEqual(record.ids[@intCast(at)], id_at(got.aux, at));
         }
-        assert(id_at(got.aux, 0) != id_at(got.aux, experts_used - 1)); // not ten of one expert
     }
 }
 
```

## Appendix I: `tests/golden/conv1d_test.zig` (exactly 31 lines, the measured diff)

```diff
--- ../base/tests/golden/conv1d_test.zig	2026-11-24 11:11:47.623723859 +0100
+++ tests/golden/conv1d_test.zig	2026-11-24 11:42:57.345071534 +0100
@@ -509,10 +509,24 @@
         // names the whole 4-column window, not one head's column.
         "element_count, aux_count, output_count} = {2, 512, 512, 128}",
     };
-    for (needles) |needle| {
-        if (std.mem.indexOf(u8, readme, needle) == null) {
-            std.debug.print("the README does not name {s}\n", .{needle});
-            return error.TestUnexpectedResult;
+    // The rest of the paragraph's generated numbers: the three section counts the sentence above
+    // goes on to state, the window's channel and column counts from the paragraph before it, the
+    // state's own columns, and the per-case table row both cases are written with. Each is a
+    // separate argument of a generator `printf`, so no tuple of counts ties it to the header.
+    const numbers = [_][]const u8{
+        "section holds the 512 values of the window ggml read",
+        "the second the 512 kernel values of",
+        "the third the 128 values ggml wrote",
+        "four columns of `128` channels,",
+        "the state's `3` columns",
+        "| conv1d.bin | ssm_conv | `128` | `4` | `512` | `512` | `f32` |",
+    };
+    inline for (.{ needles, numbers }) |list| {
+        for (list) |needle| {
+            if (std.mem.indexOf(u8, readme, needle) == null) {
+                std.debug.print("the README does not name {s}\n", .{needle});
+                return error.TestUnexpectedResult;
+            }
         }
     }
 }
```

## Appendix J: `src/gguf/fuzz.zig` (exactly 106 lines, the measured diff)

```diff
--- ../base/src/gguf/fuzz.zig	2026-11-24 11:11:47.622037342 +0100
+++ src/gguf/fuzz.zig	2026-11-24 11:45:08.595866830 +0100
@@ -866,11 +866,6 @@
             // writes for itself, and two shapes' keys of the same length still differ byte by byte.
             assert(item.keys[index][at] >= 'a' and item.keys[index][at] <= 'z');
         }
-        for (0..array_count_max) |element| {
-            // No element of any value this shape writes is longer than the bound
-            // `entry_bytes_widest` prices: that is what keeps the widest entry's price honest.
-            assert(item.lengths[index][element] <= string_bytes_max);
-        }
         if (entry.kind == .string) {
             item.lengths[index][0] = entry.length;
             for (0..entry.length) |at| item.elements[index][0][at] = element_byte(0, at);
@@ -1098,9 +1093,9 @@
         assert(item.offsets[index] + item.sizes[index] <= item.total);
         const bytes: []const u8 = try gguf_file.tensor_data(file, info);
         try compare_u64(&counts.data_lengths, item.sizes[index], bytes.len);
+        // One counted call per byte: the count cannot be pulled away from the comparison.
         for (bytes, 0..) |byte, at| {
-            counts.data_bytes += 1;
-            try std.testing.expectEqual(data_byte(item.offsets[index] +% at), byte);
+            try compare_u64(&counts.data_bytes, data_byte(item.offsets[index] +% at), byte);
         }
     }
 }
@@ -1377,13 +1372,20 @@
     return bytes;
 }
 
+/// The alignment word the corpus entry carries in its third shape word. `draw_shape` reads bit 0 of
+/// that word as whether the file declares `general.alignment` at all, and the shift of the
+/// alignment from the rest of the same word, so an even word draws no alignment entry at all: 17
+/// is odd and `(17 >> 1) % (alignment_shift_max + 1) == 8`, so it draws 1 << 8 = 256. Units: the
+/// word as `draw_shape` reads it, not the alignment it draws.
+const corpus_alignment_word: u64 = 17;
+
 /// Test helper: the shape of the corpus entry: a `ShapeEntry`'s own payload. One entry of every
 /// value kind in turn, six tensors, and an alignment entry, all of it small enough to fit the
 /// buffer: the shape the writer accepts and the parser reads back whole. Units: bytes, words.
 const ShapeEntry = struct {
     entries: u64, // metadata entries, beside the alignment entry this entry always declares
     tensors: u64, // tensor infos
-    alignment: u64, // the `general.alignment` value this entry declares
+    alignment: u64, // the alignment *word* `draw_shape` reads: odd draws an entry, even draws none
     entry: [entries_max]EntryShape = @splat(EntryShape{}),
     tensor: [tensors_max]TensorShape = @splat(TensorShape{}),
 };
@@ -1438,7 +1440,11 @@
 /// Test helper: the corpus entry, one shape: `Smith` takes the payload length from the entry's
 /// first four bytes and hands out what follows, so the entry carries that prefix.
 const shape_corpus: ShapeCorpus = corpus_entry: {
-    var shape: ShapeEntry = .{ .entries = 13, .tensors = 6, .alignment = 256 };
+    var shape: ShapeEntry = .{
+        .entries = 13,
+        .tensors = 6,
+        .alignment = corpus_alignment_word,
+    };
     for (0..shape.entries) |index| {
         const kinds: []const gguf_metadata.ValueType = std.enums.values(gguf_metadata.ValueType);
         shape.entry[index].kind = kinds[index];
@@ -1471,6 +1477,18 @@
     // The replayed entry is 13 entries, which is one of each value kind: every `entry_kinds` slot
     // this test asserts on gets a hit from an input of fixed bytes, before the fuzzer runs at all.
     assert(std.mem.readInt(u64, shape_corpus.bytes[4..12], .little) == value_kind_count);
+    // Its alignment word lands on the arm that declares a `general.alignment` entry, and the shift
+    // it carries is one `draw_shape` may draw: 1 << 8 = 256, inside `gguf_file.alignment_max`.
+    assert(corpus_alignment_word & 1 == 1); // bit 0: an alignment entry, not the default
+    assert((corpus_alignment_word >> 1) % (@as(u64, alignment_shift_max) + 1) == 8); // so 1 << 8
+    // No string length this entry declares is longer than the array `prepare` writes an element
+    // into. The words are read back out of the corpus bytes rather than recomputed from the
+    // formula that wrote them: an entry's length is its third word, after the three header words.
+    for (0..value_kind_count) |entry| {
+        const at = 4 + 8 * (3 + 4 * entry + 2); // prefix, then the header words and this entry's
+        const drawn: u64 = std.mem.readInt(u64, shape_corpus.bytes[at..][0..8], .little);
+        assert(drawn <= string_bytes_max); // the element `prepare` fills has room for it
+    }
 }
 
 /// Test helper: a counter that this test promises one shape kind moved. A zero says either that no
@@ -1485,6 +1503,25 @@
 // Fuzzes the shape of a file: `builder.zig` builds it, `file.zig`'s `parse` has to read every field
 // of it back, and a shape the buffer cannot hold has to come back as `error.BufferFull`.
 test "fuzz the GGUF writer through the parser" {
+    // The two comparison helpers first, pinned at one call site each: every numeric and byte
+    // round-trip of this section goes through them, so a helper that stopped comparing - an
+    // `expectEqual(expected, expected)` - fails here instead of neutering the whole section with
+    // its counters still moving. The counter these two calls move is a local one, so no `expect`
+    // below reads them.
+    var pinned: u64 = 0;
+    try std.testing.expectError(error.TestExpectedEqual, compare_u64(&pinned, 1, 2));
+    // Zig 0.17's `expectEqualSlices` answers the same `TestExpectedEqual` as `expectEqual`.
+    try std.testing.expectError(error.TestExpectedEqual, compare_bytes(&pinned, "a", "b"));
+    // The corpus entry's shape, drawn once here before the fuzzer replays it: its alignment word
+    // is odd, so this is a file that declares `general.alignment`, and the writer has to accept it.
+    // That is what promises the three alignment counters below move on fixed bytes, and not only
+    // on the sweep.
+    var raw: [shape_input_bytes_max]u8 = undefined;
+    @memcpy(&raw, shape_corpus.bytes[4..shape_corpus.len]);
+    var corpus_shape: Shape = .{};
+    draw_shape(&raw, &corpus_shape);
+    try std.testing.expectEqual(@as(u64, 1 << 8), corpus_shape.alignment); // the word 17 draws 256
+    try expect_shape(&corpus_shape, false); // and that file round-trips in full
     // The shape set is walked first, and its counters are the ones asserted below: they promise
     // this test compares each shape kind at all, whatever the fuzzer then reaches. The corpus
     // entry is what reaches each of the thirteen value kinds.
```

## Appendix K: `tests/golden/ops/README.md` (exactly 35 lines, the measured diff)

```diff
--- ../base/tests/golden/ops/README.md	2026-11-24 11:11:47.623926448 +0100
+++ tests/golden/ops/README.md	2026-11-24 11:30:29.820091916 +0100
@@ -16,12 +16,17 @@
 -mno-avx512f -mno-fma -mno-sse3`, requires `__SSE2__` - the SIMD macro every x86-64 target
 defines - and refuses to write anything when the compiler also defines a wider SIMD macro that
 ggml branches on. So `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp` takes its `__SSE2__` branch, and
-all 640 words of `swiglu.bin` come from the `__m128` `ggml_v_expf` and `ggml_v_silu` of
-`ggml-cpu/vec.h`. Had `__AVX512F__` and `__AVX512DQ__` been defined it would take the `__m512`
-pair of those overloads, and with `__AVX2__` and `__FMA__` defined the `__m256` pair; each pair is a
-different polynomial, so the words depend on the target the compiler was given. `GGML_SIMD` of
-`ggml-cpu/simd-mappings.h` is defined only in its x86-64 `__AVX512F__`, `__AVX__` and `__SSE3__`
-branches, none of which is defined here, so it is off.
+all 640 words of `swiglu.bin` come from the `__m128` `ggml_v_expf` (ggml-cpu/vec.h:1278-1306) and
+the `__m128` `ggml_v_silu` (:1309-1316) that calls it - the overload `vec.h` compiles when
+`__SSE2__` is the widest SIMD macro it defines, and there `MADD128` and `NMADD128` expand to
+`_mm_add_ps(_mm_mul_ps(x, y), z)` and `_mm_sub_ps(z, _mm_mul_ps(x, y))` (:1270-1271) rather than
+to the fused pair of the `__FMA__` branch (:1267-1268). Define `__AVX2__` and `__FMA__` and the
+`__m256` pair is compiled instead (:1215-1252 and :1255-1262): the same eight hex coefficients in
+the same order, fused. Define `__AVX512F__` and `__AVX512DQ__` and the `__m512` pair is (:1172 and
+:1200), and that one is another polynomial: `_mm512_scalef_ps` (:1190) where the `__m128` one
+scales by `k`, `s1` and `s2`. `GGML_SIMD` of `ggml-cpu/simd-mappings.h` is defined only in its
+x86-64 `__AVX512F__`, `__AVX__` and `__SSE3__` branches, none of which is defined here, so it is
+off.
 
 The one value not made by ggml is the second output array of a matvec case: each of its rows is
 dequantized with ggml's `ggml_get_type_traits(type)->to_float` and then dotted with the input
@@ -117,7 +122,7 @@
 `ggml_rope_multi` calls of the model's own graph builder. The nine parameters of that call, in
 its order, as this run read them:
 
-n_rot: `64`, `qwen4exp.rope.dimension_count` (src/llama-model.cpp:1380, passed at src/models/qwen4exp.cpp:823)
+n_rot: `64`, `qwen4exp.rope.dimension_count` (src/llama-model.cpp:1380, passed at src/models/qwen4exp.cpp:824)
 sections: `11, 11, 10, 0`, `qwen4exp.rope.dimension_sections` (src/models/qwen4exp.cpp:31)
 mode: `40`, `GGML_ROPE_TYPE_IMROPE` (ggml/include/ggml.h:254), the rope type of this architecture at src/llama-model.cpp:3070
 freq_base: `10000000`, `qwen4exp.rope.freq_base` (src/llama-model.cpp:1347)
```
