# T-066 round 1 — implementer

## Summary

The split of §6 was applied in step order, from Appendices A–F: `tests/golden/compare.zig` (the
three `@embedFile` consts, `Case`, `File`, the three case tables, `files`, `f32_at`, `unwritten`,
`f32_values`, `count_differences`, all `pub`), `tests/golden/ops_test.zig` rewritten to framing
only, one new file per op (`rms_norm_test.zig`, `swiglu_test.zig`, `matvec_test.zig`) holding the
moved comparison tests unchanged, `sample.zig` given `case_output_values_max` and its guard, and
`build.zig` given one `b.addTest` module per new file with `ops_tests` down to
`addImport("quant", quant_module)`. Nothing under `src/`, `bench/`, `fitness/` or
`tests/golden/ops/` changed.

Every §6 Check printed the value the plan predicted (each run in this worktree):

```
wc -l tests/golden/compare.zig                          -> 188
grep -c '^test ' tests/golden/compare.zig               -> 0
grep -c '^pub '  tests/golden/compare.zig               -> 13
wc -l tests/golden/ops_test.zig                         -> 531
grep -c '^test ' tests/golden/ops_test.zig              -> 14
grep -c '@embedFile(' tests/golden/ops_test.zig         -> 1
wc -l tests/golden/rms_norm_test.zig ...                -> 63, 162, 262
grep -c '^test ' the same three                         -> 1, 2, 3
grep -n 'case_output_values_max' tests/golden/sample.zig
  162:pub const case_output_values_max: u32 = case_vector_elements_max;
  203:    if (output_values > case_output_values_max) return error.TooManyOutputValues;
grep -c 'b.addTest' build.zig                           -> 8
git diff --numstat -- build.zig tests/golden/sample.zig tests/golden/ops_test.zig
46	9	build.zig
70	612	tests/golden/ops_test.zig
10	2	tests/golden/sample.zig
```

`build.zig` and `tests/golden/sample.zig` came out byte-identical to Appendix F: the post-edit
`git diff` header repeats the appendix's own blob hashes
(`build.zig  index 7ef6102..771876f`, `sample.zig  index 1f2ca52..051d694`).

`git diff`/`comm` over the five test files shows the only lines without an identical twin in the
base file are doc-comment lines, import/alias lines, and the `pub ` prefix on the twelve moved
declarations — no moved test body, case-table number or comment was rewritten. No alias is inert:
each alias name appears 2+ times in its file (declaration plus the §4.3 call count), and no test
name changed (§7's 14 + 1 + 2 + 3 list matches `grep -n '^test '` in all four files).

## Files changed

| path | action | `wc -l` after |
| - | - | - |
| `tests/golden/compare.zig` | new | 188 |
| `tests/golden/ops_test.zig` | framing only + the new bound test | 531 |
| `tests/golden/rms_norm_test.zig` | new | 63 |
| `tests/golden/swiglu_test.zig` | new | 162 |
| `tests/golden/matvec_test.zig` | new | 262 |
| `tests/golden/sample.zig` | `case_output_values_max`, its guard, two doc-comment edits | 430 |
| `build.zig` | three new test modules, `ops_tests` loses `addImport("ops", …)` | 142 |

## Deviations from the plan

Four prose fixes, each inside a line range the appendix already occupies, so every `wc -l`,
`numstat` and `loc` figure above still matches §3 and §8. All four are claims the appendix gets
wrong, caught by grepping the words in the finished tree.

1. **Appendix B lost the word `model.`** and so left a sentence unfinished. What the appendix has
   (its lines 7–8) is

   ```
   //! be told apart. The bytes come from `@embedFile`, so nothing here opens a file or reads the
   //! The case tables and the comparison helpers those files share are in `compare.zig`, and each
   ```

   — "reads the" followed by a new sentence; the base line 8 begins "model. All three op files…",
   and §4.1 keeps base 1–7 unchanged. The word cannot simply be re-added: line 7 is 94 columns and
   line 8 is 95, so "model. " on either is 101/102. I restored `model.` and re-wrapped the same
   7 lines (8–14) at ≤ 100 columns; the file is still 531 lines, and `line_length_max` is still 100:

   ```
     7  94 //! be told apart. The bytes come from `@embedFile`, so nothing here opens a file or reads the
     8  97 //! model. The case tables and the comparison helpers those files share are in `compare.zig`, and
     9  84 //! each op's own comparison tests are in `rms_norm_test.zig`, `swiglu_test.zig` and
    10  96 //! `matvec_test.zig`, one file per op of `src/ops/`: each hands that op its case's operands and
    11  99 //! counts the values that differ from ggml's - RMSNorm's bit for bit, matvec's bit for bit against
    12  95 //! the exact half of its output section and within the bound its README records against ggml's
    13  98 //! half, and SwiGLU's within a bound on the ulp difference per element, because Zig's `@exp` need
    14  59 //! not round like the `ggml_v_expf` that made those bytes.
   ```

2. **Appendices C, D and E each say "The bytes come from `@embedFile`" in a file that has no
   `@embedFile`.** `grep -c '@embedFile' tests/golden/rms_norm_test.zig` is 0; the same is true of
   `swiglu_test.zig` and `matvec_test.zig` — their bytes arrive as `compare.files[…].bytes`, and
   only `compare.zig` and `ops_test.zig` embed. Replaced in place, same line count:
   `rms_norm_test.zig` 5–6 "…nothing else. That file embeds the bytes, so nothing here opens a
   file or reads the model."; `swiglu_test.zig` 5–7 and `matvec_test.zig` 6–8
   "…are in `compare.zig`, which also embeds the bytes, so nothing here opens a file or reads the
   model." (`ops_test.zig`'s copy of that sentence is base text kept unchanged, and true there:
   that file does embed, `grep -c '@embedFile(' tests/golden/ops_test.zig` -> 1.)

3. **Appendix E's alias comment overstates `f32_at`.** It reads
   `const f32_at = compare.f32_at; // the helpers an op test file besides this one needs`, but
   §4.3's own row for `f32_at` is ops_test 2 / rms_norm 0 / swiglu 0 / matvec 1 — the only other
   caller is `ops_test.zig`, the framing file, not an op test file. Changed to
   `// the helpers another test file also calls`, which is true of all four aliases in that group
   (`f32_at`, `f32_values`, `count_differences`, `unwritten`). The identical comment on the
   `f32_values` line of `rms_norm_test.zig` and `swiglu_test.zig` was left as the plan wrote it:
   there the other callers are op test files.

4. **§4.3's table omits one moved helper, `within_ulp_bound`.** It exists at base
   `ops_test.zig:722` and is called at base 786, 787 and 821 only — all inside the 691–833 block
   that goes to `swiglu_test.zig` — so the plan's rule ("`yes` means ≥2 of the four test files
   call it") leaves it in `swiglu_test.zig`, which is where it is. No change follows; recorded
   because §4.3 says the shared set is "decided from the measured call counts", and that name is
   not in the table the measurement produced.

Nothing else deviates: no step was skipped, no test added beyond §7.2's one declaration and §7.3's
one `expectError`, and no `tests/equivalent_mutants.jsonl` was written.

## Fitness

Final state (after the prose fixes), `/home/erik/factory/fitness/run.sh . "$TMPDIR/fit2"`:

```
### Fitness: all gates pass
```

32 rows, every one `pass`, none `fail`. The rows this change moves or must not move:

```
| tests-never-shrink | tests | 279 | no_decrease - | 278 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.064516129032258 | >= 2 | 2.064516129032258 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 620 | track - | 640 | no | pass |
| size | loc | 14509 | track - | 14364 | no | pass |
```

`zig build && zig build test` exit 0, and `zig build test --summary all` on a cold cache:

```
Build Summary: 15/15 steps succeeded; 314/314 tests passed
+- run test 241 pass (241 total)   (src)
+- run test 12 pass (12 total)     (framing_test)
+- run test 13 pass (13 total)     (dequantize_test)
+- run test 21 pass (21 total)     (ops_test 14 + sample 7)
+- run test 8 pass (8 total)       (rms_norm_test 1 + sample 7)
+- run test 9 pass (9 total)       (swiglu_test 2 + sample 7)
+- run test 10 pass (10 total)     (matvec_test 3 + sample 7)
exit 0
```

`zig fmt tests/golden/*.zig build.zig` then `zig fmt --check` exits 0 printing nothing, and
`awk 'length > 100 {print FILENAME":"FNR" ("length")"}' tests/golden/*.zig build.zig` prints
nothing. The analyzer (`$HOME/.local/state/factory/analyzer/bin/analyzer --build build.zig
$(find src tests -name '*.zig' -type f | sort)`) reproduces §6 step 8 exactly:

```
{'files': 41, 'functions': 190, 'tests': 279, 'loc': 14509, 'fn_lines_max': 48,
 'line_length_max': 100, 'asserts': 322, 'assert_density': 2.064516129032258,
 'density_functions': 155, 'vacuous_asserts': 0, 'layer_violations': 0, 'import_cycles': 0,
 'parse_errors': 0, 'unreferenced_files': 0, 'unregistered_files': 0, 'history_refs': 0}
```

Mutation, `MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh .
"$TMPDIR/mutation" d9ec2eca9211b51ed937ce3531f33b858f91b680`:

```
### Mutation: 13 of 13 mutants killed (lines changed since `d9ec2eca9211`)

0 did not compile and count for nothing; 8 s.

No mutant survived.
```

`mutation.json`: `mutants_generated 13, mutants_planted 13, mutants_killed 13,
mutants_survived 0, mutants_equivalent 0, mutants_invalid 0, mutants_truncated false, seconds 8,
mutation_score 1`. Re-run after the prose fixes: the same 13/13, 8 s. Nothing to claim as
equivalent.

The tool plants nothing inside `test` blocks, `comptime` blocks or `/// Test helper` bodies, so
the guard of §4.5 and its constant are the only new product-code lines it reaches. Seven
weakenings were hand-planted in a copy under `$TMPDIR` (never in the worktree), one
`zig build test` each:

| planted change | what the build printed |
| - | - |
| `>` → `>=` on the new guard | `'ops_test.test.a declared output value count over the limit is refused before it is priced' failed` — exit 1 |
| guard line deleted | `expected error.TooManyOutputValues, found error.TruncatedCase` — exit 1 |
| guard moved below `if (consumed > bytes.len) return error.TruncatedCase;` | `expected error.TooManyOutputValues, found error.TruncatedCase` — exit 1 |
| guard moved above `EmptyCase` and both count guards | `expected error.EmptyCase, found error.TooManyOutputValues` (§7.3's assert) and `expected error.TooManyElements, found error.TooManyOutputValues` — exit 1 |
| guard moved one slot up, between the element and row guards | `expected error.TooManyRows, found error.TooManyOutputValues` — exit 1 |
| `count_differences`'s `!=` → `==` in `compare.zig` | `rms_norm_test…bit for bit' failed: expected 0, found 2560` and `matvec_test…exact half…' failed: expected 0, found 16` — exit 1 |
| `f32_values`'s read window one byte off in `compare.zig` | 7 failing tests — exit 1 |

The scratch tree was restored to the worktree's bytes and `zig build test` re-run there (exit 0).

## Concerns

- `fuzz_edges` fell 640 → 620. It is a tracked metric, `fuzz_ok` is 1, and the fuzz step is rooted
  at `src/gguf.zig` — no `src/` line changed — so this is the corpus-cache warmth `run.sh`'s header
  describes, not the split.
- The three new modules each take `ops_module` under both names (`ops` and `quant`), as §4.6 and
  the Appendix F comment say, because `src/ops/matvec.zig:19` imports
  `../quant/dequantize.zig` by path and Zig keeps one file in one module. A reader who adds
  `addImport("quant", quant_module)` to one of them gets
  `file exists in modules 'ops' and 'quant'`; the comment above the three modules is the only
  thing that warns.
- `tests/golden/compare.zig` holds no test declaration and no `comptime` block, so nothing in it
  is anchored by a test of its own — it is compiled because four test modules import it, and its
  three helpers are load-bearing only through the callers. The two helper mutants hand-planted
  above are the evidence that those callers do notice.
