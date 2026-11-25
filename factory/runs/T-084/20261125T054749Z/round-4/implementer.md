# T-084 round 4 — implementer report

## Summary

Round 3's single required item, in full: the new golden file
`tests/golden/ops/dense_attn.bin` is now registered in `tests/golden/ops_test.zig`. It is
`@embedFile`-ed (`dense_attn_bin`), its length is pinned in the container-level `comptime` block
(`assert(dense_attn_bin.len == 307_380);`), its bytes enter the byte budget
(`total += dense_attn_bin.len;`), and the README test gained both needles the plan's Appendix C
dictates (`"dense_attn.bin"`, `"Dense attention"`) plus the third section offset that extends the
existing order assert:

```zig
    assert(rope_section < step_section and step_section < attn_section);
```

Every comment that stated the size of the set this change grew is corrected: the module doc
("The eight op generators"), the budget comment at `:33-38` (now names the dense-attention file's
307 380 bytes and the new total), the budget comment at `:180-183`, the widest-file comment ("the
widest of the eight"), the order comment ("the eight programs' nine stdouts", "the five
second-framing programs"), and the recurrent-step section's needle comment ("the fourth
second-framing section").

The nit is fixed in `tests/golden/dense_attn_test.zig`: `case_exact_values = [_]u32{ 5_910, 3_653,
4_115 }` and `try expectEqual(case_exact_values[index], report.exact_values);` beside the per-case
worst-ulp and worst-index pins, so a golden byte that moves one output value inside the ulp bound
fails a test instead of only the printed line. `tests/golden/dense_attn_test.zig` also gained the
`| dense_attn.bin |` needle for the generated per-case table row, the one record of that case kind's
`n_kv` and `query_pos`.

Beyond what round 3 listed: the generated README sentence "the seven files of this directory cost
2 084 336 bytes in all" (`tests/golden/ops/README.md:339`, printed by `tests/golden/gen/gdn_step.c`)
is false the moment the eighth file exists, so the generator now prints "the eight .bin files this
run writes cost 2 391 716 bytes in all", the README was regenerated, and `ops_test.zig` pins that
total twice — `expectEqual(@as(u64, 2_391_716), total)` over the embedded files and the needle
`"cost 2 391 716 bytes in all"` in the generated document. `tests/golden/gen/run.sh:52`'s comment
now reads "The eight generators".

Verification: `zig build` ok, `zig build test` exit 0, `zig fmt --check src tests build.zig` exit 0,
fitness "all gates pass", mutation "12 of 12 mutants killed … No mutant survived".

## Files changed

This round (`git diff --numstat` against round 3's commit `00152cc`):

```
7	0	tests/golden/dense_attn_test.zig
2	2	tests/golden/gen/gdn_step.c
1	1	tests/golden/gen/run.sh
1	1	tests/golden/ops/README.md
40	14	tests/golden/ops_test.zig
```

Nothing else in the tree is touched (`git status --short` lists exactly those five files); no file
was written outside `tests/` except this report. Whole task diff since the task base
`3aa3e3e0c33a` (`git diff --numstat 3aa3e3e0c33a -- src tests bench build.zig build.zig.zon`):

```
1	0	build.zig
778	0	tests/golden/dense_attn_test.zig
739	0	tests/golden/gen/dense_attn.c
2	2	tests/golden/gen/gdn_step.c
16	12	tests/golden/gen/run.sh
140	7	tests/golden/ops/README.md
-	-	tests/golden/ops/dense_attn.bin
40	14	tests/golden/ops_test.zig
13	6	tests/golden/sample.zig
```

The regenerated README differs from round 3's bytes only in that total line:

```
339c339
< and the seven files of this directory cost 2 084 336 bytes in all.
---
> and the eight .bin files this run writes cost 2 391 716 bytes in all.
```

The generator run was done in a copy of the tree under `$TMPDIR/gencheck` with
`GOLDEN_GEN_CACHE=$TMPDIR/golden-gen` (the already-compiled ggml objects, so no ggml rebuild in the
worktree); every `.bin` under `tests/golden/ops/` and `tests/golden/quant/` reproduced byte for byte
and only `ops/README.md` changed. The sum is checked by two owners that agree: the eight on-disk
sizes (`python3 -c … sum of the eight .bin files: 2391716`) and the test's sum over the eight
embedded files (`expected 2391716` in the plant paste below).

## Deviations from the plan

1. `§3` prices `tests/golden/ops_test.zig` at `+5 -3` (plan.md:74: "`tests/golden/ops_test.zig` |
   `+5 -3` | `@embedFile("ops/dense_attn.bin")`, its length assert, the total-budget line and the
   new README needles, as that file already does for the other six"). Appendix C asks for more than
   that row counts — "the two needles `"dense_attn.bin"` and `"Dense attention"` in the README test,
   and the order assert of `§7` item 10 over the three section offsets. The budget comment at
   `:33-38` gains the eighth file's bytes" — so the file is `+40 -14`. The row under-counts; nothing
   in it was skipped.
2. The plan never touches `tests/golden/gen/gdn_step.c` or its README total. That sentence is a
   claim about the set this change grows (`README.md:339` said seven files cost 2 084 336 bytes), so
   the generator was corrected and the README regenerated: `+2 -2` in the generator, `+1 -1` in the
   document. `run.sh:52`'s "The seven generators of tests/golden/gen/" is the same kind of false
   fact: `+1 -1`.
3. Two asserts beyond `§7` item 11 ("`assert(total < op_file_bytes_max)` then holds at
   `2 391 716 < 4 194 304`"): the exact total and the README's own total sentence. They are the kill
   for the two owners of that number the change creates — dropping `total += dense_attn_bin.len;`
   and editing the README line without the sum, both pasted under `## Fitness`.

## Feedback addressed

**Round 3 feedback 1 (register the file in `ops_test.zig`).** Done as itemized: `@embedFile`, the
length assert, `total += dense_attn_bin.len`, both README needles, and the two comments (`:172-175`
"fourth, fifth, sixth, seventh and eighth files … 2 391 716 in all", `:180` "the eight files
together"). The doc comment ("The eight op generators") and the widest-file comment ("the widest of
the eight") went too.

**Round 3 feedback 2 (pin the README order and the per-case table).** `attn_section` is the fifth
offset and the existing order assert now covers it; the per-case table row is needle
`"| dense_attn.bin |"` in the dense-attention file's README test. Killing the reorder the feedback
names, in a copy of the tree under `$TMPDIR/plant` (moved the whole Dense-attention section before
the recurrent-step section — what moving `dense_attn` earlier in `run.sh`'s loop prints):

```
14/21 ops_test.test.the README names the tensors, the metadata and the ggml build the run recorded...thread 425759 panic: reached unreachable code
/usr/lib/zig/std/debug.zig:442:14: 0x1046e99 in assert (std.zig)
    if (!ok) unreachable; // assertion failure
             ^
…/plant/tests/golden/ops_test.zig:603:11: … in test.the README names the tensors, the metadata and the ggml build the run recorded (ops_test.zig)
    assert(rope_section < step_section and step_section < attn_section);
```

**Round 3 nit (pin `report.exact_values`).** `case_exact_values` plus the assert. Re-planted in this
tree, one bit (`^= 2`, two ulps) of case 1's recorded output element 0, at file offset 180344 —
inside the ulp bound, so `worst_ulp`/`worst_index` stand still, which is exactly the shape round 3
measured as a survivor:

```
expected 3653, found 3652
FAIL (TestExpectedEqual)
```

The byte at offset 150000 the feedback names (case 1's input element 11881, a gate value) with that
byte inverted (`^= 0xFF`) moves the same count and fails the same assert (`case 1: 3652 of 6144
values exact … FAIL (TestExpectedEqual)`). Flipping only its least significant bit (`^= 1`) changes
no output bit at all — the product rounds back to the recorded value and the printed line stays
`3653` — so no test can see that particular plant; it is not the kill for this nit and nothing was
claimed about it.

**Hand-plants the mutation tool cannot reach** (all in `$TMPDIR/plant`, none in the worktree):

- README total `2 391 716` → `2 391 717`: `2/21 ops_test.test.the op files fit their budget and each
  holds what its name says...FAIL (TestUnexpectedResult)` at
  `expect(std.mem.indexOf(u8, ops_readme, "cost 2 391 716 bytes in all") != null)`.
- delete `total += dense_attn_bin.len;`: `expected 2391716, found 2084336` /
  `FAIL (TestExpectedResult)` — printed as `FAIL (TestExpectedEqual)`.

## Fitness

```
zig build            -> ok
zig fmt src build.zig; zig fmt --check src tests build.zig -> exit 0
zig build test       -> exit 0 (the "failed command: … --listen=-" line is the test binary
                        printing the dense-attention case report to stderr; exit code is 0)
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` (final state):

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0084745762711864 | >= 2 | 2.0223214285714284 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 399 | no_decrease - | 387 | yes | pass |
| explicit-int-sizes | usize_count | 123 | no_increase - | 44 | no | warn |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | no_decrease - | no | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 821 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
fitness_exit=0
```

`MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2"
3aa3e3e0c33a7c56ca4a501c06a3b4f1e946818d` (final state, 9 s):

```
### Mutation: 12 of 12 mutants killed (lines changed since `3aa3e3e0c33a`)

8 did not compile and count for nothing; 9 s.

No mutant survived.
mutate_exit=0
```

```json
  "zig_files_changed": 3,
  "mutants_generated": 20,
  "mutants_truncated": false,
  "mutants_planted": 12,
  "mutants_killed": 12,
  "mutants_survived": 0,
  "mutants_equivalent": 0,
  "mutants_invalid": 8,
```

No survivor, so `tests/equivalent_mutants.jsonl` is unchanged (it does not exist in this task's
diff) and nothing is claimed there. The hand-plants above cover what the tool skips inside test
blocks (`total += …`, the README needles, the order assert) and the golden bytes.

Gates: all pass. The one `warn` is the non-gate `usize_count` advisory (123); this round's diff adds
no `usize` token (`git diff | grep '^+' | grep -c usize` → `0`), and the value stands at round 3's
123 (`round-1/fitness.json` 44, `round-2` 119, `round-3` 123).

## Concerns

- `line_length_max` is pinned exactly at its threshold, 100, by a line this task did not write; any
  future line over 100 breaks the gate. Nothing in this round exceeds 100 columns.
- The ops byte total now has three owners: the eight on-disk files, `ops_test.zig`'s `total`, and
  the README sentence printed by `gdn_step.c`. Round 4 ties all three together with one assert and
  one needle, but adding a ninth op file still means editing the generator's literal, the budget
  comment and both asserts; `tests/golden/gen/run.sh` computes that sum nowhere.
- `dense_attn_test.zig`'s three `expectEqual` pins (`case_worst_ulp`, `case_worst_index`,
  `case_exact_values`) are per-case constants measured from these bytes, as is
  `dense_attn_ulp_max = 4_096`; regenerating the golden file from a different ggml build moves them
  and the test fails by design. That is the house pattern of the sibling golden files, not new risk.
