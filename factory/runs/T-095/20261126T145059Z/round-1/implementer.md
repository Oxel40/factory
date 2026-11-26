# T-095 round 1 — implementer

## Summary

The plan's nine code diffs were already committed by the orchestrator (`fd18cf6`, base `273ea46`).
This round verified every §6 step and every acceptance grep, ran the §6 step 7 probe, and repaired
the comments those appendices shipped that are false or that break a gate. **Every change I made is
a comment change: no line of behaviour, no assertion, and no test body differs from the committed
plan tree except `tests/golden/hc_mix_test.zig:586`, where a plan-dictated comment replaced the
base's own text and I restored the base's text.**

`zig build`, `zig build test` (29/29 steps), `zig fmt --check`, all 34 fitness gates and the
mutation pass (13 generated, 1 planted, 1 killed, 12 invalid, 0 survivors) pass.

The committed plan tree did **not** pass the `line-length` gate:

```
$ for f in build.zig src/ops.zig tests/golden/compare.zig tests/golden/dense_attn_test.zig \
    tests/golden/gdn_step_test.zig tests/golden/hc_mix_test.zig tests/golden/mrope_test.zig \
    tests/golden/ops_test.zig tests/golden/ops_table.zig; do \
    git show fd18cf6:$f | awk -v F="$f" 'length > 100 {print F":"FNR": "length}'; done
build.zig:64: 101
build.zig:65: 101
```

## Files changed

`git diff --numstat 273ea46 -- build.zig src tests` (the whole change since the task base; the
orchestrator's commit plus my edits):

```
40	49	build.zig
15	0	src/ops.zig
131	16	tests/golden/compare.zig
27	15	tests/golden/dense_attn_test.zig
1	1	tests/golden/dequantize_test.zig
1	1	tests/golden/framing_test.zig
10	14	tests/golden/gdn_step_test.zig
9	12	tests/golden/hc_mix_test.zig
13	16	tests/golden/mrope_test.zig
1	1	tests/golden/ops_table.zig
5	5	tests/golden/ops_test.zig
1	1	tests/golden/sample.zig
```

Mine alone (`git diff --numstat`, uncommitted):

```
5	5	build.zig
5	4	src/ops.zig
21	20	tests/golden/compare.zig
1	1	tests/golden/dequantize_test.zig
1	1	tests/golden/framing_test.zig
1	1	tests/golden/hc_mix_test.zig
1	1	tests/golden/sample.zig
```

What each of my edits does:

- `build.zig` — rewrapped the two 101-column comment lines; corrected the quoted compiler message
  (Deviation 2); dropped the false `every file` clause (Deviation 3).
- `src/ops.zig` — the re-export comment: named the one test file that reads these names, named the
  two import names, and dropped the false `the files of the area below` quantifier (Deviation 3).
- `tests/golden/compare.zig` — the `CaseRange`, `Cover` and `cover_of` doc comments now name the
  files and tables that actually hold the fields and make the calls (Deviation 4, 5); the
  `Fixture`/`tiling` `/// Test helper:` comments and the `no_cases` body comment now say what the
  fixtures below actually do (Deviation 6).
- `tests/golden/framing_test.zig:12`, `tests/golden/sample.zig:20`,
  `tests/golden/dequantize_test.zig:16` — `const quant = @import("quant");` was commented
  "`build.zig` points this at `src/quant.zig`", which this task makes false: `build.zig` now points
  every golden module's `quant` import at the area root `src/ops.zig`. All three now read
  `` // `build.zig` points this at the area root that re-exports it ``, the wording the three files
  that already said that (`compare.zig:17`, `matvec_test.zig:12`, `ops_test.zig:27`) use.
- `tests/golden/hc_mix_test.zig:586` — the plan's comment replaced the base's
  `// one value per four bytes`; the plan's version is false (Deviation 7), so the base's text is
  back and the assert's operands are untouched.

## Deviations from the plan

1. **`line-length` gate.** Appendix A's `build.zig` comment shipped two 101-column lines
   (`build.zig:64`, `:65` at `fd18cf6`, pasted in the Summary), so the committed tree failed the
   fixed `line-length` gate (`line_length_max` would be 101, threshold `<= 100`). Rewrapped; the
   gate now reads `100`.
2. **The quoted compiler message.** Appendix A writes that a second module rooted at
   `src/quant.zig` reads ``error: file exists in modules 'quant' and 'ops'``. Measured in a
   `$TMPDIR` copy of this tree with `ops_module` imported as `ops` and a `src/quant.zig`-rooted
   module imported as `quant`:
   ```
   src/gguf/tensor_type.zig:1:1: error: file exists in modules 'ops' and 'quant'
   src/gguf/tensor_type.zig:1:1: note: files must belong to only one module
   src/ops.zig:16:36: note: file is imported here by the root of module 'ops'
   ```
   The comment now quotes `'ops' and 'quant'`; the build of that copy exits 1, so the conclusion the
   comment draws stands.
3. **"every file the quant area roots".** A BFS over the `@import("…zig")` literals of this tree:
   `src/quant.zig` reaches 11 files under `src/quant/`, `src/ops.zig` reaches 10 of them —
   `['src/quant/testing.zig']` is not reachable from `src/ops.zig`. So "the ops already root the
   files of the area below" is false for one file, and both `build.zig`'s and `src/ops.zig`'s new
   comments now say "files of the quant area" / "files of the area below" and name the shared
   `src/gguf/` files, which is what the error above actually reports.
4. **`CaseRange`'s doc quantifier.** Appendix B: "Every case record of this area and of the golden
   op tests declares these two fields under the field name `range`". The set the change produces is
   five files, and `framing_test.zig`'s private `Case` holds `input_from … output_to` and no
   `range`. `grep -rn "first_byte: u64" tests/golden/*_test.zig | wc -l` prints `0` and
   `grep -rn "first_byte: u64\|last_byte: u64" tests/ | grep -v compare.zig` prints nothing, so the
   only holders are `compare.zig`'s `CaseRange`; the comment now names
   `dense_attn_test.zig`, `gdn_step_test.zig`, `hc_mix_test.zig`, `mrope_test.zig` and this file.
5. **"Every case table … and every `cases` table".** Appendix B's `cover_of` doc. The callers are 7
   `comptime` asserts: `compare.zig:80,81,82` (`rms_norm_cases`, `matvec_cases`, `swiglu_cases`) and
   one per each of the four op test files. The comment now says exactly that.
6. **Two `/// Test helper:` claims and one body comment.**
   - "the tiling every fixture below is built from" is false: the `head` and `middle` fixtures of
     the third verdict test build three fresh ranges (`compare.zig:431-440`) and never touch
     `tiling`. The comment now states what is true: the first test passes the pair itself and the
     second replaces one of its two elements in each broken table (`late`, `gap`, `overlap` each
     keep exactly one element of `tiling`).
   - "the pair of them sits on both sides of the comparison it names" said nothing checkable; it is
     now "all eight verdicts of `Cover` have one [input]", which `grep -o
     "expectEqual(Cover\.[a-z_]*" tests/golden/compare.zig | sort | uniq -c` pins — all eight names
     of the enum appear.
   - "the framing refuses a `case_count` of 0" is false: neither framing of `sample.zig` has a
     `case_count` field at all (`grep -n case_count tests/golden/sample.zig` prints only
     `case_count_max:173`, `walked:244,260,265` and `op_case_count*:317,320,395,411,416`). What the
     framings do is refuse an empty *file*: `sample.zig:251`
     `if (all.len == 0) return error.TruncatedCase; // an empty file holds no case` and
     `sample.zig:404` `if (all.len == 0) return error.TruncatedOpCase;`. The comment now says that.
7. **`tests/golden/hc_mix_test.zig:586`.** Appendix F rewrote the base's
   `// one value per four bytes` as "one f32 value per four bytes of the case the loop is inside".
   `finite` accumulates across **both** cases, and the test's own last line pins that:
   `hc_mix_test.zig:591` `try expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite);` —
   `file_bytes` (`:72`) is `mix_case_bytes + head_case_bytes`, the whole file. The right-hand side
   of the moved assert is one case's byte length, so the count is not "of the case the loop is
   inside". I restored the base's comment and left the operands alone (§9: "Do not change what any
   existing test compares"). See Concerns.
8. **§6 step 5's greps.** `grep -rn "cases\[1\].*== cases\[0\]" tests/golden/*_test.zig | wc -l`
   predicts `0` (base `4`); it prints `1`:
   `tests/golden/router_test.zig:192:    assert(cases[1].input_from - sample.op_header_bytes == cases[0].output_to);`
   The same command at the task base prints `5`, not `4`. I left it: `router_test.zig` is out of §9,
   declares no `first_byte`/`last_byte` (its fields are `input_from … output_to`) and no copy of the
   shared walk, so no acceptance criterion touches it. `grep -rn "golden_modules" --include=*.zig .
   | wc -l` prints `0` as predicted; its base count is `3`, not `2` — `build.zig:77`, `build.zig:92`
   and `ops_table.zig:5`, all three of which Appendices A and I rewrite. The §6 step 5 prediction
   that "git diff --stat lists the nine paths of §3 and nothing else" prints 12 paths: the nine code
   paths plus `factory/runs/T-095/20261126T145059Z/{task,plan,orchestrator}.md`, which the
   orchestrator itself committed.
9. **plan.md:173 "twelve `expectEqual(Cover.<verdict>, cover_of(...))` comparisons, two per
   bound".** The shipped tests hold ten (`grep -c "expectEqual(Cover\." tests/golden/compare.zig`
   → `10`), because `ok`/`no_cases`/`empty_case` take 1/2/2 and the other five verdicts one each.
   §7's named cases are all present — every one of the eight verdicts has an input — and no case
   from the appendix fence was dropped; only the plan's count is off.
10. **§3's "after" line counts.** `compare.zig` is 443 lines (plan: 442) and `src/ops.zig` 78 (plan:
    77): the comment rewrites above each added one line. Every other §3 row matches, including
    `build.zig` 99, `dense_attn_test.zig` 1033, `gdn_step_test.zig` 699, `hc_mix_test.zig` 824,
    `mrope_test.zig` 732, `ops_test.zig` 590, `ops_table.zig` 154. Fitness `loc` is therefore 24631,
    not the plan's 24629.
11. **The §6 step 7 probe ran in `$TMPDIR`, and only one of the two named gates fails for an
    unreferenced golden file.** A file in the worktree is judged by every gate, so
    `tests/golden/probe_test.zig` (the task's name) went into a copy of the tree. Without a row:
    ```
    "unreferenced_files": 1,
    "unregistered_files": 0
          "path": "tests/golden/probe_test.zig",
    ```
    After adding one row (`"tests/golden/probe_test.zig",`) to that copy's `golden_roots`:
    ```
    Build Summary: 31/31 steps succeeded; 14/14 tests passed
        "unreferenced_files": 0,
        "unregistered_files": 0
    ```
    `registered-files` cannot fail on a golden test file: `fitness/analyzer/src/reach.zig:10-11`
    defines `unregistered` as "files under `src/<area>/` that `src/<area>.zig` does not import
    inside a `test block`", and `check` skips any file whose registrar is null
    (`reach.zig:63-65`). So the task's "…and `registered-files` still fail" holds only for
    `referenced-files`; that is the gate the acceptance table reads.
12. **A fact the probe found that §4.1 does not state.** `cover_of` indexes with a runtime `usize`,
    so a one-element tuple literal is refused: `cover_of(&.{.{ .range = range }}, 4)` gives
    `tests/golden/compare.zig:64:47: error: unable to resolve comptime value … tuple field index
    must be comptime-known`. A new golden test's table must be a `[_]Struct` array — as all seven
    existing callers are. The probe file with an array compiled and its test ran.

## Feedback addressed

Round 1 — no prior feedback file was given.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` — **all gates pass** (exit 0):

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.035019455252918 | >= 2 | 2.04296875 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 463 | no_decrease - | 460 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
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
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 823 | no | pass |
| mutation-score | mutation_score | - | track - | - | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 0 | no | pass |
| size | loc | 24631 | track - | 24499 | no | pass |
```

(`tests` 463 = 460 + the three new verdict tests, each declared once; `golden-regen` and
`real-model-inspect` pass. The three mutation columns print `-` because this `run.sh` call had no
`FITNESS_MUTATION_BASE`; the pass below is the run itself.)

`zig build && zig build test` → exit 0; `zig fmt src build.zig` changes nothing and
`zig fmt --check src tests build.zig` exits 0;
`zig build test --summary all 2>&1 | grep -E "steps succeeded"` →
`Build Summary: 29/29 steps succeeded`. `awk 'length > 100 …' tests/golden/*.zig src/ops.zig
build.zig` prints nothing.

Mutation pass, exactly as the prompt gives it:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation4" \
    273ea468d17823ef43dbc1e91668c49fd06d5138
### Mutation: 1 of 1 mutants killed (lines changed since `273ea468d178`)

12 did not compile and count for nothing; 12 s.

No mutant survived.
```
```json
{"mutants_generated":13,"mutants_planted":1,"mutants_killed":1,"mutants_survived":0,
 "mutants_invalid":12,"mutation_score":1,"seconds":12,"survivors":[]}
```

All 13 generated mutants are in `cover_of`'s body (`analyzer --mutants tests/golden/compare.zig`
lists them at lines 59, 60, 61, 63, 64 ×2, 66, 67, 68, 70 ×2, 71, 72); every other changed file
generates mutants only inside `test` blocks or none at all (`src/ops.zig` 0,
`ops_table.zig` 0). I hand-planted the two shapes to have the evidence in this session, in
`$TMPDIR` copies:

- `compare.zig:68` `if (cases[index].range.last_byte <= first)` → `<` — this is the one mutant the
  tool could plant, and it dies in every module that imports `compare.zig`:
  ```
  +- run test 35 pass, 1 fail (36 total)
  error: 'compare.test.the shared walk refuses a case that claims no byte, at the head of the list and in it' failed:
         expected .empty_case, found .ok
  ```
- `compare.zig:66` `if (first < previous_end)` → `<=` — a mutant that makes a real table refuse is
  a build error, which is why 12 of 13 are `invalid` (the comptime callers assert `.ok`):
  ```
  /usr/lib/zig/std/debug.zig:442:14: error: reached unreachable code
  error: 2 compilation errors
  ```
  and the build exits 1.

No survivor, so nothing is claimed in `tests/equivalent_mutants.jsonl`, which this change leaves
untouched.

Acceptance greps, as the plan states them:

```
$ grep -rn "first_byte: u64" tests/golden/*_test.zig | wc -l
0
$ grep -rc "cover_of" tests/golden/*_test.zig | grep -v ":0"
tests/golden/dense_attn_test.zig:1
tests/golden/gdn_step_test.zig:1
tests/golden/hc_mix_test.zig:1
tests/golden/mrope_test.zig:1
$ grep -rn "golden_modules" --include=*.zig . | wc -l
0
$ grep -rln "first_byte: u64\|last_byte: u64" tests/ | grep -v compare.zig
(no output)
```

## Concerns

- **`hc_mix_test.zig:587` is a slack guard, and I left it slack.**
  `assert(finite <= item.range.last_byte - item.range.first_byte);` compares a count that accumulates
  over both cases with the byte length of one of them, and `:591` pins that count to
  `(file_bytes - 32) / 4`, the file's whole value count. No input in the suite can make it fire, and
  the mutation tool plants nothing inside a `test` block, so a hand plant there (`<=` → `<`) would
  survive. §9 forbids changing what an existing test compares, so the operands stay as the task
  base has them; the per-case equality a later task could write is
  `case_values * 4 == last_byte - first_byte - 16`.
- **Deleting one of the seven `comptime { assert(cover_of(&cases, X.len) == .ok); }` lines is
  invisible to any test** — a removed assert cannot be detected by a test, and the tool does not
  plant in `comptime` blocks. What is not invisible: any change to `cover_of`'s comparisons that
  makes a real table refuse is a build error (paste above), and any change that only re-labels a
  verdict is caught by the verdict tests, which give all eight verdicts an input of their own.
- `line_length_max` sits exactly on its threshold (100). 16 files among `build.zig`, `src/ops.zig`
  and `tests/golden/*.zig` hold a line of exactly 100 columns — 122 such lines — so any later task
  that widens one of them by one column fails the gate.
- `build.zig`'s `golden_roots` list is 13 spelled-out paths and cannot become a loop: §4.1 records
  why (`"tests/golden/" ++ root` is not comptime-known), and the `referenced-files` gate reads the
  spelled literals as its roots. The probe confirms the intended property — one new row is enough —
  and Deviation 12's tuple/array detail is the one thing a new golden test must not get wrong.
