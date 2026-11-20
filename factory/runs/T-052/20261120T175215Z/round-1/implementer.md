# T-052 round 1 — implementer report

## Summary

Every area under `src/` now registers its own tests from a root file next to its directory, and
`src/main.zig`'s test block names only the three area roots.

- `src/gguf.zig` (new): doc comment + eight `test { _ = @import("gguf/<file>.zig"); }` blocks, one
  per file of the area, in `find src/gguf -name '*.zig' | sort` order.
- `src/model.zig` (new): doc comment + one block for `model/config.zig`.
- `src/quant.zig`: doc comment extended by two lines, all ten re-exports untouched, one new block
  naming the area's ten files in path order.
- `src/main.zig`: the ten anchor blocks that ended the file (base lines 676–723) are gone; the file
  ends with one five-line block naming `"gguf.zig"`, `"model.zig"`, `"quant.zig"`.

No product behaviour changed: no function, assert, constant, loop or import of a higher area was
added; `build.zig`, `tests/`, `bench/` and everything outside `src/` are untouched.

Test-declaration counts, each run with a fresh `ZIG_LOCAL_CACHE_DIR`:

Before (task base, tree as handed to me):

```
Build Summary: 7/7 steps succeeded; 210/210 tests passed
+- run test 193 pass (193 total) 25ms MaxRSS:22M
+- run test 9 pass (9 total) 4ms MaxRSS:4M
+- run test 8 pass (8 total) 6ms MaxRSS:5M
```

After (this tree):

```
Build Summary: 7/7 steps succeeded; 211/211 tests passed
+- run test 194 pass (194 total) 26ms MaxRSS:23M
+- run test 9 pass (9 total) 4ms MaxRSS:4M
+- run test 8 pass (8 total) 7ms MaxRSS:5M
```

So 210 → 211, split 193/9/8 → 194/9/8: the eleven anchor blocks (8 + 1 + 1 + 1) replace ten, and
the two golden steps keep 9 and 8. `grep -c '^test {'` is 1 in `src/main.zig`, 8 in `src/gguf.zig`,
1 in `src/model.zig`, 1 in `src/quant.zig` — 11 anchors.

Checks the plan names, with the output each printed here:

```
$ wc -l src/main.zig src/quant.zig src/gguf.zig src/model.zig
  680 src/main.zig
   35 src/quant.zig
   39 src/gguf.zig
    9 src/model.zig
$ git diff --numstat
3	46	src/main.zig
16	1	src/quant.zig
$ git status --short
M src/main.zig
 M src/quant.zig
?? src/gguf.zig
?? src/model.zig
$ grep -n '_ = @import' src/main.zig
677:    _ = @import("gguf.zig");
678:    _ = @import("model.zig");
679:    _ = @import("quant.zig");
$ grep -c '_ = @import' src/main.zig src/gguf.zig src/quant.zig src/model.zig
src/main.zig:3
src/gguf.zig:8
src/quant.zig:10
src/model.zig:1
$ for a in gguf quant model; do printf '%s ' $a; find src/$a -name '*.zig' | wc -l; done
gguf 8
quant 10
model 1
$ git diff -U0 src/main.zig | sed -n '1,6p'   # only the anchor region at the end
@@ -677,46 +677,3 @@ test {
$ awk 'length>100 {print FILENAME":"FNR}' src/*.zig    # no output
$ zig fmt --check src                                   # no output, exit 0
```

Acceptance, run in copies of the finished tree under `$TMPDIR` (never in the worktree):

(a) `src/quant/added.zig` with one failing test, referenced from nothing — `zig build test` exit
**0**, unchanged suite:

```
+- run test 194 pass (194 total) 26ms MaxRSS:22M
exit_a=0
```

(b) the same file referenced only by one added line `_ = @import("quant/added.zig");` in
`src/quant.zig`'s block — exit **1**:

```
+- run test 194 pass, 1 fail (195 total)
       …/t052-acc/src/quant/added.zig:5:5: 0x1261895 in test_0 (main.zig)
Build Summary: 5/7 steps succeeded (1 failed); 211/212 tests passed (1 failed)
exit_b=1
```

(c) `src/gguf/added.zig` referenced only from `src/gguf.zig` and `src/model/added.zig` only from
`src/model.zig` — exit **1**, one failure per area:

```
+- run test 194 pass, 2 fail (196 total)
       …/t052-gm/src/model/added.zig:4:5: 0x1330915 in test_0 (main.zig)
       …/t052-gm/src/gguf/added.zig:4:5: 0x13309d5 in test_0 (main.zig)
Build Summary: 5/7 steps succeeded (1 failed); 211/213 tests passed (2 failed)
exit_gm=1
```

(d) negative control for the block in `src/main.zig` — with those three references deleted the main
binary drops to 101 and the build still passes, so the block is what carries the registrations and
a forgotten block is silent:

```
Build Summary: 7/7 steps succeeded; 118/118 tests passed
+- run test 101 pass (101 total) 21ms MaxRSS:22M
exit_neg=0
```

## Files changed

- `src/gguf.zig` — new, 39 lines (eight anchor blocks).
- `src/model.zig` — new, 9 lines (one anchor block).
- `src/quant.zig` — 20 → 35 lines (numstat 16/1): doc comment +2 lines, ten re-exports unchanged,
  one anchor block with the area's ten files.
- `src/main.zig` — 723 → 680 lines (numstat 3/46): ten anchor blocks removed, one added.

Nothing else: `build.zig`, `build.zig.zon`, `tests/`, `bench/` untouched; `git status --short`
lists only the four paths above.

## Deviations from the plan

1. **plan.md is truncated after §10.1.** `grep -n '^### 10\.' factory/runs/T-052/20261120T175215Z/plan.md`
   prints one line (`284:### 10.1 \`src/gguf.zig\` — new file, 38 lines`) and the file is 326 lines
   long, ending with §10.1's closing fence. §10.2, §10.3 and §10.4 have no body at all — they are
   not empty headings, they are absent. I wrote those three regions from the plan's own
   constraints: §2.3 (order = `find src/<area> -name '*.zig' | sort`), §3 (what changes in each
   file), §6 steps 2–4 (line counts, the five-line block, the blank line before it), §7.2/§7.3
   (exactly three imports naming `"gguf.zig"`, `"model.zig"`, `"quant.zig"`; 8/10/1 per root), and
   §10.1's phrasing for the new doc comments. Every §6 and §7 number then matched except the two in
   item 2 and 3 below.
2. **§10.1 says "38 lines"; the pasted file is 39.** 7 doc-comment lines + 1 blank + 8 blocks × 3
   lines + 7 separating blanks = 39. I wrote §10.1 byte for byte, and `wc -l src/gguf.zig` prints
   `39 src/gguf.zig` (the §6 step 1 check predicted `38 src/gguf.zig`; its `grep -c '^test {'` →
   `8` check passed). This one line is also why `loc` is 11233 rather than the predicted 11232.
3. **§3 and §6 step 3 describe `src/quant.zig` as "24 → 35 lines".** At the task base it is 20
   lines (`git show 9a1946e:src/quant.zig | wc -l` → `20`). The other two numbers in that step are
   self-consistent with 20 — 20 + 16 − 1 = 35 — and both were hit: `wc -l src/quant.zig` →
   `35 src/quant.zig` and `git diff --numstat src/quant.zig` → `16	1	src/quant.zig`.
   The doc comment therefore grew from 5 lines to 7 ("extended by two lines", as §3 says) by
   re-wrapping its last line into three, which is what produces that numstat pair.
4. `fitness/run.sh` reports `loc` 11233 against the §8 prediction of 11232 (cause: item 2). Every
   other metric in the prediction holds: `files` 25, `functions` 141, `tests` 211, `asserts` 258,
   `assert_density` 2.15, `density_functions` 120, `fn_lines_max` 48, `line_length_max` 100,
   `usize_count` 0, `allocation_sites` 3, `vacuous_asserts` 0, `history_refs` 0, `todo_count` 0,
   `parse_errors` 0, `layer_violations` 0, `import_cycles` 0, `unlisted_areas` 0,
   `alloc_untested_files` 2, `fuzz_tests` 0, `build_ok` 1, `test_ok` 1, `fmt_ok` 1,
   `inspect_real_ok` 1.

## Feedback addressed

Not applicable — round 1.

## Fitness

All gates pass (`### Fitness: all gates pass`, exit 0), and the mutation run was run with the task
base:

```
$ /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass          (all 29 rows: pass)
| tests-never-shrink | tests | 211 | no_decrease - | 210 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | - | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |

$ FITNESS_MUTATION_BASE=9a1946e784dcb592b20d6712029850b6503116ae /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
### Fitness: all gates pass
| mutation-runs | mutation_ok | 1 | == 1 | - | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 1 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | - | no | pass |
### Mutation: not applicable (no mutable src/ line changed since `9a1946e784dc`)
```

Every changed `src/` line is an `@import` string, a brace or a doc-comment line, so the mutator
planted nothing (`mutants_planted` 0, `mutants_killed` 0, `mutants_survived` 0,
`mutants_equivalent` 0) and no equivalent-mutant claim is needed — no entry was written to
`tests/equivalent_mutants.jsonl`. `zig build`, `zig build test` and `zig fmt src build.zig`
(followed by `git status --short`, which showed no reformatting) all pass.

## Concerns

- `AGENTS.md` still says "(Until T-052 lands, areas without a root file are still referenced from
  `src/main.zig`.)"; §9 leaves that sentence to a human, and it is now out of date.
- `fitness/analyzer/src/layers.zig` lists `ops` and `cli`; when those areas appear they need a root
  file in the same shape, and `grep -c '_ = @import' src/main.zig` moves from 3 to 5. Nothing in
  this task enforces that mechanically — §9 rules out a filesystem-walking test.
- The plan's §10.2–§10.4 absence is a plan-generation defect, not a tree problem: if the evaluator
  re-checks the diff against §10 verbatim, three of the four regions have no §10 text to compare
  with; they were built from §2.3/§3/§6/§7, and §6/§7's numbers come out as predicted.
