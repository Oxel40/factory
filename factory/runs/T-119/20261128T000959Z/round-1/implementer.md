# T-119, round 1 — implementer

## Summary

The plan's three appendices are in the tree as committed by the orchestrator (`180cd61 T-119: the
plan's code, applied by the orchestrator`), and I confirmed they are the appendices byte for byte
before changing anything: a `difflib` comparison of each fenced block in `plan.md` against the file
it names printed

```
===  A src/model/config.zig diff lines: 0
===  B src/model/config_test.zig diff lines: 0
===  C src/model/weights.zig diff lines: 0
```

The plan's §3 is "Three files change ... Nothing else in the tree moves", and every other step of §6
is a check, so the round's work was verification, the mutation pass, and the hand plants the tool
cannot reach. `git status --short` shows nothing under the allowed product paths (only this report's
own directory): I changed no line, because nothing in the three files
was wrong and §9 forbids anything beyond the appendices. `git diff --numstat 8dfa1c5 -- src/`:

```
15	3	src/model/config.zig
90	21	src/model/config_test.zig
15	1	src/model/weights.zig
```

The change is what §4 dictates, visible in `src/model/config.zig`: the `PleHeadCountMismatch` tag
(line 46), the guard after the arrays'-length guard (

```
    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
```

lines 576–577), the one `comptime` invariant (line 218), `fn check_ple_head_ranges` without `pub`
(line 402), and the postcondition `assert(ple.head_count == derived);` (line 584).

§6 step 1 and 2's checks:

```
$ grep -c 'pub fn check_ple_head_ranges' src/model/config.zig
0
$ grep -c 'PleHeadCountMismatch' src/model/config.zig
2
$ grep -n 'check_ple_head_ranges' src/model/config_test.zig
(no output; exit 1)
$ grep -rn check_ple_head_ranges src
src/model/config.zig:205:    /// `check_ple_head_ranges` refuses a pair that does not fit the `int32` row index the gather
src/model/config.zig:214:    // the same bound: the walk in `check_ple_head_ranges` reads them at one and the same index.
src/model/config.zig:402:fn check_ple_head_ranges(ple: *const Ple) Error!void {
src/model/config.zig:579:    try check_ple_head_ranges(ple);
```

— the four lines §7 item 7 predicts, all in `config.zig`, so the task's "make it private" branch
applies and no caller outside the file can trade its assert for a panic.

Every §7 case is present in the tree: the new test `a PLE head count its two factors do not derive
is refused, and one they do is not` (5 and 7 refused; the accepted shapes `(3,3,6)`, `(2,6,6)`,
`(4,2,6)`, `(3,4,8)`; `heads_per_ngram` 0 and `maxInt(u32)` refused); `heads_per_ngram = 32` with 64
accepted, 65 and 100 and `33/66` as `PleHeadCountInvalid`; `ngram_size` 0, 1, 9 as
`PleNgramSizeInvalid` with `(2,6,6)` and `(8,3,21)` accepted; the two new junctions `head_count = 65`
→ `PleHeadCountInvalid` and `heads_per_ngram = 30` / `head_count = 64` / `layers = 6` →
`PleHeadCountMismatch`; `hand_config()` at 3, 3, 6; the rewritten
`a PLE head size past the row index is refused before that sum is taken` going through
`expect_refuses(huge, error.PleHeadRangeInvalid)` with `expectEqual(@as(u32, 6), huge.ple.head_count)`;
and in `weights.zig` the mismatch refusal through `Binder.derived()` and `fix_bind_layer` plus the
`full_heads`/`wrapped`/`at_rows` factors.

## Files changed

None by me. The three files above carry the orchestrator's commit of the appendices; the working
tree adds nothing to `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon` —
`git status --short` at report time prints only
`?? factory/runs/T-119/20261128T000959Z/round-1/`, this report. `tests/equivalent_mutants.jsonl` is untouched:
the mutation pass reported no survivor, so nothing was appended, and line 22's `check_ple_head_ranges`
sentence is still true (`validate` still calls it, `config.zig:579`).

## Deviations from the plan

None in code. Two places where plan prose describes something the applied appendices do not hold; I
changed nothing for either, because the appendices are the authority and both compile and pass.

1. §8's function-length row (`plan.md:280`) says "Appendix C adds 15 lines only inside `a PLE head
   table the config refuses is never priced` **and one doc line to the `fix_config` helper**". The
   applied diff has no `fix_config` line: every added line sits inside that one test — the
   `--unified=0` hunk headers are `@@ -1493 +1493,2 @@`, `@@ -1494,0 +1496 @@`,
   `@@ -1518,0 +1521,10 @@`, `@@ -1521,0 +1534 @@`, `@@ -1530,0 +1544 @@` — and `fix_config`'s doc
   comment (`src/model/weights.zig:941-946`) is
   byte-identical to the base. Its fixture is already consistent — `config.ple.heads_per_ngram = 2`
   (line 975) with `ngram_size` 2 and `head_count` 2 is `(2 - 1) * 2 = 2` — so no doc line was needed.
2. §6 step 8 (`plan.md:179`) says `app inspect` "prints the same PLE counts the base prints --
   `ngram_size 4`, `heads_per_ngram 3`, `head_count 9`". I did not verify those three numbers: the
   artifact the gate compares against holds no PLE fields at all —
   `grep -in 'ngram\|heads_per' fitness/holistic/inspect.expected` exits 1 over its 41 lines. What
   the acceptance does have is `inspect_real_ok = 1`, i.e. the real pair's `inspect` output equals
   that file byte for byte, and `from_metadata` runs the changed function
   (`src/model/config.zig:307: try validate(&config); // the one place a `Config`'s counts are bounded`)
   before `inspect` prints anything: a PLE set the new guard refuses would have stopped the command.

## Feedback addressed

Not applicable — round 1.

## Fitness

`zig build` exit 0; `zig build test` exit 0 (its log's
`expected error.TooManyExperts, found void` / `slices differ` lines are the deliberate
helper-pin output of `config_test.zig:1301-1305`, which reads the returned `anyerror!void` and
expects `error.TestExpectedError`); `timeout 200 zig fmt --check src build.zig` exit 0;
`awk 'length > 100'` over the three changed files prints nothing.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` exit 0 — 39 metric rows (41 table lines with
header and separator), every one `pass`, and the first line of its report is
`### Fitness: all gates pass`:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 69 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.133116883116883 | >= 2 | 2.1298701298701297 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 537 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 2 | no_increase - | - | yes | pass |
| line-citations-never-grow | line_citations | 347 | no_increase - | - | yes | pass |
| comment-ratio | comment_ratio | 0.373 | <= 0.38 | - | yes | pass |
| fuzz-coverage | fuzz_edges | 868 | track - | 844 | no | pass |
| size | loc | 29014 | track - | 28919 | no | pass |
```

The values match §8's `fitness-prediction` block exactly except the advisory `fuzz_edges`: two runs
of the same tree printed 845 and then 868, and `diff` of the two reports prints only those two lines (the other 38 rows are identical), which is the
cache-warmth noise §8 names. The two `symbols_bad` hits are the pre-existing
`src/cli/inspect.zig:134 dual_hidden_size` and `src/model/testing.zig:248 ple_n_head`.

Mutation pass, run once over the changed lines against the task base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" 8dfa1c526b2158b0f3c817e91cec77d90973ccbe
### Mutation: 5 of 5 mutants killed (lines changed since `8dfa1c526b21`)

0 did not compile and count for nothing; 5 s.

No mutant survived.
```

`mutation2.json`: `mutants_generated 5, mutants_planted 5, mutants_killed 5, mutants_survived 0,
mutants_equivalent 0, mutants_invalid 0, mutation_score 1`. The five, regenerated read-only with the
pass's own generation step over the same changed lines —
`$HOME/.local/state/factory/analyzer/bin/analyzer --mutants <file> <changed line numbers>`, where
`config_test.zig` has 90 changed lines and `weights.zig` 15 and both print nothing, because the
analyzer plants no mutant inside a `test` block:

```
{"line":576,"operator":"arithmetic","original":null,"text":"    const derived: u64 = @as(u64, ple.ngram_size + 1) * @as(u64, ple.heads_per_ngram);"}
{"line":576,"operator":"operand","original":null,"text":"    const derived: u64 = @as(u64, ple.ngram_size) * @as(u64, ple.heads_per_ngram);"}
{"line":576,"operator":"arithmetic","original":null,"text":"    const derived: u64 = @as(u64, ple.ngram_size - 1) / @as(u64, ple.heads_per_ngram);"}
{"line":577,"operator":"negate","original":null,"text":"    if (derived == @as(u64, ple.head_count)) return error.PleHeadCountMismatch;"}
{"line":577,"operator":"guard-delete","original":null,"text":"    if (derived != @as(u64, ple.head_count)) {}"}
```

The operators plant no comparison-weakening and no narrowing change, so I planted the two variants
§7 item 10 claims and §7 item 1 relies on, in a copy of the tree under `$TMPDIR/plant` (never in the
worktree), one `zig build test` each:

- `const derived: u32 = @as(u32, ple.ngram_size - 1) * ple.heads_per_ngram;` (the widening removed)
  — `zig build test` exit 1, `grep -c 'panic: integer overflow'` → `1`, named:
  `error: 'model.config_test.test.a PLE head count its two factors do not derive is refused, and one they do is not' terminated with signal ABRT`.
  That is the `heads_per_ngram = maxInt(u32)` case making the widening load-bearing.
- `@as(u64, ple.heads_per_ngram - 1) * @as(u64, ple.ngram_size)` (factors swapped) — exit 1, 26
  failing test lines, matching §7 item 10's "26 failures".
- the new guard moved *above* the arrays'-length guard (a reorder, not an operator) — exit 1, 4
  failing test lines: `the PLE guards refuse each other's neighbour, in the order validate runs them`,
  `the PLE head count is bounded by the length of the two arrays it indexes`,
  `a hand-assembled Config passes validate, and the refusal helper reports another error`, and
  `weights.test.a PLE head table the config refuses is never priced`. The order the task fixes at
  both ends is pinned by an input on each side of the new guard.

## Concerns

- `assert(ple.head_count == derived);` (`config.zig:584`) is a postcondition of a value the guard
  four lines above has already forced, so no input can make it fire and `mutate.sh` plants nothing
  inside `assert(`: deleting that line leaves `zig build test` green. §4.3's justification (a
  rewritten comparison while the code below keeps indexing by `head_count`) is an argument about an
  edit, not something a fixture pins. If a later round hand-deletes it and calls it equivalent, that
  reading is honest; what the tests really pin is the guard's operand, width and place (the plants
  above).
- The `pub` → private change on `check_ple_head_ranges` alters no behaviour a test can see, and the
  pass reported no mutant there — I appended no claim to `tests/equivalent_mutants.jsonl`. Should
  the round's run report one for those lines, it is an equivalent on its face, as §7 item 10 says.
- Nothing in the tree states the real model's three PLE counts, and `app inspect` prints none of
  them, so the real-model half of the acceptance rests on `inspect_real_ok = 1` plus
  `from_metadata`'s `try validate(&config)`. If a future task wants those counts pinned as data,
  they belong in `fitness/holistic/inspect.expected`, which this change does not touch.
