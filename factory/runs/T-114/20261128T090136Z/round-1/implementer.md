# T-114 round 1 — implementer

## Summary

The round started from `d780ca1 T-114: the plan's code, applied by the orchestrator`: the plan's
six whole-file appendices (A–F) were already in the tree, and at the start of this round I diffed
each extracted fence against its file and all six matched byte for byte. What was left was
verification and repair, and the repair was not cosmetic: the fences ship comment blocks cut
mid-sentence at the 100th column, e.g. the `testing.zig` fence lines

```
2382:/// the one the fixture never writes and `write_entry` refuses, so it is refused here too. The
2396:/// Test helper: the `fixture_specs` row written under `key`, so a test that drops or lengthens
2506:/// Test helper: the `uint32` the table itself holds under `key`, before any replacement. The two
2524:/// The whole fixture: `fixture_infos_end` rounded up to the alignment `finish` pads to. Units:
2616:/// Test helper: one row of `array_specs`, written with its elements' own width and type id. The
```

and `plan.md:2916` (`weights.zig`'s `ple_dim` field: "…The `blk.N.ple_*` tensors are `hc_dim`
wide"). I measured them as comment blocks whose last line ends without sentence punctuation: 41
such blocks in the six files at `HEAD`, 9 after this round, and those 9 are two questions ending
in `?` (`testing.zig:367,378`), two `// test-only: the writer the fixtures build with` import
labels (`weights.zig:12`, `weights_test.zig:9`), and five one-line lowercase labels that match the
trailing-comment style already in those files. Each truncated block was either completed or
shortened to end where it ends; none was deleted.

Then I re-derived the claims of every comment my edits touched, and corrected two I could not
verify: the paired-assert comment in `check_recurrent_layers` now says the two presence checks look
for different keys and both name this architecture (the sentence my first pass wrote implied only
one key is prefixed, and `key_ple_layers` is prefixed too), and `weights.zig`'s `ple_dim` field
comment keeps only the `hc_dim` fact, which lines 624–632 of that file show (`ple_key.weight`,
`ple_norm_key/query/conv.weight` and `ple_conv1d.weight` are all priced with `d.hc_dim`). The
rope-sections note now states what the code does not do ("nothing checks that sum"); a grep of
`config.zig` and `config_test.zig` finds no assert on that sum. The `get_f32` doc states the guard
it runs ("a zero, negative, NaN or infinite value is `OutOfRange`") instead of the reference's
behaviour. `testing.zig`'s `array_spec_bytes` doc keeps the arithmetic (`array_header_size_bytes`
is `4 + 8` in `src/gguf/metadata.zig:66`, which is what "the element type's 4-byte id and the
8-byte count" describes), and its `parse_fixture` doc lost the clause about a failed expectation
and its `defer`, which no fixture in this tree demonstrates.

Comment-only lines, `grep -c '^[[:space:]]*//'`, base `03291d5` → now:

```
src/model/config.zig        230 ->  106
src/model/config_test.zig   268 ->  126
src/model/testing.zig       172 ->   71
src/model/weights.zig       137 ->   66
src/model/weights_test.zig  167 ->   72
src/model.zig                 5 ->    3
total                      979 ->  444
```

No line-number citation remains, and no code line changed:

```
$ grep -cE "\.(c|cc|cpp|h|hpp|zig|py):[0-9]+" <file>
src/model/config.zig       0
src/model/config_test.zig  0
src/model/testing.zig      0
src/model/weights.zig      0
src/model/weights_test.zig 0
src/model.zig              0

$ diff <(git show 03291d5:<file> | sed -E 's#[[:space:]]*//.*##' | grep .) <(sed -E 's#[[:space:]]*//.*##' <file> | grep .)
identical src/model/config.zig
identical src/model/config_test.zig
identical src/model/testing.zig
identical src/model/weights.zig
identical src/model/weights_test.zig
identical src/model.zig
```

## Files changed

My edits (against `HEAD`, which already holds the plan's fences) touched four of the six listed
files; comment lines only, which the identity check above pins:

```
$ git diff --numstat
60	85	src/model/config.zig
27	46	src/model/config_test.zig
19	16	src/model/testing.zig
1	1	src/model/weights.zig
```

Against the task base, the whole round's product diff is the six listed files and nothing else
(`git status --short` prints ` M src/model/config.zig`, ` M src/model/config_test.zig`,
` M src/model/testing.zig`, ` M src/model/weights.zig`; `src/model/weights_test.zig` and
`src/model.zig` are unchanged from the fences the orchestrator wrote). No gate metric moved
because of an out-of-list file.

Longest line in the six files is 100 columns and `zig fmt --check` reports nothing, so no
reformatting is owed.

## Deviations from the plan

1. **The plan's fences ship truncated comments; I completed or shortened them instead of copying
   them.** Quoted above: `plan.md:2382, 2396, 2506, 2524, 2616` (Appendix C) and `plan.md:2916`
   (Appendix D). 15 blocks in `src/model/testing.zig` and 1 in `src/model/weights.zig` were
   affected; the count of blocks ending without sentence punctuation over the six files is 41 at
   `HEAD` and 9 now, and the 9 are listed in the Summary with why each is fine.
2. **The plan's §3 counts do not match the fences it ships.** §3's table says
   `config.zig 230 → 106`, `config_test.zig 268 → 129`, `testing.zig 172 → 81`,
   `weights.zig 137 → 66`, `weights_test.zig 167 → 82`, `model.zig 5 → 3`; the applied fences
   measure `131, 145, 69, 66, 72, 3` (486 lines). My edits bring every file to the §3 figure or
   under it — `106, 126, 71, 66, 72, 3`, total 444 — so both the §3 figures and the acceptance
   metric (`979 → ≤ 489`) hold. `src/model/config.zig` and `src/model/weights.zig` sit exactly on
   the §3 figure.
3. **A few plan comments were rewritten rather than shortened**, because the shortened form would
   have kept a claim I could not check: `check_recurrent_layers`'s paired asserts, `get_f32`'s
   "Both hyperparameters of this kind are positive and finite in the …", and `parse_fixture`'s
   failed-expectation/`defer` clause. Nothing was added that the plan does not ask for: no code, no
   tests, no new comment subject.

## Fitness

```
$ timeout 300 zig fmt --check src/model/ src/model.zig; echo $?     # prints no file names
fmt 0
$ timeout 600 zig build; echo $?
build 0
$ ZIG_LOCAL_CACHE_DIR="$TMPDIR/zcache" timeout 800 zig build test; echo $?
test 0
$ timeout 850 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"
fitness exit 0
### Fitness: all gates pass
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 2 | yes | pass |
| line-citations-never-grow | line_citations | 123 | no_increase - | 155 | yes | pass |
| comment-ratio | comment_ratio | 0.341 | <= 0.36 | 0.354 | yes | pass |
```

`comment_ratio` 0.354 → 0.341 and `line_citations` 155 → 123, the two metrics the task names. The
one remaining bad symbol is `src/cli/inspect.zig:134 dual_hidden_size`, a file this task does not
touch; the base has two, so `symbols-never-grow` passes.

Mutation pass, the task base as written in my prompt:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation4" 03291d57e3000f8f6e0cad6bc62057b2633479c3
mutate exit 0
### Mutation: not applicable (no src/ or tests/ line changed since `03291d57e300` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

Nothing was planted, so there is no survivor to kill and nothing is claimed in
`tests/equivalent_mutants.jsonl`: the diff changes comment lines only, and a comment line has no
input that can tell it from its mutant.

`zig build test`'s log carries the lines a passing run prints here —
`expected error.TooManyExperts, found void`, `expected 1, found 2`, one `slices differ` block, four
`usage: app inspect …` lines and one `failed command: …/test --listen=-` — and exits 0. They are
the harness self-tests at `src/model/config_test.zig:1182` (`expect_refuses` pinned by a deliberate
`expectError` failure) and the CLI usage tests, present at the base and unchanged by a comment-only
diff.

## Concerns

- `src/model/config_test.zig:180,184` and `src/model/weights_test.zig:219,390`,
  `src/model/weights.zig:412` are lowercase one-line labels without sentence punctuation ("every
  key asked for is in one of the two fixture tables", "five fields plus the PLE table"). They read
  as the base's own trailing-comment style and I left them rather than churn four more files; a
  follow-up that wants every comment block to end in a period should sweep the whole tree, not
  these five.
- The plan's truncation defect is in the appendices, so it will recur in any task that ships
  whole-file fences: a fence line wrapped at 100 columns and dropped loses its tail silently, and
  no gate reads whether a comment ends mid-sentence. A fence-level check (last line of each comment
  block ends in `.`, `?` or `:`) would catch it for ~nothing.
- `line_citations` is still 123 across the tree; this task's area is clean, and the rest sits in
  areas this round was not allowed to touch.
