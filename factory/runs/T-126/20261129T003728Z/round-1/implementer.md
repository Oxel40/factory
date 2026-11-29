# T-126 round 1 — implementer

## Summary

The four files the plan dictates were already in the tree (`2f3abbc`). I did not write them again: I
checked each one against the task base with the plan's own `awk` cut (so nothing was retyped),
fixed the one gap I found, and re-ran every gate. My diff is two deleted lines.

The split is byte-identical to the base. Cut of `git show dbbacd9:src/model/config_test.zig`
(1,446 lines) at §4's ranges, exactly as §6 step 2 spells it:

```
  762 t126-cut/moved.zig
  624 t126-cut/kept.zig
   11 t126-cut/helpers.zig
```

```
$ diff t126-cut/moved.zig <(tail -n +30 src/model/config_validate_test.zig)
0a1
>
440a442,443
> /// Test helper: a `Config` written field by field and already accepted by `validate`;
> /// the blocks below refuse it by breaking its relations and bounds.
480a484
> /// Test helper: asserts that `validate` refuses `config` with `expected`.
$ diff t126-cut/kept.zig <(tail -n +42 src/model/config_test.zig)
624d623
<            # base 1124, the blank line zig fmt drops at EOF
```

Only the 3 `/// Test helper:` lines and the two blanks. No test body, assertion, helper body, test
name or in-block comment differs from the base, and `testing.zig`'s two new `pub fn` hold the base's
11 helper lines verbatim (signatures only gained `pub`).

Counts and §7's lists:

```
$ wc -l src/model/config_test.zig src/model/config_validate_test.zig
  664 src/model/config_test.zig
  795 src/model/config_validate_test.zig
$ grep -c '^test "' src/model/config_test.zig src/model/config_validate_test.zig
src/model/config_test.zig:25
src/model/config_validate_test.zig:29
$ grep -h '^test "' src/model/config*_test.zig | sort | uniq -d      # prints nothing
plan kept 25 actual kept 25 -> same names, same order: True
plan moved 29 actual moved 29 -> same names, same order: True
base blocks 54  union == base set: True  dupes: 0
```

Both files are under 900 lines; 25 + 29 = the base's 54 names, none twice.

The split is test-neutral. Cold (`ZIG_LOCAL_CACHE_DIR` fresh) `zig build test` logs of the base tree
and of this tree, normalized for cache paths, seeds and artifact hashes, and sorted (the binaries run
in parallel, so ordering is not stable):

```
$ wc -l test-base.log test-final-cold.log      # 128 and 128
$ grep -c 'failed command:' …                  # 11 and 11 (the base's own noise)
$ diff <(sort n-base2.log) <(sort n-final.log) # prints nothing; exit 0
```

The 11 `failed command:` lines and the prints under them (`expected error.TooManyExperts, found
void`, the `a`/`b` slice diff, the `usage: app …` lines) are the base's: identical text in both logs.
The main test binary runs 374 tests in both trees — measured by planting one false assert in each
tree's own copy: base copy `370 pass, 4 fail (374 total)`, this tree `373 pass, 1 fail (374 total)`.

The moved blocks really run: with `12` → `13` in the moved file's
`is_full_attention is true for layers 3, 7, ... 47 of the real model`, the build fails —

```
error: 'model.config_validate_test.test.is_full_attention is true for layers 3, 7, ... 47 of the real model' failed:
       expected 13, found 12
       …/t126-probe/src/model/config_validate_test.zig:144:5
Build Summary: 27/29 steps succeeded (1 failed); 373/374 tests passed (1 failed)
```

Mutation. The pass my prompt gives, run twice (before and after my edit), prints what §6 step 10
predicted — it plants nothing because every changed line is a declaration, a comment, or a body
inside a `test` block or a `/// Test helper` function:

```
### Mutation: not applicable (no src/ or tests/ line changed since `dbbacd97d4fe` is mutable: only
test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

With `FITNESS_MUTATION_BASE=dbbacd9` the same pass runs inside `run.sh` and reports
`mutants_generated: 0, mutants_planted: 0, mutants_survived: 0, mutation_score: null`; the two rows
carry `vacuous: no mutant planted`. No survivor appeared, so I wrote no claim in
`tests/equivalent_mutants.jsonl` (§7 item 8 allows one per survivor only).

Since that leaves task.md's "the mutation score of `src/model/config.zig` does not fall" unmeasured
by the tool, I hand-planted product mutants in `src/model/config.zig` in `$TMPDIR` copies of this
tree (the tool reaches no line of a test-only diff, so these are the only way to ask the question).
Every one is killed, by name:

| plant in `config.zig` | killed by |
|---|---|
| `size == 0 or …` → `false or …` (head-pair guard) | `model.config_validate_test` `a PLE layer index names a layer of this model…`, `a head's offset and row count fit…`, `a PLE head pair is bounded before its sum…` |
| `ngram_size > ple_ngram_size_max` → `>=` | `model.config_validate_test` `the n-gram size is refused outside 2..8…` |
| `injects_ple`: `layer == config.ple.layers` → `<=` | `model.config_validate_test` `injects_ple names exactly the layer…`, `a hand-assembled Config passes validate…` (+ `model.weights_test`) |
| delete `@memset(out[count..], 0);` in `get_int_array` | `model.config_test` `an array read zeroes the caller's slots past the elements the file holds` |
| `widened > maxInt(u32)` → `>=` in `get_u32` | 4 tests: `model.config_test` `an integer value no u32 holds is OutOfRange…`, `an integer key is accepted in every GGUF integer type`, `model.config_validate_test` `expert_used_count may equal expert_count…`, `the head count is derived and bounded…` |
| `if (!(number > 0.0) …)` → `if (number < 0.0 …)` in `get_f32` | `Build Summary: … 373/374 tests passed (1 crashed)` — the paired `assert(number > 0.0)` panics |
| architecture guard → `if (false)` | `Build Summary: … 372/374 tests passed (2 crashed)` |

(An eighth plant, `array.count != count` → `array.count > count`, did not compile — an invalid
mutant, not a kill. All 7 valid plants made `zig build test` exit 1.)

## Files changed

- `src/model/config_test.zig` — my only edit, 2 lines deleted:
  `const Fixture = model_testing.Fixture;` and `const array_specs = model_testing.array_specs;`.
  Neither names anything in the file. `Fixture`'s only two uses in the base were the two helper
  bodies the plan moves to `testing.zig`:
  ```
  $ grep -n '\bFixture\b' t126-cut/base.zig
  35:const Fixture = model_testing.Fixture;
  566:fn config_of(fixture: Fixture) !Config {
  573:fn expect_config_error(fixture: Fixture, expected: Error) !void {
  $ grep -n '\barray_specs\b' t126-cut/base.zig
  41:const array_specs = model_testing.array_specs;      # nothing else in the base file
  ```
  `write_array_entry` stays: line 526 of the kept text names it in a comment, as the base did.
- `src/model/config_validate_test.zig`, `src/model/testing.zig`, `src/model.zig` — unchanged by me;
  verified as the plan's Appendices A, C, D (§3's `+795`, `+17`, `+1` all match
  `git diff --numstat dbbacd9 HEAD`).

## Deviations from the plan

1. Appendix B keeps the two alias lines above; §2's rule is "an alias no line of that file names is
   dropped", and §3's enumeration ("minus the 8 aliases (`Error`, `Layer_kind`, `injects_ple`,
   `layer_kind`, `is_full_attention`, `validate`, `ple_head_count_max`, `ple_head_range_max`)")
   misses them — §2's rule makes it 10, not 8. I followed the rule and deleted them, since `Fixture`
   goes dead *because of this move* and a dead alias pins nothing. Consequences, all measured:
   `wc -l src/model/config_test.zig` prints `664`, not §3's `666`; §6 step 7's byte-identity check
   reads `tail -n +42`, not `+44`, and prints only the trailing blank line (pasted above); `loc`
   measures `27338` against the `fitness-prediction` block's `27340` (a tracked row, not a gate). No
   test, assertion, helper body or comment is involved.

## Feedback addressed

Round 1 — no feedback file.

## Fitness

`zig build` exit 0. `zig build test` exit 0 (and exit 1 when I broke an assert, pasted above).
`zig fmt src build.zig` changed nothing; `zig fmt --check src build.zig` is clean. The prompt's
runner and the mutation pass:

```
$ /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"                        # exit 0
### Fitness: all gates pass
$ FITNESS_MUTATION_BASE=dbbacd9… /home/erik/factory/fitness/run.sh . …          # exit 0
### Fitness: all gates pass
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | … | pass |   | no-import-cycles | import_cycles | 0 | … | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| comment-ratio | comment_ratio | 0.326 | <= 0.33 | 0.326 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 110 | no_increase - | 110 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |  | golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | vacuous: no mutant planted |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | vacuous: no mutant planted |
| size | loc | 27338 | track - | 27306 | no | pass |
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
      "$TMPDIR/mutation" dbbacd97d4fe3c52324bc34b86abed237ad2a7ad                # exit 0
### Mutation: not applicable (…only test blocks, `comptime` blocks, `/// Test helper` bodies,
### declarations and asserts changed)
```

Every gate passes, including the two mutation gates (`mutation_ok 1`, `mutants_survived 0`, the
latter marked vacuous). `fuzz_edges` measured 844 here against the prediction's 877 — tracked, not
gated, and §8 says so (it moved 866 → 877 between two of the plan's own runs). No scratch probe, cut
piece or artifact is in the tree: `git status --short` prints only `M src/model/config_test.zig`.

## Concerns

- task.md's "the mutation score of `src/model/config.zig` does not fall" is **not measured by the
  tool this round**: with a test-only diff the pass plants nothing (`mutants_generated: 0`,
  `mutation_score: null`). The hand-plant table in the Summary is the evidence I have, and it says
  the moved tests kill the guards they were moved with. `fitness/mutate.sh` can name files, which per
  §8 plants the single `fixture_buffer_bytes` mutant already claimed at
  `tests/equivalent_mutants.jsonl:21` — I did **not** run that pass, since each mutant costs a whole
  `zig build test`; `not run`.
- `src/model/config_test.zig`'s `//!` header is base text the plan chose to keep (§2). Of the 25
  blocks it now describes, one names no fixture-building helper at all —
  `row i of `key_reads` names field i of `Config`, and the fixture holds every key` — measured over
  the kept blocks. It is a looser claim than the file's contents, not a false one about a moved
  block; I changed nothing, and a follow-up that rewords it is a valid fix.
- Pre-existing, untouched: `src/cli/inspect.zig:134 dual_hidden_size` is still the one bad cited
  name (`symbols_bad: 1`, `no_increase` passes). It is the base's, not this diff's.
