PLAN
## T-140: Replace the asserts that restate a guard

# Plan for T-140 (base 83f9b9c4e2e4dbdb94fe0fed091ec5b36478929c)

## 1. Goal

Remove the four asserts the advisory row `no-guarded-asserts` lists on the task base, so the row
reads 0 and the humans can turn it into a gate, without letting `assert_density` fall under 2.

## 2. Assumptions

- The row's four offenders are the whole task. Measured by the analyzer's own list on the base
  tree (`$TMPDIR/fitness-base.json` run, offender list under `no-guarded-asserts`):
  `src/gguf/file.zig:138`, `src/model/config_rules.zig:179`, `:180`, `:200`. Nothing else in
  `src/`, `tests/` or `bench/` (there is no `bench/`) is classified `guarded`.
- Deletion is a sanctioned answer ("delete it, or replace it"). For three of the four the only
  replacement left would be the guard's own condition with its operands reworded, which the task
  forbids, so they are deleted. The fourth is *moved* to where the fact is consumed.

  Revised during the build: all four are deleted, and none is replaced. The replacement §4.4
  designed was written and then dropped -- see the note there for the measured reason. What each
  deleted assert stated is still stated where it is used: `check_ple_head_ranges` keeps its own
  precondition at `src/model/config_rules.zig:125`, and every refusal the four rested on is
  stated by its guard and pinned by the tests §7 names.
- Asserts that look like complements but are not exact ones stay alone: the task's scope is what
  the row lists, and removing them would breach the density floor. They are
  `check_ple_lengths`'s two `> 0` asserts (`config_rules.zig:151,152`, under a `== 0` guard) and
  `read_alignment`'s `assert(alignment >= 1)` (`file.zig:137`, under an `== 0` guard).
- No test changes: deleting an assert cannot make a test fail, and no test drives these panics
  (grep for `expectCrash` in `tests/` and `src/` finds none). `tests` keeps its base value, which
  is what `tests-never-shrink` needs.
- Product behaviour is unchanged: removing an assert that can never fire removes no refusal, in
  any optimize mode.

## 3. Files

- `src/gguf/file.zig` — `read_alignment`: the ceiling assert (line 138) goes.
- `src/model/config_rules.zig` — `validate`: the two exact complements (179, 180) go;
  `layer_kind`: the interval assert (200) goes; `check_ple_head_ranges`: the missing twin of the
  precondition its own comment already claims is added.

  Revised during the build: one trailing comment goes with assert 179. `validate`'s
  `assert(ple.ngram_size <= ple.layer_multipliers.len);` read `// the other array these counts
  price`, and "the other array" was 179's `head_offsets`; with 179 gone the phrase names nothing,
  so it now reads `// the array this count indexes` -- `src/model/config.zig:218` reads
  `get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size)`, so that count does
  index that array.

No other file changes: `tests/`, `build.zig` and `fitness/` are untouched.

## 4. Design

No type, signature, constant or limit changes. The five edits, and what each site keeps:

1. `read_alignment` — delete `assert(alignment <= alignment_max);`. The guard
   `if (alignment > alignment_max) return error.InvalidAlignment;` three lines above returns on
   every value that fails it, so the assert is that guard's complement. The ceiling stays stated
   by the guard and pinned by input (see §7). Nothing replaces it: every other fact about the
   returned value (`>= 1`, a power of two) is a guard condition in another spelling.
2. `validate` — delete `assert(ple.head_count <= ple.head_offsets.len);`: the guard
   `if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;` already
   returned on every count over that length. The fact does not disappear; it moves to 4.
3. `validate` — delete `assert(ple.layers < config.block_count);`, the complement of
   `if (ple.layers >= config.block_count) return error.PleLayerOutOfRange;`. No replacement
   states a postcondition the guards do not already: whatever reaches the end of `validate` has
   refused every value such an assert could report.
4. `check_ple_head_ranges` — add, beside the assert the function already opens with,
   `assert(ple.head_count <= ple.head_vocab_sizes.len);`. This is the replacement for 2, in the
   "precondition its caller must keep" form: the loop below walks **both** per-head arrays to
   `ple.head_count`, the comment above already says the count "is bounded by the two fields' own
   length", and only one field is asserted. What makes it fire: `Ple.head_vocab_sizes` declared
   under a shorter cap than `Ple.head_offsets` with a hand-built `Ple` whose `head_count` sits
   between the two lengths -- `validate`'s guard names only `head_offsets.len`, so it passes and
   the loop reads past the end of the shorter array. It also fires for a caller that reaches this
   loop without `validate` having run, which is what the existing twin at the same place is for.
5. `layer_kind` — delete `assert(config.full_attention_interval != 0);`. The guard one line above
   answers `FullAttentionIntervalZero` for exactly the false case; the doc comment states the
   refusal and a test pins it.

   Revised during the build (item 4): the added precondition was written, measured, and deleted
   again. `Ple.head_offsets` and `Ple.head_vocab_sizes` are declared with the same bound --
   `head_offsets: [ple_head_count_max]u64` and `head_vocab_sizes: [ple_head_count_max]u64`
   (`src/model/config_rules.zig:68,69`) -- and that file's own `comptime` block already states
   `assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);` (:75). So
   `head_count <= ple.head_vocab_sizes.len` is the same comparison as the assert one line above
   it, on the same `head_count`, against the same compile-time length: no `Ple` can satisfy the
   one and fail the other, the shorter array of §4.4's story cannot be declared at all, and a
   caller that skipped `validate` trips the assert above first. That is the restatement the task
   forbids, just placed where the analyzer's same-block walk cannot see it, so it went.

Invariant the change keeps: no `if (cond) return ...;` in the tree is followed, in the same block,
by the assert of its exact complement.

## 5. Template

`src/model/config_rules.zig:check_ple_head_ranges` -- the new precondition is a second copy of
the assert that function already opens with, written the same way, under the comment that already
covers both fields.

## 6. Steps

1. Delete `file.zig:138`. Check: `zig build test` exit 0.
2. Delete `config_rules.zig:179`, `:180`, `:200`; add the twin precondition in
   `check_ple_head_ranges`. Check: `zig build test` exit 0.
3. Re-run the analyzer on the edited tree: its `vacuous` list holds 0 entries of any shape (the
   new assert must not read as `restated_assignment`, `own_definition` or `comptime_twin`),
   `guarded_asserts` is 0, and `assert_density >= 2`.
4. `zig fmt src build.zig`, then `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, then
   `fitness/mutate.sh` against the task base.

## 7. Tests

No test is added, changed or removed: the deleted statements are unreachable by input, so no input
can tell the change from its absence. What each one protected stays pinned by an existing test,
and each stays green in the run at step 2:

- The alignment ceiling: "a declared alignment that is zero, odd, or over alignment_max is
  InvalidAlignment" (`src/gguf/file.zig`) feeds `4_097`, `8_192`, `65_536` and `maxInt(u32)` and
  expects `InvalidAlignment` for each; that is the ceiling pinned by input, not by the deleted
  assert.
- `head_count` over the two PLE arrays: "the PLE head count is bounded by the length of the two
  arrays it indexes" (`src/model/config_validate_test.zig:559`) accepts `head_count` at
  `ple_head_count_max` and refuses 65, 100 and 66 with `PleHeadCountInvalid`.
- `ple.layers` at or past `block_count`: "the PLE layer index is bounded by block_count, at it and
  past it" (same file, `:648`) refuses `layers = 6` and `layers = 9` against 6 blocks.
- `full_attention_interval == 0`: "layer_kind names the eight-layer cycle and the interval that
  tiles it twice" (same file, `:297`) asks `layer_kind` of a hand-made `Config` with the interval
  zero at layer 0 and at 47 and expects `FullAttentionIntervalZero` both times.
- Negative space for the added precondition: while `validate` runs first no input reaches it, and
  it is stated as a precondition of the loop, not as a postcondition of a refusal; its twin at
  the same place has the same shape and the analyzer leaves both alone.

  Revised during the build: there is no added assert, so this case does not exist. The negative
  space the shipped change has to hold is the four refusals above: each stays refused by its
  guard after the assert that restated it is gone, and `zig build test` exit 0 over the 672 test
  blocks of the tree says so.

## 8. Fitness risks

Rows the change can move. Base column from `/home/erik/factory/fitness/run.sh` on this tree at
the task base; "after" is what the change predicts, and step 3 measures it.

| id (op, gate) | base | after |
|---|---|---|
| no-guarded-asserts (`guarded_asserts <= 0`, advisory) | 4 | 0 |
| assertion-density (`assert_density >= 2`, gate, fixed) | 2.0066079295154187 | predicted 2.0044117647058822 |
| no-vacuous-asserts (`vacuous_asserts <= 0`, gate) | 0 | 0 |
| tests-never-shrink (`tests no_decrease`, gate) | 672 | 672 |
| comment-ratio (`comment_ratio <= 0.307`, gate) | 0.303 | lower: 3 of the 4 deleted lines carry a trailing comment |
| no-history-comments / citations-bad / symbols / line-citations | 0 / 0 / 0 / 100 | unchanged |
| no-surviving-mutants (`mutants_survived <= 0`, gate) | 0 survived of 7 planted (base diff) | 0: the tool plants nothing on a line holding `assert(` (fitness/analyzer/src/mutants.zig doc comment) and every changed line is one |
| doc-lines-deleted (advisory) | null at base | null: the row prints `-` unless `FITNESS_MUTATION_BASE` is set, and no `///` or `//!` line is in the diff |

Revised during the build: the measured values. `/home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness"` on the intermediate tree -- the one that still held §4.4's added precondition
-- printed `assert_density 2.0044150110375276`; on the shipped tree it prints
`assert_density 2.0022075055187636` against the base's `2.0066079295154187`, with
`density_functions 454 -> 453` and `asserts 938 -> 934` from the same two runs, and
`guarded_asserts 0` and `vacuous_asserts 0`. Every gate passed on the shipped tree. The typed
prediction above reproduces neither measured float; the fence below holds the shipped run's
`.metrics`. `comment_ratio` printed `0.303` at the base and `0.303` after, so the "lower" in the
row did not show at the three decimals the analyzer prints. The mutation row measured as
`mutation: not applicable (no src/ or tests/ line changed since `83f9b9c4e2e4` is mutable: only
test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)`, so
`mutants_planted` is null rather than 0, and the two shipping modes built clean
(`zig build -Doptimize=ReleaseFast` and `-Doptimize=ReleaseSmall`, exit 0 each).

The density row is the risk: the base sits 0.0066 above the floor. Deleting `layer_kind`'s assert
also takes that function below the 5-line threshold that puts it in the count at all, so it
leaves both the numerator and the denominator; the added precondition puts one assert back. Both
numbers go in the fence below, pasted from the run.

```fitness-prediction
{"files":77,"functions":557,"tests":672,"loc":34498,"fn_lines_max":65,"line_length_max":100,"asserts":934,"assert_density":2.0022075055187636,"density_functions":453,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":841,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.303,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":0.010235526084745088,"forward_routes_matched":0}
```

## 9. Out of scope

- Making `no-guarded-asserts` a gate: `fitness/manifest.json` is not a path this task may write,
  and the task says the humans do it after this one.
- The near-miss asserts the analyzer leaves unflagged (`check_ple_lengths`'s two `> 0` asserts,
  `read_alignment`'s `assert(alignment >= 1)`, `validate`'s `assert(ple.head_count == derived)`):
  not in the row, and removing them would take `assert_density` under 2.
- Widening the analyzer's complement matching to catch reworded restatements: that is the
  instrument, not the product.
