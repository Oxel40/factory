# T-140 round 1 — implementer

## Summary

The four asserts that the advisory row `no-guarded-asserts` listed at the task base are deleted,
and none is replaced. Each restated, in the same block, the exact complement of the guard a few
lines above it, so the refusal it stated stays where it is enforced: in the guard, and in the
tests that feed the refused values.

At the base, from the analyzer's offender list of the run `fitness/run.sh` made on this tree
before any edit (`$TMPDIR/fitness-base.json`):

| assert | the guard it restates |
|---|---|
| `src/gguf/file.zig:138` `assert(alignment <= alignment_max);` | `:136` `if (alignment > alignment_max) return error.InvalidAlignment;` |
| `src/model/config_rules.zig:179` `assert(ple.head_count <= ple.head_offsets.len);` | `:172` `if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;` |
| `src/model/config_rules.zig:180` `assert(ple.layers < config.block_count);` | `:177` `if (ple.layers >= config.block_count) return error.PleLayerOutOfRange;` |
| `src/model/config_rules.zig:200` `assert(config.full_attention_interval != 0);` | `:199` `if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;` |

Measured after the change — `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, header line
and the rows the change moves:

```
### Fitness: all gates pass
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 4 | no | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| assertion-density | assert_density | 2.0022075055187636 | >= 2 | 2.0066079295154187 | yes | pass |
| tests-never-shrink | tests | 672 | no_decrease - | 672 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| size | loc | 34498 | track - | 34502 | no | pass |
```

The analyzer's whole vacuous list on the edited tree is empty — `jq '.vacuous'` over
`analyzer --build build.zig $(find src tests -name '*.zig')` printed `[]`.

Commands run on the shipped tree, with exit codes:

```
zig build                                  0
zig build test                             0
zig fmt --check src build.zig              0
zig build -Doptimize=ReleaseFast           0   (--prefix "$TMPDIR/zig-out")
zig build -Doptimize=ReleaseSmall          0   (--prefix "$TMPDIR/zig-out")
```

Mutation pass, exactly as the prompt gives it (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
83f9b9c4e2e4dbdb94fe0fed091ec5b36478929c`):

```
### Mutation: not applicable (no src/ or tests/ line changed since `83f9b9c4e2e4` is mutable: only
test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

Every changed line is an `assert(` line or the tail comment of one, so the tool planted nothing
and nothing survived; `mutants_planted` is null, not 0. What pins the four refusals instead is
the input each test feeds, all green in the 672-block suite:

- `src/gguf/file.zig:653` "a declared alignment that is zero, odd, or over alignment_max is
  InvalidAlignment" — `4_097`, `8_192`, `65_536`, `maxInt(u32)` each answer `InvalidAlignment`.
- `src/model/config_validate_test.zig:559` "the PLE head count is bounded by the length of the two
  arrays it indexes" — `head_count` at `ple_head_count_max` passes; 65, 100 and 66 answer
  `PleHeadCountInvalid`.
- `src/model/config_validate_test.zig:648` "the PLE layer index is bounded by block_count, at it
  and past it" — `layers = 6` and `layers = 9` against 6 blocks answer `PleLayerOutOfRange`.
- `src/model/config_validate_test.zig:297` "layer_kind names the eight-layer cycle and the
  interval that tiles it twice" — a hand-made `Config` with the interval zero asks `layer_kind` at
  layer 0 and 47 and expects `FullAttentionIntervalZero` both times.

No test was added, changed or removed; `tests` is 672 at base and 672 after.

## Files changed

```
$ git diff --numstat 83f9b9c4e2e4dbdb94fe0fed091ec5b36478929c -- src
0	1	src/gguf/file.zig
1	4	src/model/config_rules.zig
```

- `src/gguf/file.zig` — `read_alignment`: the ceiling assert deleted. Its neighbour
  `assert(alignment >= 1);` stays (the analyzer does not list it: `>= 1` is not the exact
  complement of the `== 0` guard).
- `src/model/config_rules.zig` — `validate`: the two complements deleted; `layer_kind`: the
  interval assert deleted. One line was also reworded: `validate`'s remaining
  `assert(ple.ngram_size <= ple.layer_multipliers.len);` read `// the other array these counts
  price`, and "the other array" was the deleted `head_offsets` line; it now reads
  `// the array this count indexes`. The claim is the consumer's: `src/model/config.zig:218`
  reads `get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size)`, and
  `src/ops/ple_rows.zig:25` says "`multipliers` holds `ngram_size` factors".
- `factory/runs/T-140/20261202T022005Z/plan.md` — written before the first source edit; now
  carries the build's corrections. `grep -n "Revised during the build" plan.md` prints lines
  21, 43, 81, 134, 155.

## Deviations from the plan

1. **The plan's one replacement did not ship.** plan.md §4: "`check_ple_head_ranges` — add,
   beside the assert the function already opens with,
   `assert(ple.head_count <= ple.head_vocab_sizes.len);`". It was written, measured and deleted
   again. `head_offsets: [ple_head_count_max]u64` and `head_vocab_sizes: [ple_head_count_max]u64`
   (`src/model/config_rules.zig:68,69`), and the same file's `comptime` block already holds
   `assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);` (`:75`). So the added line
   compares the same `head_count` against the same compile-time length as the assert directly
   above it: no `Ple` satisfies one and fails the other, and §4.4's shorter array cannot be
   declared at all — the `comptime` block refuses it. That is the "restatement the analyzer
   cannot see" the task forbids, one line away from the guard. plan.md:81 keeps §4.4's text with
   the measured reason for dropping it.
2. **One comment reworded, which §3 did not plan.** Same file, the `layer_multipliers` assert's
   tail comment; the deleted line was its referent. plan.md:43 records it and the two source
   lines the new wording rests on.
3. **§8's predictions, replaced by measurements.** The typed density `2.0044117647058822` matches
   neither run: the tree that still held deviation 1's assert measured `2.0044150110375276`, and
   the shipped tree measures `2.0022075055187636`. "comment-ratio … lower" measured `0.303` at
   the base and `0.303` after, no change at the three decimals the analyzer prints.
   "doc-lines-deleted … 0" measured null: the row prints `-`, and no `///` or `//!` line is in
   the diff. plan.md:155 keeps the predictions with these numbers beside them, and the fence
   holds the shipped run's `.metrics`.
4. **Nothing else.** The plan ordered no test change and none was made; the two files above are
   the whole `src/` diff, and its four deletions are exactly the row's four offenders.

## Feedback addressed

Round 1: `factory/runs/T-140/20261202T022005Z/round-1/` held no feedback file before this report
(`ls` printed nothing for that directory).

## Fitness

All gates pass — `run.sh` printed `### Fitness: all gates pass` on the shipped tree, and
`mutation-runs`/`no-surviving-mutants` print `-` for the mutation pass quoted above, which is the
"not applicable" state, not a survivor. The advisory row `no-guarded-asserts` is now 0 against a
threshold of `<= 0`, so it can be gated as-is. `assert_density` passes at
2.0022075055187636; `tests` 672; `line_length_max` 100; `comment_ratio` 0.303; `history_refs` 0;
`citations_bad` 0; `symbols_bad` 0; `line_citations` 100; `pub_undocumented` 20;
`real-model-inspect` and the three `forward-check` rows unchanged (the run's own table).

## Concerns

1. **`assert_density` is now within 0.003 of its floor.** The shipped run prints
   `assert_density 2.0022075055187636` with `density_functions 453` and `asserts 934`; the base
   printed `2.0066079295154187`, `454` and `938`. Arithmetic on those two printed numbers, not a
   measured run: one more assert out of a 5+-line function is 906/453 = 1.9999779, below the gate.
   The manifest marks that floor `Fixed: never adapts`, so the next task that deletes an assert
   has to add a real one or the gate fails. These four lines were carrying the floor, which is
   what the task says they were for.
2. **The family the matcher does not see is still there.** 60 comments in `src/` say `// Paired`
   (`grep -rn "// Paired" src/ | wc -l`), and the exact-complement rule leaves the ones that are
   one character off it: `src/model/config_rules.zig:151,152`
   `assert(ple.conv_kernel > 0); // Paired with the guard above.` and
   `assert(ple.embedding_length_per_layer_input > 0);` under `== 0` guards;
   `src/model/config_rules.zig:180` `assert(ple.head_count == derived);` under
   `if (derived != @as(u64, ple.head_count))`; `src/model/config.zig:205`
   `assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.`; and
   `src/gguf/file.zig:137` `assert(alignment >= 1);` under `if (alignment == 0)`. Deleting them
   is a sweep task with the same density problem as this one, and widening the matcher is a change
   to `fitness/`, which neither task may write. Worth queuing deliberately before the row is
   gated, or the gate is a ratchet on the exact spelling only.
3. **Where the asserts went, per function.** The analyzer's own record: `read_alignment` now holds
   1 assert over 13 lines and `validate` 2 over 22; both are counted in the average, which passes.
   No gate reads a single function.
4. **This change has no machine evidence.** The mutation pass planted nothing, because the tool
   skips every line holding `assert(`. So the round's evidence is the four named tests above, and
   the evaluator who wants a plant has to hand-plant: delete a guard rather than an assert, and
   the test that refuses the value is what should fail.
5. **A pre-existing oddity in `zig build test`'s output, not from this change.** My run printed a
   `failed command:` line carrying a panic inside `src/model/testing.zig`'s abort probe
   (`image_row_bytes`, reached from `test "a row whose bytes do not fill its dimensions is
   refused"`); the exit code was 0. The base run's `.logs.test` contains 1 `failed command` line
   and the shipped run's 0 — it appears at the base too, so the direction is not a regression, and
   I changed nothing in that area.
