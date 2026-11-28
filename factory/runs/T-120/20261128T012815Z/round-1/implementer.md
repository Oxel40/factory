# T-120 round 1 — implementer

## Summary

The orchestrator's commit `9d2b038` ("T-120: the plan's code, applied by the orchestrator") already
held Appendix A and Appendix B verbatim: `src/model/weights.zig` 747 lines, `src/model/weights_test.zig`
878 lines, `src/model.zig` +1 line. What was left, and what I did:

1. **Checked that the move is a move.** The fixture/test tail of `weights_test.zig` is byte-identical
   to the base tail; every comment line the base holds is still held by the two new files (only
   additions in the sorted comment diff); every priced quantity in `derived` is still priced exactly
   once, in five `price_*` steps; and the `bind_*` region differs from the base only by the
   `bind_ple_table` extraction. Paste of that check is below.
2. **Repaired two plan-dictated comments that state facts the code refutes**, and **restored one
   moved comment Appendix A had reworded** (Deviations 1–3; the three edits are the whole `src/`
   change: `git diff --numstat` → `6 6 src/model/weights.zig`).
3. **Appended the two equivalent-mutant claims §7 item 9 asks for** (the only other change:
   `2 0 tests/equivalent_mutants.jsonl`). The mutation pass planted 19 mutants on the three changed
   files, killed 17, and reported exactly two `limit` survivors, on `fix_eval_branch_quota` and
   `fix_data_bytes` — both measured in a `$TMPDIR` copy before claiming.
4. **Ran every §6 verification step** against the prompt's task base `88a674423b95…`
   (§6 step 8's own hash `88280945` is not an object in this repository — Deviation 5), and re-ran
   the gates and the mutation pass after the last edit.

Key measurements, all pasted from this session:

```
$ zig build; echo $?                       -> 0
$ zig build test; echo $?                  -> 0
$ zig test src/main.zig                    -> All 374 tests passed.        (base tree: same)
$ zig fmt --check src build.zig; echo $?   -> 0
$ fitness/run.sh . $TMPDIR/fitness3        -> ### Fitness: all gates pass
$ mutate.sh . $TMPDIR/mutation3 88a6744…   -> ### Mutation: 17 of 19 mutants killed
                                             2 did not compile and count for nothing; 18 s.
                                             No mutant survived.
```

The move-and-split evidence (comments stripped, blank lines dropped, sorted, so only content shows):

```
# derived + the five price steps: same 28 statements, regrouped
base derived body lines: 35 | new price_* lines: 34
the only differences: the five `const config: *const Config = self.config;` lines the new
steps each need, the five `try self.price_*(&out);` calls, and the moved comment lines.

# bind_model .. bind_ple_mix: the only change is bind_ple_table
$ diff base-bind.txt new-bind.txt
178a179
> const ple_table: ?Tensor = try self.bind_ple_table(&d);
191a193
> fn bind_ple_table(self: *Binder, d: *const Derived) Error!?Tensor {
194c196
< if (self.config.ple.head_count != 0) { // the config says whether there is a table
---
> if (self.config.ple.head_count == 0) return null; // the config says whether one exists
224d225
< ple_table = try self.require_rows(
233a235
> return try self.require_rows(
236d237
< var ple_table: ?Tensor = null;
```

The base's own `// the config says whether there is a table` could not survive the inverted guard
verbatim; the sentence is the same fact about the same value (`head_count`), so that rewording was
left as Appendix A wrote it.

The moved fixture helpers are still comptime-only: no `fix_*` name appears in the product
(`grep -c 'fix_' src/model/weights.zig` → 0), and the product holds no `test` block
(`grep -c '^test \|test "' src/model/weights.zig` → 0). Both files' test-block counts: base 11,
new 11, same names in the same order.

Real-model check (§6 step 9): the changed tree's `app inspect` output is byte-identical to the base
tree's and to the committed expectation:

```
$ diff $TMPDIR/inspect-base-1.txt $TMPDIR/inspect-work-1.txt && echo IDENTICAL
IDENTICAL (41 lines)
$ cmp fitness/holistic/inspect.expected $TMPDIR/inspect-work-1.txt && echo matches
matches fitness/holistic/inspect.expected
$ head -3 $TMPDIR/inspect-work-1.txt
architecture = qwen4exp
shard_count = 2
tensor_count = 1224
```

No function in `src/model/weights.zig` exceeds 50 lines (analyzer, `.lines`): `bind_ffn 50`,
`bind_model 48`, `bind_attention 42`, `derived 37`, `bind_hc 35`, `bind_layer 32`,
`bind_delta_net 32`, `lookup 27`, `bind_ple_mix 20`, `refuse 19`, `price_attention 15`, `price_ple 12`.

## Files changed

```
$ git diff --numstat 88a674423b9531adb63c50f0dd4c5d814cd1fd4e
2	0	factory/runs/T-120/20261128T012815Z/orchestrator.md   (orchestrator's)
1892	0	factory/runs/T-120/20261128T012815Z/plan.md          (orchestrator's)
20	0	factory/runs/T-120/20261128T012815Z/task.md           (orchestrator's)
1	0	src/model.zig                                          (Appendix B, orchestrator's)
62	872	src/model/weights.zig                                (Appendix A + my 3 comment edits)
878	0	src/model/weights_test.zig                           (Appendix A, orchestrator's)
2	0	tests/equivalent_mutants.jsonl                          (mine, appended)
```

- `src/model/weights.zig` — my three comment edits only (doc of `price_stream`, doc of
  `bind_ple_table`, the moved PLE block comment restored to the base text). No code line of mine.
- `tests/equivalent_mutants.jsonl` — two appended claim lines for the two `limit` survivors, each
  naming `src/model/weights_test.zig`; the base's older claims naming `src/model/weights.zig` were
  left alone (`wc -l` 22 → 24).
- `src/model/weights_test.zig`, `src/model.zig` — untouched by me; already correct.

## Deviations from the plan

1. **Appendix A's `bind_ple_table` doc comment states a false equivalence; I replaced it.** The
   fence shipped `/// … null exactly when the config declares no PLE block, the same condition that
   makes `Layer.ple` null.` The condition for `Layer.ple` is not the same one — `bind_layer` prices
   its PLE half on two conjuncts:
   ```
   const ple_present: bool = self.config.ple.head_count != 0 and
       model_config.injects_ple(self.config, layer);
   ```
   so `Layer.ple` is null for a config that does declare a PLE block at a block that injects
   nothing. The doc now says only what the two-line function says: `null exactly when
   `config.ple.head_count` is 0.`
2. **Appendix A's `price_stream` doc comment mis-names a product; I replaced it.** It shipped
   `/// The residual stream's width and the hyper-connection mix's two counts and their product.`,
   but the product that step prices is `out.hc_dim = try product(out.hc, out.n_embd)` — the count
   times the *stream width*, not a product of the two counts (`hc_lr` is never multiplied out in
   this step). The file's own `Derived` doc already says `hc_dim` is
   `hyper_connection_count * embedding_length`, so the new wording is
   "The residual stream's width, the hyper-connection mix's count and low rank, and `hc_dim`, that
   count times the stream width."
3. **One moved comment had been reworded, not just moved; I restored the base text.** task.md asks
   that comments which move stay as they are. Appendix A re-wrapped the PLE block comment and ended
   it "`dimension_range` refuses a dimension of none" where the base reads
   "refuses a dimension of no elements" (the guard is `if (value < 1 …)`). The base's three lines are
   back verbatim; their widths measured 95, 92, 96 columns, so `line_length_max` is unaffected.
4. **§7 lists 12 test names and says "The 11 test blocks move unchanged"; 6 of those names exist
   nowhere in the repository.** `git grep -c` at the task base for
   `every model-level name is required`, `the layer kinds decide`, `the full-attention block carries`,
   `the dimensions that may reach`, `a conv window of exactly`, `the PLE row count prices` prints no
   file at all. The 11 blocks that did move, in file order:
   `the model's own tensors bind, and the views are priced rather than read`;
   `a name the file does not hold is refused, and the trace names it`;
   `a stored shape that disagrees with the config's price is refused`;
   `a tied output binds token_embd twice and says so`;
   `a config with no PLE heads binds no per-layer table`;
   `PLE injected at a full-attention layer is refused before any name is looked up`;
   `the PLE mix of the injected block binds whole`;
   `a config that prices a dimension of no elements is refused`;
   `a config that prices a dimension no tensor can hold is refused`;
   `a PLE block of no taps or no width is refused before it is priced at zero`;
   `a PLE head table the config refuses is never priced`.
   §7 also says "New tests: none" and §9 forbids adding tests, and none were added — I could not
   write the six named-but-nonexistent cases without inventing coverage the plan does not describe.
5. **§6 step 8's mutation command names a base revision that does not exist here**
   (`git cat-file -t 88280945` → `fatal: Not a valid object name`; the task base is
   `88a6744 factory: start T-120`). I ran the command my prompt gives, with that base, over the
   whole changed set rather than the three files step 8 lists.
6. **§6 step 9's "`app inspect` on both shards" is one run, not two.** The CLI takes the first
   shard's path and opens both (`shard_count = 2`); handing it the second shard's path is refused in
   both trees, identically — `error: InvalidShardName`, `return error.InvalidShardName; // only the
   *first* shard's name is a valid input` — the two runs' output differing only in the build
   directory inside the stack trace. I diffed the base binary's and the changed binary's first-shard
   runs (41 lines, identical) and also the second-shard refusals.
7. §6 step 6 says `zig fmt .`; I ran `zig fmt --check src build.zig` (exit 0), the files §3 allows
   me to change.

## Feedback addressed

Round 1: none.

## Fitness

`fitness/run.sh . "$TMPDIR/fitness3"` → **all gates pass** (exit 0). The metrics this change moves:

| metric | value | threshold |
|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | == 1 |
| fn_lines_max | 66 | <= 70 |
| line_length_max | 100 | <= 100 |
| assert_density | 2.0923566878980893 | >= 2 |
| tests | 538 | no_decrease (base 538) |
| usize_count | 0 | no_increase |
| comment_ratio | 0.372 | <= 0.38 |
| line_citations | 347 | no_increase (347) |
| symbols_bad | 2 | no_increase (2, both pre-existing) |
| citations_bad | 0 | <= 0 |
| inspect_real_ok | 1 | == 1 |
| loc | 29084 | track (§8 predicted 29084) |
| fuzz_ok / fuzz_tests / fuzz_edges | 1 / 6 / 844 | track (base 846) |

`run.sh` itself prints `mutation_runs -`, `mutation_score -`, `no-surviving-mutants -` because it ran
without `FITNESS_MUTATION_BASE`; the pass my prompt names ran separately, twice (once before the
comment edits, once after):

```
### Mutation: 17 of 19 mutants killed (lines changed since `88a674423b95…`)
2 did not compile and count for nothing; 18 s.
No mutant survived.
{"zig_files_changed":3,"mutants_generated":21,"mutants_planted":19,"mutants_killed":17,
 "mutants_survived":0,"mutants_equivalent":2,"mutants_invalid":2,"mutation_score":1,"seconds":18}
```

The two survivors are the `limit` mutants on `fix_eval_branch_quota = 100_000` and
`fix_data_bytes: u64 = 16_384`; both are claimed, with the measurements behind each reason taken in
a `$TMPDIR` copy (quota 1000 → 4 sites of `error: evaluation exceeded 1000 backwards branches`,
quota 10000 → compiles; fixture cursor 12544 against a 16384-byte region, and with the mutant
planted the parsed fixture grows 21440 → 21441 bytes with `data_start` 5056 and all 63 tensor
records keeping offset and four dimensions). No test was deleted, weakened or added; no assertion was
disabled.

## Concerns

- **The two claims are the round's only judgement call.** They rest on facts measured here, but the
  evaluator may still read a fixture-size constant as a bound worth pinning. Killing
  `fix_data_bytes: 16_384 → 16_385` would need a fixture whose data region is *full* — the row walk
  ends 3840 bytes short of it — which is new coverage the plan does not ask for; I did not add it.
- **Pricing order inside `derived` is regrouped**, so a config with two out-of-range counts now
  refuses at a different group's call. Both refusals are the same unnamed `error.ShapeOutOfRange`
  (`dimension_range` and `product` return it bare, with no trace write), so the reorder is not
  observable through the API; no test pins a group order, and the mutation pass killed every
  planted mutant on those lines.
- `symbols_bad` 2 and `line_citations` 347 are pre-existing (`src/cli/inspect.zig:134
  dual_hidden_size`, `src/model/testing.zig:248 ple_n_head`); this round neither grew nor fixed them.
- `src/model/weights_test.zig` is now 878 lines holding a 56-line `fix_config` and the 63-row table;
  the tree's `fn_lines_max` 66 comes from `src/model/testing.zig`, not from these files, but the
  fixture is the natural next thing to split if the table grows.
- `fuzz_edges` measured 844 here and 846 in the base history; it is a track-only metric and the
  fuzzer's own coverage count moves between runs (842 in this round's first fitness run).
