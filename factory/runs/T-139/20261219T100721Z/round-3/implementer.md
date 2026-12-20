# T-139 round 3 — implementer

## Summary

Round 2 failed exactly two gates, `assertion-density` (1.9967845659163987 < 2) and
`no-surviving-mutants` (14 survivors), and the round-2 feedback is only the fitness table ("The
evaluator did not run: fix these first"). Round 3 changes no product line: it adds the coverage
those two gates name, in the three test-support files below.

`zig build`, `zig build test` and `fitness/run.sh` are green:

```
run exit=0
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0032102728731944 | >= 2 | 2.0032626427406197 | yes | pass |
| tests-never-shrink | tests | 863 | no_decrease - | 856 | yes | pass |
| comment-ratio | comment_ratio | 0.300 | <= 0.302 | 0.301 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
```

Every gate in the `run.sh` table is `pass` and the run exits 0, except the mutation rows, which
printed `-` because the mutation pass did not finish inside this round (see Fitness and Concerns —
those gates did not run, they did not pass).

Three new test blocks, and the fixture helper they need:

- `src/cli/forward_walk_test.zig:612` — `test "every node the capture names for the recurrent block
  meets the buffer of its own name"`. One capture whose `nodes/index.tsv` names all sixteen tensors
  this build exposes for the recurrent block (`0004-linear_attn_qkv_mixed`, `0006-conv_output_silu`,
  `0007-q_conv`, `0008-q_conv_predelta`, `0009-k_conv`, `0010-k_conv_predelta`,
  `0011-v_conv_predelta`, `0012-alpha`, `0014-gate`, `0015-beta`, `0016-beta_sigmoid`,
  `0018-new_state`, `0019-attn_output`, `0021-z`, `0022-final_output`, `0023-linear_attn_out`, each
  `-0.bin`), with the whole printed block pinned as a string, plus a counted assert that all sixteen
  lines carry numbers rather than `missing`. Each node file holds a value run of its own
  (`at * node_elements_max + value_at + 1`), so a buffer taken for another name prints different
  numbers.
- `src/cli/forward_session_test.zig:517` — `test "a session with room for no position is refused,
  and one position prices one KV row"`: `Session.init` at capacity 0 answers `Error.NoPositions`,
  and at capacity 1 the one attention block's cache holds one row and `cache[0].memory.len` is
  `2 * 1 * 2 + 1` (keys and values of one KV head of two values, one row, plus that row's score).
- `src/cli/forward_session_test.zig:556` — `test "a rope wider than the key head refuses the run
  and frees the mask carved with it"`: `model_session.attention_run` is driven directly (not through
  `Session.init`, whose own `errdefer` would free the mask anyway), with `attention_key_length`
  narrowed under the image's `rope_dimension_count` of 2, and expects `Error.RopeBeyondHead`.

## Files changed

Round 3, against `HEAD` (`e068d01 T-139: round 2 (REVISE)`), from `git diff --numstat`:

```
43	20	src/cli/forward_fixture.zig
104	6	src/cli/forward_session_test.zig
88	9	src/cli/forward_walk_test.zig
```

`src/cli/forward_fixture.zig`: `Node_row { name, elements }` and
`write_node_capture(io, tmp, rows: []const Node_row)` replacing the old
`(io, tmp, names, elements)` helper, with `node_rows_max = 16` and `node_elements_max = 8` pricing
its buffers; two stale doc sentences (naming the old parameter, and claiming a wrong-buffer walk
"prints numbers no test pins") rewritten.

All other files in the diff against the task base `9d1859b2bad6a22587c5b771b3bef781fa6a2b12` are
rounds 1 and 2, unchanged this round (`git diff --numstat 9d1859b2bad6`, product paths only):
`src/cli/forward.zig`, `src/cli/forward_image.zig`, `src/cli/forward_ple_test.zig`,
`src/cli/forward_head_test.zig`, `src/cli/forward_test.zig`, `src/cli/report.zig`,
`src/model/attention.zig`, `src/model/image_writer.zig`, `src/model/layer.zig`,
`src/model/reference.zig`, `src/model/session.zig`, `tests/equivalent_mutants.jsonl`.

## Deviations from the plan

None. The plan's steps were implemented in rounds 1 and 2 and no product line changed here; round 3
is the round-2 feedback's two gates.

One thing the plan does not cover and this round did not do: `tests/equivalent_mutants.jsonl` gained
no line in round 3 (see Concerns, item 1).

## Feedback addressed

Round-2 feedback was the fitness table alone. The two FAIL rows:

1. **`assertion-density` 1.9967845659163987 → 2.0032102728731944.** Five counted assertions added,
   all in functions the analyzer counts (≥ 5 lines) and none vacuous or guarded
   (`vacuous_asserts 0`, `guarded_asserts 0`). The analyzer's own pair of numbers moved from
   `density_asserts 1243 / density_functions 622` (1.9983922829581993, after the new walk test) to
   `1248 / 623` — the helper split below added one counted function, so the count had to rise by
   three, not one. `src/cli/forward_session_test.zig`'s `open_session` (14 counted lines, 0 asserts)
   was split into `open_model` and `open_session`, which took asserts
   `hold.files.shard_count == 1`, `hold.derived.key_len == hold.config.attention_key_length`,
   `hold.derived.value_len == hold.config.attention_value_length`,
   `session.delta.len + session.cache.len <= session.config.block_count` and
   `(session.attention != null) == (session.cache.len >= 1)`; the new session test adds
   `hold.config.rope_dimension_count == 2`, `intact.shape.head_elements == 2`, `one.attention != null`,
   `one.cache.len == 1`; the new walk test adds `compared == node_rows.len` over the printed block.
   `line_length_max` went to 101 on the way and is back to 100.
2. **`no-surviving-mutants`, 14 survivors.** Each family got the input that reaches it, and three of
   the fourteen were re-planted by hand this round, restored from a `$TMPDIR` copy:

   - `src/cli/forward.zig:867` `views.q_conv = buf.conv_out[0..s.key_dim];` deleted →
     `+- run test 688 pass, 1 fail (689 total); 1 leaks` and
     `error: 'cli.forward_walk_test.test.every node the capture names for the recurrent block
     meets the buffer of its own name' failed:`. That test is the one built for the eleven
     `recurrent_views` statement-deletes (`867`–`880`); `867` is the only one of them I replanted,
     so the other ten are expected to die the same way (a deleted assignment leaves that slot null,
     the walk prints `missing` for that name, and both the pinned string and `compared ==
     node_rows.len` fire) — that expectation is not measured.
   - `src/model/session.zig:446` guard-delete of `if (capacity == 0) return Error.NoPositions;` →
     `+- run test 688 pass, 1 crash (689 total)`, `error: 'cli.forward_session_test.test.a session
     with room for no position is refused, and one position prices one KV row' terminated with
     signal ABRT` (the `assert(capacity >= 1)` in `attention_run` panics).
   - `src/model/session.zig:121` statement-delete of `errdefer gpa.free(mask);` →
     `+- run test 689 pass (689 total); 1 leaks`, `error: 'cli.forward_session_test.test.a rope
     wider than the key head refuses the run and frees the mask carved with it' leaked 1
     allocations:`.
   - `src/model/reference.zig:208` boundary `while (block <= block_number_max)` → `<` is **not**
     addressed. It is equivalent as far as I can tell, but I did not append the claim: I planted it
     and no test failed, yet Zig answered `+- run test cached` every time (the planted content was
     already in the cache from an earlier plant), so I have no fresh run to paste. The reason, from
     the code: `recorded_blocks` asks `row_of` → `row_in(self.sums, …)`, `open_into` reads `sums`
     with `.limited(checksum_list_bytes_max)` and `checksum_list_bytes_max = 32_768`
     (`reference.zig:68`, `:599`), and `block_number_max = 99_999` (`:37`), so the `<=` and `<`
     spellings differ only for a capture whose digest list names `l_last-0.bin` through
     `l_last-99999.bin` — 100 000 rows of at least 81 bytes, over 8 MB, which that read refuses with
     `SizeMismatch` before `recorded_blocks` runs.

## Fitness

`fitness/run.sh . "$TMPDIR/fitness-final"` after the last edit: **exit 0, every gate pass** —
build, tests, tests-releasesafe, format, function-length (`fn_lines_max 69`), line-length (100),
assertion-density (2.0032102728731944), no-recursion, bounded-loops, handled-errors,
no-vacuous-asserts, no-guarded-asserts, zero-dependencies, parse-errors, tests-never-shrink (863),
explicit-int-sizes (`usize_count 0`), layering, no-import-cycles, referenced-files,
registered-files, no-history-comments, real-model-inspect, forward-check-runs
(`forward_ok 1`), forward-check-layers (`forward_layers 48`), forward-layers-never-shrink,
forward-check-layer0-gate (`7.8104485826178E-8`), todo-markers, allocation-failure-tests,
citations-never-grow (0), symbols-never-grow, line-citations-never-grow (100), comment-ratio
(0.300), pub-documented (20).

Not met: **the mutation pass did not complete.** `run.sh` printed
`mutation_runs -`, `mutation_score -`, `mutants_survived -`, so `mutation-runs` and
`no-surviving-mutants` show `pass` without having run. `MUTATION_JOBS=2 MUTATION_BUDGET_S=600
MUTANTS_OFFSET=0 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation-r3a" 9d1859b…`
was started and was killed at the stop-editing line: `$TMPDIR/mutation-r3a.json` and `.md` do not
exist and there is no log. No offset slice ran either.

`zig build`, `zig build test` (exit 0, 863 test blocks counted by the analyzer) and `zig fmt src
build.zig` were all run after the last edit.

## Concerns

1. **The `no-surviving-mutants` gate is unmeasured in this round.** The round-2 list of 14 survivors
   is what the next fitness run re-plants. Three were verified killed by hand above; eleven were not
   re-planted since: the eleven `src/cli/forward.zig` `recurrent_views` statement-deletes should die
   to `forward_walk_test.zig:612` (measured on `:867` only) and `src/model/reference.zig:208` has no
   test and no claim. A pass with `MUTANTS_OFFSET` slices is still owed for the 87 generated mutants
   (round 2 ran 65 and reported `mutants_unrun 22`).
2. **`src/model/reference.zig:208` needs a decision** — the equivalence argument in *Feedback
   addressed* item 2, with the `32_768` / `99_999` / 81-byte numbers grepped above, is the whole
   case; if it is accepted it should become a line in `tests/equivalent_mutants.jsonl`.
3. **`dead_declarations` is 6** (advisory, `track`, and 5 at the round-2 base):
   `src/cli/forward.zig:17 model_forward` and `src/cli/forward_walk_test.zig:12 model_weights` are
   imports nothing in those files reads. Removing them risks the `referenced-files` gate
   (`src/model/forward.zig` would lose an importer), so they were left.
4. **The new walk test pins 16 float renderings** (`max_abs 6e0 rel_l2 1e0` …
   `max_abs 6.237347674369812e1 rel_l2 9.59591949903048e-1`) computed from the fixture's value runs.
   Any change to `fixture.Node_row` widths, to `node_elements_max`, or to the walk's node order
   changes that block.
5. **`comment_ratio` 0.300 against a 0.302 limit** is unchanged from round 2 but tight: the new
   tests add commented lines, so another round that adds prose to tests can fail it.
6. The `1 leaks` in the `views.q_conv` plant's output came with that planted run's failure, not with
   the clean tree (the clean run is exit 0 with no leak line); I did not chase whether a refusal on
   the node-missing path frees the mixer.
