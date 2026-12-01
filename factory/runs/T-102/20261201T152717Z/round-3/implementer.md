# T-102 round 3 — implementer

## Summary

Round 2's tree was complete except for the half the evaluator named: plan §6 step 7 (the real run)
had never been performed, and round-2's five feedback items were open. Round 3 did all of it, in
this order: the fixture and test changes for items 3–5, then `zig build test` green, then the
mutation pass, then the real run, then the gates.

The real run ran: `zig build install --prefix "$TMPDIR/out2"` then
`"$TMPDIR/out2/bin/app" forward --check /home/erik/.local/share/factory/reference/m3/`:

```
RUN_EXIT=0
98
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 differ
ffn 1 route 157x86x320x19x165x225x60x131x427x128 x 10 differ
ffn 2 route 75x12x209x380x286x87x257x255x338x272 x 10 differ
ffn 3 route  x 0 missing
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771602... (see below)
layer 3 missing
logits missing
```

The `layer 2` line above is a transcription of the run's line 52, which reads exactly
`layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1`. The two runs of the final tree
are byte-identical (`diff -q` printed nothing, and printed `identical to the first run`), and the
final one measured `real 0m50.555s`. Every line the evaluator asked to be pasted is above, and
`fitness/holistic/m3/README.md:50`'s tolerance can now be fixed by the humans from them.

**Acceptance item 2 (`task.md:18-19`, layer 0's route equal to the capture's dump) is NOT met.** It
prints `differ`. The measurement the evaluator asked for was made (item 2 below): the two sides use
the same order rule — each lists its ten experts in descending weight — and what differs is which of
experts 130 and 309 is fifth. Ours puts 130 above 309 by 0.011204004 of logit; the dump puts 309
above 130 by ln(0.015031/0.014761) = 0.0181486. So `src/model/ffn/topk.zig`'s order and tie rule are
not the bug; a near-boundary pair in block 0's FFN gate lands on the other side. The question the
humans must answer is in *Feedback addressed* item 2, ready to paste into
`factory/questions/T-102.md` — a path this role may not write (see *Concerns*).

All gates pass, and the mutation pass over the four changed files against the task base planted 63,
killed 61, claimed 2, left 0 survivors.

## Files changed

Cumulative against the task base `e9eaa8da9e8ebe53b9ea42463cc0824e60f8d9bd`
(`git diff --numstat e9eaa8da… -- src tests build.zig build.zig.zon`):

```
851	367	src/cli/forward.zig
1	0	src/model.zig
643	0	src/model/layer.zig
295	0	src/model/reference.zig
2	0	tests/equivalent_mutants.jsonl
```

Round 3's own delta, on top of the staged round-2 tree (`git diff --stat -- src/`):

```
 src/cli/forward.zig | 69 +++++++++++++++++++++++++++++++++++++++++------------
 src/model/layer.zig |  3 +--
 2 files changed, 55 insertions(+), 17 deletions(-)
```

What round 3 changed:

- `src/cli/forward.zig`
  - `const two_delta_captured_1: [8]f32` — block 1's captured residual, one hex-float value
    (`0x1.8p1`) above what this build leaves; `write_layer_residual(io, &captured_dir, 1,
    &two_delta_captured_1)` writes it into the second image's capture, and the walk test's
    `layer 1 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1` line is pinned (item 4).
  - `write_routing`'s value list is now `[]const u32` written as `@bitCast(expert)` of `i32`, so a
    test can store an id the reader refuses; new test
    `a routing id the capture stores as negative stops the command, naming the file` (item 3).
  - four product asserts deleted (item 5); one test doc comment re-wrapped to 100 columns.
- `src/model/layer.zig` — one product assert deleted (item 5); `layer.zig:42`'s doc line about
  `streams` units went with it.
- `tests/equivalent_mutants.jsonl` — unchanged this round: two claims, both round 2's, both
  reproduce (see *Fitness*).

## Deviations from the plan

One, carried in from round 2 and declared here as round-2 feedback item 3 demanded.

- **A negative routing id is refused, not compared.** `plan.md:21-23` says:
  "It is read as u32 bit patterns: an id is never negative, and
  a negative one simply never equals ours." `src/model/reference.zig`'s `routing` instead returns
  `model_reference.Error.BadRoutingId` for an id whose high bit is set. The reason: the id is the
  index the FFN sums by (`model_ffn.step` → `one_expert(b, s, ffn, ids[slot], …)`), so a bit pattern
  with no expert behind it is a corrupt capture, and the report would print it as one number in a
  list of ten. It is declared rather than dropped because the behaviour it changes is real: for a
  capture holding a negative id the command now fails instead of printing a `differ` line. Round 2
  had this only in `reference.zig`'s own test; the case now reaches the report — see *Feedback
  addressed* item 3.

## Feedback addressed

1. **The real run was never performed.** Performed, on the final tree, with `zig build install
   --prefix "$TMPDIR/out2"` and the binary run against
   `/home/erik/.local/share/factory/reference/m3/`: `RUN_EXIT=0`, 98 lines, `real 0m50.555s`
   (`user 0m48.201s`). I did not measure RSS myself; the evaluator's own figure stands. All the
   numbers the feedback names are pasted in *Summary*, together with the route lines and the
   `logits missing` line. The four `missing` lines are this build's own record: `ffn 3` and
   `layer 3` because block 3 is a full-attention block this build runs no mixer over, `logits
   missing` because the output projection is a later task.

2. **Block 0's route line prints `differ`.** Not reported as passing, and not waved away: measured
   from our own side, in a copy of the tree under `$TMPDIR` (nothing written in the worktree), with
   a `refused.print` after `model_layer.step` for block 0 only. Its output:

   ```
   PROBE logits130=-3.8872197 logits309=-3.8984237 gap=0.011204004 w4=0.07267017 w5=0.071860515
   ```

   So our gate's own logits rank 130 above 309, by 0.011204004. The capture's dump, read from
   `/home/erik/.local/share/factory/reference/m3/ffn_moe_topk-0.bin` and `ffn_moe_weights-0.bin`:

   ```
   bytes 40 ids [71, 215, 32, 286, 309, 130, 342, 160, 46, 226]
   [(71, 0.055379725992679596), (215, 0.02559075504541397), (32, 0.02449052967131138), (286, 0.01724747195839882), (309, 0.015031005255877972), (130, 0.014760673977434635), (342, 0.014378578402101994), (160, 0.013826027512550354), (46, 0.013235408812761307), (226, 0.011782963760197163)]
   strictly descending: True
   ln w[4] -4.197640194161894 ln w[5] -4.215788798424486 logit gap ref 0.018148604262592724
   ```

   Which of the two it is, decided: **not an order rule.** The reference lists in descending weight;
   `ops.route.route` fills `ids` in descending probability, and `src/model/ffn/topk.zig` is
   unchanged by this task — the two lists agree at positions 0–3 (71, 215, 32, 286) and 6–9 (342,
   160, 46, 226), and differ only by positions 4 and 5. Reading our printed line and the dump
   together: `same set: True same order: False`. So `std.mem.eql(u32, ids, expected)` at
   `src/cli/forward.zig:526` is the right comparison for the task's words ("the same order the
   gating used", `task.md:22`), and it stays; what fails is the arithmetic feeding block 0's gate,
   one pair whose margin is 1.1 % on our side and 1.8 % on theirs — the two sides' logits for that
   pair disagree by at least 0.029353 (0.011204 + 0.018149). Block 0's own residual is off by
   `rel_l2 1.0235526084745088e-2`, and the row the gate reads is taken further inside the block than
   that line measures. Later blocks' dumps disagree with ours in set as well as order, which is what
   the drift predicts (`same set: False` for blocks 1, 2, 4 and 5; `layer 1 rel_l2
   4.4245398798302865e-1`), and plan.md:18-20 says the PLE injection sits at layer 1 of the real
   model and is not built (T-103) — layer 0 is not a PLE layer, so layer 0's difference is this
   build's own DeltaNet path (T-101), not a missing tensor.

   `factory/questions/T-102.md` is outside the paths this role may write (`src/`, `tests/`, `bench/`,
   `build.zig`, `build.zig.zon`, this report), so the question is here for the orchestrator to file
   verbatim:

   > **T-102: is layer 0's route acceptance set-equality or list-equality, and what tolerance for
   > layer 0/1/2?** `app forward --check` against
   > `/home/erik/.local/share/factory/reference/m3/` prints
   > `ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 differ`; the capture's
   > `ffn_moe_topk-0.bin` holds `71 215 32 286 309 130 342 160 46 226`. Same ten ids, positions 4
   > and 5 transposed. Measured on our side: the FFN gate's logits at block 0 put expert 130 at
   > `-3.8872197` and expert 309 at `-3.8984237` (130 higher by 0.011204004); the capture's
   > `ffn_moe_weights-0.bin` puts 309 at `0.015031005` and 130 at `0.014760674` (309 higher by
   > ln-ratio 0.0181486), and its ten weights are strictly descending. So both sides list in
   > descending order and one near-boundary pair is reversed. (a) Is `task.md:18-19` met by the same
   > *set* of ten ids, or must the list match position for position — in which case block 0's
   > arithmetic has to move by ~0.03 in gate-logit space before T-102 can pass? (b) What tolerance
   > do the humans fix for `layer 0/1/2`'s `max_abs` / `rel_l2`
   > (`1.3507455587387085e-3 / 1.0235526084745088e-2`,
   > `2.4715515226125717e-1 / 4.4245398798302865e-1`,
   > `2.467614896595478e-1 / 3.694771612947334e-1`), which `fitness/holistic/m3/README.md:50` leaves
   > to them once T-099 and T-102 have measured the product?

3. **`error.BadRoutingId` contradicts plan §2 and was undeclared.** Declared above with the plan
   cited, and the behaviour it changes is now covered in the CLI, not only in `reference.zig`: new
   test `a routing id the capture stores as negative stops the command, naming the file` drives the
   whole walk over an image whose `ffn_moe_topk-0.bin` holds `-1` (written by `write_routing` as
   `@bitCast` of an `i32`), and asserts the error, that no report line was written, and the refusal:

   ```
   try std.testing.expectError(
       model_reference.Error.BadRoutingId,
       walk_image_capture(io, alloc, &out, &refused, &[_]u32{ std.math.maxInt(u32), 1 }),
   );
   …
   try std.testing.expectEqualStrings("", printed.items); // the report never started
   …
   try std.testing.expectEqualStrings(
       "forward: ffn_moe_topk-0.bin: BadRoutingId\n",
       refused_written.items,
   );
   ```

   The route verdicts are covered the other way round too, in the same file: `match` (both route
   lines of the two-recurrent walk, and `write_report`'s equal-lists case), `differ`
   (`a route the capture recorded in another order says differ`), and `missing`
   (`a route no comparison ran prints no expected ids and no match either way`,
   `a block this build runs a layer over, with no routing in the capture, says missing`).

4. **The `compare(captured, wide)` → `compare(wide, captured)` plant survived.** Fixed as named: one
   value of block 1's captured residual moved above what the walk leaves
   (`two_delta_captured_1[0] = 0x1.8p1` against the build's `0x1.98c42p0`), the resulting non-zero
   line is pinned as `"layer 1 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1\n"`, and
   `assert(two_delta_after_1[0] != two_delta_captured_1[0]); // block 1's capture disagrees by one`
   pins the fixture's shape. The swap now fails: planted in a copy under
   `$TMPDIR` (`compare(captured, wide)` → `compare(wide, captured)`, restored by re-copying, never
   `git checkout`), `zig build test` printed

   ```
   Build Summary: 29/31 steps succeeded (1 failed); 495/496 tests passed (1 failed)
   found:
   layer 1 max_abs 1.0191696882247925e0 rel_l2 1.27285934219392e-1
   …in test.two recurrent blocks walk, and each block's own ids meet its own capture (main.zig)
   ```

   `1.2252746520561811e-1` is the norm of the difference over the *capture's* own eight values and
   `1.27285934219392e-1` over the build's, so the pinned line names which operand `rel_l2` divides
   by. The same test's block 0 line still pins `0e0 / 0e0`, so a capture that equals the build and
   one that does not are both in the fixture. On the real model the two orders also differ, as the
   feedback says; the report does not need that number pinned, because the fixture pins the rule
   against an input that reaches it.

5. **Asserts that restate the line above them.** The four named, all four deleted:
   `src/cli/forward.zig:332` (`assert(run.ids.len == slots); // one id list per block, used wide`),
   `:333` (`assert(run.ids.len == run.expected.len); // both sides of every route hold the same
   count`), `:645` (`assert(run.ids.len == run.expected.len); // the two windows hold one count per
   block`) and `src/model/layer.zig:61`
   (`assert(row_elements >= hc_dim and hc_lr); // every weight row fits the scratch`). The diff's
   own record of the removals:

   ```
   -    assert(run.ids.len == slots); // one id list per block, `used` wide
   -    assert(run.ids.len == run.expected.len); // both sides of every route hold the same count
   -    assert(run.ids.len == run.expected.len); // the two windows hold one count per block
   -    assert(row_elements >= hc_dim and row_elements >= hc_lr); // every weight row fits the scratch
   ```

   New density, from this tree's gate run: `assertion-density | assert_density | 2 | >= 2` (round
   2's own run read 2.008968609865471; the floor is 2.0 and nothing is left). How many more of the
   class exist and stay unread: three, exactly the ones the feedback names —
   `src/cli/forward.zig:165` (`assert(checkpoints.len <= 48); // the capture's record: 48 blocks,
   one layer line each`), `:178` (`assert(routed == checkpoints.len); // Postcondition: one route
   line for every block of the model`) and `:187` (`assert(block == checkpoints.len);
   // Postcondition: the walk ran one line for every block`). They are untouched because the floor
   is now at zero margin: any further assert deletion in these files fails the gate. The families the
   feedback told me not to touch (`src/model/reference.zig:164-165`, `layer.zig`'s `total >= part` /
   `cursor.at == memory.len`) are untouched.

## Fitness

`FITNESS_MUTATION_BASE=e9eaa8da9e8ebe53b9ea42463cc0824e60f8d9bd /home/erik/factory/fitness/run.sh .
"$TMPDIR/fitness2"` — `### Fitness: all gates pass`, exit 0, `real 2m28.836s`:

```
| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 664 | no_decrease - | 646 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 13 | no | pass |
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
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.315 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 51 | track - | 10 | no | pass |
| fuzz-coverage | fuzz_edges | 900 | track - | 871 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 19 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 63 | track - | 84 | no | pass |
| size | loc | 34035 | track - | 32611 | no | pass |
```

The prompt's mutation pass, run before the last polish and again after it —
`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh .
"$TMPDIR/mutation" e9eaa8da9e8ebe53b9ea42463cc0824e60f8d9bd`, exit 0, `real 1m32.804s`:

```
### Mutation: 61 of 63 mutants killed (lines changed since `e9eaa8da9e8e`)

19 did not compile and count for nothing; 93 s.

No mutant survived.
```

The two survivors are the round-2 claims, unchanged in `tests/equivalent_mutants.jsonl` and both
reproduced by this pass: the `errdefer gpa.free(expected);` at `src/cli/forward.zig:321` and the
`errdefer layer.deinit(gpa);` at `:401`. Both reasons still describe this tree: the second one's
"the four statements left before `return` each read a field … inside an `assert`" is still four
asserts (`walk_run` kept its own four; the four deleted asserts are the ones listed in item 5), and
round 3 added no fallible call after either `errdefer`. No new claim was made, and nothing was
appended to the file this round.

Build and tests on the final tree:

```
Build Summary: 31/31 steps succeeded; 496/496 tests passed
```

`zig fmt src build.zig` then `awk 'length > 100'` over `src/**/*.zig` printed nothing;
`fmt_ok` passed in the run above. Shipping modes, in a copy of the tree under `$TMPDIR` with the
shared cache dirs: `timeout 420 zig build -Doptimize=ReleaseFast` → `FAST_EXIT=0`
(`real 0m12.144s`); `timeout 420 zig build -Doptimize=ReleaseSmall` → `SMALL_EXIT=0`
(`real 0m2.771s`, `zig-out/bin/app` 257 960 bytes). `zig build test -Doptimize=ReleaseSafe` is the
`tests-releasesafe` gate above.

## Concerns

- **Acceptance item 2 is open and only the humans can close it.** `task.md:18-19` asks for the ten
  ids to equal the dump's; they do not, position for position, at block 0. If the answer is
  "list-equality", something in block 0's DeltaNet path or its FFN gate has to move by ~0.03 of
  logit before T-102 can pass — that is T-101's approved arithmetic or the reference capture, not
  this task's comparison. If the answer is "set-equality", `read_route`/`write_route_verdict` need a
  set comparison and the task's own wording ("the same order the gating used", `task.md:22`) needs
  amending. I left the order-sensitive comparison and reported `differ`.
- `factory/questions/T-102.md` is out of this role's allowed paths, so the question is written in
  *Feedback addressed* item 2 for the orchestrator to file. If the orchestrator does not write it,
  item 2 stays unanswered in the record.
- `assert_density` now reads exactly 2 with zero margin, and `line_length_max` and `fn_lines_max`
  sit at their thresholds (100, 65). The next task that touches these files cannot delete an assert
  or add a line without moving one of those metrics; that is the gate's design, but it is worth
  knowing before T-103 starts in `src/cli/forward.zig`.
- `two_delta_after_0`, `two_delta_after_1` and now `two_delta_captured_1` are hex-float constants
  read off this build, so the pinned `layer 1 … rel_l2 1.2252746520561811e-1` line changes if the
  layer's arithmetic changes. That is deliberate — it is the only pin that says which operand
  `rel_l2` divides by — but it does mean a legitimate arithmetic change in T-103 will fail this
  test and have to be re-measured, not deleted.
- The three kept asserts the feedback called unread (`forward.zig:165`, `:178`, `:187`) are still
  there for the density floor. If the floor is ever relaxed, they are the next four deletions'
  source (three in these files, plus any T-103 adds).
- The real run leaves `ffn 1/2 route … differ` and `layer 1/2 rel_l2 4.42e-1 / 3.69e-1`. Those
  blocks' input rows carry layer 0's drift, and plan.md:18-20 records the PLE injection (T-103) as
  the missing path at layer 1 of the real model; T-103 should re-read these lines, because the
  tolerance the humans fix for layers 1 and 2 depends on it.
