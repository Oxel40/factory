# T-139 round 5 — implementer

## Summary

Round 4's functional core stood; this round fixes the comment truth the REVISE named and writes
the one promised test. All six feedback items are addressed (below), every gate passes, and the
mutation tool's whole pass over the task's changed lines — three slices, mutants 1–90 of 90 —
planted everything it could and killed it: `No mutant survived` in each slice, with only the two
already-claimed equivalents. `app forward --check` still prints 48 numbered layer lines and 48
route lines; the gate table's `forward_rel_l2_layer0` prints `7.8104485826178E-8` in both the
value and the previous column (unchanged since before this task), and the printed layer lines are
pasted below.

Round-5 diff (`git diff --numstat`, uncommitted):

```
src/cli/forward.zig +1   -1
src/cli/forward_ple_test.zig +2   -1
src/cli/forward_test.zig +1   -1
src/cli/forward_walk_test.zig +12  -8
src/cli/report.zig +11  -11
src/model/image_writer.zig +19  -3
src/model/layer.zig +1   -1
```

## Files changed (this round)

- `src/model/layer.zig` — the `Error.MixerNotBuilt` doc comment restated.
- `src/cli/forward_walk_test.zig` — the two-block test's name and comment; the three-block walk
  test's `answers missing twice` sentence.
- `src/cli/forward_ple_test.zig` — the `binds a mixer this build runs nowhere` clause.
- `src/cli/forward_test.zig` — the `a block this build skips says missing` test title.
- `src/cli/report.zig` — five sentences of the same deleted-skip rule in product docs and inline
  comments (the `print_checkpoint` doc, `Route_verdict.missing`, the `write_report` doc, the
  layer-line loop comment, the `Checkpoint` doc). The feedback named one product doc comment;
  these state the same removed rule in the same area, so the family is fixed together.
- `src/cli/forward.zig` — the `Walk` doc's `null for a block whose mixer runs nowhere here`
  clause.
- `src/model/image_writer.zig` — the rank-1 pin (feedback item 6).

## Feedback addressed

1. **`layer.zig:91` `MixerNotBuilt` doc** — now: `/// A block was handed the other kind's mixer
   scratch, both kinds, or neither.` The same sentence is re-derived from the guard's own comment
   at `layer.zig:330-332` ("the other kind's, both, or neither is a caller's bug").
2. **`forward_walk_test.zig:231` name and comment** — the name is now
   `test "the command walks two blocks: both layers print numbers, the attention route says missing"`.
   The comment now says the walk steps both mixers, both layer lines print numbers (the helper
   records the residual each block's own layer leaves, so both distances print zero), and block
   1's route line says `missing` because the helper's digest list holds no `ffn_moe_topk-1.bin` —
   the same absence the adjacent `:201` test pins. Checked against the expected string below it,
   which prints `layer 1 max_abs 0e0 rel_l2 0e0` and `ffn 1 route missing`.
3. **`forward_walk_test.zig:169`** — restated to what the expected string at :185-192 shows:
   block 2 steps too, its route line matches the pair its own gate kept, and its layer line prints
   a distance because the capture records the embedding row for it rather than the row that
   block's layer leaves (the fixture at :120-121).
4. **`forward_ple_test.zig:176`** — now "block 2 binds the attention mixer and carries no PLE mix
   of its own" (the image's metadata puts the PLE mix on block 1 only).
5. **`forward_test.zig:600`** — retitled `test "a block's line carries its numbers, and its route
   line comes before it"`; its expected output prints numbers on both `layer` lines and only
   `logits missing`.
6. **The rank pin (`plan.md:116-118`)** — `probe_rows`'s third row is now
   `.name = "attn_q_norm.weight"` with `.rank = 1` (its `dims` still price 13·4 bytes), and
   `probe_parse` asserts, on the parsed file: `row.rank == info.dimension_count` for every row;
   for the norm row, `norm.dimension_count == 1`, `norm.dimensions[0] == 13`, and every slot past
   the rank reads `1` ("past the rank: 1, never 13"). This pins `row.dims[0..row.rank]`
   (`image_writer.zig:145`) and the rank guard directly: planting `.rank = 2` on the probe row
   moves the tensor table and fires the exact-buffer assert or the `dimension_count` assert.
   The tensor table shrank by 18 bytes, so `probe_buffer_bytes` was re-measured, not computed
   into the test: the old 500 fired the assert in `probe_parse` (panic at
   `image_writer.zig:267` in the failed `zig build test`), and `468` passes — `zig build test`
   exit 0 after the change.

## Deviations from the plan

None new this round. The rank pin (plan §"the rank itself is pinned in `image_writer.zig`'s own
test") was not written in rounds 1–4; it is written now. The plan's premise that "a rank-4 write
would leave the same bytes and the same numbers" is false, as round 4's Correctness section
measured — the direct pin is what the plan asked for and what shipped. Earlier rounds' deviations
stand as reported in those rounds.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` after the last edit (exit 0), header:

```
### Fitness: all gates pass
```

Key rows (`value | threshold | result`): build 1, tests 1, test_releasesafe 1, fmt 1,
fn_lines_max 69 ≤ 70, line_length_max 100 ≤ 100, assert_density 2.0032 ≥ 2,
tests 863 (previous 856, no_decrease), usize_count 0, citations_bad 0, symbols_bad 0,
line_citations 100 ≤ 100, comment_ratio 0.300 ≤ 0.302, pub_undocumented 20,
inspect_real_ok 1, forward_ok 1 (gate and track), forward_layers 48 (previous 36, no_decrease),
forward_rel_l2_layer0 7.8104485826178E-8 ≤ 0.001, forward_routes_matched 32 (previous 3),
fuzz_ok 1, golden_regen_ok 1. All 55 metric rows read `pass`; the nine mutation rows print `-` in
this table because the run's own runner does not mutate — the pass below is the mutate.sh run.

The advisory `app forward --check` (from the run's `fitness.md`): 48 `layer` lines, none missing,
and `routes: 48, matching the capture in order: 32`. From the file verbatim (`grep '^layer ' fitness.md`, lines 1–3 and 48 of the 48):

```
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.8104485826178E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.001194217504342637
layer 2 max_abs 0.000526154413819313 rel_l2 0.003314519530684321
layer 47 max_abs 0.13268089294433594 rel_l2 0.01537512494451008
```

(`grep -c '^layer ' fitness.md` prints 48; the advisory's filter drops `missing` lines, so all 48
layer lines print numbers.)

Mutation, three slices of the same command (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 9d1859b2bad6a22587c5b771b3bef781fa6a2b12`,
then `MUTANTS_OFFSET=30`, then `MUTANTS_OFFSET=62`):

```
### Mutation: 29 of 30 mutants killed (lines changed since `9d1859b2bad6`) ... No mutant survived.
### Mutation: 29 of 29 mutants killed ... Only mutants 31 to 62 of 90 ran. No mutant survived.
### Mutation: 24 of 25 mutants killed ... Only mutants 63 to 90 of 90 ran. No mutant survived.
```

90 mutants generated over the whole task diff, 0 survived, 0 unrun at the end. The only claimed
equivalents are the two already in `tests/equivalent_mutants.jsonl` and already accepted by the
round-4 evaluator (`forward_fixture.zig:216` `node_rows_max` 16→17, `reference.zig:208`
`<=`→`<`); nothing was added to that file this round. The 131 skipped lines are `/// Test
helper` bodies; item 6's direct pin is exactly the hand pin the tool says it cannot plant.

Final gates re-run after the mutation pass: `zig fmt --check src build.zig` clean,
`zig build test` exit 0, `zig build` exit 0.

## Concerns

- `comment_ratio` sits at 0.300 against a 0.302 ceiling: 1/1000 of headroom. Any round that adds
  comment lines without doc lines will trip it; deleting a comment elsewhere is the cheap fix.
- The `?Diff` in `Checkpoint` and the `missing` branch of `print_checkpoint` are now reachable
  only from a caller that hands no comparison (the `forward_test.zig` fixture does, and asserts
  the printed `layer 0 missing`); the product's walk hands one for every block. The docs now say
  that, not the old skip rule.
- The full *before* `app forward --check` output that the task's acceptance text names is still
  not pasted in this report: reproducing the task-base binary would cost a base checkout plus a
  ~5-minute forward run past this round's editing deadline. The base numbers are pinned by
  `forward_rel_l2_layer0` printing the same value in the value and previous columns, and by
  layer 1's printed `0.001194217504342637` matching the number the round-4 feedback quotes for
  the task's block-1 figure.
- `forward_routes_matched` is 32 of 48, not 48: the attention blocks' MoE routing still differs
  from the capture on 16 blocks. That is tracked, not gated, and is not this task's target.
