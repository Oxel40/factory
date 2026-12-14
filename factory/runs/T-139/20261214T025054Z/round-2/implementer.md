# T-139 round 2 — implementer

## Summary

Round 1's feedback is a failing-gates table plus six surviving mutants (the evaluator did not
run). All six are dead, every fitness gate passes, and `app forward --check` has now been run
against the real model for the first time in this task. That run produced two findings that
neither the plan nor round 1 had:

**1. The model path the product hardcodes is not on this host.** `src/cli/forward.zig:33`
`model_path` names `/home/erik/Documents/gits/Strata-data/models/IQ3_S/`; that directory does
not exist (`ls: cannot access '/home/erik/Documents/gits/Strata-data': No such file or
directory`), while the two shards are at
`/home/erik/Documents/gits/Strata/data/models/IQ3_S/` —
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` 54817524224 bytes and
`-00002-of-00002.gguf` 28800138432 bytes. So `app forward --check` from this worktree exits 1
and prints nothing (`$TMPDIR/zig-out/bin/app forward --check
/home/erik/.local/share/factory/reference/m3` → `EXIT 1`, empty output), and the fitness rows
`inspect_real_ok`, `forward_ok`, `forward_layers`, `forward_rel_l2_layer0`,
`forward_routes_matched` print `-` (unmeasured) and so pass trivially. I did not touch the
constant: it is not in the plan's §3 table, and `fitness/run.sh`'s own `model` default names
the stale directory too, so changing it would not make the gate measure. To satisfy the
acceptance clause I built the whole program in a copy of the tree under `$TMPDIR` whose only
edit is that one path constant (`tar` of the tree, then one `str.replace` of the string in
`src/cli/forward.zig`), and ran it there. Its output is pasted in full below.

**2. The real model's `attn_q_norm.weight` and `attn_k_norm.weight` are rank-1 tensors.** With
the path fixed, the walk reached the first full-attention block and panicked:

```
thread 2680638 panic: reached unreachable code
.../src/model/attention.zig:300:11: 0x121dc69 in dequantize_vector (main.zig)
    assert(tensor.info.dimension_count >= 2); // the width and the one row
.../src/model/attention.zig:410:26: 0x121e601 in step (main.zig)
    try dequantize_vector(mixer.q_norm, b.q_norm_weight); // the two norm rows
```

Round 1 had relaxed `dimension_count == 2` to `>= 2` for the fixture; the model declares rank 1,
so both are wrong. `gguf/tensor_info.zig` documents that "the slots the file did not declare hold
1", and `model/weights.zig`'s `require` compares all four slots against `{ key_len, 1, 1, 1 }`, so
the rank was never what this reads on. `dequantize_vector` now asserts the three dimension slots
(`[1] == 1`, `[0] == dest.len`, `[2] == 1`, `[3] == 1`) and nothing about the rank. With that the
walk runs all 48 blocks.

**The real run** (`$TMPDIR/fwd-out/bin/app forward --check
/home/erik/.local/share/factory/reference/m3`, exit status 0, 165 s): 214 lines — 1 input
checkpoint, 48 route lines, 48 layer lines, 10 PLE stage lines, 106 capture-node lines, 1 logits
line. **All 48 layer lines carry numbers** (`grep -c "^layer .*missing"` → `0`; the last merged
task's history value is `forward_layers 36`). Routes: 32 `match`, 11 `reordered`, 5 `differ`
(history `forward_routes_matched 3`). So the task's acceptance clause "every route line must
`match`" is **not met**, and the divergence begins inside the first full-attention block:

```
layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.8104485826178e-8
layer 1 max_abs 1.61806121468544e-4 rel_l2 1.194217504342637e-3
```

Block 0 (recurrent) is exact to 7.8e-8; block 1's layer line is 1.2e-3 out, and from there the
residual carries enough error to move later blocks' gating — `ffn 4` `differ`, `ffn 5`
`reordered`, `ffn 8` `reordered`, and by layer 47 `rel_l2 1.537512494451008e-2`. Chasing that
1.2e-3 is the work left for the next round; the attention step runs end to end, its cache is
reset between blocks, and no block prints `missing` any more.

Round 1's unfinished plan items are done: the block-count refusal is wired into `check_model`
with a CLI test naming both counts; the walk's attention path has a synthetic two-block
full-attention fixture; `Cache.reset`, the run's carved views and score scale, and the rope
`errdefer` each have a test. Stale prose saying the attention mixer "runs nowhere" was
regenerated in `src/cli/forward.zig`, `src/cli/report.zig` and two test comments.

## Files changed

`git diff --name-only 3e5c6580521432853fa6dfc19f209d675f3edbed -- src` with `git diff --numstat`
(the task base is `3e5c6580`; the two `reference.zig`/`layer.zig` rows are round 1's work, which
this round did not re-touch except where noted):

```
205	13	src/cli/forward.zig
237	53	src/cli/forward_test.zig
2	3	src/cli/report.zig
62	10	src/model/attention.zig
61	12	src/model/layer.zig
4	0	src/model/reference.zig
```

This round alone (`git diff --numstat e4d8f2b -- src`, e4d8f2b = round 1's commit):

```
93	1	src/cli/forward.zig
181	13	src/cli/forward_test.zig
2	2	src/cli/report.zig
41	4	src/model/attention.zig
```

What went in this round:

- `src/cli/forward.zig`: `check_block_count(@intCast(config.block_count), refused)` called from
  `check_model` right after the model config is read, so a model deeper than the capture is
  refused before any block steps; its unit test pins both sides of the boundary and the refusal
  text; the `Walk` doc comment no longer claims a null checkpoint for a mixer that runs nowhere.
- `src/cli/forward_test.zig`: `test "a model deeper than the capture records is refused, naming
  both counts"` (a 49-block image, `Error.TooManyBlocks`, refused bytes exactly
  `forward: 49 blocks, the capture records 48 blocks\n`, printed output empty);
  `image_rows_attention_pair` plus `test "two full-attention blocks run one after the other over
  the walk's one cache row"` (fixture size pinned by
  `assert(paths.image_bytes == image_attention_pair_file_bytes_max)`, report pinned line for
  line); the two-block walk test renamed, and its comment and the PLE test's comment rewritten for
  the rule this change makes true.
- `src/model/attention.zig`: `test "reset hands the next token row 0 again, which is what a walk
  between two blocks needs"` with its `/// Test helper` `step_one_at_zero`; `test "the attention
  run carves its views and one cache row at the reference's score scale"`;
  `test "an attention run whose rope metadata refuses frees the run it already carved"`; and the
  `dequantize_vector` rank fix of Summary finding 2.
- `src/cli/report.zig`: two doc sentences stating the old rule (`missing` "when the step that
  would produce this residual does not exist in this build", "a block this build runs no mixer
  over") rewritten to what a null comparison means now.

No file outside `src/` changed.

## Deviations from the plan

1. plan.md:119 dictates the refusal as
   `forward: report: 49 blocks, the capture records 48 blocks\n` — printed on the `report` path.
   It is printed by `check_block_count` in `src/cli/forward.zig`, so the line reads
   `forward: 49 blocks, the capture records 48 blocks` (one `forward:` prefix, not two), and the
   error is raised before the walk rather than while writing the report. Carried from round 1 and
   pinned by the CLI test named above.
2. plan.md:108 renames the two-block walk test to
   `the command walks two blocks: both mixers print numbers`. The name kept as written is the test
   name's prefix; it adds `, and one route says missing` because the same walk's `ffn 1` line
   prints `missing` (the image's capture holds no `ffn_moe_topk-1.bin`).
3. The plan says nothing about the norm tensors' rank (no `dequantize_vector` or
   `dimension_count` appears in plan.md — `grep -n` prints nothing for both). Round 1's
   `>= 2` is false of the real model, so the rank claim is deleted (Summary finding 2).
   No fixture can pin it: `image_row` in `src/cli/forward_test.zig` writes four dimension slots,
   so every synthetic tensor here is rank 4. The rank-1 case is pinned only by the real-model run
   pasted below.
4. §3's table lists `src/model/reference.zig` and `src/model/layer.zig`; both are in the diff
   against the task base (round 1: `captured_block_count`, the attention `step`/`Blocks` wiring).
   This round changed neither.

## Feedback addressed

Round-1 feedback opens `The evaluator did not run: fix these first.` and lists failing gates plus
six survivors. Each:

- `src/cli/forward.zig:54 boundary` (`<=` → `<`) and `:54 guard-delete` (`return;` → `{}`): both
  killed. The unit test beside `check_block_count` holds, in order,
  `expectEqual(@as(u64, 48), model_reference.captured_block_count)`,
  `check_block_count(model_reference.captured_block_count, …)` accepted,
  `check_block_count(model_reference.captured_block_count - 1, …)` accepted, and
  `expectError(Error.TooManyBlocks, check_block_count(49, …))`, then compares the refused file to
  `forward: 49 blocks, the capture records 48 blocks\n`. A `<` refuses 48; the deleted guard falls
  through and writes that line for the accepted calls.
- `src/model/reference.zig:25 limit` (`48` → `49`): the `expectEqual(@as(u64, 48), …)` line above
  pins the constant, and the CLI test's refusal text spells the second count.
- `src/cli/forward.zig:376 arithmetic` (`1.0 / @sqrt(…)` → `1.0 * @sqrt(…)`): killed by
  `test "the attention run carves its views and one cache row at the reference's score scale"`,
  which asserts `run.scale == 0.5` for the fixture's 4-element head. Hand plant: the build prints
  `expected 0.5, found 2`.
- `src/cli/forward.zig:367 statement-delete` (`errdefer gpa.free(memory);`): killed by
  `test "an attention run whose rope metadata refuses frees the run it already carved"` — the
  allocator-checked call that follows the carve, so removing the `errdefer` is a leak the test
  allocator reports.
- `src/model/attention.zig:246 statement-delete` (`self.written = 0;` in `Cache.reset`): pinned by
  `expectEqual(@as(u64, 0), cache.written)` after `cache.reset()` in the reset test, and end to end
  by the two-full-attention walk test. Hand plant of the call site
  (`.attention => if (blocks.attention) |at| at.cache.reset(),` → `.attention => {},`) fails the
  suite: `941/942 tests passed (1 failed)`,
  `cli.forward_test.test.two full-atte…`.
- The gates: `zig build`, `zig build test`, `zig fmt`, `zig build -Doptimize=ReleaseSafe` (the
  `tests-releasesafe` row) and every other row are green; see `## Fitness`.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` after the last edit — `### Fitness: all
gates pass`, exit 0:

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 790 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 22 | track - | 21 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | - | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | - | track - | 1 | no | pass |
| forward-check-layers | forward_layers | - | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | - | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | - | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | - | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | - | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | - | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 867 | track - | 843 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 8 | no | pass |
| mutants-planted | mutants_planted | - | track - | 94 | no | pass |
| mutants-generated | mutants_generated | - | track - | 102 | no | pass |
| size | loc | 43610 | track - | 43130 | no | pass |


The five `real-model` / `forward-check` rows print `-` because `fitness/run.sh` looks for the
model under the stale `Strata-data` path (Summary finding 1); their `previous` column is the last
merged task's history, not this round's measurement.

Mutation pass, as the prompt gives it:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=420 timeout 480 /home/erik/factory/fitness/mutate.sh . \
  "$TMPDIR/mutation4" 3e5c6580521432853fa6dfc19f209d675f3edbed
### Mutation: 20 of 20 mutants killed (lines changed since `3e5c65805214`)

4 did not compile and count for nothing; 301 s. 96 of the lines are in `/// Test helper`
functions, which are never mutated (`src/cli/forward_test.zig` 82, `src/model/attention.zig` 14):
only a hand plant tests them.

No mutant survived.
```

`mutation4.json`: `generated 24 planted 20 killed 20 survived 0 invalid 4 truncated False`,
`"survivors": []`, `mutation_score 1`. No `MUTANTS_OFFSET` continuation was printed, so the pass
covered the changed set. Nothing was added to `tests/equivalent_mutants.jsonl` — there is no
survivor to claim. Because the pass skips test-helper lines, the three product paths it cannot
reach were hand-planted in a `$TMPDIR` copy (cache reset call, the score-scale arithmetic, and the
`check_block_count` call in `check_model`); the last one fails with
`expected error.TooManyBlocks, found error.MissingChecksum`.

## The whole `app forward --check` output

From the `$TMPDIR/fwd` copy (only `model_path` differs from this worktree), command
`$TMPDIR/fwd-out/bin/app forward --check /home/erik/.local/share/factory/reference/m3`, exit
status 0, 214 lines, 165 s:

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x309x130x342x160x46x226 x 10 match
ffn 1 route 157x19x320x225x86x60x165x131x171x128 x 10 match
ffn 2 route 75x12x209x380x286x87x257x338x84x255 x 10 match
ffn 3 route 354x405x357x143x470x205x216x272x190x253 x 10 match
ffn 4 route 196x309x349x245x252x440x469x106x110x410 x 10 differ
ffn 5 route 456x96x180x20x71x236x397x162x420x216 x 10 reordered
ffn 6 route 223x33x283x179x452x346x189x285x256x123 x 10 match
ffn 7 route 174x303x327x346x26x432x242x268x144x357 x 10 match
ffn 8 route 308x456x175x439x263x370x181x3x387x422 x 10 reordered
ffn 9 route 368x411x325x192x203x27x131x350x298x321 x 10 match
ffn 10 route 325x461x107x322x508x246x495x379x148x243 x 10 match
ffn 11 route 132x130x104x4x464x430x393x108x180x361 x 10 reordered
ffn 12 route 28x139x406x300x248x364x433x297x263x329 x 10 match
ffn 13 route 293x466x68x268x366x219x85x170x400x262 x 10 match
ffn 14 route 398x138x29x17x495x339x40x312x180x266 x 10 match
ffn 15 route 283x174x215x103x342x38x188x330x34x200 x 10 differ
ffn 16 route 228x132x487x243x473x32x392x361x379x272 x 10 reordered
ffn 17 route 510x486x136x209x28x135x15x330x48x243 x 10 match
ffn 18 route 449x185x464x35x46x19x116x420x124x448 x 10 match
ffn 19 route 406x293x375x434x413x474x342x8x31x162 x 10 reordered
ffn 20 route 451x497x155x363x179x76x40x131x375x296 x 10 match
ffn 21 route 176x297x235x437x505x507x267x314x46x303 x 10 match
ffn 22 route 456x461x426x218x351x54x276x402x150x422 x 10 match
ffn 23 route 356x470x299x338x285x199x450x150x325x273 x 10 reordered
ffn 24 route 308x456x175x439x263x279x46x181x370x387 x 10 match
ffn 25 route 192x370x150x229x350x322x298x182x147x321 x 10 match
ffn 26 route 461x107x325x508x379x495x228x167x438x417 x 10 match
ffn 27 route 430x361x130x108x132x424x400x104x307x472 x 10 match
ffn 28 route 28x139x406x297x300x248x20x364x131x348 x 10 match
ffn 29 route 293x466x262x170x219x294x68x192x245x400 x 10 match
ffn 30 route 40x266x312x398x490x29x180x137x148x138 x 10 reordered
ffn 31 route 283x174x215x38x199x50x330x411x55x34 x 10 match
ffn 32 route 228x132x243x487x272x392x58x256x142x429 x 10 reordered
ffn 33 route 136x510x486x427x28x209x504x243x105x119 x 10 match
ffn 34 route 449x185x201x464x19x46x116x420x448x194 x 10 reordered
ffn 35 route 406x434x342x293x375x118x4x31x372x492 x 10 match
ffn 36 route 451x363x497x407x76x155x354x248x296x439 x 10 match
ffn 37 route 379x255x46x303x437x420x3x284x267x346 x 10 match
ffn 38 route 456x461x426x54x276x422x112x351x150x279 x 10 match
ffn 39 route 356x323x470x338x334x199x450x325x217x430 x 10 differ
ffn 40 route 309x87x425x178x341x107x229x492x185x358 x 10 match
ffn 41 route 501x283x5x440x391x443x240x206x213x354 x 10 match
ffn 42 route 83x426x56x55x225x212x366x151x217x418 x 10 reordered
ffn 43 route 300x391x388x86x413x508x428x156x306x91 x 10 differ
ffn 44 route 167x79x119x56x33x24x141x209x483x364 x 10 reordered
ffn 45 route 237x452x172x475x193x86x280x397x303x220 x 10 differ
ffn 46 route 196x25x283x128x404x319x348x7x93x186 x 10 match
ffn 47 route 88x450x391x188x8x82x265x357x26x302 x 10 match
layer 0 max_abs 1.4901161193847656e-8 rel_l2 7.8104485826178e-8
layer 1 max_abs 1.61806121468544e-4 rel_l2 1.194217504342637e-3
layer 2 max_abs 5.26154413819313e-4 rel_l2 3.314519530684321e-3
layer 3 max_abs 5.542784929275513e-4 rel_l2 3.671942805599687e-3
layer 4 max_abs 2.321910113096237e-3 rel_l2 1.2348440472922382e-2
layer 5 max_abs 5.021572113037109e-3 rel_l2 8.833264144473194e-3
layer 6 max_abs 4.999399185180664e-3 rel_l2 8.763003982037713e-3
layer 7 max_abs 5.181074142456055e-3 rel_l2 8.749598639448266e-3
layer 8 max_abs 4.73475456237793e-3 rel_l2 8.375059401263351e-3
layer 9 max_abs 4.735708236694336e-3 rel_l2 8.344395870690203e-3
layer 10 max_abs 4.486799240112305e-3 rel_l2 8.077353586753351e-3
layer 11 max_abs 4.429340362548828e-3 rel_l2 8.220874768173665e-3
layer 12 max_abs 4.5855045318603516e-3 rel_l2 8.104369835024845e-3
layer 13 max_abs 4.679441452026367e-3 rel_l2 8.072092395145742e-3
layer 14 max_abs 4.6558380126953125e-3 rel_l2 7.557432277410009e-3
layer 15 max_abs 4.483938217163086e-3 rel_l2 7.934771047660253e-3
layer 16 max_abs 3.4137293696403503e-3 rel_l2 7.412725651168919e-3
layer 17 max_abs 3.4382790327072144e-3 rel_l2 7.389077102796606e-3
layer 18 max_abs 3.252647817134857e-3 rel_l2 7.4092058352294345e-3
layer 19 max_abs 3.113687038421631e-3 rel_l2 7.4271525003706965e-3
layer 20 max_abs 3.6326125264167786e-3 rel_l2 7.441921398606056e-3
layer 21 max_abs 3.661923110485077e-3 rel_l2 7.379930239858434e-3
layer 22 max_abs 3.6571547389030457e-3 rel_l2 7.395883357156316e-3
layer 23 max_abs 3.6034882068634033e-3 rel_l2 7.415869968566028e-3
layer 24 max_abs 5.347728729248047e-3 rel_l2 7.176272079084703e-3
layer 25 max_abs 5.250215530395508e-3 rel_l2 7.227319339862749e-3
layer 26 max_abs 9.227275848388672e-3 rel_l2 6.813126943137711e-3
layer 27 max_abs 7.893562316894531e-3 rel_l2 7.154719551696105e-3
layer 28 max_abs 7.272243499755859e-3 rel_l2 7.234307432069558e-3
layer 29 max_abs 6.583690643310547e-3 rel_l2 7.362857720391488e-3
layer 30 max_abs 6.374835968017578e-3 rel_l2 7.027372068875599e-3
layer 31 max_abs 6.192207336425781e-3 rel_l2 7.901864408826285e-3
layer 32 max_abs 5.911707878112793e-3 rel_l2 7.6801539269361115e-3
layer 33 max_abs 5.8304667472839355e-3 rel_l2 7.779950504120693e-3
layer 34 max_abs 5.449533462524414e-3 rel_l2 7.995906415745057e-3
layer 35 max_abs 6.88934326171875e-3 rel_l2 8.549666501899112e-3
layer 36 max_abs 9.057486057281494e-2 rel_l2 1.2441309808362246e-2
layer 37 max_abs 9.061110019683838e-2 rel_l2 1.2945394530062188e-2
layer 38 max_abs 9.066098928451538e-2 rel_l2 1.2725376982997043e-2
layer 39 max_abs 9.412199258804321e-2 rel_l2 1.370787621611091e-2
layer 40 max_abs 9.351301193237305e-2 rel_l2 1.3714965106768198e-2
layer 41 max_abs 9.309494495391846e-2 rel_l2 1.387253273229508e-2
layer 42 max_abs 9.261709451675415e-2 rel_l2 1.3242144383848293e-2
layer 43 max_abs 9.298521280288696e-2 rel_l2 1.4670841725393801e-2
layer 44 max_abs 9.382504969835281e-2 rel_l2 1.2700021069342626e-2
layer 45 max_abs 9.341491758823395e-2 rel_l2 1.658119643349915e-2
layer 46 max_abs 9.300446510314941e-2 rel_l2 1.9146342779966363e-2
layer 47 max_abs 1.3268089294433594e-1 rel_l2 1.537512494451008e-2
ple_embd max_abs 0e0 rel_l2 0e0
ple_key-1 max_abs 0e0 rel_l2 0e0
ple_value-1 max_abs 0e0 rel_l2 0e0
ple_key_normed-1 max_abs 0e0 rel_l2 0e0
ple_query_normed-1 max_abs 9.5367431640625e-7 rel_l2 1.0325577856297772e-7
ple_gate-1 max_abs 0e0 rel_l2 0e0
ple_gated_value-1 max_abs 0e0 rel_l2 0e0
ple_conv_in-1 max_abs 0e0 rel_l2 0e0
ple_conv_out-1 max_abs 0e0 rel_l2 0e0
ple_out-1 max_abs 1.4901161193847656e-8 rel_l2 7.429789106784446e-8
node 0000-hc_norm-0.bin max_abs 0e0 rel_l2 0e0
node 0001-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0002-hc_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0003-conv_state_at-0.bin missing
node 0004-linear_attn_qkv_mixed-0.bin max_abs 0e0 rel_l2 0e0
node 0005-conv_output_raw-0.bin missing
node 0006-conv_output_silu-0.bin max_abs 2.384185791015625e-7 rel_l2 3.575652698213046e-8
node 0007-q_conv-0.bin max_abs 5.960464477539063e-8 rel_l2 3.283158866057378e-8
node 0008-q_conv_predelta-0.bin max_abs 1.1920928955078125e-7 rel_l2 6.234422791719383e-8
node 0009-k_conv-0.bin max_abs 1.1920928955078125e-7 rel_l2 6.288475648523303e-8
node 0010-k_conv_predelta-0.bin max_abs 5.960464477539063e-8 rel_l2 6.480439824553602e-8
node 0011-v_conv_predelta-0.bin max_abs 2.384185791015625e-7 rel_l2 3.42241338583209e-8
node 0012-alpha-0.bin max_abs 0e0 rel_l2 0e0
node 0013-a_softplus-0.bin missing
node 0014-gate-0.bin max_abs 1.1920928955078125e-7 rel_l2 1.3266618282863565e-9
node 0015-beta-0.bin max_abs 0e0 rel_l2 0e0
node 0016-beta_sigmoid-0.bin max_abs 0e0 rel_l2 0e0
node 0017-state_predelta-0.bin missing
node 0018-new_state-0.bin max_abs 1.1920928955078125e-7 rel_l2 7.780073280429875e-8
node 0019-attn_output-0.bin max_abs 7.450580596923828e-9 rel_l2 8.428704849718601e-8
node 0020-norm-0.bin missing
node 0021-z-0.bin max_abs 0e0 rel_l2 0e0
node 0022-final_output-0.bin max_abs 3.5762786865234375e-7 rel_l2 1.4125730103907282e-7
node 0023-linear_attn_out-0.bin max_abs 1.1920928955078125e-7 rel_l2 1.3305930148638374e-7
node 0024-hc_inject-0.bin max_abs 0e0 rel_l2 0e0
node 0025-hc_combine-0.bin max_abs 1.4901161193847656e-8 rel_l2 1.400896230702242e-7
node 0026-hc_norm-0.bin max_abs 2.384185791015625e-6 rel_l2 1.6678628008438333e-7
node 0027-hc_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0028-hc_mixed-0.bin max_abs 4.76837158203125e-7 rel_l2 1.726010464911403e-7
node 0029-ffn_moe_logits-0.bin max_abs 0e0 rel_l2 0e0
node 0030-ffn_moe_probs-0.bin missing
node 0031-ffn_moe_weights-0.bin missing
node 0032-ffn_moe_weights_sum-0.bin missing
node 0033-ffn_moe_weights_sum_clamped-0.bin missing
node 0034-ffn_moe_weights_norm-0.bin max_abs 0e0 rel_l2 0e0
node 0035-ffn_moe_gate-0.bin missing
node 0036-ffn_moe_up-0.bin missing
node 0037-ffn_moe_swiglu-0.bin missing
node 0038-ffn_moe_down-0.bin missing
node 0039-ffn_moe_weighted-0.bin missing
node 0040-ffn_moe_out-0.bin max_abs 0e0 rel_l2 0e0
node 0041-conv_state_at-1.bin missing
node 0042-ffn_gate-0.bin max_abs 2.384185791015625e-7 rel_l2 9.527139285532373e-8
node 0043-ffn_up-0.bin max_abs 2.384185791015625e-7 rel_l2 4.141991489424666e-8
node 0044-ffn_swiglu-0.bin max_abs 1.4901161193847656e-7 rel_l2 5.8966553267603424e-8
node 0045-ffn_shexp-0.bin max_abs 0e0 rel_l2 0e0
node 0046-shared_expert_gate-0.bin max_abs 0e0 rel_l2 0e0
node 0047-shared_expert_gate_sigmoid-0.bin max_abs 0e0 rel_l2 0e0
node 0048-ffn_shexp_gated-0.bin missing
node 0049-ffn_out-0.bin max_abs 0e0 rel_l2 0e0
node 0050-hc_inject-0.bin max_abs 0e0 rel_l2 0e0
node 0051-l_last-0.bin max_abs 1.4901161193847656e-8 rel_l2 7.8104485826178e-8
node 0052-ple_gate-1.bin max_abs 0e0 rel_l2 0e0
node 0053-ple_gated_value-1.bin max_abs 0e0 rel_l2 0e0
node 0054-ple_conv_out-1.bin max_abs 0e0 rel_l2 0e0
node 0055-hc_norm-1.bin max_abs 2.86102294921875e-6 rel_l2 1.1153898100455841e-7
node 0056-hc_gate-1.bin max_abs 4.8828125e-4 rel_l2 8.335663374033286e-6
node 0057-hc_mixed-1.bin max_abs 2.8133392333984375e-5 rel_l2 6.527179820813778e-6
node 0058-conv_state_at-1.bin missing
node 0059-linear_attn_qkv_mixed-1.bin max_abs 1.9073486328125e-5 rel_l2 1.8310498271873772e-6
node 0060-conv_output_raw-1.bin missing
node 0061-conv_output_silu-1.bin max_abs 4.172325134277344e-7 rel_l2 1.3923385175820294e-6
node 0062-q_conv-1.bin max_abs 2.3283064365386963e-7 rel_l2 1.8331880683874676e-6
node 0063-q_conv_predelta-1.bin max_abs 1.2689270079135895e-6 rel_l2 2.135356176050029e-6
node 0064-k_conv-1.bin max_abs 3.2782554626464844e-7 rel_l2 1.7490607031579238e-6
node 0065-k_conv_predelta-1.bin max_abs 3.248453140258789e-6 rel_l2 2.078902621938822e-6
node 0066-v_conv_predelta-1.bin max_abs 4.172325134277344e-7 rel_l2 1.1347943412902761e-6
node 0067-alpha-1.bin max_abs 5.626678466796875e-5 rel_l2 1.0929438993971935e-5
node 0068-a_softplus-1.bin missing
node 0069-gate-1.bin max_abs 8.797645568847656e-5 rel_l2 1.953401873489347e-5
node 0070-beta-1.bin max_abs 6.097555160522461e-5 rel_l2 1.276565367031675e-5
node 0071-beta_sigmoid-1.bin max_abs 1.385807991027832e-5 rel_l2 5.3147559972797765e-6
node 0072-state_predelta-1.bin missing
node 0073-new_state-1.bin max_abs 1.2516975402832031e-6 rel_l2 5.379193315480985e-6
node 0074-attn_output-1.bin max_abs 8.009374141693115e-8 rel_l2 4.218880192256586e-6
node 0075-norm-1.bin missing
node 0076-z-1.bin max_abs 1.3828277587890625e-5 rel_l2 1.52560578224795e-6
node 0077-final_output-1.bin max_abs 6.079673767089844e-6 rel_l2 3.60260435422473e-6
node 0078-linear_attn_out-1.bin max_abs 1.8775463104248047e-6 rel_l2 2.9012720479098756e-6
node 0079-hc_inject-1.bin max_abs 9.918212890625e-5 rel_l2 1.974709780487307e-6
node 0080-hc_combine-1.bin max_abs 1.4901161193847656e-7 rel_l2 7.615365445337093e-7
node 0081-hc_norm-1.bin max_abs 3.5762786865234375e-5 rel_l2 2.307689376932253e-6
node 0082-hc_gate-1.bin max_abs 1.537799835205078e-5 rel_l2 3.164759314593913e-7
node 0083-hc_mixed-1.bin max_abs 9.059906005859375e-6 rel_l2 2.4036260547027888e-6
node 0084-ffn_moe_logits-1.bin max_abs 2.6702880859375e-4 rel_l2 1.1586512231340393e-5
node 0085-ffn_moe_probs-1.bin missing
node 0086-ffn_moe_weights-1.bin missing
node 0087-ffn_moe_weights_sum-1.bin missing
node 0088-ffn_moe_weights_sum_clamped-1.bin missing
node 0089-ffn_moe_weights_norm-1.bin max_abs 1.3232231140136719e-5 rel_l2 5.331947646434546e-5
node 0090-ffn_moe_gate-1.bin missing
node 0091-ffn_moe_up-1.bin missing
node 0092-ffn_moe_swiglu-1.bin missing
node 0093-ffn_moe_down-1.bin missing
node 0094-ffn_moe_weighted-1.bin missing
node 0095-ffn_moe_out-1.bin max_abs 2.382919192314148e-4 rel_l2 3.3908409875629364e-3
node 0096-ffn_gate-1.bin max_abs 4.4280290603637695e-4 rel_l2 3.2307077351059006e-4
node 0097-ffn_up-1.bin max_abs 5.365610122680664e-4 rel_l2 5.998172680596885e-4
node 0098-ffn_swiglu-1.bin max_abs 1.4525651931762695e-4 rel_l2 5.120096931448755e-4
node 0099-ffn_shexp-1.bin max_abs 3.055557608604431e-4 rel_l2 3.249773931791966e-3
node 0100-shared_expert_gate-1.bin max_abs 2.9087066650390625e-5 rel_l2 1.9216279780213012e-5
node 0101-shared_expert_gate_sigmoid-1.bin max_abs 4.291534423828125e-6 rel_l2 2.3789541853073145e-5
node 0102-ffn_shexp_gated-1.bin missing
node 0103-ffn_out-1.bin max_abs 2.4104490876197815e-4 rel_l2 3.3045404846327926e-3
node 0104-hc_inject-1.bin max_abs 6.4849853515625e-5 rel_l2 2.444228089943949e-6
node 0105-l_last-1.bin max_abs 1.61806121468544e-4 rel_l2 1.194217504342637e-3
logits missing
```

## Concerns

- **What is not done.** The task's acceptance clause "every route line must `match`" fails on the
  real model: 32 match, 11 `reordered`, 5 `differ` of 48. Every layer line now has numbers, and
  the first one that moves is the first full-attention block (`layer 1 … rel_l2 1.194217504342637e-3`
  against `layer 0 … 7.8104485826178e-8`); the last is
  `layer 47 max_abs 1.3268089294433594e-1 rel_l2 1.537512494451008e-2`. The attention step runs to
  completion and its order of magnitude is right, so the residual error is a detail of the step —
  candidates the node lines do not name, because the m3 capture's 106 node files hold no
  attention-internal tensor for these blocks (they are all `hc_*`, `ple_*`, and the DeltaNet chain).
  Diagnosing it needs attention-internal capture nodes or a per-tensor scratch dump, which this
  task's plan does not build.
- **The model path is a human decision, not this task's.** `src/cli/forward.zig:33` and
  `fitness/run.sh`'s model default both name `/home/erik/Documents/gits/Strata-data/models/IQ3_S/`,
  which is gone; the shards live under `Strata/data/models/IQ3_S/`. Until one of them moves, the
  `real-model-inspect` and every `forward-check*` row stays `-` and its gate passes on a null. The
  history row `forward-check-routes | forward_routes_matched | - | track - | 3` shows the last
  merged task reached only 3 matching routes, so the acceptance clause was already failing before
  this task — but it was failing with `missing` lines; now it fails with numbers.
- **The rank-1 norm tensors are pinned by no test** (Deviations 3): `image_row` writes four
  dimension slots, so every fixture tensor is rank 4 and no mutant of the deleted
  `dimension_count >= 2` line exists. The evidence is the panic paste and the run that followed the
  fix.
- `assert_density` prints `2` against a `>= 2` gate: at the edge. The `dequantize_vector` fix
  replaced one rank assert and one loop assert with two slot asserts, so it did not fall.
- `allocation_sites` tracks `22` against the previous `21`; not gated. `tests` is 790 against the
  base's 784 (`tests-never-shrink` pass), and `zig build test --summary all` prints
  `Build Summary: 31/31 steps succeeded` / `test success`, exit 0.
- `cache_elements(shape, 0)` refuses with `CacheLengthMismatch` and is tested on two shapes
  (`src/model/attention.zig:680-681`), with `Cache.from_slice(…, 0)` at `:699`; `rows >= 1` is
  priced as `2 * cache_elements + score scratch` (`:676-678`).
- The `$TMPDIR/fwd` copy used for the real run is a diagnostic outside the worktree; the worktree's
  own `model_path` is unchanged, and nothing in `tests/` reads the real model (AGENTS.md).
