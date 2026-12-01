# T-102, round 3 — implementer

## Summary

Round 3 changes two things, both named by `round-2/feedback.md`: a new walk test that pins the
argument direction of `keeps_same_experts` at its call site, and the corrected element count in
`src/model/layer.zig:72`'s comment. No product line changed: the whole delta is one test and one
comment.

Round-3 delta (`git diff --numstat HEAD -- src tests bench build.zig build.zig.zon`):

```
31	0	src/cli/forward.zig
1	1	src/model/layer.zig
```

Whole-task delta (`git diff --numstat 426d27fbd03719f908376d1f243a7dc514bb45df -- src tests bench build.zig build.zig.zon`):

```
995	368	src/cli/forward.zig
1	0	src/model.zig
643	0	src/model/layer.zig
295	0	src/model/reference.zig
2	0	tests/equivalent_mutants.jsonl
```

New test, `src/cli/forward.zig:2391` (its call and its expectation):

```zig
    try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 1 }, 2);
...
            "ffn 0 route 0x1 x 2 differ\n" ++ // 0 is missing from the capture's two slots
```

Corrected comment, `src/model/layer.zig:72`:

```
-        total += part; // 34 000 for the real model, nowhere near `maxInt(u64)`
+        total += part; // 44 164 for the real model, nowhere near `maxInt(u64)`
```

Both measured this session, in a `$TMPDIR/t102/copy` of the tree with
`ZIG_LOCAL_CACHE_DIR=ZIG_GLOBAL_CACHE_DIR=$TMPDIR/t102/zcache` (cold build 51.8 s):

```
Build Summary: 31/31 steps succeeded; 820/820 tests passed
```

exit 0 — 819 blocks before this round's test, 820 after it.

The pin, by hand, because no mutation operator swaps one call's arguments. Plant
`keeps_same_experts(expected, ids)` at `src/cli/forward.zig:545` in the copy (the shipped call is
`keeps_same_experts(ids, expected)`), then `zig build test --summary all`:

```
error: 'cli.forward.test.a route the capture recorded with one expert twice says differ' failed:
       ====== expected this output: =========
       input max_abs 0e0 rel_l2 0e0
       ffn 0 route 0x1 x 2 differ
       ffn 1 route  x 0 missing
       layer 0 max_abs 0e0 rel_l2 0e0
       layer 1 missing
       logits missing
       ␃

       ======== instead found this: =========
       input max_abs 0e0 rel_l2 0e0
       ffn 0 route 0x1 x 2 reordered
       ffn 1 route  x 0 missing
       layer 0 max_abs 0e0 rel_l2 0e0
       layer 1 missing
       logits missing
       ␃

       ======================================
       First difference occurs on line 2:
       expected:
       ffn 0 route 0x1 x 2 differ
```

with the summary lines `+- run test 499 pass, 1 fail (500 total); 1 leaks` and
`Build Summary: 29/31 steps succeeded (1 failed); 499/500 tests passed (1 failed)`, exit 1. On the
same copy with the plant removed, the same binary reports `+- run test 500 pass (500 total)`, exit
0, and `diff -r` of `src` and `tests` against the worktree printed nothing (`COPY_RESTORED_IDENTICAL`).
The one `error:` line of the planted run is the new test; the green run's log holds none.

The comment's number, measured from the product's own parser and its own `shape`:

```
$ app inspect <shard 0> | grep -E "embedding_length|hyper_connection|block_count"
block_count = 48
embedding_length = 2560
hyper_connection_count = 4
hyper_connection_low_rank = 320
```

and, in the copy, a scratch `test` block calling `model_layer.shape` with a `weights.Derived` of
those values (`hc_dim = hc * embd = 10240`, the relation `shape` asserts; the other fields set to 1,
which `shape` never reads):

```
REAL total_elements 44164 row_elements 10240 hc_dim 10240
```

That scratch block lives only in `$TMPDIR/t102/copy`; the worktree holds no probe file, and
`git status --short` after the round is `M src/cli/forward.zig`, `M src/model/layer.zig`.

Real-model acceptance, re-run this round with the tree as shipped
(`ReleaseSafe`, `timeout 840`, 10.8 s):

```
$ app forward --check /home/erik/.local/share/factory/reference/m3   # exit 0, 98 lines, 0 bytes stderr
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered
ffn 1 route 157x86x320x19x165x225x60x131x427x128 x 10 differ
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
$ grep -c "differ$"; grep -c "reordered$"; grep -c "^ffn .*missing$"
32
4
12
```

`--json` (exit 0, 98 lines, 0 bytes of standard error), lines 1-3 verbatim, and the verdict tally
`32 "verdict":"differ"`, `4 "verdict":"reordered"` (the 12 attention blocks carry `null`):

```
{"checkpoint":"input","max_abs":0e0,"rel_l2":0e0}
{"checkpoint":"ffn","layer":0,"ids":[71,215,32,286,130,309,342,160,46,226],"count":10,"expected":[71,215,32,286,309,130,342,160,46,226],"verdict":"reordered"}
{"checkpoint":"ffn","layer":1,"ids":[157,86,320,19,165,225,60,131,427,128],"count":10,"expected":[157,19,320,225,86,60,165,131,171,128],"verdict":"differ"}
```

Layer 0 sits inside the tolerance `guidance.md` sets and `fitness/holistic/m3/README.md:61` records
(`rel_l2 <= 2e-2`, `max_abs <= 5e-3`); the route passes by that README's own rule for a
`reordered` set. Layers 1 and 2 run and report; they are not judged.

## Files changed

- `src/cli/forward.zig` — `+31` this round: one new test,
  `a route the capture recorded with one expert twice says differ` (line 2391), in the shape of the
  `differ` test above it: the two-block image walk with `ffn_moe_topk-0.bin` holding `{1, 1}`
  against the gate's `{0, 1}`, expecting the whole six-line report.
- `src/model/layer.zig` — `+1 -1`: the figure in `shape`'s running-sum comment, 34 000 → 44 164.
- Nothing else. `tests/equivalent_mutants.jsonl` is untouched this round: no new claim, and the
  argument swap is now pinned rather than claimed.

## Deviations from the plan

None for round 3's changes: the test and the comment come from `round-2/feedback.md`, and both stay
inside plan §4's shapes (no new function, no new verdict, no new error).

Carried, unchanged from round 2 because `plan.md` is outside the paths this role may write: plan
§4 prices one layer run at a figure that is not the model's.

```
$ grep -n "62 208" factory/runs/T-102/20261201T203446Z/plan.md
91:  model, 62 208 values, 248 832 bytes) and `layer_run` allocates `blocks * used` ids twice (20 ids
```

The measured value for this model is 44 164 f32 = 176 656 bytes (`REAL total_elements 44164`,
above). `src/model/layer.zig:72` now carries the measured number; plan.md:91 still carries its own.

## Feedback addressed

1. **`src/cli/forward.zig:545`, the argument direction of `keeps_same_experts`.** Added the walk
   case the item asked for, with exactly its fixture: `walk_image_capture(io, alloc, &out,
   &refused, &[_]u32{ 1, 1 }, 2)` and a whole-report expectation whose route line is
   `ffn 0 route 0x1 x 2 differ`. The shipped direction (`ids`, then `expected`) is kept, and the
   reader still refuses only a negative id — no duplicate check was added to
   `model/reference.zig:routing`. Evidence is the hand plant above: green copy 500/500 exit 0;
   with the swap planted on top of the new test, 499/500 exit 1, failing on the
   `differ`/`reordered` word. The gap is exactly the repeated-id capture list: with two equal-length
   lists of distinct ids both directions answer alike, which is why this fixture, and not another
   id pair, is the pin. This round's Concerns replaces round 2's sentence that the swap is
   "unpinable and unclaimed".
2. **`src/model/layer.zig:72`, the wrong figure.** Corrected to `44 164`, measured this session from
   the product's `inspect` values (2560, 4, 320) through the product's own `shape`: 4 × 10 240 +
   2 × 320 + 4 + 2 560 = 44 164, printed by a scratch call as `REAL total_elements 44164`. The
   sentence's point ("nowhere near `maxInt(u64)`") is unchanged, and `plan.md:91`'s different
   number is outside the writable paths, so it is recorded above instead of edited.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — `### Fitness: all gates pass`, exit 0
(62 s):

| fitness function | metric | value | threshold | gate | result |
|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | yes | pass |
| tests | test_ok | 1 | == 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | yes | pass |
| assertion-density | assert_density | 2.0022371364653244 | >= 2 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | yes | pass |
| tests-never-shrink | tests | 668 | no_decrease - | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | no | pass |
| layering | layer_violations | 0 | <= 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.315 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | no | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | no | pass |
| fuzz-coverage | fuzz_edges | 888 | track - | no | pass |
| mutation-score | mutation_score | - | track - | no | pass |
| mutation-runs | mutation_ok | - | == 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | no | pass |
| mutants-invalid | mutants_invalid | - | track - | no | pass |
| mutants-planted | mutants_planted | - | track - | no | pass |
| size | loc | 34178 | track - | no | pass |

The three `mutation_*` rows print `-` because `run.sh` had no `FITNESS_MUTATION_BASE`; the pass
itself ran, over every line changed since the task base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 426d27fbd03719f908376d1f243a7dc514bb45df
### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd03719f908376d1f243a7dc514bb45df`)
19 did not compile and count for nothing; 117 s.
No mutant survived.
```

exit 0; the 2 not killed are the two `errdefer` deletions already claimed in
`tests/equivalent_mutants.jsonl` (`src/cli/forward.zig:326`, `src/cli/forward.zig:406`), listed by
the report as claimed equivalent and unchanged this round.

`zig build` exit 0, `zig build test` exit 0, `zig fmt --check src build.zig` exit 0 (the tree was
already formatted; `zig fmt src build.zig` before these changed nothing). Longest line among the
lines added this round: 99 columns.

## Concerns

- **The argument-direction pin holds only against a repeated recorded id.** The new test is the
  whole gap: with `{1, 1}` recorded against the gate's `{0, 1}`, the shipped
  `keeps_same_experts(ids, expected)` answers `differ` and the swapped
  `keeps_same_experts(expected, ids)` answers `reordered`, which the plant above shows failing. A
  capture list of distinct ids tells the two directions apart in no case, and `fitness/mutate.sh`
  plants no argument swap, so this pin exists only as a test — nothing in the tool re-checks it.
  The helper's own `{0, 1}` against `{1, 1}` case (`forward.zig:1670`) pins the function's parameter
  roles, not the call site's, so it does not cover this.
- **`assert_density` has one assert of headroom.** 2.0022371364653244 = 895 density asserts over
  `density_functions` 447; 894/447 = 2.0 exactly, which still meets `>= 2`, so dropping one of
  `block_checkpoint`'s new asserts would not fail the gate. Plan §2's "919 asserts over 446
  functions" and §8's "922 over 447" carry the same slip as round 2 recorded (`922/447 = 2.0626`);
  the analyzer's `asserts` metric (922 over 550 functions) is not the density numerator.
- **`block_checkpoint` is still the tree's longest function** at 65 lines against the 70 cap — five
  lines of room for T-103's PLE term.
- **Layers 1 and 2 stay far outside tolerance** (`rel_l2` 4.4245398798302865e-1 and
  3.694771612947334e-1) because PLE is missing; they run, report, and belong to T-103. The 32
  `differ` route lines are the ggml matvec ordering tasks' (T-136..T-138), as plan §9 says.
- **The layer's real cost, for whoever prices the next task:** one run of
  `model_layer.shape` for this model is 44 164 f32 = 176 656 bytes (measured above), not
  plan.md:91's 62 208 values / 248 832 bytes.
- **`write_report`'s `assert(checkpoints.len <= 48)`** (`src/cli/forward.zig:170`) asserts on a
  model-file value: `model/config_rules.zig` bounds `block_count` only by divisibility, so a
  49-block model with a 49-residual capture would panic where TigerStyle asks for an error. Not
  reachable through any fixture (the image holds 2 blocks, `write_digest_list` caps its table at 7
  rows), and round 2 judged it and did not queue it; converting it to an error would spend the one
  assert of density headroom for a model that does not exist. Unchanged this round.
- **`fuzz_edges` is a track metric**: 888 this round, 844 and 823/888 across earlier rounds on diffs
  that touch no fuzzed code. Treated as noise, as rounds 1 and 2 judged.
