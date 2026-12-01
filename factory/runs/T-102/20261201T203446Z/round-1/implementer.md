# T-102 round 1 — implementer report

## Summary

The worktree started from the reviewed tree of the earlier attempt, applied exactly as the guidance
orders (`git diff e9eaa8d 7c0f818 -- src tests build.zig build.zig.zon | git apply`), and `zig build
test` was green on it before any edit of this round. This round built only what the human answer
added to it:

1. **Routing compares as a set, and the verdict word says which case holds.** `Route_verdict` is
   `missing / match / reordered / differ`. `block_checkpoint` compares the two lists with
   `std.mem.eql`, and when that is false it asks `keeps_same_experts` — same count, and every id of
   our gate's list present in the capture's — which answers `.reordered` or `.differ`. The JSON line
   drops the boolean `match` for a string field `verdict` (`"match"`, `"reordered"`, `"differ"`, or
   `null` when no comparison ran), because a boolean cannot carry the third state. The text line and
   the JSON field print the same word.
2. **A block whose gate keeps no expert reads no routing file.** In `block_checkpoint`,
   `const used: u64 = blocks.ffn_shape.used;` and the capture read is guarded by `if (used != 0)`;
   that block's verdict is `.missing`, the word the command already prints when nothing was
   compared. `read_route`'s `assert(expected.len > 0)` is kept, which is what makes the guard
   load-bearing: the walk test at `expert_used_count = 0` is its negative space, and the guidance
   measured 7 crashes at that assert without the guard.
3. **The equivalent-mutant reason names `walk_runs`, not `walk_run`.** A check of the file answers
   `bare walk_run: 0`, `walk_runs: 1`, and the four asserts and the struct literal that reason
   describes are the ones in `walk_runs`.

Tests: three new, one renamed, all in `src/cli/forward.zig`.

- `a route the capture recorded in another order says reordered` — renamed from `... says differ`,
  now expects `ffn 0 route 0x1 x 2 reordered` and `"expected":[1,0],"verdict":"reordered"`.
- `a route the capture recorded for other experts says differ` — the capture holds `0, 2` against
  the gate's `0, 1`, and the line and the JSON both say `differ`.
- `a block whose gate keeps no expert runs its layer and reads no routing file` — the image states
  `qwen4exp.expert_used_count = 0` and no `ffn_moe_topk-0.bin` is written; the report is
  `ffn 0 route  x 0 missing` with `layer 0 max_abs 0e0 rel_l2 0e0`, so the layer ran and the reader
  refused nothing.
- `the ids of the experts a gate kept, against the ids the capture recorded` — `keeps_same_experts`
  directly, six cases: equal lengths, one list shorter, a different count, `1, 3, 9` against
  `9, 3, 1`, `1, 1` against `0, 1`, and two empty lists.

The JSON expectations of the three report-level tests now read `"verdict":"match"`,
`"verdict":"differ"`, `"verdict":"reordered"` and `"verdict":null`. The analyzer's `tests` metric
moved 664 to 667.

### Acceptance, measured in this session

`zig build run --prefix "$TMPDIR/zig-out" -- forward --check /home/erik/.local/share/factory/reference/m3/`
exited 0 in 52 s and printed 98 lines; the `--json` form (the flag after the directory) exited 0 in
49 s. Block 0's route line, and the layers the task names:

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
layer 3 missing
logits missing
```

The same record as JSON:

```
{"checkpoint":"ffn","layer":0,"ids":[71,215,32,286,130,309,342,160,46,226],"count":10,"expected":[71,215,32,286,309,130,342,160,46,226],"verdict":"reordered"}
```

Against the tolerance the humans fixed (`fitness/holistic/m3/README.md`, "Tolerance") — block 0
passes at `rel_l2 <= 2e-2` and `max_abs <= 5e-3` — the measured `1.0235526084745088e-2` and
`1.3507455587387085e-3` are inside both. Block 0's ten ids are the capture's ten with positions 4
and 5 transposed (`130,309` against `309,130`), which the route line now reports as `reordered`:
the guidance's item 1 makes set-equality the item and order not a defect at this stage. The verdict
tally over the 48 route lines, counted with `grep -o " x 10 [a-z]*" | sort | uniq -c` and
`grep -o " x 0 missing" | wc -l`: 32 `differ`, 4 `reordered`, 12 `missing`.

The whole report, verbatim:

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered
ffn 1 route 157x86x320x19x165x225x60x131x427x128 x 10 differ
ffn 2 route 75x12x209x380x286x87x257x255x338x272 x 10 differ
ffn 3 route  x 0 missing
ffn 4 route 196x349x245x309x440x252x410x257x106x447 x 10 differ
ffn 5 route 456x96x180x20x236x216x71x169x11x446 x 10 differ
ffn 6 route 223x33x179x452x283x189x285x346x152x329 x 10 differ
ffn 7 route  x 0 missing
ffn 8 route 308x456x175x181x263x439x422x3x387x370 x 10 reordered
ffn 9 route 368x68x203x321x192x325x96x411x102x298 x 10 differ
ffn 10 route 461x325x107x495x322x508x246x164x379x358 x 10 differ
ffn 11 route  x 0 missing
ffn 12 route 28x139x406x433x364x248x421x297x435x201 x 10 differ
ffn 13 route 293x68x466x268x400x219x85x158x294x366 x 10 differ
ffn 14 route 398x495x138x339x312x40x29x17x266x168 x 10 differ
ffn 15 route  x 0 missing
ffn 16 route 228x132x487x243x272x32x361x142x392x473 x 10 differ
ffn 17 route 486x510x136x209x84x15x28x330x135x126 x 10 differ
ffn 18 route 449x185x464x46x35x116x19x420x124x357 x 10 differ
ffn 19 route  x 0 missing
ffn 20 route 451x497x363x179x439x40x39x268x407x375 x 10 differ
ffn 21 route 255x379x3x235x437x297x176x46x420x189 x 10 differ
ffn 22 route 456x426x461x276x54x422x150x351x218x402 x 10 reordered
ffn 23 route  x 0 missing
ffn 24 route 308x456x175x263x439x181x46x279x231x295 x 10 differ
ffn 25 route 192x370x150x218x298x350x147x321x182x202 x 10 differ
ffn 26 route 461x107x325x508x495x379x228x167x341x417 x 10 differ
ffn 27 route  x 0 missing
ffn 28 route 28x406x139x248x297x300x20x364x409x490 x 10 differ
ffn 29 route 293x294x466x170x400x262x219x68x165x192 x 10 differ
ffn 30 route 398x312x266x137x40x501x445x29x490x257 x 10 differ
ffn 31 route  x 0 missing
ffn 32 route 228x132x243x272x487x392x58x256x142x429 x 10 reordered
ffn 33 route 486x136x510x126x243x28x84x105x504x209 x 10 differ
ffn 34 route 449x185x464x201x19x116x46x194x501x196 x 10 differ
ffn 35 route  x 0 missing
ffn 36 route 451x497x363x76x407x439x155x354x78x55 x 10 differ
ffn 37 route 255x379x3x46x284x437x346x420x267x189 x 10 differ
ffn 38 route 456x461x426x54x276x422x150x112x179x351 x 10 differ
ffn 39 route  x 0 missing
ffn 40 route 309x425x87x178x449x341x229x492x40x357 x 10 differ
ffn 41 route 501x283x443x5x240x391x440x206x213x347 x 10 differ
ffn 42 route 83x426x55x56x225x418x105x21x366x422 x 10 differ
ffn 43 route  x 0 missing
ffn 44 route 79x167x119x33x274x364x145x141x24x56 x 10 differ
ffn 45 route 237x452x280x172x193x148x86x475x80x397 x 10 differ
ffn 46 route 283x196x25x128x404x319x348x435x93x186 x 10 differ
ffn 47 route  x 0 missing
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
layer 3 missing
layer 4 max_abs 2.4594102427363396e-1 rel_l2 3.8899183648394353e-1
layer 5 max_abs 3.1037235260009766e-1 rel_l2 2.0251590523301227e-1
layer 6 max_abs 3.1266355514526367e-1 rel_l2 2.0454924159618923e-1
layer 7 missing
layer 8 max_abs 2.8136491775512695e-1 rel_l2 2.868621969450045e-1
layer 9 max_abs 2.8132009506225586e-1 rel_l2 2.859258630133625e-1
layer 10 max_abs 2.806670665740967e-1 rel_l2 2.768381884119749e-1
layer 11 missing
layer 12 max_abs 2.2938651964068413e-1 rel_l2 3.04393554523756e-1
layer 13 max_abs 2.293892540037632e-1 rel_l2 3.028485584456454e-1
layer 14 max_abs 2.2935841605067253e-1 rel_l2 2.837125936035797e-1
layer 15 missing
layer 16 max_abs 2.2885344550013542e-1 rel_l2 2.943894380338331e-1
layer 17 max_abs 2.2862711548805237e-1 rel_l2 2.926477213498882e-1
layer 18 max_abs 2.2863229736685753e-1 rel_l2 2.9214284245204497e-1
layer 19 missing
layer 20 max_abs 2.473132610321045e-1 rel_l2 2.9393895686467086e-1
layer 21 max_abs 2.7858689427375793e-1 rel_l2 2.9422202984854695e-1
layer 22 max_abs 3.071167767047882e-1 rel_l2 2.934630330479663e-1
layer 23 missing
layer 24 max_abs 4.0244269371032715e-1 rel_l2 2.884059467278098e-1
layer 25 max_abs 4.068305492401123e-1 rel_l2 2.9058525948722386e-1
layer 26 max_abs 6.091155409812927e-1 rel_l2 2.726559528191996e-1
layer 27 missing
layer 28 max_abs 4.929565191268921e-1 rel_l2 3.308820973608335e-1
layer 29 max_abs 5.738076269626617e-1 rel_l2 3.3841910517111373e-1
layer 30 max_abs 5.71570634841919e-1 rel_l2 3.215849929984337e-1
layer 31 missing
layer 32 max_abs 6.847457885742188e-1 rel_l2 3.9750688604808565e-1
layer 33 max_abs 7.098541259765625e-1 rel_l2 4.074479429914737e-1
layer 34 max_abs 7.11150050163269e-1 rel_l2 4.091699798499955e-1
layer 35 missing
layer 36 max_abs 1.2877111434936523e0 rel_l2 3.8745521789187354e-1
layer 37 max_abs 1.4405428171157837e0 rel_l2 3.866987999976459e-1
layer 38 max_abs 1.6019870042800903e0 rel_l2 4.2307200956383034e-1
layer 39 missing
layer 40 max_abs 1.6240301132202148e0 rel_l2 4.9303455109266325e-1
layer 41 max_abs 1.580674648284912e0 rel_l2 4.880211815961351e-1
layer 42 max_abs 1.5890446901321411e0 rel_l2 4.9007765116221463e-1
layer 43 missing
layer 44 max_abs 3.73551607131958e0 rel_l2 4.088370555457296e-1
layer 45 max_abs 3.7374768257141113e0 rel_l2 4.178145950519366e-1
layer 46 max_abs 3.9277634620666504e0 rel_l2 4.443072293711429e-1
layer 47 missing
logits missing
```

The whole-layer unit test on a synthetic small model is the walk over the two-block image
(`walk_image_capture` driving the whole `check_model` command over a generated GGUF), which pins the
route line, the layer line and the missing line in one text; `src/model/layer.zig` carries the
two-stream layer test `one whole layer runs mix, mixer, combine, mix, feed forward, combine`, which
the guidance's own plant of a deleted `combine` killed.

## Files changed

`git diff --numstat 426d27fbd03719f908376d1f243a7dc514bb45df`:

```
1	0	factory/runs/T-102/20261201T203446Z/orchestrator.md
24	0	factory/runs/T-102/20261201T203446Z/task.md
962	368	src/cli/forward.zig
1	0	src/model.zig
295	0	src/model/reference.zig
2	0	tests/equivalent_mutants.jsonl
```

`src/model/layer.zig` is a new file and so is not in that table (`git status --short` prints
`?? src/model/layer.zig`); it is 643 lines and came from the reviewed tree untouched by this round.
The `factory/runs/T-102/20261201T203446Z/orchestrator.md` row is the orchestrator's own `started
T-102` journal line, not a write of this role. `factory/runs/T-102/20261201T203446Z/plan.md` is this
run's plan, written before the first build edit.

What this round changed in `src/cli/forward.zig`: `Route_verdict` gained `.reordered`;
`keeps_same_experts` is new (6 lines); `block_checkpoint` gained the `used != 0` guard, the four-arm
verdict chain and three new asserts (it measures 65 lines, against the `fn_lines_max <= 70` gate);
`print_route` gained the word table and the JSON `verdict` field; `write_report`'s doc comment names
the field; and the fixture helpers `add_image_metadata`, `image_file`, `write_image_capture` and
`walk_image_capture` take an `expert_used_count` value named `kept`.

## Deviations from the plan

1. **The set comparison is a function of its own, not a block inside `block_checkpoint`.** The plan
   read: "No new product function: `fitness/manifest.json`'s `assert_density` is a `>= 2.0` floor and
   the tree measured exactly 2.0 (892 asserts over 446 functions of 5 lines or more), so a new
   function of 5 lines or more with no assertion of its own fails that gate on its own." Measured on
   this tree the ratio before the change is 919 asserts over 446 functions; with `keeps_same_experts`
   (6 lines, no assert of its own) plus three new asserts in `block_checkpoint` it measures 2.0022
   over 447 functions, above the floor. The helper is also what lets the set rule be pinned
   directly: the `1, 1` against `0, 1` case — a count of two that does not hold two experts — cannot
   reach it through the walk, because a top-k list cannot repeat an expert. `plan.md` sections 2 and
   4 now state the shipped shape.
2. **The guard reads `var recorded: bool = false; if (used != 0) recorded = try read_route(...)`**
   rather than the plan's `const recorded: bool = if (used == 0) false else try read_route(...)`:
   `zig fmt` breaks that expression over eight lines and its argument list puts the call past 100
   columns, against `line_length_max <= 100`. Same behaviour, and `block_checkpoint` stays at 65 of
   the 70 lines the gate allows. `plan.md` section 4 quotes the shipped line.
3. **Two test names differ from the plan's section 7.** The zero-expert case shipped as
   `a block whose gate keeps no expert runs its layer and reads no routing file` (the plan wrote
   "kept"), and `the ids of the experts a gate kept, against the ids the capture recorded` is new
   there for deviation 1's pins. The fixture parameter is named `kept`, not `used`: `image_file`
   already holds a local `used` counting bytes of the data section, and Zig refuses the shadow.

## Fitness

`env FITNESS_### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 125 s.ATION_BASE=426d27fbd03719f908376d1f243a7dc514bb45df ### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 125 s.ATION_JOBS=2
/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-last"` exited 0 and printed
`### Fitness: all gates pass`. Every row of that run:

```
### Fitness: all gates pass
| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0022371364653244 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 667 | no_decrease - | 646 | yes | pass |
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
| doc-lines-deleted | doc_lines_deleted | 52 | track - | 10 | no | pass |
| fuzz-coverage | fuzz_edges | 887 | track - | 871 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 19 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 70 | track - | 84 | no | pass |
| size | loc | 34145 | track - | 32611 | no | pass |
```

Commands run before reporting, with their exits:

```
zig fmt src build.zig                        0
zig build                                    0
zig build test                               0
zig build -Doptimize=ReleaseFast             0
zig build -Doptimize=ReleaseSmall            0
fitness/run.sh (no mutation base)            0   all gates pass
fitness/run.sh (with FITNESS_### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 125 s.ATION_BASE)  0   all gates pass
```

The mutation pass the prompt orders, `### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 125 s.ATION_JOBS=2 ### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 125 s.ATION_BUDGET_S=600 timeout 840
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
426d27fbd03719f908376d1f243a7dc514bb45df`, exited 0 and printed:

```
### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 125 s.
```

0 survivors, and the two claims the earlier attempt's evaluation accepted are the ones in
`tests/equivalent_mutants.jsonl`: the `errdefer gpa.free(expected)` of `layer_run` and the
`errdefer layer.deinit(gpa)` of `walk_runs`. Nothing was claimed or dropped this round; the run's
metrics read `mutants_generated` 89, `mutants_planted` 70, `mutants_killed` 68, `mutants_survived`
0, `mutants_equivalent` 2, `mutants_invalid` 19.

## Concerns

- 32 of the 48 route lines answer `differ` on the real model. Only block 0 is judged; the rest carry
  the PLE injection this build does not have (T-103) and the matvec arithmetic T-134 ports. The
  report says so in the word it prints instead of hiding it.
- `layer 3`, `layer 7` and the rest of that family print `missing` because this build binds no mixer
  over an attention block (T-104); `logits missing` is the output projection, out of scope here.
- `assert_density` reads 2.0022 against a `>= 2` floor — three asserts of slack over 447 functions.
  Removing an assert from these files without a replacement fails that gate.
- `zig build test` on this tree prints three failure-looking lines (`expected error.TooManyExperts,
  found void`, `expected 1, found 2`, one `slices differ` table) and one `failed command:` line
  while exiting 0. Measured in a clean copy of the task base (`git archive 426d27fb...` into
  `$TMPDIR/base102`): the same three messages, the same single `failed command` line, exit 0. It is
  pre-existing and this diff did not touch it.
- `src/cli/forward.zig` now measures 2 580 lines. The guidance says T-133 splits it; nothing was
  restructured here.
