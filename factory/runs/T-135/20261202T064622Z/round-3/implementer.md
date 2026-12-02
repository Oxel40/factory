# T-135 round 3 — implementer report

## Summary

Round 3 changed **no line** of `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon`: `git
status --short` prints nothing and the task diff is byte-identical to round 2's. The round's one
feedback item is a gate that failed for a reason outside the diff — `mutation_ok` "could not run" —
so this round's work was to run the gate's own command over the whole diff and measure what the
failure costs. It passes on this tree:

```
$ FITNESS_MUTATION_BASE=8d4822ffcee81b36b6db54fd6e9918b96754cd40 MUTATION_JOBS=2 \
    MUTATION_BUDGET_S=600 timeout 830 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-mut"
run.sh exit=0            (real 11m23.667s)
$ grep -E "FAIL|all gates|could not run" "$TMPDIR/fitness-mut.stdout"
### Fitness: all gates pass
$ jq -c '.pass, .metrics.mutation_ok, .metrics.mutants_survived, .metrics.mutation_score' \
    "$TMPDIR/fitness-mut.json"
true
1
0
1
```

The mutation pass itself, the prompt's command, run three times against the task base. The 600 s
budget truncates it (79 and 91 of 95 mutants), so a third pass with `MUTATION_BUDGET_S=700` covers
all of them — every mutant the tool generates for this diff ran, and none survived:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 830 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation" 8d4822ffcee81b36b6db54fd6e9918b96754cd40
exit=0        real 10m3.325s
### Mutation: 71 of 72 mutants killed (lines changed since `8d4822ffcee8`)
7 did not compile and count for nothing; 602 s. Only the first 79 of 95 ran.
No mutant survived.

$ FITNESS_MUTATION_BASE=… MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 830 run.sh . "$TMPDIR/fitness-mut"
### Mutation: 74 of 75 mutants killed (lines changed since `8d4822ffcee8`)
16 did not compile and count for nothing; 601 s. Only the first 91 of 95 ran.
No mutant survived.

$ MUTATION_JOBS=2 MUTATION_BUDGET_S=700 timeout 830 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation-tail" 8d4822ffcee81b36b6db54fd6e9918b96754cd40
exit=0        real 10m5.389s
### Mutation: 75 of 76 mutants killed (lines changed since `8d4822ffcee8`)
19 did not compile and count for nothing; 605 s.
No mutant survived.
$ jq -c '{generated: .mutants_generated, truncated: .mutants_truncated, planted: .mutants_planted,
          killed: .mutants_killed, invalid: .mutants_invalid, equivalent: .mutants_equivalent,
          survived: .mutants_survived, score: .mutation_score}' "$TMPDIR/mutation-tail.json"
{"generated":95,"truncated":false,"planted":76,"killed":75,"invalid":19,"equivalent":1,
 "survived":0,"score":1}
```

`generated 95, truncated false, survived 0`: the 95 mutants the analyzer plants on this diff are all
run in that pass — 19 do not compile and count for nothing, 75 of the 76 valid ones are killed, and
the 76th is the one claimed equivalent, which the tool found and reproduced (`Claimed equivalent`
lists it, so the plant at `src/quant/q8_0.zig:94` was planted and `zig build test` on the copy
passed — measured in this session, not inherited from round 2). The three passes agree with each
other: the invalid count grows as more of the list is reached (7 of the first 79, 16 of the first
91, 19 of all 95), and the killed-plus-equivalent count is the planted count minus nothing in every
one.

The tree under those numbers is round 2's tree, and the product is the plan's: `quantize_q8_k` with
the private `nearest_int` in `src/quant/q8_k.zig`, `quantize_q8_0` beside the T-034 dequantizer in
`src/quant/q8_0.zig`, both re-exported by `src/quant.zig` and `src/ops.zig`, and one golden test
that rewrites the Q8 `vec_dot` halves of the ten Q8 cases of `matvec.bin` and asserts them byte for
byte. Task acceptance, by the test that holds each clause (`grep -n '^test ' src/quant/q8_k.zig
src/quant/q8_0.zig`, pasted below):

- *equals ggml's byte for byte for every case in T-134's goldens* →
  `tests/golden/matvec_test.zig:431 "the vec_dot section of every matvec case is what these
  quantizers write, byte for byte"`, which counts 7 Q8_K + 3 Q8_0 cases compared with
  `expectEqualSlices` and 3 cases whose `vec_dot_type` is neither.
- *an all-zero block (scale 0)* → `q8_k.zig:228`, `q8_0.zig:237`.
- *a block whose largest magnitude is negative* → `q8_k.zig:179`.
- *values that round to exactly ±127* → `q8_k.zig:125` (the block's widest value becomes -127 and no
  quant passes 127) and `q8_0.zig:207` (`126.6`/`-126.6` round to 127/-127).
- *an input whose length is not a whole block, refused with an error* → `q8_k.zig:272` (255 and 257
  elements give `error.NotBlockAligned`), `q8_0.zig:267` (31 and 33 elements).

## Files changed

None this round. `git status --short` prints nothing, and

```
$ git diff --numstat 8d4822ffcee81b36b6db54fd6e9918b96754cd40 -- src tests bench build.zig build.zig.zon
4	0	src/ops.zig
5	0	src/quant.zig
193	0	src/quant/q8_0.zig
334	0	src/quant/q8_k.zig
1	0	tests/equivalent_mutants.jsonl
53	0	tests/golden/matvec_test.zig
```

is the whole task diff in the paths this role may change, unchanged since round 2.

## Deviations from the plan

None new. The diff is the one round 2 reported, and its four deviations (the two re-exports in
`src/ops.zig`; the golden test's shipped name and where the refusal asserts live; §7's test names;
the two Q8_0 dequantizer tests §4's appendix left as comments) stand as written, because no line
they describe moved.

Deviation from the *prompt*, not the plan: the prompt's mutation command sets `MUTATION_BUDGET_S=600`,
which stops the pass at 79 of 95 mutants with 16 left unrun. I ran that command exactly as given, then
re-ran it with `MUTATION_BUDGET_S=700` so that every generated mutant is planted and judged. No other
variable was changed.

## Feedback addressed

Round 2's feedback is one item — the fitness table's single FAIL, `mutation-runs | mutation_ok | 0 |
== 1 | yes | **FAIL**`, under "The evaluator did not run: fix these first", with `### Mutation: could
not run` and an empty fence.

1. **The gate now runs, on this tree, end to end.** `FITNESS_MUTATION_BASE=<task base> … run.sh . out`
   printed `### Fitness: all gates pass`, exit 0, with `mutation_ok 1`, `mutants_survived 0`,
   `mutation_score 1` (pasted in Summary). The evaluator ran on nothing for two rounds; the code it
   never saw is unchanged and is now measured by every mutation gate.
2. **Every mutant of the diff ran and none survived** — the third pass, `generated 95 /
   truncated false / survived 0`, so the tail the 600 s budget never reached is covered here rather
   than by round 2's word for it.
3. **Why the step died is measurable, and it is not in the diff.** Both rounds' `fitness.md` end with
   `### Mutation: could not run` over an *empty* fence:

   ```
   $ sed -n '/### Mutation/,$p' factory/runs/T-135/20261202T064622Z/round-2/fitness.md
   ### Mutation: could not run

   ```
   ```
   ```

   `run.sh:442-450` fills that fence with `tail -n 5 "$work/mutation.err"`, so `mutate.sh` exited
   non-zero having written nothing to stderr. `mutate.sh` has one failure path that prints nothing:
   a write that cannot be done. One diff-scoped pass over this diff costs ~23 GB of Zig cache, and
   `factory/lib.sh:41-47` records exactly that hazard ("mutation testing grows it by a rebuild per
   mutant (T-068's reached 28 GB in one round, and it died before its evaluator with 22 GB free)")
   and drops `$FACTORY_STATE/zig/local-*` when free space falls under `DISK_FREE_MIN_GB` (25,
   `factory/config.sh:88`); `fitness/mutate.sh:211` says the same ("the copy's zig cache grows by
   every mutant's build (14 GB for 51 mutants of `src/ops/hyper.zig`)"). Measured on this host for
   one pass of this diff:

   ```
   before pass 1:  $ df -h / | tail -1
                   /dev/sdc2       916G  836G   34G  97% /
                   $ du -sh /home/erik/.local/state/factory/zig
                   1.5G	/home/erik/.local/state/factory/zig
   after pass 1:   $ df -h / | tail -1
                   /dev/sdc2       916G  859G   11G  99% /
                   $ du -sh /home/erik/.local/state/factory/zig
                   24G	/home/erik/.local/state/factory/zig
   after all four: $ df -h / | tail -1
                   /dev/sdc2       916G  853G   17G  99% /
                   $ du -sh /home/erik/.local/state/factory/zig/*
                   58M	/home/erik/.local/state/factory/zig/basecache
                   1.1G	/home/erik/.local/state/factory/zig/global
                   61M	/home/erik/.local/state/factory/zig/global-T-129
                   26G	/home/erik/.local/state/factory/zig/local-T-135
   ```

   That is 95 mutants × ~250 MB: each mutant changes one file of the `ops` module, which every one
   of the 15 test binaries of `zig build test` reaches, and Zig keys a compiled object on the whole
   module graph, so a one-line mutant recompiles all fifteen. A run that needs ~25 GB on a `/` with
   7 GB free cannot write its way through it, and a mutate.sh whose every write fails reports an
   empty stderr — which is the shape of both rounds' fence. **I did not reproduce rounds 1 and 2's
   death** (the whole fitness run needs longer than the 830 s this session may wait on one command,
   and the machine is no longer in that state), so this is the strongest consistent explanation, not
   a proven cause.
4. **A citation in round 2's report is false and I did not repeat it.** Its "Feedback addressed" says
   "The orchestrator's journal logs `disk low (6 GB free on /)` at `07:11:19Z` and again at
   `07:44:31Z`". `cat factory/runs/T-135/20261202T064622Z/orchestrator.md` prints three lines (task
   start, round 1 gates failed, round 2 gates failed) and no such entry; that sentence exists in the
   tree only at `factory/lib.sh:51`. The disk numbers above are mine, from `df` and `du` run here.
5. **Correction to the plan's §8 line on the same gate.** It measured "91 of 95 ran in 601 s"; the
   600 s budget reaches 91 only with a warm Zig cache — cold, the same command reaches 79 (paste
   above). The gate's own 1200 s budget covers all 95 either way.

## Fitness

```
$ timeout 800 zig build test -j4 ; test exit=0        (run with -j4: the host had 6 GB free RAM)
$ timeout 120 zig fmt --check src build.zig ; fmt exit=0
$ timeout 800 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"
run.sh exit=0        real 2m13.046s        ### Fitness: all gates pass
$ FITNESS_MUTATION_BASE=8d4822ffcee8… MUTATION_JOBS=2 MUTATION_BUDGET_S=600 \
    timeout 830 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-mut"
run.sh exit=0        real 11m23.667s       ### Fitness: all gates pass
$ grep -c FAIL "$TMPDIR/fitness-mut.stdout"
0
```

Every gate passes, with and without `FITNESS_MUTATION_BASE`. The rows the round was judged on, from
the run with the base (the round-2 table for the same rows printed `-`, `-`, `-`, `0` FAIL):

```
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 16 | track - | 6 | no | pass |
| mutants-planted | mutants_planted | 75 | track - | 25 | no | pass |
```

and the rest of the gated table on that same run: `build_ok 1`, `test_ok 1`, `test_releasesafe_ok 1`,
`fmt_ok 1`, `fn_lines_max 65`, `line_length_max 100`, `assert_density 2.0065359477124183`,
`recursive_fns 0`, `unbounded_loops 0`, `swallowed_errors 0`, `vacuous_asserts 0`,
`guarded_asserts 0`, `dependencies 0`, `parse_errors 0`, `tests 688`, `usize_count 0`,
`layer_violations 0`, `import_cycles 0`, `unreferenced_files 0`, `unregistered_files 0`,
`history_refs 0`, `inspect_real_ok 1`, `forward_ok 1`, `forward_layers 36`,
`forward_rel_l2_layer0 0.010235526084745088`, `forward_routes_matched 0`, `todo_count 0`,
`alloc_untested_files 0`, `fuzz_tests 6`, `fuzz_ok 1`, `fuzz_edges 846`, `golden_regen_ok 1`,
`citations_bad 0`, `symbols_bad 0`, `line_citations 100`, `comment_ratio 0.302`,
`pub_undocumented 20`, `doc_lines_deleted 0`, `loc 35520`.

`zig build -Doptimize=ReleaseFast` and `-Doptimize=ReleaseSmall`: **not run.** No gate compiles them
and this round changed no line; the time went to the three mutation passes, which is what the round
was missing.

## Concerns

- **The disk the round's own fitness step needs.** One diff-scoped mutation pass over this diff costs
  ~23 GB of Zig cache (the `df`/`du` paste above). `/` had 34 GB free when this session started and
  17 GB when it ended, and my four passes are what moved it. `disk_check` (`factory/lib.sh:46-56`,
  threshold `DISK_FREE_MIN_GB=25`) drops the 26 GB of `$FACTORY_STATE/zig/local-T-135` — which is
  where this task's mutation caches live — but it runs in `preflight` (`factory/iterate.sh:20-21`),
  once per iteration, so nothing drops it between this report and the round's `run_fitness`. If that
  step needs ~25 GB and has 17, it can die the way rounds 1 and 2's did. Pruning it is the
  orchestrator's or a human's call, not mine; I touched nothing outside `src/`, `tests/`, `bench/`,
  `build.zig`, `build.zig.zon` and this report.
- **The cost is structural, not something this diff adds.** 95 mutants × ~250 MB is the price of
  `zig build test`'s fifteen test binaries each compiling the whole `ops`+`quant` module graph: the
  plan's own wiring (one module rooted at `src/ops.zig` for both `ops` and `quant`, because a file
  may live in only one module) means a mutant in one quant file invalidates all fifteen links. Any
  task that touches `src/quant/` or `src/ops/` pays it. Nothing in this diff can be trimmed to pay
  less without gaming the mutant count, which the contract forbids.
- **`assert_density` is 2.0065 against a gate of 2.0**, so the whole tree sits 0.0065 above it; the
  121 asserts this task adds are what lifted it.
- **`nearest_int`'s range assert (`@abs(value) <= 4194303.0`) is a contract, not a reachable
  failure** — its only caller bounds the value by the block's own scale — so no test trips it. The
  plan dictates the assert (§4) and Appendix A pastes it.
- **One equivalent-mutant claim is on the record** (the Q8_0 magnitude scan's `>` → `>=`), and the
  tool reproduced the plant for it this session; the evaluator judges the reason.
