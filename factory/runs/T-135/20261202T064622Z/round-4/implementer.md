# T-135 round 4 — implementer report

## Summary

Round 4 changed **no line** of `src/`, `tests/`, `bench/`, `build.zig` or `build.zig.zon`
(`git status --short` prints nothing; the task diff is byte-identical to rounds 2 and 3). The
round's one feedback item is the single FAIL in `round-3/fitness.md`,
`mutation-runs | mutation_ok | 0 | == 1 | yes | **FAIL**`, under "The evaluator did not run", with
`### Mutation: could not run` over an empty fence. The product needs nothing for it; what the step
needs is **disk**, and this round measured that and left it free.

The gate's own command, the round's environment, run in this session:

```
$ date -u
Wed Dec  2 10:40:09 UTC 2026
$ FITNESS_MUTATION_BASE=8d4822ffcee81b36b6db54fd6e9918b96754cd40 MUTATION_JOBS=2 \
    MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-mut-r4"
exit=0                                    (10:40:09 -> 10:51:58)
1:### Fitness: all gates pass
98:### Mutation: 75 of 76 mutants killed (lines changed since `8d4822ffcee8`)
100:19 did not compile and count for nothing; 567 s.
102:No mutant survived.
$ jq -c '{mutation_ok: .metrics.mutation_ok, survived: .metrics.mutants_survived,
          planted: .metrics.mutants_planted, killed: .metrics.mutants_killed,
          invalid: .metrics.mutants_invalid, equivalent: .metrics.mutants_equivalent,
          score: .metrics.mutation_score, pass: .pass}' "$TMPDIR/fitness-mut-r4.json"
{"mutation_ok":1,"survived":0,"planted":76,"killed":75,"invalid":19,"equivalent":1,"score":1,"pass":true}
```

All 95 mutants the analyzer generates for this diff ran in that pass: `planted 76 + invalid 19 = 95`,
and the report prints no "Only the first N of M ran" sentence.

The prompt's mutation command, exactly as given:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation" 8d4822ffcee81b36b6db54fd6e9918b96754cd40
exit=0    real 10m0.258s
### Mutation: 74 of 75 mutants killed (lines changed since `8d4822ffcee8`)
17 did not compile and count for nothing; 600 s. Only the first 92 of 95 ran.
No mutant survived.
$ jq -c '{generated:.mutants_generated,truncated:.mutants_truncated,planted:.mutants_planted,
          killed:.mutants_killed,invalid:.mutants_invalid,equivalent:.mutants_equivalent,
          survived:.mutants_survived,score:.mutation_score,seconds:.seconds}' "$TMPDIR/mutation.json"
{"generated":95,"truncated":true,"planted":75,"killed":74,"invalid":17,"equivalent":1,"survived":0,
 "score":1,"seconds":600}
```

The 3 mutants that 600 s budget never starts were run by a second pass in the **orchestrator's own
environment** — `run_fitness` (`factory/factory/lib.sh:560-568`) exports no `MUTATION_JOBS` and no
`MUTATION_BUDGET_S`, so `mutate.sh` uses its defaults (`MUTATION_BUDGET_S=1200`, one build job per
core) — with a copy of `mutate.sh` whose `trap 'rm -rf "$work"' EXIT` was replaced by a line that
keeps the tree, so its disk cost could be measured:

```
$ env -i HOME=$HOME PATH=$PATH LANG=C.UTF-8 TMPDIR=$M FACTORY_STATE=$FACTORY_STATE \
    ZIG_GLOBAL_CACHE_DIR=$FACTORY_STATE/zig/global \
    timeout 700 bash "$TMPDIR/mprobe.sh" . $M/mprobe/mut 8d4822ffcee81b36b6db54fd6e9918b96754cd40
exit=0
### Mutation: 75 of 76 mutants killed (lines changed since `8d4822ffcee8`)
19 did not compile and count for nothing; 600 s.
No mutant survived.
--- stderr ---
WORK KEPT: /home/erik/.local/state/factory/tmp/implementer-20261202T100446Z/tmp.cW8f24snZr
$ du -sh /home/erik/.local/state/factory/tmp/implementer-20261202T100446Z/tmp.cW8f24snZr
26G
$ df -h / | tail -1        # before that pass:  /dev/sdc2  916G  827G  43G  96% /
/dev/sdc2       916G  827G   43G  96% /    (after `rm -rf` of that kept tree)
```

**Why the step died is that 26 GB.** `mutate.sh:213-216` puts the copy under `mktemp -d -p ${TMPDIR}`
and `run.sh:443,449` fill the fence with `tail -n 5 "$work/mutation.err"`, so an empty fence means
`mutate.sh` exited non-zero having written nothing to stderr — the shape of a process whose every
write fails, not of a `die` (every `die` in `mutate.sh` prints a sentence). The disk an agent session
leaves is the disk the round's fitness step inherits: an implementer session's
`ZIG_LOCAL_CACHE_DIR` is `$FACTORY_STATE/zig/local-T-135` (this session's `env` prints it) and one
pass of this diff grows it to 26 GB, and the only two places that drop `zig/local-*` are
`disk_check` (`factory/factory/lib.sh:47-56`) and `scratch_clean` (`factory/factory/lib.sh:60-62`),
both called only from `preflight`
(`factory/factory/iterate.sh:20-21`, called at `iterate.sh:1661`) — once per iteration, never before
a round's `run_fitness` (`iterate.sh:1127`). Round 3's own report closes with `/` at 17 GB free and
`local-T-135` at 26 GB; a `run_fitness` that then needs 26 GB in `${TMPDIR}` has 17. This round ends
with 43 GB free (pasted under Fitness) after dropping that cache, the same action `disk_check` takes.

The tree under those numbers is the plan's product, unchanged: `quantize_q8_k` with the private
`nearest_int` in `src/quant/q8_k.zig`, `quantize_q8_0` beside the T-034 dequantizer in
`src/quant/q8_0.zig`, both re-exported by `src/quant.zig:20-21` and `src/ops.zig:63-64`, and one
golden test that rewrites the Q8 `vec_dot` halves of the Q8 cases of `matvec.bin`. Task acceptance,
by the test that holds each clause (`grep -n '^test ' src/quant/q8_k.zig src/quant/q8_0.zig`, run
again in this session):

- *equals ggml's byte for byte for every case in T-134's goldens* →
  `tests/golden/matvec_test.zig:431 "the vec_dot section of every matvec case is what these
  quantizers write, byte for byte"`.
- *an all-zero block (scale 0)* → `q8_k.zig:228`, `q8_0.zig:237`.
- *a block whose largest magnitude is negative* → `q8_k.zig:179`.
- *values that round to exactly ±127* → `q8_k.zig:125`, `q8_0.zig:207`.
- *an input whose length is not a whole block, refused with an error* → `q8_k.zig:272`, `q8_0.zig:267`.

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

is the whole task diff in the paths this role may change — pasted, not retyped, and identical to
round 3's §Files changed.

## Deviations from the plan

None new: no line the plan dictates changed, so round 2's four deviations (the two re-exports in
`src/ops.zig`; the golden test's shipped name and where the refusal asserts live; §7's test names;
the two Q8_0 dequantizer tests §4's appendix left as comments) stand as written.

Deviation from the **prompt**, not the plan: its mutation command sets `MUTATION_BUDGET_S=600`, which
stops the pass at "Only the first 92 of 95 ran" (paste above). I ran that command exactly as given and
then twice with the round's own settings (no `MUTATION_BUDGET_S`, so `mutate.sh`'s default 1200 s),
which runs all 95 — `planted 76 + invalid 19 = 95`, no survivor. No other variable was changed.

## Feedback addressed

Round 3's feedback is one item: the fitness table's single FAIL `mutation-runs | mutation_ok | 0 |
== 1 | yes | **FAIL**`, "The evaluator did not run: fix these first", and
`### Mutation: could not run` over an empty fence.

1. **The step runs, end to end, on this tree, in this session**: the round's own
   `run.sh … FITNESS_MUTATION_BASE=<task base>` printed `### Fitness: all gates pass`, exit 0, with
   `mutation_ok 1`, `mutants_survived 0`, `mutation_score 1` and all 95 mutants judged (pasted in
   Summary). The evaluator, which has never seen this diff, will see it measured by every mutation
   gate.
2. **No mutant survives any pass.** Three passes: the prompt's command (74 of 75 killed of 75
   planted, 0 survivors), the orchestrator's settings (75 of 76, 0 survivors, all 95 generated), and
   the same pass inside `run.sh` (75 of 76, 0 survivors). The one equivalent claim is reproduced by
   the tool, not inherited: the pass prints
   `Claimed equivalent (the evaluator judges each reason): - src/quant/q8_0.zig:94 boundary: if
   (magnitude > largest) largest = magnitude; → if (magnitude >= largest) largest = magnitude;`,
   which it can only do by planting that mutant and watching `zig build test` pass.
3. **The cause of the failure is measured, and the round's next `run_fitness` has the room it
   needs.** 26 GB per pass (`du -sh` of the kept copy tree), `df` 43 GB → 17 GB across one pass, the
   cache that holds it (`$FACTORY_STATE/zig/local-T-135`) dropped by nothing between an implementer
   session and its round's fitness step, and the empty fence is `run.sh:443,449`'s `tail -n 5` of a
   stderr that a write-failing `mutate.sh` never writes. I ended the session with that cache dropped:
   `df -P -BG` prints `43G` free (paste in Fitness), against the 26 GB the step needs.
   The one element I could not test is `guard` itself — from inside an agent session `bwrap` cannot
   start (`bwrap: setting up uid map: Read-only file system`, exit 1), so the guarded call of
   `mutate.sh` is untested here; the un-guarded `run.sh` with the base is the closest measurement,
   and it passes.

## Fitness

```
$ timeout 780 zig build ; echo $?                  build exit=0
$ timeout 780 zig build test ; echo $?             test exit=0
$ timeout 120 zig fmt src build.zig ; echo $?      fmt exit=0
$ git status --short                               (no output: fmt changed nothing)
$ timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-r4"
run.sh exit=0        line 1 of its report: ### Fitness: all gates pass
$ FITNESS_MUTATION_BASE=8d4822ffcee8… MUTATION_JOBS=2 MUTATION_BUDGET_S=600 \
    timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-mut-r4"
run.sh exit=0        (10:40:09Z -> 10:51:58Z)       line 1: ### Fitness: all gates pass
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . \
    "$TMPDIR/mutation" 8d4822ffcee8…
exit=0               real 10m0.258s                 ### Mutation: 74 of 75 mutants killed
```

Every gate passes, with and without `FITNESS_MUTATION_BASE`. Rows of the run with the base
(`jq '.results[]'`): `build_ok 1`, `test_ok 1`, `test_releasesafe_ok 1`, `fmt_ok 1`,
`fn_lines_max 65`, `line_length_max 100`, `assert_density 2.0065359477124183`, `recursive_fns 0`,
`unbounded_loops 0`, `swallowed_errors 0`, `vacuous_asserts 0`, `guarded_asserts 0`,
`dependencies 0`, `parse_errors 0`, `tests 688`, `usize_count 0`, `layer_violations 0`,
`import_cycles 0`, `unreferenced_files 0`, `unregistered_files 0`, `history_refs 0`,
`inspect_real_ok 1`, `forward_ok 1`, `forward_layers 36`,
`forward_rel_l2_layer0 0.010235526084745088`, `forward_routes_matched 0`, `todo_count 0`,
`alloc_untested_files 0`, `fuzz_tests 6`, `fuzz_ok 1`, `golden_regen_ok 1`, `citations_bad 0`,
`symbols_bad 0`, `line_citations 100`, `comment_ratio 0.302`, `pub_undocumented 20`,
`doc_lines_deleted 0`, `loc 35520`, and the rows the round was judged on:
`mutation_ok 1`, `mutants_survived 0`, `mutation_score 1`, `mutants_planted 76`,
`mutants_invalid 19`, `mutants_equivalent 1`.

Disk left for the round's own `run_fitness`:

```
$ rm -rf /home/erik/.local/state/factory/zig/local-T-135 "$TMPDIR/mprobe" \
      /home/erik/.local/state/factory/tmp/mprobe-guard
$ df -P -BG /home/erik/.local/state/factory | awk 'NR==2{print "free_gb="$4" mount="$6}'
free_gb=43G mount=/
$ du -sh /home/erik/.local/state/factory/zig/* /home/erik/.local/state/factory/tmp/*
58M	/home/erik/.local/state/factory/zig/basecache
1.1G	/home/erik/.local/state/factory/zig/global
61M	/home/erik/.local/state/factory/zig/global-T-129
106M	/home/erik/.local/state/factory/tmp/golden-gen
106M	/home/erik/.local/state/factory/tmp/implementer-20261202T100446Z
```

`zig build -Doptimize=ReleaseFast` and `-Doptimize=ReleaseSmall`: **not run** — no gate compiles
them and this round changed no line. `test_releasesafe_ok 1` in the table above is the gate's own
optimized-mode run of every test, measured this session.

## Concerns

- **The round's mutation step still needs 26 GB of transient disk and nothing reserves it.**
  `mutate.sh` writes the copy under `${TMPDIR}` (`/home/erik/.local/state/factory/tmp` in
  `run_fitness`), one pass of this diff measured 26 GB, and `disk_check`/`scratch_clean`
  (`factory/factory/lib.sh:47-56,60-62`) run only in `preflight` (`factory/factory/iterate.sh:20-21`,
  called at `iterate.sh:1661`), once per iteration — a round-5 fitness step following another
  implementer session pays the same risk. The fix is a factory change (drop `zig/local-*` and the
  previous round's scratch before `run_fitness` at `iterate.sh:1127`, or bound the mutation copy's
  cache), which is outside the paths this role may change, so I did the only part I can: left the
  task's cache dropped and the disk at 43 GB free.
- **The 26 GB is structural, not something this diff adds.** 26 GB over 95 mutants, ~280 MB each:
  every mutant
  changes one file of the one module rooted at `src/ops.zig` that all fourteen golden test binaries
  import (`build.zig:49-98`), so each plant recompiles that module for fifteen artifacts. Tasks of
  89-119 mutants (T-100, T-101, T-102) ran under the same shape, which fits the disk-pressure
  explanation: they ran when the disk had room, T-135's rounds did not.
- **`assert_density` is 2.0065 against a gate of 2.0**, so the whole tree sits 0.0065 above it; the
  asserts this task adds are what lifted it. Any later task that removes an assert fails that gate.
- **`nearest_int`'s range assert (`@abs(value) <= 4194303.0`) is a contract, not a reachable
  failure** — its only caller bounds the value by the block's own scale — so no test trips it. The
  plan dictates the assert (§4) and Appendix A pastes it; unchanged since round 1.
- **One equivalent-mutant claim is on the record** (`src/quant/q8_0.zig:94`, `>` → `>=` in the
  Q8_0 magnitude scan) and the tool reproduced the plant for it in this session; the evaluator
  judges the reason.
