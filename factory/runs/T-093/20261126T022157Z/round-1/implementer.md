# T-093 round 1 — implementer

## Summary

The plan's four files were already in the tree (commit `829d4db`, "the plan's code, applied by the
orchestrator"). My work was to check that applied code against Appendix A and then run §6 and §7 of
the plan end to end. I changed nothing: `git status --porcelain` is empty at report time and the
diff since the task base is exactly the four planned files.

The applied tree is byte-identical to Appendix A. `patch -p1` of the appendix text extracted from
`plan.md` (268 lines) onto a pristine `git archive f66130b` copy, then:

```
identical: src/ops/rms_norm.zig
identical: tests/golden/gen/matvec.c
identical: tests/golden/gen/ops_common.h
identical: tests/golden/gen/run.sh
```

`$SCRATCH` below is `$TMPDIR/scratch` =
`/home/erik/.local/state/factory/tmp/implementer-20261126T030709Z/scratch`.

**The task's acceptance command** (§6 step 4, with `${TMPDIR:-/tmp}/golden-gen` deleted first, so
this is the cold run):

```
exit=0 wall=23487 ms
--- last 3 stdout:
run.sh: /home/erik/.local/state/factory/tmp/implementer-20261126T030709Z/scratch/golden/quant and /home/erik/.local/state/factory/tmp/implementer-20261126T030709Z/scratch/golden/ops written
--- stderr:
(empty)
ops/README.md ops/conv1d.bin ops/dense_attn.bin ops/gdn_step.bin ops/hc_mix.bin ops/matvec.bin ops/mrope.bin ops/rms_norm.bin ops/router.bin ops/swiglu.bin quant/README.md quant/bf16.bin quant/f16.bin quant/f32.bin quant/iq2_s.bin quant/iq3_s.bin quant/iq3_xxs.bin quant/iq4_nl.bin quant/iq4_xs.bin quant/q2_0.bin quant/q4_k.bin quant/q5_k.bin quant/q6_k.bin quant/q8_0.bin quant/tables/iq2s_grid.bin quant/tables/iq3s_grid.bin quant/tables/iq3xxs_grid.bin quant/tables/kmask_iq2xs.bin quant/tables/ksigns_iq2xs.bin
file count: 29
diff ops:
ops exit=0
diff quant:
quant exit=0
```

Both `diff -r` printed nothing, in every mode, after every run listed below.

**Wall times** (the task asks for the warm number): cold `--out` 23 487 ms (objects not yet
compiled); warm `--out` 1 546 ms (§6 step 5, the idempotent second run); warm in-place 1 560 ms
(§6 step 6); failing runs 1 329 ms in place and 1 241 ms with `--out`; the argument errors 2–3 ms
each; one generator probe alone 26–30 ms. The cache did not move
(`test -f "${TMPDIR:-/tmp}/golden-gen/ggml.o" && test -x "${TMPDIR:-/tmp}/golden-gen/matvec"` →
`cache exit=0`).

**§6 step 1–3.** `grep -c ''` → run.sh 295, ops_common.h 823, matvec.c 66, src/ops/rms_norm.zig 84;
`bash -n tests/golden/gen/run.sh` → `exit=0`, no output. The moved citation reads 24, which is what
the comment now states:

```
24:ggml=$strata/third_party/llama.cpp/ggml
15:/// built from (`tests/golden/gen/run.sh:24` names the checkout): the sum of squares accumulates
```

`zig fmt --check src/ops/rms_norm.zig` → no output, `fmt exit=0`; `zig build` and `zig build test`
exit 0; the fitness run reports `tests 439`. `grep -rn 'run\.sh:[0-9]' src tests docs` prints only
that one line, so no other citation moved with it, and `grep -rni 'same bytes' src tests docs` prints
no sentence about the second matvec run anywhere outside the four changed files.

**§6 step 5–6.** The same `--out` command twice: `warm --out exit=0 wall=1546 ms`, still 29 files,
both `diff -r` empty, so `ops/README.md` and `quant/README.md` keep one set of rows (`cmp -s` of the
staged READMEs against the committed ones prints `ops/README.md identical`,
`quant/README.md identical`; `The 9 .bin files this run writes cost 2837244 bytes in all.` sits at
line 581 of both, and `Strata commit: \`c77572806996349b49995e4f98d41b5294d36a21\`` last). No
argument, in the tree: `in-place exit=0 wall=1560 ms`, `git status --porcelain tests/golden/ops
tests/golden/quant` empty, whole-tree `git status --porcelain` empty, and the nine ops `.bin` hashes
are the Appendix B section 3 values (`diff` of the plan's nine lines against `sha256sum
tests/golden/ops/*.bin` printed: `nine ops sha256 identical to Appendix B section 3 (9 files)`).

**§6 step 7, the failing generator.** `tests/golden/gen/rms_norm.c` line 39 `return failed;` →
`return 3;` (backup kept at `$SCRATCH/rms_norm.c.orig`; restored from that copy, not from git).
In place: `exit=3 wall=1329 ms`, stdout empty, `stderr: run.sh: rms_norm failed`, no
`golden-gen-stage.*` left (`0`). With `--out` on the directory of step 5:

```
exit=3 wall=1241 ms
stdout:
stderr: run.sh: rms_norm failed
ops/README.md: OK
ops/matvec.bin: OK
quant/README.md: OK
ops diff exit=0
quant diff exit=0
```

The task's literal `git status --porcelain tests/golden/` during those two failing runs prints only
the probe patch itself, which is what plan §2 says it must:

```
 M tests/golden/gen/rms_norm.c
```

After the restore, whole-tree `git status --porcelain` is empty (`(end)` printed with nothing above
it).

**§6 step 8 / §7 items 9–10, the two `ops_common.h` probes** (`$TMPDIR/scratch/probes.sh`, built and
run only in `$TMPDIR`; the base binary comes from a second pristine `git archive f66130b` copy at
`$TMPDIR/chk/pristine`, because the first scratch copy had already been patched — the run above with
that copy showed the base behaving like the fixed code, and re-running against a pristine copy gives
the numbers below). Item 9, the `--accuracy` run against a 27-byte
`SENTINEL-BYTES-not-a-golden` `matvec.bin`:

```
-- fixed: exit=0 wall=29 ms
   out dir now: matvec.bin 27 bytes
   content: SENTINEL-BYTES-not-a-golden
   stdout lines: 34   (grep -c '^| matvec.bin |' = 5)
   last three stdout lines:
   | matvec.bin | iq3_s | `16` | `2560` | q8_K | `0.0325599` |
   | matvec.bin | iq4_xs | `16` | `2560` | q8_K | `0.027051` |
   | matvec.bin | bf16 | `16` | `2560` | bf16 | `0.00478936` |
-- base: exit=0 wall=28 ms
   out dir now: matvec.bin 229840 bytes
   sha256 vs committed: 2cf772dcf1a6dec0f42eba8439550cfa746ad2d71e95298a84295686e2a13a98
   committed matvec.bin: 229840 bytes
   base run rewrote those bytes identically
```

Item 10, a `case_spec.tensor` no shard answers (`sed` of `blk.0.hc_attn_norm.weight` to
`no_such_tensor`, compiled from both trees with the same flags and objects):

```
-- fixed: exit=1 wall=26 ms rms_norm.bin=27 bytes
   stderr: no tensor named 'no_such_tensor' in the shards given
-- base: exit=1 wall=29 ms rms_norm.bin=0 bytes
   stderr: no tensor named 'no_such_tensor' in the shards given
```

So both T-077 nits in T-090 about `ops_common.h` opening `<op>.bin` too early are fixed here: the
`--accuracy` run (rows 0) opens and writes no `.bin` at all — it leaves the 27-byte sentinel, where
the task base replaces it with the 229 840 bytes of the committed `matvec.bin` (a rewrite of the file
the first matvec run wrote, not a truncation) — and a run that refuses an unresolved tensor name
leaves its previous file standing (27 bytes) where the base leaves a 0-byte one. T-090 can drop them.

**§6 step 9, the three argument errors** (`§7` items 4–6):

```
run.sh --out -> exit=2 wall=2 ms stderr: run.sh: --out needs a directory
run.sh --outt x -> exit=2 wall=3 ms stderr: run.sh: unknown argument --outt (usage: run.sh [--out DIR])
run.sh $SCRATCH/golden -> exit=2 wall=3 ms stderr: run.sh: unknown argument /home/erik/.local/state/factory/tmp/implementer-20261126T030709Z/scratch/golden (usage: run.sh [--out DIR])
staging dirs left: 0
```

## Files changed

Nothing by me. Since the task base `f66130b`:

```
src/ops/rms_norm.zig
tests/golden/gen/matvec.c
tests/golden/gen/ops_common.h
tests/golden/gen/run.sh
```

`git status --porcelain` at report time: empty. The four files are the orchestrator's application of
Appendix A, verified byte-identical to it above; every edit plan §6 describes is in them, and
nothing in the plan asked for a further change, so I made none. Everything I wrote is outside the
tree: `$TMPDIR/scratch/probes.sh`, `$TMPDIR/scratch/plants.sh`, the mirror at `$TMPDIR/plant`, and
the two scratch copies of the base (`$TMPDIR/chk/pristine`, `$TMPDIR/chk/base`). This report is the
only file I wrote in the worktree.

## Deviations from the plan

None.

## Feedback addressed

Round 1: no feedback file was given.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` → exit 0, `### Fitness: all gates pass`.
Every metric matches plan §8's prediction block (`loc 23270`, `fn_lines_max 65`,
`line_length_max 100`, `assert_density 2.080971659919028`, `usize_count 183`, `todo_count 0`,
`vacuous_asserts 0`, `layer_violations 0`, `import_cycles 0`, `parse_errors 0`, `history_refs 0`,
`tests 439`, `build_ok`/`test_ok`/`fmt_ok`/`fuzz_ok`/`inspect_real_ok` 1):

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.080971659919028 | >= 2 | 2.080971659919028 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 439 | no_decrease - | 439 | yes | pass |
| explicit-int-sizes | usize_count | 183 | no_increase - | 183 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| size | loc | 23270 | track - | 23270 | no | pass |
```

(The remaining rows of that table — no-recursion, bounded-loops, handled-errors, zero-dependencies,
no-import-cycles, listed-areas, allocation-sites, allocation-failure-tests, fuzz-tests-never-shrink,
fuzz-coverage, equivalent-mutants — are also `pass`, all with their base values.)

`MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
f66130b8901aeccc7c8f5fdd554f1f0dda1a02b7` → exit 0 in 0.145 s, and it plants nothing, exactly as §7
item 13 and Appendix B section 9 predict:

```
### Mutation: not applicable (no src/ or tests/ line changed since `f66130b8901a` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

So `no-surviving-mutants` passes vacuously and the coverage is the hand plants. Every plant listed in
§8 was run in `$TMPDIR` only (the mirror `$TMPDIR/plant/tests/golden/`, whose `gen/run.sh` restores
between plants — `diff -q` after each printed `run.sh ok` / `ops_common.h ok`; the worktree was never
touched by a plant except the step 7 `rms_norm.c` patch, restored from a `$TMPDIR` copy):

| plant | what it shows |
| --- | --- |
| move `snprintf`/`fopen` back above the tensor-ref loop (= the task base's `ops_common.h`) | item 10 fails: `base exit=1 … rms_norm.bin=0 bytes` where the change leaves 27 |
| drop the `if (rows)` around the open (= the task base) | item 9 fails: `out dir now: matvec.bin 229840 bytes`, the sentinel replaced |
| P1 `if (out != NULL && fclose(out) != 0)` → `if (fclose(out) != 0)` | the `--accuracy` run segfaults: `Segmentation fault (core dumped)`, `--accuracy exit=139` — item 9 stops with a crash instead of exit 0 |
| P2 the copy block moved before the byte-sum and `Strata commit:` appends | `diff ops: … README.md 579a580,583 > > The 9 .bin files this run writes cost 2837244 bytes in all.`; `staged ops/README.md lines: 579`, `committed ops/README.md lines: 583` — items 1 and 11 fail |
| P3 `gen=$op` replaced by a no-op in both run loops | the failing run prints `run.sh: dequant failed` instead of `run.sh: rms_norm failed` (exit still 3) — items 7 and 8 lose the generator's name |
| P4 delete `mkdir -p "$dest/quant" "$dest/ops"` | `exit=1`, `cp: cannot create directory '…/out-p4/quant/': No such file or directory` then `run.sh: the copy into the destination failed`, `files=0` — item 1 fails on a fresh DIR |
| P5 `cp -R "$out/." "$dest/quant/"` → `cp "$out"/*.bin "$dest/quant/"` | `files=23`, `diff quant: Only in …/tests/golden/quant: README.md`, `Only in …/tests/golden/quant: tables` — item 1 fails on `quant/tables/` and the README |
| P6 the `*)` arm becomes `shift` | `run.sh --outt x -> exit=0 wall=1576 ms stderr=[]` and a bare directory also exits 0 — items 4 and 6 fail (`--out` alone still exits 2, that message is the `--out` arm's own guard, item 5) |
| P7 `wider` pattern widened to match `__SSE2__`, so the SIMD guard trips before any `gen=` assignment | `exit=1 wall=23 ms`, stderr is the guard's own message only, `'failed' lines: 0`, `out files: 0`, `staging dirs left: 0` — the `[ -n "$gen" ]` condition in the ERR trap is what keeps that message alone |

Line length: no line in the diff exceeds 100 columns (`git diff f66130b -- src tests bench` piped
through `awk 'length>101'` over the `+`/`−` lines printed `count: 0`), and the pre-existing long
lines are unchanged in count: `run.sh base: 11 after: 11`, `ops_common.h base: 5 after: 5`,
`matvec.c base: 5 after: 5`.

## Concerns

- Plan §3's table says `run.sh` "236 → 296" with `+63 −3`; the appendix it dictates applies gives
  `+62 −3` onto a 236-line base, and the tree measures 295 (`grep -c ''
  tests/golden/gen/run.sh` → 295; `grep -c '' $TMPDIR/chk/pristine/tests/golden/gen/run.sh` → 236;
  `git diff --numstat f66130b` prints `62 3 tests/golden/gen/run.sh`). Appendix B agrees with the
  tree; the table's two numbers do not agree with the diff below it. No code change, and no
  acceptance item depends on it.
- The cold-run wall clock is not reproducible from a session with an empty object cache: the plan
  reports 2 675 ms for a run whose `${TMPDIR:-/tmp}/golden-gen` had just been deleted, and this
  session's only cold run took 23 487 ms. Every run after it is 1 546–1 560 ms, so the task's cache
  requirement ("a second run is as fast as now") holds; only the plan's cold number is not the
  number a fresh session measures. I did not investigate why.
- Nothing pins the *freshness* of `$stage`. Replacing
  `stage=$(mktemp -d "${TMPDIR:-/tmp}/golden-gen-stage.XXXXXX")` with a fixed path passes items 1–3
  and 7–8, because the copy step runs only after every generator exited 0. No input in the task's
  acceptance separates a fresh staging directory from a reused one, so I left the plan's `mktemp` as
  written and did not claim a mutant equivalent for it (the tool plants no shell or C, so there is no
  row to claim).
- The round's `no-surviving-mutants` gate is vacuous on this diff (the pass plants nothing), and the
  fitness table shows `mutation_ok - … pass`. The nine hand plants above are the real coverage; if a
  later round edits `run.sh` or `ops_common.h` further, the plants for the new lines have to be hand
  ones too.
- `git status --porcelain tests/golden/` can never be literally empty *while* the failing-generator
  probe is applied — it prints ` M tests/golden/gen/rms_norm.c`, the probe itself. The check that
  states the intent, `git status --porcelain tests/golden/ops tests/golden/quant`, printed nothing in
  both modes, and the whole tree was clean again after the restore.
- I ran the step 7 probe by editing `tests/golden/gen/rms_norm.c` in the tree, as plan §6 step 7
  says, restoring from a `$TMPDIR` copy (`git checkout --` is unreliable in this sandbox). The tree
  is verifiably clean afterwards, but a session killed between the patch and the restore would leave
  a generator that exits 3. A mirror-root run (`$TMPDIR/plant`) avoids that entirely and works: the
  mirror needs only a copy of `tests/golden/`, since `run.sh` derives `root` from its own path.
