VERDICT: APPROVE

## What the change is, and that it is the plan

`git diff f66130b -- src tests bench build.zig build.zig.zon` touches exactly the four planned files
(`run.sh` +62 −3, `ops_common.h` +40 −26, `matvec.c` +3 −2, `rms_norm.zig` +1 −1; 138 changed lines).
I extracted Appendix A from `plan.md` (268 lines) and applied it with `patch -p1` to a pristine
`git archive f66130b`: all four files come out **byte-identical** to the worktree. Nothing was added
beyond the plan; no Zig code, test, `build.zig` or generated golden moved. The implementer's
"Deviations from the plan: None" is true — there was nothing to grep.

## Acceptance, measured in this session (all runs in `$TMPDIR` mirrors; the worktree was only read)

1. `--out "$fresh"` on a directory that does not exist, `${TMPDIR}/golden-gen` absent: exit 0, 29
   files at exactly the mirrored paths (9 `ops/*.bin` + `ops/README.md`, 13 `quant/*.bin` +
   `quant/README.md`, 5 `quant/tables/*.bin`), and `diff -r` against both committed trees silent;
   `sha256sum` of `ops/README.md`, `ops/matvec.bin`, `quant/README.md` equal to the committed ones.
   A second `--out` run onto the same DIR: exit 0, still 29 files, both diffs still silent.
2. No argument (in a mirror): exit 0, 29 files identical, and worktree
   `git status --porcelain tests/golden/` empty. Cold run 23 595 ms, warm 1 585 ms; base warm
   1 577/1 659 ms — the staging copy adds no measurable cost, and
   `${TMPDIR}/golden-gen/ggml.o` and `.../matvec` are still there (the cache did not move).
3. Failing generator (`return 3;` in `rms_norm.c`, mirror only): exit **3**, stderr
   `run.sh: rms_norm failed`, destination identical to the committed tree (`ops/README.md` still 583
   lines), no `golden-gen-stage.*` left, worktree clean. With `--out` onto a complete tree: exit 3,
   `sha256sum -c` on the three recorded hashes prints `OK` three times, both diffs still silent.
   **Control at the task base, same patch: exit 3, stderr empty, and the destination's
   `ops/README.md` truncated from 583 to 83 lines** — so this check genuinely separates the two.
4. Both T-077 nits in T-090 about the early `"wb"` are fixed, each pinned by a probe that behaves
   differently at the base. `--accuracy` against a 27-byte sentinel `matvec.bin`: fixed exit 0 with
   the sentinel intact and all 34 metadata/table lines (5 `| matvec.bin |` rows); base replaces the
   sentinel with 229 840 bytes. An unresolvable `case_spec.tensor`: fixed exit 1 leaves the
   27-byte file; base exit 1 leaves **0 bytes**.
5. Argument errors: `--out` → 2 `run.sh: --out needs a directory`; `--outt x` → 2 and a bare
   directory → 2 with the usage line; no staging directory created by any of them.

## Mutants (the round's pass planted nothing, so these are all mine)

`fitness/mutate.sh … f66130b` reports `not applicable` — the only `src/` line changed is a doc-comment
token, so `mutants_planted 0`, `0 of 0 survived` and the green `no-surviving-mutants` gate carry no
information. All evidence is hand plants in shell and C (10 plants, 9 killed by an acceptance check or
probe, each in a mirror, `run.sh`/header restored after every one): delete
`mkdir -p "$dest/quant" "$dest/ops"` → exit 1, `cp: cannot create directory …/quant/`, 0 files;
`cp -R "$out/."` → `cp "$out"/*.bin` → 23 files, `quant/README.md` and `quant/tables` missing; move the
copy block above the byte-sum and `Strata commit:` appends → `ops/README.md` 579 lines against 583
(only `diff -r` catches this one); drop `gen=$op` from the first run loop → `run.sh: dequant failed`
instead of `rms_norm failed`; `*)` arm → bare `shift` → `--outt x` exits 0; drop `out != NULL &&` from
the close → the `--accuracy` run segfaults (exit 139) while a `rows 1` run is unaffected; move the open
above the ref loop and drop the `if (rows)` around the open — both are the base, and both probes in
item 4 separate them. `--out ""` and a half-failed copy are the two gaps left; they are the nits below.

## Nits (non-blocking)

- `tests/golden/gen/run.sh:15-18` — the header says "A run that stops in the middle therefore leaves
  its destination exactly as it found it". Measured false for a failure inside the copy step:
  `--out "$DIR"` where `$DIR/ops` is mode 000 exits 1 (`cp: cannot stat …/ops/.: Permission denied`,
  `run.sh: the copy into the destination failed`) **after** refreshing `$DIR/quant`: a stale 1-line
  `quant/README.md` became the generated 81-line one while `$DIR/ops` stayed stale. Say "a run that
  stops before the copy step leaves its destination exactly as it found it" — the wording :289-290
  already uses — since the next task (`golden_regen_ok`) will build on this guarantee.
- `tests/golden/gen/run.sh:28` — `gen='' # the phase this run is in; empty before the first one and
  after the last`: the second half is false. `gen` is set to `'the copy into the destination'` at :291
  and never cleared, so it is non-empty after the last phase — which is exactly what makes the trap
  name the copy step when `cp` fails (measured: P1's `run.sh: the copy into the destination failed`).
  Drop "and after the last", or clear it (`gen=''`) after the final `printf`.
- `tests/golden/gen/run.sh:35` — `[ $# -lt 2 ]` is not the emptiness guard the plan claims: `--out ""`
  passes it, so `dest=''`. Measured: the run does its full ~1.6 s of work and then dies at
  `mkdir: cannot create directory '/quant': Read-only file system` (exit 1) — as root, or on a host
  where `/` is writable, it would write the goldens into `/quant` and `/ops`. Fix in place:
  `if [ $# -lt 2 ] || [ -z "$2" ]; then` with the same message and exit 2, before any work.

## Notes

- Plan §4.1 and the P7 row of `implementer.md` both attribute the SIMD-refusal output to the
  `[ -n "$gen" ]` conjunct in the ERR trap (:56). Mechanism is different: widening `wider` to match
  `__SSE2__` gives exit 1 with only the guard's own message **whether or not** the conjunct is there
  (bash fires the ERR trap for neither a failed `if` condition nor a bare `exit 1`). The conjunct is
  reachable elsewhere — plant a failing command before the first `gen=` assignment: with the guard
  nothing extra prints, without it stderr gains `run.sh:  failed`. So the code is right and the two
  journals' explanation is wrong; it is journal prose, not code, so no nit.
- The freshness of `$stage` (`mktemp`) is unkillable by any input in the task's acceptance, as
  `implementer.md` says; with the `EXIT` trap only a SIGKILLed run leaves staged bytes for a later run
  to copy. No equivalence claim is filed and none is needed — the tool plants nothing in shell.
- Nothing in the repo re-checks this contract afterwards: no shell test and no fitness consumer of
  `--out` yet, so a later edit to `run.sh` can silently break the mirror. That belongs to the
  `golden_regen_ok` gate this task is the prerequisite for, not to this round (plan §9 forbids a
  harness here).
- Plan §3's counts disagree with the diff it dictates: `run.sh` "236 → 296" and "+63 −3" against the
  measured 236 → 295 (`grep -c ''`, both trees) and `git diff --numstat f66130b` = `62 3`; and
  "139 changed lines (+107 −32)" against a measured 138 (106 additions + 32 deletions). §6 step 1's
  Check `grep -c '' tests/golden/gen/run.sh → 296` therefore fails against the tree, while Appendix B
  prints 295 — the plan contradicts itself, and the tree matches Appendix A. `implementer.md` flagged
  it correctly; no code or acceptance item depends on it.
- Plan §9 refers to "the three `T-077` nits that are not named in the task's §2". `BACKLOG.md`'s
  T-090 lists exactly three T-077 nits and task §2 names two of them, so one is unnamed (the
  doc-comment repointing from the deleted `tests/golden/gen/ops.c`) — not three.
- Plan §8's cold-run figure (2 675 ms) is not reproducible from a session with an empty object cache:
  this session's cold run was 23 595 ms (implementer's 23 487 ms). Warm figures do reproduce
  (plan 1 597/1 596 ms, this session 1 585 ms fixed against 1 577/1 659 ms at the base). Quote the
  cold number as "~24 s with no cached objects" in any future check line.
