# Retro T-111 — Find why `hc_mix_test` fails in ReleaseSafe (attempt 20261127T230507Z)

## Outcome

The task never reached an implementer: both planner attempts died with no `plan.md` on disk, so the
run failed after 0 rounds (planner 3 253 s, one stall, 0 product lines). Attempt 1 (1 835 s) made
real progress and was killed by an engine fault; attempt 2 (1 416 s) rebuilt what attempt 1 had
already built and was killed by the 900 s idle watchdog in the middle of a build it had given a
1 800 s `timeout`. `factory/questions/T-111.md` is open with the unanswerable question "the planner
produced no plan".

## What went well

- Attempt 2 reused the attempt-before's scratch correctly for the first seven minutes: it read
  `rs.log`, `rf.log` and `dbg.log` from `$TMPDIR`, diffed attempt 1's scratch tree against `HEAD`
  (identical, so its measurements were valid at the task base a28039e), and had the failure named —
  `hc_mix_test.test.the combined streams add the scaled block output to each residual stream` fails
  with `expected 8192, found 0`, i.e. the test file's own `derive_combine` arithmetic, not
  `hyper.combine`, misses its pinned `measured_combine_ulp = 8_192`.
- Attempt 1 sized its long call honestly: `time timeout 880 zig build test -Doptimize=ReleaseFast`
  with a tool timeout of 900 — it returned `EXIT=124` under the watchdog and kept the cache
  (`$TMPDIR/zc-rf`) for the next call. Then the engine died (exit -6) on the following request,
  which is infrastructure and nobody's fault.

## What went wrong

- **A role chose a per-call budget twice the watchdog.** Attempt 2's last call was
  `timeout 1800 zig build test -Doptimize=ReleaseFast` with the tool's own `timeout: 1900`, against
  `STALL_S=900`. `config.sh` says 900 s is "the longest command a role is asked to run"; asking for
  1 800 s does not buy time, it turns a cut-off build into a dead session. Root cause: the rule "run
  it in the foreground with its own `timeout`" (lessons.md) never said the timeout has to be *under*
  the idle limit, and it lived in the Implementer section while a planner broke it.
- **A cold `-Doptimize=ReleaseFast` full test build does not fit in 900 s at all** (attempt 1: 14 m
  40 s and still unfinished). So this task — "reproduce in Debug, ReleaseSafe *and* ReleaseFast" —
  needs three builds the watchdog is shorter than. The only safe shape is a `timeout` under 900 s
  plus a `$TMPDIR` cache dir that survives, so each call finishes the objects the last one started.
  Attempt 2 broke both halves: a fresh base copy *and* fresh `zl-dbg`/`zl-rf` cache dirs, discarding
  the warm `zc-*` caches its own retry prompt told it to reuse.
- **Nothing was ever on disk.** Neither attempt wrote `plan.md` — not even `PLAN` plus
  `## T-111: …` — so 3 251 s of measurement died with the sessions. The existing guidance ("write
  §1–§9 well before the middle of your time limit") is keyed to half of `TIMEOUT_PLANNER_S` = 2 700 s;
  both attempts died at 1 835 s and 1 416 s, so no clock-based advice could have applied. What
  would have: the head goes on disk before the first many-minute build.
- Not a cause, and worth recording for the next planner: `hc_mix_test.zig` pins mode-dependent
  constants (`measured_ulp`, `measured_combine_ulp`) inside the test file, and it is the second
  hottest file in `factory/hotspots.sh report . 20` (6 tasks, 1 116 lines changed). The task's
  trouble was the watchdog, not that churn, so no refactoring is proposed.
- Reported from the journals, not reproduced here (the attempt's `$TMPDIR` is deleted after the run):
  attempt 2 found the golden *drift* prints identical across Debug, ReleaseSafe and ReleaseFast, and
  a Debug `zig build test --summary all` exiting 0 with `Build Summary: 29/29 steps succeeded` while
  11 `failed command:` lines printed. The task's premise ("passes in Debug") and that quirk are two
  different claims; the next planner must measure both, since `run.sh` gates on the exit code alone.

## Changes made

- `factory/lessons.md` (Implementer, merged into the existing long-command lesson, not a new one):
  "run it in the foreground with its own `timeout`" became "a `timeout` *under* that 900 s and a
  `$TMPDIR` cache dir that survives, so a cut build resumes where it stopped; a longer `timeout` is
  a self-inflicted stall (T-111's planner ran `timeout 1800 zig build test -Doptimize=ReleaseFast`
  and died idle at 900 s with no plan)". Prevents: a session killed mid-build with nothing reported.
- `factory/agents/planner.md`, "Build it in a scratch copy first", new bullet: every build takes a
  `timeout` under the 15-minute idle limit, one cache dir per optimize mode under `$TMPDIR` so the
  next call resumes the cut one, the cold `ReleaseFast` test build of this tree is longer than the
  watchdog (it killed T-107's round 2 and T-111's attempt 2), and the attempt-before's `*.log` is
  read before re-measuring what it already ran. Prevents: the exact retry that failed here.
- `factory/agents/planner.md`, "Write the plan early": added that the head goes on disk *before* the
  first long build, with T-111's 7 minutes of measurements lost to a hung call as the example.
  Prevents: a whole attempt's work lost because the plan file never existed.
- `fitness/manifest.json`: unchanged. No round reached fitness, so nothing was measured that a
  threshold could be tightened against.

## Proposals

1. **`factory/config.sh`: the engine-fault pattern misses an abort.** `ENGINE_FAULT_PATTERN='\(#879\)'`
   does not match attempt 1's last line, `the engine stopped unexpectedly (exit code -6); the next
   request restarts it`, so an engine crash was counted as a role failure: it burned a planner
   attempt, failed T-111 and wrote a question file. Add `engine stopped unexpectedly` /
   `\(exit code -6\)` to the pattern so the task is requeued after `ENGINE_SLEEP_S` instead.
2. **Nudge the head of `plan.md` much earlier than `PLAN_NUDGE_S=$((TIMEOUT_PLANNER_S/2))`.** The
   nudge arms at 2 700 s; T-111's attempts died at 1 835 s and 1 416 s with no `plan.md` at all, so
   it never fired. Propose a separate check at ~600–900 s: no `plan.md` at all → resume the session
   with "write `PLAN` + the task line + §1–§9 now, mark unmeasured facts `not run`".
3. **Clamp a role's per-call `timeout` below `STALL_S`.** The harness accepted a bash call with
   `timeout: 1900` in a session whose idle limit is 900 s. Cap (or refuse and explain) a requested
   tool timeout above `STALL_S - 120`, so the call returns partial output and the agent resumes from
   its cache instead of losing the session.
4. **Requeue T-111 and fix its question file.** `factory/questions/T-111.md` quotes only "the planner
   produced no plan" — a human cannot answer that, and `grep -A2 '^## Question'
   factory/questions/*.md` finds the same placeholder question in 14 of the questions files. Put the orchestrator's attempt notes (status 1 engine exit -6; status 3 idle 900 s)
   in `## Question`, or skip the question when the failure reason is a fault or a stall. Answer this
   one with "retry": the cause was the watchdog and the engine, not an unanswerable task, and attempt
   2 already located the failing test and its `expected 8192, found 0`.
5. **Revisit T-107's rejected mode gates once T-111 lands.** T-107's proposal 2 (`build_fast_ok`,
   `build_small_ok`) was rejected in part because `zig build test -Doptimize=ReleaseSafe` fails at the
   base; T-111 is the removal of that pre-existing failure. When it merges, `build_fast_ok` /
   `build_small_ok` and a `test_release_safe_ok` become worth adding — none of these is a metric the
   analyzer measures today, so no ratchet is possible now.
