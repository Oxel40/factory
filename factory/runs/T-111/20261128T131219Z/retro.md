# Retro — T-111, Find why `hc_mix_test` fails in ReleaseSafe (approved, 2 rounds)

## Outcome

The task's answer is 8 lines in one file: `tests/golden/hc_mix_test.zig:at()` loads its four bytes
through `*const volatile [4]u8`, so the pinned ulp distances mean the same bits in Debug, ReleaseSafe
and ReleaseFast and no ULP limit moves. Round 1 shipped **nothing**: the implementer applied the
plan's dictated fix (13 `@setFloatMode(.strict);`), measured it inert in ReleaseSafe, reverted it and
said so; the evaluator found the real cause that round — LLVM constant-folds `@exp` of an
`@embedFile`d operand, `Debug` calls Zig's runtime `@exp` — and its 8 numbered items became round 2
verbatim. Both rounds passed every gate; the mutation pass planted nothing both times (`/// Test
helper` body), so the table proved only that the base tree still builds.

## What went well

- The extra round bought a *measured* falsification rather than an inert diff with a claim on it: the
  round-1 report's probe (`unfused=bdbf6000`, `fused=bdbf65b3`, `golden=bdbf8000`, and the implied
  weight one ulp off `3f619307`) is what let the evaluator name the mechanism in one pass.
- The evaluator's items were executable, not diagnostic: item 1 named the fix, item 4 killed the
  `std.math.exp` candidate with `/usr/lib/zig/std/math.zig:334` (`std.math.exp` *is* `@exp`), item 6
  gave the per-module recipe (`golden_roots`, one path, 11 s / 19 s). Round 2 answered 1–8 one per
  paragraph.
- Round 2 refused to paper over the hole: `gdn_step_test.zig` has no ReleaseFast verdict in either
  tree, reported as `no verdict` with the timings, and the evaluator pushed it further (whole tree
  minus that root: `655/655` in 50 s; that module alone: 300 s at -j1 at 99.7 % CPU of one core).
- The three nits of the APPROVE are all measured and all already in the T-090 follow-up list,
  including the gate gap (`fitness/run.sh:311` runs a bare `zig build test`; the `volatile` → plain
  plant passes Debug `404/404` and fails ReleaseSafe `403/404`).

## What went wrong

- **The plan's cause was arithmetic, not an experiment.** §4: "the only way the same source … returns
  the recorded value exactly in an optimized build and misses it by 8 192 ulps in `Debug` is that the
  optimized build … contracted `block * w` and the following `+ residual` into one fused
  multiply-add". A valid elimination only if the alternatives were run, and they were not: the plan
  names `$TMPDIR/fix` and never runs its own §6 step 4 (ReleaseSafe with the fix applied, `exit=0`)
  there. One command would have printed the failure and the plan would have said `hypothesis`. That
  is the whole extra round, and it is the same shape as the plan fictions the retro already names —
  a section that dictates instead of pastes — but for a *cause* rather than a literal.
- **The plan holds no code at all**: `grep -c '^## Appendix' plan.md` is 0 against three citations
  (§3, §4, §6), so `plan_files_applied: 0`. Worse, `diff plan-attempt-1.md plan.md` is **empty** —
  attempt 2 changed nothing and the same 3 `plan_problems` lines stand in both, across 6 652 s of
  planner time (1 compaction). The run then went on with a prose-only plan, and with no fence the
  invented names multiply: two of §4's five helper names (`derive_norm`, `derive_sums`) exist in no
  file, and all six §7 test names are fictions (the real ones found by round 2). Second run in a row
  after T-120's six invented §7 items.
- **Both rounds spent ~1 600 s on whole-tree `ReleaseFast`** and never got a `Build Summary:` line.
  The cause is one file's ReleaseFast compile, not the machine, and round 2's report attributed it
  anyway — `2m23s user in 14m wall, i.e. it is thrashing` — a false sentence in the merged record
  that the evaluator's Notes had to overturn. The per-module recipe (one `golden_roots` path) costs
  11–19 s and neither round thought of it before being told.
- **No gate sees the class this task exists for.** `fitness/run.sh:311` runs `zig build test` with no
  `-Doptimize`; the mutation pass refuses the only changed region. So `test_ok`,
  `no-surviving-mutants` and `mutation_ok` were all vacuous, and the fix's load-bearing token is one
  word inside a `/// Test helper` body.
- **`plan_prediction` was not a paste of anything**: `tests 30`, `asserts 143`, `loc 30 457`,
  `functions 690` against the measured `538 / 684 / 27 822 / 406`. The orchestrator flagged it (and
  only the `tests` key) in both attempts; the retry left it alone.

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/lessons.md` (Facts) | what a compiler *does* at an optimize level is a tool fact: plant the alternative and run it (T-111's fused-multiply-add blame vs the folded `@exp` load) | a plan and a report agreeing on an unmeasured mechanism |
| `factory/agents/planner.md` (scratch section) | a task whose deliverable is a cause is planned by experiment: §4 carries the separating paste, and a dictated fix is one the planner ran in scratch, before/after; otherwise §4 says `hypothesis` and §6 step 1 is the measurement | the whole round 1 of this run |
| `factory/agents/planner.md` (fence/prose rule) | with no appendix fence, a function or test name comes from `grep -n 'fn \|test ' <file at base>` | §4's two invented helper names and §7's six invented test names (T-120, T-111) |
| `factory/agents/implementer.md` (optimize-mode rule) | measure an optimized mode module by module (one `golden_roots` path in a scratch copy; 11 s / 19 s vs `gdn_step_test.zig`'s unterminated ReleaseFast compile), and attribute a cut build only to what you timed; dropped the now-stale `zig build test -Doptimize=ReleaseSafe already fails at the base` sentence (T-111 fixed it) | 1 600 s of two rounds burned on one whole-tree build, and `it is thrashing` shipped as a fact |
| `factory/agents/retro.md` | price an empty `diff plan-attempt-1.md plan.md` as time-only; `plan_files_applied: 0` causes updated against the human's `plan_apply` (appendices that parse now land, `iterate.sh:600`) plus the new case of a plan with no appendix heading at all (`iterate.sh:645` notes nothing when `APPLIED` and `SKIPPED` are both empty) | a retro re-detecting a gap the note already named, and a stale plumbing lesson |
| `fitness/manifest.json` | **unchanged**. Nothing here is safe to ratchet: the diff is 8 lines, `comment_ratio` 0.341 sits 0.001 under its 0.35 gate (T-115…T-118 own that number), and the real gap needs a metric `run.sh` does not produce | — |

## Proposals

1. **Gate the optimized modes.** Add a ReleaseSafe test step to `fitness/run.sh` and a
   `test_releasesafe_ok` gate (evaluator measured the full tree at 48 s wall, warm cache,
   `29/29 steps; 683/683`). Without it the whole class T-111 was opened for is invisible: the
   plant that deletes the fix passes Debug `404/404` and fails ReleaseSafe `403/404`, and the
   mutation pass cannot reach the line. Decide whether ReleaseFast joins it too (see 2).
2. **Split `tests/golden/gdn_step_test.zig` before its comment sweeps reach it** (hotspot: 3 of the
   last 20 tasks, 699 lines, score 2097; T-129 and T-116 both list it). Its ReleaseFast compile has
   no verdict at 300 s on one core, so `zig build test -Doptimize=ReleaseFast` can never print a
   `Build Summary:` for the tree and every future round rediscovers that at 1 600 s. Its split is a
   nits item in T-090; the decision is whether it belongs ahead of the sweeps.
3. **A backlog task for the residual drift**, which this task deliberately left alone (plan §9):
   Zig's runtime `@exp` is one ulp off the `expf` the golden generator called, and the cancellation
   in `575.5 + (-653.3 * 0.881)` amplifies that to 8 192 ulps at element 8 160; the same drift shows
   without failing a pin (`swiglu` 3 ulps, `gdn_step` worst 4 096). No BACKLOG entry names it, and
   T-099 (`app forward --check`) will hit it head-on.
4. **Orchestrator: a retry that rewrites nothing is not a plan.** `cmp plan-attempt-1.md plan.md`
   here is empty with the same 3 problems; the planner spent 6 652 s and produced a plan with no
   code in it, which the round then implemented from prose. Either treat that as "no plan"
   (status 2), or make attempt 2's prompt open with the exact `cat >>` each missing appendix needs.
5. **Orchestrator/analyzer: two cheap checks.** (a) Extend `plan_problems`' prediction check from the
   `tests` key to every predicted key against the last `fitness/history.jsonl` line — T-111's
   `loc 30 457` / `functions 690` / `asserts 143` against `27 822` / `406` / `684` passed the check
   untouched in both attempts. (b) When `plan_problems` names an appendix with no heading, put §3's
   file list into the implementer's prompt as "no code was applied; write these yourself": with zero
   appendix headings both `APPLIED` and `SKIPPED` are empty, so `iterate.sh:645` prints nothing at all.
