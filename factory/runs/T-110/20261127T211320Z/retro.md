# Retro T-110 — Fix the nine bad source citations (20261127T211320Z)

## Outcome

Approved in one round with every gate green. The plan dictated the whole change as eight diff
appendices, the orchestrator applied all eight (`plan_files_applied: 8`), and the implementer
wrote no product line at all: its report is nine re-derived before/after citations plus eight
Deviations. `citations_bad` went 9 → 0 (655 citations, 4 unresolved left alone), the diff is 31
lines over 8 files, and `golden_regen_ok 1` proves the README line is what the generator's
`printf` writes.

## What went well

- A comment-only task planned as pure diff: 8/8 appendices applied, evaluation matched every
  fence line-for-line (`8/8 SAME`), §3's numstat and shortstat exact, and the `fitness-prediction`
  block matched the run exactly, including `loc 28919`.
- The implementer re-measured the reference tree instead of trusting the plan and reported eight
  Deviations, seven of them refuting plan text with the line the reference actually prints —
  and changed nothing in the tree because none of them mattered. That is the right shape.
- The evaluator re-read all nine citations against the reference itself and planted five by hand
  (the tool plants nothing on a comment diff): two regressions caught (`bad 1`), three blind
  spots named (`bad 0`), and the two nits are pre-existing facts, not this diff's.
- The task closes the class the retros named ten times: `citations_bad` was stuck at 9 through
  T-096…T-109 while the gate only stopped it rising.

## What went wrong

- **The plan's §7 quoted the reference tree from memory, not from the checkout.** Six
  measurements are wrong for this tree: 1485 is `float row_sum = 0;` not `#ifdef __FAST_MATH__`,
  1486 passes `&row_sum` not `&dst[0]`, 1487 is the store not `#else`, 1488 is `}` not "the loop
  below it", `:913` builds `conv_input` not `ci`, `grep -c rotate_pairs` is 4 not 6, `grep -c
  step_state_elements` is 14 not 5. Root cause: upstream llama.cpp as remembered, not `awk` of
  the file the citation names — and all three `ops.cpp` copies in Strata are identical, so no
  copy holds the quoted text (verified: `awk NR==1485` in all three prints `float row_sum = 0;`).
  The gate that should have caught it is a document check, and it saw nothing.
- **The plan contradicted itself on the fact it was about.** §4's before/after table dictated
  `ops.cpp:1483-1487` for two sites while Appendices A and E dictated `1483-1486`, and §7 item 3
  asserted "1487 or 1488 answers nothing". The tree holds the appendices and is right; the
  implementer had to adjudicate its own plan (Deviation 1). This is the "give each fact one
  owner" rule broken again, in a table that restates numbers the fences own.
- **§7 item 9 and §9 declared citations "verified where they are cited" without reading them**,
  and banned touching them — so both false citations survived a citation task and became the
  follow-up (`:916` named for the reshape, which is `:917`; `:34,36` mapping `group_count` to the
  `INNER_SIZE` read, which is `:37`). "Verified" is a measurement claim that cost a task.
- **Planner attempt 1 lost 1 531 s and 82 commands.** Its last assistant turn was thinking-only —
  "All good. Now write plan.md." with `stopReason: stop` and no tool call, which ends the session
  (status 1). The change was finished in scratch: `$TMPDIR/planner-T-110-…/fix.patch`, 126 lines,
  the eight appendices — but `plan_harvest` accepts only `plan*.md`, and `PLAN_NUDGE_S` is
  2 700 s, past that session's life, so no nudge fired. Attempt 2 re-measured from nothing: 113
  commands, two compactions, 43 min. `planner_attempts: 2` in four of the last five metrics rows,
  so this is a trend, and it is a harness gap, not a role's character.
- Neutral: the human steer commit `9446474` (`symbols_bad`, `line_citations`, `comment_ratio`
  gates) landed at 22:07Z, mid-run, so this round's `fitness.json` carries none of them. No role
  is at fault and the diff moves none of those metrics (`line_citations` unchanged), but the next
  task's round 1 is the first round those gates ever run.

## Changes made

- `fitness/manifest.json`: `citations-never-grow` `no_increase` → `<= 0`, gate stays on. T-110
  took `citations_bad` to 0, so the ratchet is now a permanent floor instead of a comparison with
  the last merged history row (which the evaluator noted was still open to 9 at this commit, and
  is null-passing wherever Strata is absent). Prevents: a later task re-acquiring a bad citation
  because the baseline was lost. `factory/ratchet.sh` accepts it (exit 0).
- `factory/agents/planner.md` (Guidance, "Comments the plan dictates"): a cited range and the
  reference text quoted beside it come from one `awk 'NR>=a && NR<=b'` of the file the citation
  names, and are written once. Prevents: the six remembered reference lines and the §4 table that
  contradicted the appendices.
- `factory/agents/planner.md` (Guidance, "Appendices are the code"): a §7/§9 line calling a
  citation `verified` or `leave it alone` is a measurement claim — paste the line it names or
  write `not read`. Prevents: the two false citations T-110 explicitly protected, which became a
  whole follow-up task.
- `factory/lessons.md`: unchanged. `Facts` ("measured in this session, never recalled: about the
  reference by grepping it") already covers the root cause; the failure was planner-specific in
  form, so it lives in the planner's prompt.

## Proposals

1. `fitness/citations.sh` cannot see a citation whose line exists but says something else — the
   evaluator measured `bad 0` for a `:917`→`:916` re-point and for a `.c` `printf` citation
   edited without its README. Machine-checkable subset: for a citation written directly after a
   backticked name (`` `rotate_pairs` (`…ops.cpp:6063-6079`) ``), require that name to occur
   inside the cited range, and count those as `bad`. That rule catches both T-110 nits
   (`:916` is `build_rs`, the reshape is `:917`; `group_count` is read at `:37`, not `:34`).
2. A plan-side check the orchestrator can run: for every reference line the plan quotes next to a
   line number, `awk` the cited range of the file the citation names and `grep -F` the quoted
   text against it; report a mismatch as a `plan_problems` line. Same for ranges: every
   `path:N-M` in a §4 table must equal the one in the appendix that dictates it. Both T-110 plan
   defects were mechanical and were read past by `plan_problems`.
3. Orchestrator (`factory/iterate.sh`, planner phase): when an attempt ends with status 1 and no
   `plan.md`, print `find "$AGENT_TMPDIR" -maxdepth 3 -name '*.patch' -o -name '*.py'` into the
   retry reason, and let `plan_harvest` build appendix fences from a git-format `*.patch` (T-110's
   attempt 1 had the complete 126-line change there). Also worth weighing: `PLAN_NUDGE_S`
   (2 700 s) never fires for a session that dies at 1 531 s — a nudge keyed to the attempt's own
   life, or to "no write tool call yet", would have saved the 43 minutes of re-measuring.
4. The 4 `unresolved` citations to `tests/golden/gen/ops.c` (`src/ops/matvec.zig:6`,
   `src/ops/rms_norm.zig:72`, `src/ops/router.zig:16`, `:36`) point at a file this tree no longer
   holds and are counted separately from `citations_bad`, so no gate sees them. Either fold them
   into the `path:N` sweep tasks BACKLOG already lists, or add `citations_unresolved` to the
   gate. Backlog decision.
