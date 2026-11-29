# Retro for T-116: Comments in the remaining golden op tests, part 1

attempt `20261129T021545Z`, base `a1a5094`, approved in 1 round on 2026-11-29.

## Outcome

Four golden op test files were swept of comments and line-number citations: 383 → 160 comment-only
lines (58%), the task's citation grep 0 in all four, no code byte changed, every gate green first
try. 5 107 agent-seconds (planner 2 914, implementer 1 157, evaluator 1 036), one round, one
planner attempt, `plan_problems: 0`, `plan_files_applied: 4`, no path violations, stalls or
timeouts. The round's only real work was not implementation: the plan's four appendices missed the
task's own acceptance and the implementer deleted 33 comment lines the plan never listed.

## What went well

- `plan_apply` wrote all four fences (`4 applied, 0 not`), so the implementer spent 1 157 s instead
  of typing out 1 698 lines, and spent its time measuring instead.
- The implementer treated the plan as a claim, not as the tree: it ran the task's acceptance over the
  applied fences first, found them at 193 against the task's ≤191 and the plan's own ≤175, deleted
  33 more lines in §4's classes only, listed every line with the line it sat on, and reported four
  deviations — three about the plan. The evaluator reproduced all four and the count table exactly.
- The plan's §2 rule "sentences are deleted whole, never compressed into shorter sentences" held:
  block-by-block, every changed comment block is base text with whole sentences removed, and the only
  newly written sentence in the four files is one reference citation, which the evaluator verified at
  `qwen4exp.cpp:323` and `:331`.
- The evaluator refused the vacuous mutation gate: it proved code identity with the task's own `sed`
  plus two control plants (an edited needle literal, an edited `case_bytes`), each printing a 2-line
  diff while the swept file prints none. On a comment-only diff that is stronger evidence than any
  operator set, and it said so in Notes.
- Trend: five of the last ten tasks (T-115, T-129, T-130, T-126, T-116) are one-round approvals of
  comment and move tasks with whole-file fences applied; `plan_prediction` was exact for T-126 and
  T-130 and off for T-116 (`comment_ratio` 0.307 predicted, 0.319 measured).

## What went wrong

1. **The plan declared a number and never measured the fences it shipped.** §3's `after (fence)`
   column says `not run` in the committed plan (6 `not run` in the final file), §6 step 3 names the
   exact command (`grep -c '^[[:space:]]*//'` of each fenced file) and the two thresholds, and §6
   step 6 promises the prediction block comes from a scratch run with all four fences. None of that
   ran: the fences hold 75 + 85 + 17 + 16 = 193 comment-only lines (re-measured here out of the plan
   with `awk`), over the task's 191 and its own target 175. Why did no check see it? `plan_problems`
   checks headings, cited appendices, fence parsing and prediction *key names*; `prediction_problems`
   checks only `loc`/`tests` against `history.jsonl` and the hedge `not measured` on the block's own
   lines or the three **above** it. This plan's hedge was `Provisional:` at line 189, four lines
   **below** the block at 185, and a different word. Hence `plan_problems: 0` for a plan whose code
   fails the task.
2. **The prediction was arithmetic, and no role is shown the disagreement.** §8's row reads "~200
   comment lines deleted, none added; expect ~0.307"; the finished tree prints 0.319. `metrics.jsonl`
   records the gap and each round's `fitness.md` prints no plan-vs-measured comparison, so the
   implementer had to notice it and put it in Deviations (T-114 proposal 5, still unbuilt).
3. **The rescue sweep reached the lines no gate measures.** Both nits are deleted `///` doc lines on
   test constants (`file_checksum`, `gamma_not_one`, now a bare `10_240` under `dim // 10 240`).
   `pub_undocumented` covers `src/` only — plan §2 says so out loud — so a fact-bearing doc comment
   deleted in `tests/golden/` is invisible to every gate, and the acceptance metric pushes exactly
   that deletion. T-114's proposal 4 asked for this measurement and is still open.
4. **One dictated command was wrong.** §6 step 2's `sed 's://[^"]*::g; s/[[:space:]]*$//' |
   grep -vE '^[[:space:]]*//'` leaves the emptied comment as a blank line and so reports noise for
   any comment-only change; the implementer ran it on the plan's own file, saw only blank lines, and
   used the task's command. The planner prompt already orders "Run every command before you dictate
   it" — one recurrence, no new text.
5. **Cost, not fault:** 1 698 lines of whole-file fences to change 281 lines; 1 924-line plan, 2 914
   planner seconds, 2 compactions. That is the shape of the remaining sweep tasks, so it is a
   Proposal (diff-form appendices), not a lesson.

## Changes made

- `factory/agents/planner.md` (Guidance, "Appendices are the code"): new bullet — a count that
  `task.md`'s acceptance runs over the changed files is measured over the fence with that same
  command before the plan is final, and `not run` / `Provisional` belong to the seed write, not to a
  finished §3 or §8, with T-116's numbers (193 fences against 191 and 175; 0.307 against 0.319).
  Prevents: an applied appendix set that misses the task's acceptance and a round whose work is a
  rescue sweep the plan did not list.
- `fitness/manifest.json`: nothing. `comment_ratio` is 0.319 against a `<= 0.33` gate; lowering it to
  0.32 leaves 0.001 of margin (about 30 lines of 27 113), which is a coin flip, not a ratchet.
- `factory/lessons.md`: unchanged, deliberately. The rule that broke is planner-specific and already
  reads "the `fitness-prediction` block is pasted from the run of the tree that holds every
  appendix"; adding a near-duplicate principle to a file at its word cap (1 798/1 800) would buy
  nothing the planner bullet does not already say. The missing enforcement is a checker, filed below.

## Proposals

1. **Orchestrator: measure the plan's own fences before round 1.** Re-files T-088 proposal 2 and
   T-114 proposal 5, and belongs with the open T-129 proposal 1 / T-115 proposal 2 — one pass, not
   four. `plan_apply` already extracts every fence to `$scratch` and commits it
   (`factory/iterate.sh:600`), so the analyzer can run on that exact tree. Minimum scope: (a) report
   as a plan problem any `fitness-prediction` key that disagrees with that run, and print
   prediction beside measurement in each round's `fitness.md`; (b) widen `prediction_problems`
   (`iterate.sh:365`) to `provisional|not run|not measured` on the block's own lines *and* the three
   below it — T-116's hedge sat four lines under it and used an unlisted word; (c) `plan_problems`: a
   table cell left `not run` in the final plan (the seed write may keep it; `planner_nudge:710`
   tells the planner to write it). T-116 recorded `plan_problems: 0` for a plan whose shipped fences
   hold 193 comment-only lines against its own §6 target of 175 and the task's 191.
2. **A metric for doc comments deleted, advisory first** (re-file of T-114 proposal 4; T-116 is its
   first measured cost). Count `///` and `//!` lines the diff deletes, per file. `pub_undocumented`
   covers `src/` only, so in a golden-area sweep a deleted fact-bearing doc line is invisible to
   every gate while the acceptance metric rewards deleting it — this round's two nits are exactly
   that, and four more sweep tasks (T-117…T-125, T-121) follow.
3. **Comment-only sweeps: a ` ```diff ` appendix instead of whole files.** `plan_apply` already
   applies diff fences with `git apply --recount --whitespace=nowarn`, and for a task whose
   acceptance is "with comments stripped, every file is identical to the base", `git apply` *is* that
   proof — T-116 instead dictated an identity command that did not work and spent implementer and
   evaluator time re-proving byte identity by hand. Measured shape: 1 924-line plan, 1 698 fenced
   lines, 281 lines actually changed, 2 planner compactions. This narrows the planner's standing
   "the fence must be the whole file" rule (T-084), so it is a human call, not mine.
4. **Nits have no carrier but `nits_followup`.** Both of this round's nits sit in
   `tests/golden/hc_mix_test.zig` and `tests/golden/router_test.zig`, and no task still `todo` lists
   those files (T-117…T-125 are `src/` sweeps, and the `tests/golden/` tasks that named them, T-094
   and T-095, are `done`), so do not fold them into a later sweep — only `nits_followup` or T-090
   ("Fix the evaluator nits of recent tasks", still `todo`) can carry them.
5. **No hotspot task from this run.** `factory/hotspots.sh report . 20` leads with
   `src/model/config.zig`, `src/model/weights.zig` and `src/model/config_test.zig` (the last already
   split by merged T-126), and this run's four files are sweep targets — `hc_mix_test.zig` is #4 at
   3 tasks / 717 lines and is now swept. The coupling that would make such a change local (one owner
   per generator's printed citations) is T-086 proposal 2 / T-088 proposal 3, deferred by the humans
   to M3. Do not open a third.
