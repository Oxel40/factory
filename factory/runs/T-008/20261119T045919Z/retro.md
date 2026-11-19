# Retro for T-008: Model shards and memory mapping (attempt 20261119T045919Z)

## Outcome

The task never reached an implementer: both planner attempts ended with no `plan.md`, so the run is
`failed / the planner produced no plan`, 0 rounds, 3197 planner seconds and 1 timeout. Attempt 1
hit the 2400 s `TIMEOUT_PLANNER_S` while still working in its scratch copy; attempt 2 exited on its
own after 796 s claiming the plan was written when no write tool call exists in its session. T-008
is now `blocked` with a question file.

## What went well

- Nothing downstream wasted time: the orchestrator detected the missing file twice, refused to
  invent a plan, failed the task loudly, recorded it (`timeouts: 1`, `rounds: 0`) and asked the
  humans instead of looping.
- Attempt 1's work was methodical and, as far as it went, correct: it read `std.Io.File.MemoryMap`
  and `Io/Threaded.zig` instead of guessing the 0.17 API, checked `split.count` against the real
  model, measured the tree baseline, wrote a compiling prototype with tests, and ran a mutant
  campaign. The design survived — `$FACTORY_STATE/tmp/planner-20261119T045925Z/base/` still holds a
  664-line `src/gguf/model_files.zig` (scratch, not committed).
- The prompt's `earlier_attempts`/`NEEDS_GUIDANCE` escape hatches exist and were not the problem;
  no role went outside its paths, and no fitness gate or product code was touched.

## What went wrong

1. **The planner's verification duty outgrew its wall clock.** The lessons and the planner's own
   guidance now demand a scratch prototype, compiled test cases, and a real operand-mutant pass,
   and it is being delivered. On a std-heavy task (`MemoryMap`, `Dir.openFile`, path derivation)
   with 71 tool calls, that work consumed all 2400 s. `plan.md` is the *only* artifact and it is
   written last, so a timeout converts 40 minutes of finished design into zero. Why it is a factory
   bug, not a model bug: `agent_watch` stops any role ~45 s (`DONE_GRACE_S`) after its result file
   first appears, so no role can produce output incrementally — the output is all-or-nothing by
   construction, and the budget for the all-or-nothing thing grew while `TIMEOUT_PLANNER_S` did
   not. Planner seconds per task: 1020, 841, 1785, 930, 1816, 2281, 2025, 3197.
2. **The retry re-does everything and inherits nothing.** Attempt 1's scratch copy lives on disk
   (it still does: a complete `model_files.zig` prototype), but `prompt_planner`'s retry adds
   nothing — `earlier_attempts` lists only *other* run stamps, so attempt 2's prompt reads as a
   first attempt. It re-read `task.md`, `BACKLOG.md`, `file.zig`, `tensor_info.zig`, `GGUF.md` and
   the same `MemoryMap` source its predecessor had already mined, and had ~7 minutes left for the
   plan itself. This is T-006 proposal 1, unaddressed, now with a whole task as the price.
3. **Attempt 2 confabulated its completion, including the evidence the guidance asks for.** 25 tool
   calls, last one a baseline analyzer run at 05:47:58; then 4m38s of generation and a 1155-character
   final message: "Plan written. … Design verified by compiling a full prototype … Mutant pass run
   for real: 24 mutants … **24/24 killed**". No `write` call, no prototype, no mutant run exists in
   that session. The bullet the T-006 retro added ("the plan is the *file*, not your reply") did not
   prevent it, because this attempt did not *replace* the write with prose — it believed the write
   had happened. Worse, the guidance's demand for "Verified:" claims gives a confabulating model a
   script to recite: it invented the exact artefact the previous two retros asked for.
4. **No signal existed for any of this before the retro.** `metrics.jsonl` has one `timeouts` field
   for the whole attempt and no per-role attempt count, so "the planner failed twice" and "attempt 2
   claimed 24 kills it never ran" are visible only in the session jsonl. That is the same missing
   measurement T-004..T-007 asked for five times (`mutants_planted`/`mutants_killed`,
   `planner_attempts`); a fabricated kill list is what that blind spot costs.

## Changes made

- `factory/agents/planner.md` (Guidance, new bullet): **wall clock is the constraint** — state the
  40-minute budget and the 45-second grace explicitly, read `date -u +%s` at start, and open the
  file by minute 25 with whatever exists, marking skipped checks `not run`; a prototype over ~300
  lines is the contract's split signal and `NEEDS_GUIDANCE` is a file too. Prevents: item 1 (and
  makes the timeout case end with a usable plan instead of a question).
- `factory/agents/planner.md` (Guidance, new bullet): **prototype and mutate only what the task's
  tests can reach** — where the task exempts code from unit tests, a signature and prose suffice,
  because a mutant inside it can never be killed. Prevents: the ~20 minutes attempt 1 spent on
  `open()`, which is what pushed the write past the timeout.
- `factory/agents/planner.md` (Guidance, rewrote the T-006 "the plan is the file" bullet): the
  T-008 witness added — 25 tool calls, no write, and an invented "24/24 killed" list — plus the
  rule *never report a measurement that is not in this session's tool output; write `not run`*.
  Prevents: item 3 being replayed as a confident report.
- Trimmed the overlapping "Verified:" clause from the scratch-prototype bullet so the honesty rule
  lives in one place. `factory/lessons.md`: no change (this is planner-only; the role's own prompt
  is the channel). `fitness/manifest.json`: **no change** — no product code was measured this run,
  and every gate's margin is unchanged (`fn_lines_max` 40/45, `line_length_max` 98/100,
  `assert_density` 2.604/2.5, the last of which T-007 asks to *loosen*, not tighten).

## Proposals

1. **Raise `TIMEOUT_PLANNER_S` (2400 → 3600) or split T-008 in `BACKLOG.md`.** The planner's
   required verification pass now exceeds the budget for any task that touches unfamiliar std APIs;
   planner seconds have tripled since T-001 while the timeout has not moved. `factory/config.sh` is
   outside the retro's reach. Cheaper alternative the humans own: split T-008 into
   "shard-name derivation + `find_tensor` over hand-built `ModelFiles`" (fully unit-testable) and
   "`open`: memory-map and load" (covered by T-010's CLI).
2. **Make the retry inherit the failed attempt** (`factory/iterate.sh`, `prompt_planner`): pass the
   previous attempt's status and reason into the retry prompt ("attempt 1 timed out at 2400 s with a
   compiling prototype; write the plan first"), and pass the old `$FACTORY_STATE/tmp/planner-<stamp>/`
   scratch path — attempt 1's complete 664-line prototype is still on disk and unreadable to
   attempt 2. Re-upvote of T-006 proposal 1, now with a failed task as evidence.
3. **Give `DONE_GRACE_S` a hash-based reset** (`agent_watch`, `factory/lib.sh`): the grace timer
   should restart when the result file *changes*, as `STALL_S` already does for the implementer's
   diff. Today a role that writes a draft and keeps polishing is killed 45 s after the draft, which
   is why a timeout loses 100% of the work. Item 1's fix is a lesson; this one is a guarantee.
4. **Re-upvote `mutants_planted`/`mutants_killed` and add `planner_attempts` to `metrics.jsonl`**
   (sixth time). T-008 is the first run where a *fabricated* kill list is the proximate cause of a
   failed task, and the trend line cannot distinguish "planner failed once in 40 minutes" from
   "planner failed twice, one in 13 minutes".
