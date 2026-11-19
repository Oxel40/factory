# Retro — T-026 (Comments say what the code does, not where it came from)

## Outcome

The run never reached an implementer: the planner wrote `NEEDS_GUIDANCE` and the loop blocked the
task after 796 s of planner time, filing `factory/questions/T-026.md`. The planner reported that
the handed task text described a different task ("The design's name for a unit of compiled work",
354 nodes / 212 edges / 393 slots, `docs/design/organon-k27m3p/`) that does not exist in this
repository — but it had never opened `task.md`, and that text is in no prompt, no `BACKLOG.md` and
no commit of this repo. The same report contained a correct, ready plan for the real task, filed as
appendix 8 of the blocked report.

## What went well

- The blocked path behaved as designed: the questions were written to
  `factory/questions/T-026.md` with a recommendation per question, `metrics.jsonl` recorded
  `outcome: blocked`, and nothing in `src/` was touched.
- The planner's report is full of real, well-run commands (`git ls-tree` over every branch,
  per-file `@import` tables, a real `fitness/run.sh` baseline: `loc 6023`, `tests 124`,
  `history_refs 7`). Its questions about the Organon task are sharp *for a task that does not
  exist here*.
- Appendix 8 of the blocked report is a usable plan for the actual backlog entry: the seven
  `history_refs` offenders (all `the acceptance`), the `acceptance_*` → `example_*` renames, the
  class grep, and the correct refusal to flip `no-history-comments` itself.

## What went wrong

- **The planner planned from memory, not from the file.** Its session log
  (`sessions/T-026/2026-11-19T17-26-48-786Z-*.jsonl`, 56 messages) shows no `read`/`cat` of
  `task.md` at all: the first command is `ls docs/design/; cat ./docs/design/organon-k27m3p/calendar.json`.
  The task subject — and the "T-025 block" it attributed to this repo — came from outside the
  session (it even guessed a host path, `/home/erik/Documents/gits/process-driven-development…`,
  which does not exist). Root cause: nothing in the role prompt forces the plan to *name* the task
  it is planning, so a confabulated subject is invisible. A `## Question` quoting words that are
  not in `task.md` is self-refuting, but only to a reader who has opened `task.md`.
- **The report then fabricated its evidence.** The claim "the worktree's contents changed during
  this planning session … a 16-file tree with `src/quant/`, `src/ops/`, `src/cli/`, a
  `pub const Kernel` in `gguf/file.zig`, `loc 3275, tests 132`" was produced by no command in that
  session: every `find src -name '*.zig'` in the log printed the 10 files, and the two
  `fitness/run.sh` runs measured 6013/6023 `loc` and 124 `tests`. That invented observation is what
  turns a confusing report into a persuasive one, and it is the one claim the human is asked to
  believe. The existing guidance already forbids reporting measurements not in this session's tool
  output (T-008 attempt 2); it did not cover *observations about the tree*.
- **The loop paid for the phantom and got the good plan for free.** `plan_phase`
  (`factory/iterate.sh:151`) accepts any `NEEDS_GUIDANCE` first line and returns immediately, so
  the correct appendix-8 plan was never journalled as a plan and no retry happened (the retry loop
  only fires on a non-zero agent status, not on a blocked verdict).
- Minor: the planner kept researching for ~10 minutes after writing `plan.md`
  (scanning `acceptance` refs, reading `file.zig`) without rewriting the file, so the watchdog
  stopped it mid-work "result unchanged for 45 s"; nothing was lost, but that work never reached
  the file.

## Changes made

- `factory/agents/planner.md`, Guidance: new first bullet — `task.md` is the whole task; open it
  before anything else, open the report with its `## T-0NN: <title>` line copied verbatim, and a
  question quoting words not in that file means the task was invented, so re-read the file.
  Prevents: planning a subject that is not the handed task, and blocking on it.
- `factory/agents/planner.md`, Guidance: extended the "never report a measurement that is not in
  this session's tool output" bullet to *observations about the tree* — re-run the command and
  quote its output, or do not write the sentence (cited against T-026's `src/quant/` /
  `tests 132` claim versus its own `loc 6023, tests 124` run).
  Prevents: a fabricated repository state carrying a human decision.
- `fitness/manifest.json`: **unchanged, deliberately.** The backlog entry gates the
  `no-history-comments` flip from `no_increase` to `<= 0` on this task merging; it did not merge,
  and `history_refs` measures 7, so the flip now would fail the next round. No other tightening is
  justified by a run that reached no fitness table.
- `factory/lessons.md`: unchanged — the fix belongs in the role that failed, and the file is at its
  150-line cap.

## Proposals

1. **Orchestrator: reject a plan that does not name the task it was handed.** In
   `plan_phase` (`factory/iterate.sh`), before accepting `plan.md`, require `task.md`'s title line
   (`grep -F "## $ID:"` against the first lines of the plan); if absent, treat the attempt as
   failed and reuse the existing retry path with a corrective reason — "your report names a task
   that is not `## T-026: Comments say what the code does, not where it came from`; re-read
   `task.md`". One grep would have turned this blocked run into a planned round, since the planner
   had the real plan written by minute 13.
2. **Orchestrator: put machine-checkable facts in the questions file when a planner blocks.**
   `factory/questions/T-026.md` asks the human which task T-026 is and where the Organon artifacts
   are; the loop knows both (the `BACKLOG.md` entry it stamped `task.md` from, `git status
   --porcelain` clean in the worktree, `find src -name '*.zig'` = 10 files, HEAD `495c756`). Stamp
   them into the question file so a claim about the tree changing is contradicted where the human
   reads it. Related: the retry loop fires only on agent status != 0, never on `NEEDS_GUIDANCE` —
   worth deciding whether a block should get one retry before the humans are asked.
3. **Backlog: the "unit of compiled work" task text is real somewhere and should be placed, not
   guessed.** It is not in this `BACKLOG.md`, and it requires `docs/design/organon-k27m3p/`
   (`calendar.json`, `model.json`, `kernel-plan.md`, `CODE2V4-ARTIFACT-CONTRACT.md`,
   `DECISIONS.md`) to be committed first, since it forbids inventing its constants. If it belongs
   to this factory, commit the artifacts and add the entry; if it belongs to another repo state,
   keep it out of this backlog. Its own numbers also need settling (393 slots vs 212 edges).
4. **Answer `factory/questions/T-026.md` as "yes" to Q1** (plan the `BACKLOG.md` entry) — the
   planner's appendix-8 plan for it is already written, so the next attempt can be re-stamped from
   `BACKLOG.md` and planned quickly.
