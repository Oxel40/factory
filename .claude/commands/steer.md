---
description: Steer the factory - review progress, answer its questions, adjust backlog and fitness functions
---

We are steering the software factory together. The factory runs autonomously on the factory
host and talks to us only through git and ntfy. Our job is direction: the backlog, the fitness
functions, answers to its questions, and changes to the orchestrator itself.

1. **Sync:** `git pull --rebase origin main`.
2. **Gather** (in parallel where possible):
   - `BACKLOG.md`, and the last 10 lines of `factory/metrics.jsonl` and `fitness/history.jsonl`.
   - Open questions: `grep -l '^status: open' factory/questions/T-*.md`, then read each one.
   - Open proposals: `grep -l '^status: open' factory/proposals/*.md`, then read each one.
   - The newest retros: `ls -t factory/runs/*/*/retro.md | head -3`, then read them.
   - Evolvability: `factory/hotspots.sh report . 20` (files that keep changing, churn x
     complexity in Feathers' quadrants, complex files nobody changes, and file pairs that change
     together across areas), and `change_locality` in the last 10 lines
     of `factory/metrics.jsonl` (files and areas each task touched).
   - Live status and work in progress:
     `cat ~/.local/state/factory/status.md; tail -n 30 ~/.local/state/factory/factory.log` (this
     session runs on the factory host; do not ssh)
     and `git ls-remote origin 'refs/heads/factory/*'`.
3. **Report** briefly: what the factory is doing now, what got merged since last time, the
   factory's own fitness (approval rate, rounds to approval, stalls and timeouts, time near the
   builder's cap), the product fitness trend (chart it when there are several data points),
   evolvability (a new hotspot or coupled pair, with the churn-versus-complexity scatter
   charted from the report, and tasks that reached across more areas than
   their concern needs: those are refactoring tasks to queue), and then every open question and
   proposal with the factory's recommended answer and ours.
4. **Discuss and decide** with the user. Then act on the decisions:
   - Answer a question by writing under `## Answer` in `factory/questions/<task>.md`. The
     factory treats it as authoritative guidance, so write only what the user approved.
   - Settle a proposal: set its `status:` to `accepted` or `rejected`, and act on accepted ones.
     An `Equivalent mutants claimed (audit)` section lists survivors the factory called
     equivalent: check each reason, and queue a test for any that some input could tell apart.
   - Edit `BACKLOG.md` (order is priority; follow the task template in the file).
   - Change `fitness/manifest.json`, `fitness/analyzer/`, prompts or the orchestrator. Humans
     may loosen thresholds; say why in the commit message. Run `fitness/run.sh . /tmp/fitness`
     before pushing, so main never fails its own gates.
   - Commit with descriptive messages and push to main. The factory picks changes up on its
     next iteration.

Focus for this session, if given: $ARGUMENTS
