---
description: Steer the factory - review progress, answer its questions, adjust backlog and fitness functions
---

We are steering the software factory together. The factory runs autonomously on the factory
host; our job is direction: the backlog, the fitness functions, answers to its questions, and
changes to the orchestrator itself.

1. **Sync:** `git pull --rebase origin main`.
2. **Gather** (in parallel where possible):
   - `BACKLOG.md`, and the last 10 lines of `factory/metrics.jsonl` and `fitness/history.jsonl`.
   - Open issues: `gh issue list --label factory:question --json number,title,body,url`,
     the same for `factory:proposal`, and the `factory:status` issue body.
   - Open PRs: `gh pr list --label factory:task --json number,title,url`.
   - The newest retros: `ls -t factory/runs/*/*/retro.md | head -3`, then read them.
   - If something looks stuck, the host log:
     `ssh -p 25522 erik@217.27.186.206 tail -n 50 ~/.local/state/factory/factory.log`.
3. **Report** briefly: what the factory is doing now, what got merged since last time, the
   factory's own fitness (approval rate, rounds to approval, stalls and timeouts), the product
   fitness trend (chart it when there are several data points), and then every open question
   and proposal with the factory's recommended answer and ours.
4. **Discuss and decide** with the user. Then act on the decisions:
   - Answer questions with `gh issue comment <n> --body ...`. This posts as the user, and the
     factory treats it as authoritative guidance, so post only text the user approved.
   - Edit `BACKLOG.md` (order is priority; follow the task template in the file).
   - Change `fitness/manifest.json`, `fitness/analyzer/`, prompts or the orchestrator. Humans
     may loosen thresholds; say why in the commit message. Run `fitness/run.sh . /tmp/fitness`
     before pushing, so main never fails its own gates.
   - Commit with descriptive messages and push to main. The factory picks changes up on its
     next iteration.

Focus for this session, if given: $ARGUMENTS
