@AGENTS.md

## Claude Code in this repository

Claude Code sessions here **steer** the factory with the user; they do not do the factory's
work. Product features go into `BACKLOG.md` as tasks unless the user explicitly asks for them
to be built directly. Use `/steer` for a status review.

What we own (the factory may not change it): task order and text, the orchestrator
(`factory/*.sh`), the `Contract` sections of `factory/agents/*.md`, the analyzer
(`fitness/analyzer/`), and loosening of fitness thresholds.

- Steering sessions run **on** the factory host (Arch-Beast, also `ssh -p 25522 erik@217.27.186.206`
  from elsewhere): read its state and tmux directly, never ssh to it. The loop runs in tmux session
  `factory` from this same checkout, so keep the tree clean (edit in a scratch clone); its state, logs and `status.md` are in `~/.local/state/factory/`.
- Pause the factory with `factory/pause.sh` and continue with `factory/resume.sh`: a running agent
  stops within 15 s and later resumes its own pi session, and Strata's model is unloaded meanwhile.
  `touch ~/.local/state/factory/stop` ends the loop between iterations instead.
- The factory talks to us only through git (`factory/questions/`, `factory/proposals/`,
  run journals) and ntfy. It has a deploy key, no GitHub API access.
- Test orchestrator changes on the host with `FACTORY_OFFLINE=1 factory/run.sh --once` in a
  scratch clone before pushing. Offline mode never touches GitHub.
- The orchestrator is bash: `set -euo pipefail`, functions only, and the `main "$@"; exit $?`
  idiom, so a `git pull` that rewrites a running script cannot corrupt it.
- The analyzer must pass its own fitness functions: TigerStyle applies to our Zig too.
