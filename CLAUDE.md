@AGENTS.md

## Claude Code in this repository

Claude Code sessions here **steer** the factory with the user; they do not do the factory's
work. Product features go into `BACKLOG.md` as tasks unless the user explicitly asks for them
to be built directly. Use `/steer` for a status review.

What we own (the factory may not change it): task order and text, the orchestrator
(`factory/*.sh`), the `Contract` sections of `factory/agents/*.md`, the analyzer
(`fitness/analyzer/`), and loosening of fitness thresholds.

- The factory host is `ssh -p 25522 erik@217.27.186.206`. The loop runs in tmux session
  `factory`; its state and logs are in `~/.local/state/factory/`.
- Test orchestrator changes on the host with `FACTORY_OFFLINE=1 factory/run.sh --once` in a
  scratch clone before pushing. Offline mode never touches GitHub.
- The orchestrator is bash: `set -euo pipefail`, functions only, and the `main "$@"; exit $?`
  idiom, so a `git pull` that rewrites a running script cannot corrupt it.
- The analyzer must pass its own fitness functions: TigerStyle applies to our Zig too.
