# factory/config.sh: tunables for the orchestrator. Sourced by factory/lib.sh.
# shellcheck shell=bash
# Secrets (GH_TOKEN, NTFY_TOPIC) live in ~/.config/factory/env on the host, never in the repo.

# GitHub login whose issue comments the factory trusts as guidance. Everyone else is ignored.
FACTORY_OWNER=${FACTORY_OWNER:-Oxel40}
FACTORY_REPO=${FACTORY_REPO:-Oxel40/factory}

# Models per role, as provider/model from ~/.pi/agent/models.json. Changing these is how we A/B
# models: factory/metrics.jsonl records which model played each role.
MODEL_PLANNER=${MODEL_PLANNER:-strata/strata}
MODEL_IMPLEMENTER=${MODEL_IMPLEMENTER:-strata/strata}
MODEL_EVALUATOR=${MODEL_EVALUATOR:-strata/strata}
MODEL_RETRO=${MODEL_RETRO:-strata/strata}
STRATA_URL=${STRATA_URL:-http://127.0.0.1:8080/v1}

# Limits on everything. The model never stops on its own, so every role has a hard timeout and
# is stopped DONE_GRACE_S after its result file appears. The first request after idle includes
# a ~2 minute model load.
ROUNDS_MAX=${ROUNDS_MAX:-5}
TIMEOUT_PLANNER_S=${TIMEOUT_PLANNER_S:-2400}
TIMEOUT_IMPLEMENTER_S=${TIMEOUT_IMPLEMENTER_S:-4800}
TIMEOUT_EVALUATOR_S=${TIMEOUT_EVALUATOR_S:-2400}
TIMEOUT_RETRO_S=${TIMEOUT_RETRO_S:-2400}
DONE_GRACE_S=${DONE_GRACE_S:-45}
# Implementer only: stop when the diff has not changed for this long (it re-reviews forever).
STALL_S=${STALL_S:-900}
WATCH_INTERVAL_S=${WATCH_INTERVAL_S:-15}
LESSONS_LINES_MAX=${LESSONS_LINES_MAX:-150}

# Outer loop pacing.
IDLE_SLEEP_S=${IDLE_SLEEP_S:-300}
RETRY_SLEEP_S=${RETRY_SLEEP_S:-120}
ERRORS_CONSECUTIVE_MAX=${ERRORS_CONSECUTIVE_MAX:-3}

# Notifications: set NTFY_TOPIC (in ~/.config/factory/env) to enable; empty disables.
NTFY_SERVER=${NTFY_SERVER:-https://ntfy.sh}
NTFY_TOPIC=${NTFY_TOPIC:-}

# FACTORY_OFFLINE=1 runs the full loop locally: no GitHub, no push, merges into the local main.
FACTORY_OFFLINE=${FACTORY_OFFLINE:-0}

FACTORY_STATE=${FACTORY_STATE:-$HOME/.local/state/factory}

# Commits are authored by the factory and never signed (no human at the keyboard).
export GIT_AUTHOR_NAME=factory GIT_COMMITTER_NAME=factory
export GIT_AUTHOR_EMAIL=factory@localhost GIT_COMMITTER_EMAIL=factory@localhost
export PATH="$HOME/.local/bin:$HOME/.config/bin:$PATH"
