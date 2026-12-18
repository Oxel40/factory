# factory/config.sh: tunables for the orchestrator. Sourced by factory/lib.sh.
# shellcheck shell=bash
# Host-specific settings (NTFY_TOPIC) live in ~/.config/factory/env, never in the repo.

# Git access is a deploy key scoped to this one repository: no GitHub API, no account.
FACTORY_REPO=${FACTORY_REPO:-Oxel40/factory}
FACTORY_DEPLOY_KEY=${FACTORY_DEPLOY_KEY:-$HOME/.config/factory/deploy_key}
export GITHUB_URL=https://github.com/$FACTORY_REPO

# Models per role, as provider/model from ~/.pi/agent/models.json. Changing these is how we A/B
# models: factory/metrics.jsonl records which model played each role.
MODEL_PLANNER=${MODEL_PLANNER:-strata/strata}
MODEL_IMPLEMENTER=${MODEL_IMPLEMENTER:-strata/strata}
MODEL_BUILDER=${MODEL_BUILDER:-$MODEL_IMPLEMENTER}
MODEL_EVALUATOR=${MODEL_EVALUATOR:-strata/strata}
MODEL_RETRO=${MODEL_RETRO:-strata/strata}
STRATA_URL=${STRATA_URL:-http://127.0.0.1:8080/v1}
# Strata's API key, a STRATA_API_KEY=... line (strata.service's EnvironmentFile). Every request to
# Strata needs it, /unload too; pi reads the same file through ~/.pi/agent/models.json. Absent,
# requests go without a key.
STRATA_KEY_FILE=${STRATA_KEY_FILE:-$HOME/.config/strata/api-key.env}
# The ggml checkout tests/golden/gen/run.sh compiles against, for the plan checker's C appendix
# check. Absent, C appendices are not checked.
GGML_DIR=${GGML_DIR:-/home/erik/Documents/gits/Strata/source/engine/third_party/strata-ggml/ggml}

# 1: before round 1, the orchestrator writes the plan's whole-file appendices and applies its
# appendix diffs (plan_apply), so the implementer edits them instead of typing them out again.
# metrics.jsonl's plan_files_applied and seconds.implementer measure it; 0 turns it off.
APPLY_PLAN=${APPLY_PLAN:-1}

# builder: round 1 is one `builder` session that writes a short prose plan.md and then builds and
# verifies the change in the worktree; rounds 2+ are the implementer, as before. planner: the
# read-only planner writes plan.md with code appendices, plan_apply writes them into the tree, and
# the implementer finishes round 1. Measured on T-099..T-132 (2026-11-30): planner sessions were
# 47% of agent time, building and testing the whole change in a $TMPDIR copy, and the implementer
# then spent 2-21 min re-checking it on a clean handoff and 74-78 min repairing a broken one.
# metrics.jsonl's `pipeline` says which ran.
PIPELINE=${PIPELINE:-builder}

# Limits on everything. The model does not always stop on its own, so every role has a hard
# timeout, and is stopped when its session has been idle for STALL_S: no reply ended and no tool
# call returned, which is one command that never returns. A role whose result file is whole is
# stopped once the file has been unchanged for DONE_GRACE_S; a planner's plan is whole once
# plan_complete says so. A result file that exists at the timeout still counts. The first request
# after idle includes a ~2 minute model load.
ROUNDS_MAX=${ROUNDS_MAX:-5}
TIMEOUT_PLANNER_S=${TIMEOUT_PLANNER_S:-5400}
TIMEOUT_IMPLEMENTER_S=${TIMEOUT_IMPLEMENTER_S:-4800}
# The builder plans and implements, with nothing handed over in between (planner p90 ~80 min,
# implementer ~30 min on a clean handoff, T-099..T-132).
TIMEOUT_BUILDER_S=${TIMEOUT_BUILDER_S:-7200}
# A planner with no plan.md this far in is stopped and its own session resumed with an order to
# write the plan now from what it has (lib.sh run_agent). 0 disables. T-096 and T-097 each spent
# 2 x TIMEOUT_PLANNER_S building code in $TMPDIR and wrote no plan.
PLAN_NUDGE_S=${PLAN_NUDGE_S:-$((TIMEOUT_PLANNER_S / 2))}
# An earlier nudge, only while plan.md does not exist at all: write the sections now, appendices
# and the fitness-prediction later. 0 disables. T-111's two attempts died at 1,835 s and 1,416 s
# (an engine crash, the idle watchdog) with no plan.md, before PLAN_NUDGE_S could fire, and T-110's
# at 1,531 s with the whole change finished in its $TMPDIR.
PLAN_NUDGE_FIRST_S=${PLAN_NUDGE_FIRST_S:-900}
# An unfinished plan is nudged only once it has stood still this long: a planner appending a
# whole-file appendix writes for minutes between changes.
NUDGE_QUIET_S=${NUDGE_QUIET_S:-600}
# 3600, not 2400: T-040's evaluator did 36 minutes of measured work and was stopped four minutes
# short of its verdict. An evaluator that hangs is now stopped by STALL_S, not by this.
TIMEOUT_EVALUATOR_S=${TIMEOUT_EVALUATOR_S:-3600}
TIMEOUT_RETRO_S=${TIMEOUT_RETRO_S:-2400}
DONE_GRACE_S=${DONE_GRACE_S:-45}
# A session that ends without its result is resumed once only when this much of its time is left.
RESUME_MIN_S=${RESUME_MIN_S:-300}
# Longer than the longest single reply seen (~7 min, T-050's planner) and than one mutation pass
# (~500 s), the longest command a role is asked to run.
STALL_S=${STALL_S:-900}
WATCH_INTERVAL_S=${WATCH_INTERVAL_S:-15}
# Each agent runs in its own systemd scope with this much memory. The host has 61 GB and Strata
# holds ~47 GB, so one runaway command without a cap is a global OOM: T-059's hand-written GGUF
# parsers (15 GB and 60 GB) took Strata and the loop's tmux scope down twice. Under the cap the
# kernel kills only the largest process of the agent's scope (exit 137); OOMPolicy=continue keeps
# pi alive to read that and go on.
AGENT_MEMORY_MAX=${AGENT_MEMORY_MAX:-10G}
AGENT_SWAP_MAX=${AGENT_SWAP_MAX:-2G}
# Credentials no agent and no fitness run may read (lib.sh hidden_args): guard confines writes, not
# reads, and agents have the network. pi needs ~/.pi and Strata's key file, so those stay readable.
AGENT_HIDDEN_PATHS=${AGENT_HIDDEN_PATHS:-"$(dirname "$FACTORY_DEPLOY_KEY") $HOME/.ssh $HOME/.gnupg
$HOME/.config/gh $HOME/.1password $HOME/.docker $HOME/.kube $HOME/.aws $HOME/.azure
$HOME/.config/gcloud $HOME/.netrc $HOME/.git-credentials $HOME/.config/git/credentials
$HOME/.password-store $HOME/.local/share/keyrings"}
# The most words a retro may leave in factory/lessons.md, and in each factory/agents/*.md. The
# caps were 150 lines and 9,100 words until 2026-11-27: lessons.md met its line cap by merging
# paragraphs into 2,400-column lines (4,856 words), and planner.md grew from 2,460 to 9,085 words
# of case law, which slowed planning into timeouts. Both were distilled to principles (1,400 and
# 1,700 words); a new rule must replace or merge an old one, and a lesson that keeps failing
# becomes a gate proposal instead of a longer paragraph.
LESSONS_WORDS_MAX=${LESSONS_WORDS_MAX:-1800}
PROMPT_WORDS_MAX=${PROMPT_WORDS_MAX:-4000}
# Free space needed on $FACTORY_STATE's disk before each iteration and each agent run. One task's
# Zig cache and agent scratch reach ~20 GB: mutation testing rebuilds the product many times.
DISK_FREE_MIN_GB=${DISK_FREE_MIN_GB:-25}

# Outer loop pacing.
IDLE_SLEEP_S=${IDLE_SLEEP_S:-300}
RETRY_SLEEP_S=${RETRY_SLEEP_S:-120}
ERRORS_CONSECUTIVE_MAX=${ERRORS_CONSECUTIVE_MAX:-3}

# Strata engine faults. A fault is not the task's: the task is requeued and the loop waits
# ENGINE_SLEEP_S, longer than Strata's 600 s idle unload, so the next request loads the model
# fresh (2026-11-24: one non-finite state blocked T-062 to T-076 in an hour). The same task
# hitting a fault ENGINE_ABORTS_MAX times in a row stops the loop for a human.
# T-111: an abort reads `the engine stopped unexpectedly (exit code -6)` and was counted as the
# planner's failure.
ENGINE_FAULT_PATTERN=${ENGINE_FAULT_PATTERN:-'\(#879\)|engine stopped unexpectedly'}
ENGINE_PROBE_TIMEOUT_S=${ENGINE_PROBE_TIMEOUT_S:-300}
ENGINE_SLEEP_S=${ENGINE_SLEEP_S:-900}
ENGINE_ABORTS_MAX=${ENGINE_ABORTS_MAX:-3}

# Pausing (factory/pause.sh, factory/resume.sh). While paused, Strata's model is unloaded through
# STRATA_UNLOAD_URL: its engine process exits and frees ~51 GB, and the next request loads it
# again (~95 s). pause.sh waits up to PAUSE_ACK_S for the loop to stop its agent before it gives up.
STRATA_UNLOAD_URL=${STRATA_UNLOAD_URL:-${STRATA_URL%/v1}/unload?wait=1}
PAUSE_ACK_S=${PAUSE_ACK_S:-120}

# Notifications: the factory's only push channel. setup-host.sh generates a random NTFY_TOPIC in
# ~/.config/factory/env (ntfy.sh topics are public to anyone who knows the name). Empty disables.
NTFY_SERVER=${NTFY_SERVER:-https://ntfy.sh}
NTFY_TOPIC=${NTFY_TOPIC:-}

# FACTORY_OFFLINE=1 runs the full loop locally: no fetch or push, merges into the local main.
FACTORY_OFFLINE=${FACTORY_OFFLINE:-0}

FACTORY_STATE=${FACTORY_STATE:-$HOME/.local/state/factory}

# Commits are authored by the factory and never signed (no human at the keyboard).
export GIT_AUTHOR_NAME=factory GIT_COMMITTER_NAME=factory
export GIT_AUTHOR_EMAIL=factory@localhost GIT_COMMITTER_EMAIL=factory@localhost
export PATH="$HOME/.local/bin:$HOME/.config/bin:$PATH"
