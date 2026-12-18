# factory/lib.sh: shared functions for the orchestrator. Sourced; defines functions only.
# shellcheck shell=bash

FACTORY_HOME=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=factory/config.sh
. "$FACTORY_HOME/factory/config.sh"
if [ -f "$HOME/.config/factory/env" ]; then
	# shellcheck disable=SC1091
	. "$HOME/.config/factory/env"
fi
mkdir -p "$FACTORY_STATE"/{logs,worktrees,prompts,sessions,tmp,zig}

# ---------------------------------------------------------------------------------------------
# Logging, assertions, notifications.

log() {
	printf '%s [%s] %s\n' "$(date -u +%FT%TZ)" "${FACTORY_TASK:-factory}" "$*" |
		tee -a "$FACTORY_STATE/factory.log" >&2
}

die() {
	log "FATAL: $*"
	notify "Factory stopped" "$*" urgent
	exit 1
}

# assert CMD...: the orchestrator's invariants. A failed assertion is a bug, so stop loudly.
assert() { "$@" || die "assertion failed: $*"; }

# notify TITLE MESSAGE [PRIORITY] [CLICK_URL]
notify() {
	[ -n "$NTFY_TOPIC" ] || return 0
	local args=(-fsS -m 10 -H "Title: $1" -H "Priority: ${3:-default}" -H "Tags: factory")
	[ -n "${4:-}" ] && args+=(-H "Click: $4")
	curl "${args[@]}" -d "$2" "$NTFY_SERVER/$NTFY_TOPIC" >/dev/null 2>&1 || log "ntfy failed: $1"
}

online() { [ "$FACTORY_OFFLINE" != 1 ]; }

# ---------------------------------------------------------------------------------------------
# Pausing. factory/pause.sh creates $FACTORY_STATE/pause and factory/resume.sh removes it. The loop
# pauses at three points: a running agent is stopped within WATCH_INTERVAL_S and resumes its own
# session afterwards (run_agent), no agent starts, and run.sh waits between iterations. Other steps,
# such as a fitness run, finish first. While paused, Strata's model is unloaded and $FACTORY_STATE/
# paused exists. $FACTORY_STATE/agent-running exists while run_agent runs.

paused() { [ -f "$FACTORY_STATE/pause" ]; }

# strata_curl ARGS...: curl with Strata's API key from STRATA_KEY_FILE, when it has one. The header
# goes through a file descriptor, so the key is never in a process's arguments.
strata_curl() {
	local key=
	[ -r "$STRATA_KEY_FILE" ] && key=$(sed -n 's/^STRATA_API_KEY=//p' "$STRATA_KEY_FILE")
	if [ -n "$key" ]; then
		curl -H @<(printf 'Authorization: Bearer %s\n' "$key") "$@"
	else
		curl "$@"
	fi
}

# strata_unload: free the model's memory. Strata loads it again on the next request.
strata_unload() {
	strata_curl -fsS -m 300 -X POST -H 'Content-Type: application/json' -d '{}' "$STRATA_UNLOAD_URL" \
		>/dev/null 2>&1
}

# status_now TEXT: replace the "Now" line of status.md, which status_update rewrites whole.
status_now() {
	local file=$FACTORY_STATE/status.md
	[ -f "$file" ] || return 0
	awk -v now="$1" '!done && /^\*\*Now:\*\* / { print "**Now:** " now; done = 1; next } { print }' \
		"$file" >"$file.now" && mv "$file.now" "$file"
}

# pause_wait WHERE [stoppable]: while the factory is paused, unload Strata and wait for the resume.
# With "stoppable", a stop request ends the wait too. PAUSED_S is how many seconds it waited.
PAUSED_S=0
pause_wait() {
	local since=$SECONDS before='' strata='Strata is unloaded'
	PAUSED_S=0
	paused || return 0
	strata_unload || strata='Strata did not unload; it unloads itself after 600 s idle'
	[ -f "$FACTORY_STATE/status.md" ] &&
		before=$(sed -n 's/^\*\*Now:\*\* //p' "$FACTORY_STATE/status.md" | head -n 1)
	status_now "Paused since $(date -u '+%F %TZ') ($1). Resume with factory/resume.sh."
	touch "$FACTORY_STATE/paused"
	log "paused ($1); $strata"
	notify "Factory paused" "$1. $strata." low
	while paused; do
		[ "${2:-}" = stoppable ] && [ -f "$FACTORY_STATE/stop" ] && break
		sleep 5
	done
	rm -f "$FACTORY_STATE/paused"
	PAUSED_S=$((SECONDS - since))
	if paused; then
		log "stop requested while paused (${PAUSED_S}s); the pause stays requested"
		return 0
	fi
	[ -z "$before" ] || status_now "$before"
	log "resumed after ${PAUSED_S}s"
	notify "Factory resumed" "after $((PAUSED_S / 60)) min" low
}

# disk_check: stop with a clear reason before a full disk shows up as empty prompt files, failed
# pulls and an analyzer that "does not build".
#
# It runs before every agent and every fitness run. The task's own Zig cache is the first thing to
# go: an agent's builds grow it (T-068's reached 28 GB in one round, before fitness/mutate.sh kept
# its mutants' builds in a cache of its own). It is only a cache, and no build runs between these
# steps, so it is dropped and the disk measured again before the check fails.
disk_check() {
	local free_gb mount
	read -r free_gb mount < <(df -P -BG "$FACTORY_STATE" | awk 'NR == 2 { print $4 + 0, $6 }')
	[ "$free_gb" -ge "$DISK_FREE_MIN_GB" ] && return 0
	log "disk low (${free_gb} GB free on $mount); dropping the per-task Zig caches"
	rm -rf "${FACTORY_STATE:?}"/zig/local-*
	read -r free_gb mount < <(df -P -BG "$FACTORY_STATE" | awk 'NR == 2 { print $4 + 0, $6 }')
	[ "$free_gb" -ge "$DISK_FREE_MIN_GB" ] ||
		die "disk nearly full: ${free_gb} GB free on $mount, need $DISK_FREE_MIN_GB GB"
}

# scratch_clean: drop agent scratch and per-task Zig caches. Only the current iteration uses them:
# a task resumed after a crash starts again from a fresh worktree.
scratch_clean() {
	rm -rf "${FACTORY_STATE:?}"/tmp/* "${FACTORY_STATE:?}"/zig/local-*
}

# ---------------------------------------------------------------------------------------------
# Git. The main clone ($FACTORY_HOME) is only ever on main and always clean between steps.

# g ARGS...: git for the orchestrator. Agents and the tests a fitness run executes can write their
# worktree's `.git` file, and pointed at a repository of their own, its config would run their
# commands on the orchestrator's next `git add` (core.fsmonitor), `git push` (core.sshCommand) or
# commit (hooks), outside the sandbox. So every `g -C <worktree>` checks the pointer first
# (worktree_check), and no git run here uses hooks or an fsmonitor.
g() {
	if [ "${1:-}" = -C ]; then
		# `git -C ""` is the current directory: a caller with an unset worktree variable would
		# revert, stage or commit whatever checkout the orchestrator happens to run in.
		[ -n "${2:-}" ] || die "git -C with an empty directory (an unset worktree variable)"
		worktree_check "$2"
	fi
	git -c commit.gpgsign=false -c tag.gpgsign=false -c core.hooksPath=/dev/null \
		-c core.fsmonitor=false "$@"
}

# worktree_check DIR: when DIR is one of the factory's worktrees, its `.git` must be the file git
# wrote, naming DIR's own entry under the main clone's .git/worktrees/. Anything else is restored
# and reported. Reads files only: it runs inside g.
worktree_check() {
	local dir=$1 admin='' entry expected
	case $dir in "$FACTORY_STATE"/worktrees/?*) ;; *) return 0 ;; esac
	[ -e "$dir" ] || [ -L "$dir/.git" ] || return 0
	for entry in "$FACTORY_HOME"/.git/worktrees/*/gitdir; do
		[ -f "$entry" ] && [ "$(cat "$entry")" = "$dir/.git" ] || continue
		admin=${entry%/gitdir}
		break
	done
	[ -n "$admin" ] || die "no worktree entry in $FACTORY_HOME/.git/worktrees names $dir"
	expected="gitdir: $admin"
	if [ -f "$dir/.git" ] && [ ! -L "$dir/.git" ] && [ "$(cat "$dir/.git")" = "$expected" ]; then
		return 0
	fi
	log "$dir/.git was changed (not the file git wrote); restoring it"
	notify "Worktree .git changed" "$dir/.git was rewritten by an agent or a test; restored." high
	rm -rf "${dir:?}/.git"
	printf '%s\n' "$expected" >"$dir/.git"
}

# main_sync: the main clone on the latest origin/main. A crash between a change to it and its commit
# (a status line, a squash merge) leaves it dirty, and every later iteration would stop on that:
# the changes are stashed, reported, and the stale task is reset by reset_stale.
main_sync() {
	if [ -n "$(g -C "$FACTORY_HOME" status --porcelain)" ]; then
		log "the main clone is dirty; stashing it: $(g -C "$FACTORY_HOME" status --porcelain |
			head -n 5 | paste -sd ';' -)"
		g -C "$FACTORY_HOME" stash push --include-untracked --quiet \
			-m "factory: dirty main clone at $(date -u +%FT%TZ)"
		notify "Main clone was dirty" "Stashed (git stash list in $FACTORY_HOME)." high
	fi
	assert test -z "$(g -C "$FACTORY_HOME" status --porcelain)"
	online || return 0
	g -C "$FACTORY_HOME" pull --rebase --quiet origin main
}

# remote_reachable: origin answers. A network outage is not an iteration's failure: on 2026-12-04
# one failed a retro push and then every pull, and three failed iterations in four minutes stopped
# the loop for 8 days.
remote_reachable() {
	online || return 0
	timeout 60 git -C "$FACTORY_HOME" ls-remote --quiet origin main >/dev/null 2>&1
}

# push_main DIR: push DIR's HEAD to origin/main, rebasing on concurrent human pushes.
push_main() {
	local dir=$1 attempt
	online || return 0
	for attempt in 1 2 3; do
		g -C "$dir" push --quiet origin HEAD:main && return 0
		log "push to main rejected (attempt $attempt); rebasing"
		g -C "$dir" pull --rebase --quiet origin main || return 1
	done
	return 1
}

# main_commit MESSAGE PATH...: commit PATHs in the main clone and publish them.
main_commit() {
	local message=$1
	shift
	g -C "$FACTORY_HOME" add -- "$@"
	if g -C "$FACTORY_HOME" diff --cached --quiet; then return 0; fi
	g -C "$FACTORY_HOME" commit --quiet -m "$message"
	push_main "$FACTORY_HOME" || die "could not push to main: $message"
}

# worktree_create NAME BRANCH: fresh worktree on BRANCH from the latest main; prints its path.
worktree_create() {
	local path=$FACTORY_STATE/worktrees/$1 base=main
	online && base=origin/main
	worktree_remove "$path"
	online && g -C "$FACTORY_HOME" fetch --quiet origin main
	g -C "$FACTORY_HOME" worktree add --quiet -B "$2" "$path" "$base" >&2
	assert test -d "$path/.git" -o -f "$path/.git"
	printf '%s\n' "$path"
}

worktree_remove() {
	[ -e "$1" ] || return 0
	g -C "$FACTORY_HOME" worktree remove --force "$1" 2>/dev/null || rm -rf "$1"
	g -C "$FACTORY_HOME" worktree prune
}

# worktree_commit DIR MESSAGE: stage everything in DIR and commit if anything changed.
worktree_commit() {
	g -C "$1" add -A
	if g -C "$1" diff --cached --quiet; then return 0; fi
	g -C "$1" commit --quiet -m "$2"
}

# ---------------------------------------------------------------------------------------------
# Backlog. Tasks are "## T-NNN: Title" sections with a "status:" line. File order is priority.

backlog_file() { printf '%s\n' "$FACTORY_HOME/BACKLOG.md"; }

backlog_next() {
	awk '/^## T-[0-9]+/ { id = $2; sub(":", "", id) }
		/^status:[[:space:]]*todo[[:space:]]*$/ && id != "" { print id; exit }' "$(backlog_file)"
}

backlog_ids_with_status() {
	awk -v want="$1" '/^## T-[0-9]+/ { id = $2; sub(":", "", id) }
		/^status:/ && id != "" { s = $2; if (s == want) print id; id = "" }' "$(backlog_file)"
}

backlog_task() {
	awk -v want="$1" '/^## T-[0-9]+/ { id = $2; sub(":", "", id); on = (id == want) }
		/^## / && !/^## T-[0-9]+/ { on = 0 }
		on' "$(backlog_file)"
}

# backlog_title ID and backlog_status ID read the file in one awk pass each. Piping backlog_task
# into head or an early-exiting awk would risk SIGPIPE, which fails the pipe under pipefail.
backlog_title() {
	awk -v want="$1" '/^## T-[0-9]+/ { id = $2; sub(":", "", id)
		if (id == want) { sub(/^## T-[0-9]+:?[[:space:]]*/, ""); print; exit } }' "$(backlog_file)"
}

backlog_status() {
	awk -v want="$1" '/^## T-[0-9]+/ { id = $2; sub(":", "", id) }
		/^status:/ && id == want { print $2; exit }' "$(backlog_file)"
}

backlog_set_status() {
	local file tmp
	file=$(backlog_file)
	tmp=$(mktemp)
	awk -v want="$1" -v status="$2" '/^## T-[0-9]+/ { id = $2; sub(":", "", id); done = 0 }
		/^status:/ && id == want && !done { print "status: " status; done = 1; next }
		{ print }' "$file" >"$tmp"
	mv "$tmp" "$file"
	assert test "$(backlog_status "$1")" = "$2"
}

# backlog_next_id: one past the highest task number in use, e.g. T-007.
backlog_next_id() {
	awk '/^## T-[0-9]+/ { n = $2; sub(":", "", n); sub("T-", "", n); if (n + 0 > max) max = n + 0 }
		END { printf "T-%03d\n", max + 1 }' "$(backlog_file)"
}

# backlog_open_nits: the first todo task that collects evaluator nits (an `origin: nits of` line),
# or nothing.
backlog_open_nits() {
	awk '/^## T-[0-9]+/ { id = $2; sub(":", "", id); todo = 0 }
		/^status:[[:space:]]*todo[[:space:]]*$/ && id != "" { todo = 1 }
		/^origin: nits of / && todo { print id; exit }' "$(backlog_file)"
}

# backlog_add_nits ID SOURCE SECTION_FILE: insert SECTION_FILE above task ID's "### Acceptance"
# and add SOURCE to its origin line. Fails, changing nothing, when ID has no such heading.
backlog_add_nits() {
	local file tmp
	file=$(backlog_file)
	tmp=$(mktemp)
	if ! awk -v want="$1" -v source="$2" -v section="$3" '
		/^## / { on = 0 }
		/^## T-[0-9]+/ { id = $2; sub(":", "", id); on = (id == want) }
		on && /^origin: nits of / { print $0 ", " source; next }
		on && /^### Acceptance/ && !added {
			while ((getline line < section) > 0) print line
			print ""
			added = 1
		}
		{ print }
		END { exit !added }' "$file" >"$tmp"; then
		rm -f "$tmp"
		return 1
	fi
	mv "$tmp" "$file"
}

# backlog_check: prints problems (duplicate ids, missing or unknown status); empty when valid.
backlog_check() {
	awk '/^## T-[0-9]+/ { if (id != "" && !seen_status) print id ": no status line"
			id = $2; sub(":", "", id); seen_status = 0
			if (id in ids) print id ": duplicate id"; ids[id] = 1 }
		/^status:/ && id != "" && !seen_status { seen_status = 1
			if ($2 !~ /^(todo|in-progress|blocked|done)$/) print id ": unknown status " $2 }
		END { if (id != "" && !seen_status) print id ": no status line" }' "$(backlog_file)"
}

# ---------------------------------------------------------------------------------------------
# Agents. Each role runs headless pi under guard in a worktree, with a scrubbed environment, and
# must write exactly one result file. The orchestrator owns stopping it.

# run_agent ROLE WORKTREE RESULT_FILE TIMEOUT_S MODE PROMPT_FILE [COMPLETE_FN]
# MODE is "readonly" (writes only to the result directory) or "write" (writes in the worktree).
# COMPLETE_FN RESULT_FILE, when given, says whether a result the agent is still writing is whole
# yet; see agent_watch. Returns 0 when the result file was written, 1 if pi exited on its own
# without it, 2 on timeout, 3 when the session was idle for STALL_S (no tool call returned, no
# reply written). AGENT_LOG names the run's log afterwards. When AGENT_TMPDIR is set, it is the
# agent's $TMPDIR and survives the run, so a retry finds the scratch work of the attempt before
# it; the caller removes it.
#
# When AGENT_NUDGE_S is set and that many seconds in the result file does not exist, or COMPLETE_FN
# finds it unfinished and it has not changed for NUDGE_QUIET_S, the agent is stopped and its own
# session resumed (`pi --session`) with the output of `AGENT_NUDGE_FN RESULT_FILE` as the next
# user message, for the rest of TIMEOUT_S. The agent keeps its context and its scratch work; only
# the order changes. T-096 and T-097: two planners each ran 2 x 5,400 s building and testing code
# in $TMPDIR, through three compactions per attempt, and never wrote plan.md, though "write a
# complete plan by the middle of your time" was in the prompt; a prompt cannot see the clock.
# AGENT_NUDGE_FIRST_S, when set, is an earlier nudge that fires only while the result file does
# not exist; AGENT_NUDGE_S is still armed after it. AGENT_NUDGE_ELAPSED tells AGENT_NUDGE_FN how
# many seconds have gone.
#
# A pause (factory/pause.sh) stops the agent the same way, waits in pause_wait, and resumes its
# session with agent_pause_message. The paused time does not count against TIMEOUT_S or the nudges,
# and AGENT_PAUSED_S says how long it was, so callers keep it out of their own timings.
AGENT_LOG=''
AGENT_PAUSED_S=0
AGENT_NUDGE_S=''
AGENT_NUDGE_FIRST_S=''
AGENT_NUDGE_FN=''
AGENT_NUDGE_ELAPSED=0
run_agent() {
	local role=$1 worktree=$2 result=$3 timeout_s=$4 mode=$5 prompt_file=$6 complete_fn=${7:-}
	assert test -d "$worktree"
	assert test -s "$prompt_file"
	disk_check
	local model_var="MODEL_${role^^}"
	local model=${!model_var}
	local stamp
	stamp=$(date -u +%Y%m%dT%H%M%SZ)
	local log_file=$FACTORY_STATE/logs/${FACTORY_TASK:-adhoc}/$role-$stamp.log
	local sessions=$FACTORY_STATE/sessions/${FACTORY_TASK:-adhoc}
	local tmp=${AGENT_TMPDIR:-$FACTORY_STATE/tmp/$role-$stamp}
	local marker=$FACTORY_STATE/tmp/.started-$role-$stamp
	mkdir -p "$(dirname "$log_file")" "$sessions" "$tmp" "$(dirname "$result")"
	rm -f "$result"
	AGENT_LOG=$log_file

	local tools=read,write,edit,ls,grep,find,bash
	[ "$mode" = readonly ] && tools=read,write,ls,grep,find,bash

	# agent-running is set before the pause check, so factory/pause.sh either sees it and waits for
	# the loop to pause, or the loop sees the pause before it launches the agent. Either way Strata
	# is never unloaded under a request.
	touch "$FACTORY_STATE/agent-running"
	pause_wait "before the $role of ${FACTORY_TASK:-adhoc}"
	AGENT_PAUSED_S=$PAUSED_S
	log "$role: starting ($model, $mode, timeout ${timeout_s}s)"
	touch "$marker"
	local launch=("$role" "$worktree" "$mode" "$result" "$model" "$tools" "$tmp" "$sessions"
		"$log_file")
	agent_launch "${launch[@]}" "$(cat "$prompt_file")"
	local pid=$AGENT_PID started=$SECONDS
	local status=0 session first_s=${AGENT_NUDGE_FIRST_S:-0} nudge_s=${AGENT_NUDGE_S:-0} nudges=0
	local resumed=0
	while :; do
		status=0
		agent_watch "$role" "$worktree" "$result" "$((timeout_s - (SECONDS - started)))" \
			"$pid" "$sessions" "$marker" "$complete_fn" \
			"$(nudge_left "$nudge_s" "$started")" "$(nudge_left "$first_s" "$started")" ||
			status=$?
		# Paused: the agent is stopped, and resumes its own session when the pause ends, with the
		# paused time off its clock. A session that has not saved a turn yet starts over.
		if [ "$status" -eq 5 ]; then
			session=$(agent_session "$sessions" "$marker")
			pause_wait "stopped the $role of ${FACTORY_TASK:-adhoc} after $((SECONDS - started))s"
			started=$((started + PAUSED_S))
			AGENT_PAUSED_S=$((AGENT_PAUSED_S + PAUSED_S))
			if [ -n "$session" ]; then
				log "$role: resuming its session after the pause"
				agent_launch "${launch[@]}" "$(agent_pause_message "$result")" --session "$session"
			else
				log "$role: no session saved before the pause; starting it again"
				agent_launch "${launch[@]}" "$(cat "$prompt_file")"
			fi
			pid=$AGENT_PID
			continue
		fi
		# A session that ends its turn without a tool call and without its result is resumed
		# once, with its context: T-128's evaluator announced its verdict file and stopped (3 of
		# 12 runs did), and T-099's retro ended on a reply that held only reasoning. A cold retry
		# cost T-128 ~24 minutes; the T-099 retro had none and was lost. A crashed engine is the
		# caller's to wait out, not a session to resume.
		if [ "$status" -eq 1 ] && [ "$resumed" -eq 0 ] &&
			[ $((timeout_s - (SECONDS - started))) -gt "$RESUME_MIN_S" ] && ! engine_fault; then
			session=$(agent_session "$sessions" "$marker")
			if [ -n "$session" ]; then
				resumed=1
				log "$role: ended without its result after $((SECONDS - started))s; resuming its session once"
				agent_launch "${launch[@]}" "$(agent_resume_message "$result")" --session "$session"
				pid=$AGENT_PID
				continue
			fi
		fi
		# At most two nudges: the early one, then the half-time one.
		[ "$status" -eq 4 ] && [ "$nudges" -lt 2 ] || break
		nudges=$((nudges + 1))
		# The early nudge fires first when both are due; once it has, only the later one is left.
		if [ "$first_s" -gt 0 ] && [ $((SECONDS - started)) -lt "$nudge_s" ]; then
			first_s=0
		else
			first_s=0 nudge_s=0
		fi
		session=$(agent_session "$sessions" "$marker")
		AGENT_NUDGE_ELAPSED=$((SECONDS - started))
		log "$role: no result after ${AGENT_NUDGE_ELAPSED}s; resuming its session with the nudge"
		agent_launch "${launch[@]}" "$("$AGENT_NUDGE_FN" "$result")" --session "$session"
		pid=$AGENT_PID
	done
	[ "$status" -ne 4 ] || status=0
	# Compactions are context running out: a role that ends without its artifact after two of them
	# needs a smaller task or a split, not more time (T-108's planner compacted twice and left five
	# appendices unwritten). COMPACTIONS_<ROLE> sums them over the attempt for factory/metrics.jsonl.
	local compactions counter="COMPACTIONS_${role^^}"
	compactions=$(session_compactions "$sessions" "$marker")
	printf -v "$counter" '%s' "$((${!counter:-0} + compactions))"
	[ "$compactions" -eq 0 ] || log "$role: its session compacted $compactions time(s)"
	rm -f "$marker" "$FACTORY_STATE/agent-running"
	[ -n "${AGENT_TMPDIR:-}" ] || rm -rf "$tmp"
	# An engine crash and a reply without a tool call both end pi on its own: its last line says which.
	[ "$status" -eq 1 ] && log "$role: exited on its own without its result: $(agent_last_line)"
	log "$role: finished with status $status (log: $log_file)"
	return $status
}

# agent_resume_message RESULT: the user message that resumes a session which ended its turn
# without writing RESULT.
agent_resume_message() {
	printf 'Your turn ended, but %s does not exist. Nothing reads your replies: only that file ' "$1"
	printf 'counts. Continue from where you stopped, write the file with your write tool, then stop.\n'
}

# agent_pause_message RESULT: the user message that resumes a session the pause stopped.
agent_pause_message() {
	printf 'The factory was paused, which stopped your session. A command that was running then '
	printf 'was killed: if its output is missing above, run it again. Nothing else changed. '
	printf 'Continue from where you stopped; your result is still %s.\n' "$1"
}

# agent_session SESSIONS MARKER: the newest pi session written since MARKER was touched, or nothing.
agent_session() {
	find "$1" -maxdepth 1 -name '*.jsonl' -newer "$2" -printf '%T@ %p\n' | sort -n | tail -n 1 |
		cut -d' ' -f2-
}

# agent_launch ROLE WORKTREE MODE RESULT MODEL TOOLS TMP SESSIONS LOG PROMPT [PI_ARG...]: start
# pi in the background, in its memory-capped scope, appending to LOG. AGENT_PID is its process
# group leader.
AGENT_PID=''
agent_launch() {
	local role=$1 worktree=$2 mode=$3 result=$4 model=$5 tools=$6 tmp=$7 sessions=$8 log_file=$9
	local prompt=${10}
	shift 10
	# The builder's build phase is the implementer's work, and the implementer's guidance holds
	# what the rounds learned about it. Only that section: the implementer's contract ("add
	# nothing the plan does not ask for", no plan.md among its paths) is not the builder's.
	local extra=()
	[ "$role" = builder ] && extra=(--append-system-prompt "$(guidance_file implementer)")
	local guard_args=(--allow "$(dirname "$result")" --allow "$sessions"
		--allow "$FACTORY_STATE/zig" --allow "$FACTORY_STATE/analyzer")
	[ "$mode" = readonly ] && guard_args=(--readonly "${guard_args[@]}")
	local hide
	mapfile -t hide < <(hidden_args)
	# systemd-run --scope execs its command in place, so $! stays pi's process group leader. Fd 9 is
	# run.sh's lock: an agent's leftover process must not hold it after the loop stops.
	(cd "$worktree" && exec systemd-run --user --scope --quiet --collect \
		-p MemoryMax="$AGENT_MEMORY_MAX" -p MemorySwapMax="$AGENT_SWAP_MAX" \
		-p OOMPolicy=continue \
		setsid env -i HOME="$HOME" PATH="$PATH" TERM=dumb LANG=C.UTF-8 \
		TMPDIR="$tmp" PI_SUBAGENT=1 FACTORY_STATE="$FACTORY_STATE" \
		ZIG_GLOBAL_CACHE_DIR="$FACTORY_STATE/zig/global" \
		ZIG_LOCAL_CACHE_DIR="$FACTORY_STATE/zig/local-${FACTORY_TASK:-adhoc}" \
		bwrap "${hide[@]}" -- guard "${guard_args[@]}" pi -p --session-dir "$sessions" "$@" \
		--provider "${model%%/*}" --model "${model#*/}" --tools "$tools" \
		--append-system-prompt "$FACTORY_HOME/factory/agents/$role.md" \
		"${extra[@]+"${extra[@]}"}" \
		--append-system-prompt "$FACTORY_HOME/factory/lessons.md" \
		"$prompt") >>"$log_file" 2>&1 9>&- &
	AGENT_PID=$!
}

# hidden_args: the bubblewrap arguments, one per line, that run a command with the host's
# credentials unreadable. guard confines writes only, and agents have the network: a readable
# deploy key would let one push to main past every gate, and ~/.ssh, ~/.config/gh and the like
# hold the user's own keys. Each existing AGENT_HIDDEN_PATHS entry is covered by an empty tmpfs (a
# file by /dev/null); guard's own bubblewrap runs inside this one and sees the same.
hidden_args() {
	local path
	printf '%s\n' --dev-bind / / --die-with-parent
	for path in $AGENT_HIDDEN_PATHS; do
		if [ -d "$path" ]; then
			printf '%s\n' --tmpfs "$path"
		elif [ -e "$path" ]; then
			printf '%s\n' --ro-bind /dev/null "$path"
		fi
	done
}

# hidden_check: the deploy key is unreadable where agents and tests run, or the factory stops.
hidden_check() {
	local hide
	mapfile -t hide < <(hidden_args)
	bwrap "${hide[@]}" -- guard sh -c '! test -s "$1"' sh "$FACTORY_DEPLOY_KEY" ||
		die "the sandbox can read the deploy key ($FACTORY_DEPLOY_KEY): check AGENT_HIDDEN_PATHS"
}

# guidance_file ROLE: factory/agents/ROLE.md without its Contract section, for a role that works
# by another role's guidance (the builder by the implementer's) and must not get its contract.
guidance_file() {
	local out=$FACTORY_STATE/prompts/$1-guidance.md
	sed '/<!-- contract:begin -->/,/<!-- contract:end -->/d' \
		"$FACTORY_HOME/factory/agents/$1.md" >"$out"
	printf '%s\n' "$out"
}

# agent_last_line: the last non-blank line of the last agent's log, for journals and retry prompts.
agent_last_line() {
	[ -n "$AGENT_LOG" ] && [ -f "$AGENT_LOG" ] || return 0
	grep -v '^[[:space:]]*$' "$AGENT_LOG" | tail -n 1 | cut -c1-200
}

# engine_fault: whether the last agent ended because Strata failed, not the agent: its last line
# is Strata's own engine error, or Strata cannot answer a one-line request.
engine_fault() {
	agent_last_line | grep -q -E "$ENGINE_FAULT_PATTERN" && return 0
	! engine_probe
}

# engine_probe: Strata answers a one-line request with some text. It may load the model first.
engine_probe() {
	strata_curl -fsS -m "$ENGINE_PROBE_TIMEOUT_S" "$STRATA_URL/chat/completions" \
		-H 'Content-Type: application/json' \
		-d '{"model":"strata","max_tokens":256,"messages":[{"role":"user","content":"Reply with OK."}]}' |
		jq -e '.choices[0].message | ((.content // "") + (.reasoning_content // "")) | length > 0' \
			>/dev/null 2>&1
}

# agent_watch ROLE WORKTREE RESULT TIMEOUT_S PID SESSIONS MARKER [COMPLETE_FN [NUDGE_S [FIRST_S]]]:
# the watchdog behind run_agent. With NUDGE_S above 0 it returns 4 when NUDGE_S have passed, the
# session has started, and the result does not exist yet, or is unfinished and has not changed for
# NUDGE_QUIET_S (a planner appending an appendix is left alone): run_agent resumes the session.
# With FIRST_S above 0 it also returns 4 when FIRST_S have passed and the result does not exist.
#
# Progress is the session growing: pi appends to its session file under SESSIONS each time a
# reply ends or a tool call returns. A role is stopped when it has been idle for STALL_S (one
# command that never returns, a reply that never ends), not when the files it writes stand still:
# T-050's planner was fixing linker errors for its Appendix D, a tool call every few seconds, when
# the 600 s grace on an unchanged plan.md stopped it; T-054's and T-049's implementers were stopped
# by an unchanged diff while they verified finished code. The longest single reply seen is ~7 min.
#
# A result that is whole is the role's signal that it is done: it is stopped DONE_GRACE_S after the
# last change to it. The grace restarts whenever the result changes, so a role may write a complete
# draft early and keep improving it. A result that COMPLETE_FN finds unfinished arms no grace: a
# planner writes its plan in parts, and each part takes minutes to generate.
#
# It returns 5 when the factory is paused and the result is not whole: run_agent waits out the
# pause and resumes the session. A whole result is left to its grace, so the role ends as done.
agent_watch() {
	local role=$1 worktree=$2 result=$3 timeout_s=$4 pid=$5 sessions=$6 marker=$7
	local complete_fn=${8:-} nudge_s=${9:-0} first_s=${10:-0}
	local started=$SECONDS written_at=0 active_at=$SECONDS status=1 whole=false
	local result_hash='' result_hash_now session_size=0 session_size_now
	while kill -0 "$pid" 2>/dev/null; do
		sleep "$WATCH_INTERVAL_S"
		session_size_now=$(session_bytes "$sessions" "$marker")
		if [ "$session_size_now" != "$session_size" ]; then
			session_size=$session_size_now
			active_at=$SECONDS
		fi
		if [ -s "$result" ]; then
			result_hash_now=$(sha256sum <"$result" | cut -c1-16)
			if [ "$result_hash_now" != "$result_hash" ]; then
				result_hash=$result_hash_now
				written_at=$SECONDS
				active_at=$SECONDS
				whole=true
				if [ -n "$complete_fn" ] && ! "$complete_fn" "$result"; then
					whole=false
				fi
			elif [ "$whole" = true ] && [ $((SECONDS - written_at)) -ge "$DONE_GRACE_S" ]; then
				log "$role: result unchanged for ${DONE_GRACE_S}s; stopping it"
				status=0
				break
			fi
		fi
		if paused && [ "$whole" = false ]; then
			log "$role: the factory is paused; stopping it"
			status=5
			break
		fi
		if [ "$first_s" -gt 0 ] && [ "$session_size" -gt 0 ] && [ ! -e "$result" ] &&
			[ $((SECONDS - started)) -ge "$first_s" ]; then
			status=4
			break
		fi
		if [ "$nudge_s" -gt 0 ] && [ "$session_size" -gt 0 ] &&
			[ $((SECONDS - started)) -ge "$nudge_s" ] &&
			{ [ ! -e "$result" ] || { [ -s "$result" ] && [ "$whole" = false ] &&
				[ $((SECONDS - written_at)) -ge "$NUDGE_QUIET_S" ]; }; }; then
			status=4
			break
		fi
		if [ $((SECONDS - started)) -ge "$timeout_s" ]; then
			log "$role: timeout after ${timeout_s}s"
			status=2
			break
		fi
		if [ $((SECONDS - active_at)) -ge "$STALL_S" ]; then
			log "$role: session idle for ${STALL_S}s; stopping it"
			status=3
			break
		fi
	done
	kill_group "$pid"
	# A nudge is returned even when the result exists: an unfinished plan is resumed, not taken as
	# final. Before this, T-113's attempt 2 was stopped at exactly PLAN_NUDGE_S (2,703 s) and its
	# half-written plan went on as the attempt's result.
	[ "$status" -ne 4 ] || return 4
	[ "$status" -ne 5 ] || return 5
	if [ -s "$result" ]; then return 0; fi
	return $status
}

# nudge_left AT STARTED: seconds until the nudge due AT seconds after STARTED, at least 1; 0 when
# AT is 0 (no nudge).
nudge_left() {
	local at=$1 started=$2 left
	[ "$at" -gt 0 ] || { printf '0'; return 0; }
	left=$((at - (SECONDS - started)))
	[ "$left" -ge 1 ] || left=1
	printf '%s' "$left"
}

# session_bytes SESSIONS MARKER: the size of the pi sessions written since MARKER was touched.
# Earlier roles' sessions in the same directory are older than MARKER and count for nothing.
session_bytes() {
	find "$1" -maxdepth 1 -name '*.jsonl' -newer "$2" -printf '%s\n' 2>/dev/null |
		awk '{ total += $1 } END { print total + 0 }'
}

# session_compactions SESSIONS MARKER: how many times the pi sessions written since MARKER was
# touched compacted their context.
session_compactions() {
	find "$1" -maxdepth 1 -name '*.jsonl' -newer "$2" -print0 |
		xargs -0 -r grep -h -c '"type":"compaction"' | awk '{ total += $1 } END { print total + 0 }'
}

# kill_group PID: stop pi and everything it spawned (it runs as its own session leader).
kill_group() {
	kill -TERM -- "-$1" 2>/dev/null || true
	local waited=0
	while kill -0 "$1" 2>/dev/null && [ "$waited" -lt 10 ]; do
		sleep 1
		waited=$((waited + 1))
	done
	kill -KILL -- "-$1" 2>/dev/null || true
	wait "$1" 2>/dev/null || true
}

# ---------------------------------------------------------------------------------------------
# Enforcement: what each role may change. Checked after every agent step; violations are
# reverted and reported, never trusted.

# role_allows ROLE PATH RESULT: may ROLE change PATH? RESULT is the role's own result file.
role_allows() {
	local role=$1 path=$2 result=$3
	[ "$path" = "$result" ] && return 0
	case "$role:$path" in
	implementer:src/* | implementer:tests/* | implementer:bench/*) return 0 ;;
	implementer:build.zig | implementer:build.zig.zon) return 0 ;;
	builder:src/* | builder:tests/* | builder:bench/* | builder:build.zig) return 0 ;;
	builder:build.zig.zon | builder:factory/runs/*/*/plan.md) return 0 ;;
	retro:factory/lessons.md | retro:fitness/manifest.json) return 0 ;;
	retro:factory/agents/*.md) return 0 ;;
	*) return 1 ;;
	esac
}

# enforce_paths ROLE WORKTREE RESULT: revert disallowed changes; print them, one per line.
#
# Paths come NUL-separated and without rename detection: with it, a file moved from a protected
# path into src/ is listed only under its new name, and the deletion at the old one was kept. Git
# quotes an unusual name in a plain list, and the quoted name matched nothing to revert. The
# pathspecs are literal, so a file named `*` reverts only itself.
enforce_paths() {
	local role=$1 worktree=$2 result=$3 path
	g -C "$worktree" add -A
	while IFS= read -r -d '' path; do
		role_allows "$role" "$path" "$result" && continue
		printf '%s\n' "$path"
		g -C "$worktree" --literal-pathspecs reset --quiet HEAD -- "$path"
		if g -C "$worktree" cat-file -e "HEAD:$path" 2>/dev/null; then
			g -C "$worktree" --literal-pathspecs checkout --quiet HEAD -- "$path"
		else
			rm -rf "${worktree:?}/$path"
		fi
	done < <(g -C "$worktree" diff --cached --no-renames --name-only -z HEAD)
	assert test -z "$(paths_disallowed "$role" "$worktree" "$result")"
}

# paths_disallowed ROLE WORKTREE RESULT: the staged paths ROLE may not change, one per line; empty
# once enforce_paths has reverted them.
paths_disallowed() {
	local role=$1 worktree=$2 result=$3 path
	g -C "$worktree" add -A
	while IFS= read -r -d '' path; do
		role_allows "$role" "$path" "$result" || printf '%s\n' "$path"
	done < <(g -C "$worktree" diff --cached --no-renames --name-only -z HEAD)
}

# contract_of FILE: the orchestrator-owned section of an agent prompt.
contract_of() { sed -n '/<!-- contract:begin -->/,/<!-- contract:end -->/p' "$1"; }

# enforce_contracts WORKTREE: restore any agent prompt whose contract section changed, or that was
# deleted. The prompts are the ones HEAD holds: a loop over the files on disk never saw a deleted
# one, and the next agent of that role would have run without its contract.
enforce_contracts() {
	local worktree=$1 rel
	while IFS= read -r -d '' rel; do
		case $rel in *.md) ;; *) continue ;; esac
		if [ ! -f "$worktree/$rel" ] || ! diff -q <(contract_of "$worktree/$rel") \
			<(g -C "$worktree" show "HEAD:$rel" | contract_of /dev/stdin) >/dev/null; then
			printf '%s (contract section changed)\n' "$rel"
			g -C "$worktree" --literal-pathspecs checkout --quiet HEAD -- "$rel"
		fi
	done < <(g -C "$worktree" ls-tree -z --name-only HEAD factory/agents/)
}

# ---------------------------------------------------------------------------------------------
# Fitness.

# The analyzer that grades a round. Agents build their own copy into $FACTORY_STATE/analyzer, which
# they may write, so a binary or cache planted there could report what it likes; the gate's copy is
# built here, outside every sandbox, into a directory no agent or test can write.
GATE_ANALYZER_DIR=$FACTORY_STATE/gate/analyzer

# build_analyzer: build the gate's analyzer from this checkout and run its own tests.
build_analyzer() {
	local prefix=$GATE_ANALYZER_DIR
	mkdir -p "$prefix"
	(cd "$FACTORY_HOME/fitness/analyzer" && export ZIG_LOCAL_CACHE_DIR=$prefix/cache &&
		zig build --prefix "$prefix" >&2 && zig build test >&2)
}

# run_fitness WORKTREE OUT_PREFIX [MUTATION_BASE]: sandboxed, because it runs agent-written code
# (tests), with the credentials hidden as for agents. With MUTATION_BASE, the src/ lines changed
# since that revision are mutation-tested. FITNESS_STRICT: a gate with no value fails here, where a
# missing measurement is the host's fault or the change's, never a pass.
run_fitness() {
	local worktree=$1 out=$2 mutation_base=${3:-} hide
	disk_check # Its mutation pass builds once per mutant: a full disk fails it as "no result".
	# Rebuilt here too: a pull in the middle of the iteration (the merge's main_sync) can bring a
	# new analyzer with the fitness/run.sh that reads it.
	build_analyzer || die "the fitness analyzer does not build or fails its tests"
	mkdir -p "$(dirname "$out")"
	mapfile -t hide < <(hidden_args)
	(cd "$worktree" && env -i HOME="$HOME" PATH="$PATH" LANG=C.UTF-8 TMPDIR="$FACTORY_STATE/tmp" \
		FACTORY_STATE="$FACTORY_STATE" ZIG_GLOBAL_CACHE_DIR="$FACTORY_STATE/zig/global" \
		FITNESS_MUTATION_BASE="$mutation_base" FITNESS_STRICT=1 \
		FITNESS_ANALYZER="$GATE_ANALYZER_DIR/bin/analyzer" \
		bwrap "${hide[@]}" -- guard --allow "$FACTORY_STATE/zig" --allow "$FACTORY_STATE/analyzer" \
		--allow "$FACTORY_STATE/tmp" "$FACTORY_HOME/fitness/run.sh" . "$out") >/dev/null 9>&-
}
