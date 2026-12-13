#!/usr/bin/env bash
# factory/pause.sh: pause the factory loop and free Strata's memory. factory/resume.sh continues.
#
# A running agent is stopped within WATCH_INTERVAL_S, and when the pause ends it resumes its own pi
# session with the paused time off its clock. A step that is not an agent, such as a fitness run,
# finishes first. Strata's model is unloaded as soon as no agent is using it. The pause outlives
# a restart of the loop: it holds until factory/resume.sh.
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

main() {
	local waited=0
	touch "$FACTORY_STATE/pause"
	log "pause requested"
	if ! loop_running; then
		echo "No factory loop is running; it pauses when it starts. $(unload_words)"
		return 0
	fi
	while [ ! -f "$FACTORY_STATE/paused" ] && [ -f "$FACTORY_STATE/agent-running" ] &&
		[ "$waited" -lt "$PAUSE_ACK_S" ]; do
		sleep 2
		waited=$((waited + 2))
	done
	if [ -f "$FACTORY_STATE/paused" ]; then
		grep 'paused (' "$FACTORY_STATE/factory.log" | tail -n 1
		echo "Resume with factory/resume.sh."
	elif [ -f "$FACTORY_STATE/agent-running" ]; then
		echo "The loop has not stopped its agent after ${PAUSE_ACK_S}s; see $FACTORY_STATE/factory.log." >&2
		return 1
	else
		echo "The loop pauses when its current step ends (status.md says when). $(unload_words)"
	fi
}

# unload_words: unload Strata's model, and say whether it worked.
unload_words() {
	if strata_unload; then echo "Strata is unloaded."
	else echo "Strata did not unload (is it running at $STRATA_UNLOAD_URL?)."; fi
}

# loop_running: whether factory/run.sh holds its lock.
loop_running() { ! flock -n "$FACTORY_STATE/lock" true; }

main "$@"
exit $?
