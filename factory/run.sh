#!/usr/bin/env bash
# factory/run.sh: the factory's outer loop. Start it in tmux on the factory host:
#
#   factory/run.sh           # loop forever
#   factory/run.sh --once    # one iteration, then exit
#
# Stop gracefully with: touch ~/.local/state/factory/stop  (checked between iterations).
# Pause with factory/pause.sh and continue with factory/resume.sh: a running agent resumes its own
# session, and Strata is unloaded while paused (see "Pausing" in factory/lib.sh).
# Each iteration is a fresh factory/iterate.sh process after pulling main, so self-improvements
# merged by the retro, and our own steering changes, take effect on the next iteration.
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

main() {
	local once=0 errors=0 status
	[ "${1:-}" = --once ] && once=1
	exec 9>"$FACTORY_STATE/lock"
	flock -n 9 || die "another factory loop is running (lock: $FACTORY_STATE/lock)"
	rm -f "$FACTORY_STATE/stop"
	log "factory loop started (offline=$FACTORY_OFFLINE, repo=$FACTORY_REPO)"
	notify "Factory started" "on $(hostname)"
	while :; do
		# An iteration that dies leaves these behind; between iterations neither is true.
		rm -f "$FACTORY_STATE/paused" "$FACTORY_STATE/agent-running"
		pause_wait "between iterations" stoppable
		[ -f "$FACTORY_STATE/stop" ] && break
		if online; then
			g -C "$FACTORY_HOME" pull --rebase --quiet origin main || log "pull failed; continuing"
		fi
		status=0
		bash "$FACTORY_HOME/factory/iterate.sh" || status=$?
		case $status in
		0) errors=0 ;;
		3) errors=0 && [ "$once" -eq 0 ] && sleep_unless_stopped "$IDLE_SLEEP_S" ;;
		75) [ "$once" -eq 0 ] && sleep_unless_stopped "$RETRY_SLEEP_S" ;;
		76) [ "$once" -eq 0 ] && sleep_unless_stopped "$ENGINE_SLEEP_S" ;;
		*)
			errors=$((errors + 1))
			log "iteration failed with status $status ($errors in a row)"
			notify "Factory iteration failed" "status $status, $errors in a row" high
			[ "$errors" -lt "$ERRORS_CONSECUTIVE_MAX" ] || die "too many failed iterations"
			[ "$once" -eq 0 ] && sleep_unless_stopped "$RETRY_SLEEP_S"
			;;
		esac
		[ "$once" -eq 1 ] && break
		[ -f "$FACTORY_STATE/stop" ] && break
	done
	log "factory loop stopped"
	notify "Factory stopped" "on $(hostname)"
}

sleep_unless_stopped() {
	local waited=0
	while [ "$waited" -lt "$1" ] && [ ! -f "$FACTORY_STATE/stop" ] && ! paused; do
		sleep 5
		waited=$((waited + 5))
	done
}

main "$@"
exit $?
