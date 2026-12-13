#!/usr/bin/env bash
# factory/resume.sh: end a pause that factory/pause.sh started. The loop continues within 5 s: a
# paused agent resumes its own session, and Strata loads the model on the first request (~95 s).
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

main() {
	if [ ! -f "$FACTORY_STATE/pause" ]; then
		echo "The factory is not paused."
		return 0
	fi
	rm -f "$FACTORY_STATE/pause"
	log "resume requested"
	echo "Resumed. Strata loads the model on the first request (~95 s)."
}

main "$@"
exit $?
