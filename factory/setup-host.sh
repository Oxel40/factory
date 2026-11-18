#!/usr/bin/env bash
# factory/setup-host.sh: one-time setup of the factory host. Safe to re-run.
#
# Prerequisites: this repo cloned on the host, and ~/.config/factory/env containing
#   GH_TOKEN=<token of the factory's GitHub machine account>
#   NTFY_TOPIC=<optional ntfy.sh topic>
#   GIT_AUTHOR_EMAIL=... GIT_COMMITTER_EMAIL=...   (optional: the bot's noreply address)
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

main() {
	local cmd missing=0
	for cmd in git gh jq awk curl zig pi guard bwrap setsid flock sha256sum timeout tmux; do
		command -v "$cmd" >/dev/null || { echo "missing: $cmd"; missing=1; }
	done
	[ "$missing" -eq 0 ] || exit 1

	local env_file=$HOME/.config/factory/env
	if [ ! -f "$env_file" ]; then
		mkdir -p "$(dirname "$env_file")"
		printf 'GH_TOKEN=\nNTFY_TOPIC=\n' >"$env_file"
		echo "created $env_file: fill in GH_TOKEN, then re-run"
	fi
	chmod 600 "$env_file"
	[ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is empty in $env_file"; exit 1; }

	# HTTPS with the token from the environment, never from the user's own credentials.
	g -C "$FACTORY_HOME" remote set-url origin "https://github.com/$FACTORY_REPO.git"
	g -C "$FACTORY_HOME" config credential.https://github.com.helper \
		'!f() { test "$1" = get && printf "username=x-access-token\npassword=%s\n" "$GH_TOKEN"; }; f'
	g -C "$FACTORY_HOME" config commit.gpgsign false
	g -C "$FACTORY_HOME" fetch --quiet origin main
	echo "git: ok ($(g -C "$FACTORY_HOME" remote get-url origin))"

	gh api "repos/$FACTORY_REPO" --jq '"github: ok, acting as a collaborator with " +
		(.permissions | to_entries | map(select(.value)) | map(.key) | join(","))'
	gh_ensure_labels
	echo "labels: ok"

	curl -fsS -m 10 "$STRATA_URL/models" | jq -r '"strata: ok, serving " + (.data[0].id)'
	build_analyzer && echo "analyzer: ok"
	run_fitness "$FACTORY_HOME" "$FACTORY_STATE/tmp/setup-fitness" && echo "fitness on main: all gates pass"
	notify "Factory host ready" "setup-host.sh succeeded on $(hostname)"
	echo
	echo "Start the loop:  tmux new -s factory '$FACTORY_HOME/factory/run.sh'"
}

main "$@"
exit $?
