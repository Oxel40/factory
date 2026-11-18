#!/usr/bin/env bash
# factory/setup-host.sh: one-time setup of the factory host. Safe to re-run.
#
# Prerequisite: the factory's GitHub machine account is logged in with gh under its own config
# directory (open the printed URL in a browser where you are logged in as the machine account):
#
#   GH_CONFIG_DIR=~/.config/factory/gh gh auth login -h github.com -p https --web
#
# Optional settings go in ~/.config/factory/env (sourced by factory/lib.sh), e.g. NTFY_TOPIC=.
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

check_commands() {
	local cmd missing=0
	for cmd in git gh jq awk curl zig pi guard bwrap setsid flock sha256sum timeout tmux; do
		command -v "$cmd" >/dev/null || { echo "missing: $cmd"; missing=1; }
	done
	[ "$missing" -eq 0 ] || exit 1
}

# Prints the machine account's login; refuses the owner's own account.
check_identity() {
	if [ -z "$GH_TOKEN" ]; then
		echo "no GitHub login for the factory. Run, as the machine account:" >&2
		echo "  GH_CONFIG_DIR=$GH_CONFIG_DIR gh auth login -h github.com -p https --web" >&2
		exit 1
	fi
	local login
	login=$(gh api user --jq .login)
	if [ "$login" = "$FACTORY_OWNER" ]; then
		echo "the factory is logged in as $FACTORY_OWNER, the owner. It needs its own account:" >&2
		echo "GitHub never notifies you of your own activity, and its comments would read as yours." >&2
		exit 1
	fi
	printf '%s\n' "$login"
}

accept_invitation() {
	local id
	id=$(gh api user/repository_invitations \
		--jq ".[] | select(.repository.full_name == \"$FACTORY_REPO\") | .id" | head -n 1)
	[ -n "$id" ] || return 0
	gh api -X PATCH "user/repository_invitations/$id" >/dev/null
	echo "accepted the invitation to $FACTORY_REPO"
}

# Commits are attributed to the machine account through its noreply address.
write_identity() {
	local login=$1 env_file=$HOME/.config/factory/env id
	grep -q '^GIT_AUTHOR_EMAIL=' "$env_file" && return 0
	id=$(gh api user --jq .id)
	{
		printf 'GIT_AUTHOR_NAME=%s\nGIT_COMMITTER_NAME=%s\n' "$login" "$login"
		printf 'GIT_AUTHOR_EMAIL=%s+%s@users.noreply.github.com\n' "$id" "$login"
		printf 'GIT_COMMITTER_EMAIL=%s+%s@users.noreply.github.com\n' "$id" "$login"
	} >>"$env_file"
	echo "commit identity: $login"
}

main() {
	check_commands
	local env_file=$HOME/.config/factory/env login
	mkdir -p "$(dirname "$env_file")"
	[ -f "$env_file" ] || printf '# Factory settings. NTFY_TOPIC enables push notifications.\nNTFY_TOPIC=\n' >"$env_file"
	chmod 600 "$env_file"

	login=$(check_identity)
	echo "github: logged in as $login"
	accept_invitation
	write_identity "$login"
	gh api "repos/$FACTORY_REPO" --jq '"github: access to \(.full_name): " +
		(.permissions | to_entries | map(select(.value)) | map(.key) | join(","))'

	# HTTPS with the factory's token from the environment, never the user's own credentials.
	g -C "$FACTORY_HOME" remote set-url origin "https://github.com/$FACTORY_REPO.git"
	g -C "$FACTORY_HOME" config credential.https://github.com.helper \
		'!f() { test "$1" = get && printf "username=x-access-token\npassword=%s\n" "$GH_TOKEN"; }; f'
	g -C "$FACTORY_HOME" config commit.gpgsign false
	g -C "$FACTORY_HOME" fetch --quiet origin main
	echo "git: ok"

	gh_ensure_labels
	echo "labels: ok"
	curl -fsS -m 10 "$STRATA_URL/models" | jq -r '"strata: ok, serving " + (.data[0].id)'
	build_analyzer && echo "analyzer: ok"
	run_fitness "$FACTORY_HOME" "$FACTORY_STATE/tmp/setup-fitness" &&
		echo "fitness on main: all gates pass"
	notify "Factory host ready" "setup-host.sh succeeded on $(hostname)"
	echo
	echo "Start the loop:  tmux new -s factory '$FACTORY_HOME/factory/run.sh'"
}

main "$@"
exit $?
