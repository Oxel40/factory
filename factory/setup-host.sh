#!/usr/bin/env bash
# factory/setup-host.sh: one-time setup of the factory host. Safe to re-run.
#
# Git access is a deploy key with write access to this one repository. On first run this script
# creates the key and prints the public half; add it on your laptop with
#
#   gh repo deploy-key add <key.pub> --repo Oxel40/factory --allow-write --title factory-host
#
# then re-run. It also generates a random ntfy topic (in ~/.config/factory/env) and prints the
# URL to subscribe to.
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

check_commands() {
	local cmd missing=0
	for cmd in git ssh ssh-keygen jq awk curl zig pi guard bwrap setsid systemd-run flock sha256sum timeout \
		tmux; do
		command -v "$cmd" >/dev/null || { echo "missing: $cmd"; missing=1; }
	done
	[ "$missing" -eq 0 ] || exit 1
}

ensure_key() {
	[ -f "$FACTORY_DEPLOY_KEY" ] && return 0
	mkdir -p "$(dirname "$FACTORY_DEPLOY_KEY")"
	ssh-keygen -q -t ed25519 -N '' -C "factory@$(hostname)" -f "$FACTORY_DEPLOY_KEY"
	echo "created deploy key $FACTORY_DEPLOY_KEY. Add it as a deploy key with write access:"
	echo
	cat "$FACTORY_DEPLOY_KEY.pub"
	echo
	echo "  gh repo deploy-key add key.pub --repo $FACTORY_REPO --allow-write --title factory-host"
	exit 1
}

# Only the deploy key, never the user's agent or default keys, whatever ~/.ssh/config says.
ssh_command() {
	printf 'ssh -i %s -o IdentitiesOnly=yes -o IdentityAgent=none -F /dev/null ' \
		"$FACTORY_DEPLOY_KEY"
	printf -- '-o StrictHostKeyChecking=accept-new\n'
}

configure_git() {
	g -C "$FACTORY_HOME" remote set-url origin "git@github.com:$FACTORY_REPO.git"
	g -C "$FACTORY_HOME" config core.sshCommand "$(ssh_command)"
	g -C "$FACTORY_HOME" config commit.gpgsign false
	g -C "$FACTORY_HOME" config --unset-all credential.helper 2>/dev/null || true
	g -C "$FACTORY_HOME" fetch --quiet origin main
	# Prove write access with a throwaway ref, so a read-only key fails here and not mid-task.
	local probe=refs/heads/factory/setup-probe
	g -C "$FACTORY_HOME" push --quiet origin "HEAD:$probe" 2>/dev/null ||
		{ echo "git: the deploy key cannot push; was it added with --allow-write?"; exit 1; }
	g -C "$FACTORY_HOME" push --quiet origin --delete "$probe" 2>/dev/null
	echo "git: deploy key can fetch and push"
}

ensure_ntfy() {
	local env_file=$HOME/.config/factory/env
	if [ -z "$NTFY_TOPIC" ]; then
		NTFY_TOPIC=factory-$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')
		printf 'NTFY_TOPIC=%s\n' "$NTFY_TOPIC" >>"$env_file"
	fi
	echo "ntfy: subscribe to $NTFY_SERVER/$NTFY_TOPIC (ntfy app: add topic $NTFY_TOPIC)"
}

main() {
	check_commands
	local env_file=$HOME/.config/factory/env
	mkdir -p "$(dirname "$env_file")"
	[ -f "$env_file" ] || printf '# Factory host settings, sourced by factory/lib.sh.\n' >"$env_file"
	chmod 600 "$env_file"

	ensure_key
	configure_git
	ensure_ntfy
	strata_curl -fsS -m 10 "$STRATA_URL/models" | jq -r '"strata: ok, serving " + (.data[0].id)'
	build_analyzer && echo "analyzer: ok"
	run_fitness "$FACTORY_HOME" "$FACTORY_STATE/tmp/setup-fitness" &&
		echo "fitness on main: all gates pass"
	notify "Factory host ready" "setup-host.sh succeeded on $(hostname)"
	echo
	echo "Start the loop:  tmux new -s factory '$FACTORY_HOME/factory/run.sh'"
}

main "$@"
exit $?
