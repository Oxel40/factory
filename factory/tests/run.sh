#!/usr/bin/env bash
# factory/tests/run.sh: unit tests for the orchestrator's functions, on throwaway repositories.
#
#   factory/tests/run.sh            # every test
#   factory/tests/run.sh NAME...    # the tests whose function names contain NAME
#
# Each test runs in a subshell with lib.sh and iterate.sh sourced (FACTORY_SOURCE_ONLY=1), a
# scratch FACTORY_STATE and FACTORY_HOME, no ntfy topic, offline. Nothing touches the live loop,
# Strata or GitHub. A test is a function named test_*; it fails on the first failed command.
# Run it before pushing any change to factory/*.sh (CLAUDE.md).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/factory-tests.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

# fixture NAME: a main clone with an origin, a worktree under FACTORY_STATE, and the orchestrator
# sourced against them. Sets FIX_HOME (the main clone) and FIX_WT (the worktree).
fixture() {
	local name=$1
	export FACTORY_STATE=$scratch/$name/state FACTORY_OFFLINE=1 NTFY_TOPIC=
	export HOME_REAL=$HOME
	FIX_HOME=$scratch/$name/home
	mkdir -p "$FIX_HOME" "$FACTORY_STATE"
	git -C "$FIX_HOME" init -q -b main
	cp -R "$repo/factory" "$FIX_HOME/"
	mkdir -p "$FIX_HOME/src" "$FIX_HOME/fitness"
	printf 'const x = 1;\n' >"$FIX_HOME/src/a.zig"
	printf '{"functions": []}\n' >"$FIX_HOME/fitness/manifest.json"
	git -C "$FIX_HOME" add -A
	git -C "$FIX_HOME" -c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -q -m init
	# shellcheck disable=SC1091
	FACTORY_SOURCE_ONLY=1 . "$FIX_HOME/factory/iterate.sh"
	NTFY_TOPIC=
	FIX_WT=$(worktree_create "T-001" "factory/T-001-test" 2>/dev/null)
	[ -n "$FIX_WT" ] && [ -f "$FIX_WT/.git" ] || { echo "fixture: no worktree" >&2; exit 1; }
	cd "$scratch/$name"
}

test_enforce_paths_reverts_a_move_out_of_a_protected_path() {
	fixture move
	git -C "$FIX_WT" mv fitness/manifest.json src/manifest.json
	local reverted
	reverted=$(enforce_paths implementer "$FIX_WT" factory/runs/x/implementer.md)
	[ "$reverted" = fitness/manifest.json ]
	[ -f "$FIX_WT/fitness/manifest.json" ]
}

test_enforce_paths_reverts_an_unusual_name() {
	fixture quoted
	printf 'x\n' >"$FIX_WT/factory/ünïcode \"q\".md"
	printf 'y\n' >"$FIX_WT/factory/*"
	enforce_paths implementer "$FIX_WT" factory/runs/x/implementer.md >/dev/null
	[ ! -e "$FIX_WT/factory/ünïcode \"q\".md" ]
	[ ! -e "$FIX_WT/factory/*" ]
	[ -f "$FIX_WT/factory/lib.sh" ] # a literal `*` reverted only itself
	[ -z "$(git -C "$FIX_WT" status --porcelain -- factory)" ]
}

test_enforce_paths_keeps_allowed_changes() {
	fixture allowed
	printf 'const y = 2;\n' >"$FIX_WT/src/b.zig"
	local reverted
	reverted=$(enforce_paths implementer "$FIX_WT" factory/runs/x/implementer.md)
	[ -z "$reverted" ]
	[ -f "$FIX_WT/src/b.zig" ]
}

test_enforce_contracts_restores_a_deleted_prompt() {
	fixture contracts
	rm "$FIX_WT/factory/agents/evaluator.md"
	git -C "$FIX_WT" add -A
	local restored
	restored=$(enforce_contracts "$FIX_WT")
	[ "$restored" = "factory/agents/evaluator.md (contract section changed)" ]
	[ -f "$FIX_WT/factory/agents/evaluator.md" ]
}

test_enforce_contracts_restores_an_edited_contract() {
	fixture contract-edit
	sed -i 's/^You run after every task attempt/You may skip some task attempts/' \
		"$FIX_WT/factory/agents/retro.md"
	local restored
	restored=$(enforce_contracts "$FIX_WT")
	[ "$restored" = "factory/agents/retro.md (contract section changed)" ]
	grep -q '^You run after every task attempt' "$FIX_WT/factory/agents/retro.md"
}

test_worktree_check_restores_a_redirected_git_file() {
	fixture gitdir
	local evil=$scratch/gitdir/evil expected
	expected=$(cat "$FIX_WT/.git")
	git init -q "$evil"
	git -C "$evil" config core.fsmonitor "touch $scratch/gitdir/pwned; false"
	printf 'gitdir: %s/.git\n' "$evil" >"$FIX_WT/.git"
	g -C "$FIX_WT" add -A 2>/dev/null
	[ ! -e "$scratch/gitdir/pwned" ]
	[ "$(cat "$FIX_WT/.git")" = "$expected" ]
}

test_worktree_check_restores_a_git_directory() {
	fixture gitdir-dir
	local expected
	expected=$(cat "$FIX_WT/.git")
	rm "$FIX_WT/.git"
	git init -q "$FIX_WT"
	g -C "$FIX_WT" status --porcelain >/dev/null 2>&1
	[ -f "$FIX_WT/.git" ]
	[ "$(cat "$FIX_WT/.git")" = "$expected" ]
}

test_g_runs_no_hooks() {
	fixture hooks
	printf '#!/bin/sh\ntouch %s/hooks/ran\n' "$scratch" >"$FIX_HOME/.git/hooks/pre-commit"
	chmod +x "$FIX_HOME/.git/hooks/pre-commit"
	printf 'z\n' >"$FIX_HOME/src/c.zig"
	g -C "$FIX_HOME" add -A
	g -C "$FIX_HOME" -c user.name=t -c user.email=t@t commit -q -m c
	[ "$(git -C "$FIX_HOME" log --format=%s -1)" = c ]
	[ ! -e "$scratch/hooks/ran" ]
}

test_hidden_args_hide_credentials() {
	fixture hidden
	local secret=$scratch/hidden/secret-dir
	mkdir -p "$secret"
	printf 'key\n' >"$secret/deploy_key"
	printf 'token\n' >"$scratch/hidden/token-file"
	AGENT_HIDDEN_PATHS="$secret $scratch/hidden/token-file $scratch/hidden/absent"
	FACTORY_DEPLOY_KEY=$secret/deploy_key
	local hide
	mapfile -t hide < <(hidden_args)
	(cd "$scratch/hidden" && bwrap "${hide[@]}" -- guard sh -c \
		'! test -e "$1/deploy_key" && ! test -s "$2" && touch ok' sh "$secret" \
		"$scratch/hidden/token-file")
	[ -f "$scratch/hidden/ok" ] # the command ran and could write its own directory
	hidden_check
	AGENT_HIDDEN_PATHS=$scratch/hidden/absent
	! (hidden_check) 2>/dev/null
}

test_guidance_file_drops_the_contract() {
	fixture guidance
	local file
	file=$(guidance_file implementer)
	! grep -q 'contract:begin' "$file"
	grep -q '^## Guidance' "$file"
}

test_plan_prediction_merges_two_blocks() {
	fixture prediction
	WT=$FIX_WT
	local plan=$scratch/prediction/plan.md
	printf '```fitness-prediction\n{"tests": 5}\n```\n\n```fitness-prediction\n{"loc": 9}\n```\n' \
		>"$plan"
	[ "$(plan_prediction "$plan")" = '{"tests":5,"loc":9}' ]
	printf '```fitness-prediction\nnot json\n```\n' >"$plan"
	[ "$(plan_prediction "$plan")" = null ]
}

test_iterate_exit_maps_an_accidental_status() {
	fixture exit
	local status=0
	(trap iterate_exit EXIT; ITERATE_STATUS=''; jq -n 'syntax error here' 2>/dev/null) || status=$?
	[ "$status" -eq 1 ]
	status=0
	(trap iterate_exit EXIT; ITERATE_STATUS=75; exit 75) || status=$?
	[ "$status" -eq 75 ]
	status=0
	(trap iterate_exit EXIT; ITERATE_STATUS=''; exit 7) || status=$?
	[ "$status" -eq 7 ]
}

test_g_refuses_an_empty_directory() {
	fixture empty-dir
	local status=0
	(g -C "" status) 2>/dev/null || status=$?
	[ "$status" -ne 0 ]
	(enforce_paths implementer "" x) 2>/dev/null && return 1
	return 0
}

test_rounds_phase_runs_with_errexit() {
	fixture errexit
	# The phases are no longer called in a condition: a failing command inside one stops the run.
	! grep -nE '^\s*(if|elif|while)\s.*\b(rounds_phase|fitness_step|finish_approved)\b' \
		"$FIX_HOME/factory/iterate.sh"
	! grep -nE '\b(rounds_phase|fitness_step|finish_approved)\s*(\|\||&&)' \
		"$FIX_HOME/factory/iterate.sh"
}

test_main_sync_stashes_a_dirty_main_clone() {
	fixture dirty
	printf 'half-done\n' >>"$FIX_HOME/src/a.zig"
	main_sync 2>/dev/null
	[ -z "$(git -C "$FIX_HOME" status --porcelain)" ]
	git -C "$FIX_HOME" stash list | grep -q 'dirty main clone'
}

test_evaluate_strict_fails_a_missing_gate() {
	local jq_args=(--slurpfile analysis /dev/stdin --argjson previous null
		--argjson build_ok 1 --argjson test_ok 1 --argjson test_releasesafe_ok 1
		--argjson doc_lines_deleted null --rawfile doc_deleted /dev/null
		--rawfile test_releasesafe_log /dev/null --argjson fmt_ok 1 --argjson dependencies 0
		--argjson inspect_real_ok null --argjson mutation_ok null --argjson fuzz_ok 1
		--argjson fuzz_edges null --argjson golden_regen_ok 1 --argjson citations_bad 0
		--argjson symbols_bad 0 --argjson line_citations 0 --argjson comment_ratio 0.1
		--rawfile pub_undocumented /dev/null --rawfile build_log /dev/null
		--rawfile test_log /dev/null --rawfile fmt_log /dev/null --arg root /
		--argjson tail 5 --arg manifest_hash m --arg analyzer_hash a)
	local manifest=$scratch/manifest.json mutation=$scratch/mutation.json forward=$scratch/forward.json
	cat >"$manifest" <<-'JSON'
	{"functions": [
	  {"id": "real", "metric": "inspect_real_ok", "op": "==", "threshold": 1, "gate": true},
	  {"id": "mut", "metric": "mutants_survived", "op": "<=", "threshold": 0, "gate": true},
	  {"id": "typo", "metric": "tset_ok", "op": "==", "threshold": 1, "gate": true},
	  {"id": "host", "metric": "fuzz_edges", "op": ">=", "threshold": 1, "gate": true,
	   "null_ok": true}
	]}
	JSON
	printf '{}\n' >"$mutation"
	printf '{}\n' >"$forward"
	local result
	result=$(printf '{"summary": {}}\n' | jq -n "${jq_args[@]}" --slurpfile manifest "$manifest" \
		--slurpfile mutation "$mutation" --slurpfile forward "$forward" --argjson strict true \
		-f "$repo/fitness/evaluate.jq")
	[ "$(jq -c '[.results[] | {id, pass}]' <<<"$result")" = \
		'[{"id":"real","pass":false},{"id":"mut","pass":true},{"id":"typo","pass":false},{"id":"host","pass":true}]' ]
	[ "$(jq '.pass' <<<"$result")" = false ]
	result=$(printf '{"summary": {}}\n' | jq -n "${jq_args[@]}" --slurpfile manifest "$manifest" \
		--slurpfile mutation "$mutation" --slurpfile forward "$forward" --argjson strict false \
		-f "$repo/fitness/evaluate.jq")
	[ "$(jq '.pass' <<<"$result")" = true ]
}

main() {
	local name failed=0 passed=0 filter
	for name in $(declare -F | awk '{ print $3 }' | grep '^test_'); do
		if [ $# -gt 0 ]; then
			for filter in "$@"; do [[ $name == *"$filter"* ]] && break; filter=''; done
			[ -n "$filter" ] || continue
		fi
		# Not in a condition: there `set -e` would be off inside the test, and a failed step
		# would run on (in the directory the test happened to be in).
		local status=0
		set +e
		(set -euo pipefail; cd "$scratch"; "$name") >"$scratch/$name.log" 2>&1
		status=$?
		set -e
		if [ "$status" -eq 0 ]; then
			passed=$((passed + 1))
			printf 'ok    %s\n' "$name"
		else
			failed=$((failed + 1))
			printf 'FAIL  %s\n' "$name"
			sed 's/^/      /' "$scratch/$name.log" | tail -n 20
		fi
	done
	printf '%s passed, %s failed\n' "$passed" "$failed"
	[ "$failed" -eq 0 ]
}

main "$@"
exit $?
