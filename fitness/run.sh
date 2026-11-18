#!/usr/bin/env bash
# fitness/run.sh: evaluate every fitness function in <project>/fitness/manifest.json.
#
#   fitness/run.sh <project-dir> <out-prefix>
#
# Writes <out-prefix>.json (machine-readable) and <out-prefix>.md (for agents and PRs), prints the
# markdown, and exits 0 when every gate passes, 1 when a gate fails, 2 on usage errors.
#
# The analyzer is built from the checkout this script lives in, never from <project-dir>, so the
# code under evaluation cannot change its own measuring instrument.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
state=${FACTORY_STATE:-$HOME/.local/state/factory}
step_timeout_s=${FITNESS_STEP_TIMEOUT_S:-900}
log_tail_lines=60

die() { printf 'fitness: %s\n' "$*" >&2; exit 2; }

build_analyzer() {
	local prefix=$state/analyzer
	mkdir -p "$prefix"
	(cd "$here/analyzer" && ZIG_LOCAL_CACHE_DIR=$prefix/cache zig build --prefix "$prefix" >&2) ||
		die "analyzer failed to build"
	[ -x "$prefix/bin/analyzer" ] || die "analyzer binary missing"
	printf '%s\n' "$prefix/bin/analyzer"
}

# run_step NAME LOG CMD...: run CMD in the project, record 1/0, keep the log tail.
run_step() {
	local name=$1 log=$2
	shift 2
	if (cd "$project" && timeout "$step_timeout_s" "$@") >"$log" 2>&1; then
		printf '1'
	else
		printf '0'
	fi
	[ -f "$log" ] || die "step $name produced no log"
}

main() {
	[ $# -eq 2 ] || die "usage: run.sh <project-dir> <out-prefix>"
	project=$(cd "$1" && pwd)
	local out=$2
	local manifest=$project/fitness/manifest.json
	local history=$project/fitness/history.jsonl
	[ -f "$manifest" ] || die "no manifest at $manifest"
	mkdir -p "$(dirname "$out")"

	local analyzer
	analyzer=$(build_analyzer)
	work=$(mktemp -d) # Global: the EXIT trap runs after main returns.
	trap 'rm -rf "$work"' EXIT

	local sources=()
	local dir
	for dir in src tests bench; do
		[ -d "$project/$dir" ] || continue
		while IFS= read -r -d '' f; do sources+=("$f"); done \
			< <(find "$project/$dir" -name '*.zig' -type f -print0 | sort -z)
	done
	"$analyzer" "${sources[@]+"${sources[@]}"}" >"$work/analysis.json" || die "analyzer failed"

	local fmt_targets=("${sources[@]+"${sources[@]}"}")
	[ -f "$project/build.zig" ] && fmt_targets+=("$project/build.zig")
	local fmt_ok=1 build_ok=0 test_ok=0
	if [ ${#fmt_targets[@]} -gt 0 ]; then
		zig fmt --check "${fmt_targets[@]}" >"$work/fmt.log" 2>&1 || fmt_ok=0
	else
		: >"$work/fmt.log"
	fi
	if [ -f "$project/build.zig" ]; then
		build_ok=$(run_step build "$work/build.log" zig build)
		test_ok=$(run_step test "$work/test.log" zig build test --summary failures)
	else
		echo "no build.zig" >"$work/build.log"
		cp "$work/build.log" "$work/test.log"
	fi

	local dependencies=0
	if [ -f "$project/build.zig.zon" ]; then
		dependencies=$(grep -cE '\.(url|path)[[:space:]]*=' "$project/build.zig.zon" || true)
	fi

	local previous='null'
	if [ -s "$history" ]; then previous=$(tail -n 1 "$history" | jq -c '.metrics'); fi

	jq -n \
		--slurpfile analysis "$work/analysis.json" \
		--slurpfile manifest "$manifest" \
		--argjson previous "$previous" \
		--argjson build_ok "$build_ok" --argjson test_ok "$test_ok" \
		--argjson fmt_ok "$fmt_ok" --argjson dependencies "$dependencies" \
		--rawfile build_log "$work/build.log" --rawfile test_log "$work/test.log" \
		--rawfile fmt_log "$work/fmt.log" --arg root "$project/" \
		--argjson tail "$log_tail_lines" \
		-f "$here/evaluate.jq" >"$out.json"

	jq -r -f "$here/markdown.jq" "$out.json" | tee "$out.md"
	[ "$(jq -r '.pass' "$out.json")" = "true" ]
}

main "$@"
exit $?
