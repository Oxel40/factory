#!/usr/bin/env bash
# fitness/mutate.sh: mutation testing of the product lines a change touched.
#
#   fitness/mutate.sh <project-dir> <out-prefix> [<base-rev>]
#
# Plants one small bug at a time (fitness/analyzer/src/mutants.zig lists the operators) on the
# src/ lines changed since <base-rev> (every src/ line without one), runs `zig build test` on a
# copy of the project, and records which mutants the tests kill. A mutant that does not compile
# is `invalid` and counts for nothing. Writes <out-prefix>.json and <out-prefix>.md, prints the
# markdown, and exits 0 when it could run (whatever survived), 2 when it could not. At most
# MUTANTS_MAX mutants run, and none starts after MUTATION_BUDGET_S seconds; the rest are reported
# as not run.
#
# A surviving mutant is either a missing test or an equivalent mutant (one no test can tell apart
# from the original); the evaluator decides which. This replaces hand-planted mutants: the
# numbers come from runs, so no role can report a kill it did not see.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
state=${FACTORY_STATE:-$HOME/.local/state/factory}
mutants_max=${MUTANTS_MAX:-400}
mutant_timeout_min_s=${MUTANT_TIMEOUT_MIN_S:-60}
mutation_budget_s=${MUTATION_BUDGET_S:-1200} # No mutant starts after this many seconds.

export GIT_OPTIONAL_LOCKS=0 # Read-only: never refresh the index of a worktree under review.

die() { printf 'mutate: %s\n' "$*" >&2; exit 2; }

build_analyzer() {
	local prefix=$state/analyzer
	mkdir -p "$prefix"
	(cd "$here/analyzer" && ZIG_LOCAL_CACHE_DIR=$prefix/cache zig build --prefix "$prefix" >&2) ||
		die "analyzer failed to build"
	[ -x "$prefix/bin/analyzer" ] || die "analyzer binary missing"
	printf '%s\n' "$prefix/bin/analyzer"
}

# changed_lines FILE: the line numbers of FILE added or changed since $base, one per line.
changed_lines() {
	local file=$1
	git -C "$project" diff --unified=0 --no-color "$base" -- "$file" |
		awk '/^@@ / {
			split($3, range, ",")
			start = substr(range[1], 2) + 0
			count = (2 in range) ? range[2] + 0 : 1
			for (line = start; line < start + count; line++) print line
		}'
}

# changed_files: the src/ Zig files that exist now and changed since $base (all, without a base).
changed_files() {
	if [ -z "$base" ]; then
		(cd "$project" && find src -name '*.zig' -type f | sort)
	else
		git -C "$project" diff --name-only --diff-filter=AM "$base" -- 'src/*.zig' | sort
	fi
}

# collect: every mutant as JSON lines {file, line, lines, operator, text, original}.
collect() {
	local file lines
	while IFS= read -r file; do
		[ -n "$file" ] || continue
		lines=()
		if [ -n "$base" ]; then
			mapfile -t lines < <(changed_lines "$file")
			[ ${#lines[@]} -gt 0 ] || continue
		fi
		"$analyzer" --mutants "$tree/$file" "${lines[@]+"${lines[@]}"}" |
			jq -c --arg file "$file" --rawfile source "$tree/$file" '
				. as $mutant | . + {file: $file,
					original: ($source | split("\n") | .[($mutant.line - 1):($mutant.line - 1 + $mutant.lines)]
						| join("\n"))}' ||
			die "could not generate mutants for $file"
	done < <(changed_files)
}

# apply_mutant JSON: replaces the mutant's lines in the copy. The original is restored by copy.
apply_mutant() {
	local mutant=$1 file line count
	file=$(jq -r '.file' <<<"$mutant")
	line=$(jq -r '.line' <<<"$mutant")
	count=$(jq -r '.lines' <<<"$mutant")
	jq -r '.text' <<<"$mutant" >"$work/replacement"
	awk -v first="$line" -v count="$count" -v replacement="$work/replacement" '
		FNR == NR { text = text (FNR > 1 ? "\n" : "") $0; next }
		FNR == first { print text }
		FNR >= first && FNR < first + count { next }
		{ print }' "$work/replacement" "$project/$file" >"$tree/$file"
}

# run_mutant JSON: prints killed, survived or invalid.
run_mutant() {
	local mutant=$1 file status=0
	file=$(jq -r '.file' <<<"$mutant")
	apply_mutant "$mutant"
	(cd "$tree" && timeout "$mutant_timeout_s" zig build test) >"$work/mutant.log" 2>&1 || status=$?
	cp "$project/$file" "$tree/$file"
	if [ "$status" -eq 0 ]; then
		printf 'survived'
	elif [ "$status" -eq 124 ]; then
		printf 'killed' # A test that hangs on a mutant has told it apart.
	elif grep -qE '\.zig:[0-9]+:[0-9]+: error:' "$work/mutant.log"; then
		printf 'invalid'
	else
		printf 'killed'
	fi
}

main() {
	[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: mutate.sh <project-dir> <out-prefix> [<base-rev>]"
	project=$(cd "$1" && pwd)
	local out=$2
	base=${3:-}
	mkdir -p "$(dirname "$out")"
	analyzer=$(build_analyzer)
	work=$(mktemp -d) # Global: the EXIT trap runs after main returns.
	trap 'rm -rf "$work"' EXIT
	tree=$work/tree
	mkdir -p "$tree"
	local entry
	for entry in src tests bench build.zig build.zig.zon; do
		[ -e "$project/$entry" ] && cp -R "$project/$entry" "$tree/"
	done

	local started=$SECONDS
	(cd "$tree" && zig build test) >"$work/baseline.log" 2>&1 ||
		die "the tests fail without any mutant; mutation needs a green suite"
	local baseline_s=$((SECONDS - started))
	mutant_timeout_s=$((baseline_s * 3 > mutant_timeout_min_s ? baseline_s * 3 : mutant_timeout_min_s))

	collect >"$work/mutants.jsonl"
	local total
	total=$(wc -l <"$work/mutants.jsonl")
	head -n "$mutants_max" "$work/mutants.jsonl" >"$work/selected.jsonl"

	local mutant result
	: >"$work/results.jsonl"
	while IFS= read -r mutant; do
		[ $((SECONDS - started)) -lt "$mutation_budget_s" ] || break
		result=$(run_mutant "$mutant")
		jq -c --arg result "$result" '. + {result: $result}' <<<"$mutant" >>"$work/results.jsonl"
	done <"$work/selected.jsonl"

	jq -s --arg base "$base" --argjson total "$total" \
		--argjson seconds "$((SECONDS - started))" '
		(map(select(.result != "invalid"))) as $valid
		| {
			base: (if $base == "" then null else $base end),
			mutants_generated: $total,
			mutants_truncated: ($total > length),
			mutants_planted: ($valid | length),
			mutants_killed: ($valid | map(select(.result == "killed")) | length),
			mutants_survived: ($valid | map(select(.result == "survived")) | length),
			mutants_invalid: (map(select(.result == "invalid")) | length),
			seconds: $seconds,
			survivors: [.[] | select(.result == "survived")
				| {file, line, operator, original, mutated: .text}]
		}
		| .mutation_score = (if .mutants_planted == 0 then null
			else (.mutants_killed / .mutants_planted * 1000 | round / 1000) end)' \
		"$work/results.jsonl" >"$out.json"

	jq -r 'def flat: gsub("^\\s+"; "") | gsub("\n\\s*"; " ⏎ ");
		if .mutants_generated == 0 then
			"### Mutation: not applicable" +
				(if .base then " (no mutable src/ line changed since `\(.base[0:12])`)"
				else " (no mutable line in src/)" end)
		else
		"### Mutation: \(.mutants_killed) of \(.mutants_planted) mutants killed" +
			(if .base then " (lines changed since `\(.base[0:12])`)" else " (all of src/)" end),
		"",
		"\(.mutants_invalid) did not compile and count for nothing; \(.seconds) s." +
			(if .mutants_truncated then
				" Only the first \(.mutants_planted + .mutants_invalid) of \(.mutants_generated) ran."
			else "" end),
		"",
		(if (.survivors | length) == 0 then "No mutant survived." else
			"Each survivor is a missing test, or an equivalent mutant (say why no test can tell):",
			"",
			(.survivors[] |
				"- `\(.file):\(.line)` \(.operator): `\(.original | flat)` → " +
				"`\(.mutated | flat | if . == "" then "(line deleted)" else . end)`")
		end)
		end' "$out.json" | tee "$out.md"
}

main "$@"
exit $?
