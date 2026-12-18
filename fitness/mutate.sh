#!/usr/bin/env bash
# fitness/mutate.sh: mutation testing of the product lines a change touched.
#
#   fitness/mutate.sh <project-dir> <out-prefix> [<base-rev> [<file>...]]
#
# Plants one small bug at a time (fitness/analyzer/src/mutants.zig lists the operators) on the
# src/ and tests/ lines changed since <base-rev> (every such line without one), runs `zig build
# test` on a copy of the project, and records which mutants the tests kill. In tests/, only code
# outside test blocks is mutated: the golden harness, whose guards are product code of their own.
#
# Files named after the base (paths relative to the project) are mutated whole, as if every line
# had changed, and nothing else is: that is how a task kills the survivors in code written before
# the gate existed (`fitness/mutate.sh . "$TMPDIR/m" HEAD src/quant/dequantize.zig`).
#
# Golden files are measuring instruments, so a changed one, or one a changed test embeds, is mutated
# too (`golden-byte`): one byte flipped at its start, its middle and its end, each of which the
# tests must notice. A mutant that does not compile is `invalid` and counts for nothing. Writes <out-prefix>.json and <out-prefix>.md, prints the
# markdown, and exits 0 when it could run (whatever survived), 2 when it could not. At most
# MUTANTS_MAX mutants run, and none starts after MUTATION_BUDGET_S seconds; the rest are reported
# as not run (`mutants_unrun`). MUTANTS_OFFSET=N skips the first N, so a second pass under a
# command's time limit runs the mutants the first one did not reach: the report names the offset to
# pass next. The mutants run in an order shuffled by MUTATION_SEED (default: the project's HEAD
# commit), the same for every pass over one revision. In file order, a run cut off by its budget
# skipped the same last files in every round: T-105's three rounds each ran 69 of 121, the first
# 69, and T-137's ran 108 of 300.
#
# A build that is killed (status 137: the memory cap) or that runs out of disk tells nothing about
# the tests, so it counts as `invalid`, like a mutant that does not compile, and not as a kill.
#
# A surviving mutant is either a missing test or an equivalent mutant (one no test can tell apart
# from the original). An equivalent one is claimed in tests/equivalent_mutants.jsonl, one JSON
# object per line: {"file", "operator", "original", "mutated", "reason"}, the texts as the
# survivor line prints them (whitespace does not matter). A claimed survivor counts as
# `equivalent`, not `survived`, and the evaluator judges every reason: the file is part of the
# diff under review. This replaces hand-planted mutants: the numbers come from runs, so no role
# can report a kill it did not see.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
state=${FACTORY_STATE:-$HOME/.local/state/factory}
mutants_max=${MUTANTS_MAX:-400}
mutants_offset=${MUTANTS_OFFSET:-0}
mutant_timeout_min_s=${MUTANT_TIMEOUT_MIN_S:-60}
mutation_budget_s=${MUTATION_BUDGET_S:-1200} # No mutant starts after this many seconds.
# Concurrent build jobs per `zig build test`, or empty for one per core. An agent's session is
# capped at 10 GB, and a cold build of the copy's 29 test binaries with LLVM on every core was
# killed there (T-098), so the implementer's pass runs with 2.
mutation_jobs=${MUTATION_JOBS:-}

export GIT_OPTIONAL_LOCKS=0 # Read-only: never refresh the index of a worktree under review.

die() { printf 'mutate: %s\n' "$*" >&2; exit 2; }

build_analyzer() {
	if [ -n "${FITNESS_ANALYZER:-}" ]; then
		[ -x "$FITNESS_ANALYZER" ] || die "FITNESS_ANALYZER is not an executable: $FITNESS_ANALYZER"
		printf '%s\n' "$FITNESS_ANALYZER"
		return 0
	fi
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

# changed_files: the named files; else the src/ and tests/ Zig files that exist now and changed
# since $base (all, without a base).
changed_files() {
	if [ ${#named[@]} -gt 0 ]; then
		printf '%s\n' "${named[@]}"
	elif [ -z "$base" ]; then
		(cd "$project" && find src tests -name '*.zig' -type f 2>/dev/null | sort)
	else
		{
			git -C "$project" diff --no-renames --name-only --diff-filter=AM "$base" -- 'src/*.zig' \
				'tests/*.zig'
			untracked 'src/*.zig' 'tests/*.zig'
		} | sort -u
	fi
}

# untracked PATHSPEC...: new files git does not know yet, which `git diff` leaves out. The
# implementer runs mutation before the orchestrator stages its work; without these, a task that
# adds a file mutates nothing in it (T-037's implementer saw "not applicable").
untracked() {
	git -C "$project" ls-files --others --exclude-standard -- "$@"
}

# tracked FILE: whether git knows FILE. An untracked file is new in every line.
tracked() {
	git -C "$project" ls-files --error-unmatch -- "$1" >/dev/null 2>&1
}

# changed_goldens: the golden data files under tests/golden/ that changed since $base, and those a
# changed test file names (`ops_table.bytes_of("matvec.bin")`, `@embedFile("quant/q8_0.bin")`, or
# `tests/golden/ops/matvec.bin` in its doc comment), matched by file name: a test whose acceptance
# is a byte compare against an unchanged golden got no golden evidence otherwise (T-135 planted 69
# mutants, none in the `matvec.bin` its whole clause read). None without a base: a whole-tree run
# is about code, and every golden file has been flipped once.
changed_goldens() {
	[ -n "$base" ] && [ ${#named[@]} -eq 0 ] || return 0
	local test_file name
	{
		git -C "$project" diff --no-renames --name-only --diff-filter=AM "$base" -- \
			'tests/golden/*.bin'
		untracked 'tests/golden/*.bin'
		{
			git -C "$project" diff --no-renames --name-only --diff-filter=AM "$base" -- 'tests/*.zig'
			untracked 'tests/*.zig'
		} | while IFS= read -r test_file; do
			[ -f "$project/$test_file" ] || continue
			{ grep -oE '[A-Za-z0-9_]+\.bin\b' "$project/$test_file" || true; } | sort -u |
				while IFS= read -r name; do
					(cd "$project" && find tests/golden -type f -name "$name")
				done
		done
	} | sort -u
}

# golden_mutants: three `golden-byte` mutants per changed golden file, as JSON lines with the
# byte offset in `byte`.
golden_mutants() {
	local file size offset
	while IFS= read -r file; do
		[ -n "$file" ] || continue
		size=$(stat -c %s "$project/$file")
		[ "$size" -gt 0 ] || continue
		for offset in 0 $((size / 2)) $((size - 1)); do
			jq -nc --arg file "$file" --argjson byte "$offset" \
				'{file: $file, byte: $byte, line: 0, lines: 0, operator: "golden-byte",
					text: "byte \($byte) flipped", original: "byte \($byte)"}'
		done | sort -u
	done < <(changed_goldens)
}

# collect: every mutant as JSON lines {file, line, lines, operator, text, original}.
collect() {
	local file lines
	while IFS= read -r file; do
		[ -n "$file" ] || continue
		lines=()
		if [ -n "$base" ] && [ ${#named[@]} -eq 0 ] && tracked "$file"; then
			mapfile -t lines < <(changed_lines "$file")
			[ ${#lines[@]} -gt 0 ] || continue
		fi
		"$analyzer" --mutants "$tree/$file" "${lines[@]+"${lines[@]}"}" |
			jq -c --arg file "$file" --rawfile source "$tree/$file" '
				if has("skipped") then . + {file: $file} else
				. as $mutant | . + {file: $file,
					original: ($source | split("\n") | .[($mutant.line - 1):($mutant.line - 1 + $mutant.lines)]
						| join("\n"))} end' ||
			die "could not generate mutants for $file"
	done < <(changed_files)
}

# apply_mutant JSON: replaces the mutant's lines in the copy, or flips its byte. The original is
# restored by copy.
apply_mutant() {
	local mutant=$1 file line count byte value
	file=$(jq -r '.file' <<<"$mutant")
	byte=$(jq -r '.byte // empty' <<<"$mutant")
	if [ -n "$byte" ]; then
		cp "$project/$file" "$tree/$file"
		value=$(od -An -tu1 -j "$byte" -N 1 "$project/$file" | tr -d ' ')
		printf "\\$(printf '%03o' $((value ^ 0xFF)))" |
			dd of="$tree/$file" bs=1 seek="$byte" count=1 conv=notrunc status=none
		return 0
	fi
	line=$(jq -r '.line' <<<"$mutant")
	count=$(jq -r '.lines' <<<"$mutant")
	jq -r '.text' <<<"$mutant" >"$work/replacement"
	awk -v first="$line" -v count="$count" -v replacement="$work/replacement" '
		FNR == NR { text = text (FNR > 1 ? "\n" : "") $0; next }
		FNR == first { print text }
		FNR >= first && FNR < first + count { next }
		{ print }' "$work/replacement" "$project/$file" >"$tree/$file"
}

# prune_cache: deletes the build outputs the last mutant added to the copy's Zig cache, keeping
# the baseline's. Each mutant's binaries are new cache entries that no later mutant reuses, and
# kept they grew one pass to 26 GB (T-135, 2026-12-02), which filled the factory host's disk.
prune_cache() {
	local entry
	[ -d "$cache/o" ] || return 0
	find "$cache/o" -mindepth 1 -maxdepth 1 -printf '%f\n' | sort |
		comm -13 "$work/cache-baseline" - |
		while IFS= read -r entry; do rm -rf "${cache:?}/o/$entry"; done
	rm -rf "${cache:?}"/tmp/*
}

# run_mutant JSON: prints killed, survived or invalid.
run_mutant() {
	local mutant=$1 file status=0
	file=$(jq -r '.file' <<<"$mutant")
	apply_mutant "$mutant"
	(cd "$tree" && timeout "$mutant_timeout_s" zig build test ${mutation_jobs:+-j"$mutation_jobs"}) \
		>"$work/mutant.log" 2>&1 </dev/null || status=$?
	cp "$project/$file" "$tree/$file"
	prune_cache
	if [ "$status" -eq 0 ]; then
		printf 'survived'
	elif [ "$status" -eq 124 ]; then
		printf 'killed' # A test that hangs on a mutant has told it apart.
	elif grep -qE '\.zig:[0-9]+:[0-9]+: error:' "$work/mutant.log"; then
		printf 'invalid'
	elif [ "$status" -eq 137 ] || grep -q 'No space left on device' "$work/mutant.log"; then
		printf 'invalid' # The build was killed or the disk is full: no test said anything.
	else
		printf 'killed'
	fi
}

# equivalents: the claims of tests/equivalent_mutants.jsonl as one JSON array, [] without the
# file. A line that is not a claim stops the run: a typo must not hide a survivor.
equivalents() {
	local file=$project/tests/equivalent_mutants.jsonl
	[ -f "$file" ] || { echo '[]' && return 0; }
	grep -v '^[[:space:]]*$' "$file" | jq -sc '
		if all(.[]; type == "object" and (.file | type) == "string"
			and (.operator | type) == "string" and (.original | type) == "string"
			and (.mutated | type) == "string" and (.reason | type) == "string"
			and (.reason | length) > 0)
		then . else error("not a claim") end' ||
		die "tests/equivalent_mutants.jsonl: every line must be {file, operator, original, mutated, reason}"
}

# shuffled: stdin's lines in the order of MUTATION_SEED, or of the project's HEAD commit. The
# random source is a keystream of the seed, so the order is the same on every pass. It is a file
# of a fixed size, written before shuf starts: `openssl enc` ignores SIGPIPE, so one encrypting
# /dev/zero into a pipe spins at full CPU on EPIPE forever once shuf has read enough. 1 MiB is
# ample: shuf reads a few bytes per line.
shuffled() {
	local seed=${MUTATION_SEED:-}
	[ -n "$seed" ] || seed=$(git -C "$project" rev-parse HEAD 2>/dev/null || echo none)
	head -c 1048576 /dev/zero | openssl enc -aes-256-ctr -pass "pass:$seed" -nosalt -pbkdf2 \
		-out "$work/shuffle-key" 2>/dev/null
	[ "$(stat -c %s "$work/shuffle-key")" -eq 1048576 ] ||
		die "no keystream for the mutant order (openssl enc failed)"
	shuf --random-source="$work/shuffle-key"
}

named_json() {
	if [ ${#named[@]} -eq 0 ]; then echo '[]'; else printf '%s\n' "${named[@]}" | jq -R . | jq -sc .; fi
}

main() {
	[ $# -ge 2 ] || die "usage: mutate.sh <project-dir> <out-prefix> [<base-rev> [<file>...]]"
	project=$(cd "$1" && pwd)
	local out=$2
	base=${3:-}
	named=("${@:4}") # Global, like $base: changed_files and collect read it.
	local file
	for file in "${named[@]+"${named[@]}"}"; do
		[ -f "$project/$file" ] || die "no file $file in $project"
	done
	mkdir -p "$(dirname "$out")"
	analyzer=$(build_analyzer)
	# On disk, never in /tmp: /tmp is a tmpfs on the factory host, and the copy's zig cache holds
	# the baseline's build and one mutant's (about 650 MB for src/ops/hyper.zig; before
	# prune_cache, 14 GB for 51 mutants). That, beside Strata's 47 GB, was the global OOM of
	# 2026-11-29 that took the loop down.
	local parent=${TMPDIR:-/tmp}
	case $parent in /tmp | /tmp/*) parent=$state/tmp ;; esac
	mkdir -p "$parent"
	work=$(mktemp -d -p "$parent") # Global: the EXIT trap runs after main returns.
	trap 'rm -rf "$work"' EXIT
	tree=$work/tree
	mkdir -p "$tree"
	cache=$work/cache # Global, like $tree: prune_cache reads it. Removed with $work.
	export ZIG_LOCAL_CACHE_DIR=$cache
	equivalents >"$work/equivalents.json" # Checked first: a bad claim costs no mutant runs.
	local entry
	for entry in src tests bench build.zig build.zig.zon; do
		[ -e "$project/$entry" ] && cp -R "$project/$entry" "$tree/"
	done

	local started=$SECONDS
	(cd "$tree" && zig build test ${mutation_jobs:+-j"$mutation_jobs"}) >"$work/baseline.log" 2>&1 ||
		die "the tests fail without any mutant; mutation needs a green suite"
	local baseline_s=$((SECONDS - started))
	find "$cache/o" -mindepth 1 -maxdepth 1 -printf '%f\n' 2>/dev/null | sort >"$work/cache-baseline"
	mutant_timeout_s=$((baseline_s * 3 > mutant_timeout_min_s ? baseline_s * 3 : mutant_timeout_min_s))

	{ collect && golden_mutants; } >"$work/generated.jsonl"
	jq -c 'select(has("skipped"))' "$work/generated.jsonl" >"$work/skipped.jsonl"
	jq -c 'select(has("skipped") | not)' "$work/generated.jsonl" >"$work/mutants.jsonl"
	local total
	total=$(wc -l <"$work/mutants.jsonl")
	[ "$mutants_offset" -le "$total" ] || die "MUTANTS_OFFSET=$mutants_offset is past the $total mutants"
	# awk reads to the end: `head` closing the pipe early fails it under pipefail past MUTANTS_MAX.
	shuffled <"$work/mutants.jsonl" | awk -v first="$((mutants_offset + 1))" \
		-v last="$((mutants_offset + mutants_max))" 'NR >= first && NR <= last' >"$work/selected.jsonl"

	local mutant result
	: >"$work/results.jsonl"
	while IFS= read -r mutant; do
		[ $((SECONDS - started)) -lt "$mutation_budget_s" ] || break
		result=$(run_mutant "$mutant" </dev/null)
		jq -c --arg result "$result" '. + {result: $result}' <<<"$mutant" >>"$work/results.jsonl"
	done <"$work/selected.jsonl"

	jq -s --arg base "$base" --argjson total "$total" --argjson offset "$mutants_offset" \
		--argjson named "$(named_json)" \
		--argjson zig_changed "$(changed_files | wc -l)" \
		--argjson seconds "$((SECONDS - started))" --slurpfile claims "$work/equivalents.json" \
		--slurpfile skipped "$work/skipped.jsonl" '
		def norm: gsub("\\s+"; " ") | ltrimstr(" ") | rtrimstr(" ");
		def claim($m): first($claims[0][] | select(.file == $m.file and .operator == $m.operator
			and (.original | norm) == ($m.original | norm)
			and (.mutated | norm) == ($m.text | norm))) // null;
		map(if .result == "survived" and claim(.) != null
			then . + {result: "equivalent", reason: claim(.).reason} else . end)
		| (map(select(.result != "invalid"))) as $valid
		| {
			base: (if $base == "" then null else $base end),
			files: (if ($named | length) == 0 then null else $named end),
			zig_files_changed: $zig_changed,
			mutants_generated: $total,
			mutants_offset: $offset,
			mutants_truncated: ($offset > 0 or $total > $offset + length),
			mutants_unrun: ($total - length),
			mutants_planted: ($valid | length),
			mutants_killed: ($valid | map(select(.result == "killed")) | length),
			mutants_survived: ($valid | map(select(.result == "survived")) | length),
			mutants_equivalent: ($valid | map(select(.result == "equivalent")) | length),
			mutants_invalid: (map(select(.result == "invalid")) | length),
			mutants_skipped_lines: ($skipped | map(.skipped) | add // 0),
			skipped: $skipped,
			seconds: $seconds,
			survivors: [.[] | select(.result == "survived")
				| {file, line, operator, original, mutated: .text}],
			equivalents: [.[] | select(.result == "equivalent")
				| {file, line, operator, original, mutated: .text, reason}]
		}
		| (.mutants_planted - .mutants_equivalent) as $real
		| .mutation_score = (if $real == 0 then null
			else (.mutants_killed / $real * 1000 | round / 1000) end)' \
		"$work/results.jsonl" >"$out.json"

	jq -r 'def flat: gsub("^\\s+"; "") | gsub("\n\\s*"; " ⏎ ");
		def skipped_note: if .mutants_skipped_lines == 0 then "" else
			" \(.mutants_skipped_lines) of the lines are in `/// Test helper` functions, which are " +
			"never mutated (\(.skipped | map("`\(.file)` \(.skipped)") | join(", "))): only a " +
			"hand plant tests them." end;
		if .mutants_generated == 0 then
			"### Mutation: not applicable" +
				(if .files then " (no mutable line in \(.files | map("`\(.)`") | join(", ")))"
				elif .base and .zig_files_changed == 0 then
					" (no `.zig` file under src/ or tests/ changed since `\(.base[0:12])`)"
				elif .base then " (no src/ or tests/ line changed since `\(.base[0:12])` is " +
					"mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, " +
					"declarations and asserts changed)"
				else " (no mutable line in src/ or tests/)" end) +
				(skipped_note | if . == "" then "" else "\n\n" + ltrimstr(" ") end)
		else
		"### Mutation: \(.mutants_killed) of \(.mutants_planted) mutants killed" +
			(if .files then " (all of \(.files | map("`\(.)`") | join(", ")))"
			elif .base then " (lines changed since `\(.base[0:12])`)" else " (all of src/)" end),
		"",
		(if .mutants_planted == 0 then
			"None of the \(.mutants_invalid) mutants compiled, so no test was checked; \(.seconds) s."
		else "\(.mutants_invalid) did not compile and count for nothing; \(.seconds) s." end) +
			skipped_note +
			(if .mutants_truncated then
				(.mutants_offset + .mutants_planted + .mutants_invalid) as $end
				| (if .mutants_offset == 0
					then " Only the first \($end) of \(.mutants_generated) ran."
					else " Only mutants \(.mutants_offset + 1) to \($end) of \(.mutants_generated) ran." end)
				+ (if $end < .mutants_generated
					then " Run the same command with `MUTANTS_OFFSET=\($end)` for the rest."
					else "" end)
			else "" end),
		"",
		(if (.survivors | length) == 0 then "No mutant survived." else
			"Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, " +
			"only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` " +
			"with the reason (see fitness/mutate.sh):",
			"",
			(.survivors[] |
				(if .operator == "golden-byte" then "- `\(.file)` \(.mutated)"
				else "- `\(.file):\(.line)` \(.operator): `\(.original | flat)` → " +
				"`\(.mutated | flat | if . == "" then "(line deleted)" else . end)`" end))
		end),
		(if (.equivalents | length) == 0 then empty else
			"", "Claimed equivalent (the evaluator judges each reason):", "",
			(.equivalents[] | "- `\(.file):\(.line)` \(.operator): `\(.original | flat)` → " +
				"`\(.mutated | flat)`: \(.reason)")
		end)
		end' "$out.json" | tee "$out.md"
}

main "$@"
exit $?
