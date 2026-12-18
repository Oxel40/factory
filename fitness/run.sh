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
#
# With FITNESS_MUTATION_BASE set to a revision (the orchestrator sets the task's base), the src/
# and tests/ lines and golden files changed since it are mutation-tested too (fitness/mutate.sh),
# once build and tests pass. `mutation_ok` says whether that run finished. `doc_lines_deleted`
# counts the `///` and `//!` lines of src/ and tests/ that the diff against it deletes and does
# not add back elsewhere (moves are listed apart), per file in the report: advisory, so a comment
# sweep that drops a doc comment is seen where `pub_undocumented` cannot look (T-116, T-121:
# private and tests/ declarations).
#
# Once the Debug tests pass, they run again with -Doptimize=ReleaseSafe: `test_releasesafe_ok`.
# An optimized build can compute differently from Debug (T-111: LLVM folded `@exp` of embedded
# golden bytes at compile time, 1 ulp off the runtime `@exp`), and deleting T-111's fix passes
# Debug and fails only here.
#
# When the real model is on this machine (the factory host), `app inspect` runs on it and its
# output must match fitness/holistic/inspect.expected: M0's done-criterion, checked every round.
# `app inspect --metadata` must match fitness/holistic/inspect-metadata.expected (T-127).
# Elsewhere `inspect_real_ok` is null. Tests never read the model; this check is the only reader.
#
# Where the M3 capture is on this machine too (fitness/holistic/m3/README.md), `app forward
# --check --json` runs against it. Its four metrics are tracked, not gated, so history shows the
# forward pass converging on the reference: `forward_ok` (the command exits 0), `forward_layers`
# (layer checkpoints it reports, not `missing`), `forward_rel_l2_layer0` and
# `forward_routes_matched` (routes whose ten ids equal the capture's, in order). Each is null
# where it cannot run. The report shows every reported checkpoint.
#
# When the product has a `zig build fuzz` step, it runs with --fuzz=FITNESS_FUZZ_LIMIT (inputs per
# fuzz test, default 50K): `fuzz_ok` is 1 when nothing crashed, 0 when something did, null
# without the step. Zig's exit status does not say whether the fuzzer found a crash, so the log
# is read for one. `fuzz_edges` is the edge count of the log's last `Coverage: a/n -> b/n` line
# (b): the one sign that the inputs reach the code, where `fuzz_ok` only says nothing crashed.
# It depends on how warm the corpus in the Zig cache is, so it is tracked, not gated.
#
# Where the generator, Strata's ggml and the model are on this machine, `tests/golden/gen/run.sh
# --out` regenerates the goldens into a scratch directory, and `golden_regen_ok` says whether they
# equal the committed tree byte for byte.
#
# `fitness/citations.sh` reads every `path:N[-M]` citation in src/ and tests/ against the project
# and Strata's checkout: `citations_bad` counts those whose lines are blank or missing in every
# file they can name, and the report lists them. `fitness/symbols.sh` does the same for the
# function names comments cite: `symbols_bad` counts backticked names found in no code of the
# project or of Strata's checkout.
#
# `line_citations` counts `path.ext:N` citations in the Zig sources of src/ and tests/: ported code
# names its source by file and function, so the count only goes down. `comment_ratio` is the share
# of non-blank Zig lines in src/ and tests/ that carry a comment (a whole-line comment or a trailing
# one): TigerStyle comments the non-obvious line, not every line.
#
# The analyzer gets `build.zig` with `--build`: its `.zig` paths are the roots from which
# `unreferenced_files` counts the files nothing reaches.
#
# The result records which instrument measured it: `manifest` is a hash of the manifest that set
# the thresholds and `analyzer` a hash of the analyzer's source, so history stays comparable when
# either changes during a task.
#
# FITNESS_ANALYZER names an analyzer binary built from this checkout by someone the code under
# evaluation cannot write to (the orchestrator's gate copy); without it the analyzer is built into
# $FACTORY_STATE/analyzer. FITNESS_STRICT=1 (the orchestrator's gate runs) fails a gate that has no
# value: a check that could not run on the factory host is a missing measurement, not a pass (the
# model path moved on 2026-12-13, and three days of real-model gates passed as null). Mutation
# gates are exempt where mutation does not apply (no base). Elsewhere a null passes, as before.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
state=${FACTORY_STATE:-$HOME/.local/state/factory}
step_timeout_s=${FITNESS_STEP_TIMEOUT_S:-900}
log_tail_lines=60
model_dir=/home/erik/Documents/gits/Strata/data/models/IQ3_S
model=${FITNESS_MODEL:-$model_dir/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf}
fuzz_limit=${FITNESS_FUZZ_LIMIT:-50K}
ggml_dir=${FITNESS_GGML_DIR:-/home/erik/Documents/gits/Strata/source/engine/third_party/strata-ggml/ggml}
golden_timeout_s=${FITNESS_GOLDEN_TIMEOUT_S:-300}
strata_dir=${FITNESS_STRATA_DIR:-/home/erik/Documents/gits/Strata/source}
# The llama.cpp sources the M3 and M4 references were captured from (`qwen4exp.cpp`,
# `llama-kv-cache.cpp`), which Strata's tree no longer holds: a second root for the citation and
# symbol checks, skipped where it is absent.
llama_dir=${FITNESS_LLAMA_DIR:-/home/erik/.local/share/factory/reference/strata-llama}
m3_reference=${FITNESS_M3_REFERENCE:-/home/erik/.local/share/factory/reference/m3}
forward_timeout_s=${FITNESS_FORWARD_TIMEOUT_S:-600}

die() { printf 'fitness: %s\n' "$*" >&2; exit 2; }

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

# inspect_real: 1 when `app inspect` and `app inspect --metadata` on the real model print the
# expected outputs, 0 when not (the diff goes to $work/inspect.md), null when the model is not on
# this machine.
inspect_real() {
	local expected=$here/holistic/inspect.expected
	local expected_metadata=$here/holistic/inspect-metadata.expected
	if [ ! -f "$model" ] || [ "$build_ok" -ne 1 ]; then
		printf 'null'
		return 0
	fi
	[ -s "$expected" ] || die "no expected output at $expected"
	[ -s "$expected_metadata" ] || die "no expected output at $expected_metadata"
	if (cd "$project" && timeout "$step_timeout_s" zig build --prefix "$work/zig-out") \
		>"$work/inspect.log" 2>&1 &&
		timeout 120 "$work/zig-out/bin/app" inspect "$model" \
			>"$work/inspect.out" 2>>"$work/inspect.log" &&
		cmp -s "$expected" "$work/inspect.out" &&
		timeout 120 "$work/zig-out/bin/app" inspect "$model" --metadata \
			>"$work/inspect-metadata.out" 2>>"$work/inspect.log" &&
		cmp -s "$expected_metadata" "$work/inspect-metadata.out"; then
		printf '1'
		return 0
	fi
	{
		printf '### Real model: `app inspect` differs from fitness/holistic/\n\n'
		printf '```diff\n'
		diff -u "$expected" "$work/inspect.out" 2>/dev/null | tail -n +3 | head -n 40 || true
		[ -f "$work/inspect-metadata.out" ] &&
			{ diff -u "$expected_metadata" "$work/inspect-metadata.out" 2>/dev/null |
				tail -n +3 | head -n 40 || true; }
		tail -n 20 "$work/inspect.log"
		printf '```\n'
	} >"$work/inspect.md"
	printf '0'
}

# forward_check: writes $work/forward.json, the four forward_* metrics (all null where the model,
# the capture or a build is missing), and the reported checkpoints to $work/forward.md.
forward_check() {
	local nulls='{"forward_ok":null,"forward_layers":null,"forward_rel_l2_layer0":null,"forward_routes_matched":null}'
	printf '%s\n' "$nulls" >"$work/forward.json"
	if [ ! -f "$model" ] || [ ! -f "$m3_reference/SHA256SUMS" ] || [ "$build_ok" -ne 1 ]; then
		return 0
	fi
	if [ ! -x "$work/zig-out/bin/app" ] &&
		! (cd "$project" && timeout "$step_timeout_s" zig build --prefix "$work/zig-out") \
			>"$work/forward.log" 2>&1; then
		return 0
	fi
	local status=0
	timeout "$forward_timeout_s" "$work/zig-out/bin/app" forward --check "$m3_reference" --json \
		>"$work/forward.jsonl" 2>>"$work/forward.log" || status=$?
	# Only the lines that are JSON objects: a crash can leave half a line behind.
	jq -R -c 'fromjson? | objects' "$work/forward.jsonl" >"$work/forward.records" 2>/dev/null || : \
		>"$work/forward.records"
	jq -s -c --argjson status "$status" '{
		forward_ok: (if $status == 0 then 1 else 0 end),
		forward_layers: ([.[] | select(.checkpoint == "layer" and (.missing | not))] | length),
		forward_rel_l2_layer0: ([.[] | select(.checkpoint == "layer" and .layer == 0)
			| .rel_l2 // empty] | first // null),
		forward_routes_matched: ([.[] | select(.checkpoint == "ffn"
			and (.verdict == "match" or .match == true or .match == "match"))] | length)
	}' "$work/forward.records" >"$work/forward.json"
	{
		printf '### Real model: `app forward --check` (advisory)\n\n```\n'
		[ "$status" -eq 0 ] || printf 'exit status %s\n' "$status"
		jq -r 'select(.checkpoint != "ffn" and (.missing | not))
			| "\(.stage // .node // .checkpoint)\(if .layer == null then "" else " \(.layer)" end) max_abs \(.max_abs) rel_l2 \(.rel_l2)"' \
			"$work/forward.records"
		jq -s -r '[.[] | select(.checkpoint == "ffn")] |
			"routes: \(length), matching the capture in order: \([.[] |
			select(.verdict == "match" or .match == true or .match == "match")] | length)"' \
			"$work/forward.records"
		[ "$status" -eq 0 ] || tail -n 10 "$work/forward.log"
		printf '```\n'
	} >"$work/forward.md"
}

# fuzz_run: 1 when `zig build fuzz --fuzz=$fuzz_limit` finds no crash, 0 when it does or cannot
# run (the report goes to $work/fuzz.md), null when the product has no fuzz step. Zig's exit
# status does not say whether the fuzzer found a crash, so three signals must agree on a pass:
# exit status 0, no crashing input saved in the cache (the fuzzer writes it to f/crash), and a
# fuzzing report with its run count. Text Zig might reword fails a run instead of passing it.
# fuzz_edges: the covered edge count of the fuzz run's last `Coverage:` line, or null.
fuzz_edges() {
	local line
	line=$(grep -E '^Coverage: ' "$work/fuzz.log" 2>/dev/null | tail -n 1 || true)
	# `Coverage: 674/12842 -> 742/12842 (5.78%)`: the count after the arrow, or the only one.
	if [[ $line =~ \-\>\ ([0-9]+)/ ]] || [[ $line =~ ^Coverage:\ ([0-9]+)/ ]]; then
		printf '%s' "${BASH_REMATCH[1]}"
	else
		printf 'null'
	fi
}

fuzz_run() {
	if [ "$build_ok" -ne 1 ] ||
		! (cd "$project" && zig build -l 2>/dev/null) | grep -qE '^[[:space:]]+fuzz([[:space:]]|$)'; then
		printf 'null'
		return 0
	fi
	local crash=${ZIG_LOCAL_CACHE_DIR:-$project/.zig-cache}/f/crash status=0
	rm -f "$crash"
	(cd "$project" && timeout "$step_timeout_s" zig build fuzz --fuzz="$fuzz_limit") \
		>"$work/fuzz.log" 2>&1 || status=$?
	if [ "$status" -eq 0 ] && [ ! -e "$crash" ] && grep -q '^Runs: ' "$work/fuzz.log" &&
		! grep -qE 'terminated with signal|panic: ' "$work/fuzz.log"; then
		printf '1'
		return 0
	fi
	{
		printf '### Fuzz: `zig build fuzz --fuzz=%s` crashed or could not run\n\n' "$fuzz_limit"
		if [ -e "$crash" ]; then
			printf 'The crashing input is saved at `%s`.\n\n' "${crash#"$project"/}"
		fi
		printf '"pcs_len was zero" means the fuzz step was not built with `.use_llvm = true`, so '
		printf 'it has no coverage. No `Runs:` line means no fuzzing report was printed.\n\n```\n'
		grep -m 30 -E 'panic|error|terminated|\.zig:[0-9]+:[0-9]+' "$work/fuzz.log" ||
			tail -n 20 "$work/fuzz.log"
		printf '```\n'
	} >"$work/fuzz.md"
	printf '0'
}

# golden_regen: 1 when `tests/golden/gen/run.sh --out` regenerates tests/golden/ops/ and quant/
# byte for byte, 0 when it fails or differs (the report goes to $work/golden.md), null where it
# cannot run: no generator, or no ggml checkout or model on this machine. The READMEs'
# `Strata commit:` line is left out of the comparison, so a newer Strata checkout whose bytes agree
# fails nothing. Warm, the run takes ~2 s; with no cached ggml objects, ~30 s.
golden_regen() {
	local generator=$project/tests/golden/gen/run.sh regen=$work/golden-regen dir file differences
	if [ ! -f "$generator" ] || [ ! -d "$ggml_dir" ] || [ ! -f "$model" ]; then
		printf 'null'
		return 0
	fi
	if ! (cd "$project" && timeout "$golden_timeout_s" bash "$generator" --out "$regen") \
		>"$work/golden.log" 2>&1; then
		{
			printf '### Goldens: `tests/golden/gen/run.sh --out` failed\n\n```\n'
			tail -n 20 "$work/golden.log"
			printf '```\n'
		} >"$work/golden.md"
		printf '0'
		return 0
	fi
	differences=$(
		for dir in ops quant; do
			diff -rq -x README.md "$regen/$dir" "$project/tests/golden/$dir" 2>&1 || true
			for file in "$regen/$dir/README.md" "$project/tests/golden/$dir/README.md"; do
				[ -f "$file" ] || printf '%s is missing\n' "${file#"$work"/}"
			done
			if [ -f "$regen/$dir/README.md" ] && [ -f "$project/tests/golden/$dir/README.md" ] &&
				! cmp -s <(grep -v '^Strata commit: ' "$regen/$dir/README.md") \
					<(grep -v '^Strata commit: ' "$project/tests/golden/$dir/README.md"); then
				printf 'tests/golden/%s/README.md differs from the regenerated one\n' "$dir"
			fi
		done
	)
	if [ -z "$differences" ]; then
		printf '1'
		return 0
	fi
	{
		printf '### Goldens: the committed tree is not what `tests/golden/gen/run.sh` writes\n\n'
		printf 'Run `bash tests/golden/gen/run.sh` and commit its output, or fix the generator.\n\n'
		printf '```\n%s\n```\n' "$(head -n 20 <<<"${differences//"$regen"/<regenerated>}")"
	} >"$work/golden.md"
	printf '0'
}

# citations_bad: how many source citations name lines that are blank or missing (the list goes to
# $work/citations.md), or null without Strata's checkout, where most citations cannot resolve.
citations_bad() {
	local bad
	if [ ! -d "$strata_dir" ]; then
		printf 'null'
		return 0
	fi
	# Inside $(citations_bad), `set -e` is off: a crashed checker would count 0 bad citations.
	if ! bad=$("$here/citations.sh" "$project" "$strata_dir" "$llama_dir" 2>"$work/citations.err"); then
		printf '### Citations: fitness/citations.sh failed\n\n```\n%s\n```\n' \
			"$(tail -n 5 "$work/citations.err")" >"$work/citations.md"
		printf 'null'
		return 0
	fi
	if [ -n "$bad" ]; then
		{
			printf '### Citations that point at no code (advisory)\n\n'
			printf 'Each cites a line that is blank or past the end of every file it can name. '
			printf 'Open the file, and cite the lines that hold what the sentence says.\n\n```\n'
			head -n 30 <<<"$bad"
			printf '```\n'
		} >"$work/citations.md"
	fi
	grep -c . <<<"$bad" || true
}

# symbols_bad: how many backticked names in comments exist in no code of the project, of Strata's
# checkout or of the llama.cpp sources (the list goes to $work/symbols.md), or null without
# Strata's checkout.
symbols_bad() {
	local bad
	if [ ! -d "$strata_dir" ]; then
		printf 'null'
		return 0
	fi
	if ! bad=$("$here/symbols.sh" "$project" "$strata_dir" "$llama_dir" 2>"$work/symbols.err"); then
		printf '### Symbols: fitness/symbols.sh failed\n\n```\n%s\n```\n' \
			"$(tail -n 5 "$work/symbols.err")" >"$work/symbols.md"
		printf 'null'
		return 0
	fi
	if [ -n "$bad" ]; then
		{
			printf '### Cited names that exist nowhere\n\n'
			printf 'Each names, in a comment, a symbol no code of this project or of its '
			printf 'references holds. '
			printf 'Grep the reference for the real name, or drop the name.\n\n```\n'
			head -n 30 <<<"$bad"
			printf '```\n'
		} >"$work/symbols.md"
	fi
	grep -c . <<<"$bad" || true
}

# zig_sources: the Zig files of src/ and tests/, NUL-separated, tracked or new.
zig_sources() {
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- 'src/*.zig' \
		'tests/*.zig')
}

# line_citations: how many `path.ext:N` citations the Zig sources of src/ and tests/ hold.
line_citations() {
	local pattern='[A-Za-z0-9_./-]+\.(c|cc|cpp|h|hpp|zig|py|cu|cuh|sh|metal):[0-9]+'
	zig_sources | (cd "$project" && xargs -0 -r grep -ohE "$pattern" || true) | grep -c . || true
}

# doc_deleted: one `path: N` line per Zig file of src/ and tests/ whose `///` or `//!` lines the
# diff against FITNESS_MUTATION_BASE deletes, and one `path: moved N` line for those that the
# diff adds back verbatim (indentation aside) somewhere in src/ or tests/; empty without a base.
# Each added line answers for one deleted line. T-132's split moved 56 doc lines and deleted none,
# and the old count handed the reviewer 56 deletions to check. New files count once they are
# tracked (`git add -N` does it): an untracked file is not in the diff.
doc_deleted() {
	[ -n "${FITNESS_MUTATION_BASE:-}" ] || return 0
	(cd "$project" && git diff -U0 --no-color "$FITNESS_MUTATION_BASE" -- 'src/*.zig' \
		'tests/*.zig' 2>/dev/null || true) |
		awk 'function text(line) { line = substr(line, 2); sub(/^[ \t]+/, "", line)
				sub(/[ \t]+$/, "", line); return line }
			/^--- a\// { file = substr($0, 7); next }
			/^---/ { file = ""; next }
			/^\+\+\+/ { next }
			/^\+[ \t]*\/\/[\/!]/ { added[text($0)]++; next }
			file != "" && /^-[ \t]*\/\/[\/!]/ { n++; where[n] = file; line[n] = text($0) }
			END {
				for (i = 1; i <= n; i++) {
					if (added[line[i]] > 0) { added[line[i]]--; moved[where[i]]++ }
					else deleted[where[i]]++
				}
				for (f in deleted) printf "%s: %d\n", f, deleted[f]
				for (f in moved) printf "%s: moved %d\n", f, moved[f]
			}' | sort
}

# pub_undocumented: the public declarations under src/ with no `///` doc comment directly above,
# one `path:line: text` per line. An `@import` and a plain alias (`pub const a = b.c;`) are left
# out: their doc is at the declaration they name. Advisory: a comment sweep must not delete a doc
# comment TigerStyle asks for (T-114 lost `Fixture`'s), and no other metric sees one deleted.
pub_undocumented() {
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- 'src/*.zig' |
		xargs -0 -r awk '
			FNR == 1 { doc = 0 }
			/^[ \t]*\/\/\// { doc = 1; next }
			/^[ \t]*pub (const|var|fn|inline fn|extern fn) / {
				alias = $0 ~ /=[ \t]*[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+;[ \t]*(\/\/.*)?$/
				if (!doc && !alias && $0 !~ /@import\(/) {
					text = $0
					sub(/^[ \t]+/, "", text)
					printf "%s:%d: %s\n", FILENAME, FNR, substr(text, 1, 80)
				}
			}
			{ doc = 0 }
		')
}

# comment_ratio: commented non-blank lines over non-blank lines in the Zig sources of src/ and
# tests/, to three decimals. String literals are blanked first, so a `//` inside one is not a
# comment; a `\\` multiline string line is code.
comment_ratio() {
	zig_sources | (cd "$project" && xargs -0 -r cat) | awk '
		/^[[:space:]]*$/ { next }
		{
			lines++
			text = $0
			if (text ~ /^[[:space:]]*\\\\/) next
			gsub(/"([^"\\]|\\.)*"/, "\"\"", text)
			gsub(/\x27([^\x27\\]|\\.)*\x27/, "\x27\x27", text)
			if (index(text, "//") > 0) commented++
		}
		END { if (lines == 0) print "null"; else printf "%.3f\n", commented / lines }
	'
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
	local build_args=()
	[ -f "$project/build.zig" ] && build_args=(--build "$project/build.zig")
	"$analyzer" "${build_args[@]+"${build_args[@]}"}" "${sources[@]+"${sources[@]}"}" \
		>"$work/analysis.json" || die "analyzer failed"

	local fmt_targets=("${sources[@]+"${sources[@]}"}")
	[ -f "$project/build.zig" ] && fmt_targets+=("$project/build.zig")
	local fmt_ok=1 build_ok=0 test_ok=0 test_releasesafe_ok=null
	if [ ${#fmt_targets[@]} -gt 0 ]; then
		zig fmt --check "${fmt_targets[@]}" >"$work/fmt.log" 2>&1 || fmt_ok=0
	else
		: >"$work/fmt.log"
	fi
	if [ -f "$project/build.zig" ]; then
		build_ok=$(run_step build "$work/build.log" zig build)
		test_ok=$(run_step test "$work/test.log" zig build test --summary failures)
		[ "$test_ok" -eq 1 ] && test_releasesafe_ok=$(run_step test-releasesafe \
			"$work/test-releasesafe.log" zig build test -Doptimize=ReleaseSafe --summary failures)
	else
		echo "no build.zig" >"$work/build.log"
		cp "$work/build.log" "$work/test.log"
	fi
	[ -f "$work/test-releasesafe.log" ] || : >"$work/test-releasesafe.log"

	printf '{}\n' >"$work/mutation.json"
	: >"$work/mutation.md"
	local mutation_ok=null # Null where mutation does not apply: no base, or failing tests.
	if [ -n "${FITNESS_MUTATION_BASE:-}" ] && [ "$test_ok" -eq 1 ]; then
		mutation_ok=1
		if ! "$here/mutate.sh" "$project" "$work/mutation" "$FITNESS_MUTATION_BASE" \
			>/dev/null 2>"$work/mutation.err" </dev/null; then
			# A run that cannot finish must fail a gate: its null metrics would pass them all.
			mutation_ok=0
			printf '{}\n' >"$work/mutation.json"
			{
				printf '### Mutation: could not run\n\n```\n'
				tail -n 5 "$work/mutation.err"
				printf '```\n'
			} >"$work/mutation.md"
		fi
	fi

	: >"$work/inspect.md"
	local inspect_real_ok
	inspect_real_ok=$(inspect_real)
	: >"$work/forward.md"
	forward_check
	: >"$work/fuzz.md"
	local fuzz_ok fuzz_edges_count=null
	fuzz_ok=$(fuzz_run)
	[ "$fuzz_ok" = null ] || fuzz_edges_count=$(fuzz_edges)
	: >"$work/golden.md"
	local golden_regen_ok
	golden_regen_ok=$(golden_regen)
	: >"$work/citations.md"
	local citations_bad_count
	citations_bad_count=$(citations_bad)
	: >"$work/symbols.md"
	local symbols_bad_count line_citations_count comment_ratio_value
	symbols_bad_count=$(symbols_bad)
	line_citations_count=$(line_citations)
	comment_ratio_value=$(comment_ratio)
	pub_undocumented >"$work/pub-undocumented.txt"
	doc_deleted >"$work/doc-deleted.txt"
	local doc_lines_deleted=null
	[ -n "${FITNESS_MUTATION_BASE:-}" ] &&
		doc_lines_deleted=$(awk '$2 ~ /^[0-9]+$/ { n += $2 } END { print n + 0 }' \
			"$work/doc-deleted.txt")

	local manifest_hash analyzer_hash
	manifest_hash=$(sha256sum "$manifest" | cut -c 1-12)
	analyzer_hash=$(cat "$here"/analyzer/src/*.zig | sha256sum | cut -c 1-12)

	local dependencies=0
	if [ -f "$project/build.zig.zon" ]; then
		dependencies=$(grep -cE '\.(url|path)[[:space:]]*=' "$project/build.zig.zon" || true)
	fi

	# Each metric's last measured value, not the last row's: a row written without Strata's
	# checkout holds null for the citation metrics, and comparing against it passed the temporal
	# gates with nothing compared (T-119 proposal 1).
	local previous='null'
	if [ -s "$history" ]; then
		previous=$(jq -c -s 'reduce .[].metrics as $m ({}; . + ($m // {} |
			with_entries(select(.value != null))))' "$history")
	fi

	jq -n \
		--slurpfile analysis "$work/analysis.json" \
		--slurpfile manifest "$manifest" \
		--slurpfile mutation "$work/mutation.json" \
		--slurpfile forward "$work/forward.json" \
		--arg manifest_hash "$manifest_hash" --arg analyzer_hash "$analyzer_hash" \
		--argjson previous "$previous" \
		--argjson build_ok "$build_ok" --argjson test_ok "$test_ok" \
		--argjson test_releasesafe_ok "$test_releasesafe_ok" \
		--argjson doc_lines_deleted "$doc_lines_deleted" \
		--rawfile doc_deleted "$work/doc-deleted.txt" \
		--rawfile test_releasesafe_log "$work/test-releasesafe.log" \
		--argjson fmt_ok "$fmt_ok" --argjson dependencies "$dependencies" \
		--argjson inspect_real_ok "$inspect_real_ok" --argjson mutation_ok "$mutation_ok" \
		--argjson fuzz_ok "$fuzz_ok" --argjson fuzz_edges "$fuzz_edges_count" \
		--argjson golden_regen_ok "$golden_regen_ok" --argjson citations_bad "$citations_bad_count" \
		--argjson symbols_bad "$symbols_bad_count" \
		--argjson line_citations "$line_citations_count" \
		--argjson comment_ratio "$comment_ratio_value" \
		--rawfile pub_undocumented "$work/pub-undocumented.txt" \
		--rawfile build_log "$work/build.log" --rawfile test_log "$work/test.log" \
		--rawfile fmt_log "$work/fmt.log" --arg root "$project/" \
		--argjson tail "$log_tail_lines" \
		--argjson strict "$([ "${FITNESS_STRICT:-}" = 1 ] && echo true || echo false)" \
		-f "$here/evaluate.jq" >"$out.json"

	{ jq -r -f "$here/markdown.jq" "$out.json" &&
		cat "$work/inspect.md" "$work/forward.md" "$work/fuzz.md" "$work/golden.md" "$work/citations.md" \
			"$work/symbols.md" "$work/mutation.md"; } |
		tee "$out.md"
	[ "$(jq -r '.pass' "$out.json")" = "true" ]
}

main "$@"
exit $?
