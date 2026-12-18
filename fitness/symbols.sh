#!/usr/bin/env bash
# fitness/symbols.sh: the symbol names the product's comments cite that exist nowhere.
#
#   fitness/symbols.sh PROJECT-DIR [REFERENCE-DIR...]
#
# Ported code names its source by file and function (`ggml_compute_forward_rms_norm_f32`), not by
# line number. This checks the names: every identifier written in backticks in a Zig comment under
# src/ or tests/ that holds an underscore (`ggml_sgn`, `build_layer_attn_linear`, `row_bytes`),
# optionally followed by `(`, must appear as a word in the code of the project or of a
# REFERENCE-DIR (Strata's checkout with its ggml, and the llama.cpp sources the M3 and M4
# references were captured from). One that appears nowhere names a symbol that does not exist:
# T-098 shipped `ggml_sign` where the function is `ggml_sgn`.
#
# Only code counts, never prose: a README, a doc or a JSON file that prints a name would certify
# it. T-145's generated `tests/golden/ops/README.md` printed `build_conv_state_at`, a function of a
# reference file absent from the host, and so certified its own citation.
#
# Prints one line per bad name, `SOURCE:LINE<TAB>NAME`, and on stderr `symbols N bad N`. Exits 0.
set -euo pipefail

work=''

source_files() {
	local ref
	for ref in "$@"; do
		[ -d "$ref" ] || continue
		find "$ref" \( -name .git -o -name .venv -o -name node_modules -o -name 'build' -o \
			-name 'build-*' -o -name 'zig-out' -o -name '.zig-cache' \) -prune -o -type f \
			\( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o \
			-name '*.zig' -o -name '*.py' -o -name '*.cu' -o -name '*.cuh' -o -name '*.sh' -o \
			-name '*.metal' \) -print0
	done
}

main() {
	[ $# -ge 1 ] || { printf 'usage: symbols.sh PROJECT-DIR [REFERENCE-DIR...]\n' >&2; exit 2; }
	local project
	project=$(cd "$1" && pwd)
	shift
	work=$(mktemp -d)
	trap 'rm -rf "$work"' EXIT
	source_files "$@" | xargs -0 -r grep -IohE '[A-Za-z_][A-Za-z0-9_]*' 2>/dev/null |
		sort -u >"$work/reference-words" || true
	# Code with the comments stripped, so a name counts as defined only where code holds it.
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- '*.zig') |
		(cd "$project" && xargs -0 -r sed -E 's#//.*##') | grep -ohE '[A-Za-z_][A-Za-z0-9_]*' |
		sort -u >"$work/code-words" || true
	sort -u "$work/code-words" "$work/reference-words" >"$work/known"
	# The product's other code (the C golden generators, its scripts) defines names too, with
	# comments stripped as the Zig's are. Not factory/ or fitness/: run journals quote the very
	# mistakes this looks for.
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- src tests bench) |
		{ grep -zE '\.(c|cc|cpp|h|hpp)$' || true; } |
		(cd "$project" && xargs -0 -r sed -E 's#//.*##') | grep -ohE '[A-Za-z_][A-Za-z0-9_]*' |
		sort -u >>"$work/known" || true
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- src tests bench) |
		{ grep -zE '\.(py|sh)$' || true; } |
		(cd "$project" && xargs -0 -r sed -E 's/(^|[[:space:]])#.*//') |
		grep -ohE '[A-Za-z_][A-Za-z0-9_]*' | sort -u >>"$work/known" || true
	sort -u -o "$work/known" "$work/known"
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- 'src/*.zig' \
		'tests/*.zig' | xargs -0 -r grep -HnE '//' || true) |
		awk '
			{
				# FILE:LINE:text; keep only what follows the first `//`.
				first = index($0, ":"); rest = substr($0, first + 1)
				second = index(rest, ":"); text = substr(rest, second + 1)
				where = substr($0, 1, first) substr(rest, 1, second - 1)
				text = substr(text, index(text, "//"))
				while (match(text, /`[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*(`|\()/)) {
					name = substr(text, RSTART + 1, RLENGTH - 2)
					printf "%s\t%s\n", where, name
					text = substr(text, RSTART + RLENGTH)
				}
			}
		' >"$work/cited"
	awk -F '\t' '
		FNR == NR { known[$0] = 1; next }
		{ total++ }
		!($2 in known) { bad++; print }
		END { printf "symbols %d bad %d\n", total, bad > "/dev/stderr" }
	' "$work/known" "$work/cited"
}

main "$@"
exit $?
