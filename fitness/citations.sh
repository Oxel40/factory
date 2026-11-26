#!/usr/bin/env bash
# fitness/citations.sh: the source citations in the product that point at nothing.
#
#   fitness/citations.sh PROJECT-DIR [REFERENCE-DIR...]
#
# Reads every `path.ext:N` and `path.ext:N-M` citation in the text files under src/, tests/ and
# build.zig (tracked or new), finds the files it can name: the project's own, and those under each
# REFERENCE-DIR (Strata's checkout, with its llama.cpp and ggml). A cited path matches a file whose
# path ends with it, so `qwen4exp.cpp:26` and `src/models/qwen4exp.cpp:26` both resolve.
#
# A citation is bad when every file it can name lacks its lines: N (and M) past the end of the
# file, a blank line at either end, a range whose end comes before its start, or a range that starts
# on a lone closing bracket. That is the class the retros kept finding (T-079 to T-094): a cited
# line that is blank or off the end. Whether the line says what the sentence claims stays a
# reviewer's judgment; this only removes the citations no reader could follow.
#
# Prints one line per bad citation, `SOURCE:LINE<TAB>CITATION<TAB>WHY`, and on stderr the counts
# `citations N bad N unresolved N`. A citation no file matches (a name outside these trees) is
# unresolved, not bad. Exits 0.
set -euo pipefail

work=''
pattern='[A-Za-z0-9_./-]+\.(c|cc|cpp|h|hpp|zig|py|cu|cuh|sh|metal):[0-9]+(-[0-9]+)?'

reference_files() {
	local ref
	for ref in "$@"; do
		[ -d "$ref" ] || continue
		find "$ref" \( -name .git -o -name .venv -o -name node_modules -o -name 'build' -o \
			-name 'build-*' -o -name 'zig-out' -o -name '.zig-cache' \) -prune -o -type f \
			\( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o \
			-name '*.zig' -o -name '*.py' -o -name '*.cu' -o -name '*.cuh' -o -name '*.sh' -o \
			-name '*.metal' \) -print
	done
}

main() {
	[ $# -ge 1 ] || { printf 'usage: citations.sh PROJECT-DIR [REFERENCE-DIR...]\n' >&2; exit 2; }
	local project
	project=$(cd "$1" && pwd)
	shift
	work=$(mktemp -d)
	trap 'rm -rf "$work"' EXIT
	(cd "$project" && git ls-files --cached --others --exclude-standard) |
		sed "s|^|$project/|" >"$work/index"
	reference_files "$@" >>"$work/index"
	(cd "$project" && git ls-files -z --cached --others --exclude-standard -- src tests build.zig |
		xargs -0 -r grep -IHnoE "$pattern" || true) >"$work/citations"
	awk -v root="$project/" '
		function base(path,  b) { b = path; sub(/.*\//, "", b); return b }
		function load(file,  line, n) {
			if (file in lines) return
			n = 0
			while ((getline line < file) > 0) text[file, ++n] = line
			close(file)
			lines[file] = n
		}
		function blank(file, n) { return text[file, n] ~ /^[ \t\r]*$/ }
		# The reason FILE cannot hold lines A..B, or "" when it can.
		function why(file, a, b) {
			load(file)
			if (b > lines[file]) return "past the end of the file (" lines[file] " lines)"
			if (blank(file, a)) return "line " a " is blank"
			if (blank(file, b)) return "line " b " is blank"
			if (a < b && text[file, a] ~ /^[ \t]*[\]})][;,)]*[ \t]*$/)
				return "the range starts on a closing bracket"
			return ""
		}
		FNR == NR { named[base($0)] = named[base($0)] "\n" $0; next }
		{
			# SOURCE:LINE:path:N[-M]; neither path holds a colon.
			split($0, field, ":")
			source = field[1]; sub("^" root, "", source)
			path = field[3]; range = field[4]
			sub(/^(\.\.?\/)+/, "", path)
			a = range; b = range
			if (index(range, "-") > 0) { split(range, ends, "-"); a = ends[1] + 0; b = ends[2] + 0 }
			a += 0; b += 0
			citation = path ":" range
			total++
			count = split(named[base(path)], candidate, "\n")
			reason = ""; matched = 0
			for (i = 2; i <= count; i++) {
				file = candidate[i]
				if (file != path && substr(file, length(file) - length(path)) != "/" path) continue
				matched++
				if (a < 1 || b < a) { reason = "the range ends before it starts"; break }
				reason = why(file, a, b)
				if (reason == "") break
			}
			if (matched == 0) { unresolved++; next }
			if (reason != "") {
				bad++
				printf "%s:%s\t%s\t%s\n", source, field[2], citation, reason
			}
		}
		END { printf "citations %d bad %d unresolved %d\n", total, bad, unresolved > "/dev/stderr" }
	' "$work/index" "$work/citations"
}

main "$@"
exit $?
