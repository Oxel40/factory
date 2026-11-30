#!/usr/bin/env bash
# factory/hotspots.sh: where the product keeps changing (Building Evolutionary Architectures:
# evolvability is measured by how local a change stays). Read-only: git, and the analyzer for
# complexity (built from this checkout into the state directory).
#
#   factory/hotspots.sh report [REPO] [TASKS]   markdown report over the last TASKS merged tasks
#   factory/hotspots.sh areas                   the areas of the paths on stdin, one per line
#
# An area is a product directory (`src/quant`), a module root with the same name
# (`src/quant.zig` is `src/quant`), a test directory (`tests/golden`) or a build file. The report
# has two tables:
#
# - Hotspots: files changed by 2+ recent tasks, ranked by churn x complexity and placed in
#   Feathers' churn-versus-complexity quadrants ("Getting Empirical about Refactoring"; Tornhill's
#   "code as a crime scene"). Complexity is the analyzer's: one plus the decision points of each
#   function, summed over the file; test blocks are not functions, so a long test file of fixture
#   tables is not complex. A file is complex when one of its functions is above McCabe's limit
#   of 10. Churning and complex is where refactoring pays; churning and simple is a file that
#   grows by addition (a table, a list of bindings), and splitting it moves the churn, not cuts it.
# - Complex but quiet: the most complex files no two recent tasks changed. Leave them alone until
#   a task has to change them.
# - Change coupling: file pairs in different areas that changed in the same tasks again and
#   again. Two areas that cannot change apart are one area in disguise, or share a missing seam.
#   Sweeps (tasks that touch more than sweep_files_min files) are left out of this table: they
#   change everything at once by design.
set -euo pipefail

product_paths=(src tests bench build.zig build.zig.zon)
sweep_files_min=16
coupling_tasks_min=3
rows_max=10
quiet_rows_max=5
fn_complexity_max=10 # McCabe's limit for one function.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
state=${FACTORY_STATE:-$HOME/.local/state/factory}

main() {
	case ${1:-} in
	report) shift && report "$@" ;;
	areas) areas ;;
	*) printf 'usage: %s report [REPO] [TASKS] | areas\n' "$0" >&2 && return 2 ;;
	esac
}

areas() {
	awk -F/ 'NF == 1 { print; next }
		{ second = $2; if (NF == 2) sub(/\.zig$/, "", second); print $1 "/" second }' | sort -u
}

# task_commits REPO TASKS: "<hash> <task id>" for the last TASKS squash merges of tasks. A merge's
# subject is exactly "T-NNN: <title>"; the journal and history commits share the prefix.
task_commits() {
	git -C "$1" log --no-merges --format='%H %s' HEAD |
		awk '$2 ~ /^T-[0-9]+:$/ && $0 !~ /: (run journal and metrics|record fitness history)$/ {
			id = $2; sub(":", "", id); print $1, id }' |
		awk -v n="$2" 'NR <= n'
}

# changes REPO TASKS: "<task id> <path> <lines changed>" for every product file each task changed.
changes() {
	local repo=$1 hash id
	while read -r hash id; do
		git -C "$repo" show --numstat --format= "$hash" -- "${product_paths[@]}" |
			awk -v id="$id" '{ lines = ($1 == "-" ? 0 : $1) + ($2 == "-" ? 0 : $2)
				print id, $3, lines }'
	done < <(task_commits "$repo" "$2")
}

report() {
	local repo=${1:-.} tasks=${2:-20} data counted
	data=$(changes "$repo" "$tasks")
	counted=$(task_commits "$repo" "$tasks" | wc -l)
	printf '# Hotspots over the last %s merged tasks\n\n' "$counted"
	[ -n "$data" ] || { printf 'No product changes.\n' && return 0; }
	local complexity
	complexity=$(complexities "$repo")
	if [ -z "$complexity" ]; then
		printf '_The analyzer did not run: no complexity, so no quadrants._\n\n'
	fi
	printf '## Hotspots: churn x complexity\n\n'
	printf '| file | tasks | lines changed | complexity | max per function | quadrant |\n'
	printf '|---|---|---|---|---|---|\n'
	hotspot_rows "$repo" "$complexity" <<<"$data"
	printf '\n## Complex but quiet (a function above %s; fewer than 2 of these tasks)\n\n' \
		"$fn_complexity_max"
	printf '| file | tasks | complexity | max per function |\n|---|---|---|---|\n'
	quiet_rows "$complexity" <<<"$data"
	printf '\n## Change coupling across areas (%s+ tasks together, sweeps left out)\n\n' \
		"$coupling_tasks_min"
	printf '| file | file | tasks together |\n|---|---|---|\n'
	coupling_rows "$repo" <<<"$data"
}

# complexities REPO: "<path> <complexity> <worst function>" for every Zig file under src/ and
# tests/, most complex first; empty when the analyzer cannot be built or run.
complexities() {
	local repo=$1 prefix=$state/analyzer/hotspots files
	mkdir -p "$prefix" 2>/dev/null || return 0
	(cd "$here/fitness/analyzer" && ZIG_LOCAL_CACHE_DIR=$prefix/cache \
		zig build --prefix "$prefix" >/dev/null 2>&1) || return 0
	files=$(git -C "$repo" ls-files 'src/*.zig' 'tests/*.zig')
	[ -n "$files" ] || return 0
	# shellcheck disable=SC2086 # One argument per path: ls-files paths hold no spaces here.
	(cd "$repo" && "$prefix/bin/analyzer" $files 2>/dev/null) |
		jq -r '.files[] | "\(.path) \(.complexity) \(.complexity_fn_max)"' 2>/dev/null |
		sort -k2,2nr -k1,1 || true
}

# hotspot_rows REPO COMPLEXITY: stdin is changes(); files that still exist, changed by 2+ tasks,
# by churn x complexity. A file with a function above fn_complexity_max is complex.
hotspot_rows() {
	local repo=$1 complexity=$2
	awk -v table="$complexity" -v limit="$fn_complexity_max" '
		BEGIN {
			n = split(table, row, "\n")
			for (i = 1; i <= n; i++) {
				split(row[i], field, " ")
				sum[field[1]] = field[2]; worst[field[1]] = field[3]
			}
		}
		{ tasks[$2]++; lines[$2] += $3 }
		END {
			for (f in tasks) {
				if (tasks[f] < 2) continue
				if (n > 0 && !(f in sum)) continue # Not Zig, or gone.
				c = "?"; w = "?"; q = "?"; weight = lines[f]
				if (n > 0) {
					c = sum[f]; w = worst[f]; weight = c
					q = w + 0 > limit + 0 ? "**refactor**: churning and complex" : "churning, simple"
				}
				printf "%s\t%d\t%d\t%s\t%s\t%s\t%d\n", f, tasks[f], lines[f], c, w, q,
					tasks[f] * weight
			}
		}' |
		while IFS=$'\t' read -r file tasks lines c worst quadrant score; do
			[ -f "$repo/$file" ] && printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
				"$file" "$tasks" "$lines" "$c" "$worst" "$quadrant" "$score"
		done |
		sort -t$'\t' -k7,7nr -k1,1 | awk -v n="$rows_max" 'NR <= n' |
		awk -F'\t' '{ printf "| `%s` | %s | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5, $6 }'
}

# quiet_rows COMPLEXITY: stdin is changes(); the most complex of the files with a function above
# fn_complexity_max that fewer than 2 tasks changed.
quiet_rows() {
	local complexity=$1
	[ -n "$complexity" ] || return 0
	awk -v table="$complexity" -v max="$quiet_rows_max" -v limit="$fn_complexity_max" '
		{ tasks[$2]++ }
		END {
			n = split(table, row, "\n")
			for (i = 1; i <= n && shown < max; i++) {
				split(row[i], field, " ")
				if (field[3] + 0 <= limit + 0 || tasks[field[1]] >= 2) continue
				printf "| `%s` | %d | %s | %s |\n", field[1], tasks[field[1]], field[2], field[3]
				shown++
			}
		}'
}

# coupling_rows REPO: stdin is changes(); pairs of existing files in different areas.
coupling_rows() {
	local repo=$1 rows
	rows=$(awk -v sweep="$sweep_files_min" '
		function area(path,   part, n, second) {
			n = split(path, part, "/")
			if (n == 1) return path
			second = part[2]
			if (n == 2) sub(/\.zig$/, "", second)
			return part[1] "/" second
		}
		{ files[$1] = files[$1] " " $2; count[$1]++ }
		END {
			for (task in files) {
				if (count[task] >= sweep) continue
				n = split(substr(files[task], 2), list, " ")
				for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) {
					if (area(list[i]) == area(list[j])) continue
					a = list[i] < list[j] ? list[i] : list[j]
					b = list[i] < list[j] ? list[j] : list[i]
					together[a " " b]++
				}
			}
			for (pair in together) print pair, together[pair]
		}' | sort -k3,3nr -k1,1 -k2,2)
	awk -v min="$coupling_tasks_min" '$3 >= min' <<<"$rows" |
		while read -r a b n; do
			[ -f "$repo/$a" ] && [ -f "$repo/$b" ] && printf '| `%s` | `%s` | %s |\n' "$a" "$b" "$n"
		done | awk -v n="$rows_max" 'NR <= n'
}

main "$@"
exit $?
