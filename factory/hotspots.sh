#!/usr/bin/env bash
# factory/hotspots.sh: where the product keeps changing (Building Evolutionary Architectures:
# evolvability is measured by how local a change stays). Read-only: git and wc only.
#
#   factory/hotspots.sh report [REPO] [TASKS]   markdown report over the last TASKS merged tasks
#   factory/hotspots.sh areas                   the areas of the paths on stdin, one per line
#
# An area is a product directory (`src/quant`), a module root with the same name
# (`src/quant.zig` is `src/quant`), a test directory (`tests/golden`) or a build file. The report
# has two tables:
#
# - Hotspots: files changed by many recent tasks, weighted by their size now (churn x size, after
#   Tornhill's "code as a crime scene"). The top of the list is where refactoring pays.
# - Change coupling: file pairs in different areas that changed in the same tasks again and
#   again. Two areas that cannot change apart are one area in disguise, or share a missing seam.
#   Sweeps (tasks that touch more than sweep_files_min files) are left out of this table: they
#   change everything at once by design.
set -euo pipefail

product_paths=(src tests bench build.zig build.zig.zon)
sweep_files_min=16
coupling_tasks_min=3
rows_max=10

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
	printf '## Hotspots: churn x size\n\n'
	printf '| file | tasks | lines changed | lines now | score |\n|---|---|---|---|---|\n'
	hotspot_rows "$repo" <<<"$data"
	printf '\n## Change coupling across areas (%s+ tasks together, sweeps left out)\n\n' \
		"$coupling_tasks_min"
	printf '| file | file | tasks together |\n|---|---|---|\n'
	coupling_rows "$repo" <<<"$data"
}

# hotspot_rows REPO: stdin is changes(); files that still exist, changed by 2+ tasks, top first.
hotspot_rows() {
	local repo=$1 file tasks lines size
	awk '{ tasks[$2]++; lines[$2] += $3 } END { for (f in tasks) if (tasks[f] >= 2)
		print f, tasks[f], lines[f] }' |
		while read -r file tasks lines; do
			[ -f "$repo/$file" ] || continue
			size=$(wc -l <"$repo/$file")
			printf '%s %s %s %s %s\n' "$file" "$tasks" "$lines" "$size" "$((tasks * size))"
		done |
		sort -k5,5nr -k1,1 | awk -v n="$rows_max" 'NR <= n' |
		awk '{ printf "| `%s` | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5 }'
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
