#!/usr/bin/env bash
# factory/iterate.sh: one iteration of the factory loop. Started by factory/run.sh, one process
# per iteration, so changes pulled from main (prompts, lessons, this script) apply next time.
#
# Exit codes: 0 worked on a task, 3 idle (nothing to do), 75 temporary problem (retry later), 76
# Strata's engine failed (wait longer). Any other way out is a failure, which run.sh counts.
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

# iterate_exit: the EXIT trap. run.sh reads 3, 75 and 76 as idle, retry later and engine down,
# and only main and engine_abort mean them (ITERATE_STATUS); a failed command that exits with one
# of them (jq exits 3 on a compile error) is a failure, and reports 1.
ITERATE_STATUS=''
iterate_exit() {
	local status=$?
	case $status in
	3 | 75 | 76)
		if [ "$status" != "$ITERATE_STATUS" ]; then
			log "a failed command exited $status, which run.sh would not count as a failure; exiting 1"
			exit 1
		fi
		;;
	esac
	exit "$status"
}

preflight() {
	local cmd
	for cmd in git jq awk curl zig pi guard bwrap setsid sha256sum timeout systemd-run; do
		command -v "$cmd" >/dev/null || die "missing command: $cmd"
	done
	systemd-run --user --scope --quiet --collect -p MemoryMax="$AGENT_MEMORY_MAX" true ||
		die "cannot start a memory-capped user scope (systemd-run --user --scope)"
	if online && [ ! -f "$FACTORY_DEPLOY_KEY" ]; then
		die "no deploy key at $FACTORY_DEPLOY_KEY (run factory/setup-host.sh)"
	fi
	hidden_check
	scratch_clean
	disk_check
	if ! strata_curl -fsS -m 10 "$STRATA_URL/models" >/dev/null; then
		log "Strata is not reachable at $STRATA_URL"
		return 75
	fi
	if [ -f "$FACTORY_STATE/engine-down" ] && ! engine_probe; then
		log "Strata still fails a one-line request; waiting ${ENGINE_SLEEP_S}s"
		return 76
	fi
	build_analyzer || die "the fitness analyzer does not build or fails its tests"
	if ! remote_reachable; then
		log "origin is not reachable; retrying later"
		return 75
	fi
}

# A crash can leave a task in-progress. run.sh holds the only lock, so nothing else owns it.
reset_stale() {
	local id
	for id in $(backlog_ids_with_status in-progress); do
		log "resetting stale in-progress task $id to todo"
		backlog_set_status "$id" todo
		resume_guidance "$id" "an orchestrator failure"
	done
	main_commit "factory: reset stale in-progress tasks" BACKLOG.md
}

# resume_guidance ID CAUSE: stage a note in the task's guidance that points its next attempt at
# the product changes of the stopped one, when its newest branch holds any. The caller commits.
resume_guidance() {
	local id=$1 note guidance=factory/runs/$1/guidance.md
	note=$(resume_note "$id" "$2" || true)
	[ -n "$note" ] || return 0
	mkdir -p "$FACTORY_HOME/factory/runs/$id"
	printf '%s\n\n' "$note" >>"$FACTORY_HOME/$guidance"
	g -C "$FACTORY_HOME" add -- "$guidance"
	log "$id: its last attempt's product changes are on a branch; the next one starts from them"
}

# resume_note ID CAUSE: guidance pointing the next attempt at the product changes of the stopped
# one, or nothing when its newest branch holds none. A stop that is not the work's failure must
# not cost the work: T-135 lost two attempts to a full disk and T-136 lost three rounds (1203
# lines, gates passing) to a Strata abort, and each restart began from an empty worktree. The
# branch is local after a crash, and only on origin after an engine fault deletes the local one.
resume_note() {
	local id=$1 cause=$2 branch base files
	branch=$(g -C "$FACTORY_HOME" for-each-ref --format='%(refname:short)' \
		"refs/heads/factory/$id-*" "refs/remotes/origin/factory/$id-*" |
		awk -F/ '{ print $NF "\t" $0 }' | sort -k1,1 -k2,2r | tail -n 1 | cut -f 2)
	[ -n "$branch" ] || return 0
	base=$(g -C "$FACTORY_HOME" merge-base HEAD "$branch") || return 0
	files=$(g -C "$FACTORY_HOME" diff --name-only "$base" "$branch" -- \
		src tests bench build.zig build.zig.zon | wc -l)
	[ "$files" -gt 0 ] || return 0
	printf '## Resumed after %s (%s)\n\n' "$cause" "$(date -u +%F)"
	printf 'The attempt on branch `%s` stopped on %s, not on its work. ' "$branch" "$cause"
	printf 'Its product changes (%s files) are still there. Start from them, then check them as ' \
		"$files"
	printf 'your own: main may have moved, and the last round may be unfinished.\n\n```sh\n'
	printf 'git diff %s %s -- src tests bench build.zig build.zig.zon | git apply\n' \
		"${base:0:12}" "$branch"
	printf 'git show %s:factory/runs/%s/  # its plan, reports and feedback\n```\n\n' "$branch" "$id"
}

# Questions live in factory/questions/<task>.md. A human writes the answer under "## Answer" and
# pushes to main; on the next iteration the answer becomes guidance and the task is queued again.
process_answers() {
	local file id guidance
	for file in "$FACTORY_HOME"/factory/questions/T-*.md; do
		[ -f "$file" ] || continue
		grep -q '^status: open' "$file" || continue
		[ -n "$(question_answer "$file")" ] || continue
		id=$(basename "$file" .md)
		guidance=factory/runs/$id/guidance.md
		mkdir -p "$FACTORY_HOME/factory/runs/$id"
		{
			printf '## Guidance received %s\n\n' "$(date -u +%F)"
			sed -e '/^status: /d' -e '/^<!-- answer below/d' -e 's/^#/###/' "$file"
			printf '\n'
		} >>"$FACTORY_HOME/$guidance"
		sed -i 's/^status: open$/status: answered/' "$file"
		[ "$(backlog_status "$id")" = blocked ] && backlog_set_status "$id" todo
		main_commit "factory: guidance for $id" "$guidance" "factory/questions/$id.md" BACKLOG.md
		log "guidance for $id received; queued again"
		notify "Guidance received for $id" "Queued again with your answer." low
	done
}

# question_answer FILE: the non-empty, non-comment text under "## Answer".
question_answer() {
	awk '/^## Answer[[:space:]]*$/ { on = 1; next } on' "$1" |
		grep -v '^[[:space:]]*<!--.*-->[[:space:]]*$' | grep -v '^[[:space:]]*$' || true
}

# ---------------------------------------------------------------------------------------------
# Per-task state. One task per iteration, so plain globals are the simplest correct choice.

ID='' TITLE='' STAMP='' RUN_REL='' WT='' BRANCH='' BASE=''
OUTCOME='' REASON='' ROUNDS=0 QUESTION_FILE='' VERDICT=''
SECONDS_IMPLEMENTER=0 SECONDS_EVALUATOR=0 PLAN_PROBLEMS=null
SECONDS_BUILDER=0 COMPACTIONS_BUILDER=0
COMPACTIONS_IMPLEMENTER=0 COMPACTIONS_EVALUATOR=0
FITNESS_FAIL_ROUNDS=0 REVISE_ROUNDS=0 VIOLATIONS=0 STALLS=0 TIMEOUTS=0 FIRST_ROUND_PASS=false
IMPLEMENTED=true IMPLEMENTER_RETRIES=0 EMPTY_ROUNDS=0

# note MESSAGE: log it and keep it in the run journal, which the retro reads.
note() {
	log "$*"
	printf -- '- %s %s\n' "$(date -u +%TZ)" "$*" >>"$WT/$RUN_REL/orchestrator.md"
}

task_start() {
	ID=$1
	FACTORY_TASK=$ID
	TITLE=$(backlog_title "$ID")
	STAMP=$(date -u +%Y%m%dT%H%M%SZ)
	RUN_REL=factory/runs/$ID/$STAMP
	BRANCH=factory/$ID-$STAMP
	backlog_set_status "$ID" in-progress
	main_commit "factory: start $ID" BACKLOG.md
	WT=$(worktree_create "$ID" "$BRANCH")
	BASE=$(g -C "$WT" rev-parse HEAD)
	mkdir -p "$WT/$RUN_REL"
	backlog_task "$ID" >"$WT/$RUN_REL/task.md"
	note "started $ID: $TITLE (branch $BRANCH, base ${BASE:0:12})"
	notify "Started $ID" "$TITLE"
	status_update "Building $ID: $TITLE"
}

earlier_attempts() {
	local dir
	for dir in "$WT/factory/runs/$ID"/*/; do
		[ -d "$dir" ] || continue
		[ "${dir%/}" = "$WT/$RUN_REL" ] && continue
		printf -- '- %s (read its retro.md first)\n' "${dir#"$WT"/}"
	done
}

# plan_problems PLAN: what makes a plan incomplete as a document, one problem per line; empty when
# it is whole. The tail of a plan is generated last and dies first at an output limit: T-032 lost
# §5.2-§9, T-034 ended at an empty appendix heading, and T-036 filed its appendix under the next
# heading and never wrote the §11.2-§11.4 that it cites. T-035 predicted metrics under names the
# analyzer does not measure, which records null.
# A plan cut off at its end is reported as such, with every section it cites but never wrote on
# one line: T-052's three separate "cites §10.N" lines read as citation typos, and its retry went
# off to re-measure instead of writing the missing sections.
# The builder's contract allows no code appendices (the planner pipeline's, retired 2026-12-18), so
# an Appendix heading is a problem of its own.
plan_problems() {
	local plan=$1 prediction known unknown first
	first=$(grep -m 1 -v '^[[:space:]]*$' "$plan" || true)
	# A NEEDS_GUIDANCE file is a list of questions, not a plan.
	[[ $first == *NEEDS_GUIDANCE* ]] && return 0
	LC_ALL=C awk '
		function placeholder_check() {
			if (section != "" && body > 0 && real == 0) print "placeholder section: `" section "`"
		}
		/^[ \t]*```/ { pending = ""; fence = !fence; body++; real++; next }
		fence { next }
		/^#+[ \t]/ {
			level = match($0, /[^#]/) - 1
			if (pending != "" && level <= pending_level) print "empty section: `" pending "`"
			placeholder_check()
			pending = $0
			pending_level = level
			last = $0
			section = $0
			body = 0
			real = 0
			# The task title the contract puts first is a heading followed by the first section.
			if ($0 ~ /^#+[ \t]+T-[0-9]+:/) { pending = ""; section = "" }
			title = $0
			sub(/^#+[ \t]+(§)?/, "", title)
			if (match(title, /^[0-9]+(\.[0-9]+)*/)) have[substr(title, 1, RLENGTH)] = 1
			if (title ~ /^Appendix [A-Z0-9]+/)
				print "a code appendix (`" $0 "`): the plan is prose, the code is in the tree"
			next
		}
		/[^ \t]/ {
			pending = ""
			body++
			# T-040 attempt 2 shipped §2-§9 with bodies of "- draft": text, but no plan.
			line = tolower($0)
			if (line !~ /^[ \t]*([-*][ \t]*)?(draft|tbd|todo|\(?filled in below\)?|\.\.\.)[ \t.:]*$/) real++
		}
		{
			rest = $0
			while (match(rest, /§[0-9]+(\.[0-9]+)*/)) {
				cited[substr(rest, RSTART + 2, RLENGTH - 2)] = 1
				rest = substr(rest, RSTART + RLENGTH)
			}
		}
		END {
			placeholder_check()
			if (fence) print "the plan is cut off inside a code block under `" last "`"
			else if (pending != "") print "the plan is cut off: its last heading `" pending "` has no body"
			for (number = 1; number <= 9; number++) {
				if (!(number in have)) print "missing §" number
			}
			for (number in cited) {
				if (!(number in have)) print "missing §" number
			}
		}' "$plan" | sort -uV | awk '
		/^missing §/ { missing = missing (missing == "" ? "" : ", ") substr($0, 9); next }
		{ print }
		END { if (missing != "") print "sections that have no heading: " missing }'
	if ! grep -q '^```fitness-prediction' "$plan"; then
		printf 'no ```fitness-prediction block\n'
		return 0
	fi
	prediction=$(plan_prediction "$plan")
	if [ "$prediction" = null ] || [ "$prediction" = '{}' ]; then
		printf 'the ```fitness-prediction block is not a JSON object of numbers\n'
		return 0
	fi
	prediction_problems "$plan" "$prediction"
	# A metric the manifest has just gained is not in the history until a task merges with it: T-115
	# lost a whole plan over `pub_undocumented`. Nor is one the analyzer has just gained, which no
	# manifest function reads yet: T-135's one plan problem was `density_asserts`, a field of the
	# analyzer's `Summary` that the round's own fitness.json held. So that struct's fields count too.
	known=$( { tail -n 1 "$WT/fitness/history.jsonl" | jq -c '.metrics | keys'
		jq -c '[.functions[].metric]' "$WT/fitness/manifest.json"
		awk '/^const Summary = struct/ { inside = 1; next } inside && /^};/ { exit }
			inside && match($0, /^[ \t]+[a-z_0-9]+:/) {
				name = substr($0, RSTART, RLENGTH - 1); gsub(/[ \t]/, "", name); print name }' \
			"$WT/fitness/analyzer/src/main.zig" | jq -Rsc 'split("\n") | map(select(. != ""))'
		} 2>/dev/null | jq -sc 'add | unique' 2>/dev/null || true)
	[ -n "$known" ] && [ "$known" != null ] || return 0
	unknown=$(jq -r --argjson known "$known" 'keys - $known | join(", ")' <<<"$prediction")
	[ -z "$unknown" ] && return 0
	printf 'fitness-prediction keys that the analyzer does not measure: %s ' "$unknown"
	printf '(it measures: %s)\n' "$(jq -r 'join(", ")' <<<"$known")"
}

# prediction_problems PLAN PREDICTION: a `fitness-prediction` block that was not measured. The
# base tree's metrics are the last row of fitness/history.jsonl (every merge appends one), and one
# task moves a count by far less than a quarter of it. T-098's block predicted `loc` 7199 for a
# 27,735-line base, remembered from another task; T-111's predicted `functions` 690 and `asserts`
# 143 against 406 and 684, and the plan-vs-actual signal for both tasks became noise. The slack
# of 20 leaves small counts and the 0/1 and ratio metrics alone. A metric of the task's diff
# (`doc_lines_deleted`, the mutation counts) is the previous task's number in the history, not a
# state of the tree, so it is left out (T-102's one plan problem was such a false alarm).
#
# A block whose every number equals the base tree's predicts no change at all: T-134's builder
# answered a hedge warning by pasting the base row, and no single number was far enough off to show.
prediction_problems() {
	local plan=$1 prediction=$2 base metric predicted actual
	base=$(tail -n 1 "$WT/fitness/history.jsonl" | jq -c '.metrics' 2>/dev/null || true)
	if [ -n "$base" ] && [ "$base" != null ]; then
		if jq -e --argjson base "$base" '[to_entries[] | select(($base[.key] | type) == "number")]
			| length >= 5 and all(.value == $base[.key])' <<<"$prediction" >/dev/null; then
			printf 'every number in the fitness-prediction block equals the base tree'"'"'s (the last '
			printf 'row of fitness/history.jsonl): run fitness/run.sh on your change, and paste what it '
			printf 'prints\n'
		fi
		jq -r --argjson base "$base" 'to_entries[] | .key as $k | .value as $p
			| select($k | test("^(doc_lines_deleted|mutants_|mutation_)") | not)
			| ($base[$k]) as $a | select(($a | type) == "number")
			| select(($p - $a | fabs) > ([$a / 4, 20] | max))
			| "\($k)\t\($p)\t\($a)"' <<<"$prediction" |
			while IFS=$'\t' read -r metric predicted actual; do
				printf 'fitness-prediction `%s` %s is far from the base tree'"'"'s %s: ' \
					"$metric" "$predicted" "$actual"
				printf 'paste it from the fitness/run.sh JSON of your change\n'
			done
	fi
	# The hedge sits on the block's own lines or the three above it; elsewhere in §8 a line may
	# fairly say a metric such as `fuzz_edges` is not measured, and so may a table row above the
	# block (T-134's §8 risk column: "the C generator is not measured").
	if awk '/^```fitness-prediction/ { if (recent ~ /not measured/) found = 1; inside = 1; next }
		inside && /^```/ { inside = 0 }
		inside && tolower($0) ~ /not measured/ { found = 1 }
		{ line = ($0 ~ /^[[:space:]]*\|/) ? "" : tolower($0)
		  recent = previous2 " " previous1 " " line; previous2 = previous1; previous1 = line }
		END { exit !found }' "$plan"; then
		printf 'the fitness-prediction block says it is "not measured": run fitness/run.sh on your '
		printf 'change, and paste the numbers\n'
	fi
}

# plan_named_line PLAN: the plan's second non-blank line, where it copies task.md's first line.
plan_named_line() {
	local named
	named=$(grep -v '^[[:space:]]*$' "$1" 2>/dev/null | sed -n 2p || true)
	printf '%s\n' "${named%"${named##*[![:space:]]}"}"
}

# plan_names_task PLAN: whether the plan names the task it was handed, by its id. The title is
# not compared: T-038's attempt 1 lost a complete 733-line plan to a trailing period.
plan_names_task() {
	local named
	named=$(plan_named_line "$1")
	[[ $named =~ ^#+[[:space:]]+(T-[0-9]+): ]] && [ "${BASH_REMATCH[1]}" = "$ID" ]
}

# task_agent ARGS...: run_agent for a role that works on the task (not the retro, which runs after
# the outcome is recorded). An engine fault says nothing about the task, so it must not use up the
# task's retries and rounds: see engine_abort.
task_agent() {
	local status=0
	run_agent "$@" || status=$?
	if [ "$status" -eq 0 ]; then
		engine_recovered
		return 0
	fi
	# engine_fault may probe Strata, and pause.sh unloads Strata only once nothing uses it: the probe
	# counts as an agent, and a pause requested meanwhile is waited out first. Before this, a pause
	# during the probe unloaded Strata under it, and the failed probe requeued the task.
	touch "$FACTORY_STATE/agent-running"
	pause_wait "before the engine check after the $1 of $ID"
	if engine_fault; then
		engine_abort "$1"
	fi
	rm -f "$FACTORY_STATE/agent-running"
	return "$status"
}

# engine_abort ROLE: Strata failed under ROLE. Requeue the task with no journal, metrics row,
# question or retro, and exit 76 so run.sh waits ENGINE_SLEEP_S. The work so far is pushed to the
# branch, and the task's guidance tells its next attempt to start from it.
engine_abort() {
	local marker=$FACTORY_STATE/engine-down task='' count=0 cause
	cause=$(agent_last_line)
	[ -f "$marker" ] && read -r task count <"$marker"
	[ "$task" = "$ID" ] || count=0
	count=$((count + 1))
	printf '%s %s\n' "$ID" "$count" >"$marker"
	log "$1: Strata engine fault ($cause); requeueing $ID (fault $count in a row)"
	worktree_commit "$WT" "$ID: work so far (Strata engine fault under the $1)"
	branch_push
	worktree_remove "$WT"
	if online; then
		g -C "$FACTORY_HOME" branch -D "$BRANCH" >/dev/null 2>&1 || true
	fi
	backlog_set_status "$ID" todo
	resume_guidance "$ID" "a Strata engine fault"
	main_commit "factory: $ID requeued (Strata engine fault under the $1)" BACKLOG.md
	status_update "Waiting for Strata: engine fault $count in a row under the $1 of $ID ($cause)."
	[ "$count" -lt "$ENGINE_ABORTS_MAX" ] ||
		die "Strata failed under $ID $count times in a row: $cause (log: $AGENT_LOG)"
	[ "$count" -eq 1 ] && notify "Strata engine fault" \
		"Under the $1 of $ID: $cause. $ID is requeued; retrying in ${ENGINE_SLEEP_S}s." high
	ITERATE_STATUS=76
	exit 76
}

# engine_recovered: a task agent succeeded, so a recorded engine fault is over.
engine_recovered() {
	[ -f "$FACTORY_STATE/engine-down" ] || return 0
	rm -f "$FACTORY_STATE/engine-down"
	log "Strata works again"
	notify "Strata works again" "$ID is under way." low
}

# status_words STATUS: what a run_agent status means, for the journal.
status_words() {
	case $1 in
	1) printf 'exited on its own: %s' "$(agent_last_line)" ;;
	2) printf 'timed out' ;;
	3) printf 'idle for %s s' "$STALL_S" ;;
	*) printf 'status %s' "$1" ;;
	esac
}

# Task branches are pushed after every step, so work in progress is visible on GitHub.
branch_push() {
	online || return 0
	g -C "$WT" push --quiet -u origin "$BRANCH" || log "could not push $BRANCH"
}

# ---------------------------------------------------------------------------------------------
# Rounds: implement, enforce paths, measure fitness, then (only if the gates pass) evaluate.

# prompt_implementer ROUND [RETRY]: RETRY, when set, says why the previous attempt failed.
prompt_implementer() {
	local round=$1 retry=${2:-} file=$FACTORY_STATE/prompts/$ID-implementer-$1.md
	{
		printf '# Task %s, round %s of %s: implement the plan\n\n' "$ID" "$round" "$ROUNDS_MAX"
		[ -n "$retry" ] && printf '**This is a retry.** %s\n\n' "$retry"
		printf 'Read:\n\n'
		printf -- '- `%s/task.md` and `%s/plan.md`\n' "$RUN_REL" "$RUN_REL"
		if [ "$round" -gt 1 ]; then
			printf -- '- `%s/round-%s/feedback.md`: what must change. ' "$RUN_REL" "$((round - 1))"
			printf 'Address every item. Your earlier work is already in the tree.\n'
		fi
		printf -- '- `AGENTS.md` and `docs/TIGER_STYLE.md`\n\n'
		prompt_checks "$round" "$TIMEOUT_IMPLEMENTER_S"
	} >"$file"
	printf '%s\n' "$file"
}

# prompt_checks ROUND TIMEOUT_S: the end of a round-N prompt for the role that writes the change:
# its paths, its clock, the checks before its report, and the report itself. The implementer's
# and the builder's prompts share it, so they cannot drift apart.
prompt_checks() {
	local round=$1 timeout_s=$2
	printf 'You may change only `src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon`'
	[ "$round" -eq 1 ] && printf ' and `%s/plan.md`' "$RUN_REL"
	printf '. Anything else is reverted automatically before fitness runs.\n\n'
	# T-059 proposal 1: three rounds in ten ran into the cap mid-edit, with a green run.sh behind
	# them and no report.
	printf 'You have %s s. Stop editing by %s s at the latest: the checks below and the report ' \
		"$timeout_s" "$(edit_deadline_s "$timeout_s")"
	printf 'need the rest, and at the cap you are stopped without a report.\n\n'
	printf 'Check your work before you report:\n\n```sh\nzig build && zig build test\n'
	printf 'zig fmt src build.zig\n%s/fitness/run.sh . "$TMPDIR/fitness"\n```\n\n' "$FACTORY_HOME"
	printf 'Every fitness gate must pass; the table names what fails and where.\n\n'
	# Mutants only: a second whole fitness/run.sh also re-runs the fuzz step and the real-model
	# check (T-050 proposal 3). Its budget keeps it under STALL_S: the watchdog sees no progress
	# while one command runs. The round's own run has the full budget.
	printf 'Once they pass, plant mutants on every line you changed since the task began, '
	printf 'one `zig build test` each, for at most %s s:\n\n```sh\n' "$((STALL_S * 2 / 3))"
	printf 'MUTATION_JOBS=2 MUTATION_BUDGET_S=%s timeout %s %s/fitness/mutate.sh . "$TMPDIR/mutation" %s\n```\n\n' \
		"$((STALL_S * 2 / 3))" "$((STALL_S - 60))" "$FACTORY_HOME" "$BASE"
	printf 'When it says only some ran, run it again with the `MUTANTS_OFFSET=` it names, '
	printf 'until every mutant has run. '
	printf 'Kill every survivor it lists, or claim a true equivalent as its report says. '
	printf 'The round runs the same check after your report, with every mutant.\n\n'
	printf 'Last action: write your report to `%s/round-%s/implementer.md`, ' "$RUN_REL" "$round"
	printf 'then stop. You are stopped shortly after it appears, so write it only when done.\n'
}

# prompt_builder [RETRY]: round 1 of the builder pipeline. RETRY, when set, says why the previous
# attempt failed.
prompt_builder() {
	local retry=${1:-} file=$FACTORY_STATE/prompts/$ID-builder-1.md earlier
	earlier=$(earlier_attempts)
	{
		printf '# Task %s, round 1 of %s: plan and build the change\n\n' "$ID" "$ROUNDS_MAX"
		[ -n "$retry" ] && printf '**This is a retry.** %s\n\n' "$retry"
		printf 'Read, in this order:\n\n'
		printf -- '1. `%s/task.md`: the task, as written in BACKLOG.md.\n' "$RUN_REL"
		if [ -f "$WT/factory/runs/$ID/guidance.md" ]; then
			printf -- '2. `factory/runs/%s/guidance.md`: answers from the human. ' "$ID"
			printf 'They override the task text where they conflict.\n'
		fi
		printf -- '3. `AGENTS.md`, `docs/TIGER_STYLE.md`, `fitness/manifest.json`.\n'
		printf -- '4. The existing code under `src/` that the task touches.\n\n'
		[ -n "$earlier" ] && printf 'Earlier attempts at this task:\n%s\n\n' "$earlier"
		printf 'First write the plan to `%s/plan.md`, in the format of your contract and ' "$RUN_REL"
		printf 'without code appendices, before your first build. The evaluator reviews your change '
		printf 'against it, and the implementer of any later round works from it. Then build the '
		printf 'change in this worktree and check it.\n\n'
		prompt_checks 1 "$TIMEOUT_BUILDER_S"
	} >"$file"
	printf '%s\n' "$file"
}

# deviation_problems REPORT: what the report's `## Deviations` section claims of the plan and the
# plan does not hold, one per line. Evaluators kept finding these by hand (T-102: four deviations;
# T-135: two of five; T-103: an "Appendix C" and a "type gate" the plan never had, which a whole
# round chased), so the evaluator is now handed them:
# - a quoted phrase of three words or more that the text just before it gives to the plan (`plan`
#   or a `§N` within 80 characters) and that is in none of task.md, plan.md and the earlier
#   rounds' feedback.md, with whitespace, line breaks and backticks aside. A quote of anything
#   else (a check the implementer tried, a test name) is not the plan's to hold. A code span that
#   holds a double quote is code, not a quote; curly quotes count as straight ones, and an
#   ellipsis splits a quote in parts;
# - a `§N` or `Appendix X` that no line of the plan starts;
# - a `plan.md:N` past the plan's end, or on a blank line.
# Code blocks are left out: they quote the tree, not the plan.
deviation_problems() {
	local report=$1 corpus quote plan=$WT/$RUN_REL/plan.md line_count cited at
	[ -f "$report" ] && [ -f "$plan" ] || return 0
	corpus=$(cat "$WT/$RUN_REL/task.md" "$plan" "$WT/$RUN_REL"/round-*/feedback.md 2>/dev/null |
		tr -s '[:space:]' ' ' | sed -e 's/“/"/g; s/”/"/g' | tr -d '`')
	local section
	section=$(awk '
		/^#+[ \t]/ { inside = (tolower($0) ~ /deviation/); next }
		/^[ \t]*```/ { fence = !fence; next }
		inside && !fence { print }' "$report")
	[ -n "$section" ] || return 0
	tr -s '[:space:]' ' ' <<<"$section" | sed -e 's/“/"/g; s/”/"/g' |
		sed -E 's/`[^`]*"[^`]*`//g; s/`//g' |
		grep -oE '(plan|§[0-9])[^"]{0,80}"[^"]{8,300}"' |
		sed -E 's/^[^"]*"//; s/"$//; s/(…|\.\.\.)/\n/g' | sed -E 's/^ +//; s/ +$//' |
		while IFS= read -r quote; do
			[ "$(wc -w <<<"$quote")" -ge 3 ] || continue
			grep -qF -- "$quote" <<<"$corpus" && continue
			printf 'Deviations give the plan the words "%s", which are in none of task.md, ' "$quote"
			printf 'plan.md and the earlier feedback\n'
		done
	# A section is a line that starts with its number, under a heading or bare (a builder's plan
	# writes `1. Goal`); a `§N.M` counts when `§N` exists, as plans number few subsections.
	grep -oE '§[0-9]+|Appendix [A-Z0-9]+' <<<"$section" | sort -u |
		while IFS= read -r cited; do
			if [[ $cited == §* ]]; then
				grep -qE "^(#+[ \t]+)?(§)?${cited#§}([^0-9]|$)" "$plan" && continue
			else
				grep -qE "^(#+[ \t]+)?$cited([^A-Z0-9]|$)" "$plan" && continue
			fi
			printf 'Deviations cite %s, which no line of plan.md starts\n' "$cited"
		done
	line_count=$(wc -l <"$plan")
	grep -oE 'plan\.md:[0-9]+' <<<"$section" | sort -u |
		while IFS= read -r cited; do
			at=${cited#plan.md:}
			if [ "$at" -gt "$line_count" ]; then
				printf 'Deviations cite %s, past the end of plan.md (%s lines)\n' "$cited" "$line_count"
			elif ! sed -n "${at}p" "$plan" | grep -q '[^[:space:]]'; then
				printf 'Deviations cite %s, a blank line\n' "$cited"
			fi
		done
}

# prompt_evaluator ROUND [RETRY]: RETRY, when set, says why the previous attempt wrote no verdict.
prompt_evaluator() {
	local round=$1 retry=${2:-} file=$FACTORY_STATE/prompts/$ID-evaluator-$1.md dir=$RUN_REL/round-$1
	{
		printf '# Task %s, round %s of %s: evaluate the change\n\n' "$ID" "$round" "$ROUNDS_MAX"
		[ -n "$retry" ] && printf '**This is a retry.** %s\n\n' "$retry"
		printf 'All fitness gates passed: `%s/fitness.md`.\n\nRead:\n\n' "$dir"
		printf -- '- `%s/task.md`, `%s/plan.md`, `%s/implementer.md`\n' "$RUN_REL" "$RUN_REL" "$dir"
		if [ "$round" -gt 1 ]; then
			printf -- '- `%s/round-%s/feedback.md`: ' "$RUN_REL" "$((round - 1))"
			printf 'check that every item was addressed.\n'
		fi
		if [ -f "$WT/$dir/violations.txt" ]; then
			printf -- '- `%s/violations.txt`: changes outside the allowed paths, already ' "$dir"
			printf 'reverted. Judge whether the change still works without them.\n'
		fi
		local deviations
		deviations=$(deviation_problems "$WT/$dir/implementer.md")
		if [ -n "$deviations" ]; then
			printf -- '- A mechanical check of `%s/implementer.md`'"'"'s Deviations found claims ' "$dir"
			printf 'about the plan that the plan does not hold. Check each one, and treat a false one '
			printf 'as the evaluator prompt says:

'
			sed 's/^/  - /' <<<"$deviations"
			printf '
'
		fi
		printf -- '- `docs/TIGER_STYLE.md`\n\nThe change under review:\n\n'
		printf '```sh\ngit diff %s -- src tests bench build.zig build.zig.zon\n```\n\n' "$BASE"
		printf 'Write your verdict to `%s/evaluation.md`, then stop.\n' "$dir"
	} >"$file"
	printf '%s\n' "$file"
}

# implement_step ROUND: sets IMPLEMENTED=false when the implementer neither wrote its report nor
# changed a product file, twice. T-034's round 1 implementer ended 75 s in with a reply that made
# no tool call, and the gates and a full evaluator pass then ran over an unchanged tree. Not called
# in $(...), so its counters survive.
implement_step() {
	local round=$1 dir=$RUN_REL/round-$1 attempt started status violations retry='' spent
	local role=implementer timeout_s=$TIMEOUT_IMPLEMENTER_S prompt
	if [ "$round" -eq 1 ]; then
		role=builder timeout_s=$TIMEOUT_BUILDER_S
	fi
	IMPLEMENTED=true
	for attempt in 1 2; do
		started=$SECONDS
		status=0
		if [ "$role" = builder ]; then
			prompt=$(prompt_builder "$retry")
		else
			prompt=$(prompt_implementer "$round" "$retry")
		fi
		AGENT_NUDGE_S=$(edit_deadline_s "$timeout_s") AGENT_NUDGE_FN=edit_deadline_nudge
		task_agent "$role" "$WT" "$WT/$dir/implementer.md" "$timeout_s" write "$prompt" ||
			status=$?
		AGENT_NUDGE_S='' AGENT_NUDGE_FN=''
		spent=$((SECONDS - started - AGENT_PAUSED_S))
		if [ "$role" = builder ]; then
			SECONDS_BUILDER=$((SECONDS_BUILDER + spent))
		else
			SECONDS_IMPLEMENTER=$((SECONDS_IMPLEMENTER + spent))
		fi
		# Enforce before any note: note() appends to the run journal in this worktree, and a journal
		# line written first would be reverted as the implementer's violation and fail the round.
		enforce_paths "$role" "$WT" "$dir/implementer.md" >"$FACTORY_STATE/tmp/$ID-violations"
		violations=$(cat "$FACTORY_STATE/tmp/$ID-violations")
		case $status in
		0) ;;
		2) TIMEOUTS=$((TIMEOUTS + 1)) && note "round $round: $role timed out" ;;
		3)
			STALLS=$((STALLS + 1))
			note "round $round: $role idle for ${STALL_S} s, stopped; evaluating its diff"
			;;
		*) note "round $round: $role exited without a report ($(status_words "$status"))" ;;
		esac
		if [ -n "$violations" ]; then
			VIOLATIONS=$((VIOLATIONS + 1))
			printf '%s\n' "$violations" >"$WT/$dir/violations.txt"
			note "round $round: reverted changes outside the allowed paths: ${violations//$'\n'/, }"
		fi
		[ -s "$WT/$dir/implementer.md" ] && return 0
		product_changed && return 0
		note "round $round: $role attempt $attempt changed nothing (status $status, ${spent} s)"
		[ "$attempt" -eq 2 ] && break
		IMPLEMENTER_RETRIES=$((IMPLEMENTER_RETRIES + 1))
		# The journal lines above are not the next attempt's to answer for.
		worktree_commit "$WT" "$ID: round $round, $role attempt $attempt changed nothing"
		retry=$(printf 'Attempt %s ended after %s s without a report and without changing ' \
			"$attempt" "$spent")
		retry+='a product file. Every turn must end in a tool call until the report is written: a '
		retry+='reply with no tool call ends your session.'
	done
	IMPLEMENTED=false
}

# edit_deadline_s TIMEOUT_S: the second at which the role that writes the change must stop
# editing. Its prompt states it (prompt_checks), and at that second implement_step's nudge stops
# the session and resumes it with an order to check and report. The line alone was advice: T-100's
# and T-102's builders were taken at the cap with no report, their last edits 359 s and 1,570 s
# past it, and T-101's implementer twice.
edit_deadline_s() {
	printf '%s' "$(($1 * 3 / 4))"
}

# edit_deadline_nudge RESULT: the next user message of a builder or implementer that has no report
# at its edit deadline.
edit_deadline_nudge() {
	local report=$1
	printf 'The orchestrator here. %s s are gone: this is the stop-editing line in your prompt. ' \
		"$AGENT_NUDGE_ELAPSED"
	printf 'Stop editing now, and do this, in order, before anything else:\n\n'
	if [ ! -s "$WT/$RUN_REL/plan.md" ]; then
		printf -- '- Write `%s/plan.md` from what you have built and measured.\n' "$RUN_REL"
	fi
	printf -- '- Run the build, the tests and `fitness/run.sh` as your prompt says. Fix only what '
	printf 'makes them fail, with the smallest change.\n'
	printf -- '- Run the mutation pass in your prompt if time is left, and kill or claim what it '
	printf 'lists.\n'
	printf -- '- Write your report to `%s`: what is done, what is not, and the state of every ' \
		"${report#"$WT"/}"
	printf 'gate.\n\nA report of unfinished work keeps the round. No report at the cap loses it.\n'
}

# product_changed: whether the worktree changes a product path since the last commit.
product_changed() {
	[ -n "$(g -C "$WT" status --porcelain -- src tests bench build.zig build.zig.zon)" ]
}

# empty_round_feedback ROUND: the feedback of a round with nothing to measure or evaluate.
empty_round_feedback() {
	local round=$1 dir=$WT/$RUN_REL/round-$1
	mkdir -p "$dir"
	{
		printf 'VERDICT: REVISE\n\nThe implementer ran twice in round %s, and neither run ' "$round"
		printf 'changed a product file or wrote a report. Nothing was measured or evaluated.\n'
		if [ "$round" -gt 1 ]; then
			printf '\nStill to address, from round %s:\n\n' "$((round - 1))"
			sed 's/^/> /' "$WT/$RUN_REL/round-$((round - 1))/feedback.md"
		fi
	} >"$dir/feedback.md"
	note "round $round: nothing implemented; skipped fitness and evaluation"
}

# last_evaluation_items ROUND: the newest evaluation of a round before ROUND, quoted, for the
# feedback of a round whose gates failed. That feedback once held only the fitness table, so
# T-084's round 3 fixed the gates and never saw round 2's evaluation items, and round 4 existed to
# finish them (T-084 proposal 3).
last_evaluation_items() {
	local round=$1 earlier evaluation
	for ((earlier = round - 1; earlier >= 1; earlier--)); do
		evaluation=$WT/$RUN_REL/round-$earlier/evaluation.md
		[ -s "$evaluation" ] || continue
		printf '\n## Still to address, from the evaluation of round %s\n\n' "$earlier"
		printf 'The evaluator did not run this round, so its items stand. Fix the gates above '
		printf 'and these too:\n\n'
		sed 's/^/> /' "$evaluation"
		return 0
	done
}

# fitness_step ROUND: sets FITNESS_PASS to true when every gate passes. Path violations are already
# reverted, so they do not fail the round by themselves (T-022 lost a round to one stray journal
# file): the gates measure the reverted tree, and the evaluator is told what was reverted. Not
# called in a condition, where `set -e` would be off for everything it runs.
FITNESS_PASS=false
fitness_step() {
	local round=$1 dir=$WT/$RUN_REL/round-$1
	local pass=0
	FITNESS_PASS=false
	# Pushed before anything that can stop the loop, so resume_note finds the round's work.
	worktree_commit "$WT" "$ID: round $round (implemented)"
	branch_push
	run_fitness "$WT" "$dir/fitness" "$BASE" || pass=1
	if [ ! -f "$dir/fitness.json" ]; then
		# A tool failure, not a verdict on the work: a full disk did this twice to T-135.
		log "round $round: fitness produced no result; running it once more"
		pass=0
		run_fitness "$WT" "$dir/fitness" "$BASE" || pass=1
	fi
	[ -f "$dir/fitness.json" ] || die "fitness produced no result for round $round, twice"
	if [ "$pass" -ne 0 ]; then
		FITNESS_FAIL_ROUNDS=$((FITNESS_FAIL_ROUNDS + 1))
		{
			printf 'VERDICT: REVISE\n\nThe evaluator did not run: fix these first.\n\n'
			if [ -f "$dir/violations.txt" ]; then
				printf '## Reverted: changes outside the allowed paths\n\n'
				sed 's/^/- `/; s/$/`/' "$dir/violations.txt"
				printf '\nOnly change src/, tests/, bench/, build.zig, build.zig.zon.\n\n'
			fi
			cat "$dir/fitness.md"
			last_evaluation_items "$round"
		} >"$dir/feedback.md"
		note "round $round: fitness gates failed"
		return 0
	fi
	[ "$round" -eq 1 ] && FIRST_ROUND_PASS=true
	FITNESS_PASS=true
	note "round $round: fitness gates pass"
}

# evaluate_step ROUND: sets VERDICT to APPROVE, REVISE or NEEDS_GUIDANCE. Not called in $(...),
# so its counters survive.
evaluate_step() {
	local round=$1 dir=$WT/$RUN_REL/round-$1 attempt status started verdict='' retry=''
	# A retry reuses the scratch copies and caches of the attempt before it (T-040 proposal 3).
	local AGENT_TMPDIR=$FACTORY_STATE/tmp/evaluator-$ID-$STAMP-$round
	for attempt in 1 2; do
		started=$SECONDS
		status=0
		task_agent evaluator "$WT" "$dir/evaluation.md" "$TIMEOUT_EVALUATOR_S" readonly \
			"$(prompt_evaluator "$round" "$retry")" || status=$?
		SECONDS_EVALUATOR=$((SECONDS_EVALUATOR + SECONDS - started - AGENT_PAUSED_S))
		[ "$status" -eq 2 ] && TIMEOUTS=$((TIMEOUTS + 1))
		[ "$status" -eq 3 ] && STALLS=$((STALLS + 1))
		[ -s "$dir/evaluation.md" ] && break
		note "round $round: evaluator attempt $attempt wrote no verdict ($(status_words "$status"))"
		retry="Attempt $attempt wrote no verdict ($(status_words "$status")). Your \`\$TMPDIR\` is "
		retry+='the one it used: its scratch copies, plants and caches are still there, so reuse '
		retry+='what they measured instead of measuring again, and write the verdict early.'
	done
	rm -rf "$AGENT_TMPDIR"
	if [ -s "$dir/evaluation.md" ]; then
		verdict=$(grep -m 1 -oE 'VERDICT:[*_[:space:]]*(APPROVE|REVISE|NEEDS_GUIDANCE)' \
			"$dir/evaluation.md" | grep -oE 'APPROVE|REVISE|NEEDS_GUIDANCE' || true)
		cp "$dir/evaluation.md" "$dir/feedback.md"
	else
		# Not "re-check the plan": T-040's plan was a stub, and the implementer cannot fix it.
		printf 'VERDICT: REVISE\n\nThe evaluator failed twice, so nothing reviewed this round. ' \
			>"$dir/feedback.md"
		printf 'Re-check the change against `%s/task.md` and `round-%s/fitness.md`.\n' \
			"$RUN_REL" "$round" >>"$dir/feedback.md"
	fi
	[ -n "$verdict" ] || verdict=REVISE
	note "round $round: evaluator verdict $verdict"
	VERDICT=$verdict
}

round_notify() {
	local round=$1 verdict=$2 fitness=$WT/$RUN_REL/round-$1/fitness.json summary='nothing implemented'
	[ ! -f "$fitness" ] || summary=$(jq -r '[.results[] | select(.gate and (.pass | not)) | .id] |
		if length == 0 then "all gates pass" else "failing: " + join(", ") end' "$fitness")
	notify "$ID round $round/$ROUNDS_MAX: $verdict" "$TITLE ($summary)" low "$(branch_url)"
}

branch_url() { printf '%s/tree/%s\n' "$GITHUB_URL" "$BRANCH"; }

# builder_plan_check: after the builder's round 1, the checks of its plan.md.
# A NEEDS_GUIDANCE plan blocks the task; a plan for another task, or none, is noted and the round
# goes on to be measured and evaluated against task.md. PLAN_PROBLEMS counts the document checks
# the plan fails, as for the planner.
builder_plan_check() {
	local plan=$WT/$RUN_REL/plan.md first_line
	if [ ! -s "$plan" ]; then
		note "round 1: the builder wrote no plan.md"
		return 0
	fi
	first_line=$(grep -m 1 -v '^[[:space:]]*$' "$plan" || true)
	if [[ $first_line == *NEEDS_GUIDANCE* ]]; then
		OUTCOME=blocked REASON="the builder needs guidance" QUESTION_FILE=$plan
		return 0
	fi
	plan_names_task "$plan" || note "round 1: the plan is not for $ID: $(plan_named_line "$plan")"
	PLAN_PROBLEMS=$(plan_problems "$plan" | grep -c . || true)
	[ "$PLAN_PROBLEMS" -eq 0 ] ||
		note "round 1: plan.md fails $PLAN_PROBLEMS document check(s): $(plan_problems "$plan" |
			paste -sd ';' -)"
	return 0
}

# rounds_phase: up to ROUNDS_MAX rounds; sets OUTCOME (approved, blocked or failed), REASON and
# QUESTION_FILE. Returns 0 either way: called in a condition, `set -e` would be off for the whole
# task, and a failed commit or push in it would go unnoticed.
rounds_phase() {
	local round verdict
	# The run's task.md and journal are the orchestrator's: committed here, or the builder's path
	# check reverts them as its own changes.
	worktree_commit "$WT" "$ID: task"
	branch_push
	for round in $(seq 1 "$ROUNDS_MAX"); do
		ROUNDS=$round
		status_update "$ID round $round/$ROUNDS_MAX: implementing"
		implement_step "$round"
		if [ "$round" -eq 1 ]; then
			builder_plan_check
			[ -z "$OUTCOME" ] || return 0
		fi
		verdict=REVISE
		if [ "$IMPLEMENTED" = false ]; then
			EMPTY_ROUNDS=$((EMPTY_ROUNDS + 1))
			empty_round_feedback "$round"
		else
			fitness_step "$round"
		fi
		if [ "$IMPLEMENTED" = true ] && [ "$FITNESS_PASS" = true ]; then
			status_update "$ID round $round/$ROUNDS_MAX: evaluating"
			evaluate_step "$round"
			verdict=$VERDICT
		fi
		worktree_commit "$WT" "$ID: round $round ($verdict)"
		branch_push
		round_notify "$round" "$verdict"
		case $verdict in
		APPROVE) OUTCOME=approved && return 0 ;;
		NEEDS_GUIDANCE)
			OUTCOME=blocked REASON="the evaluator needs guidance"
			QUESTION_FILE=$WT/$RUN_REL/round-$round/evaluation.md
			return 0
			;;
		*) REVISE_ROUNDS=$((REVISE_ROUNDS + 1)) ;;
		esac
	done
	OUTCOME=failed REASON="no approval after $ROUNDS_MAX rounds"
	QUESTION_FILE=$WT/$RUN_REL/round-$ROUNDS_MAX/feedback.md
}

# ---------------------------------------------------------------------------------------------
# Finishing: merge on approval, otherwise ask the owner. The retro runs either way.

# finish_approved: merge an approved task. When it no longer merges, OUTCOME becomes blocked and
# finish_unapproved asks the humans.
finish_approved() {
	local fitness=$WT/$RUN_REL/round-$ROUNDS/fitness.json
	jq -c --arg task "$ID" --arg date "$(date -u +%FT%TZ)" --argjson rounds "$ROUNDS" \
		'{task: $task, date: $date, rounds: $rounds, manifest: .manifest, analyzer: .analyzer,
			metrics: .metrics}' "$fitness" \
		>>"$WT/fitness/history.jsonl"
	worktree_commit "$WT" "$ID: record fitness history"
	branch_push
	main_sync
	if ! g -C "$FACTORY_HOME" merge --squash --quiet "$BRANCH" >/dev/null 2>&1; then
		g -C "$FACTORY_HOME" reset --quiet --hard HEAD
		OUTCOME=blocked REASON="approved, but it no longer merges cleanly into main"
		QUESTION_FILE=$WT/$RUN_REL/orchestrator.md
		return 0
	fi
	g -C "$FACTORY_HOME" commit --quiet -m "$ID: $TITLE"
	local commit
	commit=$(g -C "$FACTORY_HOME" rev-parse HEAD)
	backlog_set_status "$ID" "done"
	nits_followup
	main_commit "factory: $ID done" BACKLOG.md
	push_main "$FACTORY_HOME" || die "could not push the merge of $ID"
	online && { g -C "$FACTORY_HOME" push --quiet origin --delete "$BRANCH" || true; }
	note "merged after $ROUNDS round(s) as ${commit:0:12}"
	notify "Merged $ID" "$TITLE: approved after $ROUNDS round(s)" default \
		"$GITHUB_URL/commit/$commit"
}

# A product path as nits cite it: `src/x.zig:12`, `tests/...`, `bench/...` or `build.zig`, but
# not `fitness/analyzer/src/...`, which only looks like one.
nits_product_path='(^|[^[:alnum:]_/.-])(src|tests|bench)/|(^|[^[:alnum:]_/.-])build\.zig'

# Nits from an approved evaluation go to the open nits task, or start one at the bottom of the
# backlog, so they have an owner instead of vanishing with the merge. One task collects them
# because a cycle per comment fix cost more than the fixes (T-041 to T-047 were seven such tasks
# in a row). A nits task never adds nits of its own: that would let them chain forever. The nits
# are quoted so no line can parse as a task header or status line.
nits_followup() {
	local evaluation=$WT/$RUN_REL/round-$ROUNDS/evaluation.md nits next open section
	[ -f "$evaluation" ] || return 0
	local task
	task=$(backlog_task "$ID") # Not piped into grep -q: SIGPIPE would fail it under pipefail.
	if grep -q '^origin: nits of ' <<<"$task"; then return 0; fi
	nits=$(awk '/^##+[[:space:]]*Nits/ { on = 1; next } /^##/ { on = 0 } on' "$evaluation")
	grep -qviE '^[[:space:]]*(-[[:space:]]*)?(none\.?)?[[:space:]]*$' <<<"$nits" || return 0
	# A nit with nothing to change in the product is a note, not a task: it stays in the
	# evaluation (T-029 spent a whole cycle concluding that its only nit asked for nothing).
	if ! grep -qE "$nits_product_path" <<<"$nits"; then
		note "nits name no product file; kept in the evaluation, no follow-up queued"
		return 0
	fi
	section=$FACTORY_STATE/tmp/$ID-nits.md
	{
		printf '### Nits from %s (%s)\n\n' "$ID" "$TITLE"
		sed -e '/[^[:space:]]/,$!d' -e 's/^/> /' <<<"$nits" # from the first non-blank line
	} >"$section"
	open=$(backlog_open_nits)
	if [ -n "$open" ] && backlog_add_nits "$open" "$ID" "$section"; then
		note "nits added to $open"
		return 0
	fi
	next=$(backlog_next_id)
	{
		printf '\n## %s: Fix the evaluator nits of recent tasks\nstatus: todo\n' "$next"
		printf 'origin: nits of %s\n\n' "$ID"
		printf 'The evaluator approved each task below with non-blocking nits. Fix the ones that\n'
		printf 'still hold; drop the others with a reason. Line numbers are from when each nit was\n'
		printf 'written, and later tasks move them: find each place by its text.\n\n'
		cat "$section"
		printf '\n### Acceptance\n- Every nit above is fixed, or dropped with a reason in the report.\n'
	} >>"$(backlog_file)"
	note "nits queued as $next"
}

# Ask the humans: a question file on main. The task stays blocked until it is answered.
finish_unapproved() {
	local rel=factory/questions/$ID.md
	note "not approved: $REASON"
	mkdir -p "$FACTORY_HOME/factory/questions"
	{
		printf '# %s: %s\n\nstatus: open\nasked: %s\nreason: %s\n\n' \
			"$ID" "$TITLE" "$(date -u +%FT%TZ)" "$REASON"
		printf 'Run journal: `%s` (on main once the retro lands). ' "$RUN_REL"
		printf 'Branch: `%s`.\n\n## Question\n\n' "$BRANCH"
		# Quoted, so nothing in it can be mistaken for the Answer heading.
		if [ -n "$QUESTION_FILE" ] && [ -f "$QUESTION_FILE" ]; then
			sed 's/^/> /' "$QUESTION_FILE"
		else
			printf '> %s\n' "$REASON"
			# What the orchestrator saw, so a human can tell a fault or a stall from a task
			# that needs guidance (T-111 quoted only "the planner produced no plan").
			if [ -s "$WT/$RUN_REL/orchestrator.md" ]; then
				printf '>\n> The orchestrator'"'"'s notes for this attempt:\n>\n'
				sed 's/^/> /' "$WT/$RUN_REL/orchestrator.md"
			fi
		fi
		printf '\n## Answer\n\n<!-- answer below this line, then push to main. '
		printf 'The factory reads it on its next iteration and queues %s again. -->\n' "$ID"
	} >"$FACTORY_HOME/$rel"
	backlog_set_status "$ID" blocked
	main_commit "factory: $ID blocked ($REASON)" BACKLOG.md "$rel"
	notify "$ID needs guidance" "$REASON. Answer in $rel" high "$GITHUB_URL/blob/main/$rel"
}

# ---------------------------------------------------------------------------------------------
# Retro: always. The only phase that changes the factory itself, under the ratchet rule.

# plan_prediction [PLAN]: the planner's predicted fitness metrics (a JSON object), or null. A key
# that is a manifest id and no metric's name is read as that id's metric: T-127 lost a finished
# plan over `size` for `loc`. Metrics that differ between two runs of one tree are dropped, since
# no plan can predict them: `fuzz_edges` (T-129 predicted 868, measured 843) and the mutation
# counts.
plan_prediction() {
	local plan=${1:-$WT/$RUN_REL/plan.md} prediction manifest=$WT/fitness/manifest.json ids='{}'
	[ -s "$plan" ] || { echo null; return 0; }
	[ -f "$manifest" ] && ids=$(jq -c '[.functions[].metric] as $metrics
		| [.functions[] | select(.id as $id | $metrics | index($id) | not)
			| {key: .id, value: .metric}] | from_entries' "$manifest" 2>/dev/null || echo '{}')
	# Slurped, so two blocks make one object, not two lines that record_metrics' --argjson refuses
	# (which lost the metrics row and the retro of the attempt).
	prediction=$(awk '/^```fitness-prediction/ { on = 1; next } /^```/ { on = 0 } on' "$plan" |
		jq -s -c --argjson ids "$ids" 'map(objects) | add // empty
			| with_entries(select(.value | type == "number")
			| .key = ($ids[.key] // .key)
			| select(.key | test("^(fuzz_edges|mutants_|mutation_score)") | not))' \
			2>/dev/null || true)
	printf '%s\n' "${prediction:-null}"
}

# plan_actual PREDICTION: the measured values of the predicted metrics, from the last round.
plan_actual() {
	local fitness
	fitness=$(ls "$WT/$RUN_REL"/round-*/fitness.json 2>/dev/null | tail -n 1 || true)
	if [ "$1" = null ] || [ -z "$fitness" ]; then echo null; return 0; fi
	jq -c --argjson p "$1" '.metrics as $m | $p | with_entries(.value = $m[.key])' "$fitness"
}

# last_mutation: the last round's mutation counts ({planted, killed, survived, skipped_lines}), or
# null where mutation did not apply: no mutable src/ line changed. T-048's `planted: 0,
# survived: 0` read as a clean sweep while its evaluator found three survivors by hand.
# `skipped_lines` counts changed lines in `/// Test helper` bodies, which are never mutated.
last_mutation() {
	local fitness
	fitness=$(ls "$WT/$RUN_REL"/round-*/fitness.json 2>/dev/null | sort -V | tail -n 1 || true)
	if [ -z "$fitness" ]; then
		echo null
		return 0
	fi
	jq -c '.mutation // null
		| if . == null or (.mutants_generated == 0 and (.mutants_skipped_lines // 0) == 0) then null
		else {generated: .mutants_generated, planted: .mutants_planted, killed: .mutants_killed,
			survived: .mutants_survived, unrun: .mutants_unrun,
			skipped_lines: (.mutants_skipped_lines // 0)} end' \
		"$fitness" 2>/dev/null || echo null
}

# product_diff_lines: lines added plus removed in the product since the base, so a task that
# changed nothing is visible in the metrics. Binary files count 0.
product_diff_lines() {
	g -C "$WT" diff --numstat "$BASE" HEAD -- src tests bench build.zig build.zig.zon |
		awk '{ lines += ($1 == "-" ? 0 : $1) + ($2 == "-" ? 0 : $2) } END { print lines + 0 }'
}

# change_locality: how far a task's change reached, as {files, areas: [...]}. A task that stays one
# concern touches one or two areas; one that keeps reaching across them shows coupling long
# before it shows as a rewrite (factory/hotspots.sh names the files).
change_locality() {
	local files
	files=$(g -C "$WT" diff --name-only "$BASE" HEAD -- src tests bench build.zig build.zig.zon)
	[ -n "$files" ] || { echo '{"files": 0, "areas": []}' && return 0; }
	"$FACTORY_HOME/factory/hotspots.sh" areas <<<"$files" |
		jq -Rsc --argjson files "$(wc -l <<<"$files")" \
			'{files: $files, areas: (split("\n") | map(select(length > 0)))}'
}

record_metrics() {
	local file=$1 predicted actual mutation diff_lines locality claimed
	predicted=$(plan_prediction)
	actual=$(plan_actual "$predicted")
	mutation=$(last_mutation)
	diff_lines=$(product_diff_lines)
	locality=$(change_locality)
	claimed=$(claims_added | grep -c . || true)
	jq -nc --argjson predicted "$predicted" --argjson actual "$actual" --arg task "$ID" --arg attempt "$STAMP" --arg title "$TITLE" --arg outcome "$OUTCOME" \
		--argjson mutation "$mutation" --argjson diff_lines "$diff_lines" \
		--argjson locality "$locality" --argjson claimed "$claimed" \
		--arg reason "$REASON" --argjson rounds "$ROUNDS" --arg date "$(date -u +%FT%TZ)" \
		--argjson implementer "$SECONDS_IMPLEMENTER" \
		--argjson evaluator "$SECONDS_EVALUATOR" --argjson first "$FIRST_ROUND_PASS" \
		--argjson ci "$COMPACTIONS_IMPLEMENTER" \
		--argjson builder "$SECONDS_BUILDER" --argjson cb "$COMPACTIONS_BUILDER" \
		--arg mb "$MODEL_BUILDER" \
		--argjson ce "$COMPACTIONS_EVALUATOR" \
		--argjson fitness_fail "$FITNESS_FAIL_ROUNDS" --argjson revise "$REVISE_ROUNDS" \
		--argjson violations "$VIOLATIONS" --argjson stalls "$STALLS" \
		--argjson timeouts "$TIMEOUTS" \
		--argjson plan_problems "$PLAN_PROBLEMS" \
		--argjson implementer_retries "$IMPLEMENTER_RETRIES" --argjson empty "$EMPTY_ROUNDS" \
		--arg mi "$MODEL_IMPLEMENTER" \
		--arg me "$MODEL_EVALUATOR" --arg mr "$MODEL_RETRO" '{
			task: $task, attempt: $attempt, title: $title, date: $date, outcome: $outcome,
			reason: $reason, rounds: $rounds, pipeline: "builder",
			seconds: {builder: $builder, implementer: $implementer, evaluator: $evaluator},
			compactions: {builder: $cb, implementer: $ci, evaluator: $ce},
			first_round_fitness_pass: $first, fitness_fail_rounds: $fitness_fail,
			revise_rounds: $revise, path_violations: $violations, stalls: $stalls,
			timeouts: $timeouts, plan_problems: $plan_problems,
			implementer_retries: $implementer_retries, empty_rounds: $empty,
			product_diff_lines: $diff_lines, change_locality: $locality,
			equivalents_claimed: $claimed,
			plan_prediction: $predicted, plan_actual: $actual,
			plan_prediction_off: (if ($predicted | type) == "object" and
				($actual | type) == "object" then [$predicted | to_entries[]
				| select($actual[.key] != null and $actual[.key] != .value)] | length
				else null end),
			mutation: $mutation,
			models: {builder: $mb, implementer: $mi, evaluator: $me, retro: $mr}
		}' >>"$file"
}

prompt_retro() {
	local retro_wt=$1 file=$FACTORY_STATE/prompts/$ID-retro.md metrics
	metrics=$(jq -r '.metrics | keys | join(", ")' \
		"$(ls "$retro_wt/$RUN_REL"/round-*/fitness.json 2>/dev/null | tail -n 1)" 2>/dev/null ||
		echo "unknown (no round reached fitness)")
	{
		printf '# Retro for task %s\n\nOutcome: **%s**' "$ID" "$OUTCOME"
		[ -n "$REASON" ] && printf ' (%s)' "$REASON"
		printf ', after %s round(s).\n\nRead:\n\n' "$ROUNDS"
		printf -- '- Everything in `%s/`: task, plan, orchestrator.md, and each ' "$RUN_REL"
		printf 'round-N/ (implementer.md, fitness.md, evaluation.md, feedback.md).\n'
		printf -- '- The last 10 lines of `factory/metrics.jsonl`: how the factory is doing.\n'
		printf -- '- `factory/lessons.md`, `factory/agents/*.md`, `fitness/manifest.json`.\n'
		printf -- '- `factory/hotspots.sh report . 20`: the files recent tasks keep changing '
		printf '(churn x complexity, in quadrants) and the file pairs that change together across '
		printf 'areas. If this '
		printf 'task'"'"'s trouble came from one of them, propose the refactoring that would have '
		printf 'kept the change local, as a backlog task under `## Proposals`.\n\n'
		printf 'Metrics the analyzer already measures (for new fitness functions): %s.\n\n' "$metrics"
		printf 'Write `%s/retro.md`. You may also edit `factory/lessons.md` ' "$RUN_REL"
		printf '(at most %s words, by `wc -w`), the Guidance section of `factory/agents/*.md` ' \
			"$LESSONS_WORDS_MAX"
		printf '(each file at most %s words, by `wc -w`: to add a rule to a file at its limit, ' \
			"$PROMPT_WORDS_MAX"
		printf 'merge it into one it refines or remove one it makes redundant), '
		printf 'and `fitness/manifest.json` (tighten only). Everything else is reverted.\n\n'
		printf 'Writing retro.md is your last action: stop right after.\n'
	} >"$file"
	printf '%s\n' "$file"
}

# enforce_retro WORKTREE: apply the ratchet rule; prints what was reverted.
enforce_retro() {
	local retro_wt=$1 violations
	enforce_paths retro "$retro_wt" "$RUN_REL/retro.md"
	enforce_contracts "$retro_wt"
	if [ "$(wc -w <"$retro_wt/factory/lessons.md")" -gt "$LESSONS_WORDS_MAX" ]; then
		printf 'factory/lessons.md (over %s words)\n' "$LESSONS_WORDS_MAX"
		g -C "$retro_wt" checkout --quiet HEAD -- factory/lessons.md
	fi
	local prompt
	for prompt in "$retro_wt"/factory/agents/*.md; do
		[ "$(wc -w <"$prompt")" -gt "$PROMPT_WORDS_MAX" ] || continue
		printf '%s (over %s words)\n' "${prompt#"$retro_wt"/}" "$PROMPT_WORDS_MAX"
		g -C "$retro_wt" checkout --quiet HEAD -- "${prompt#"$retro_wt"/}"
	done
	g -C "$retro_wt" diff --quiet HEAD -- fitness/manifest.json && return 0
	if ! violations=$("$FACTORY_HOME/factory/ratchet.sh" \
		<(g -C "$retro_wt" show HEAD:fitness/manifest.json) "$retro_wt/fitness/manifest.json"); then
		printf 'fitness/manifest.json (loosening: %s)\n' "${violations//$'\n'/; }"
		g -C "$retro_wt" checkout --quiet HEAD -- fitness/manifest.json
	elif ! run_fitness "$retro_wt" "$FACTORY_STATE/tmp/$ID-retro-fitness"; then
		printf 'fitness/manifest.json (main would fail the tightened gates)\n'
		g -C "$retro_wt" checkout --quiet HEAD -- fitness/manifest.json
	fi
}

retro_phase() {
	local retro_wt branch=factory/retro-$ID-$STAMP reverted
	FACTORY_TASK=$ID
	status_update "Retro for $ID"
	retro_wt=$(worktree_create "retro-$ID" "$branch")
	# Always, approved or not: after a merge, main holds the journal only up to the merge, and the
	# notes after it ("merged after", "nits added to") reached neither the retro nor main.
	mkdir -p "$retro_wt/$RUN_REL"
	cp -R "$WT/$RUN_REL/." "$retro_wt/$RUN_REL/"
	record_metrics "$retro_wt/factory/metrics.jsonl"
	worktree_commit "$retro_wt" "$ID: run journal and metrics"
	run_agent retro "$retro_wt" "$retro_wt/$RUN_REL/retro.md" "$TIMEOUT_RETRO_S" write \
		"$(prompt_retro "$retro_wt")" || log "retro wrote no retro.md"
	enforce_retro "$retro_wt" >"$FACTORY_STATE/tmp/$ID-retro-reverted"
	reverted=$(cat "$FACTORY_STATE/tmp/$ID-retro-reverted")
	if [ -n "$reverted" ]; then
		printf '\n## Reverted by the orchestrator\n\n%s\n' "$(sed 's/^/- /' <<<"$reverted")" \
			>>"$retro_wt/$RUN_REL/retro.md"
		log "retro changes reverted: ${reverted//$'\n'/, }"
	fi
	retro_proposals "$retro_wt"
	worktree_commit "$retro_wt" "factory: retro for $ID"
	retro_publish "$retro_wt" "$branch"
	worktree_remove "$retro_wt"
}

# retro_publish WORKTREE BRANCH: put the retro on main. A push that fails leaves it on BRANCH for
# retro_pending_publish, and the iteration ends with 75 (RETRO_PENDING): T-104's retro was lost to a
# network outage on 2026-12-04, and the loop with it.
RETRO_PENDING=false
retro_publish() {
	local retro_wt=$1 branch=$2
	if online; then
		if ! push_main "$retro_wt"; then
			printf '%s\n' "$branch" >"$FACTORY_STATE/retro-pending"
			log "could not push the retro for $ID; it waits on $branch for the next iteration"
			RETRO_PENDING=true
			return 0
		fi
		main_sync
	else
		g -C "$FACTORY_HOME" merge --ff-only --quiet "$branch"
	fi
	g -C "$FACTORY_HOME" branch -D "$branch" >/dev/null 2>&1 || true
}

# retro_pending_publish: publish the retro retro_publish could not push, before anything else
# changes main. Sets RETRO_PENDING while origin cannot be reached. A retro that conflicts with main
# is left on its branch for the humans.
retro_pending_publish() {
	local file=$FACTORY_STATE/retro-pending branch wt=$FACTORY_STATE/worktrees/retro-pending
	[ -f "$file" ] || return 0
	branch=$(cat "$file")
	if ! g -C "$FACTORY_HOME" rev-parse --quiet --verify "refs/heads/$branch" >/dev/null; then
		log "the pending retro's branch $branch is gone; dropping it"
		rm -f "$file"
		return 0
	fi
	worktree_remove "$wt"
	g -C "$FACTORY_HOME" worktree add --quiet "$wt" "$branch" >&2
	if push_main "$wt"; then
		worktree_remove "$wt"
		rm -f "$file"
		main_sync
		g -C "$FACTORY_HOME" branch -D "$branch" >/dev/null 2>&1 || true
		log "published the pending retro from $branch"
		return 0
	fi
	worktree_remove "$wt"
	if ! remote_reachable; then
		log "the pending retro on $branch waits for origin"
		RETRO_PENDING=true
		return 0
	fi
	rm -f "$file"
	log "the pending retro on $branch does not rebase onto main; left on its branch"
	notify "A retro does not merge" "Branch $branch: rebase it onto main and push by hand." high
}

# Proposals need the humans (new measurements, loosening, process changes): a file in
# factory/proposals/ that we review in /steer and mark accepted or rejected.
retro_proposals() {
	local retro_wt=$1 retro=$1/$RUN_REL/retro.md proposals='' claims rel
	if [ -s "$retro" ]; then
		proposals=$(awk '/^## Proposals/ { on = 1; next } /^## / { on = 0 } on' "$retro")
		grep -qviE '^[[:space:]]*(-[[:space:]]*)?(none\.?)?[[:space:]]*$' <<<"$proposals" ||
			proposals=''
	fi
	claims=$(claims_added)
	[ -n "$proposals" ] || [ -n "$claims" ] || return 0
	rel=factory/proposals/$ID-$STAMP.md
	mkdir -p "$retro_wt/factory/proposals"
	{
		printf '# Proposals from the retro for %s: %s\n\nstatus: open\n' "$ID" "$TITLE"
		printf 'date: %s\nretro: `%s/retro.md`\n\n' "$(date -u +%F)" "$RUN_REL"
		[ -z "$proposals" ] || printf '%s\n' "$proposals"
		[ -z "$claims" ] || claims_section "$claims"
	} >"$retro_wt/$rel"
	notify "Retro proposals from $ID" "$(head -c 300 <<<"${proposals:-$claims}")" default \
		"$GITHUB_URL/blob/main/$rel"
}

# claims_added: the equivalent-mutant claims this attempt added to
# tests/equivalent_mutants.jsonl, one line each. The implementer may claim a survivor that no
# test can tell apart, so the gate does not block a task on a true equivalent; every claim then
# reaches the humans here, so a claim made to dodge a test does not stay unseen.
claims_added() {
	g -C "$WT" diff "$BASE" HEAD -- tests/equivalent_mutants.jsonl | sed -n 's/^+\({.*\)$/\1/p'
}

# claims_section CLAIMS: the claims as a proposals section for /steer to audit.
claims_section() {
	printf '\n## Equivalent mutants claimed (audit)\n\n'
	printf 'The evaluator accepted these. Confirm that no input can tell each one apart, or '
	printf 'queue the test that kills it.\n\n'
	jq -Rr 'def flat: gsub("^\\s+"; "") | gsub("\n\\s*"; " ⏎ ");
		(fromjson? // {file: "?", operator: "?", original: ., mutated: "", reason: "not JSON"})
		| "- `\(.file)` \(.operator): `\(.original | flat)` → `\(.mutated | flat)`: \(.reason)"' \
		<<<"$1"
}

# ---------------------------------------------------------------------------------------------
# Status: $FACTORY_STATE/status.md on the host, rewritten as work progresses. /steer reads it.

status_body() {
	local metrics=$FACTORY_HOME/factory/metrics.jsonl
	printf '# Factory status\n\n_Updated %s on %s_\n\n**Now:** %s\n\n' \
		"$(date -u '+%F %TZ')" "$(hostname)" "$1"
	printf '## Backlog\n\n| task | title | status |\n|---|---|---|\n'
	awk '/^## T-[0-9]+/ { id = $2; sub(":", "", id); t = $0; sub(/^## T-[0-9]+:?[ ]*/, "", t) }
		/^status:/ && id != "" { print "| " id " | " t " | " $2 " |"; id = "" }' "$(backlog_file)"
	[ -s "$metrics" ] || return 0
	printf '\n## Factory fitness (last 10 attempts)\n\n'
	tail -n 10 "$metrics" | jq -rs '
		(map(select(.outcome == "approved"))) as $ok
		| "- approved: \($ok | length)/\(length)",
		  "- mean rounds to approval: \(if ($ok | length) > 0 then ($ok | map(.rounds) | add / length * 10 | round / 10) else "-" end)",
		  "- first-round fitness pass: \(map(select(.first_round_fitness_pass)) | length)/\(length)",
		  "- stalls: \(map(.stalls) | add), timeouts: \(map(.timeouts) | add), path violations: \(map(.path_violations) | add)"'
	printf '\n## Recent attempts\n\n| task | outcome | rounds | minutes | date |\n|---|---|---|---|---|\n'
	tail -n 8 "$metrics" | jq -r '"| \(.task) | \(.outcome) | \(.rounds) | \(.seconds | add / 60 | round) | \(.date[:10]) |"'
}

status_update() {
	status_body "$1" >"$FACTORY_STATE/status.md.tmp"
	mv "$FACTORY_STATE/status.md.tmp" "$FACTORY_STATE/status.md"
}

# ---------------------------------------------------------------------------------------------

# run_task ID: one task, start to retro. No phase runs in a condition: `set -e` would be off for
# everything under it, and a failed commit, push or rebase went on unnoticed. Each phase sets
# OUTCOME instead.
run_task() {
	task_start "$1"
	rounds_phase
	[ "$OUTCOME" != approved ] || finish_approved
	[ "$OUTCOME" = approved ] || finish_unapproved
	retro_phase
	status_update "Finished $ID ($OUTCOME). Picking the next task."
	worktree_remove "$WT"
	# Keep unmerged work reachable: online it lives on the pushed branch, offline only locally.
	if online || [ "$OUTCOME" = approved ]; then
		g -C "$FACTORY_HOME" branch -D "$BRANCH" >/dev/null 2>&1 || true
	fi
}

main() {
	local status=0 problems id
	preflight || status=$?
	if [ "$status" -ne 0 ]; then
		ITERATE_STATUS=$status
		return "$status"
	fi
	main_sync
	retro_pending_publish
	if [ "$RETRO_PENDING" = true ]; then
		ITERATE_STATUS=75
		return 75
	fi
	reset_stale
	process_answers
	problems=$(backlog_check)
	if [ -n "$problems" ]; then
		log "BACKLOG.md is invalid: ${problems//$'\n'/; }"
		notify "BACKLOG.md is invalid" "$problems" high
		ITERATE_STATUS=75
		return 75
	fi
	id=$(backlog_next)
	if [ -z "$id" ]; then
		status_update "Idle: no todo tasks in BACKLOG.md."
		ITERATE_STATUS=3
		return 3
	fi
	run_task "$id"
	if [ "$RETRO_PENDING" = true ]; then
		ITERATE_STATUS=75
		return 75
	fi
}

# Sourced with FACTORY_SOURCE_ONLY=1 (factory/tests/), it only defines its functions.
if [ -z "${FACTORY_SOURCE_ONLY:-}" ]; then
	trap iterate_exit EXIT
	main "$@"
	exit $?
fi
