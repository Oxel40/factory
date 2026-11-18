#!/usr/bin/env bash
# factory/iterate.sh: one iteration of the factory loop. Started by factory/run.sh, one process
# per iteration, so changes pulled from main (prompts, lessons, this script) apply next time.
#
# Exit codes: 0 worked on a task, 3 idle (nothing to do), 75 temporary problem (retry later).
set -euo pipefail
# shellcheck source=factory/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

# Hidden marker on everything the factory posts, so its own comments are never read as answers.
MARKER='<!-- factory -->'

preflight() {
	local cmd
	for cmd in git jq awk curl zig pi guard setsid sha256sum timeout; do
		command -v "$cmd" >/dev/null || die "missing command: $cmd"
	done
	if online; then
		command -v gh >/dev/null || die "missing command: gh"
		[ -n "${GH_TOKEN:-}" ] || die "no GitHub login for the factory (run factory/setup-host.sh)"
	fi
	if ! curl -fsS -m 10 "$STRATA_URL/models" >/dev/null; then
		log "Strata is not reachable at $STRATA_URL"
		return 75
	fi
	build_analyzer || die "the fitness analyzer does not build"
	gh_ensure_labels
}

# A crash can leave a task in-progress. run.sh holds the only lock, so nothing else owns it.
reset_stale() {
	local id
	for id in $(backlog_ids_with_status in-progress); do
		log "resetting stale in-progress task $id to todo"
		backlog_set_status "$id" todo
	done
	main_commit "factory: reset stale in-progress tasks" BACKLOG.md
}

# Turn answers from the owner on open question issues into guidance and re-queue the task.
process_answers() {
	online || return 0
	local issue number title body id answers guidance
	while IFS= read -r issue; do
		number=$(jq -r .number <<<"$issue")
		title=$(jq -r .title <<<"$issue")
		body=$(jq -r .body <<<"$issue")
		id=$(grep -oE 'T-[0-9]+' <<<"$title" | head -n 1 || true)
		[ -n "$id" ] || continue
		answers=$(gh issue view "$number" --repo "$FACTORY_REPO" --json comments --jq \
			"[.comments[] | select(.author.login == \"$FACTORY_OWNER\")
			| select(.body | contains(\"$MARKER\") | not) | .body] | join(\"\n\n---\n\n\")")
		[ -n "$answers" ] || continue
		guidance=factory/runs/$id/guidance.md
		mkdir -p "$FACTORY_HOME/factory/runs/$id"
		printf '## Guidance from issue #%s (%s)\n\n### Question\n\n%s\n\n### Answer\n\n%s\n\n' \
			"$number" "$(date -u +%F)" "${body//$MARKER/}" "$answers" >>"$FACTORY_HOME/$guidance"
		[ "$(backlog_status "$id")" = blocked ] &&
			backlog_set_status "$id" todo
		main_commit "factory: guidance for $id from #$number" "$guidance" BACKLOG.md
		gh issue close "$number" --repo "$FACTORY_REPO" \
			--comment "$MARKER Thanks. $id is queued again with this guidance." >/dev/null
		log "guidance for $id received from #$number"
	done < <(gh issue list --repo "$FACTORY_REPO" --label factory:question --state open \
		--json number,title,body --limit 50 | jq -c '.[]')
}

# ---------------------------------------------------------------------------------------------
# Per-task state. One task per iteration, so plain globals are the simplest correct choice.

ID='' TITLE='' STAMP='' RUN_REL='' WT='' BRANCH='' BASE='' PR_URL=''
OUTCOME='' REASON='' ROUNDS=0 QUESTION_FILE='' VERDICT=''
SECONDS_PLANNER=0 SECONDS_IMPLEMENTER=0 SECONDS_EVALUATOR=0
FITNESS_FAIL_ROUNDS=0 REVISE_ROUNDS=0 VIOLATIONS=0 STALLS=0 TIMEOUTS=0 FIRST_ROUND_PASS=false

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
	status_update "Planning $ID: $TITLE"
}

earlier_attempts() {
	local dir
	for dir in "$WT/factory/runs/$ID"/*/; do
		[ -d "$dir" ] || continue
		[ "${dir%/}" = "$WT/$RUN_REL" ] && continue
		printf -- '- %s (read its retro.md first)\n' "${dir#"$WT"/}"
	done
}

prompt_planner() {
	local file=$FACTORY_STATE/prompts/$ID-planner.md earlier
	earlier=$(earlier_attempts)
	{
		printf '# Task %s: write the implementation plan\n\nRead, in this order:\n\n' "$ID"
		printf -- '1. `%s/task.md`: the task, as written in BACKLOG.md.\n' "$RUN_REL"
		if [ -f "$WT/factory/runs/$ID/guidance.md" ]; then
			printf -- '2. `factory/runs/%s/guidance.md`: answers from the human. ' "$ID"
			printf 'They override the task text where they conflict.\n'
		fi
		printf -- '3. `AGENTS.md`, `docs/TIGER_STYLE.md`, `fitness/manifest.json`.\n'
		printf -- '4. The existing code under `src/` that the task touches.\n\n'
		[ -n "$earlier" ] && printf 'Earlier attempts at this task:\n%s\n\n' "$earlier"
		printf 'Write the plan to `%s/plan.md`. It is the only file you may create.\n' "$RUN_REL"
		printf 'Writing it is your last action: stop right after.\n'
	} >"$file"
	printf '%s\n' "$file"
}

plan_phase() {
	local plan=$WT/$RUN_REL/plan.md attempt status started
	for attempt in 1 2; do
		started=$SECONDS
		status=0
		run_agent planner "$WT" "$plan" "$TIMEOUT_PLANNER_S" readonly "$(prompt_planner)" ||
			status=$?
		SECONDS_PLANNER=$((SECONDS_PLANNER + SECONDS - started))
		[ "$status" -eq 0 ] && break
		[ "$status" -eq 2 ] && TIMEOUTS=$((TIMEOUTS + 1))
		note "planner attempt $attempt produced no plan (status $status)"
	done
	if [ ! -s "$plan" ]; then
		OUTCOME=failed REASON="the planner produced no plan"
		return 1
	fi
	local first_line
	first_line=$(grep -m 1 -v '^[[:space:]]*$' "$plan" || true)
	if [[ $first_line == *NEEDS_GUIDANCE* ]]; then
		OUTCOME=blocked REASON="the planner needs guidance" QUESTION_FILE=$plan
		return 1
	fi
	worktree_commit "$WT" "$ID: plan"
	pr_open
}

pr_open() {
	online || return 0
	g -C "$WT" push --quiet -u origin "$BRANCH"
	local body=$FACTORY_STATE/prompts/$ID-pr.md
	{
		printf '%s\nAutomated by the factory. Each round posts its fitness results and verdict ' "$MARKER"
		printf 'below; on approval this PR is squash-merged.\n\n## Task\n\n'
		cat "$WT/$RUN_REL/task.md"
		printf '\n\n## Plan\n\n'
		cat "$WT/$RUN_REL/plan.md"
	} >"$body"
	truncate_for_github "$body" >"$body.cut"
	PR_URL=$(gh pr create --repo "$FACTORY_REPO" --head "$BRANCH" --base main \
		--title "[$ID] $TITLE" --body-file "$body.cut" --label factory:task)
	note "opened $PR_URL"
}

# ---------------------------------------------------------------------------------------------
# Rounds: implement, enforce paths, measure fitness, then (only if the gates pass) evaluate.

prompt_implementer() {
	local round=$1 file=$FACTORY_STATE/prompts/$ID-implementer-$1.md
	{
		printf '# Task %s, round %s of %s: implement the plan\n\nRead:\n\n' "$ID" "$round" "$ROUNDS_MAX"
		printf -- '- `%s/task.md` and `%s/plan.md`\n' "$RUN_REL" "$RUN_REL"
		if [ "$round" -gt 1 ]; then
			printf -- '- `%s/round-%s/feedback.md`: what must change. ' "$RUN_REL" "$((round - 1))"
			printf 'Address every item. Your earlier work is already in the tree.\n'
		fi
		printf -- '- `AGENTS.md` and `docs/TIGER_STYLE.md`\n\n'
		printf 'You may change only `src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon`. '
		printf 'Anything else is reverted automatically and fails the round.\n\n'
		printf 'Check your work before you report:\n\n```sh\nzig build && zig build test\n'
		printf 'zig fmt src build.zig\n%s/fitness/run.sh . "$TMPDIR/fitness"\n```\n\n' "$FACTORY_HOME"
		printf 'Every fitness gate must pass; the table names what fails and where.\n\n'
		printf 'Last action: write your report to `%s/round-%s/implementer.md`, ' "$RUN_REL" "$round"
		printf 'then stop. You are stopped shortly after it appears, so write it only when done.\n'
	} >"$file"
	printf '%s\n' "$file"
}

prompt_evaluator() {
	local round=$1 file=$FACTORY_STATE/prompts/$ID-evaluator-$1.md dir=$RUN_REL/round-$1
	{
		printf '# Task %s, round %s of %s: evaluate the change\n\n' "$ID" "$round" "$ROUNDS_MAX"
		printf 'All fitness gates passed: `%s/fitness.md`.\n\nRead:\n\n' "$dir"
		printf -- '- `%s/task.md`, `%s/plan.md`, `%s/implementer.md`\n' "$RUN_REL" "$RUN_REL" "$dir"
		if [ "$round" -gt 1 ]; then
			printf -- '- `%s/round-%s/feedback.md`: ' "$RUN_REL" "$((round - 1))"
			printf 'check that every item was addressed.\n'
		fi
		printf -- '- `docs/TIGER_STYLE.md`\n\nThe change under review:\n\n'
		printf '```sh\ngit diff %s -- src tests bench build.zig build.zig.zon\n```\n\n' "$BASE"
		printf 'Write your verdict to `%s/evaluation.md`, then stop.\n' "$dir"
	} >"$file"
	printf '%s\n' "$file"
}

implement_step() {
	local round=$1 dir=$RUN_REL/round-$1 started status=0 violations
	started=$SECONDS
	run_agent implementer "$WT" "$WT/$dir/implementer.md" "$TIMEOUT_IMPLEMENTER_S" write \
		"$(prompt_implementer "$round")" || status=$?
	SECONDS_IMPLEMENTER=$((SECONDS_IMPLEMENTER + SECONDS - started))
	case $status in
	0) ;;
	2) TIMEOUTS=$((TIMEOUTS + 1)) && note "round $round: implementer timed out" ;;
	3) STALLS=$((STALLS + 1)) && note "round $round: implementer stalled; evaluating its diff" ;;
	*) note "round $round: implementer exited without a report" ;;
	esac
	violations=$(enforce_paths implementer "$WT" "$dir/implementer.md")
	if [ -n "$violations" ]; then
		VIOLATIONS=$((VIOLATIONS + 1))
		printf '%s\n' "$violations" >"$WT/$dir/violations.txt"
		note "round $round: reverted changes outside the allowed paths: ${violations//$'\n'/, }"
	fi
}

# fitness_step ROUND: returns 0 when every gate passes and no path was violated.
fitness_step() {
	local round=$1 dir=$WT/$RUN_REL/round-$1
	local pass=0
	run_fitness "$WT" "$dir/fitness" || pass=1
	[ -f "$dir/fitness.json" ] || die "fitness produced no result for round $round"
	[ -f "$dir/violations.txt" ] && pass=1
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
		} >"$dir/feedback.md"
		note "round $round: fitness gates failed"
		return 1
	fi
	[ "$round" -eq 1 ] && FIRST_ROUND_PASS=true
	note "round $round: fitness gates pass"
}

# evaluate_step ROUND: sets VERDICT to APPROVE, REVISE or NEEDS_GUIDANCE. Not called in $(...),
# so its counters survive.
evaluate_step() {
	local round=$1 dir=$WT/$RUN_REL/round-$1 attempt status started verdict=''
	for attempt in 1 2; do
		started=$SECONDS
		status=0
		run_agent evaluator "$WT" "$dir/evaluation.md" "$TIMEOUT_EVALUATOR_S" readonly \
			"$(prompt_evaluator "$round")" || status=$?
		SECONDS_EVALUATOR=$((SECONDS_EVALUATOR + SECONDS - started))
		[ "$status" -eq 2 ] && TIMEOUTS=$((TIMEOUTS + 1))
		[ -s "$dir/evaluation.md" ] && break
		note "round $round: evaluator attempt $attempt wrote no verdict (status $status)"
	done
	if [ -s "$dir/evaluation.md" ]; then
		verdict=$(grep -m 1 -oE 'VERDICT:[*_[:space:]]*(APPROVE|REVISE|NEEDS_GUIDANCE)' \
			"$dir/evaluation.md" | grep -oE 'APPROVE|REVISE|NEEDS_GUIDANCE' || true)
		cp "$dir/evaluation.md" "$dir/feedback.md"
	else
		printf 'VERDICT: REVISE\n\nThe evaluator failed twice; re-check the plan.\n' >"$dir/feedback.md"
	fi
	[ -n "$verdict" ] || verdict=REVISE
	note "round $round: evaluator verdict $verdict"
	VERDICT=$verdict
}

round_comment() {
	local round=$1 verdict=$2 dir=$WT/$RUN_REL/round-$1 file
	online && [ -n "$PR_URL" ] || return 0
	file=$FACTORY_STATE/prompts/$ID-comment-$round.md
	{
		printf '%s\n## Round %s of %s: %s\n\n' "$MARKER" "$round" "$ROUNDS_MAX" "$verdict"
		cat "$dir/fitness.md"
		printf '\n<details><summary>Feedback</summary>\n\n'
		cat "$dir/feedback.md"
		printf '\n</details>\n'
	} >"$file"
	truncate_for_github "$file" >"$file.cut"
	gh pr comment "$PR_URL" --body-file "$file.cut" >/dev/null || log "could not comment on PR"
}

rounds_phase() {
	local round verdict
	for round in $(seq 1 "$ROUNDS_MAX"); do
		ROUNDS=$round
		status_update "$ID round $round/$ROUNDS_MAX: implementing"
		implement_step "$round"
		verdict=REVISE
		if fitness_step "$round"; then
			status_update "$ID round $round/$ROUNDS_MAX: evaluating"
			evaluate_step "$round"
			verdict=$VERDICT
		fi
		worktree_commit "$WT" "$ID: round $round ($verdict)"
		online && g -C "$WT" push --quiet origin "$BRANCH"
		round_comment "$round" "$verdict"
		case $verdict in
		APPROVE) OUTCOME=approved && return 0 ;;
		NEEDS_GUIDANCE)
			OUTCOME=blocked REASON="the evaluator needs guidance"
			QUESTION_FILE=$WT/$RUN_REL/round-$round/evaluation.md
			return 1
			;;
		*) REVISE_ROUNDS=$((REVISE_ROUNDS + 1)) ;;
		esac
	done
	OUTCOME=failed REASON="no approval after $ROUNDS_MAX rounds"
	QUESTION_FILE=$WT/$RUN_REL/round-$ROUNDS_MAX/feedback.md
	return 1
}

# ---------------------------------------------------------------------------------------------
# Finishing: merge on approval, otherwise ask the owner. The retro runs either way.

finish_approved() {
	local fitness=$WT/$RUN_REL/round-$ROUNDS/fitness.json
	jq -c --arg task "$ID" --arg date "$(date -u +%FT%TZ)" --argjson rounds "$ROUNDS" \
		'{task: $task, date: $date, rounds: $rounds, metrics: .metrics}' "$fitness" \
		>>"$WT/fitness/history.jsonl"
	worktree_commit "$WT" "$ID: record fitness history"
	if online; then
		g -C "$WT" push --quiet origin "$BRANCH"
		(cd "$FACTORY_STATE" && gh pr merge "$PR_URL" --repo "$FACTORY_REPO" --squash \
			--delete-branch --subject "$ID: $TITLE") || {
			OUTCOME=blocked REASON="approved, but the merge failed (conflict with main?)"
			QUESTION_FILE=$WT/$RUN_REL/orchestrator.md
			return 1
		}
		main_sync
	else
		g -C "$FACTORY_HOME" merge --squash --quiet "$BRANCH"
		g -C "$FACTORY_HOME" commit --quiet -m "$ID: $TITLE"
	fi
	backlog_set_status "$ID" "done"
	nits_followup
	main_commit "factory: $ID done" BACKLOG.md
	note "merged after $ROUNDS round(s)"
	notify "Merged $ID" "$TITLE: approved after $ROUNDS round(s)" default "$PR_URL"
}

# Nits from an approved evaluation become a follow-up task at the bottom of the backlog, so they
# have an owner instead of vanishing with the merge. A follow-up never spawns another follow-up:
# that would let nits chain forever. The nits are quoted so no line can parse as a task header
# or status line.
nits_followup() {
	local evaluation=$WT/$RUN_REL/round-$ROUNDS/evaluation.md nits next
	[ -f "$evaluation" ] || return 0
	local task
	task=$(backlog_task "$ID") # Not piped into grep -q: SIGPIPE would fail it under pipefail.
	if grep -q '^origin: nits of ' <<<"$task"; then return 0; fi
	nits=$(awk '/^##+[[:space:]]*Nits/ { on = 1; next } /^##/ { on = 0 } on' "$evaluation")
	grep -qviE '^[[:space:]]*(-[[:space:]]*)?(none\.?)?[[:space:]]*$' <<<"$nits" || return 0
	next=$(backlog_next_id)
	{
		printf '\n## %s: Follow up the evaluator nits from %s\nstatus: todo\n' "$next" "$ID"
		printf 'origin: nits of %s\n\n' "$ID"
		printf 'The evaluator approved %s (%s) with these non-blocking nits. ' "$ID" "$TITLE"
		printf 'Fix the ones that still hold; drop the others with a reason.\n\n'
		sed 's/^/> /' <<<"$nits"
		printf '\n### Acceptance\n- Every nit above is fixed, or dropped with a reason in the report.\n'
	} >>"$(backlog_file)"
	note "nits queued as $next"
}

finish_unapproved() {
	local body=$FACTORY_STATE/prompts/$ID-question.md url
	note "not approved: $REASON"
	if online && [ -n "$PR_URL" ]; then
		gh pr close "$PR_URL" --comment "$MARKER Closed: $REASON. The branch is kept." >/dev/null ||
			true
	fi
	{
		printf '%s\nTask **%s** (%s) needs guidance: %s.\n\n' "$MARKER" "$ID" "$TITLE" "$REASON"
		[ -n "$PR_URL" ] && printf 'Pull request: %s\n\n' "$PR_URL"
		printf 'Run journal: `%s` (on main once the retro lands).\n\n' "$RUN_REL"
		[ -n "$QUESTION_FILE" ] && [ -f "$QUESTION_FILE" ] && cat "$QUESTION_FILE"
		printf '\n\n---\nReply with a comment. The factory reads comments from the owner, '
		printf 'adds them to the task as guidance and queues the task again.\n'
	} >"$body"
	truncate_for_github "$body" >"$body.cut"
	url=$(gh_issue "[$ID] Guidance needed: $TITLE" "$body.cut" factory:question)
	backlog_set_status "$ID" blocked
	main_commit "factory: $ID blocked ($REASON)" BACKLOG.md
	notify "$ID needs guidance" "$REASON" high "$url"
}

# ---------------------------------------------------------------------------------------------
# Retro: always. The only phase that changes the factory itself, under the ratchet rule.

# plan_prediction: the planner's predicted fitness metrics (a JSON object), or null.
plan_prediction() {
	local plan=$WT/$RUN_REL/plan.md prediction
	[ -s "$plan" ] || { echo null; return 0; }
	prediction=$(awk '/^```fitness-prediction/ { on = 1; next } /^```/ { on = 0 } on' "$plan" |
		jq -c 'with_entries(select(.value | type == "number"))' 2>/dev/null || true)
	printf '%s\n' "${prediction:-null}"
}

# plan_actual PREDICTION: the measured values of the predicted metrics, from the last round.
plan_actual() {
	local fitness
	fitness=$(ls "$WT/$RUN_REL"/round-*/fitness.json 2>/dev/null | tail -n 1 || true)
	if [ "$1" = null ] || [ -z "$fitness" ]; then echo null; return 0; fi
	jq -c --argjson p "$1" '.metrics as $m | $p | with_entries(.value = $m[.key])' "$fitness"
}

record_metrics() {
	local file=$1 predicted actual
	predicted=$(plan_prediction)
	actual=$(plan_actual "$predicted")
	jq -nc --argjson predicted "$predicted" --argjson actual "$actual" --arg task "$ID" --arg attempt "$STAMP" --arg title "$TITLE" --arg outcome "$OUTCOME" \
		--arg reason "$REASON" --argjson rounds "$ROUNDS" --arg date "$(date -u +%FT%TZ)" \
		--argjson planner "$SECONDS_PLANNER" --argjson implementer "$SECONDS_IMPLEMENTER" \
		--argjson evaluator "$SECONDS_EVALUATOR" --argjson first "$FIRST_ROUND_PASS" \
		--argjson fitness_fail "$FITNESS_FAIL_ROUNDS" --argjson revise "$REVISE_ROUNDS" \
		--argjson violations "$VIOLATIONS" --argjson stalls "$STALLS" \
		--argjson timeouts "$TIMEOUTS" --arg mp "$MODEL_PLANNER" --arg mi "$MODEL_IMPLEMENTER" \
		--arg me "$MODEL_EVALUATOR" --arg mr "$MODEL_RETRO" '{
			task: $task, attempt: $attempt, title: $title, date: $date, outcome: $outcome,
			reason: $reason, rounds: $rounds,
			seconds: {planner: $planner, implementer: $implementer, evaluator: $evaluator},
			first_round_fitness_pass: $first, fitness_fail_rounds: $fitness_fail,
			revise_rounds: $revise, path_violations: $violations, stalls: $stalls,
			timeouts: $timeouts,
			plan_prediction: $predicted, plan_actual: $actual,
			models: {planner: $mp, implementer: $mi, evaluator: $me, retro: $mr}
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
		printf -- '- `factory/lessons.md`, `factory/agents/*.md`, `fitness/manifest.json`.\n\n'
		printf 'Metrics the analyzer already measures (for new fitness functions): %s.\n\n' "$metrics"
		printf 'Write `%s/retro.md`. You may also edit `factory/lessons.md` ' "$RUN_REL"
		printf '(at most %s lines), the Guidance section of `factory/agents/*.md`, ' "$LESSONS_LINES_MAX"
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
	if [ "$(wc -l <"$retro_wt/factory/lessons.md")" -gt "$LESSONS_LINES_MAX" ]; then
		printf 'factory/lessons.md (over %s lines)\n' "$LESSONS_LINES_MAX"
		g -C "$retro_wt" checkout --quiet HEAD -- factory/lessons.md
	fi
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
	if [ ! -d "$retro_wt/$RUN_REL" ]; then
		mkdir -p "$retro_wt/$RUN_REL"
		cp -R "$WT/$RUN_REL/." "$retro_wt/$RUN_REL/"
	fi
	record_metrics "$retro_wt/factory/metrics.jsonl"
	worktree_commit "$retro_wt" "$ID: run journal and metrics"
	run_agent retro "$retro_wt" "$retro_wt/$RUN_REL/retro.md" "$TIMEOUT_RETRO_S" write \
		"$(prompt_retro "$retro_wt")" || log "retro wrote no retro.md"
	reverted=$(enforce_retro "$retro_wt")
	if [ -n "$reverted" ]; then
		printf '\n## Reverted by the orchestrator\n\n%s\n' "$(sed 's/^/- /' <<<"$reverted")" \
			>>"$retro_wt/$RUN_REL/retro.md"
		log "retro changes reverted: ${reverted//$'\n'/, }"
	fi
	worktree_commit "$retro_wt" "factory: retro for $ID"
	retro_publish "$retro_wt" "$branch"
	retro_proposals "$retro_wt/$RUN_REL/retro.md"
	worktree_remove "$retro_wt"
}

retro_publish() {
	local retro_wt=$1 branch=$2
	if online; then
		push_main "$retro_wt" || die "could not push the retro for $ID"
		main_sync
	else
		g -C "$FACTORY_HOME" merge --ff-only --quiet "$branch"
	fi
	g -C "$FACTORY_HOME" branch -D "$branch" >/dev/null 2>&1 || true
}

# Proposals need the humans: new fitness functions, process changes, backlog tasks.
retro_proposals() {
	local retro=$1 proposals body=$FACTORY_STATE/prompts/$ID-proposals.md
	[ -s "$retro" ] || return 0
	proposals=$(awk '/^## Proposals/ { on = 1; next } /^## / { on = 0 } on' "$retro")
	grep -qvE '^[[:space:]]*(-[[:space:]]*)?(none\.?)?[[:space:]]*$' -i <<<"$proposals" || return 0
	printf '%s\nFrom the retro for %s (%s).\n\n%s\n' "$MARKER" "$ID" "$TITLE" "$proposals" >"$body"
	gh_issue "[$ID] Retro proposals" "$body" factory:proposal >/dev/null
	notify "Retro proposals from $ID" "$(head -c 300 <<<"$proposals")"
}

# ---------------------------------------------------------------------------------------------
# Status: one pinned issue (online) and $FACTORY_STATE/status.md, rewritten as work progresses.

status_body() {
	local metrics=$FACTORY_HOME/factory/metrics.jsonl
	printf '%s\n# Factory status\n\n_Updated %s on %s_\n\n**Now:** %s\n\n' \
		"$MARKER" "$(date -u '+%F %TZ')" "$(hostname)" "$1"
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
	local body=$FACTORY_STATE/status.md number
	status_body "$1" >"$body"
	online || return 0
	number=$(gh issue list --repo "$FACTORY_REPO" --label factory:status --state open \
		--json number --jq '.[0].number // empty' 2>/dev/null || true)
	if [ -z "$number" ]; then
		gh issue create --repo "$FACTORY_REPO" --title "Factory status" --body-file "$body" \
			--label factory:status >/dev/null 2>&1 || return 0
		number=$(gh issue list --repo "$FACTORY_REPO" --label factory:status --state open \
			--json number --jq '.[0].number // empty')
		gh issue pin "$number" --repo "$FACTORY_REPO" >/dev/null 2>&1 || true
	fi
	gh issue edit "$number" --repo "$FACTORY_REPO" --body-file "$body" >/dev/null 2>&1 || true
}

# ---------------------------------------------------------------------------------------------

run_task() {
	task_start "$1"
	if plan_phase && rounds_phase; then
		finish_approved || finish_unapproved
	else
		finish_unapproved
	fi
	retro_phase
	status_update "Finished $ID ($OUTCOME). Picking the next task."
	worktree_remove "$WT"
	# Keep unmerged work reachable: online it lives on the remote branch, offline only locally.
	if online || [ "$OUTCOME" = approved ]; then
		g -C "$FACTORY_HOME" branch -D "$BRANCH" >/dev/null 2>&1 || true
	fi
}

main() {
	local status=0 problems id
	preflight || status=$?
	[ "$status" -eq 0 ] || return "$status"
	main_sync
	reset_stale
	process_answers
	problems=$(backlog_check)
	if [ -n "$problems" ]; then
		log "BACKLOG.md is invalid: ${problems//$'\n'/; }"
		notify "BACKLOG.md is invalid" "$problems" high
		return 75
	fi
	id=$(backlog_next)
	if [ -z "$id" ]; then
		status_update "Idle: no todo tasks in BACKLOG.md."
		return 3
	fi
	run_task "$id"
}

main "$@"
exit $?
