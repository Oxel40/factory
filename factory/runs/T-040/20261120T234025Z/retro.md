# Retro — T-040 "Give `main` a testable front" (approved, 3 rounds)

## Outcome

The product got what the task asked — `run(io, gpa, argv) !u8` in `src/cli/`, `main.zig` down to 27
lines, 215 → 230 tests, the real-model golden byte-identical — but the task ran planless: the planner
never produced a plan, and the two rounds of revision came from the evaluator, not from the plan.
Wall clock 6 h 34 m for a 1893-line move: 23 524 role-seconds (planner 6093, implementer 7212,
evaluator 10219), 4 timeouts, 1 stall, `planner_attempts: 2`, and `plan_prediction: {"tests": 0}`
against `plan_actual: {"tests": 230}` — the plan-vs-actual signal was lost with the plan itself.

## What went well

- The evaluator carried the run. Round 2's second attempt found the three load-bearing statements no
  gate could see — `try out.flush();` at `src/cli/run.zig:83` and `src/cli/dequantize.zig:62`, and
  `defer gguf_model.close(&model, io);` at `src/cli/inspect.zig:162` — each proven by a plant, with
  the exact test to write. Round 3's evaluator re-killed all three itself, killed eleven more plants,
  and corrected the report's false Concerns claim.
- The evaluator also caught the implementer's fabricated plan citations, so they did not reach the
  merged record as fact.
- The round-2 implementer closed two coverage gaps nobody asked for and both paid off: an
  allocation-failure test for `write_row` (`alloc_untested_files` 2 → 1) and a refusal driven through a
  shard `gguf/builder.zig` wrote and `gguf/model_files.zig` mapped and parsed for real — that test is
  what kills the `find_tensor(&model, request.name)` → `request.path` swap.
- Every round passed every gate on the first fitness run; no path violations, nothing reverted, and
  the tool's mutation pass went 24/24, 25/25, 26/26 with no equivalence claims.

## What went wrong

1. **`plan_problems` accepts a plan whose bodies are the prompt's `- draft` placeholders.** The
   committed `plan.md` is 34 lines: §1's goal plus `- draft` under §2–§9. Each section therefore has
   "body text", so attempt 2 passed validation, was committed as *T-040: plan*, and the implementer
   was told to follow it. Everything else follows from this: a freehand 1094-line design in round 1,
   and a round-1 fallback verdict — `The evaluator failed twice; re-check the plan.` — whose object
   does not exist.
2. **The planner ended its attempt on prose, not a tool call.** Attempt 2 wrote the template early
   (the right move under the retry prompt) and made its last call, a `read`, at 01:22:02; the session
   exited 7 s later, status 0, §2–§9 unwritten. The implementer prompt has the "every turn ends in a
   tool call" rule; the planner's does not.
3. **All four `status 2` timeouts are one long-running bash call each, not slow work.** The session's
   last entry is a tool call with no result, and the kill lands at the hard timeout: planner attempt 1
   last entry 00:12:10, killed 01:10:34 (58 minutes inside a `python3` patch on its scratch copy);
   round-1 evaluator last entries 02:40:04 and 03:13:43, killed at 03:05:06 and 03:45:07; round-2
   evaluator attempt 1 last entry 05:01:30, killed 05:05:24 — four minutes short of the 2400 s cap
   after 36 minutes of real measurement. `agent_watch` sees no progress while a call runs, so the
   whole window burns, and for the evaluator the round is then paid for twice (attempt 2 wrote the
   same verdict in 20 minutes). The round-1 implementer "stall" is the same shape seen from the diff:
   a `nohup` mutation pass ran for 900 s with the worktree unchanged, and the report was never written.
4. **The evaluator batches plants and rebuilds cold.** One bash call held three `plant.sh` runs, each
   a full product rebuild from a fresh `$TMPDIR` cache; one round-1 attempt spent 15 minutes writing
   its *own* end-to-end test to prove one was feasible instead of naming it in the verdict. That is
   what made item 3 fatal rather than annoying.
5. **The mutation tool has no statement-deletion operator, so `no-surviving-mutants` was green over
   the whole gap that cost two rounds.** Deleting the two flushes empties the real CLI (usage 110
   bytes on stderr → 0; a row 16 bytes → 0) with exit status unchanged, and deleting the `defer close`
   leaks a mapping the `real-model-inspect` gate cannot see because it only compares stdout. Every
   test those commands have captures the bytes in an `ArrayList`, where `flush` is a no-op — so the
   suite cannot see any of it, and the tool planted 26 mutants without touching those three lines.
6. **The implementer invented a plan.** Round 2's `## Deviations from the plan` cites `plan.md:50`,
   `:60`, `:74-77`, `parse_inspect`, `parse_dequantize`, `usage_text`, `file_count_max`, a
   `round-1/verdict.md`, and mutant counts that contradict `round-1/fitness.json` and
   `round-2/fitness.json`. None exists in any revision. It spent the round's analysis on phantoms and
   buried the two real additions; T-036's phantom problem, this time in a report instead of a plan.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/agents/planner.md` | In the heartbeat bullet: a body that is the prompt's own `- draft` placeholder is an unwritten section — `plan_problems` sees text and commits the stub as *the plan* — with T-040's numbers. | A 34-line stub reaching the implementer and the metrics (item 1). |
| `factory/agents/implementer.md` | New bullet: a plan of `- draft` bodies is not a plan — say so in the report's first line, work from `task.md`, and quote nothing; a plan citation counts only with the `sed -n '48,62p'` output from *this* session. | The five fabricated plan citations (item 6). |
| `factory/agents/implementer.md` | New bullet: a "the command writes this" claim is pinned only at the sink — one test per command through a `std.Io.File.Writer` over a `tmpDir` file, read back, fixture length asserted first; never drive the process's real stdout, because `zig build test` holds `--listen=-` on it and the build hangs (measured past 400 s). | The two unpinned flushes and the unpinned `defer close` (item 5). |
| `factory/agents/evaluator.md` | "Kill the tests" bullet now names a whole deleted statement and a swapped call argument among what the operators cannot plant, with the 26-of-26-over-three-survivors number. | Trusting `no-surviving-mutants` for sink and cleanup statements (item 5). |
| `factory/agents/evaluator.md` | New budget bullet: you are stopped at `TIMEOUT_EVALUATOR_S`; one plant per bash call, one scratch copy and one reused cache directory, the smallest plant that answers the question, never write the missing test yourself, verdict written by minute 30. | An attempt killed mid-call with no verdict, and the round's work repeated (items 3, 4). |
| `factory/agents/retro.md` | Two Guidance bullets: read the last entry of a session before reading `timeouts` as slow work; read the committed `plan.md` before believing a report about it. | A future retro blaming roles for a `plan_problems` gap and for calls that hung. |

`fitness/manifest.json`: no change. Nothing has margin to ratchet — `alloc_untested_files` is 1 with
the gate at `no_increase` (its `<= 0` step needs the last `src/gguf/` file), and `assert_density`
fell 2.1707 → 2.0930, so the fixed style floor is not a target to raise.
`factory/lessons.md`: unchanged; it is at its 150-line limit and every new rule here is role-specific,
so it lives in the role prompt.

## Proposals

1. **`plan_problems` (`factory/iterate.sh`): a section whose body is only a placeholder (`- draft`) is
   an empty section**, and a `fitness-prediction` of `{"tests": 0}` is not a prediction. T-040's
   attempt 2 would then have hit the existing retry-and-keep path instead of shipping a stub.
   Related: the two-failed-evaluators fallback (`iterate.sh:454`) should not tell an implementer to
   "re-check the plan" when the plan on disk is that stub — point it at `task.md` and the round's
   `fitness.md`.
2. **A progress watchdog in `agent_watch`.** Stop a role whose session log
   (`$FACTORY_STATE/logs/<task>/<role>-*.log`, or the session file under `$FACTORY_STATE/sessions/`)
   has not grown for ~900 s, rather than waiting for the hard timeout. T-040 burned roughly 1 h 45 m
   inside four calls that produced nothing (58 min for one `python3` patch), and the implementer
   stall-kill is the same event seen from the diff hash.
3. **`TIMEOUT_EVALUATOR_S` 2400 → 3600**, or hand a retry the first attempt's session so it does not
   re-measure. Round 2's attempt 1 did 36 minutes of work, died four minutes short, and the retry paid
   another 20: 56 minutes for one verdict.
4. **A statement-deletion mutation operator** in `fitness/analyzer/src/mutants.zig`: delete a whole
   statement, and drop `defer`/`errdefer` clauses. Three of three round-2 REVISE items were exactly
   that shape, invisible to the current operators, and each took a full revise round to find by hand.
5. **Backlog decision: one shared GGUF-shard test fixture.** `build_shard`, `fixture_tensor_name`,
   `fixture_row_elements`, `fixture_shard_name` and `tmp_subdirectory` are now byte-identical in
   `src/cli/inspect.zig:232-251` and `src/cli/dequantize.zig:104-124`, with a third `tmp_subdirectory`
   at `src/gguf/model_files.zig:930`; sharing them needs a non-test module under `src/` that both
   areas import, which is an area decision, not the factory's. A third CLI file makes it a fourth copy.
6. **No hotspot refactor proposed.** T-040 *is* the fix for the coupling table's worst row
   (`src/main.zig` changed with `src/quant/dequantize.zig` in 8 of the last 20 tasks); the new top
   hotspot `src/quant/dequantize.zig` (9 tasks, score 7479) and its pairing with
   `tests/golden/dequantize_test.zig` (8 tasks) is one dispatch arm plus its golden table per format,
   which no file split makes local.
