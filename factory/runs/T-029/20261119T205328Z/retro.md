# Retro — T-029: Follow up the evaluator nits from T-026

## Outcome

The single nit T-026 left asked for nothing, so the round was a **zero-line product round**: its
deliverable was the report carrying the nit, the re-measured evidence, and a numbered drop reason.
Approved in 1 round with every gate green and all 19 metrics identical to the baseline
(`plan_actual` == `plan_prediction`), for 1022 agent-seconds (planner 556, implementer 226,
evaluator 240) and an 18-minute cycle (20:53:35Z → 21:11:10Z).

## What went well

- The plan named the only real risk — invented work — and guarded it mechanically (`git status
  --short`, `git diff --numstat` print nothing; any metric moving off the baseline would have meant
  an unauthorized edit). The implementer obeyed it exactly; the evaluator confirmed the product diff
  over `src tests bench build.zig build.zig.zon` is empty.
- The nit was split into three factual claims (C1 phrase list contains `the acceptance`, C2 it does
  not contain `the example file`, C3 the manifest flip is in place), each with the one command that
  measures it. Implementer and evaluator each re-ran the probes independently and got the same
  `1, 0, 1`; the four class greps and the widened borderline grep were re-ruled identically in all
  three documents.
- The round refused to help: no probe file inside `tests/`, no phrase-list edit in either direction,
  no whole-tree mutation pass (the T-022 stall shape).

## What went wrong

1. **The task should not have existed.** Root chain: T-026's evaluator put retro-directed commentary
   ("noted only so the flip is not mistaken for over-permissiveness") under `## Nits (non-blocking)`;
   `factory/iterate.sh:366-383 nits_followup` quotes every non-empty `## Nits` section into a
   follow-up backlog task, and its skip test accepts only blank lines or `- None`, so a bullet
   starting "Nothing to fix in this change" queued T-029. *Why did the evaluator write that there?*
   Its prompt says nits are non-blocking but never says the heading is a machine-readable queue, so
   "non-blocking" read as "safe to note anything". The T-028 retro had already proposed closing or
   rewriting T-029 (proposal 1); the proposal sat open and the loop paid a cycle to conclude that no
   line needed changing.
2. **The report's one false claim was a claim about a tool's output.** `## Deviations from the plan`
   said the analyzer's `history_refs_first_line` "came back `null` in both the `summary` and the
   per-file record". Re-measured in this retro (analyzer `e86459468c35`, probe
   `// the acceptance names this case`): `.summary.history_refs_first_line` is `null` but
   `files[0].history_refs_first_line` is `1` (`0` for the unflagged probe) — the plan's pointer did
   work and the substitute was unnecessary. Root cause: one `jq` path was queried and its `null` was
   generalized to "both places" without printing the object. It cost only a nit — nit rounds do not
   spawn follow-ups (`iterate.sh:371`), so the false claim dies with the run — but it is the same
   shape as the planner's "never write a grep result from mental arithmetic", which the implementer
   prompt has no counterpart of.
3. Not a defect: the planner could not have short-circuited this. `NEEDS_GUIDANCE` is for
   ambiguity/contradiction/oversize, not for "this task asks for nothing", so planning the empty
   round was the honest option under its contract. The fix belongs upstream of the planner (see 1).

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/agents/evaluator.md` (Guidance) | `## Nits (non-blocking)` is parsed by `iterate.sh nits_followup` into a backlog task; only a blank section or a literal `None` skips it; every bullet must be a product change with `file:line`, and retro-directed observations go in their own section *below* it (the awk stops at the next `##`) — with T-026 → T-029 as the measured cost | another zero-line nit task built out of a note to the retro |
| `factory/agents/implementer.md` (Guidance) | a report claim about what a command printed is judged like a claim about the code: paste the output, and print the whole object before writing "absent" (T-029's half-false `history_refs_first_line` deviation) | an unverifiable/false negative claim about tool output in a report |

No `fitness/manifest.json` change: the round changed no product line, so nothing is newly met with
margin to ratchet — `no-history-comments` is already `history_refs <= 0` as a gate (T-026's flip) and
`real-model-inspect` is already a gate. No `factory/lessons.md` change (149/150 lines used; both
fixes are role-specific and went into the role prompts).

## Proposals

1. **Enforce the nit-filter in the orchestrator** (`factory/iterate.sh:366-383`): queue a "Follow up
   the evaluator nits from X" task only when at least one bullet under `## Nits` cites a path under
   the product paths (or is tagged actionable); otherwise record the notes in the run journal and open
   nothing. This restates T-028 proposal 1 with the price now measured: 1022 agent-seconds and one
   full cycle for an empty `src/` diff. The prompt fix landed this retro, but only the orchestrator
   can guarantee it.
2. **Make empty rounds measurable:** record `product_diff_lines` per round in `factory/metrics.jsonl`
   (`git diff --numstat` over `src tests bench build.zig build.zig.zon`). No current metric shows that
   a task changed nothing, so no threshold on it can exist. New measurement → human decision.
3. **The backlog is empty** (every task `done`). Next task should open M1: dequantize each of the 13
   formats to f32, bit-exact against the `tests/golden/quant/*.bin` goldens T-027 landed. Pair it with
   T-028's still-open proposal 2 — a fitness function that flips one byte of each golden (and swaps two
   samples of one file) and requires the suite to fail: M1's correctness rests entirely on those bytes
   and `mutate.sh` plants nothing outside `src/`.
4. **Nit throughput, still open (T-028 proposal 3):** four of the last twenty runs are nit follow-ups
   (T-024, T-025, T-028, T-029) and the last four reported `mutants_planted 0`. Tagging a nit at
   evaluation time as "fix when the next task touches this file" versus "must fix now" would let the
   cosmetic ones ride along instead of costing a cycle each. That is an evaluator-contract change,
   which the retro may not make.
