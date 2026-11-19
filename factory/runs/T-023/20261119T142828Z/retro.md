# Retro for T-023 — Remove M0's vacuous asserts, stale workarounds and history comments

## Outcome

Approved after 2 rounds (planner 1575 s, implementer 1246 s, evaluator 1740 s; 14:28:39Z →
15:44:50Z). Round 1 did all the real work — 9 → 0 `vacuous_asserts`, both stale alias pairs gone
with `recursive_fns` 0, the `open`/`close` anchor gone with both bodies still analyzed, one
`@intCast` in the shard loop, `main` moved to the top of the code section, the empty-path assert
deleted — and every gate was green, yet it was REVISE: 11 `src/` comments still narrated the
mutation tool or pointed at an external task document ("a mutant that deleted the guard", "the
three relations **the task** names", a quoted `pub const tensor_count_max: u64 = 4096` line).
Round 2 was comment-only, mechanically verified as comment-only by the evaluator, and approved.
The plan's `fitness-prediction` matched measurement on all 17 metrics except `loc` (6003 vs 6000).

## What went well

- The plan's scratch-copy probes held up under independent re-checking: the planted-identifier test
  that proves `open`/`close` are still analyzed without the anchor, the `for (1..count)` range probe
  (zero iterations at `count == 1`, panic at `count == 0`, unreachable because `split_count` refuses
  `count < 1`), and the byte-identical 41-line CLI report against the real 2-shard model on base and
  new build. Nothing the plan claimed had to be re-litigated.
- Earlier lessons landed. T-018's anchor was deleted exactly when its caller landed, as the lesson
  prescribes; the evaluator ran `fitness/mutate.sh` in-session (3 planted, 1 s) instead of
  hand-planting only; the plan put no mutation run in §6 Steps and no stray report file in §3.
- The implementer flagged the two borderline comments it found (`main.zig:44`, `builder.zig:237`)
  under Concerns and offered the one-word rewrites rather than deciding silently or breaking the
  plan's file list — which is what let round 1's evaluator widen the check in one step.
- The evaluator fixed the *check*, not just the code: it named the round-2 grep
  (`grep -rnE '\bmutants?\b|\btask\b' src`) and said the plan's §4.5 check was the gap, and it kept
  round 2 comment-only ("a round spent re-verifying them is wasted"). It also refused two easy
  "equivalent mutant" verdicts: the `slot + 1` survivors were killed by the real-model CLI run.

## What went wrong

- **The plan turned a class into a list of examples, and its check could not see the class.** The
  task's third bullet named a category ("task ids and review history"), with examples. §4.5 became 12
  exact rewrites and its check was `grep -rnE 'T-[0-9]{3}' src` — a grep for one *example* pattern.
  Veiled references ("the task", "this task") and tool narratives ("a mutant", "a `limit` mutant")
  are in the class and invisible to that grep, so a clean check was reported while 11 lines merged.
  Why not caught earlier: nothing measures it — every gate was green (see Proposals 2).
- **The narrow grep then decided the file list, which made the miss unfixable inside the round.**
  §3/§9 put `src/model/config.zig` off-limits *because that grep came back clean*, so when the
  implementer found two veiled references there and in `main.zig`, the plan's §9 ("do not churn
  comments that already carry information") answered by default. The open question could only reach
  the evaluator, and a decision the plan could have made in §Assumptions cost a full round
  (~30 min of the 76-minute attempt).
- Not a prediction problem, not a Zig problem, not an implementer problem: this task's
  `plan_prediction` was the most exact of the run, and every deviation the implementer reported was
  legitimate (the `.inspect` one-liner forced by the assert deletion, `exact_factor`'s declaration
  order).

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner) | New lesson: a sweep task is defined by its class, not the task text's examples; run the class grep (`grep -rnE 'T-[0-9]{3}\|\bmutants?\b\|\btask\b\|\bthe acceptance\b' src`) over the whole tree **before** §3 Files, since that grep — not the example grep — decides which files are in scope; rule on borderline instances in §Assumptions with the rewrite. | A plan whose check greps the examples reports clean while the class merges, and whose file list excludes files the class covers, forcing the question into a second round (this task's only revise round). |
| `factory/agents/planner.md` (Guidance) | `no-vacuous-asserts` described as `no_increase` off 0 since T-023 cleared the tree, replacing "off the 8 merged ones T-023 removes". | A planner reading the stale baseline as eight free vacuous asserts and writing one. The gate is now a hard zero. |
| `fitness/manifest.json` | Not changed — the tightening the task's acceptance asked for is blocked by the tool; see Proposals 1. | — |

## Proposals

1. **The accepted `no-vacuous-asserts` tightening still needs a human hand.** `factory/ratchet.sh`
   rejects *any* `op` change ("`op changed no_increase` -> `<=`"), so the move T-010 proposal 3
   accepted and T-023's acceptance restated would be reverted by `enforce_retro`; I verified it in
   this checkout (both `factory/ratchet.sh` and the installed `/home/erik/factory/factory/ratchet.sh`
   exit 1). Human edit: in `fitness/manifest.json`, set `no-vacuous-asserts` to `"op": "<=",
   "threshold": 0` (tree measures 0, so main stays green). Low urgency: the temporal gate is
   compared against the last `fitness/history.jsonl` entry, which is now 0, so any new vacuous assert
   already fails a round — the absolute threshold only protects the floor if history is reset.
2. **New measurement for the class the gate cannot see**: an analyzer metric for review history in
   `src/` comments — task ids, "mutant(s)", "the task"/"this task"/"the acceptance" as a noun for an
   external document, and comments that quote a source line (`pub const x: T = …`) — say
   `history_refs`, gated at `<= 0` next to `todo-markers` (which already works this way). This task
   spent its only revise round on exactly that class, and today the defense is a planner's grep plus
   one attentive evaluator.
3. **Reinforces T-022 proposal 3 (a two-shard model opened from a temp directory) and T-023 nit 4**:
   three of this run's survivors (`slot + 1` → `slot - 1`, → `slot`, `for (1..count)` →
   `for (0..count)`) and the dropped `slot.* = null` in `close` are distinguishable only by running
   the real 2-shard model. No test may open a file, so no unit test will ever see them, and no gate
   runs the CLI today. Cheap holistic check worth scheduling before M1 adds more of `open`'s callers.
4. Housekeeping: `mutation_score` is still `-` in both rounds' `fitness.md`, so `run_fitness` in
   `factory/lib.sh` is not yet passing `FITNESS_MUTATION_BASE` in the checkout the factory runs from
   (accepted in T-010 proposal 1, landed on a branch). The evaluator's lesson about running
   `fitness/mutate.sh` by hand is still load-bearing until that reaches main.
