# Retro — T-028 (20261119T195320Z)

## Outcome

Approved in round 1: all five T-027 nits fixed in `tests/golden/framing_test.zig`,
`tests/golden/gen/dequant.c` and the regenerated `tests/golden/quant/README.md`; every gate passed
and all 18 fitness metrics matched the plan's `fitness-prediction` exactly (`tests` 131 → 133,
`assert_density` 2.4023, `loc` 6472). ~44 min of agent time (planner 1006 s, implementer 600 s,
evaluator 1065 s), no path violations, no stall, no timeout. The evaluator re-measured all 13
checksum literals itself, regenerated the goldens (13 `.bin` byte-identical, README md5 match), and
killed 20 of 22 hand-planted mutants, including the five data survivors T-027 left.

## What went well

- The plan was *measured*, not reasoned: its numstat prediction (69/3, 29/15, 26/26) came true to
  the line, its §6 step 8 command reproduced exactly, and its §8 metrics matched to 16 digits.
  `plan_prediction` == `plan_actual` for every key — the best plan-vs-actual signal in the log.
- The implementer refused two plan comments instead of copying them, and both refusals were true
  corrections: Strata's `ggml/src/ggml.c:663` *does* have a `[GGML_TYPE_F32]` type-traits entry (it
  sets no `to_float`), and a missing value section fails at `try read_sample` with `TruncatedSample`,
  not at the pair count the plan's comment pointed at. That is the "a dictated comment is a claim"
  lesson working: T-025 lost a round to exactly this, T-028 lost nothing.
- The evaluator did not treat `mutants_planted 0` as "nothing to check": it hand-planted 8 data
  mutants in the golden bytes and 12 in the new Zig, and named the two survivors as mutants of a
  test's own comparison — no test can kill those, and it said why.

## What went wrong

1. **Comment prose is now the factory's residual defect class, and the plan still dictates it
   unverified.** T-025 and T-028 exist *only* to fix comments; T-027 left 2 comment/assert nits and
   T-028 left 3 more ("pins the goldens bit for bit" for a 64-bit hash, an ambiguous "over those
   bytes", odd digit grouping). The planner verifies every *number* in a scratch copy and no
   *sentence*: its scratch run proves nothing about "ggml's table has no entry for GGML_TYPE_F32"
   (false) or "fails here" (points at the wrong line). The existing planner lesson says a comment is
   a claim but names only the in-tree shapes, so the planner kept shipping the two shapes T-028
   showed: a recalled fact about another repo, and a test comment naming where an input fails.
2. **A plan-dictated assert with a hypothetical justification survived the vacuous gate again.**
   `checksum`'s `assert(bytes.len > 0)` over `@embedFile` inputs that are all non-empty: the plan
   justified it as "an embedded empty file trips it" — an input the suite does not have. The gate
   (`vacuous_asserts 0`) cannot see it, so it reached the tree and became the third nit of that class
   after T-010's and T-027's.
3. **A lesson about the factory's own plumbing had gone stale and was costing evaluators work.**
   `factory/lessons.md` still said `run_fitness` never sets `FITNESS_MUTATION_BASE` and the Mutation
   section is absent; `factory/lib.sh:330` has taken the task base since, and `iterate.sh:245` passes
   it every round. T-026's and T-027's evaluators each re-ran `fitness/mutate.sh` by hand on the
   strength of that lesson. Nobody notices such a drift because only the retro reads the lessons
   against the current factory code.
4. Small: plan §8 wrote "`real-model-inspect` — gate is on (`no_decrease` to 1)"; the function was
   advisory with `op == 1`. Harmless here only because the metric measured 1.

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/lessons.md` (All roles, assert bullet) | Added the shape the gate cannot see: an argument precondition no fixture can reach — `assert(bytes.len > 0)` over `@embedFile` inputs that are all non-empty, justified by a hypothetical file (T-028's nit 3). | Another un-fireable assert arriving with a plausible justification and a green `vacuous_asserts`. |
| `factory/lessons.md` (Planner, comment bullet) | Named the three recurring shapes and the one-line check for each: grep the *other* repo for a claim about it (`ggml.c:663` has a `GGML_TYPE_F32` entry, it sets no `to_float`); feed the input a test comment says fails "here" and quote the error (`TruncatedSample` at `try read_sample`); state the mechanism's real guarantee (a 64-bit checksum moves when a byte changes or two samples swap — it does not "pin the goldens bit for bit"). | Plan-dictated false comments, the defect that has cost one round (T-025) and two whole follow-up tasks (T-025, T-028). |
| `factory/lessons.md` (Evaluator) | Replaced the stale "`run_fitness` never sets `FITNESS_MUTATION_BASE`, the Mutation section is absent — run `mutate.sh` yourself" with the truth (the base is passed; a pass runs every round, its survivors are in `round-N/fitness.json`), plus the 0-planted case: it plants only in the `src/` lines the task changed, so for a `tests/`-or-C diff the judgment is the evaluator's — plant data mutants (flip one byte of each golden `.bin`, swap a file's two samples). | An evaluator re-running a mutation pass the orchestrator already ran, and "0 planted" read as "nothing to judge". |
| `factory/lessons.md` (pruning) | Merged examples in the Zig-anchor, guard-ordering, arithmetic-verification, caller-owned-buffer and inert-declaration bullets to pay for the additions; file back to its 150-line limit. | Lesson file drifting over its limit and losing the newest lesson to truncation. |
| `fitness/manifest.json` | `real-model-inspect`: advisory → gate (`== 1`), as its own description pre-authorized. Measured 1 in every round since M0 closed (T-026, T-027, T-028); a null metric (model absent) still passes, per `evaluate.jq`. `factory/ratchet.sh` accepts it. | Silent regression of M0's done-criterion — `app inspect` on the real model drifting from `fitness/holistic/inspect.expected` while every other gate stays green. |
| `factory/agents/retro.md` (Guidance) | Check a lesson about the factory's own plumbing against the current `factory/*.sh` before keeping it; fix the stale lesson instead of appending a correction. | The `FITNESS_MUTATION_BASE` drift above, which only the retro can catch. |

## Proposals

1. **Close T-029 or rewrite it.** Its whole nit list is "Nothing to fix in this change … noted only
   so the flip is not mistaken for over-permissiveness". A task is queued that changes nothing, and
   the loop will spend a planner, an implementer and an evaluator on it. Suggested rule: create a
   "follow up the nits" backlog task only when the nit list names a change; otherwise the retro
   records the note in the run journal and the task is never opened.
2. **A fitness function over the golden data.** `fitness/mutate.sh` plants only in `src/*.zig`, so
   four tasks in a row (T-025, T-026, T-027, T-028) reported `mutants_planted 0` and an empty
   `mutation_score`, while `tests/golden/quant/*.bin` — M1's measuring instrument against which every
   dequantizer will be judged bit-exact — gets no mechanical check that a flipped byte is noticed.
   Needs a new measurement, so it is a human call: flip one byte of each golden file and swap two
   samples of one file in a scratch copy; the suite must fail. It is fast (each run is one `zig test`
   of the golden module) and it is exactly what T-028's evaluator did by hand.
3. **Decide what a nit is worth.** Three of T-028's five nits are cosmetic (digit grouping
   `10_995_116_282_11`, one ambiguous comment line, one comment that only *needs* to name how to
   refresh the literals). If the evaluator tagged nits as "fix when the next task touches this file"
   versus "must fix before M1 builds on it", the humans could batch the cosmetic ones into the next
   real task instead of opening another follow-up task. That is a process change in the evaluator's
   contract, which the retro may not edit.
