# Retro for T-005: GGUF tensor infos (attempt 20261119T003558Z)

## Outcome

Approved after 2 rounds — the factory's first round-1 REVISE. All fitness gates passed both
rounds; the evaluator's mutation run found that the plan's central safety claim ("the product cap
divides before the multiply, so nothing can overflow") survived all 56 tests as a multiply-first
mutant, and that a postcondition assert loop restated the guards above it. Round 2 was a 17+/4-
diff doing exactly the two prescribed fixes; round-2 approval carried full kill evidence.

## What went well

- The evaluator did exactly its job: 20 mutants in round 1, and it did not wave through the one
  survivor just because 19 died — it cited the plan's own doc comment making the claim. In round
  2 it re-ran the round-1 mutant against the round-1 tree to prove the new case was load-bearing.
- The implementer met three wrong literals in the plan's tests, fixed each to the closest correct
  thing (the `493_447`/`493_448` boundary pair, the spare-slot 1s, the round-up expectations), and
  flagged all three instead of silently deviating. The evaluator confirmed every deviation.
- Round 2 addressed only the feedback items; no scope creep, no deleted tests.

## What went wrong

Root causes, all planner-side:

1. **An ordering claim between a guard and an arithmetic step had no distinguishing input.** The
   plan's overflow-cap tests used products that fit `u64` (`{limit/2+1, 2}`, `{limit+256}`), so
   divide-first and multiply-first return the identical `TooManyElements`. The T-004 lesson
   already covers guard-vs-guard ordering ("an input that trips both"); this run hit the unrecorded
   sibling: for guard-vs-arithmetic, the input must make the avoided computation itself *fail*
   (product past `maxInt(u64)`), not merely exceed the limit. Cost: one full revise round
   (~50 min implementer+evaluator); total attempt 83 min vs 28–52 for T-001..T-004.
2. **The plan defended an unfireable assert with prose instead of checking the range.**
   `for (dimensions[0..dimension_count]) assert(dim >= 1)` came with "(it also covers slots the
   loop never touched)" — false for that exact slice. The deletion test (remove it, tests still
   pass) is what the plan never ran on its own §Design code.
3. **Test literals from mental arithmetic.** Three wrong expected values shipped (`493_297` as an
   overflow factor when `maxInt(u64)/row = 493_447`; `element_count` infos breaking the contract
   they assert; a round-up loop expecting `4096` for nonzero residues). The scratch-compile
   guidance was applied to metrics and API signatures, not to the plan's own numbers. The
   implementer absorbed all three, which buried the real blocker in noise.
4. **The plan skipped contract sections 6–9** (Steps, Tests, Fitness risks, Out of scope), so no
   `fitness-prediction` block was parsed and `metrics.jsonl` recorded `plan_prediction: null` —
   first task with no plan-vs-actual signal. (Factory-level: the orchestrator accepted a plan file
   without the block rather than bouncing it.)

Trend note: this is the third consecutive task where the plan authored either an unfireable assert
(T-003, T-004, T-005) or a surviving mutant (T-004, T-005). The lessons were aimed at the
implementer's code; these all originate in §Design, which is why they keep recurring.

## Changes made

- `factory/lessons.md` (All roles, assert lesson): added the slice-range restatement shape — a
  postcondition loop over the slots the preceding loop guarded is unfireable whatever prose
  accompanies it; the independent range is the one writes cannot reach. Prevents: round-1 item 2.
- `factory/lessons.md` (Planner, distinguishing-input lesson): added the arithmetic-ordering
  shape — a "cannot overflow because we divide first" claim needs a case whose true product passes
  the integer type; recorded the killing input `{element_count_max, element_count_max}`. Prevents:
  round-1 item 1.
- `factory/lessons.md` (Planner, new lesson): never write a test literal from mental arithmetic;
  compute expected numbers in the scratch copy and state the division beside boundary constants.
  Prevents: the three arithmetic bugs and the noise that hid the real blocker.
- `factory/agents/planner.md` (Guidance): compile the *test cases* in the scratch copy, not just
  the design — every expected number and every "Verified:" claim from running that mutant; and keep
  all contract sections so `fitness-prediction` is always parseable. Prevents: items 1–3 at the
  point of authorship, and the lost `plan_prediction` signal.
- `fitness/manifest.json`: ratcheted `function-length` `fn_lines_max <= 50` → `<= 45` (tree max has
  been 40 since T-003; the plan itself held `parse` to 45). Prevention: keeps the length gate
  honest as the tree grows; no failure this run behind it.

Not changed: implementer and evaluator prompts — both roles performed at or above standard this
run. No fitness function could have caught either blocker (both are semantic, and the analyzer
measures no mutation property), so nothing new was gated.

## Proposals

1. **T-007 task text must own `general.alignment`.** Both rounds' reports flag that `parse` and
   `data_start` take `alignment` as an assert-only precondition on a file-derived value: a corrupt
   `alignment == 0` panics the process. Add to T-007's acceptance: refuse a `general.alignment`
   that is not a power of two in 1..4096 before calling either. BACKLOG.md is human-owned.
2. **Re-upvote T-004 proposal 1 (`mutants_planted`/`mutants_killed` in metrics.jsonl).** This run
   put a price on it: the only difference between a 1-round and a 2-round approval was a mutation
   the evaluator ran and the plan did not. With the metric, "plan claimed ordering X, nobody ever
   mutated for it" becomes visible per task instead of found in prose at retro time.
3. **T-009 note (evaluator nit, both rounds):** `element_count`'s over-limit hand-built-info bound
   is prose only; calling it on an info past `element_count_max` panics on the unchecked multiply.
   If T-009 hand-builds infos, its plan should give `element_count` a real precondition assert.
