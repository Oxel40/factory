# Retro T-079 — mRoPE reference op

## Outcome

Approved in one round: every gate green (`tests` 335 → 345, `loc` 17 684 → 18 352, 683 product diff
lines over 5 files), 49 of 51 tool mutants killed with `mutants_survived 0`, and the evaluator's own
re-run agreed. Both `tests/equivalent_mutants.jsonl` claims were judged to hold, and 10 of the
evaluator's 11 hand plants died. The only costs were a second planner attempt (the first ran the full
5400 s cap with an unfinished plan) and two nits, both authored by the plan.

## What went well

- The Appendices were real bytes: `zig ast-check` passes on the fenced blocks of Appendix A and B, each
  fence's line count equals its `(N lines)` heading, and the evaluator's diff of each fence against the
  committed file is empty. `src/ops/rope.zig` is Appendix A plus 120 lines and nothing else.
- The implementer ran the prompt's mutation pass itself with the task base, found 8 survivors, killed 6
  of them with three tests written beyond §7, and disclosed it as Deviation 1 with the exact metric gap
  (§8 predicted `tests` 342 / `loc` 18 232; measured 345 / 18 352 = +3 tests, +120 lines). The two it
  could not kill were claimed equivalent with a residue argument plus a 10⁸-pair sweep, and the
  evaluator reproduced the argument rather than trusting the sweep.
- The ULP question the task asked was measured, not assumed: `@cos` matches `cosf` at all 96 reachable
  thetas and `@sin` at 93 (pairs 3, 18, 24 differ), and the bound is pinned at the measured worst
  (`mrope_ulp_max == worst_of_both` = 128) and separated from 129 by §7.7, so the pins are not decoration
  (the evaluator's `ulp_difference` neutering took `differing_elements` 64 → 0, and a flipped golden byte
  panics at `rope_test.zig:152`).

## What went wrong

1. **A sibling guard family was covered three ways out of four.** `sector % 3 == k and sector <
   3 * claims[k]` is written once and read at `k = 0..3`; §7's fixtures (`.{1,1,1,0}`, `.{1,0,1,0}`,
   `.{1,1,1,1}`, `.{1,0,1,1}`) never make arm 2's *own* claim empty, so deleting `and sector <
   3 * claims[2]` leaves `zig build test` at 23/23 and exit 0 while the same deletion at arms 0 and 1
   fails 2 and 1 tests. Root cause: §8 asserted "the `!=`/`>` weakenings of the caps are reached by
   §7.2's four distinct fixture positions" without checking which index each literal zeroes. The tool
   hid it — it plants `boundary` `<` → `<=` per arm, and two of those three are provably equivalent
   (multiples of 3 against a sector congruent to 1 or 2 mod 3), so the round's mutation section was
   green while a real guard was untested. A `<` → `<=` equivalence claim says nothing about the
   conjunct beside it.
2. **Dead code inside a fence.** The `if (report.worst_ulp > mrope_ulp_max) print …` block at
   `tests/golden/rope_test.zig:134-139` sits below `try_report`'s `assert(within_ulp_bound(apart))`, so
   its guard can never be true and §8's promise that it names the drifting element is false. It came in
   verbatim from Appendix B; no gate reads a block that never runs.
3. **Report hygiene, not product.** The Summary's `A identical` paste is from the state before the three
   added tests and contradicts the `wc -l 410` printed beside it; and the acceptance clause "the report
   names the call" was met only in a test-file header, so the report never names `@sin`. Neither cost a
   round — the evaluator caught both — but both are false or missing sentences in a one-round approval.
4. **Planner attempt 1 lost the 5400 s cap** (12:29:37 → 13:59:39) with an 879-line plan that the
   document checker rejected for three things: §7 written as a flat numbered list, so its own §8
   citations `§7.2/§7.4/§7.5/§7.7` had no headings; `Appendix C` cited four times and never written; and
   a `fitness-prediction` block using the unmeasured key `assertions` and predicting `tests 283` in a
   tree already at 335 — numbers not taken from a scratch run. The retry resumed the same `$TMPDIR` and
   cost only 11 minutes (150 added, 63 changed lines) and its predictions came out right. Every rule that
   would have prevented this is already in the planner's Guidance (mid-budget complete plan, last
   appendix on disk, every cited `§N.M` needs that heading, prediction keys from the analyzer); the gap
   is that nothing feeds the checker's verdict back *during* an attempt — see Proposals.

## Changes made

- `factory/agents/planner.md` (Guidance, appended to the §Tests-coverage bullet): one guard read at
  several indices is one guard *per index*, so the `sections`-style fixtures must differ in which entry is
  empty; an equivalence claim about a bound pins nothing about the conjunct next to it; and a diagnostic
  block whose guard the same fence already refutes is dead code — trace it from the bytes in the fence.
  Prevents: the surviving hand plant at `src/ops/rope.zig:103` and the unreachable print block.
- `factory/agents/implementer.md` (Guidance, two existing bullets): re-run every pasted check after the
  last edit, because a paste is a claim about the tree at report time; an acceptance clause written to the
  report is met in the report's prose; and in `tests/equivalent_mutants.jsonl` a closing "the guard is
  pinned anyway" needs a fixture where that guard is *false*. Prevents: the stale `A identical` paste, the
  unnamed math call, and a claim sentence the evaluator has to refute.
- `fitness/manifest.json`: unchanged. Every gate that passed did so at its threshold or is `fixed`, and the
  advisory numbers that moved (`fuzz_edges` 843 → 844, `mutants_equivalent` 0 → 2) are noise and judged
  claims, not slack to ratchet.

## Proposals

1. **Orchestrator: check the plan while the planner works.** `plan_problems` (factory/iterate.sh:225) is
   cheap and runs only after the agent stops, so T-079's attempt 1 spent the whole 5400 s before anyone
   said "Appendix C is missing and your §7.5 citations have no headings"; T-056 and T-061 lost the same
   last appendix the same way. Re-run the checker on each change (the loop that decides the stop already
   watches the file) and pass its output to the same attempt — as a file beside the plan, or by ending the
   attempt early with the problems as the retry reason rather than waiting for the cap. The retry's 11
   minutes is the whole cost of the missing feedback.
2. **New fitness function over an unmeasured claim: `citations_bad`.** A `path.ext:NN-MM` citation in a
   comment or a generated document is as falsifiable as an assert and nothing measures it: T-079's
   `tests/golden/rope_test.zig:75` cites `ops.c:138-143` for an array at 140-145, T-035's were four lines
   off, T-061's §2 cited `build.zig:156-176` for 27-40, and T-059 shipped a wrong one into the generated
   `tests/golden/ops/README.md`, which no test reads. The analyzer could count citations whose named target
   is an in-tree file and whose range does not contain the text beside them (`<= 0`, advisory first);
   targets outside this repo (Strata, `ggml-cpu/ops.cpp`) it can only list for the evaluator.
3. **No backlog task from this run's nits** — the arm-2 fixture and the dead diagnostic go to the existing
   "Fix the evaluator nits of recent tasks" entry, where a human batches them.
