# Retro T-156 — Find and fix where block 1 leaves the tolerance

Attempt `20261212T235940Z`, pipeline `builder`, outcome **failed** (`no approval after 5 rounds`),
task now `blocked`, question open in `factory/questions/T-156.md`.

## Outcome

Five rounds and 28 293 s of role time (builder 7 206 s at its cap, implementer 18 158 s over four
sessions, evaluator 2 929 s; 4 timeouts, 10 implementer compactions) built a working per-node
instrument — `app forward --check --json` prints 106 node lines, 75 compared, 31 `missing` — and
never touched the task's point: `plan.md:18` still reads `Cause (one sentence): to be filled in
from the node table.`, no file under `ops`, `quant` or `model` changed, no test fails before a fix
(`product_diff_lines` 1 380, 7 files). Round 5 passed every gate and was still REVISE, on six items,
the first of which is the whole task.

## What went well

- The instrument is real and the evaluator proved it end to end in its own session (exit 0, no
  stderr, 106 lines in capture order, digest-list checks in place). Item 1 of task.md is done.
- The evaluator did its job under a green gate table: it read the plan, found §6 step 4 not started,
  grepped the placeholder sentence out of the tree, ran `app forward --check` itself, and named the
  first over-tolerance node and its neighbours with numbers (`0089` 5.33e-5 in, `0095-ffn_moe_out-1`
  3.3908e-3 over, shared-expert nodes 10-100x the mixer nodes of the same block). That is the
  diagnosis the next attempt starts from.
- The 30 equivalence claims this diff added to `tests/equivalent_mutants.jsonl` were all judged
  valid — no metric was gamed, and round 5's own pass reported `No mutant survived`.
- The task's own escape clause was correctly *not* used: the evaluator showed not every block-1 node
  is inside `1e-3`, and nobody showed `0095` computes what ggml computes.

## What went wrong

1. **Three of five rounds died on mutants of the instrument, not on the product.** Rounds 2, 3 and 4
   failed `no-surviving-mutants` with 90, 91 and 31 survivors of ~95 planted. Round 4's offenders are
   `src/cli/forward.zig:658-683 … guard-swap` — one chain of 35 `if (std.mem.eql(u8, stem, "…"))`
   guards in `node_slot`. A first-winner chain of n guards plants n `guard-delete` plus n−1
   `guard-swap` mutants and no input can kill any of them, so the honest answer is a claim, and the
   run ends with 30 claims (29 of them guard-swaps in that one file) instead of a fix. Root cause:
   the plan dictated a dispatch as a guard chain, and the plan's tests then had to pin it case by
   case. A `{name, slot}` table scanned by one loop plants almost none.
2. **The mutation pass costs ~11 s per mutant and each call is cut at `STALL_S` = 900 s, so a
   ~1 300-line diff spends ~1 500 s of each round enumerating its own survivors, in 840 s slices.**
   Three implementer sessions (rounds 2, 4, 5) hit the 4 800 s cap and wrote no report; that is half
   the run's wall clock. The shape of the diff set that bill.
3. **The plan's §9 put out of scope exactly what the diagnosis had to see.** The 31 `missing` nodes
   are the expert path — `0090-ffn_moe_gate` … `0094-ffn_moe_weighted`, `0102-ffn_shexp_gated` — the
   five nodes between the last node inside tolerance (`0089`, 5.33e-5) and the first over it
   (`0095`, 3.3908e-3). So the instrument that five rounds built cannot localize the error the task
   asks about, and §6 step 4 ("Fill §2's cause sentence; fix the code; add the pinning test") was
   never started in any round. Ordering made it unrecoverable: the measurement that finds the cause
   was the last step of a plan whose first three steps were instrument and tests, and each round
   spent its budget on the previous round's gate failure. One full `app forward --check` is 129 s,
   so a session affords a handful of runs — the plan priced none of that: §8 names five fitness
   functions and not one measured number, and the run reports `plan_problems: 1` (no
   `fitness-prediction` block).
4. **`no-surviving-mutants` printed `pass` on 65 % coverage.** Round 5's pass ran "the first 99 of
   152"; the evaluator's tail pass (`MUTANTS_OFFSET=99`, 737 s, planted 45, 8 invalid) found 7
   unclaimed survivors, which became REVISE items 4-6. Round 4 truncated the same way (100 of 152).
   The gate is green on an unmeasured tail; no role can see that from the table.
5. **The task is too big for one attempt and the size rule in the builder's own contract went
   unused.** NEEDS_GUIDANCE is for "more than about 300 changed lines of product code"; this diff
   added 1 163 non-test lines across 7 files and the builder never asked. `product_diff_lines` 1 380
   matches the three T-103 attempts in the same window (1 402, 1 839, 1 864: blocked, blocked,
   approved). Only humans can split a backlog entry.
6. Not a cause, and no prompt change: the builder and three implementers were stopped at their caps,
   which the caps themselves report (`timeout or when no command has returned for 900 s`). The
   timeouts are downstream of 1 and 3, not a separate fault.

## Changes made

- `factory/agents/implementer.md` (this guidance is appended to the builder's prompt too, so both
  roles get it): new rule that a name-to-slot dispatch is a `{name, slot}` table scanned by a loop,
  never a chain of `std.mem.eql` guards, with the cost spelled out (n `guard-delete` + n−1
  `guard-swap` mutants no test can kill) and table-driven fixtures named as the follow-on. Prevents:
  rounds 2-4 of this run (90/91/31 survivors, 29 guard-swap claims in one file) and the round time
  they cost. Paid for by compressing five verbose existing examples — the file stays under its
  4 000-word cap (3 966).
- `factory/agents/builder.md`, the "a task whose deliverable is a **cause**" rule extended three
  ways: §6 puts that measurement *first*; §9 may not exclude what the measurement must see; §8
  prices the expensive command in seconds (129 s for `app forward --check`) so the plan names the
  runs it can afford. Prevents: §6 step 4 never started, and a node table with `missing` exactly
  where the error is. Paid for by merging the five `fitness-prediction` fence failures into one
  list and dropping one example each from T-137 and T-104 (3 984 words).
- `factory/lessons.md`: unchanged — it is at its 1 800-word cap and both new rules belong to the
  role that writes the code, which now carries them.
- `fitness/manifest.json`: unchanged. Round 5 passed **every** gate and the task still failed, so no
  threshold here was too loose; tightening `comment-density` (0.304 against 0.307) or `line-length`
  (100 against 100) would add a false failure and prevent nothing. The measurement hole is in the
  mutation runner, which is not a threshold.

## Proposals

1. **Close the mutation-coverage hole in `fitness/run.sh` (or `mutate.sh`).** The round's pass stops
   at `MUTATION_BUDGET_S` and the table still prints `no-surviving-mutants … pass`: round 5 ran 99 of
   152 mutants and was green, and the evaluator's tail pass found 7 unclaimed survivors. Either loop
   `MUTANTS_OFFSET` until the generated set is exhausted, or report coverage (`mutants_planted +
   mutants_invalid` against `mutants_generated`, all three already in `fitness.json`) and fail when a
   non-empty tail was never run. It is an analyzer/orchestrator change and it changes the round's
   wall clock, so it is a human decision. If the round's pass becomes complete, the implementer's
   prompt can stop telling roles to slice the pass themselves.
2. **Split the blocked backlog entry T-156.** It asks for the instrument, the diagnosis and the fix
   in one task; the instrument alone is 1 163 non-test lines over 7 files. Suggested shape:
   (a) extend the m3 capture and `app forward --check` to the 31 `missing` per-expert rows — that is
   the only place block 1's error can be, and it is where the shared-expert nodes already measure
   10-100x the mixer nodes; (b) find the cause with the complete table; (c) fix the FFN expert
   matvec and pin it with a case that fails before. Related decision: whether the human split rule
   (the builder's ~300-line NEEDS_GUIDANCE ceiling) should be measured — `product_diff_lines` is
   already in `metrics.jsonl` — or stays prose.
3. **Backlog refactor (hotspot-driven): name a node once.** `src/model/reference.zig` writes the
   stage names of the record; `src/cli/forward.zig` re-derives them with 35 string comparisons, and
   a stem that matches nothing prints `missing` while `--check` exits 0 — the coverage gap in 3 is
   invisible to every gate. `hotspots.sh` pairs the two files in 4 of the last 20 tasks and puts
   `reference.zig` in the refactor quadrant (4 tasks, 1 013 lines changed, complexity 71);
   `forward.zig` is the top churn file (7 tasks, 6 202 lines) and has broken `function-length` twice.
   One shared `{name, slot}` mapping removes that duplication and the guard chain this retro wrote a
   lesson about.
4. **Decide the fate of branch `factory/T-156-20261212T235940Z`** before re-queueing the task: it
   holds the unapproved instrument (1 311 added lines, 30 equivalence claims). If it is handed to the
   next attempt through `guidance.md`, the builder inherits claims no finished evaluation approved;
   if it is dropped, the next attempt rebuilds the table.
