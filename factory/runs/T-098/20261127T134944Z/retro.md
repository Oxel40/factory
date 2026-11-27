# Retro T-098 — The layers' glue ops: L2 norm, gated RMSNorm, softplus and the sigmoid gates

Attempt `20261127T134944Z`, base `c1097f33`, approved after 2 rounds.

## Outcome

Four new `src/ops/` files (716 product lines, 523 tests after +22 planned and +1 mandated) passed
every gate in both rounds, with an informative mutation pass (36 planted, 35 killed, 0 survived, 8
invalid, 1 equivalent claimed and upheld). Round 1 went to REVISE on three things that were all
*text*: a counterfactual comment with three wrong numbers, a multiply-order claim no fixture could
separate, and one reference symbol name the checkout does not have. The round also burned an
implementer attempt (1130 s, status 3, nothing changed) to the idle watchdog.

## What went well

- The plan's five appendices all landed (`plan_files_applied: 5`), and the fences were byte-equal to
  what shipped apart from the fixes the implementer made with `grep -n` in hand: ~30 wrong reference
  citations corrected before the evaluator saw them.
- The report's Deviations held up: the evaluator grepped every plan citation in it and found all six
  real, correcting only the journal's own imprecision (there is no `citations_bad 0` prediction in
  §8). The report-vs-plan channel is working.
- The one equivalence claim (`delta_net_gates.zig:84`, `>` → `>=` at 20) was true, was *appended* to
  `tests/equivalent_mutants.jsonl` rather than rewriting the file (T-106's lesson held), and the
  evaluator strengthened it by sweeping every f32 bit pattern from 20.0 to 88.0.
- Round 2 measured all three fixes rather than asserting them: the evaluator re-planted the divisor-5
  variant and re-planted both associations, and every number in the new comments reproduced.

## What went wrong

1. **A comment about a variant of the code is a measurement, and neither role took one.** plan.md:414
   dictated "with the sum of 30 divided by 5 … the last element answers `0x3F2D_166C`, 0.6776"; the
   true values are mean `0x40C0_0000`, scale `0x3ED1_05EB` 0.40824828, last element `0x3F51_05EB`.
   The implementer's rewrite was wrong in a different way — a scale of 0.4 and "not the pinned
   `0x3FE4_F92E`", a pattern that appears nowhere in the file (the pin is `0x3F3A_F4BA`) — and its
   probe paste was self-contradictory (`1/sqrt(6.0000002)` printed beside `0.4`), which is how the
   0.4 got there: the paste was typed, not run. Why no gate: the operators do not touch comments and
   the analyzer does not read digits. Why no lesson bit: the existing rule covers literals the plan
   *dictates*, not values a comment predicts for code the plan does not contain.
2. **An order claim in a header with fixtures chosen blind to it.** The `l2_norm` header makes a point
   of the two scalar multiplies not being fused, and every fixture's elements made
   `(value * row_scale) * scale` and `value * (scale * row_scale)` print identical bits, so the
   evaluator's plant survived `523/523`. It needed a row whose pins differ (`{2, 3, 6}`, one ulp apart)
   — found by planting the variant, which the plan never did. This is T-087's arithmetic-order shape
   again (a plan claiming an order, fixtures where the two orders agree), one recurrence further: the
   claim was in prose, and no mutant operator reassociates, so the tool cannot show the gap either.
3. **A reference *symbol name* is a claim no gate checks.** `ple_gate.zig:46` said "`ggml_sign` of zero
   is `0`"; the checkout has no `ggml_sign` — the graph line it rests on calls `ggml_sgn`. The same
   plan dictated `op_sign`, `ggml_compute_forward_sign_f32` and `build_attn_linear_prepend_edges`,
   none of which exist either; the implementer caught three with greps and shipped the fourth.
   `citations_bad` resolves `path:NNN` line numbers only, so an identifier is unchecked. This is the
   citation class again (T-059, T-079, T-080, T-083, T-087–T-095) in a new form, and the checker is
   under Proposals, not another prompt paragraph.
4. **§8's `fitness-prediction` block was fiction.** It gave base `loc` 7199, `tests` 394 and `asserts`
   423 for a tree of 27 735 lines, 501 tests and 626 asserts, and labelled itself "**Not measured as
   of this writing**". The factory recorded `plan_prediction.loc 7199` against `plan_actual.loc 28454`,
   so this task's plan-vs-actual signal — the only number that grades the planner's own accuracy — is
   noise. Root cause: the block was written from another task's remembered base before its appendices
   existed, and nothing compares it with the tree the task starts from.
5. **The stall was a shell shape, not slowness.** The first attempt's mutation pass died mid-run
   (signal 9 at ~602 s, inside the 10 GB session cap: the copy's cold `zig build test` of 29 test
   binaries). Instead of re-running the prompt's own command — which later took 142 s, and the
   orchestrator's round pass 199 s — the role re-ran it as a `tmux` job polled by
   `for i in $(seq 1 200); do sleep 5; done` inside one `timeout 1080` call. Nothing returned for
   900 s, the watchdog stopped it with an untouched tree: 1130 s and one implementer retry. The
   "no `sleep` polls" lesson already existed; what it did not say is that a *killed* pass is re-run.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` (planner paragraph, citation sentences) | A reference **symbol name** is a claim: `grep -rn` the identifier itself; `citations_bad` checks line numbers only. | `ggml_sign` shipping and costing round 2 (item 3). |
| `factory/lessons.md` (planner paragraph, end) | A comment stating what a **variant** of the code answers is measured by planting that variant and pasting what it prints; a pattern named "the pinned" one must be a pin in that file; check the arithmetic inside your own paste (`1/sqrt(6.0000002)` beside `0.4`). | Both wrong counterfactuals in one task (item 1). |
| `factory/lessons.md` (§Tests paragraph, after the T-087 order sentence) | A header claiming two multiplies are not fused needs a row whose pins *differ* between the associations, found by planting the variant; no operator reassociates. | The surviving `l2_norm` plant (item 2). |
| `factory/lessons.md` (implementer paragraph) | A `tmux` job polled by a `sleep` loop inside one call is the same stall; a mutation pass that dies mid-run is re-run, not wrapped. | The 1130 s attempt and retry (item 5). |
| `factory/agents/planner.md` (Guidance, `fitness-prediction` bullet) | Paste the block off the scratch run *of the tree that already holds every appendix*, never over a remembered base, and never hedge it; the T-098 numbers as the worked example. Compressed the T-094 and `fuzz_edges` detail to pay for it (9085 words). | `plan_prediction: 7199` against an actual 28 454 (item 4). |

No manifest change: the two numbers with thin margins (`assert_density` 2.0358 against `>= 2`,
`fn_lines_max` 66 against `<= 70`) are `fixed: true` style limits, and every other gate on this tree
is already at its floor (0 or 1). Nothing this run met with margin should be tightened.

## Proposals

1. **`fitness/citations.sh`: resolve reference *symbol names*, not just `path:NNN`.** Report an
   identifier written as a reference symbol in a `src/` or `tests/` comment (`ggml_sgn`, `op_softplus`,
   `build_layer_attn_linear`, `ggml_vec_sgn_f32`) when it appears in no file of the checkouts the
   sentence can name, as a new metric (`symbols_bad`) with the same `no_increase` gate
   `citations_bad` carries. T-098 dictated four such names and shipped one; the class is the same one
   the retros named ten times for line numbers, and the line-number checker only got built after the
   fifth.
2. **`plan_problems`: catch a stale or hedged `fitness-prediction` block.** The block is already
   parsed for keys; add two checks against numbers the orchestrator already has (the previous merged
   task's `plan_actual`, or the last row of `fitness/history.jsonl`): a predicted `loc` or `tests`
   below the base tree's value is stale by construction (`tests-never-shrink` is a gate, and `loc`
   grows), and the words "not measured" anywhere in §8's block is a hedge, not a caveat. T-098's block
   was 21 000 lines off and no check said anything.
3. **`fitness/mutate.sh`: bound the memory the copy's builds use.** The implementer's pass copies
   `src tests build.zig build.zig.zon` into a fresh `$TMPDIR` tree and runs a cold `zig build test`
   there; in T-098 round 1 that build was SIGKILLed at ~602 s (10 GB session limit, 29 test binaries
   with LLVM), and the recovery from that kill is what hit the 900 s idle watchdog. Cap the jobs in
   the copy (`zig build test -j 2`) or lower the `MUTATION_BUDGET_S` the prompt hands the implementer,
   whose pass is a rehearsal of the round's own (199 s there).
4. **`assertion-density >= 2` is `fixed: true`, so only humans can weigh its margin.** The tree sits at
   2.0358 and the round-2 nit — a range assert on a value an exact pin two lines above already fixes —
   *raises* that number, so the gate pays for the weaker assert. Raised by both evaluators. Decide
   whether the gate stays a hard 2 with that margin, or whether the metric should count only asserts
   the vacuous checker can call meaningful.
5. **Hotspots: nothing to refactor for this task.** Its trouble came from four brand-new files, not
   from a hotspot; the one hotspot it touched, `src/ops.zig` (coupled with `build.zig` in 5 of the
   last 20 tasks), cost nothing — Appendix E's fence omitted the four `_ = @import(...)` registration
   lines and the implementer added them as Deviation 1. The `src/model/config.zig` hotspot (score 7149,
   2383 lines, 3 tasks) is still the one to split, and this task added no pressure to it.

The two round-2 nits (the hand-arithmetic decimal list that matches no quantity the sentence names, and
the range assert that restates an exact pin) carry into the nits backlog on their own.
