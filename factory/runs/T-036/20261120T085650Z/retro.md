# Retro T-036 — Dequantize IQ3_S (attempt 20261120T085650Z)

## Outcome
Approved in round 1: every gate green on the first fitness run, 457 product diff lines, 194 tests
(185 → 194), 45 of 45 planted mutants killed in 61 s, and the plan's own predictions matched the
result almost exactly (`loc` 10103 predicted / 10106 actual, `tests` 194/194, `assert_density`
2.2/2.2). Wall time ~76 min: planner 2267 s, implementer 1142 s, evaluator 1080 s.

## What went well
- The T-034 lesson held: §6–§9 and the `fitness-prediction` block were written *before* the long code
  block, so the plan-vs-actual signal survived and is the closest of any task so far.
- The implementer shipped the appendix, not its own rewrite: `diff` of the plan's fenced block against
  `src/quant/iq3_s.zig` is 17 lines, all `zig fmt` re-wrapping plus two citation line numbers the
  implementer corrected (`ggml-quants.c:2621` → `2622`, `2628` → `2625-2626`).
- The port was right first time against the golden sample: 9 new in-module tests plus 2 golden tests,
  and the tool's mutation pass lost nothing, so the round cost no revision.
- The evaluator read the tool's mutation output rather than hand-planting alone (the T-010 lesson).

## What went wrong
1. **The appendix was mis-filed.** `plan.md:388` is `## 10. Appendix A — src/quant/iq3_s.zig
   (complete, verbatim)` and `plan.md:390` is `## 11. Appendix B — exact edits to the three existing
   files`: §10 has no body, the finished file sits under §11, and §11.2–§11.4 — cited by §3 and §6 steps
   3 and 6 — were never written. Same root cause as T-034 (the tail is generated last and dies at an
   output boundary), but a different failure mode: this time the *heading* landed, so a check that only
   asks "does the cited section exist" passes. It cost nothing only because §6 step 2 said "paste the
   whole Appendix A block" and the block happened to be under the next heading.
2. **The plan named things that are not in this tree.** §2, §3 and §9 build on
   `tests/fixtures/iq3_s.bin`, `bench/fixtures/*` and `src/inspect.zig` (no `bench/` or `inspect.zig`
   exists at all), §11 dictates exact edits to `src/quant/iq4_test.zig:44-58` and
   `src/quant/iq3_xxs_test.zig` (there are no `_test.zig` files under `src/`; those tests live inside
   `iq4.zig` and `iq3_xxs.zig`), and §11.4 dictates appending `iq3s_grid`, `iq2s_grid` and
   `iq2s_grid_len_extra` — all three present in `iq_tables.zig` since T-034 (T-036's real change to that
   file is a two-line comment). 4 of the implementer's 9 Deviations went to disproving these phantoms.
   Root cause: paths and "this already exists" claims came from the format's shape and from ggml's
   layout, never from `git ls-files` or the file at the task base.
3. **Two versions of the same mapping inside one plan, and the measured one was not the only one.**
   §4's sketch indexes a `qs` byte as `group_indices * pair + scales_index`, takes the 9th index bit from
   `indices[byte_index] >> 1`, quotes ggml as `((qh[qs_index/8] << (7 - 2*ib)) & 0x100) | (qs[qs_index] >>
   1)`, and reads the pair's signs from `element + 1`; ggml's line is
   `qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)` (`ggml-quants.c:2623`) with `signs[l] & kmask_iq2xs[j]`. The
   appendix had it right and shipped, so nothing broke — but the plan carried four false facts about the
   ported algorithm in the one section the scratch copy never had to compile, and §4-vs-appendix is a
   coin flip the implementer has to arbitrate.
4. **List-size comments left to rot.** `tests/golden/dequantize_test.zig` now says "the other four
   quantized files" (line 67), "the other five" (line 70) and "the other eight" (lines 74, 77) about the
   same list; with nine quantized samples both "four" and "five" are false. The plan dictated the IQ3_S
   line and never grepped its neighbours. No gate reads comment prose, so this is now a nits task.
5. Not a failure, but it closes the ratchet: `line_length_max` has been 100 — exactly the fixed
   TigerStyle cap — for T-035 and T-036 both. There is no margin left to tighten on.

## Changes made
- `factory/lessons.md` (Planner, "a claim about what another repo or file contains"): the rule now
  covers a name the plan merely *uses* — every path in §Assumptions/§Files/§Out-of-scope from
  `git ls-files`, every "edit this existing file" from reading the file at the task base — with T-036's
  `bench/fixtures/*`, `src/inspect.zig`, `src/quant/iq4_test.zig` and already-present `iq_tables.zig`
  tables as the example. Prevents: Deviations spent disproving the plan's own invented paths, and edits
  dictated to code that is already there.
- `factory/lessons.md` (Planner, comments bullet): a comment that states a list's size goes false the
  moment the change extends that list — grep the list for the count, fix every copy in the same edit, or
  state it once where the list lives. Prevents: three disagreeing counts in one golden test (T-036).
- `factory/agents/planner.md` (plan self-check): `grep -n '^## '` is not enough; read what follows each
  heading — a heading whose next non-blank line is another heading is empty, and a body filed under the
  *next* appendix's heading is the same failure. Prevents: three §-citations pointing at nothing
  (T-034's lost paste, T-036's empty §10).
- `factory/agents/planner.md` (new bullet): the pasted finished file is the plan's only copy of that
  code — §4 keeps signature, constants and prose; §7 keeps test names and the fact each pins; never a
  second body or a second mapping, because a §4 sketch written before the scratch copy is unmeasured and
  was flatly wrong four times over in T-036. Prevents: a wrong draft above a right paste.
- `factory/lessons.md` pruning: eleven older lessons (Zig gotchas, anchors, vacuous asserts, guard
  ordering, operand cases, sweep tasks, copied guards, number pasting, mutation verdicts) were merged and
  re-wrapped to stay at the 150-line hard limit; nothing was dropped for being merely long.
- `fitness/manifest.json`: **unchanged.** Every non-fixed gate already sits at a hard 0 or 1
  (`vacuous_asserts`, `history_refs`, `todo_count`, `parse_errors`, `recursive_fns`, …), the four style
  numbers are `fixed`, and the one advisory metric with headroom (`mutation-score`) is not what this run
  failed — turning it into a gate here would be a change "just because".

## Proposals
1. **Orchestrator: validate `plan.md` before implementing.** Three of the last six plans had a document
   integrity failure — T-032 (§5.2–§9 never written), T-034 (`## 5.1 (appendix)` heading with no body),
   T-036 (`## 10` heading with no body, §11.2–§11.4 missing). Cheap checks the orchestrator can run in
   bash: (a) no `^## ` heading immediately followed by another heading; (b) every `§N`/`§N.M` cited in
   the plan matches a written heading; (c) every `src/…`, `tests/…`, `bench/…`, `docs/…` path named in
   the plan exists in `git ls-files`. Fail → one planner revision pass, before the implementer burns a
   round on phantoms.
2. **Product nits task:** rewrite or delete the three disagreeing "the other N quantized files" counts in
   `tests/golden/dequantize_test.zig` (lines 67, 70, 74, 77) — the file header already lists all twelve
   formats, so stating it once there is the smaller fix.
3. **Backlog decision:** plans keep assuming `bench/fixtures/*` and a `src/inspect.zig` second reader
   that the roadmap may or may not want. Either make them backlog tasks or state in `AGENTS.md`/the task
   text that they are out of reach, so the planner stops writing inputs for them.
4. **No threshold change from me.** If a human wants `mutation-score` gated: the last six attempts killed
   15/15, 71/71, 37/37, 16/16, 23/23 and 45/45, so a `>= 0.9` gate would hold today — but the metric is
   null when a diff plants no mutants (`tests/`-only or generator-only changes), so the null handling is
   a human call.
