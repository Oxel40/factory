# Retro T-032 — Dequantize Q4_K and Q5_K

## Outcome

Approved in one round. `src/quant/k_quants.zig` (512 lines, 9 tests) plus the `.q4_k`/`.q5_k` arms
in `dequantize.zig` and the two golden entries; every gate green first try, `tests` 155 → 164, `loc`
7450 → 7986, product diff 569 lines. The tool's mutation pass over the task's changed `src/` lines
planted 71 of 75 and killed all 71 (72 s); the evaluator added 20 hand-planted data/index mutants and
killed those too. Planner 2836 s, implementer 1247 s, evaluator 1005 s.

## What went well

- The plan's §5 pasted the *whole validated file* (207 lines of product, 299 of tests) measured in a
  scratch copy. The implementer copied it and every expected bit pattern in the nine tests passed
  unchanged — no fixture value needed correcting. That is what a one-round approval with a 71/71
  mutation score is built out of.
- The implementer judged the plan rather than only copying it: it killed the plan-dictated
  `assert(packed_scales[11] == 0xE4)` (a fixture element compared with the literal two lines above it,
  deletion changes no test) and replaced it with the pairwise-distinctness check the test's prose
  actually relies on, rewrote three false dictated comments, and re-derived both goldens in Python
  independently of the Zig port (0 mismatches over 4 samples × 4096 elements).
- Its extra `.q4_k`/`.q5_k` size refusals (144 ± 1, 176 ± 1) filled a gap §3 left: the pre-existing
  ordering test only used `.q4_k`, so nothing separated Q5_K's row price from its arm.

## What went wrong

1. **`plan.md` is truncated**: it ends at line 697, the §5.1.2 fence. §5.2, §5.3, §5.4, §6, §7, §8 and
   §9 were never written, although §3 cites "Exact diff in §5.3"/"§5.4" and §5.1.2's own heading says
   "see §7". Root cause is *not* the timeout (status 0, 2836 s of 3600) and not a stall: the planner
   finished its two big code blocks and believed the plan was done. Nothing in its own loop re-reads
   its section list, so the factory recorded `plan_prediction: null` for the second time (T-005 was the
   first) — the plan-vs-actual signal is missing for the two largest plans in the run. Consequences:
   the implementer reconstructed two file diffs from §3's prose, §7's per-test rationale and §8's
   fitness risks never existed, and the stale comment §5.3's exact diff would have carried
   (`dequantize.zig:151`, "a dispatch above the size check would answer `UnsupportedTensorType` here"
   about a format that now has an arm) survived into a queued nits task.
2. **False comments keep shipping, in new shapes.** Three plan-dictated comments were false and caught
   by the implementer (a `places` entry labelled "group 2" that group 1 produced — twice, in a comment
   and in the prose beside it; a bit-pair labelled "groups 2 and 3" that is group 2's alone). Two more
   survived into the merged tree as nits: "adding the 5th bit after the multiply would give 53.5" —
   computed on one sub-expression, forgetting this fixture's own `m1 = 0.75`, so the element is 52.75 —
   and "group 1 has no qs byte of its own", when every group owns 32 bytes. Plan §2 also stated this
   repo's own type ids from memory (Q4_K/Q5_K as 10/11; `tensor_type.zig:23` says 12/13). The root
   cause is a claim reasoned about instead of measured: the scratch copy was compiled, but these
   numbers and labels were never run.
3. Small, no change made: the implementer read the empty `mutation_score` in its *own*
   `fitness/run.sh` as "no mutation pass ran" when `round-1/fitness.json` already held one. The
   evaluator re-ran that pass (94 s) — which its own guidance asks for, "report counts only from runs
   in this session" — so the duplication is cheap and the evidence is clean.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/agents/planner.md` (Guidance) | Extended the "keep all the contract's numbered sections" rule with this run's mode: §6–§9 and the `fitness-prediction` block go in the **first** write, before any long code block; before stopping, `grep -n '§' plan.md` against `grep -n '^## ' plan.md` and confirm every cited section exists. Keeps the whole-validated-file practice (it earns the one-round approvals) but reorders it. | A plan that stops believing the code blocks are the end: truncated plan, `plan_prediction: null`, dangling `§` citations, and the missed comment fix that came with them. |
| `factory/agents/planner.md` (Guidance, new bullet) | Two false-comment shapes with their fix: a label naming *which* iteration produced a listed element is read off that loop's own division; a counterfactual ("X would give Y") is the whole expression under the change, the fixture's own subtrahend included — make the change in the scratch copy and print the number, or don't write it. | "group 2" ×2, "no qs byte of its own", "would give 53.5" (52.75). |
| `factory/lessons.md` (Planner comment bullet, 148 lines — net −1) | "another repo" widened to "another repo, **or another file of this one**: grep it, do not recall it", with T-032's ids 10/11 vs `tensor_type.zig:23`'s 12/13; the T-025 "cannot fire" example folded into one clause to pay for it. | A stated constant of the repository the plan is standing in, recalled rather than grepped. |
| `factory/agents/implementer.md` (Guidance, new bullet) | A task that moves a case from refused to supported invalidates the *prose* that used its refusal as an example: grep the case's name through `src/ tests/` and re-read every comment calling it unsupported. | `dequantize.zig:151` — `.q4_k` got an arm and the comment still said it would be refused as a format, which queued a nits-follow-up task. |

`fitness/manifest.json`: unchanged. Nothing was safe to ratchet — `fn_lines_max` (48 against a cap of
70), `line_length_max`, `assertion-density`, `recursive_fns`, `unbounded_loops` and `dependencies` are
`fixed` style rules; `usize_count` and `allocation_sites` stay advisory on purpose ahead of M2's memory
mapping; `vacuous_asserts`, `history_refs`, `todo_count`, `parse_errors` and `tests` are already hard at
what the tree measures.

## Proposals

1. **Check the plan file the way `plan_names_task` checks the task id.** `plan.md` truncated at §5 is
   now twice cost the `plan_prediction` signal (T-005, T-032) and no check exists. In
   `factory/iterate.sh` `plan_phase`: if the plan has no ` ```fitness-prediction ` block, or fewer than
   the contract's nine `## N.` headings, or cites a `§N` that has no matching heading, treat it like a
   wrong-task plan — one retry with that reason (the retry path and its prompt already exist). A
   planner that *stops voluntarily* believing it is done cannot be caught by a timeout or a stall.
2. **Gate `mutation-score`?** It is `track`/advisory today; the trend since T-030 is 4/5, 15/15, 71/71
   and this task's evaluator judged its own survivors by hand. A `>=` gate (say 0.95) would force a
   test for every survivor, including mutants that are genuinely equivalent — which the manifest's own
   description leaves to the evaluator — and it covers only `src/` lines the task changed (`tests/`-only
   and golden-generator diffs plant nothing). Your call; not tightened here.
3. **Nits are whole tasks.** `nits_followup` queued T-032's five bullets as a
   "Follow up the evaluator nits from T-032" backlog task; four of them are comment rewordings and one
   is a doubled word, and T-024, T-025, T-028 and T-029 were exactly such cycles (~15–30 min each).
   Consider batching comment-only nits (one task per N merges), or letting the retro's own run journal
   carry them, so a follow-up task buys its cycle back.
4. **Backlog note for T-033 … T-037** ("on the pattern of T-03x"): each of those plans will inline a
   whole validated 400–600-line file, which is what pushed this plan past its budget. If proposal 1 is
   not built, the planner guidance alone is keeping §6–§9 on disk.
