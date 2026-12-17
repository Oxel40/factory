# Retro for T-144: The attention mixer at any position: a KV cache that grows

## Outcome

Approved in round 1, no revision, no retry, no plan problem: one file changed
(`git diff --numstat 2a098a0` → `426 82 src/model/attention.zig`), every gate green, and the plan's
`fitness-prediction` fence reproduced the measured tree exactly (`plan_prediction_off: 0`). Wall
clock 6 333 s (builder 4 306, evaluator 2 027, no planner — `pipeline: builder`).
The product left with one false sentence, the run's single nit; the other two defects of this run
are in the evaluation text, not in the tree.

## What went well

- **The plan measured everything it claimed.** §8's rows are all pasted (`assert_density`
  2.0016835016835017 → 2.005050505050505, `fn_lines_max` 69 with `step` 47 → 66 lines, `tests`
  808 → 812) and the prediction fence equals `round-1/fitness.json`. §6 sliced the mutation pass to
  completion (`Only the first 30 of 46 ran`, then 31-46): 44 planted, 44 killed, 2 invalid, and the
  21 skipped `/// Test helper` lines were named in Concerns rather than passed over.
- **Acceptance item 3 was measured, not argued.** The builder ran `app forward --check` on base and
  HEAD (214 lines, both `sha256 d012c970…`), and the evaluator re-ran it from `$TMPDIR` copies of
  both revisions and noted the binaries differ.
- **The evaluator did the work the gate cannot.** 25 hand plants, 24 killed, and it identified the
  load-bearing one: `head_block = s.head_elements` (no `cache.rows`) survives every base fixture
  and dies only on the position-1 oracle the builder added over §7 item "four query heads…". The
  capacity ceiling 2051 was checked against Strata's `qsa_selection_width` rather than recalled.
- `change_locality`: 1 file, `src/model` — the tightest of the last ten runs.

## What went wrong

1. **The run's only product defect is a plan-dictated reason clause that its own test refutes.**
   §4's fence dictated `PositionOutOfOrder`'s doc — "a row inside the attended range would hold
   nothing any token wrote" — and §7 item 19 pins a *rewind* (position 0 after row 0 is written),
   where every attended row **is** written. The implementer pasted it verbatim; it shipped at
   `src/model/attention.zig:72-73`. Root cause: a fence's *prose* is treated as code — pasted
   without re-reading — although the same document lists the inputs that reach that error. Neither
   `plan_problems` nor `appendix_problems` compares a section to the tests in the same file, so
   `plan_problems: 0`. Cheapest missed check: for each error the plan names, read §7's cases routed
   to it and ask whether the stated reason holds for each. The sentence is now in the tree *and* in
   the §4-style fences the next plan copies.
2. **The evaluator authored two false findings about the implementer's report.** It wrote
   "Deviation 5 cites a section plan.md does not have … there is no '§4.C.2 sweep table'" and
   "Deviation 4 misquotes the plan … 'above it', not 'past it'". `grep -c 'sweep table\|past it'
   round-1/implementer.md` is **0**: the report cites neither, and it holds **seven** numbered
   deviations, which the evaluation calls "all six grepped". There *is* a real finding underneath:
   the shipped `CapacityBeyondSelection` doc is reworded from §4's fence and is not listed as a
   deviation — the evaluator measured the plan against the tree and reported it as a quotation from
   a report that never wrote it. Why the prompt did not stop it: its deviations bullet is built
   around phantom plan citations being *common* (`§5 step A`, `C.0`, `§6 C.2 line 542` in T-057,
   T-121, T-103), and it never requires the evaluator's own finding to be grepped out of the report
   with a line number.
3. **Nothing records that.** `deviation_problems` (`factory/iterate.sh:1049`) audits the *report*
   against the plan and hands the result to the evaluator; the evaluation is audited by no one, so a
   run can be flawless in its metrics and wrong in the one document a human reads (and which
   `nits_followup` turns into backlog text). Metrics say `plan_problems: 0`; there is no
   evaluation-side counterpart.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/agents/evaluator.md` (Guidance, deviations-audit bullet) | A finding *about* a deviation is quoted from the report with its `implementer.md:NN` line, and the item count comes from `grep -c '^[0-9]+\.'` under that heading; a plan-vs-tree difference you found is your finding, never a `Deviation N`. | Inventing Deviation 4/5 findings, and miscounting seven items as six (what went wrong, 2). |
| `factory/lessons.md` (Comments) | "A refusal's stated reason must hold for every input that reaches it; the plan's own cases routed to that error are the list", with T-144's `PositionOutOfOrder` example. Two redundant examples and one Zig sentence were shortened to stay inside the cap (1 799 words). | The run's only nit, and its reappearance in the next plan's fence (what went wrong, 1). |
| `factory/agents/retro.md` (Guidance) | New bullet: a finding about another role's report is quoted from that report (`grep -nF`, count the items), and the shape "a §4 fence's doc-comment reason refuted by the plan's own §7 case" is named as a plan fiction to price. | A future retro taking the evaluation's account of a report at face value. |

`fitness/manifest.json`: **unchanged.** `assertion-density >= 2`, `function-length <= 70` and
`line-length <= 100` are `fixed` style rules; `assert_density` sits at 2.00505 over a 2.0 floor and
the evaluation's Notes ask for room to *delete* a restating assert, so raising that floor would
forbid the cleanup it wants. `comment-ratio` (0.301 against a 0.307 ceiling) is the only non-fixed
threshold with margin, and tightening it buys comment *rewrites* — the mechanism that authors false
sentences (T-114). No new fitness function either: every product number this run needed was already
measured; the missing measurement is of the evaluation text, which is Proposal 1.

## Proposals

1. **Audit the evaluation the way `deviation_problems` audits the report** (`factory/iterate.sh`,
   ~`:1049`). Reuse that function with the roles swapped: for `round-N/evaluation.md`, each quoted
   span attributed to the report or the plan, each `§N`/`plan.md:NN`/`Deviation N` attribution, must
   be found in the file it credits (`grep -nF`), and the number of deviations it discusses must
   match `grep -c '^[0-9]+\.'` under the report's `## Deviations` heading. Report it as a
   `report_problems` count in `metrics.jsonl`, and note it in the next round's prompt. T-144 is the
   second run in a row where an evaluator's unquoted claim was wrong (T-139's "≈200 ulp", now a
   false sentence in T-090), and it extends the still-open T-139 proposal 2 from report *numbers* to
   report *citations*.
2. **Add T-144's two declined Notes lines to T-090's "Nits from T-144" section.** `nits_followup`
   copies only `## Nits`, and the evaluator weighed these true-but-misleading and did not file them,
   so no mechanism carries them: `src/model/attention.zig:359-360` ("while `k`'s heads are strided
   by the cache's own row count" — `b.k`'s heads are contiguous at `head * width`; it is the
   *cache* rows that are `cache.rows * width` apart, so name the cache) and `:235-236` ("one the
   caller's mask hides" — after this change the mixer reads no unwritten row at all, so that clause
   is belt-and-braces, not the reason nothing is zeroed). T-090 already lists T-144 in its `origin:`
   and holds the `PositionOutOfOrder` rewording, and no `todo` task sweeps `src/model/`
   (`grep -n 'attention' BACKLOG.md`: the sweeps are T-117/T-122 `src/quant/` and
   T-118/T-123/T-124/T-125 `src/gguf/` and the CLI; T-146 only *calls* this code).
3. **No backlog refactor from hotspots.** `factory/hotspots.sh report . 20` puts
   `src/model/attention.zig` in "churning, simple" (3 tasks, 1 734 lines, complexity 59, max 8 per
   function), so this run's defect is a sentence, not a file shape. The refactor candidates stay
   `src/model/reference.zig` (complexity 130, 6 tasks — queued as T-159, blocked on its own
   proposal 1) and `src/model/testing.zig` (127 — T-141); nothing new to add.
