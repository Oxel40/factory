# Retro T-103 — PLE injection (attempt 20261212T141713Z)

## Outcome

Blocked at round 2 with `NEEDS_GUIDANCE`: the change itself is finished and every gate is green
(round 1 failed `function-length` 89>70 and `no-surviving-mutants`; round 2 closed both, mutation
83 of 84 killed, one claim judged sound), but the task's first acceptance line cannot be met by
any implementation of this task — layers 1 and 2 sit at `1.1942177019980756e-3` and
`3.3145187907724985e-3` against `rel_l2 <= 1e-3`, while all ten PLE stage comparisons are at
rounding size (worst `9.5367431640625e-7` max_abs; `ple_out-1`, the row the block's mix reads,
`2.9802322387695312e-8` / `8.26171618001804e-8`). 1 839 product diff lines, 13 files, 4 h 17 min
wall (builder 7 205 s and timed out, implementer 3 694 s, evaluator 1 846 s).

## What went well

The human's 2026-12-12 answer (`factory/runs/T-103/guidance.md`) turned an unanswerable question
into an instrument: recapture M3 with ten `ple_*` stage files for block 1, compare every stage,
find the first over tolerance. The plan built exactly that, and the instrument answered in two
rounds and 4 h 17 min what the first attempt (5 rounds, 9 h 13 min, same verdict) could only guess
at: no stage is over tolerance, so the distance enters **after** `ple_out`, in merged T-134…T-140
mixing and mixer code the plan names and excludes. Both attempts now agree on the same evidence,
which is what a human needs to decide. The evaluator re-measured everything in a `$TMPDIR` copy,
ran five hand plants, judged the one equivalence claim, and found a harness bug no role could see
(under Proposals).

## What went wrong

1. **Round 1 bought two gate failures the plan had already predicted past.** `block_checkpoint`
   (the file's longest function, 65 lines at the task base, 69 in the plan's own §8 row) took ~10
   more lines from §4's stage-printing, and shipped at 79; the fixture `walk_ple_capture` at 89.
   Why no measurement: the builder died at the 7 205 s cap before its last `run.sh`, so its diff
   reached fitness unchecked — the third capped builder session in this line of guidance
   (T-100, T-102, and both T-103 attempts at 7 205/7 207 s). The §8 row is the cheaper fix: it
   copied the base number and the threshold and never named the declaration the plan lengthens.
   `function-length` has failed exactly twice in this manifest, both times in
   `src/cli/forward.zig`, the #1 hotspot in `factory/hotspots.sh` (5 tasks, 5 510 lines changed).
2. **A name-length cap priced 9 bytes too wide, with a comment that contradicts it.** `reference.zig`
   shipped `ple_stage_name_bytes_max = 32` with a comment reading "the longest stage name, a block
   number of two digits, the `-` and `.bin`" — that sum is 23 — and a cap no input can reach past
   hides its slack from every test, so round 1's `limit` mutant (`32 → 33`) survived and cost the
   round. The tree already had the pin twice (`routing_name_bytes_max`, the block-name bound); the
   new code just did not use the pattern.
3. **A false sentence in the record of a blocked round.** Implementer Deviation 1 says "Plan §3/§4
   shipped `ple_stage_name_bytes_max: u64 = 32` with the comment …"; `grep -n
   "ple_stage_name_bytes_max" plan.md` answers one line (a file-list entry) and neither `= 32` nor
   the comment appears in the plan — the `32` and its comment were round 1's *code*. The deviation
   is real (it deviates from the previous round) but its citation is invented, the same shape the
   builder prompt already covers ("`grep -nF '<the words you quote>' plan.md` before you quote
   them"). The evaluator caught it at no cost, and `factory/agents/implementer.md` is at 3 992 of
   4 000 words with that rule already in it, so it gets no new paragraph here.
4. **`plan_problems: 1`, again on a fence the builder did paste.** plan.md:200 holds a correct,
   measured metrics object under a **bare** ` ``` ` fence; the checker greps `^```fitness-prediction`
   (`iterate.sh:364`), so the run reported "no ```fitness-prediction block" and `plan_prediction` /
   `plan_actual` / `plan_prediction_off` are all null for this run — the plan-honesty check ran on
   nothing. One missing info string.
5. Things that cost time but belong to no role: the builder inherited a stopped attempt's diff and
   shipped ~1 030 non-test product lines (well over the contract's ~300-line split trigger, though
   most of it is re-verification of inherited code the human asked for); the role's mandated
   `mutate.sh` call gets 600 s (`iterate.sh:998`, `STALL_S*2/3`) while the round's own pass on this
   diff needed 1 123 s / 1 139 s for ~105 mutants, so round 2 spent three truncated passes plus two
   hand plants to cover what one budgeted command cannot.

## Changes made

- `factory/agents/builder.md` (Guidance, "Measure, do not quote"): a §8 row that copies the base
  number and the threshold predicts nothing — name the declaration the change lengthens and what it
  will measure; when the base's longest function sits within a few lines of the ceiling, §6 opens
  with the split. Prevents: the round-1 `function-length` failure (89 and 79 on a file the plan
  knew was at 69 of 70), the second such failure in `src/cli/forward.zig`.
- `factory/agents/builder.md` (Guidance, "Comments"): a buffer-width cap is the sum of the parts its
  own comment lists, priced from the longest name/record the code builds and pinned with that name
  as a literal. Prevents: the round-1 `no-surviving-mutants` failure on
  `reference.zig:51 limit` (`32` where its comment sums to 23).
- `factory/agents/builder.md` (Guidance, "Plan on disk, then build"): the fence's info string
  `fitness-prediction` is part of the check; a correct metrics object under a bare fence reads no
  block at all. Prevents: `plan_problems: 1` plus a null `plan_prediction` row for a run whose
  numbers were measured.

`fitness/manifest.json`: unchanged. Every tightening candidate is a style rule marked `fixed`
(function-length 70, line-length 100, assertion-density 2), the never-greater freezes (`usize_count`,
`line_citations`, `citations_bad`, `mutants_survived`) are already at 0/100, and the one loose
advisory-looking gate worth ratcheting — `forward-check-routes` — is reading a field the product no
longer emits, so any number it prints is fiction until the harness is fixed (Proposal 1). Tightening
`comment-ratio` (0.307 vs a merged 0.303) would spend the next T-103 attempt's margin: its tree sits
at 0.305.

## Proposals

1. **`fitness/run.sh` reads a field the product stopped emitting.** `run.sh:163-164` counts
   `select(.checkpoint == "ffn" and (.match == true or .match == "match"))`, but the product emits
   `"verdict"` (`src/cli/forward.zig:101,118`), so `forward_routes_matched` and the advisory line
   `routes: 48, matching the capture in order: 0` have read 0 for every tree back to T-133 while
   three routes matched. Read `.verdict`. Same block, `run.sh:169` prints `.checkpoint` for every
   non-`ffn` record, so the ten new PLE stage lines reach `round-*/fitness.md` as ten nameless
   `ple max_abs …` rows — print the stage name. Until this lands, `forward-check-routes` must not
   be tightened or used as evidence.
2. **Backlog task: split `src/cli/forward.zig`'s checkpoint/report path.** `hotspots.sh report . 20`
   puts it in the top refactor quadrant (5 tasks, 5 510 lines changed, complexity 61), it is coupled
   to `src/model.zig` and `tests/equivalent_mutants.jsonl` in 4 tasks each, and it is the sole cause
   of both `function-length` gate failures the manifest has ever printed. T-103's round 2 split
   `block_checkpoint` and the fixture, which leaves `check_model` at *exactly* 70 — the next task
   that touches the walk fails that gate in round 1. Extract the per-checkpoint comparison and its
   printing into their own file before that task runs.
3. **Analyzer feature: an association mutation operator** in `fitness/analyzer/src/mutants.zig`. No
   operator reassociates a float add chain, so the same shape has been caught three times only by an
   evaluator's hand plant — T-087, T-098, and this round's single nit (`src/model/ple.zig:323-325`,
   `(wide + gated) + conv` versus `wide + (gated + conv)`, planted green through 586/586 tests). The
   lesson for it already exists; per `factory/lessons.md` a shape that fails three times is a gate.
4. **Orchestrator: the role's mutation pass cannot cover a large diff.** `iterate.sh:998` gives each
   role `MUTATION_BUDGET_S=$((STALL_S*2/3))` = 600 s inside `timeout 840`, while the round's own pass
   on this diff ran 104 mutants in 1 123 s (round 1) and 105 in 1 139 s (round 2). Round 2 needed
   three truncated passes plus two hand plants to reach all 105. Either make the prompt's command
   name the changed files (`mutate.sh`'s named-file mode) so every mutant runs within the idle
   ceiling, or split the budget across two calls.
5. **Equivalent-claim matching should not be by identical line text.** `mutate.sh` matched this
   round's `errdefer gpa.free(memory);` survivor at `src/cli/forward.zig:389` against an earlier
   claim for a *different* `errdefer` (four such lines share the text in that file), so the fitness
   report printed the `mixer_run` reason for a `ple_run` survivor. The evaluator only noticed
   because it read the code, and the sound claim is a new one at `tests/equivalent_mutants.jsonl:45`.
   Put the enclosing function (or line number) in the claim's key so a claim cannot excuse another
   site.
