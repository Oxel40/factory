# Retro T-052 — Each area registers its own tests (20261120T175215Z)

## Outcome

Approved in one round: `src/gguf.zig` and `src/model.zig` are new area roots, `src/quant.zig` keeps
its re-exports and gains the area's anchor block, and `src/main.zig` now names only the three roots
(114 product lines, 4 files, all 29 fitness rows pass, `tests` 210 → 211). The plan was **truncated**:
§10.2–§10.4 were never written, the completeness check caught it twice, the retry changed nothing
(`plan.md` is byte-identical to `plan-attempt-1.md`), and the implementer rebuilt three of the four
code regions from §2.3/§3/§6/§7 and hit every stated number. The evaluator approved with two nits on
doc comments and one gap it handed to the fitness functions.

## What went well

- The plan measured its own design before proposing it: §2.1 showed that the task's literal "one
  `test` block per root" shape gives `tests` 204 and fails `tests-never-shrink`, and chose the
  relocation (11 anchors, 211) instead of gaming the gate. The evaluator independently confirmed the
  alternative is unreachable without touching an existing named test.
- §7 named negative controls that no gate provides — the unreferenced file that exits 0, the
  referenced one that exits 1, and the negative control showing `main.zig`'s block carries 93
  registrations so forgetting it is silent. The implementer and the evaluator both ran them, in
  `$TMPDIR` copies, with fresh caches.
- The implementer coped with a broken input rather than inventing: it listed the truncation as
  Deviation 1 with the grep proving it, derived the three missing regions from the plan's own
  constraints, and reported every §6/§7 number as measured output. That is why a truncated plan cost
  no round.
- The evaluator planted the mutants the tool could not (the mutator planted 0 — every changed `src/`
  line is an `@import`, a brace or a comment), and turned two surviving hand-mutants into a fitness
  gap rather than a defect of this change.

## What went wrong

1. **The plan lost its tail again, and this time the mechanism was not the output limit.** The
   attempt-1 session wrote §1–§9 + the prediction first, then appended the appendix one `cat >>` per
   call — exactly what the guidance says. It appended §10.1, then ran a verification command; the
   watchdog stops a planner 45 s after the last *change* to `plan.md` (`DONE_GRACE_S`), so it died
   between appendix blocks. The guidance treats the tail loss only as a one-call output-limit
   problem, so it gave no protection here. Why the grace exists (a finished role must be stoppable)
   is fine; what is missing is that the plan file is a heartbeat as well as a deliverable.
2. **The retry was a 120-second no-op that read as a genuine second attempt.** `plan_problems` says
   "cites §10.2, but no heading has that number" — a citation-typo symptom, not "your appendix is
   truncated, three sections have no body". And `planner_retry_reason` orders the work as *copy the
   kept plan, then fix it in place*: the `cp` set `written_at`, the retry agent went to re-measure the
   three files in a scratch tree to write them verbatim, and the 45 s grace expired before it wrote.
   The note "planner attempt 2 wrote an incomplete plan" then told the human the retry had tried and
   failed, when it never touched the file. The factory accepted the truncated plan deliberately
   ("a second incomplete plan is still a plan") — that judgement held this time only because the
   implementer was strong.
3. **Two plan numbers had two owners and one was unmeasured.** §10.1's label said "38 lines" for a
   paste of 39 (the same planner's own scratch run printed `39 src/gguf.zig`, after the label was
   written), and §3 called `src/quant.zig` "24 → 35 lines" where the base file is 20 — that one is
   already covered by the "read the file at the task base" lesson. Cost: `loc` 11233 vs the predicted
   11232 and two Deviations. Both were caught by the §6 Check lines, which the plan *had* measured.
4. **Nothing enforces the invariant this task creates.** A root that omits one of its area's files,
   or duplicates one, leaves `zig build test` at 211/211, exit 0, and `layering` blind (`layers.zig`
   only rejects *upward* imports, so §4.3.1's "a root that names a file outside its area breaks the
   layering gate" is only true for higher areas). Plan §9's reason for excluding a
   filesystem-walking test is sound, so the check belongs in the analyzer, and it is not there yet.

## Changes made

- `factory/agents/planner.md` (Guidance): the tail bullet now names the second mechanism and the
  rule — `plan.md` is a **heartbeat**: the watchdog stops a planner 45 s after the last change to it,
  so no `zig build test`, `fitness/run.sh` or scratch re-copy may run while part of the plan is
  unwritten; append the next block *before* any command that can run that long, then re-touch. The
  T-032/T-034/T-036/T-038 enumeration was condensed to make room. Prevents: another §10-shaped plan
  reaching an implementer.
- `factory/agents/planner.md` (Guidance, new bullet): on a retry the `cp` of the kept plan is itself
  the last change the watchdog sees, so append the missing sections in the first calls, measure
  afterwards, correct numbers with `sed -i`. Prevents: a retry that dies having changed nothing
  (T-052 attempt 2, 120 s, byte-identical file).
- `factory/lessons.md` (Planner, same bullet): merged the "a count *labelling* a block you paste has
  two owners and no gate reads it" case (T-052's "38 lines" over a paste of 39) with the existing
  T-031 two-owners-of-one-offset case; pruned two duplicated example clauses and the
  `[254, 255]`-style second example to hold the 150-line limit. Prevents: a §6 `Check:` line that
  contradicts the plan's own pasted block.
- `fitness/manifest.json`: **no change.** Nothing here should ratchet — `line_length_max` and
  `assert_density` are `fixed` style limits and sit exactly on their gate (100, 2.15), and the metric
  that would matter (root registration) is not measured yet.

## Proposals

1. **Orchestrator: report a truncated plan as a truncation.** In `plan_problems`, when the plan's
   last heading has no body or the file ends inside a fenced block, print
   `the plan ends inside §10.1; cited but absent: 10.2, 10.3, 10.4` instead of three
   `cites §10.N, but no heading has that number` lines. The current wording reads as a citation typo
   and sent T-052's retry off to re-measure instead of to write.
2. **Orchestrator: stop the retry prompt from starting the grace clock.** `planner_retry_reason` says
   "Copy it to `plan.md` with `cp`, then fix exactly these problems in place"; that `cp` restarts
   `DONE_GRACE_S`, so a retry that re-measures before appending is killed with the file unchanged.
   Put "append the missing sections before anything that can run 45 s" ahead of the copy (or keep the
   copy out of the prompt), and note the truth in the journal: when attempt 2 leaves `plan.md`
   byte-identical to `plan-attempt-1.md`, say `planner attempt 2 changed nothing`, not `wrote an
   incomplete plan`.
3. **New fitness function (needs a new measurement): `area-roots-complete`.** In
   `fitness/analyzer/`, for each area root `src/<area>.zig` assert its `_ = @import("…")` set equals
   `src/<area>/*.zig` exactly — no file of the area missing, no duplicate path, no path from another
   area (a root may import the areas *below* it; `layering` still judges direction). Today the
   evaluator's two surviving hand-mutants — dropping `gguf/cursor.zig`, replacing `quant/float.zig`
   with a second `quant/q2_0.zig` — leave `zig build test` at 211/211 exit 0 and every metric green;
   only a review-time grep sees them. Gate at 0 once it exists.
4. **Human, one line:** `AGENTS.md` still says "(Until T-052 lands, areas without a root file are
   still referenced from `src/main.zig`.)" — T-052 landed, so that sentence is now false, and §9 of
   the plan correctly left it to a human.
5. **Backlog decision, not this retro's edit:** `src/main.zig` is still the #1 hotspot
   (`factory/hotspots.sh`: 11 of the last 20 tasks, 680 lines). T-052 removed its test-block churn;
   what is left is its report/CLI code, which changes with every quant task. Splitting it into a
   `cli/` area is a new area, and `AGENTS.md` reserves that to the humans — decide it before the next
   CLI-shaped task, and note `fitness/analyzer/src/layers.zig` already lists `ops` and `cli`, whose
   roots would take `grep -c '_ = @import' src/main.zig` from 3 to 5 with nothing enforcing it
   (`listed-areas` is advisory).
