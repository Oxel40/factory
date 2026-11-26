# Retro for T-093: `run.sh` writes the goldens into an output directory

## Outcome

Approved in one round, every gate green, `plan_prediction` equal to `plan_actual` on every metric.
The orchestrator applied Appendix A itself (`plan_files_applied: 1`), so the implementer's job was
to verify that applied tree byte-for-byte and run §6/§7 — 916 s of implementer and 1066 s of
evaluator, the cheapest pair of the last ten attempts. The mutation pass reported
`not applicable` (the diff is generator shell and C plus one Zig doc-comment token: 295 + 823 + 66
+ 84 lines, one of them Zig), so all mutation evidence was the evaluator's and the implementer's
ten hand plants.

## What went well

- Appendix A applied byte-identically, checked twice from independent directions: the implementer
  `patch -p1`-ed the extracted appendix onto a pristine `git archive f66130b` and named all four
  files identical, and the evaluator re-did it. "Deviations from the plan: None" was true, and the
  diff held to the four planned files (138 changed lines, 4 files, `src/ops` + `tests/golden`).
- Every acceptance item carries a base control, which is what made the round's evidence real: the
  failing-generator run at the base truncates `ops/README.md` from 583 to 83 lines while the new
  code leaves it whole, and both T-077 nits are pinned by probes that behave differently at the base
  (a 27-byte sentinel `matvec.bin` → 229 840 bytes at the base; a refused tensor name leaves 27
  bytes fixed against 0 bytes).
- Ten hand plants where the tool could reach nothing, including one that only `diff -r` catches
  (the copy block moved above the README's byte-sum and `Strata commit:` appends: 579 lines against
  583).
- The plan pre-declared the one acceptance clause that cannot hold literally (`git status
  --porcelain tests/golden/` while the probe patch is in `gen/`) and replaced it with the check that
  states the intent, so nobody wasted a round on it.

## What went wrong

1. **§3's count cells and §6 step 1's `Check:` numbers were typed, not pasted.** The table said
   `run.sh` "236 → 296", "+63 −3" and "139 changed lines (+107 −32)", and §6 told the implementer
   that `grep -c '' tests/golden/gen/run.sh` → `296` with anything else "a mistake in the
   application". The tree, Appendix B and `git diff --numstat` all say 295 and `+62 −3` (138
   changed lines), so the plan's own Check line fails against the plan's own output. Root cause:
   the planner prompt has a re-count rule for a whole-file appendix fence ("re-derive §3, §6 and §8
   from the fence", learned from T-060/T-058/T-065) and nothing for an appendix in `git diff` form,
   where the counts belong to the tree *after* `patch -p1`. The same shape — a §3/§6 count nobody
   measured — cost T-092 the run before this one.
2. **The argument guard's degenerate member was never an input, and its comment claims it is
   covered.** §7 tests a missing `--out`, an unknown flag and a bare directory, but not
   `--out ""`: `[ $# -lt 2 ]` passes it, `dest=''`, and the run does its full generator pass and
   then `mkdir -p /quant`. The shipped header comment states the guard refuses an empty directory,
   so nit 3 and the hole are one cause — the guard's empty-value case exists in no test and in no
   line of §4. This is the `== 0` / empty-input rule the planner already has for readers, applied to
   a shell argument count for the first time.
3. **Two dictated comments state a guarantee wider than the mechanism.** "A run that stops in the
   middle therefore leaves its destination exactly as it found it" is false for a failure *inside*
   the copy step (measured: a destination `ops/` with mode 000 exits 1 after `$dest/quant` was
   already refreshed), and "`gen='' # … empty before the first one and after the last`" is refuted
   by the appendix's own block, which sets `gen='the copy into the destination'` at :291 and never
   clears it — which is exactly why the trap names the copy step. Both are readable off the plan's
   own fence at plan time; no gate and no mutant can see either.
4. **A wall-clock figure named no cache state.** §8's "2 675 ms cold with `$build` deleted" measures
   23 487 ms in a session whose ggml objects were really absent (the implementer measured 23 487 ms;
   the evaluator 23 595 ms). Warm numbers do reproduce (plan 1 597 ms, measured 1 585 ms against
   1 577/1 659 ms at the base). Harmless this round, and the wrong magnitude for the `golden_regen_ok`
   gate that will use it as a budget.

## Changes made

- `factory/agents/planner.md` (Guidance): for an Appendix A in `git diff` form, both count commands
  (`grep -c ''` and `git diff --numstat <base>`) run on the tree *after* `patch -p1` into a pristine
  base copy, and §3's cells and §6's Check numbers are copied from that paste — prevents a §6 Check
  line that fails against the plan's own output, and the re-measurement it cost here (wrong 1).
- `factory/agents/planner.md`: a stated duration names its cache state and the command that cleared
  it — prevents the next task's gate inheriting a warm-cache figure as its timeout (wrong 4).
- `factory/agents/planner.md`: a guard on an argument *count* has the empty value as its degenerate
  member (`[ $# -lt 2 ]` accepts `--out ''`), §7 names it beside the missing one, and the comment
  calling the guard sufficient goes false with it — prevents wrong 2 (both the hole and its line).
- `factory/lessons.md` (Planner, one clause added to the "guarantee stronger than the mechanism"
  lesson): a stage-then-copy guarantee covers only the steps *before* the copy, so a
  "stops in the middle … leaves its destination exactly as it found it" comment goes false when the
  copy itself fails, refuted by a `chmod 000` destination — prevents wrong 3. (File now 146 lines.)
- `fitness/manifest.json`: unchanged — no ratchet was available. Every zero-threshold gate is at a
  hard zero, `line_length_max` sits exactly on the fixed 100 and `assertion-density`,
  `function-length`, `explicit-int-sizes` are fixed style limits, and `fuzz_edges` went down
  (843 → 824), so nothing this code meets with margin could be tightened.

## Proposals

1. **`golden_regen_ok` is now unblocked.** T-093 merged its prerequisite (`run.sh --out DIR`,
   generate-then-copy, accepted by the humans in the T-077/T-084/T-086 proposals). When it is
   written, take its time budget from a warm run measured inside the fitness environment: warm is
   1.5–1.6 s, and "cold" is 23.5 s with no cached ggml objects — T-093's plan figure of 2 675 ms is
   not a cold number.
2. **Let the orchestrator run the plan's own `Check:` lines before round 1** (`factory/iterate.sh`,
   next to `plan_problems`). It already applies the plan's appendix and records
   `plan_files_applied: 1`, so it can parse the `command → expected` pairs in §6 and report a
   mismatch as a plan problem. Whole-file fences are covered by the planner's own re-count rule;
   diff-form appendix counts are checked by nothing, and here the mismatch was only caught because
   the implementer happened to run the check and flag it in `Concerns`.
3. **Task-text decision for the `golden_regen_ok` acceptance**: an item that patches a generator to
   force a failure cannot also require `git status --porcelain tests/golden/` to be empty, since the
   patch is itself a row in that output. Word it against the generated paths
   (`tests/golden/ops tests/golden/quant`) or against the `--out` directory, so the next planner
   does not have to reinterpret the acceptance in §2.
