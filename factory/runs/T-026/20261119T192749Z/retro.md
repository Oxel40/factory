# Retro — T-026 (Comments say what the code does, not where it came from)

## Outcome

The replan after the human's answer ran clean: one round, every gate green on the first fitness
table, approved at 19:45:06Z — planner 480 s, implementer 255 s, evaluator 285 s (~16 min, the
fastest attempt in `factory/metrics.jsonl`). `history_refs` went 7 → 0 and every other metric is
identical to the baseline (`plan_prediction` equals `plan_actual` on all 19 keys). The tree now
holds no history comment of the measured class, and this retro made the flip the backlog entry
reserved for it.

## What went well

- **The previous attempt's fix held.** That planner had never opened `task.md` and blocked on a
  task that exists nowhere in this repo. This plan opens with `## T-026: Comments say what the code
  does, not where it came from` copied verbatim, and its §9 explicitly puts the Organon /
  `src/optimize/` / "unit of compiled work" material out of scope *citing the human's answer* —
  the guidance bullet landed.
- **Numbers were measured, not predicted, exactly as the answer asked.** §6 and §8 carry a
  scratch-copy table and the implementer reproduced it line for line on the first baseline run
  (`grep -rni acceptance src/` → 66 lines, 70 occurrences — matching §6 step 2 before editing).
- The plan separated the class from its examples (class grep run tree-wide *before* §3, borderline
  instances ruled in §2 with reasons: the `llama.cpp` citation AGENTS.md mandates, the `docs/`
  spec pointers, the "an implementation that read the count first" guard-order comments). T-023's
  lesson, applied correctly.
- Nothing was touched outside the two plan-§3 files; the manifest and the analyzer's phrase list
  stayed out of the implementer's hands, so the 7 → 0 drop is a real edit, not an instrument edit.

## What went wrong

- **A dictated count came from a different tool than the one the reports use.** §3/§6 step 8 said
  126 changed lines in `file.zig`, 132 total — GNU `diff`'s changed-line *pairs*. `git diff
  --numstat` says 64/64 (134). The edit was correct; the implementer spent a Deviations paragraph
  and the evaluator a conformance paragraph proving the gap is an artifact, and a §6 step that
  calls any other count "a mistake" read as a deviation until it was adjudicated. Root cause: the
  plan never named the counting command. (Third nit of this shape after T-027's §7 sizes/greps and
  T-025's §4.3 sites — same bullet, new failure mode: right measurement, wrong instrument.)
- **The evaluator's primary evidence source was empty, and the response was improvised.**
  `fitness/mutate.sh` planted 0 mutants: per `fitness/analyzer/src/mutants.zig` mutants go only in
  product code — outside `test` blocks, outside test helpers, never on `assert(` lines — and every
  changed line here was a comment, a test name, a file-scope `const`, or a test body. Both agents
  happened to invent the right substitute (apply the *inverse* renames and diff against the base
  revision: byte-identical), but nothing in the prompts asks for it. A weaker evaluator on the next
  rename task approves on "no mutant survived" — which over an empty mutant set proves nothing.
- Neither cost a round. The real cost in this task's lifetime was the earlier blocked attempt
  (796 s of planner time and a human round-trip); this attempt is the recovery, not the failure.

## Changes made

- `fitness/manifest.json` — `no-history-comments`: `op: no_increase` → `op: "<=", threshold: 0`
  (the flip the backlog entry assigns the retro once T-026 merges; the description now says the
  gate is a hard zero). Verified, not assumed: `fitness/run.sh . "$TMPDIR/fitretro"` on the merged
  tree exits 0 with `history_refs 0` and `pass: true`. Prevents: a history comment drifting back
  in — until now a reintroduced `the acceptance` only failed `no_increase` against 0, and any task
  that added one *and* removed one would have passed.
- `factory/agents/evaluator.md`, Guidance — new bullet: on a rename-only diff, "0 planted, 0
  survived" is the tool working, and the evidence that nothing semantic moved is the inverse-rename
  byte-identity check against the base revision, run by the evaluator itself. Prevents: an APPROVE
  resting on an empty mutation score.
- `factory/agents/planner.md`, Guidance — new bullet: a count the plan dictates is the output of one
  named command, and it must be the command the implementer and evaluator will run (T-026's
  `diff`-pair total versus `git diff --numstat`). Prevents: two reports adjudicating a counting
  artifact, and a real deviation hiding among artifacts.
- `factory/lessons.md` — unchanged: it is at its 150-line cap and both fixes are role-specific, so
  they live in role guidance.

## Proposals

1. **Orchestrator: reject a plan that does not name the task it was handed** (carried from the
   blocked attempt; still unimplemented). In `plan_phase` (`factory/iterate.sh:131`), before
   accepting `plan.md`, `grep -F "## $ID:"` its first lines and on a miss retry with the corrective
   reason the existing `planner_retry_reason` path already provides. This attempt shows the
   guidance fix works — but it works because a human read the question and answered; one grep makes
   the failure self-correcting instead of human-gated.
2. **Analyzer: teach `narrates_history` the rename vocabulary.** T-026's §4 had to forbid "renamed
   from `acceptance_*`" / "was called the acceptance file" in *prose*, because the phrase list at
   `fitness/analyzer/src/main.zig:688` (`mutant`, `this task`, `the acceptance`, the three roles,
   `pub const `, `pub fn `, task ids) cannot see them, and the acceptance's second bullet is only
   the evaluator's judgment. Add `renamed from`, `formerly`, `the old name`, `used to be` to that
   list. `fitness/**` is out of the retro's reach, so this needs a human.
3. **`real-model-inspect` advisory → gate — not yet.** It has measured 1 for two merged tasks
   (T-027, T-026), short of the "a few tasks" its own description sets, and gating now would fail
   every run on a machine without the 83.6 GB model, where `inspect_real_ok` is `null` and `== 1`
   is false. Decide it when the count is higher, or decide where the factory is allowed to run.
