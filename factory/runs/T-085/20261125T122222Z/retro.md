# Retro — T-085 Gated dense attention reference op (20261125T122222Z)

## Outcome

Approved in one round: every gate green on the first fitness run, `plan_problems` 0 on the planner's
first attempt, and `plan_prediction` equal to `plan_actual` on every key except `loc` (21 970 predicted,
21 978 measured). 47 mutants planted, 46 killed, one guard-swap claimed equivalent and the evaluator
reproduced the claim by hand; the evaluator's `## Nits` was None. The signal is in the implementer's
seven `Deviations`: six corrected false sentences the plan's appendices dictated, and one fixed a real
defect in a plan-authored fixture.

## What went well

- The whole-file-appendix discipline held: Appendix A (474 lines) went in as bytes and differed from the
  plan in five disclosed places; `src/ops.zig` byte-identical to Appendix B. Plan-vs-actual metrics matched
  exactly, which is the second task in a row after T-083's clean single round.
- The implementer ran the mutation pass itself with the task base (the lesson from T-049/T-082), found the
  one survivor, and *checked* the equivalence claim by exchanging the two guards in a scratch copy instead
  of asserting it. It also refused the plan's fixture where the plan was wrong (Deviation 5) and disclosed
  the line-count consequence rather than hiding it in the numstat.
- The evaluator did not trust the gates: 14 hand plants in one scratch tree, each in its own bash call, on
  lines the tool never touches (test bodies, helpers, `case_operands`'s row stride), and it re-derived the
  fixture's expected bit patterns independently. It reproduced the plan's bad numbers by deleting the
  implementer's fix, which is what proved the plan's `5 631` came from stack residue.
- Change locality stayed at 5 files / 3 areas (`build.zig`, `src/ops`, `tests/golden`), with a new op file
  instead of growth in a hotspot.

## What went wrong

- **The plan's fixture handed the code under test an input slice longer than it wrote.** Appendix D's
  padded call took `k[0 .. kv_values]` / `v[0 .. kv_values]` (3 584 values) while `case_operands` fills
  `kv_head_count * n_kv * head_elements` — 512 for case 0 — so 3 072 operands were `undefined`, and the
  three `padded_*` constants the plan pinned "measured in this session" measured stack residue. The plan
  *had* run it and pasted what printed, and the file's `assert(padded_worst_ulp > dense_attn_ulp_max)`
  stayed comfortably true, so no checker, gate or mutant could see the unsoundness. Why no prompt caught
  it: every existing rule about unwritten slots is about the *output* buffer a claim judges (the `unwritten`
  NaN prefill); the input side — the length a slice is passed with versus the length the fixture wrote —
  was never stated. Had the implementer copied the fence verbatim, the tree would hold three golden
  constants that no regeneration moves the same way twice.
- **Six dictated comments were false, all in the shapes `factory/lessons.md` already names**: a
  counterfactual value ("with every mask entry 0 … 4.2, not 1", actually 94.4 — the T-032 "would give
  53.5" rule, shipped anyway, twice: §7 item 4 at `plan.md:262` and the Appendix A comment at
  `plan.md:671`); an identifier not in scope ("a query of 1, 1" where the file-level `q_pair` is `{3, 1}`);
  two guard comments restating their guard and pointing "see below" at nothing; two comments overstating
  what their assert pins. Cost one round's Deviations, not a round — which is the point of the lesson,
  not of a new one.
- **A paste wrote one line twice.** `plan.md:416` and `plan.md:418` are literally the same `//!` header
  sentence. Cosmetic, but it is a fourth owner of a fact (the file's header) inside the one fence that is
  supposed to be its only owner.
- Not a failure, and worth recording so no future retro mis-reads it: `usize_count` 123 → 135 (`warn`,
  advisory, `fixed`) and `fuzz_edges` noise (844 → 842 in the round's table, 902 in the implementer's own
  run) both behaved as designed.

## Changes made

- `factory/agents/planner.md`, the §Tests fixture-state bullet: added the input-side rule — the length a
  slice is passed with must equal the length the fixture wrote; fill every slot the call is handed from the
  record and say so, or shrink the slice. Named T-085's numbers (512 of 3 584 written; 5 631 → 5 127,
  index 2 430 → 6 010) and stated that a huge measured distance is *not* a tell, because the base file's own
  `mirrored_worst_ulp` is 16 996 132 297 and real. Prevents: a test that pins literals measured off
  uninitialized memory, which no gate, mutant or regeneration catches.
- `factory/agents/planner.md`, the whole-file-appendix bullet: `uniq -d` the non-blank lines of each fenced
  block next to `zig ast-check`. Prevents: a fence that declares a file's header twice and lands as an
  implementer Deviation.
- `factory/agents/retro.md`, the "`## Nits` says None" bullet: recorded that T-085 had seven deviations on a
  clean approval, six of them already-taught comment shapes (do not re-write those lessons), and that a
  suspicious measured number must be checked against its sibling constants in the same file before a lesson
  calls it a tell.
- `factory/lessons.md`: unchanged (at the 150-line cap; the rule added above is a planner rule, and the
  input-side buffer rule is already the twin of the output-side lesson there).
- `fitness/manifest.json`: unchanged. Every tightening-eligible function is already a hard zero gate
  (`vacuous_asserts`, `layer_violations`, `history_refs`, `todo_count`, `alloc_untested_files`, …) and the
  rest of the near-miss metrics are `fixed` style limits or rising advisories (`usize_count`), which the
  ratchet rule forbids touching.

## Proposals

1. **Make the orchestrator's plan checker parse the appendices** (an analyzer/`iterate.sh` feature, next to
   T-084's proposal 2). For every fenced block under a heading that claims a whole file, run
   `zig ast-check` (Zig) or `cc -fsyntax-only` (`.c`/`.h`, with the include flags `tests/golden/gen/run.sh`
   passes), and report any non-blank line the block holds twice. T-064's Appendix B had one unclosed paren
   and cost three rounds; T-085's duplicate header was caught only because a human-read role noticed it.
   Both score `plan_problems: 0` today, and the planner's own prompt already orders these checks — an
   unenforced rule is the difference.
2. **A metric for what the mutation pass cannot reach.** `fitness/analyzer/src/mutants.zig` skips every line
   holding `assert(` ("Mutating an assert tests the assert, not the tests"), so `attention`'s eight asserts
   — the precondition guards the plan chose over error returns — got no mutant at all, and the round's
   "46 of 47 killed" says nothing about them. Propose a tracked count of changed assert lines no mutant
   touched, so the scope of the kill score is visible to the evaluator and /steer. Needs a new measurement,
   so it is a human call.
3. **Product decision on `attention`'s mask guard and its inferred `kv_heads`** (planner cannot take this
   inside a task that scoped it out in §9). Measured this run: a `NaN` mask value passes
   `!isFinite(mask_top)` — `@max` skips NaN — and then aborts at `src/ops/attention.zig:128`
   (`assert(sum >= 1.0)`, exit 134), while a `+inf` mask is refused as `AllKeysMasked`, a name that says
   nothing about infinities. That is the position of ggml's own `assert(!isnan(wp[i]))`
   (`ops.cpp:5663`), so either the doc comment states that the reference's panic is the contract, or the
   guard widens with a new error name and a fixture. Separately, `kv_heads = k.len / (mask.len * elements)`
   (`attention.zig:98-107`, plan §2 chose "no row count parameter is added") silently re-maps head rows for
   a caller that hands a longer cache with a shorter mask; nothing in the suite pins that case.
4. **Prioritise the T-080 proposal: one owner for the golden-op ULP harness.** This run added a fifth copy
   of the same scaffolding — `<op>_ulp_max`, a `within_ulp_bound`/`<= ulp_max` comparison, and the `Report`
   walk now lives in `swiglu_test.zig:52/81`, `router_test.zig:675/710`, `mrope_test.zig:631/661`,
   `gdn_step_test.zig:247` and `dense_attn_test.zig`, and the evaluator again flagged an `expect(… <= ulp_max)`
   as implied by the `expectEqual` two lines above it. `factory/hotspots.sh` puts five golden test files in
   the top nine churn hotspots, each coupled to `build.zig`; `tests/golden/compare.zig` already exports the
   rest of that harness, so the next golden op should copy one call, not a block.
5. **`usize_count` needs a human decision, not another paragraph.** It rose 123 → 135 for the third task in
   a row, entirely in new test code copying the sibling files' style, and it is `fixed: true` and advisory,
   so no role may touch it. Decide whether it becomes a gate at some ceiling or stays a trend the evaluator
   reads.
