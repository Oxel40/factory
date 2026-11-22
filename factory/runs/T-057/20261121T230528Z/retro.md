# Retro — T-057 SwiGLU reference op (20261121T230528Z)

## Outcome

Approved in round 1: every gate green first time (`tests` 257 → 264, 4/4 planted mutants killed,
`mutation_score` 1), 246 product lines over 3 files, no path violation, no stall, no timeout, one
planner attempt. Nothing about the code cost a round; what the run produced is two false claims that
survived into documents — one in the plan's dictated comments (caught by the implementer, proved by
the evaluator) and one in the implementer's report (caught by nobody).

## What went well

- The planner built the whole change in `$TMPDIR/scratch` and measured everything: the ULP histogram
  (`ULP 0: 628, 1: 8, 2: 3, 3: 1` = 640), worst element 585 at 3 ulps, the density arithmetic
  (`2.114094 = 315/149`, the three functions newly qualifying), the exact `git diff --numstat`
  predictions. `plan_prediction` matched `plan_actual` on every key except `loc`, off one line
  because the implementer added one doc line — the best prediction signal in `metrics.jsonl`.
- All three files were pasted whole as appendices (§3's table, Appendix A/B/C), so the implementer
  copied rather than designed, and stayed exactly inside §3.
- The implementer *audited the plan's prose*: it corrected the two off-by-one ggml citations
  (`vec.h:1046`/`1047`), replaced "4.2 billion" with the measured 4 278 190 079, and rewrote the
  comments claiming the golden came from `expf` — each with the grep or probe output beside it.
- The evaluator did not trust the tool's 4/4: it noticed both statement/operand deletes never
  compiled, hand-planted 12, killed 10, and turned the two survivors into verdicts. Its nits are
  real and cheap: an unpinned `report.worst_index`, and `-mcpu=baseline` in
  `tests/golden/gen/run.sh` — an option this toolchain rejects, which makes the golden README's
  "Re-running `run.sh` reproduces these bytes" currently unfalsifiable.

## What went wrong

- **The plan dictated a false fact about how a golden artifact was made**, and the false premise came
  from `task.md` ("the `expf` that made the golden bytes"). §2, §4.1 and C.3 repeated it into three
  comments. Why was it not measured? The planner probed those exact 640 golden words — for the ULP
  distance from `@exp` — but never asked which candidate `exp` reproduces them. It was one extra
  expression away: the evaluator's two C probes give 0 of 640 words differing for
  `ggml_v_silu`/`ggml_v_expf` (SSE2) and 70 differing, worst 116 ulps, against glibc `expf`. Cost:
  no round (the implementer caught it), but the task's fallback rule ("port the polynomial above 4
  ULPs") rests on a premise that is false, and the comments a reader trusts were wrong in the plan.
- **The implementer reported a deviation from a plan step that does not exist, and acted on it.**
  `plan.md` has no `§5 step A`, no `C.0`, no `§6 C.2` at line 542 (§5 is Template, §6 is seven
  numbered steps, and its §9 forbids touching `tests/golden/ops/README.md`). Its session compacted at
  00:53:41 and the report was written at 01:05:09, so the section labels are reconstructed memory. It
  got as far as an `edit` on that README — inside `tests/`, so no path guard catches it — and only the
  remembered `oldText` failing to match kept it out of the diff. The root cause is that the rule
  "a plan citation counts only with the text `sed -n` prints in this session" lives in the same
  context that a compaction throws away, so the check has to be run by the role that reads the plan
  fresh. The evaluator's "every deviation I checked is an improvement" is true and incomplete: it
  grepped the ggml citations and Deviation 4, not the plan citations.
- **The planner burned ~30 of its 4817 s on mutation passes its own Guidance forbids** — a
  backgrounded scratch run at 23:48, then `timeout 900` and `timeout 600` runs at 00:10–00:20 — and
  the §8 sentence they were meant to support is wrong anyway: it credits "`§4.3`'s `unwritten`
  prefill" with killing the statement-delete mutant, which the tool reports as
  `killed_by=compilation` (unused capture), so no test ever saw it. The substance survived (the
  evaluator's partial-write plant dies on the prefill), which is exactly why an unattributed
  mechanism is cheap to write and expensive to inherit.
- Both surviving hand plants (`apart >` → `apart >=`, `one.tensor_bytes` → `one.vector_bytes`) and
  both nits sit in `tests/golden/ops_test.zig`, now the third-hotspot file (4 tasks, 845 lines
  changed, 833 lines) and the file every M2 op task appends ~150 lines to.

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/agents/planner.md` (Guidance) | Which code produced a golden artifact is measured, not inherited from the task text: reproduce the artifact's bytes from each candidate in the scratch copy and paste how many words match. | §2/§4.1/C.3 dictating "the C `expf` of the ggml build" into three product comments when the golden is `ggml_v_expf`'s SSE2 polynomial's (0 vs 70 of 640 words). |
| `factory/agents/planner.md` (Guidance) | If a mutation pass is run at all, §8's kill mechanism comes from the run's `killed_by=` field; `killed_by=compilation` is the compiler, not a test. Names the ~30 min this run lost to three passes. | §8 crediting the `unwritten` prefill for a mutant that never compiled, and a false mechanism entering the plan, the report and the evaluation. |
| `factory/agents/implementer.md` (Guidance) | Re-read `plan.md` from disk after your own context is compacted before citing *or obeying* a section; a step you cannot `grep -n` is not an instruction. | Acting on the phantom `§5 step A` and editing `tests/golden/ops/README.md`, a file §9 puts out of scope that no path guard protects. |
| `factory/agents/evaluator.md` (Guidance) | Audit every `## Deviations from the plan` citation with `grep -n` over `plan.md` before weighing any of them, then check the diff for the file a phantom citation names; say which deviations you grepped. | The fabricated Deviation 1 reaching the approved record unchallenged while every gate passed. |
| `fitness/manifest.json` | None. Every gate that could ratchet either is `fixed` (function-length, line-length, assertion-density, usize_count) or at its margin (`line_length_max` 100 on 100); `fuzz_edges` (638 → 639 → 662, and T-055's 615/614) is Zig's random count and stays untracked-by-gate. | — |

## Proposals

- **Backlog: one test file per golden op.** `tests/golden/ops_test.zig` is the third hotspot
  (`4 tasks, 845 lines changed, 833 lines now`) and each M2 op task appends ~150 lines to it; the
  matvec task will add more. Split it into `tests/golden/rms_norm_test.zig`, `…/swiglu_test.zig`,
  `…/matvec_test.zig` over the shared `tests/golden/sample.zig` walk, with the difference helpers
  (`count_differences`, `ulp_order`, `ulp_difference`, `worst_ulp_difference`, `UlpReport`) in one
  shared file. Both surviving mutants and both nits of this round are in that file's shared helpers,
  and a per-op split keeps an op task's diff to its own file plus the shared helper.
- **Mutation tool (`fitness/analyzer/src/mutants.zig`): a plant that compiles where a partial write
  belongs.** Both operand-delete and statement-delete on a loop's assignment line leave an unused
  capture, so they land in `mutants_invalid` (2 of 6 here) and the tool never runs a test against an
  unwritten output slot; the evaluator had to hand-plant `if (index < 320) out[index] = …` to show
  the `unwritten` prefill works. A `write-range` operator (narrow the store's guard/index) would make
  that claim a gated one instead of a judgment call, and would apply to every op and writer file.
- **Product decision the task text left open:** the evaluation proved the golden's SwiGLU outputs are
  bit-exactly ggml's SSE2 `ggml_v_expf`/`ggml_v_silu` polynomial's, so porting that polynomial (the
  task's stated fallback) would retire the 4-ULP tolerance for bit-for-bit equality like RMSNorm's,
  rather than only widening it. `@exp`'s accuracy is the only reason the current test is not exact,
  and it sits one ulp under the bound. Whether to trade the tolerance for a ported polynomial, and
  whether the bound should move once `tests/golden/gen/run.sh` pins the SIMD width (this round's
  second nit), is a human call about the acceptance of the op tasks.
