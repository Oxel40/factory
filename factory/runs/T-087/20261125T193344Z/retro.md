# Retro T-087 — Hyper-connection reference ops

## Outcome

Approved in one round, every gate green first try: `src/ops/hyper.zig` (429 lines, 4 ops, 12 unit
tests) plus 188 lines of golden stage pins in `tests/golden/hc_mix_test.zig`, 626 diff lines over 4
files, mutation 69 planted / 69 killed, planner 4607 s, implementer 2792 s, evaluator 1770 s, no
stalls, timeouts or path violations. The whole signal is in the three `## Nits`: one plan-dictated
comment inverted, one citation the implementer's own correction pass authored, and one arithmetic
order the whole suite cannot separate.

## What went well

- The implementer's deviation-4 pass audited the plan's dictated comments against probes and
  rewrote **ten** false ones before shipping (a "three stages" header over four steps, "a factor of
  a thousand" about widths that are equal, a swapped `silu`-first/no-scale pair, a `0x4174_8E78`
  attributed to `1.4621172`, "a format this tree does not read" refuted by `src/quant/dequantize.zig`).
  That mechanism is now the factory's main defence over prose, and it works: T-085 six, T-086 one,
  T-087 ten.
- It also refused dead code the plan contradicted itself about: `hyper_bound` (§4, plan.md:156) is
  read nowhere in Appendix B, and §4's promise of a `within_ulp_bound` against `hyper_bound`
  contradicts the fence at plan.md:844. The implementer dropped the constant and shipped the
  strictly stronger equality pins; the evaluator checked every cited plan line and agreed.
- ULP claims were measured, not asserted: stage 0 bit-for-bit (0 differing elements, both cases),
  the `@exp`-vs-`ggml_v_expf` story behind 2/128/8 192 ulps, all inside the 20 480 the golden
  README already records; and the evaluator killed `(x*scale)*gamma → x*(scale*gamma)`, which is
  what makes the "bit for bit" claim a pin rather than a sentence.
- Guard hygiene followed the lessons: chains start with `stream_count == 0` so no length is taken
  modulo 0, refusal inputs trip **two adjacent** guards and expect the earlier error, outputs are
  pre-filled with an unrepresentable NaN, and the fixture shape itself is asserted.
- `plan_prediction` was near-exact (loc +19, asserts +4, tests and `usize_count` exact); the only
  bad one is `density_functions` 103 predicted against 259, an advisory count no gate reads.

## What went wrong

1. **The shipped comment at `hyper.zig:219-220` states the inverse of what its own block prints.**
   "with one mean over all four elements the first row is a thousand times the second", while the
   same fence reports that shared mean answering `0.0011999995` against `1.1313708` for the correct
   grouping — a *thousandth*. Plan-dictated (plan.md:581), shipped verbatim. Why did a pass that
   fixed ten comments miss this one? Because it probed each sentence's *subject* and never compared
   a sentence to the digits already sitting in the same fence. A ratio claim is refuted by dividing
   two numbers the plan itself printed — the cheapest check in the family, and the one with no probe
   behind it. No gate and no mutant reads comment text.
2. **The second comment nit is the correction pass's own sentence.** The plan's §2 cites
   `qwen4exp.cpp:283-292` (a range that includes a blank line), and deviation 4's rewrite shipped
   "the down and the inject projections (`qwen4exp.cpp:284` and :316)" — :284 is empty, the down
   projection is :285. So a deviation that *rewrites* a comment authors a new claim with the same
   failure mode as the plan's. Fourth recurrence of the citation shape (T-059, T-080, T-083); the
   `citations_bad` checker that would have caught it was accepted by the humans three times and is
   still unbuilt, so this is a checker decision, not a fourth paragraph.
3. **One arithmetic order the design states is untestable at every count the suite uses.** The
   evaluator's hand plant — distribute `* inverse` into `total += xn[at] * sigmoid(gate[at]) *
   inverse` — passes 436/436, because every fixture and both golden cases use `stream_count = 4`
   with `inverse = 1/4`, a dyadic scale that distributes exactly. The plan wrote §Tests around the
   model's fixed count, so no §7 item could separate the two orders; a 3-stream case separates
   `16666667` from `16666668`. The summation-order fixture next to it proves the implementer knew
   the shape — the missing thing is a count that is not a power of two.
4. **§Tests and Appendix A owned the same fixtures.** §7's prose disagreed with the fence on the
   operands or pins of 9 of its 12 items (§7.1's `{3,4,3,4}` against the fence's `{3,4,3000,4000}`).
   The implementer declared the fence the source because §7 says "all in Appendix A lines 214-420",
   and the evaluator spent part of the round auditing the pairs. Zero rounds lost here, but a plan
   with two owners of one fact is judged by which one the next implementer happens to trust.
5. The tool's 69 mutants contain no reassociation at all (operators are token-level plus
   statement-delete and guard-swap), so item 3 was only found by hand. That is analyzer work.

## Changes made

- `factory/lessons.md` (Planner): added to the "every comparison needs a test that separates it"
  lesson — *pin an arithmetic order at a count that is not a power of two*, with T-087's
  `stream_count = 4` / `inverse = 1/4` case and the `16666667` vs `16666668` separation. Prevents
  another design-order claim that survives 436 tests because every fixture uses the model's count.
- `factory/lessons.md` (Planner): the dictated-comment lesson's self-refuting family is now **six**
  shapes, the new one a **ratio whose two numbers sit in the same fence** (`// the first row is a
  thousand times the second` beside `0.0011999995` and `1.1313708`), noting the pass that fixed ten
  other comments missed the one it could settle by dividing them. Prevents nit 1.
- `factory/lessons.md` (Planner): the "a number with two owners" clause now covers **a §7 item that
  restates operands its Appendix fence already holds** — §7 names the case, the fence owns the
  operands (T-087: 9 of 12 disagreed). Prevents the round-1 audit and a future wrong pick.
- `factory/lessons.md`: merged or removed fourteen redundant clauses (the duplicated T-050
  stale-paste sentence, the `{max, max}` and `shard_path` argument lists, the `#elif` tail, the
  `grep -nE` example, single-instance parentheticals) so the file stays inside its limit at exactly
  150 lines with the three additions in.
- `factory/agents/retro.md` (Guidance): attribute each nit to the hand that typed the *final*
  tokens — a deviation that rewrites a sentence authors a new claim (T-087's blank-line `:284`) —
  and count recurrences across runs before writing another role paragraph for a shape the humans
  already accepted a checker for.
- `fitness/manifest.json`: **no change.** Nothing tighten-able is left that is not `fixed`
  (`function-length`, `line-length`, `assertion-density`, `explicit-int-sizes` — the last already a
  gate since T-086); the one candidate over an already-measured metric, `mutants_planted >= 1`,
  would fail a legitimate comment-only sweep, so it stays out.

## Proposals

1. **Build `citations_bad` — fourth recurrence.** Accepted in T-079 (proposal 2), T-080 (proposal 3)
   and T-083 (proposal 3: "checks the whole diff, not only the plan's citations"), still unbuilt.
   T-087 adds the datum that settles the scope question: the wrong citation was **not** the plan's,
   it was introduced by the implementer's own comment-correction rewrite (`src/ops/hyper.zig:15`
   `qwen4exp.cpp:284`, a blank line; :285 is `build_lora_mm(w_down, xn)`), and the plan's §2 range
   `:283-292` covers that blank line too. A first version needs nothing but: for every
   `path.ext:NN[-MM]` in the diff and in the plan's appendices, `sed -n 'NNp'` the target and fail
   when it is absent or blank. Advisory per the earlier acceptances; the `file:NNN` shape has now
   produced wrong shipped lines in T-035, T-059, T-080, T-083 and T-087.
2. **A reassociation operator in `fitness/analyzer/src/mutants.zig`.** Move a constant scale between
   the accumulate statement and the store statement of a reduction (and sink/hoist an accumulator's
   init across the loop): `total += xn[at] * g; out = total * inv` → `total += xn[at] * g * inv; out
   = total`. This round the tool planted 69 mutants on the changed `src/`/`tests/` lines and killed
   69, yet that plant survived 436 tests and had to come from the evaluator's hand. No new
   measurement is needed — `mutants_*` are already reported — it is the operator that is missing.
   Note the fixture consequence is in the planner lesson: the operator only bites where a
   non-power-of-two count exists in the suite.
3. **Backlog task: one home for the golden comparison scaffolding.** `worst_ulp_difference` is
   duplicated in `dense_attn_test.zig:288`, `gdn_step_test.zig:252`, `hc_mix_test.zig:268`,
   `mrope_test.zig:647`, `swiglu_test.zig:68`; `within_ulp_bound` in five of those; and
   `hc_mix_test.zig:190` re-defines privately a `f32_values` that `tests/golden/compare.zig:161`
   already exports. The hotspots table shows why this is worth a cycle: five golden test files at
   5 tasks and 687–881 lines each, and `build.zig` moves with them in 9 of 20 tasks. The next
   golden-op task should add a stage-table check to `compare.zig` once, and its diff should be one
   `build.zig` row, the ops file and one table.
