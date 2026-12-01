# Retro — T-100, The MoE FFN for one token (attempt 20261130T185700Z)

## Outcome

Approved in round 4 of 4 after three REVISEs, the first builder-pipeline run to reach a verdict:
1 246 product diff lines, 2 timeouts, `plan_problems: 1`, 11 compactions across the three roles,
5 h 48 m wall (18:57:06Z → 00:44:58Z). Round 1 bought nothing but a gate table — the builder was
killed at its cap with the tree not compiling — and rounds 2 and 3 turned on text: 9 of the 11
feedback items in rounds 2–4 were comment sentences, and one §7 test did not pin what its name
claimed. Gates and mutation ended clean: 84 tool mutants planted, 82 killed, 0 surviving, 2
equivalents claimed.

## What went well

- The evaluator carried the run when the reports were missing. Both round 1 and round 2 ended at a
  cap with no `implementer.md`, so there were no Deviations to audit; the round-2 evaluator audited
  the plan itself and ran 11 hand plants, 10 killed, 1 surviving — and that one survivor *was* the
  real defect (`src/model/ffn.zig`'s §7 test, whose assert sat on `out`, which stays `0x4350_0022`
  under both the reference `expf` and an inline `@exp`). The tool's 84 mutants never touched that
  line: it is inside a `test` body.
- Rounds 3 and 4 came back with measured reports. Round 3 planted the inline-`@exp` variant itself
  and pasted the failing run before it claimed the test was fixed; round 4 grepped its own
  corrections and got one of them right.
- The port itself never wobbled. `route`, `step`, `Buffers` and the `ffn` report line were
  byte-for-byte stable from round 2 on; every round after that was about claims, not behaviour.

## What went wrong

- **Round 1 was a whole round of nothing, and it was foreseeable.** The builder ran 7 209 s, wrote
  `plan.md` 47 minutes in, ran `zig build test` 13 times and died 2 compile errors short of a green
  build (`fmt_ok`, `assert_density` 1.98 and `fn_lines_max` 86 > 70 failed with it). The contract's
  split rule — over ~300 changed lines of product code, ask first — was true and unmeasured:
  `src/model/ffn.zig` alone holds 433 lines before its first `test`, on top of a 1 689-line CLI
  file. Nothing in the builder's guidance turns that rule into a number it can compute at the start,
  so nothing asked. The three biggest M3 tasks look the same from `metrics.jsonl`: T-099 3 rounds /
  1 timeout / 1 795 lines, T-101 3 / 2 / 1 907, T-100 4 / 2 / 1 246, each 8–11 compactions; every
  task under 700 diff lines in that window went through in 1–2 rounds.
- **One `not run` in the prediction fence deleted the run's plan-honesty check.** The plan's
  ```fitness-prediction``` block was the words `not run`, so `plan_problems: 1` and
  `plan_prediction`, `plan_actual` and `plan_prediction_off` are all null in the metrics line. The
  §8 rows may say `not run`; the fence is pasted JSON from a run, and the builder appears to have
  carried the §8 habit into it.
- **A why-comment compresses a checked sentence into a false one, and the factory re-trusts it.**
  Round 3's fix to item 4 wrote `the capture holds nothing from after a block` at
  `src/cli/forward.zig:488`: the capture holds one residual per block boundary — 48 of them,
  `l_last-N.bin`, `fitness/holistic/m3/README.md:37` — and the `Walk` doc comment 30 lines above
  says "the capture's residual after that block". That cost round 4.
- **The same failure in a figure: decimal arithmetic standing in for a cast, certified twice.**
  `src/model/ffn.zig:589-590` says the f64 sum `1073741902` "narrows to `0x4E80_0080`". It narrows
  to `0x4E80_0001` — re-measured in this retro:
  `@bitCast(@as(f32, @floatCast(@as(f64, 1073741902.0))))` prints `4E800001`; `0x…0080` is a
  mantissa *field* of `0x80`, i.e. 2^30 + 16384. The clause went in with round 1's code, round 2's
  Notes repeated it, round 3's Notes called it "round 2's numbers were right", round 4's Deviation 4
  restated it, and only round 4 ran the cast. It is the one false line the merged tree holds, and
  `nits_followup` will queue it as a whole task.
- **A §7 name dictated a claim the test could not carry.** The plan named the test
  `the shared gate's exponential is the reference's expf, not the compiler's` — a claim about which
  exponential answers — and the builder asserted the answer instead of the value that differs. A
  test named for an implementation choice needs a fixture whose bits differ between the choices;
  without it the name is a promise nothing enforces.
- **The 2.0 assertion floor and the comment fixes pull in each other's direction.** The floor sat at
  2.0 against a base of 2.0026, and round 4's own Notes says the new fixture assert "exists partly
  because `assert_density` sits at 2.014 against a 2.0 gate". The *self-comparison* variant of that
  assert was a round-3 REVISE item. This is T-101's open proposal 4, with a second data point.

## Changes made

- `factory/agents/builder.md`
  - The fitness-prediction fence is pasted JSON from a `fitness/run.sh` run and never says `not run`;
    §8's rows may. Prevents: `plan_problems: 1` plus a metrics line with no plan-vs-actual
    comparison.
  - Size is measured before the first edit — non-test lines of each new file
    (`awk '/^test /{exit}{n++} END{print n}'`) plus the non-test hunks of each file changed — and
    past the contract's size the split goes in `NEEDS_GUIDANCE` up front, with `plan.md` on disk
    inside a third of the clock. Prevents: round 1 as it happened (433 non-test lines in one new
    file, plan at minute 47, killed 2 compile errors from green).
  - A test whose name sets one implementation against another must assert the value that *differs*.
    Prevents: round 2's surviving hand plant and the round it cost.
  - A why-comment about an input or an artifact copies the sentence that checked it (the human's
    answer, §2, the feedback) and greps the file for the sentence that already states it. Prevents:
    round 3's `holds nothing from after a block` and round 4.
  - A float's narrowed bits are the cast run, never decimal arithmetic. Prevents: the `0x4E80_0080`
    clause at its source.
- `factory/agents/evaluator.md` — a figure in your own `## What I measured` / `## Notes` is read by
  the next round as already measured (T-100: two evaluators repeated `0x4E80_0080`, one calling it
  "right"), so run the cast, the grep, the `wc`. Prevents: an evaluator's derived number reaching
  the merged tree.
- `factory/lessons.md` — merged two clauses rather than adding rules: the Comments bullet now counts
  a *paraphrase of an already-checked sentence* as a rewritten comment (T-100), and the Facts bullet
  names the float cast as the measurement (T-100's `0x4E80_0080` vs `0x4E80_0001`). Trimmed six
  stale or padded clauses to fit the word limit (1 789 words).
- `fitness/manifest.json` — **no change.** Nothing that failed here is a metric margin: the round-1
  failures were a tree that did not compile, and `comment_ratio` (0.305 against 0.315) and
  `assert_density` (2.014 against a fixed 2.0) were never the problem. Tightening the comment cap
  would delete true doc comments, which is T-114's failure, not this run's.
- `factory/agents/implementer.md` — **no change**, deliberately: it is at 3 960 of 4 000 words, and
  both false lines were authored by the builder and the evaluator. Rounds 3 and 4 reported measured
  work, with citations the evaluator confirmed.

## Proposals

1. **An advisory listing over absolute claims in the comment lines a diff adds.** The analyzer
   already walks comments (`comment_ratio`, `history_refs`, `citations_bad`, `doc_lines_deleted`),
   so add a *track-only* row: for every comment line the diff adds, print the enclosing sentence
   when it matches a negative-existential or universal shape —
   `nothing|no .{0,40}(holds|from|after|between)|never|every|only|all` — and let the evaluator rule
   each one. Not a gate. Price: 9 of T-100's 11 feedback items in rounds 2–4 were comment sentences,
   and two of them were this shape; T-114's five REVISE items across three rounds were one sentence
   each, two of them claims that a read window did not reach; T-115's three false lines were reworded
   base text. Four runs, and the lessons bullet for it is already written — the humans have accepted
   checkers for less.
2. **Decide T-101 proposals 5 and 6; T-100 is the evidence they asked for.**
   - *Proposal 6 (M3 task size against the caps).* T-100 is the first builder run to hit both: the
     builder killed at 7 200 s with the tree not compiling, the round-2 implementer killed at 4 800 s
     with the gates already green and no report — 3 h 24 m of the 5 h 48 m gone, 11 compactions.
     Either raise `TIMEOUT_BUILDER_S`/`TIMEOUT_IMPLEMENTER_S` for M3 mixer tasks, or split them at
     the fixture/CLI boundary so one round holds one new file plus its wiring. Note that the
     pipeline has no planner gate: the *builder* is the one who must ask, which is why the size
     measurement is now in its prompt — but the threshold itself is a human decision.
   - *Proposal 5 (one synthetic model-image builder).* `src/cli/forward.zig` is the top churn row of
     `factory/hotspots.sh report . 20` — 3 tasks, 2 188 lines changed — and T-100 added a sixth
     `Image_row` builder to it (`image_ffn_rows`, +8 rows per layer) next to `image_model_rows`,
     `image_mix_rows`, `image_attention_rows` and `image_delta_rows`. It is also the coupled pair in
     that report (`forward.zig` + `src/model.zig`, 3 tasks).
3. **T-101 proposal 4 (the `assert_density` floor), second data point.** The floor is 2.0 and the
   base sits at 2.0026, so any task that adds functions of five lines must add asserts to stay green.
   In T-100 that pressure produced the fixture compare at `src/cli/forward.zig` (round 4's Notes: it
   "exists partly because `assert_density` sits at 2.014 against a 2.0 gate"), and the
   constant-against-constant variant of the same assert was a round-3 REVISE item — one round of
   assert churn bought by a threshold, not by a defect. Decide whether the floor should rise with the
   tree instead of sitting at a fixed 2.0, or count only killable asserts.
