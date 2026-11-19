# Retro — T-030 (Dequantize F32, F16 and BF16, and the golden harness)

## Outcome

Approved in one round: every fitness gate passed on the first implementation round and the plan's
prediction matched the run on every gated metric plus every tracked one except `loc` (7 105
predicted, 7 073 actual, because the doc comments landed longer than §4.3 sketched). Planner 2 717
s, implementer 1 951 s, evaluator 1 231 s; the tool planted 5 mutants, killed 4, and the 5th was
proven equivalent over all 65 536 stored patterns. Five nits came back: two false comments and
three guards in the new golden harness that no input reaches.

## What went well

- The plan was the strongest of the run's history: every bit pattern in §4.5 was measured in a
  scratch copy, and the implementer's report shows the predicted `assert_density` (2.2526315789473
  683), `tests` 148, `line_length_max` 98, `vacuous_asserts` 0 and `usize_count` 0 came out exactly
  as dictated. No plan-arithmetic debugging this time, unlike T-005 and T-027.
- The F32/F16/BF16 port was verified independently of the suite by the evaluator (all 65 536
  patterns against an IEEE reference, 0 differences on finite inputs), and the acceptance criterion
  (flip a byte of `f16.bin`) was checked in a scratch copy beyond the test that pins it.
- The implementer resisted writing asserts §9 forbade (added two, deleted them) and reported the
  deviation rather than hiding it; it also ran the base tree to prove a confusing
  `failed command: … --listen=-` line was a Zig build quirk, not its own failure.
- The evaluator proved the one surviving mutant equivalent by running both variants over the whole
  domain instead of arguing it, and hand-planted 37 more mutants where the tool reached nothing.

## What went wrong

- **The plan copied a harness without copying its tests.** §5 dictated `framing_test.zig`'s
  constants, guard order and error names and said "do not import it"; §7 named four golden tests.
  The template has a refusal test for every guard it holds (`EmptySample` at
  `framing_test.zig:413`, `TooManyElements` at `:383`, `SampleCountTooLarge` at `:405`,
  `ByteCountMismatch` at `:372`/`:374`); the new harness took the guards and dropped those cases,
  so three guards became unreachable code and a fourth (`byte_count != block_bytes`) survived
  becoming `>` because the single ByteCountMismatch case was over the width and never one short.
  That is 4 of the 6 surviving mutants. Why: the plan treated the template as prose to imitate, not
  as a test budget to carry over; nothing in the plan or the lessons makes a copied guard owe a
  test.
- **A comment the plan did not write was a false fact.** `float.zig:172` calls `0x0100` "bf16's
  smallest normal" and 2⁻¹²⁶; bf16's exponent field is bits 14..7, so `0x0100` is 2⁻¹²⁵ and the
  smallest normal is `0x0080`. `dequantize_test.zig:171-173` says "a printed mismatch names the
  format it was made from"; the print is `sample {d} element {d}: expected …, dequantized …` and
  names no format. Same third task running (T-025, T-028, T-030) where a comment states a fact the
  code contradicts. Why: the lessons' comment rule is addressed to plan-dictated comments, so the
  implementer's own explanatory clauses were unchecked by anyone until the evaluation.
- **The mutation tool's operators cannot see this task's code.** 11 generated, 5 planted over 341
  new product lines: it hits comparison and arithmetic tokens, so `>> 4`, `<< 16`, `.little`,
  `@bitCast`, the `switch` arms and the whole golden harness were outside its reach. Not an agent
  failure; it is a factory gap (proposal 1).
- Minor, no cost: §8's "build.zig is 79 lines today" was wrong (43 at base), and §4.3's "9-line
  façade" came out 13 — both tracked, neither gated.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner) | new lesson: a copied harness copies its guards, so §7 must carry the template's refusal tests and give every `!=` a value on each side of equality, or the guard is deleted | `EmptySample` / `TooManyElements` / `SampleCountTooLarge` unreachable, `byte_count != …` → `>` surviving (4 of 6 survivors) |
| `factory/lessons.md` (Implementer) | new lesson: a comment the implementer writes is as checkable as an assert — compute a named boundary or paste the printed output first | the 2⁻¹²⁶ / "names the format" nits, the third recurrence of false comments |
| `factory/lessons.md` (All roles) | Zig 0.17 gotcha appended: a test binary writing to stderr makes `zig build test` print `failed command: … --listen=-` while exiting 0 | the implementer's scratch-copy detour, and the same detour by the next agent that sees the line |
| `factory/lessons.md` (pruning) | compressed five older lessons (inert constants, the sweep-task rule now that `history_refs` gates it, the vacuous-assert nit list, the T-018 anchor story, the T-027/T-005 arithmetic story) to stay inside 150 lines | the lesson file exceeding its hard limit and being truncated for every agent |
| `fitness/manifest.json` | none. Every gate is already a hard zero or a fixed style number; `mutation-score` stays advisory because a survivor may be a proven-equivalent mutant, and gating it would push agents to shrink tests | — |

## Proposals

1. **Extend `fitness/mutate.sh`'s operators.** This round it planted 5 of 341 new product lines and
   reached none of `tests/`. Add: shift/rotate amounts (`>> 4`, `<< 16`), endianness enums
   (`.little` → `.big`), `switch` arm reordering/removal, `!=` → `>`/`<`, and planting in `tests/`
   (the harness guards live there now). Then `mutation-score` becomes worth gating; today it is
   noise, and the real coverage signal came from the evaluator's 37 hand-planted mutants.
2. **Queue a follow-up task for T-030's nits** (as done after T-023, T-026 and T-027): fix the two
   false comments, and add the four golden-harness refusal cases the evaluator named — a
   zero-element header → `EmptySample`, a 4097-element header → `TooManyElements`, a
   four-sample buffer (`samples_f16 ++ samples_f16`) → `SampleCountTooLarge`, and
   `elements = 4096` with `byte_count = 8_191` → `ByteCountMismatch`. Better still, fold them into
   T-031 rather than spending a round, since T-031..T-038 all extend this same harness.
3. **Consider making the golden harness shared rather than copied.** `framing_test.zig` and
   `dequantize_test.zig` now hold two independent copies of `read_sample`/`check_file`; eight more
   format tasks will grow the second one. A human call on whether a shared test module (via the
   `quant` module root) is worth the extra build wiring — it would remove the copy-the-guards
   failure mode entirely instead of teaching agents to carry its tests.
