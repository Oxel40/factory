# Retro T-105 — the output head: logits for the first token

## Outcome

Approved on round 3 of 3, `pipeline: builder`, 1 506 product lines over 9 files, 16 151 s
(planner 0, builder 4 415, implementer 7 173, evaluator 4 563). Every fitness gate was green in all
three rounds (`fitness_fail_rounds: 0`, `path_violations: 0`, no stall or timeout): both REVISEs came
from the evaluation, one for an unmeasured acceptance half and one invented tolerance, one for a test
fixture pinned through a product constant. A comparable one-round run cost 7-8 000 s (T-103 7 113,
T-138 8 080), so the two extra rounds were most of the cost.

## What went well

- The build itself never wobbled: `first_round_fitness_pass: true` in all three rounds, 808 tests,
  `assert_density` 2.0017, no gate ever failed, and round 3 changed two lines and nothing else.
- Round 2 turned "cold is not measurable here" into a real measurement: `posix_fadvise(...
  POSIX_FADV_DONTNEED)` per shard plus a `VmHWM` poller, after round 1 had stopped at
  `/proc/sys/vm/drop_caches` needing root. The evaluator called it a bounded cold, not a cold cache.
- Round 3's fix is the item, no wider: `src/cli/forward_test.zig:3037` and `:3045` now write the
  logits fixture under the literal `"result_output.bin"`. The evaluator's two plants prove both
  directions — renaming the product constant kills 4 tests, reverting the two lines survives
  `634/634`.
- Round 1 asked instead of inventing on the one criterion the humans own (round-1 Notes), and
  round 2 removed the invented numbers rather than defending them.

## What went wrong

1. **Round 1 measured only warm.** Root cause: an environmental blocker was treated as the end of the
   measurement, and the plan's §6 named no method for it. The knob that was blocked
   (`drop_caches`) was not the only knob.
2. **Round 1 asserted a tolerance no document holds** — "the task's 0.01 relative and 0.1 nats".
   `task.md` says the tolerance is fixed by a human when T-105 is planned, and
   `fitness/holistic/m3/README.md:117` still reads "The logits' tolerance (T-105) is set when T-105 is
   planned"; `grep -n tolerance plan.md` finds no number. The plan promised a value and proposed none,
   and the report filled the hole. Why the plan could not deliver: setting it is a `fitness/` edit and
   `fitness/` is outside every role's writable paths, so no round of this task can close that
   acceptance clause. That is the real cause, and it is still open after the merge — the record now
   carries `top1 220 == reference_top1 220`, `max_abs 7.699`, `rel_l2 0.646`, `kl 0.992` with no bound.
3. **The logits fixture was pinned through the product.** The fixture wrote its stage file under
   `model_reference.logits_name`, so the constant and the test shared one value; `mutants.zig` plants
   nothing inside a string literal, and `fitness/run.sh:159-165` derives the four M3 metrics from
   `layer`, `ffn` and exit status only, so a missing logits read changes no gate row. One round.
4. **The resumed branch carried unmeasured claims.** This attempt started from
   `factory/T-105-20261214T054930Z`'s product diff. Rounds 1-2 fixed two inherited claims (the
   `index.tsv` row for the logits name, the `models/qwen4exp.cpp:N` citations); the plan's §6 sweep
   listed the claims its author remembered instead of defining the class, so two more reached an
   approved merge as round-3 nits: `src/model/output_head.zig:378` ("2 and 3: the logits are 4, 8, 11"
   over an assert pinning `{5, 10, 11}`) and `:58` ("32 000 for the real model" where `parts_of` sums
   44 160). Neither string appears in `plan.md` or any report. This is the T-137 shape a second time.
5. **A gate row that cannot fail.** All three rounds printed `no-surviving-mutants 0` while the pass
   ran "Only the first 69 / 69 / 67 of 121" — 56 planted after 11 non-compiling — and named 113 lines
   in `/// Test helper` bodies as never mutated. All three evaluations spent a Notes paragraph
   caveating it; the manifest has no row that distinguishes a truncated pass from a complete one
   (`mutants_generated` is `track`).

## Changes made

- `factory/lessons.md`, Facts: "test a `not run` before writing one: a blocked knob is not a blocked
  measurement (T-105 cold pass: `/proc/sys/vm/drop_caches` is root-only,
  `posix_fadvise(DONTNEED)` is not)". Prevents round 1's miss.
- `factory/lessons.md`, Facts: "A bound quoted from a document is in that document, or it does not
  exist (T-105 invented 'the task's 0.01 relative and 0.1 nats', in no file)". Prevents the invented
  tolerance.
- `factory/lessons.md`, Facts: "a fix handed over by another role" widened to "anything handed over
  ... a stopped attempt's product diff" (T-139, T-105). Prevents an inherited false line being
  re-credited as measured.
- `factory/lessons.md`, Planner: the class-sweep lesson now names both sources — the gate's grep over
  the whole tree *and* "every number, name and citation in a stopped attempt's hunks" (T-096, T-105).
  Prevents the two nits that survived to the merge.
- `factory/agents/retro.md` Guidance: two new bullets — `pipeline: builder` in `metrics.jsonl` is the
  default, so round 1's builder wrote `plan.md`, every `planner_*` metric is 0, and a plan defect there
  is an edit to `builder.md`, never `planner.md`; and a `no-surviving-mutants` row printed under
  `Only the first 69 of 121 ran` is a budget, not a result. Trimmed the appendix-audit and T-083
  paragraphs to fit: 3 884 of 4 000 words.
- `fitness/manifest.json`: unchanged. Nothing this run argues for a tightening it meets with margin —
  `function-length` sits at 69 of the 70 ceiling in `print_tokens_model`, and the two real gaps need
  new measurements, not new thresholds.
- `factory/agents/builder.md`: unchanged, on purpose. Its Guidance already orders a claim sweep of an
  inherited diff, `factory/lessons.md` is appended to every role's prompt, and the file is at 3 998 of
  4 000 words — a longer edit there was reverted by the word cap during this retro, so the shared
  lesson is the carrier.

## Proposals

1. **Humans: set the M3 logits tolerance, or delete the clause.** `fitness/holistic/m3/README.md:117`
   still says "The logits' tolerance (T-105) is set when T-105 is planned"; `fitness/` is outside
   every role's paths, so no round can set it, and T-105 merged approved with that acceptance clause
   unbounded. Either write a number for `kl` and/or `max_abs` there, or drop the sentence and the
   matching `task.md` clause. Measured at the merge, for reference: `top1 220`, `reference_top1 220`,
   `max_abs 7.699`, `rel_l2 0.646`, `kl 0.992` (`round-2/implementer.md`, quoted again by the round-3
   evaluator). This is the root cause of round 1's second item.
2. **`fitness/run.sh`: stop reporting a truncated mutation pass as a pass.** It ran 69 / 69 / 67 of
   121 mutants in T-105's three rounds and printed `no-surviving-mutants 0` each time; the footer
   prints the shortfall, three evaluations caveated it, and the same gap cost T-104 a round (its
   builder's pass ran 48 of 141). Either loop `MUTANTS_OFFSET` inside `run.sh` until the pass reaches
   `mutants_generated`, or make the row fail when `mutants_planted < mutants_generated -
   mutants_invalid`.
3. **Analyzer: mutate the value of a product string constant.** `mutants.zig` plants nothing inside a
   string literal, so `pub const logits_name = "result_output.bin"` in a product file, consumed by the
   test fixture that writes the same name, is invisible: that was round 2's whole REVISE item. A
   mutant renaming the value of a `pub const []const u8` in a product file has a working signal today
   — the evaluator's hand plant of exactly that rename killed 4 tests once the fixture used a literal,
   and survives while it shares the constant.
4. **Backlog: split `src/cli/forward.zig`'s run-mode walk.** `./factory/hotspots.sh report . 12` puts
   `forward.zig` first for churn (5 of 12 tasks, 1 536 lines changed) and `src/model/reference.zig` in
   the refactor quadrant (complexity 130, max 17, 866 lines); `forward.zig`+`reference.zig`,
   `forward_test.zig`+`reference.zig` and `forward.zig`+`equivalent_mutants.jsonl` each move together
   in 3 of 12 tasks, and this task's three findings sat in that trio. `print_tokens_model` is at 69
   lines against the `function-length` 70 ceiling — round 1's evaluator called it the round's highest
   metric and round 3's said the next edit to it needs a helper extraction. Screen before queueing:
   the per-file rule at `fitness/analyzer/src/main.zig:920` fails any file with `allocation_sites > 0`
   and `alloc_failure_tests == 0`, so the new file must carry its own
   `std.testing.checkAllAllocationFailures` test (`grep -c checkAllAllocationFailures
   src/cli/forward.zig` → 2 today), or the split fails `allocation-failure-tests` in round 1.
