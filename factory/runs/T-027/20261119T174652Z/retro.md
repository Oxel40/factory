# Retro — T-027 (approved, 1 round)

## Outcome

The generator, the 13 checked-in goldens and the framing test landed in one round: every fitness
gate passed on the first fitness run, the plan's `fitness-prediction` was near-exact (`tests` 131
exact, `assert_density` 2.4419 predicted / 2.4302 measured, `loc` 6238 predicted / 6406 measured),
and the evaluator's verdict was APPROVE with five nits. 86 minutes of agent time
(planner 1351 s, implementer 2341 s, evaluator 1470 s); no path violations, stalls or timeouts.
The friction that remains is inside the documents, not the code: the plan dictated wrong literals,
and the evaluation cited plan text that does not exist.

## What went well

- The plan measured before writing: its tensor table (first/largest tensor per format, element
  counts, shard 2 for `per_layer_token_embd.weight`) and its 13 `byte_count` literals came from a
  ggml scan run in the session, and the generator reproduced that table exactly — the implementer
  needed no decisions about sample choice.
- The implementer *refused* four plan-dictated restatement asserts (deviation 4, against the plan's
  explicit "keep both") and justified each with the style rule. That is the no-vacuous-asserts
  lesson working at the point of writing rather than at review.
- Reproducibility was proved twice, independently: the implementer's `sha256sum` before/after a
  second `run.sh`, and the evaluator re-running `run.sh` + `dequant.c` from a scratch directory to
  `cmp` every file. The evaluator also re-derived the values without ggml (a Python transcription of
  `dequantize_row_q4_K`, `q8_0 = d·int8`, bf16 `bits << 16`), which is the strongest evidence in the
  run that the goldens measure something.
- The evaluator did not swallow the empty Mutation section: it reported "0 of 0 mutants killed" as
  vacuous and hand-planted 17 Zig + 12 data mutants with a verdict per survivor. Nit 1 (an unfireable
  assert) came out of that deletion test, not out of a reading.

## What went wrong

1. **The plan derived literals in its head, for the third task running.** §7's 13 golden file sizes:
   2 wrong (f32 65 600 for the real 65 568; iq4_xs 37 184 for 37 152 — each exactly 32 bytes over,
   i.e. one header's arithmetic), and a pinned total that matched neither the real 538 260 nor the
   sum of its own list (538 324). §7 test 3's bf16 f32 hex contradicted its own prose: it wrote
   2⁻¹³³ but `0x0040_0000` is 2⁻¹²⁷; the true value is `0x0001_0000`. Same root cause as T-005 and
   T-025: the plan treats a derived number as a recollection instead of the *output of a command it
   ran*. Cost was one implementer re-derivation and one evaluator re-verification, not a round —
   because the fixtures were checked against bytes that had to line up.
2. **The evaluation's plan citations are invented.** It "verified" the plan's errors with
   `file_bytes_max = 600_000`, "§4.3's literals are wrong for 10 of 13 formats", "q4_k is 18 704,
   not 18 688", and bf16 patterns `0x41BD8000`/`0x3F8B8000` attributed to §4.4: none of those strings
   is in the plan (its sizes are in §7, its §4.3 is `run.sh`, its §4.4 holds only stored f16/bf16
   bits), and the count is wrong — 11 of 13 sizes were right. The verdict is sound and the two real
   defects came through, but the run journal, the next planner and this retro all read those numbers
   as measured fact. Root cause: the report was written from context, and nothing in the evaluator's
   contract makes a quote re-checkable.
3. **The mutation tool is blind to this task's logic.** `fitness/mutate.sh` plants only in
   `src/*.zig`; T-027 changed no `src/` line, so it planted 0 mutants and `fitness.md` printed "No
   mutant survived." — a green Mutation section meaning nothing (T-025 recorded 0 planted too). The
   382 lines of guards that the task added live in `tests/golden/framing_test.zig`, which
   `zig build test` compiles and the mutator never opens. The evaluator compensated by hand; the
   mechanism is missing, and `metrics.jsonl` cannot tell a vacuous 0/0 from a clean sweep.
4. **One unfireable assert shipped** (nit 1: `assert(count * header_bytes <= all.len)` — true by the
   loop's own invariant). It is the shape `vacuous.zig` cannot see, and the third instance of a role
   writing a fact that cannot fail (T-010's `assert(path.len > 0)`, T-025's comment clause): the
   existing "name the edit that would make it fire" test did not classify a loop-invariant restatement.
   Nit 5 is the same class in a test: `expectEqual(538_260, total)` over the thirteen sizes the same
   loop already pinned — a restatement the plan dictated.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner, "never write a number from mental arithmetic") | Every dictated literal is *output*: one command prints the whole table and the plan pastes it, and a total is the sum that command printed; T-027's instance (2 of 13 sizes, a total matching nothing, bf16 hex vs. its own prose); a total over literals the same test pins is a restatement. Dropped the least general example (T-005's undeclared-slot infos) to stay at 150 lines. | A wrong derived literal reaching the implementer and the pinned fixtures. |
| `factory/lessons.md` (All roles, "an assert must pin something independent") | Added the shape: a fact the enclosing loop already guarantees (`assert(count * header_bytes <= all.len)` after a walk that only counted whole headers — deleting it changed no test). | Nit 1 recurring as an APPROVE with an unfireable assert the gate cannot see. |
| `factory/agents/evaluator.md` (Guidance) | Quote `plan.md` by re-grepping it: re-check the section id and the literal before citing either; T-027's unquotable "verified by me" and its wrong count. | A run journal whose evidence is invented, misleading the retro and the next planner. |

Nothing else: pruning only, no new lessons beyond those two — the file is at its 150-line limit, so
five dated example clauses were cut to pay for them.

`fitness/manifest.json`: **no change.** Every gate with slack is `fixed` (function-length 40/70,
line-length 98/100, assertion-density 2.0), the zero-threshold gates are already at zero, and the two
candidates fail the ratchet test: `no-history-comments` is at 7 (the note's `<= 0` needs a cleanup
task first) and `real-model-inspect` has been recorded in `fitness/history.jsonl` only since T-027,
so its own "held for a few tasks" condition is unmet — and it is `null` on a host without the model,
so a gate there would fail every round off this machine.

## Proposals

1. **Extend `fitness/mutate.sh` beyond `src/`, or make its emptiness visible.** Plant mutants in any
   Zig file a `zig build test` step compiles (T-027's guards live in `tests/golden/framing_test.zig`),
   or at least print `not applicable: no src/ Zig line changed` instead of "No mutant survived." and
   record `mutants_planted` in `factory/metrics.jsonl` so a vacuous 0/0 is distinguishable. The
   evaluator's hand-planted 17+12 is the workaround, not the mechanism.
2. **A fitness function for golden reproducibility** (`goldens-reproduce`: run
   `tests/golden/gen/run.sh`, require `git diff --exit-code tests/golden/quant`). M1's dequantizers
   are only as trustworthy as these bytes, and today only a human-prompted evaluator re-runs the
   generator. Needs a new measurement (the analyzer does not measure it) and it reads the real model
   and compiles ggml (~2 min), so it is a human decision.
3. **Backlog: guard the goldens' contents, not just their framing** (evaluator nit 2). Flipping any
   block byte or value byte of a model sample, or swapping a file's two samples, passes the whole
   suite — 5 data survivors. Cheapest independent check: in `f32.bin` the value bytes must equal the
   block bytes. Do this before M1 compares dequantizers against the goldens. Two smaller ones can
   ride along: `dequant.c:109,142` abort instead of taking the message-and-nonzero-exit path
   (`gguf.cpp` accepts a zero-element tensor), and `model_ggml_call` (dequant.c:176) words its
   README text "F32" for any type whose `to_float` is NULL.
4. **After two or three more merged tasks with the model present, promote `real-model-inspect` from
   advisory to a gate** — the manifest note already says to; it has one recorded sample so far.
