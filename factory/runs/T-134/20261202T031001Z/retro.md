# Retro T-134 — Golden data for ggml's matvec in every format the model uses

Attempt `20261202T031001Z`, approved after 3 rounds. Builder pipeline (no planner), base `fa75bed04b27`.

## Outcome

The change is real and complete: 13 matvec cases (one per format the model's tensors use), each with
a `vec_dot_type_id` header field and the `vec_dot` section `from_float` writes, the regenerated
`tests/golden/ops/` set, and the Zig reader/tests re-pinned; 18 files, all under `tests/golden`,
945 product-diff lines, 25 of 25 mutants killed, every gate green from round 2 on. Round 1 spent its
whole budget on the generator side and left 11 test steps not compiling (`test_ok` 0), so it was
judged on the fitness table alone; round 2 was REVISE on six evaluator items, five of them text —
the README sentence the deviation made false, 10 of 13 generated accuracy rows unpinned, five
fixture comments each naming the next case's format, a comment naming the wrong constant, and one
equality claim with no pin — and round 3 fixed all six and was approved with `## Nits: None`.

## What went well

- Round 1's report said INCOMPLETE in its first sentence, named exactly what was not done, and told
  round 2 to read the README figures rather than retype them. Nothing was hidden.
- The implementer's round-1 deviation was the better design and it was argued in code: freezing
  `first_framing_case_count` at 7 and giving each case row its own `vector_stream` kept seven `.bin`
  files and their test modules byte-identical. The plan's own design would have rewritten them.
- Round 3 is the evaluation shape to want: the evaluator re-derived the splitmix64 streams in Python
  to check that the README's `7 / 8 / 13` describe the committed bytes and not merely what the
  `printf` prints, walked the framing to prove no other section could satisfy the new 13-equal pin
  by accident (`vec_dot` equal for 7 of 13, output for 1), and ran five plants with their exits. It
  declined three nits with reasons rather than filing them.
- `golden_regen_ok` did the acceptance clause "reproduces every file byte for byte" in every round,
  and the round-3 evaluator re-ran `run.sh --out` itself in a copy.

## What went wrong

- **The plan stated the blast radius and priced it at nothing.** §2 wrote "all ten `.bin` files and
  the stream numbers the README prints change"; §3 listed 7 test files, and the seed constant it
  raised also rewrites the seven other `tests/golden/ops/` files and re-pins six more test modules —
  a number only the implementer measured, after the round had been spent. Nothing in the plan's
  making forces a grep of the files that *pin* the bytes a regeneration moves.
- **The plan scheduled a red tree for a whole session.** §6 step 1's check literally reads "`zig
  build test` still fails only where the Zig side reads 16-byte headers", with the reader at step 5.
  The framing change and the Zig reader are one atomic change to one layout; splitting them across
  five steps means any budget overrun buys a failing `test_ok` and nothing else. That is why the
  round-1 failure and the round-2 REVISE are different events costing the same currency.
- **A deviation changed a rule and left the rule's sentence in the product.** The generated
  `tests/golden/ops/README.md` is the deliverable here, and its seed paragraph is heredoc'd by
  `ops_common.h`; operand b moved to a per-row `vector_stream` and the document went on printing
  `rng_seed + case_index + case_count`, false for 11 of 15 first-framing rows. The role that made
  the change did not treat the printed sentence as part of it. (Round 3's fix — the three stream
  numbers as macros passed to the same `printf` the tables use — is what keeps them from drifting
  again, and the evaluator's plant proved the needles fire.)
- **The generated document's numbers have no gate, and this is the third run in the same shape.**
  Plan §7 dictated 13 accuracy needles; 3 shipped; the evaluator deleted the other ten row texts and
  `zig build test` stayed green at 827/827. `golden_regen_ok` compares bytes to bytes, the mutation
  tool plants no C and nothing inside a `test` body or a string literal, so nothing else sees a
  README figure at all: T-065 (a `%u` printing 128 where the header held 512), T-064 (four
  value-bearing needles dropped from a rewritten test file), T-134 (ten rows unpinned). Three
  occurrences of one shape is a checker question, not a fourth paragraph.
- **`plan_problems: 1` was a false positive, and the answer to it made the prediction stale.** The
  document check scans the three lines above the `fitness-prediction` fence for the words "not
  measured"; §8's style row says "the C generator is not measured" — a true fact about the analyzer,
  two lines up. The builder answered the nudge by pasting the base run's JSON, which is why
  `plan_prediction` equals the base on every key and `plan_prediction_off: 7` (files 77 against 77
  but `loc` 34 498 against 34 930, `tests` 672 against 675, `asserts` 934 against 944). The metric
  line therefore reports a plan-honesty failure that the checker itself induced.
- Two residuals stayed in the tree by design and have no carrier: `first_framing_case_count` is 7
  while the first framing holds `first_framing_row_count` = 15 rows (a stale name the sibling
  constant makes visible), and the widened `case_index < 15` guard lets `case_index == 14` collide
  with `rope_stream_base` (`rng_seed + 14`), caught only by the pinned checksums, not by a refusal.
  The evaluator weighed both and filed neither; T-135..T-138 all edit these same files.

## Changes made

- `fitness/manifest.json`, `no-guarded-asserts`: advisory → gate at `<= 0`, description rewritten to
  "A gate since T-134: T-140 removed the 4 the tree held". Prevents: an assert that is the token
  complement of the guard two lines above it coming back as the cheapest way to hold
  `assert_density` at its fixed 2.0 floor. The manifest's own text pre-authorized the flip once
  T-140 merged, `guarded_asserts` measures 0 in all three rounds of this run, and a retro has made
  this flip before (`no-history-comments` after T-026). The matcher-narrowness caveat T-140's retro
  raised stands; it is proposal 4.
- `factory/agents/builder.md`, new `### Golden data` section. (a) Price the re-pin: grep every file
  that pins a byte length, checksum or stream number of what you regenerate
  (`grep -rln 'matvec\.bin' tests/golden/`) and give each a §3 row. (b) Prefer the design that
  leaves unrelated goldens byte-identical, and put it in the plan rather than in a round-1
  deviation. (c) Plan no window where the tree does not build: the case-header change and the Zig
  reader that parses it are one step. (d) §7 names a needle per printed row of a generated README,
  and §6 carries the `grep -c` that counts them. Prevents: round 1 (a spent round, red tree) and
  round 2's items 1, 2 and 5.
- `factory/agents/builder.md`, the `fitness-prediction` bullet: a fence still equal to the last row
  of `fitness/history.jsonl` was never re-pasted (T-134: `plan_prediction_off: 7`), and the hedge
  check reads the three lines above the fence, so a §8 row saying something "is not measured" trips
  it — write `not run` in those rows. Prevents: an unchecked prediction and a nudge spent on a true
  sentence.
- `factory/agents/implementer.md`, the T-032 "refused to supported" bullet, generalized to any
  **rule** change (switch arm, table entry, seed stream, count): the prose that states the old rule
  goes false wherever it sits, *including the document your generator prints* — grep the rule's
  words, re-read every comment and heredoc sentence, regenerate, needle the new sentence. T-134's
  false README paragraph named as the example. Prevents: round 2's item 1, the one blocker.
- `factory/lessons.md`: unchanged, at 1794/1800 words; every fix here is role-specific and the
  general shape ("a comment is a claim; prose goes false when the rule changes") is already there.

## Proposals

1. **Fix the `not measured` hedge scan in `prediction_problems` (`factory/iterate.sh:370-375`) to
   ignore §8 table rows**, e.g. skip any line starting with `|`, and keep the inside-the-fence half
   of the scan. T-134's only `plan_problems` line came from a §8 risk column stating a true fact
   ("the C generator is not measured") two lines above the fence; the builder's response made
   `plan_prediction` a copy of the base tree and `plan_prediction_off: 7` a false accusation. Along
   the same lines, the checker could report a fence whose every key equals the last row of
   `fitness/history.jsonl` — "the prediction is the base tree's, unchanged" — instead of waiting for
   a `> max(base/4, 20)` miss that a small task never triggers.
2. **A fitness function for the numbers the generators print into `tests/golden/*/README.md`.** New
   metric (say `doc_numbers_unpinned`): parse the case/accuracy table rows and number-bearing
   sentences each generator under `tests/golden/gen/` writes, and count those that no test needle
   under `tests/` quotes verbatim. This is the third run in that shape (T-065, T-064, T-134: ten of
   thirteen accuracy figures green with the rows deleted), and today `golden_regen_ok` only compares
   the generator's bytes with the committed bytes while the mutation tool plants no C at all. The
   evaluator's own two commands are the specification: `grep -c "matvec.bin | "
   tests/golden/ops_test.zig` (3) against the README's 13 rows, and delete-each-value-line-and-watch
   the binaries stay green.
3. **Backlog task: one owner for the golden framing walk.** Eight Zig files changed for a
   four-byte header field, and four of them (`rms_norm_test.zig`, `swiglu_test.zig`,
   `ple_rows_test.zig`, `ops_table.zig`) changed *only* to carry `vec_dot_bytes` in a walk sum or to
   move a byte total; the same walk lives in each test module while `compare.zig` already holds the
   per-case ranges and checksums. Fold the walk and the per-file byte totals into `compare.zig` so a
   framing change touches `sample.zig` + `compare.zig` + the op's own test. Priced by this run, and
   consistent with `factory/hotspots.sh`: `tests/golden/sample.zig` is in the refactor quadrant
   (2 tasks, 327 lines) and `hc_mix_test.zig` / `dense_attn_test.zig` churn at 2-3 tasks each.
4. **Decide the `no-guarded-asserts` half that the gate cannot reach.** I flipped the row to a gate
   (T-140's acceptance clause); `fitness/analyzer/src/vacuous.zig` still matches only the token-exact
   complement, so the reworded restatements T-140's retro listed (`config_rules.zig:151,152,179,180`,
   `config.zig:205`, `file.zig:137`, and the 60 `// Paired` comments) stay invisible to it and are
   the evaluator's. Either widen that matcher and let a task sweep the family — noting any deletion
   needs a real assert in its place, since `assert_density` has about two assert-slots of headroom —
   or accept the gate as one-spelling-only and say so in the row.
