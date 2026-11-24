# Retro — T-065 (Golden data for the DeltaNet causal conv1d), attempt 20261123T211606Z

## Outcome

Approved in 2 rounds: round 1 passed every gate (tests 331, 12/12 mutants killed, `run.sh` reproduces
all six op goldens byte for byte) and the evaluator still sent it back for three defects, all of them
*text*: a number the C generator prints into `tests/golden/ops/README.md`, a needle test that could not
see a number, and a false fixture comment the plan's own Appendix C.3 dictated. Round 2 moved four
files and was approved, with one nit that is the same class unfinished. The planner needed a second
attempt: attempt 1 (823 lines) cited Appendix B and C, which it never wrote.

## What went well

- The evaluator did not trust the green mutation row: it re-ran `tests/golden/gen/run.sh` in a copy and
  proved the committed README is the committed C's output, hand-planted eight Zig mutants and two C
  mutants the tool cannot reach, and confirmed the round-2 needle end to end — re-plant the bad `printf`
  argument, regenerate, fail one test — with a control plant in the same tree. Its cold-cache discipline
  (fresh `.zig-cache` plus fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`) is what found the needle
  gap at all.
- Every §7 case was written in round 1, all ten changed files are the plan's, no `src/` line moved, and
  the implementer's eight Deviations were honest and greppable; the evaluator audited all of them and
  found only wrong citations in the record.
- Bound sides are now habitual: `op_aux_count_max` exercised at 512 and 513 with literals in two files,
  `op_case_count_max` at 3 and 4, three two-guard inputs naming the earlier error.
- `plan_problems` caught attempt 1's missing appendices, and the retry cost what a retry should cost:
  835 lines added, 0 removed — it finished the plan it had, it did not start over.

## What went wrong

- **The generated README is an artifact the acceptance judges and nothing measures.** Acceptance item 3 is
  "the README names … every parameter's value"; the plan dictated a needle test whose 14 needles are paths,
  call names and metadata keys — no needle quotes a number — and the implementer added a README paragraph
  that Appendix A.1 does not contain, whose second `%u` took `conv_head_channels` (128) where
  `write_conv_case` wrote `conv_window_elements` (512) into that same header. Why did no gate see it? The
  mutation tool plants nothing in C (`plan.md:338` says so) and the README has no line-length or value
  check, so a C defect that moves prose and no golden byte is invisible by construction. This is the third
  golden task in a row where the defect was generated prose, not product code: T-059 shipped an off-by-one
  citation into that README, T-064 dropped its value-bearing needles, T-065 paid a round for a wrong number
  in it. The round-2 nit (three section counts and the per-case table row still unpin) says the class is
  open.
- **A moved limit left a false comment as diff context.** The step moved `op_aux_count_max` from 128 to 512;
  Appendix C.3 renamed the test to "prices 512 values", sized the fixture `[2_072]u8`, moved the
  `expectEqual` to 512 — and left the untouched line "128 positions at 4 bytes each" in the hunk. A number
  that stays as context survives exactly the hunk that makes it false, so the plan shipped the error and
  round 1 spent an item on it.
- **§3/§6/§8 counts came from a draft the appendix replaced.** §3, §6's `wc -l` Check and §8's arithmetic all
  said `320 lines` for `conv1d_test.zig` while Appendix B.1's own heading and fence hold 508. The Check was
  unreachable and the `fitness-prediction` block was noise (`loc` 16174 vs 16366, `asserts` 364 vs 344,
  `fn_lines_max` 51 vs 48, `tests` 330 vs 331) even though §8 claims "measured in the scratch tree". It cost
  no round (the implementer followed the fence, correctly, and reported it), but the factory's
  plan-vs-actual signal for this task is meaningless.
- Nothing here was an ordering or watchdog problem: no timeouts, no stalls, no path violations, no empty
  rounds, and the implementer ran its own mutation pass with the task base.

## Changes made

- `factory/agents/planner.md` (Guidance, two new bullets, one clause):
  (a) a document the program prints is judged on its printed bytes — each dictated `printf` argument must be
  the constant the writer of the matching field passes (checked against the `write_*_case` call in the same
  fence), and §Tests carries one needle per number-bearing sentence quoted verbatim from the regenerated
  file; (b) a step that moves a limit greps the digits it replaces over every file its appendices touch and
  turns every hit into a `+` line; (c) the appendix fence-count bullet now names the inverse failure — §3,
  §6's Check and `fitness-prediction` written from a shorter draft than the fence, with T-065's numbers.
  Prevents: round-1 items 1–2 and 3, and the unusable prediction block.
- `factory/agents/implementer.md` (Guidance, one bullet): prose you add to the generator beyond its appendix
  is yours — pass each `printf` the constant the writer puts in the field it describes, then add the needle
  that quotes the printed sentence. Prevents: the out-of-plan paragraph whose number no test read.
- `factory/agents/evaluator.md` (Guidance, one bullet): a test reading an `@embedFile`d non-Zig file is not
  rebuilt when only that file changes — an incremental `zig build test` printed `run test cached` and stayed
  green with the needle gone; judge embedded-text needles from fresh caches, with a control plant in the same
  tree. Prevents: approving a needle test that never ran.
- `factory/agents/retro.md` (Guidance, one bullet): in a golden-data round the mutation section is
  null-information (no C, nothing inside `test` blocks), so read the hand plants and ask where the round
  went; text defects in generated documents go to role Guidance, not to Proposals.
- `fitness/manifest.json`: no change. Every threshold is either fixed by `docs/TIGER_STYLE.md` or already at
  its measured value (`line_length_max` 100 of 100, `vacuous_asserts` 0, `mutants_survived` 0, `tests` and
  `fuzz_tests` `no_decrease`); `fuzz_edges` moved 699 → 639 and is cache-dependent by design, so gating it
  would fail a good round.
- `factory/lessons.md`: unchanged (at the 150-line cap; the two lessons are role-specific and went into the
  role's Guidance instead).

## Proposals

1. **`plan_problems` should compare an appendix's stated size with its fence.** `### Appendix B.1 - the file
   (508 lines)` and the fenced block agree in T-065, while §3's row, §6's `wc -l … -> 320` Check and the
   `fitness-prediction` block all said 320. Cheap and machine-checkable: `awk` each fenced block's `wc -l`
   beside its heading's `(N lines`, and flag any §3/§6 count for that same file that differs. It would have
   rejected a plan whose only real defect was an unreachable Check and a prediction block worth nothing.
2. **Give `fitness/mutate.sh` reach into the golden generator.** `tests/golden/gen/ops.c` is the top hotspot
   (1975 lines, 4 of the last 20 tasks, churn×size 7900) and the tool plants no C, so a swapped `printf`
   argument or a view-offset change moves README prose and moves no golden byte: `no-surviving-mutants`
   passes and the evaluator has to hand-plant (T-059, T-064, T-065). Either plant on changed C lines (compile
   with the harness `run.sh` already uses, `-UNDEBUG`, and re-run `zig build test` against the regenerated
   `.bin`), or record explicitly that C changes always need hand plants in `fitness.md`.
3. **Backlog: split the generator per op.** The same file takes ~430 new lines per M2 golden (T-059, T-064,
   T-065 each touched it), and `tests/golden/ops_test.zig` (9 tasks) and `tests/golden/sample.zig` (8) change
   with it plus `build.zig` (7). One C file per op golden (`tests/golden/gen/conv1d.c`, …) over shared
   gguf-read and README helpers, plus the per-op byte-budget line moved into that op's own test file, would
   keep the next golden's diff to one new generator file, its test file, and one `build.zig` step.
