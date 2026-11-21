# Retro — T-050: Golden data for the first reference ops: RMSNorm, matvec and SwiGLU

Outcome: **approved** after 2 rounds. planner 3633 s (2 attempts), implementer 5870 s (round 1 timed out at
4804 s), evaluator 1861 s. 1 timeout, 0 stalls.

## Outcome

The product is what the task asked for: `tests/golden/gen/ops.c` (716 lines) driving ggml's RMSNorm,
matvec and SwiGLU through `ggml_graph_compute`, three `.bin` goldens (268 272 bytes) plus a README, and
`tests/golden/ops_test.zig` reading them through new framing in `sample.zig`. Round 1 failed exactly one
gate — `no-surviving-mutants`, 49 of 52 killed (`mutation_score` 0.942) — and its implementer was stopped
at the round's 4804 s without writing a report. Round 2 killed the three survivors (52/52), removed an
unused helper, and was approved with two false-comment nits.

## What went well

- The orchestrator recovered from a report-less round: it ran fitness on the dead session's tree, told
  round 2 "your earlier work is already in the tree", and round 2 needed ~18 minutes instead of a full
  implement. No product work was lost.
- The plan was right where it was measured: §4.2's byte map, §4.3's README rows and §4.6's per-case
  checksums all matched the generated files for the parts that were pasted, and the evaluator re-derived
  the model-fed operands from shard 2's tensor table independently of the tests (`data_start +
  tensor_offset`, byte-identical) rather than trusting `test_ok`.
- Round 2's additions are exactly the shape the lessons ask for: the both-limits input
  (`ops_test.zig:441 both_past`), the file-size bound pinned from both sides (4 097 against
  `case_vector_elements_max`, 17 rows against the real 16-row walk), and a five-case file pinning the
  count bound from below. 13 tests against §7's 11, every one stronger than asked.
- The mutation tool found all three gaps; nobody hand-planted anything, and the evaluator gave each
  survivor a verdict in round-1 feedback.

## What went wrong

**The committed plan was two-thirds missing, and implementation started anyway.** §1–§9 cite Appendix A
(`ops.c`), B (`sample.zig` block), C (`ops_test.zig`) and D (`run.sh` + `build.zig` diffs); the file has
only Appendix A. `plan_problems` said so on both attempts, and `orchestrator.md` quotes it — the check
worked and nothing consumed it. Root chain:

- Why was the plan missing appendices? Planner attempt 1 (11:47→12:32, ~2700 s) hit the plan-phase
  timeout while appending them. It ran under the **old** `agent_watch` grace (600 s idle even while
  `plan_problems` said the plan was unfinished); `b59b18d` armed no grace in that state 18 minutes after
  this run's planner died. Per my own guidance, that is a pre-commit failure: no prompt change for it.
- Why didn't attempt 2 repair it? The plan phase has a ~3600 s total, so the retry started with ~900 s.
  Its first move was right — `cp plan-attempt-1.md plan.md` at 12:33:17, so the good 1018 lines survived —
  then it rebuilt Appendix B's block in `$TMPDIR/scratch` and was killed at 12:43:19 mid-`zig build test`,
  7 s into that call, with B, C and D still unpasted.
- What did that cost? The implementer wrote `ops.c` from an Appendix A that is a `sed -n '431,602p'`
  paste of a **716-line** file (line 403 even asserts "`wc -l` … prints `602`"), so the "whole file" ends
  mid-function, and §4.6's nine "measured" FNV checksums hash an earlier build — none matches the bytes
  the plan's own generator produces. Its own reasoning noticed: *"the block was truncated! The plan file
  is 1018 lines and appendix A only…"*. Three of four file contents were reconstructed from prose.
- Why did round 1 time out? Not the missing paste alone. 12:49→13:25 went into reading
  `fitness/run.sh`, `fitness/mutate.sh` and `fitness/analyzer/src/mutants.zig` — reverse-engineering
  which operators the tool plants, because §7 never named the adjacent-guard pairs — and the last 10
  minutes into three backgrounded `fitness/run.sh` passes (`nohup … &`, `sleep 60/45/120` polls), the
  third still running at 4804 s. Each pass re-runs `zig build fuzz` and the 83 GB real-model inspect.
- Why 3 survivors? §7 pinned each guard **alone** (it did have the type-before-empty input and the
  both-limits input) but no input trips Empty+TooManyElements, or TooManyElements+TooManyRows, together —
  so the tool's two `guard-swap` mutants at `sample.zig:193/194` lived, and `ops_test.zig:24`'s
  `op_file_bytes_max` +1 had nothing pinning that bound from below. The both-guards-per-condition lesson
  already says this; the plan did not connect it to the operator the tool actually plants.
- The two nits (`ops_test.zig:346` "1 440 more" for a 2 304-byte difference; `sample.zig:157-158`
  "one case per format the product covers" when the product covers thirteen and the file holds five) are
  the already-taught false-numeric-comment shapes. No lesson change; they go to the nits backlog entry.
- One factory-telemetry oddity: `plan_problems` is `null` in `factory/metrics.jsonl` for T-049…T-054 even
  though `orchestrator.md` recorded two problems for this run — the orchestrator process started before
  `b59b18d`, so the field's first real value is still unobserved.

## Changes made

- `factory/lessons.md` (Planner, "never write a number from mental arithmetic"): every paste and
  measurement must come from the scratch state you last **built** — re-run the generator after the last
  patch to its source, paste the file whole with a range recomputed at paste time
  (`sed -n "1,$(wc -l < $f)p"`, never a remembered `431,602p`), and hash the bytes *that* run wrote; with
  T-050's truncated Appendix A and its nine stale checksums as the example. Prevents: an implementer
  copying a file cut mid-function and literals no artifact matches — a shape `plan_problems` cannot see,
  because the heading and a body both exist.
- `factory/lessons.md` (Planner, guard chains): closed the loop the plan missed — "every adjacent pair
  §Tests leaves unpinned is a `guard-swap` mutant the tool plants (T-050 lost a round to three, on an
  otherwise complete §7)". Prevents: a §7 that pins every guard alone and still hands the mutation tool
  its two operators per pair.
- `factory/lessons.md` (Implementer, mutation pass): never a second or third `fitness/run.sh` backgrounded
  with `nohup … &` and `sleep` polls — each re-runs fuzz and the real-model inspect; give the run its own
  `timeout`. Prevents: a round lost at the 4800 s cap with the work done and no report.
- `factory/agents/retro.md` (Guidance): the plan-fiction bullet now lists a **fourth** shape the checker
  cannot see — a section that exists but is a stale paste — with its tell (hash the plan's own checksums
  against the generated files; diff its stated line counts against `wc -l`). Prevents: a future retro
  reading "plan_problems clean" as "plan complete".
- `fitness/manifest.json`: **no change.** Nothing was tightenable here: the failure was a gate
  (`no-surviving-mutants`) already at 0, the metrics with slack (`fn_lines_max` 48/70,
  `line_length_max` 100/100, `assert_density` 2.119/2) are `fixed` style rules, and the advisory
  `track` functions (`size`, `allocation_sites`, `mutation_score`) would only be hurt by a gate.
- Paying for the additions inside the 150-line lessons limit: six detail-only clauses trimmed and the
  file re-wrapped to a consistent 112 columns. 148 lines, no rule removed.

## Proposals

1. **`factory/iterate.sh`: do not start implementation while `plan_problems` is non-empty.** It is
   computed (`PLAN_PROBLEMS`, line 196), quoted into `orchestrator.md`, and then ignored. Either spend
   the remaining planner budget on an attempt whose prompt *lists* the missing headings, or block the task
   with a question. Cost here: a plan with 3 of 4 appendices absent spent round 1's 4804 s reconstructing
   them and still failed on 3 mutants.
2. **Planner budget is per phase, not per attempt.** T-050: attempt 1 took ~2700 s of a ~3600 s phase, so
   the retry that had to repair it got 900 s (it used 676 and died mid-build). Give a retry a floor
   (≈1200 s) or make the timeout per attempt. Keep attempt 2's `cp plan-attempt-1.md plan.md` — that was
   the right recovery, and it is why 1018 good lines survived.
3. **Fix the implementer prompt's mutation self-check** (`factory/iterate.sh:396-399`, which calls the
   second full `fitness/run.sh` "a minute or two"). For a change set that touches goldens it also re-runs
   `zig build fuzz` and the real-model inspect. Suggest `fitness/mutate.sh . "$TMPDIR/mut" $BASE` —
   mutants only — with a `timeout` of its own.
4. **Verify the `plan_problems` metric on the next run** before trusting it: `null` for T-049…T-054. If
   the next run also records `null`, the summary path never reads `PLAN_PROBLEMS` and proposal 1 has no
   measurement either.
5. **Backlog decision: the shared golden harness is outgrowing `tests/golden/sample.zig`.** Hotspots: 433
   lines changed over 2 tasks, 421 lines now (T-050 added the ops `Case`/`read_case`/`Cases` framing and
   moved `checksum`), churning with `framing_test.zig` (294 lines) and `tests/golden/gen/run.sh`. Decide
   whether the next golden task splits the case framing into its own module or keeps one growing file —
   `src/quant/dequantize.zig` + `tests/golden/dequantize_test.zig` is the other coupled pair to watch.
6. **Backlog: `output_values` has no named limit** (evaluator note). It is safe today because it is
   widened to `u64` before the multiply and then bounded by the buffer; any task that lets a case size an
   allocation from it needs the constant and its bound test first.
