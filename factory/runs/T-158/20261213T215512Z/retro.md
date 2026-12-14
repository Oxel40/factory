# Retro T-158 — Match ggml bit for bit where block 1 drifts (approved, 2 rounds)

## Outcome

The builder planned and implemented in one session (7 207 s, 3 compactions) but was cut at the
7 200 s cap with no report, and round 1 failed three gates: `line_length_max 103`, `symbols_bad 17`,
`mutants_survived 4`. Round 2 fixed all three and the evaluator approved with 4 nits; 324 product
lines over 20 files, wall clock 21:55:19Z to 02:29:20Z.

## What went well

- The **cause was measured, not guessed**. §2's capture-op table named the drift per node, and the
  shipped fix is the one that turned the probe green: the recorded graph runs ggml's vectorized
  `ggml_v_expf`, not scalar `expf`, and Zig `@exp` is neither of them.
- The scalar/vector split was checked in **both** directions: over `0015-beta-0 -> 0016-beta_sigmoid-0`
  the evaluator measured scalar `expf` 0 of 48 differing and `vec_expf` 3 of 48, so the remainder that
  the reference runs scalar kept scalar `expf`, and `attention.zig:99` keeps `@exp` under §9.
- The mutation gate did exactly its job. Round 1's four survivors were four numeric holes no test
  reached (three `boundary` in `src/ops/exp.zig`, one `call-swap` at `src/ops/router.zig:63`); round 2
  killed 91 of 94 with 3 equivalence claims, all three upheld by the evaluator's own plants.
- The evaluator re-measured the reference itself (a C build of `vec.h`'s `ggml_v_expf`, a 262 145-input
  sweep) and its Notes caught the implementer's false gate rows.

## What went wrong

1. **The builder used the whole clock on model turns and never ran the mutation pass.** Its session is
   199 tool calls with only 363 s of tool time (the longest call, `fitness/run.sh`, was 63 s; the
   sweeps 23-47 s), 182 assistant turns, 3 compactions, 24 `zig build test` runs; its last entry is a
   tool result mid-measurement at 23:52:57, nine minutes before the cap. `mutate.sh` costs ~130 s and
   was never called, so the four survivors came back as a whole round (implementer 4 161 s + evaluator
   2 975 s). Why no prompt line covered it: the prompt *does* say to run it the moment
   `zig build test` is green — the failure is ordering (measure the diff, then the pass, then report),
   so the fix is naming the shape, not a new rule. A longer `timeout` would not have helped; the
   session's cost was generation, not waiting.
2. **The empty `fitness-prediction` fence, fourth time** (T-100 `not run` inside it, T-103 untagged,
   T-133 the whole report, T-158 a fence with nothing between the ticks). `plan_problems: 1` is
   reported and the run goes on, and `plan_prediction`, `plan_actual` and `plan_prediction_off` are
   all `null` in `metrics.jsonl` — the plan-honesty comparison this retro normally runs is simply
   absent. A paragraph has been written four times; it needs a mechanism (Proposals 3).
3. **Two gates failed on facts that were true of the base, not of the change.** `symbols_bad` is 17 at
   the base and 0 in the merged tree, measured here by running `fitness/symbols.sh` over both trees:
   `fitness/run.sh:76` reads only `${FITNESS_STRATA_DIR:-/home/erik/Documents/gits/Strata}` and that
   checkout no longer has a `third_party/` directory, so 17 real llama.cpp names
   (`build_inp_ple`, `build_layer_ffn`, `load_arch_tensors`, `LLM_NORM_RMS`, `Qcur_full`, …) became
   unfindable in a reference that stopped holding them. The cheapest green fix was to strip the
   backticks, which is what round 2 did across 17 files (`doc_lines_deleted 25`) — the names are real
   in `/home/erik/Documents/dev/llm-benchmarks/llama.cpp/src/`, and `symbols.sh` only checks
   backticked names, so the gate's reach was traded for a passing row and this tree now cannot cite a
   llama.cpp symbol at all. Root cause is an environment path, and `AGENTS.md`'s "Reference
   implementations" bullet names a directory that does not exist here.
4. **Six gates passed on nothing.** `forward_ok`, `forward_layers`, `forward_rel_l2_layer0`,
   `forward_routes_matched`, `inspect_real_ok`, `golden_regen_ok` all printed `-` and passed, because
   `/home/erik/Documents/gits/Strata-data/models/IQ3_S/` does not exist in this environment. That made
   task step 1's "paste the node lines of blocks 0 and 1 before and after" impossible to satisfy by a
   run, and it fed the implementer's report four false rows (`golden_regen_ok 1`,
   `inspect_real_ok, forward_ok, forward_layers 1, 1, 36` — the `previous` column, not this round's).
   Only the evaluator caught it; the report cannot be fixed by a nits task.

## Changes made

- `factory/lessons.md`: replaced the false "No operator swaps one call for another" sentence with what
   the tool actually does — `call-swap` reverts `expf(x)` to `@exp(x)` and survived a softmax tail
   whose fixture answered the same bits either way (T-131, T-158). Prevents a plan or report writing
   off the operator that found this run's only product hole.
- `factory/lessons.md` (Facts): "a gate row printing `-` is unmeasured, and the table's `previous`
   column is not this round's value". Prevents the round-2 report's four false gate rows.
- `factory/lessons.md` (Planner): a gate already failing at the base is a §8 finding to name, not
   unrelated files to rewrite. Prevents a round spent discovering that a red row predates the diff.
- `factory/agents/builder.md`: named T-158's shape beside the `mutate.sh` rule (24 test builds, 3
   compactions, dead at the cap having never called it; the survivors became round 2's budget), and
   extended the two-spellings test rule with how to write the pin that separates them (T-100 → T-158's
   softmax remainder). Cut three redundant passages (the re-reading bullet, the ratio paragraph's two
   arithmetic asides) to stay at 4 000 words.
- `factory/agents/retro.md` (Guidance): a whole gate row printing `-` is the checker losing its input
   — price it as an environment Proposal, never as a role paragraph. Cut two clauses for the limit.
- `fitness/manifest.json`: **unchanged**. The only tempting ratchet, raising the `assertion-density`
   floor from 2, is refused: `assert_density` is 2.007017 and the evaluation's own nit 2 may delete an
   assert loop, which would fail a raised floor. Nothing else this run has margin to tighten.

## Proposals

1. **Give the symbols checker a reference root that exists.** `fitness/run.sh:76` passes one reference
   dir to `fitness/symbols.sh`, which accepts several. Point it at the llama.cpp checkout that holds
   the names (`/home/erik/Documents/dev/llm-benchmarks/llama.cpp`, or restore
   `Strata/third_party/llama.cpp`), then restore the backticks round 2 stripped from 17 files and
   re-check `line_citations` and `comment_ratio` — otherwise `symbols-never-grow` guards a set of
   comments that no longer names anything checkable, and the next plan cannot cite a reference symbol.
2. **Fix `AGENTS.md`'s "Reference implementations" bullet** (human-owned file): it names
   `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src`, which does not exist on this
   machine, while the plan and the implementer both had to find ggml elsewhere. Same for the model
   shards: decide whether this worktree gets `Strata-data/models/IQ3_S/` back or whether the
   model-path gates are expected to print `-` here.
3. **Make an empty or absent `fitness-prediction` fence stop the run**, not just get noted: fourth
   occurrence (T-100, T-103, T-133, T-158), and each time it silently deletes
   `plan_prediction`/`plan_actual`/`plan_prediction_off` from the metrics line. Cheapest form: treat it
   like the other plan fictions in `plan_problems` and take one plan retry, or have `iterate.sh` fill
   the fence from the builder's last `fitness.json` and note that it did.
4. **Report unmeasured gates as a count, not a blank.** `gates_unmeasured: 6` in the metrics line (or a
   `not run` in the fitness table where a metric is null) would have made both this run's false report
   rows and the unmet acceptance clause visible without opening `round-2/fitness.md`.
5. **No backlog task from hotspots.** `factory/hotspots.sh report . 20` puts none of T-158's files
   (`src/ops/exp.zig`, `hyper.zig`, `swiglu.zig`, `router.zig`) in the churn × complexity quadrants;
   the refactor candidates are `src/model/reference.zig` (complexity 130, 5 tasks) and
   `src/model/testing.zig` (127), which T-159 already covers — and T-159 is still blocked on proposal
   3 of T-157 (the `checkAllAllocationFailures` placement question), so nothing new to queue.
