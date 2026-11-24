# Retro for T-081: DeltaNet causal conv1d reference op

## Outcome

Approved in one round, every gate green on the first pass: 4 files (`src/ops/conv1d.zig` new 209,
`src/ops.zig` +3, `tests/golden/conv1d_test.zig` +150 −1, `build.zig` +7 −1), 366 tests, 30 of 30
planted mutants killed, `plan_problems` 0, one planner attempt. Planner 3137 s, implementer 915 s —
the fastest healthy implement since T-032 — evaluator 960 s. `## Nits` says None; the signal is the
implementer's two `## Deviations` and the evaluator's `## Notes`.

## What went well

- Appendices A–D were whole files that parse, and the implementer extracted them with `sed` rather
  than retyping, so the evaluator's diff of every fence against the tree came back empty except the
  two lines it declares. That is the pattern that earns one-round approvals, and it is why the
  implementer took 15 minutes.
- The implementer re-derived every citation the plan dictated (ggml `ops.cpp:9741-9750`,
  `qwen4exp.cpp:33/920/923/1131-1183`, the README's `conv_kernel` and `ne`), measured the
  `unwritten` prefill claim over the golden's 1 024 words, and caught **both** false plan-dictated
  comments before reporting, with the greps to prove it. Both deviations were real and improved the
  prose; the evaluator audited both against `plan.md` rather than from memory.
- The mutation pass was run twice — on the appendix bytes, then after the comment fixes — so the
  reported 30/30 describes the tree that shipped, and it measured 33 generated / 3 rejected / 30
  planted instead of reporting a bare score.
- The evaluator's six hand plants went where the tool cannot: the test helpers `split` and
  `recorded`, an expectation inside a test body, and two product plants no generated operator
  reaches (the roll moved before the dot; `token[channel]` → `token[0]`), which is what pins the
  depthwise property of the *state roll* rather than only the dot.

## What went wrong

- **Both deviations are one class: a positional word in a comment the plan dictated, refuted by a
  number the same plan had already printed.** `plan.md:401` dictates "the line above that loop says
  why the kernel does not use `ggml_vec_dot_f32` (:9743)" while the plan itself cites the sum at
  :9744 and the loop at :9747 — :9743 is above the *sum*, not above the loop. `plan.md:613` dictates
  "the last four tests hand the same two cases to `src/ops/conv1d.zig`" while that plan's own
  Appendix B heading, twelve lines earlier, records those four tests at lines 373-487 of a 681-line
  file with ten more after them. Root cause: the planner wrote where the block was *meant* to sit
  instead of where the finished file puts it, and no checker compares a positional word with the
  numbers in the same document. It cost no round, but it cost the implementer two rewrites and the
  evaluator two audit paragraphs.
- **§7 credited a test with a kill the tool never runs.** §4 pins `state_values` in the test file's
  `comptime` block (`assert(state_values == channel_count * state_columns)`), and §7 then claims a
  `state_values` limit mutant "makes `conv1d`'s own `state.len == channels * state_columns` fire" —
  that mutant is one of the 3 the compiler rejects, so no test ever sees it. The plan contradicted
  itself in two sections and `plan_problems` printed 0. The existing rule ("a constant a `comptime`
  block pins cannot move") covers the *pin*; the new part is the *kill claim* and the tool's
  `did not compile` count. Harm this round: none, since nothing was claimed equivalent — but the
  evaluator explicitly ruled that argument unusable, and a §7 kill argument is copied forward by
  later plans.
- Not faults, and nothing was changed for them: the evaluator's `==` → `>=` gap on
  `src/ops/conv1d.zig:65` is deliberate — `fitness/analyzer/src/mutants.zig:11` refuses to mutate
  asserts ("mutating an assert tests the assert, not the tests") and the evaluator showed no fixture
  can pin an over-long kernel without a panic — so adding that operator would buy permanent survivors.
  The empty arm of the exhaustive switch, the "f64 all the way" wording, and golden tests 8-9
  constraining the record rather than the op are wording and deliberate pairing, all judged harmless.

## Changes made

- `factory/agents/planner.md` (Guidance, appended to the "comment shapes keep shipping false"
  bullet): a **positional** word in a dictated comment is a claim about an order the plan already
  prints — write the pair of numbers it rests on (`the comment at :9743, one line above the sum at
  :9744`; `four of its tests`), got from `grep -n` over the reference file and over the *finished*
  file, never from where the block was meant to go. Prevents: Deviations 1 and 2.
- `factory/agents/planner.md` (Guidance, appended to the §Tests-rationale-must-compile bullet): a §7
  **kill claim** about a constant a test file's `comptime` block pins names a mutant that never
  compiles — it lands in the tool's `did not compile` count, so write "the build rejects it" or name
  the literal a test does move. Prevents: the §7 `state_values` argument the evaluator had to void.
- `factory/lessons.md`: unchanged, at 148 of its 150-line cap. The general rule ("a comment the plan
  dictates is a claim") and its list of shapes refuted by the plan itself are already there, and
  these two additions are author-side detail, so they went to the role that writes the sentence.
- `factory/agents/implementer.md`, `factory/agents/evaluator.md`: unchanged. Both roles did the job
  this run — the implementer caught what the plan dictated false, the evaluator audited the deviations
  and planted what the tool could not reach.
- `fitness/manifest.json`: **unchanged.** Every function that passed did so at its threshold or is
  `fixed` (`function-length` 65/70, `line-length` at the fixed 100, `assertion-density` fixed at 2,
  and the counters — `vacuous_asserts`, `usize_count`, `layer_violations`, `import_cycles`,
  `unreferenced_files`, `unregistered_files`, `history_refs`, `todo_count`,
  `alloc_untested_files`, `mutants_survived` — already sit at 0). The advisory numbers that moved
  would ratchet the wrong way: `fuzz_edges` 842 → 819 is Zig's cache-warmth noise, `loc` and
  `allocation_sites` are trends, `mutation_score` is advisory only because `no-surviving-mutants` is
  already a hard gate at 0.

## Proposals

1. **No new proposal this run; T-080's proposals 1 and 2 stay open and remain the right ones.** The
   plan self-consistency check (proposal 1) would still not have caught either T-081 deviation — a
   positional word quotes no backticked expression — but it stays the cheapest general feature. The
   golden-op harness / `build.zig` table (proposal 2) gained a sixth near-identical block this round:
   `build.zig:201-215` repeats the 15-line `createModule` + two `addImport` + `addRunArtifact` shape
   of `:185-199`, and every op task from here (T-083, T-085, T-087, T-089) adds one more.
2. **No nits task from this run** — `## Nits` is None, so nothing to batch. The four Notes items are
   wording, a by-design mutation gap, and a deliberate test pairing.
3. `factory/hotspots.sh report . 20` printed "No product changes" in the retro worktree (this
   worktree carries no product diff), so this run gave no churn signal of its own; the coupling
   figures behind proposal 2 come from T-080's run.
