# Retro — T-049 One golden-sample reader for every golden test (attempt 20261121T095233Z)

## Outcome

Approved in 2 rounds, and the first `first_round_fitness_pass: false` in the 36 rows of
`factory/metrics.jsonl`. `tests/golden/sample.zig` (292 lines) now holds the one `read_sample`, the
`Samples` walk and seven refusal tests; both golden binaries run it (12 and 13 tests), `tests` went
237 → 238, mutation killed 38 of 39 with one claimed equivalent, and no `src/` line or golden byte
moved. Round 1 failed four gate/metric lines and its implementer was killed mid-call, so the round was
measured on a diff whose `zig build test` did not pass.

## What went well

- The evaluator **tested the plan instead of trusting it**: it applied §6 step 3 literally in a scratch
  copy and quoted `error: file exists in modules 'quant' and 'tensor_type'`, then accepted deviation 1 as
  forced rather than preferential; it recomputed §7's byte arithmetic (16 + 2_304 + 4_096 × 4 = 18_704,
  ×2 = 37_408 = `q4_k.bin`) and moved the value flip to 2_400; it hand-planted the 8 things the operators
  cannot reach (a deleted `walked += 1`, the same-typed `block_bytes`/`value_bytes` swap, a stride missing
  `value_bytes`) for 8/8 killed, and verified the one survivor's disjointness argument instead of
  rubber-stamping it.
- The implementer's `build.zig` deviation is the better design — one `quant_module` shared by both golden
  test modules, one module and one import fewer, and it keeps `sample.Samples`' format and
  `quant.dequantize`'s parameter one type — and it came with greps that print nothing as proof.
- This task *is* the refactoring the hotspot report asks for: `tests/golden/dequantize_test.zig` was the
  #3 hotspot (10 tasks, 706 lines changed, coupled to `src/quant/dequantize.zig` in 8 tasks) and
  `framing_test.zig` its twin. The framing copy is now one file, and M2's op goldens (T-055…) inherit it
  with no new wiring decision.

## What went wrong

- **The plan was cut off before its appendices.** It cites "Appendix A"/"Appendix B" eleven times (§3's
  file table, §5, §6 steps 2/4/5/6, §8) and contains no such heading: the planner had the whole file built
  and measured in `$TMPDIR` (§8's prediction block and §2's module claims come from that tree) and was
  stopped 45 s after its last write at 946 s. So the implementer wrote `sample.zig` from §4's signatures
  and §7's prose, and everything §7 left implicit became round 1. A human landed the fix mid-run:
  fb9a48c (11:05, during round 2) gives an unfinished plan `INCOMPLETE_GRACE_S` (600 s) instead of 45 s and
  makes `plan_problems` report this exact shape — the current checker over this `plan.md` prints
  `cites Appendix A, but no heading has it`. No prompt change for it here; the retro guidance that told me
  to keep proposing checker fixes for it is now stale and was rewritten.
- **§7's prose was not a recipe, only a list of outcomes.** Item 1 dictated `type_id = 12 again →
  TruncatedSample` while the previous case had written `type_id = 0` into the *same mutable header*, so the
  call answered `TypeMismatch`; item 5 handed a 31-byte tail to `read_sample`, which reads only the sample
  at the front and returns no error — that guard lives in the `Samples` walk above it. Both are inputs that
  reach a different function than the guard they name. Nothing sees this before the round runs: `test_ok` is
  the only signal and it arrives with the diff.
- **A scratch probe was written inside the worktree.** `tests/golden/probe.zig` — 38 lines, imported by
  nothing, 117 columns, 3 `usize` — is 3 of round 1's 4 failing gate/metric lines (`fmt_ok`, `line-length`,
  `explicit-int-sizes`; the fourth, `sample.zig:284` at 101 columns, was real code). Round 2 deleted it, so
  the whole round bought nothing for it. How it was built is also what killed the session:
  `zig run --dep quant -Mroot=tests/golden/probe.zig -Mquant=src/quant.zig` started at 10:40:00 and never
  returned; `agent_watch` stalls on an unchanged *diff* (`STALL_S` = 900 s, status 3) and stopped it at
  10:55, so the round had no report and was evaluated on a red diff. The watchdog side of this is T-054
  proposal 2, still open.
- **Two plan claims were never compiled.** §4.1's `assert(element_count_max %
  tensor_type_module.block_elements_max == 0)` uses a name `src/quant.zig` does not re-export, with `src/`
  out of scope — the implementer replaced it silently (the evaluator flagged it as an undocumented
  deviation). And §6 step 3's `addImport("tensor_type", tensor_type_module)` roots one file in two modules;
  §2 called the whole wiring "(measured: it compiles)" for an experiment that never built that wiring.
  Separately, §9's "No mutation run, `tests/equivalent_mutants.jsonl` out of scope" contradicts the
  implementer contract, which orders that pass and names that file for a survivor no test can kill — the
  implementer obeyed the contract and paid a Deviation for it.

## Changes made

| File | Change | Failure it prevents |
| --- | --- | --- |
| `factory/agents/implementer.md` (Guidance) | A diagnostic goes in a `$TMPDIR` copy, never in the worktree (everything written there is in the diff and judged by every gate); inspect shared code through the module that already imports it — a temporary `test` and incremental `zig build test` — not `zig run --dep … -Mroot=… -Mquant=…`; keep `zig build test` exit 0 between steps because a killed session leaves whatever is on disk | T-049 round 1: one unreferenced probe file failing `fmt_ok`, `line-length` (117) and `explicit-int-sizes`, and one 15-minute call stalling the session into a red-diff round |
| `factory/agents/planner.md` (Guidance) | §6's `build.zig` step is compiled in the scratch copy before it is dictated: Zig roots a file in one module (`file exists in modules 'quant' and 'tensor_type'`), and a name the area root does not re-export (`block_elements_max`) is invisible to a helper that imports only the root | §2's "(measured: it compiles)" for wiring that fails to compile; §4.1's uncompilable assert; every §6 grep naming `tensor_type` predicting nothing |
| `factory/agents/planner.md` (Guidance) | In a §Tests item that stacks inputs in one sentence, each input names the call it is handed to and the fixture state it arrives in, because a reused mutable buffer carries the previous case's writes | The two §7 items that shipped as failing tests: `type_id = 12 again` after id 0, and a tail truncated inside `read_sample`'s own front sample |
| `factory/agents/planner.md` (Guidance) | §9 may forbid only the *whole-tree* mutation pass — never the pass the prompt shows, nor `tests/equivalent_mutants.jsonl` | A Deviation for obeying the contract (T-049 §9) |
| `factory/lessons.md` | Implementer lesson "Running mutants is the evaluator's job, not yours" replaced by what the contract orders now: run the pass with the task base, kill each survivor or claim a real equivalent, never a whole-tree pass | The stale-plumbing failure mode this file's own guidance warns about — it taught implementers to skip a pass the round needs — T-049's round-1 mutation table was null, so
`no-surviving-mutants` passed vacuously until round 2 ran it and found the survivor) |
| `factory/agents/retro.md` (Guidance) | The plan-defect bullet rewritten to the three cut-off shapes (placeholder bodies, 2-line stub, dangling `Appendix`) and to re-run the current `plan_problems` over the committed plan before proposing a checker fix; new bullet: diff the file list against §3 before blaming a role for a gate line; the stalls bullet notes that *which* call runs 15 minutes is itself the role's choice | A retro re-proposing the checker a human already fixed (fb9a48c); mis-attributing a hygiene slip to product code |
| `fitness/manifest.json` | None — no ratchet available. Every non-fixed gate already sits at its floor (`vacuous_asserts` 0, `layer_violations` 0, `import_cycles` 0, `parse_errors` 0, `todo_count` 0, `alloc_untested_files` 0, `tests`/`fuzz_tests` `no_decrease`, `usize_count` back to 0), and the rest are `fixed` style limits or pure tracks. | Nothing this run; the ratchet's floor is already reached. |

## Proposals

1. **Orchestrator (same decision as the still-open T-054 proposal 2 — this run prices it).**
   `factory/lib.sh` stalls on an unchanged worktree *diff* for `STALL_S` = 900 s, so one long tool call
   costs a whole round: T-049's `zig run --dep … -M…` probe build never returned, the session died at
   status 3 with no report, and the round was fitness-measured on a diff with `test_ok` 0, `fmt_ok` 0 and
   `line_length_max` 117. Key the stall off the session's last tool call, or don't stall while the agent
   has a live child process.
2. **New fitness function (needs a new measurement): `unreferenced-test-files`.** A `tests/**/*.zig`
   reachable by nothing — no `build.zig` test module, no `@import` from another test file — is invisible to
   `build_ok` and `test_ok` (Zig compiles only what it references) yet judged by `fmt_ok`, `line-length` and
   `usize_count`: that is exactly how a scratch probe reached the gate table. The analyzer already builds an
   `@import` graph (`fitness/analyzer/src/layers.zig`) and reads `build.zig`'s modules, so the count is a
   few lines; gate it at 0 once it exists.
3. **`AGENTS.md`, one line, from the Zig module rule.** A file may be rooted in only one module, so a shared
   helper under `tests/golden/` is reached by a relative `@import`, and its tests then execute in **every**
   binary that imports it — `sample.zig`'s 7 declarations run twice (12 tests in the framing binary, 13 in
   the dequantize one) while the `tests` metric counts 7. Every M2 golden task will re-derive this from a
   compiler error otherwise, and T-049's §2 derived it wrong.
4. **Backlog decision, not this retro's edit:** `build.zig` hand-wires the module imports per golden test
   module, and `tests/golden/sample.zig` is now shared by two. When T-055–T-059 add op goldens, the same
   import pair repeats per module — batch that into one `build.zig` helper (or the `AGENTS.md` line above)
   at the third copy, not before.
