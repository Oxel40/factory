# Retro for T-097: Bind a layer's weights by name

## Outcome

The planner timed out twice (`planner_attempts: 2`, `timeouts: 2`, 10,807 s of planner wall clock) and
the task failed with 0 rounds and no product line — the second identical failure after T-096. Unlike
T-096, this planner *did* write a plan: attempt 1 built a 463-line `PLAN` with the correct title line
and §1 Goal at `$TMPDIR/plan/plan.md`, complete enough to read at minute 29 of 90 — in a file the
orchestrator never reads. Nothing else was on disk when the cap hit.

## What went well

The scratch work was, again, sound and nearly the whole task. Attempt 1 dumped all 1,224 real tensor
names through the product's own GGUF modules, derived a name→shape rule table that priced 1,223 of them
(only `per_layer_token_embd.weight` unpriced), and had a compiling `src/model/weights.zig` registered in
`src/model.zig` (`BUILD-EXIT:0`) by minute 79. Attempt 2, resumed into the same `$TMPDIR`, had the
run's hardest acceptance bullet measured at minute 88: `shards 2 block_count 48 … layers 48 full 12 ple
1 tensors 1218`, `head_ns 1402950`, `layers_ns 1268624` — all 48 layers bound through the product API in
~1.3 ms without reading tensor data. It then spent its last two minutes debugging its own timer labels.

## What went wrong

1. **The plan was drafted where the factory cannot see it.** `prompt_planner` names one path,
   `factory/runs/<id>/<stamp>/plan.md`, and `plan_phase` reads exactly that file. The planner wrote
   its head with the very command the lessons dictate (`printf 'PLAN\n'; head -n 1 …task.md`) — into
   `$TMPDIR/plan/plan.md`, a directory it created for the purpose. Its own thinking shows the model:
   at minute 29 "Plan path: `factory/runs/T-097/…/plan.md` … I MUST write §1–§9 NOW", and at minute 57
   "I'll write the final plan now from the draft". The result-path write was deferred to the end, and
   the end is the one moment a timeout always removes. Nothing forced it: the guard's only refusal in
   either session is `/tmp/dbg.zig: Read-only file system`, and the worktree run dir is on the
   `--allow` list, so the write was always available.
2. **Writing to the wrong path disabled every mechanism that exists to save a plan.** Because the
   result file never existed, `plan_complete` never fired (so no early stop at DONE_GRACE_S, and both
   attempts burned the full 5,400 s of *improvement* time they no longer needed), no
   `plan-attempt-1.md` was kept to fall back on, `plan_problems` recorded `null`, and
   `iterate.sh:190` (`rm -rf "$AGENT_TMPDIR"`) deleted the 463-line plan, the compiling `weights.zig`
   and the 48-layer probe together. `timeouts: 2` is the only trace, and it reads as "too slow".
3. **The retry note was followed in letter and missed in fact.** Attempt 2 was told "Write the file
   first, then refine it", opened the draft at minute 1 (`wc -l plan/plan.md` → 463), read its head,
   and went back to the scratch tree for the remaining 89 minutes. A draft plus a note is not a write.
4. **Context ran out again**: 5 `compaction` entries in attempt 1, 4 in attempt 2 — the same signal
   T-096's retro named, and this task is bigger than T-096's by the contract's own measure. `task.md`
   names six structs (DeltaNet mixer, attention mixer, FFN with router/expert stacks/shared expert
   and gate, two hyper-connection mixes, PLE) plus model-level `token_embd`/`output`/`hc_head_*`, an
   error-naming contract, and a real-model probe; attempt 1's single file passed 700 lines. The
   ~300-line split signal was in `task.md` and was never read as a split; no `NEEDS_GUIDANCE` was
   written, so the human's only input is the bare `the planner produced no plan` in
   `factory/questions/T-097.md`.
5. **The task rests on a change that never landed.** Its text says "check their shapes against the
   T-096 config", and T-096 failed the same way six hours earlier, so `Config` does not hold the
   per-layer fields T-097 binds against. The planner resolved this on its own (it worked from the 25
   fields that exist), but the queue gave it an unsatisfiable premise, and both question files are
   still open, so neither task will be re-planned with a human's split.

## Changes made

- `factory/agents/planner.md`, "Wall clock, not difficulty, is what kills a plan" bullet: added
  "**There is no draft copy:** every write and every `cat >>` goes to the path your prompt names,
  never to a `$TMPDIR/plan/plan.md` you mean to copy over at the end", with the reason — only the file
  at the result path arms the orchestrator's early stop, its document checks and its
  `plan-attempt-1.md` fallback. The same path is now explicit in the dictated head command
  (`> <run>/plan.md — the path your prompt names, never a draft under $TMPDIR`). Paid for by
  compressing T-096's four pinned counts into "four hand-written counts". 9,036 → 9,100 words (cap).
  Prevents: another complete plan that the factory cannot see, and with it the timeout, the lost
  fallback and the deleted work.
- `factory/lessons.md`: no change (at its 150-line cap; the rule is planner-only and now sits in the
  planner's prompt).
- `fitness/manifest.json`: no change. No round reached fitness, so nothing was measured to ratchet on.
- Hotspots (`factory/hotspots.sh report . 20`): the top of the churn×size table is
  `tests/golden/dense_attn_test.zig`, `hc_mix_test.zig`, `mrope_test.zig`, `router_test.zig`, and the
  coupling table is `build.zig` × `tests/golden/*` and `src/ops.zig` (8 tasks). No `src/model` file
  appears: this failure came from the plan phase, not from a hotspot, so no refactoring is proposed.

## Proposals

1. **Harvest a `$TMPDIR` plan instead of throwing the attempt away** (`factory/iterate.sh`,
   `plan_phase`, ~4 lines, and it subsumes T-096 proposal 2). When the plan phase ends with no
   `plan.md` but a `plan*.md` exists under `$AGENT_TMPDIR`: copy the largest to the result path, note
   it in `orchestrator.md` (so `plan_problems` and the `plan-attempt-1.md` fallback work over it), and
   stop deleting that `$TMPDIR` on a failed plan phase. T-096 and T-097 each ended with 10,8xx s of
   work — a 463-line plan, a compiling 700-line `weights.zig`, a green 48-layer probe — removed by
   `iterate.sh:190`. It reuses the shared-`$TMPDIR` mechanism that already spans attempts and adds no
   check.
2. **Answer the two open question files, and split both tasks.** `factory/questions/T-096.md` and
   `factory/questions/T-097.md` hold only the bare reason; T-096's split proposal from its own retro
   is still unanswered. For T-097, `task.md` is two tasks: **A** — `src/model/weights.zig` with the FFN
   (router, expert stacks, shared expert, gate) plus one mixer plus model-level `token_embd`/`output`
   (absent `output` ties to `token_embd`), the two-layer synthetic fixture, and the missing/misshaped
   tensor errors; **B** — the second mixer, both hyper-connection mixes and PLE. Queue A only after
   T-096's `Config` fields exist, since the task text binds shapes against them.
3. **Put the lost design decisions into the answer to `factory/questions/T-097.md`** — they exist only
   in the deleted `$TMPDIR` and the session JSONL, and each one cost planner minutes: the real
   checkpoint has **no** `general.vocab_size` key, so the vocabulary count must come from
   `token_embd.weight`'s second dimension; the derived name→shape rule prices 1,223 of 1,224 tensors,
   `per_layer_token_embd.weight` the exception; binding all 48 layers measures ~1.3 ms; and
   `usize_count` is a `no_increase` gate sitting at 0, so the new file may not name `usize` at all.
4. **Still open from T-096 (do not close it): record `compactions` per role in `factory/metrics.jsonl`.**
   This run adds two more data points — 5 compactions in attempt 1, 4 in attempt 2 — and today
   `timeouts: 2` plus `plan_problems: null` is all the journal says about a run that wrote a plan, a
   product file and a passing probe.
