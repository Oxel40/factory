# Retro — T-022 (Kill or explain every surviving mutant in M0), approved after 2 rounds

## Outcome

Nine new test blocks plus one fixture change moved the whole-tree mutation run from 178/214
killed with 36 survivors to **200/218 killed, 18 survivors**, every one listed with a verdict, and
no product line changed (`Fixture`, one `build_fixture` line, two byte-map guards in test helpers).
Round 1 produced exactly that source and passed all 18 gates, but a single out-of-path write
failed the round: the evaluator never ran, and round 2 changed no source line at all
(`git diff c777ed6 -- src` empty).

## What went well

- **The evaluator ran the mutation tool itself** (the standing lesson): 529 s, 231 generated / 218
  planted / 200 killed / 18 survived / 13 invalid — the *same* survivor set as the implementer's
  independent run. Two runs that agree is a cross-check, not one claim.
- Equivalence claims were checked, not accepted: `builder.zig:259` (extra round writes
  `@min(chunk, count-done) = 0`), `file.zig:162` (`size >= 1` two lines above), `tensor_info.zig:130`
  (the two conditions are disjoint by the loop invariant). Plus 4 hand-planted mutants the tool
  cannot plant, 4/4 killed — including deleting the plan's new `replaced_key2` write line, which
  proves the new fixture field is live scaffolding, not inert.
- Boundary numbers were measured, not mental: `288`, `1184`, `1248`, `542_551_296_285_575_047`,
  `18_446_744_073_709_551_598` all held in the tree and in the evaluator's re-check. Both
  deviations (T9 through `general.architecture` with the padding window left on *both* sides; T10
  breaking `attention.head_count_kv` because the fixture's head count is 24, not the plan's 32)
  used the plan's own escape clauses, were reported, and were approved as improvements.
- No gaming: `vacuous_asserts` unmoved at 9, `fn_lines_max` 40, `assert_density` 2.476 unchanged,
  no function split, and the extra cases sat *inside* named tests rather than inflating the count.

## What went wrong

1. **The plan assigned the implementer a file it may not write.** §3's Files table listed
   `factory/runs/T-022/<stamp>/report.md` ("implementer, not this plan") and step 10 ordered it —
   contradicting the plan's own §9 ("no changes to `factory/`") and the implementer's contract. The
   implementer needed somewhere for the per-mutant verdicts and put them in the run's
   `orchestrator.md`; `enforce_paths` reverted that one line, and `fitness_step` turns *any*
   violation into a failed round — so a task with every gate green lost its evaluator and burned a
   round and ~35 min of implementer time re-verifying an unchanged tree.
2. **Why the report was misfiled in the first place: round 1 was already dying.** Plan step 9
   ordered a whole-tree `fitness/mutate.sh` run (~500 s). `agent_watch` stops an implementer after
   900 s of an unchanged worktree diff (status 3 = stall, the only stall in 13 rows of
   `metrics.jsonl`), and a mutation pass writes no files by design. The lessons already ban giving
   the implementer mutant runs (T-009: "the slowest implement"); the rule's *reason* was cost, so a
   "mutation-killing" task re-added one and paid with the round's report.
3. **The `fitness-prediction` block invented metrics.** Keys `loc_src`, `mutants_total`,
   `mutants_killed`, `mutants_surviving`, `invalid` are not analyzer metrics → `plan_actual` null
   for five keys; and `tests: 227` contradicts its own §8 ("9 tests added", 114 → 123), off by 104.
   Every other task's block used manifest metric names and landed within a line or two, so this
   task's plan-vs-actual signal is the only worthless one.
4. **The mutation number is measured and recorded nowhere.** Three full-tree runs in this one task
   (planner baseline 505 s, implementer 466 s, evaluator 529 s — ~25 of the 112 wall-clock minutes)
   and the manifest's `mutation-score` row prints `-` in every fitness table, because `run_fitness`
   never sets `FITNESS_MUTATION_BASE`. Third task this has been noted; it needs a code change, so
   it is a proposal, not a ratchet.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/agents/planner.md` | New bullet: never put a whole-tree mutation run in §6 Steps (≈500 s with an unchanged diff = the 900 s stall watchdog, status 3) and never name a report file for the implementer outside its own `round-N/implementer.md`; T-022's step 9 + §3 named both. | Round 1's missing report, the reverted `orchestrator.md`, the skipped evaluator, the wasted round. |
| `factory/agents/planner.md` | New bullet: `fitness-prediction` keys are the `metric` names in `fitness/manifest.json` (`loc`, not `loc_src`); mutant counts are not analyzer metrics, they belong in §Tests; numbers come from the scratch run and may not contradict §8. | Another task recorded with null/wrong predictions. |
| `factory/agents/implementer.md` | New bullet: the report goes at the path the prompt names and nowhere else; a plan naming another report path is wrong about the allowed paths; verdict lists belong in the round report. Extended the "the evaluator runs mutants" bullet with T-022's step 9 and its stall consequence. | The same fault from the implementer's side — one write outside the reviewed paths fails a green round. |
| `fitness/manifest.json` | **Unchanged.** Every gateable metric is already at its floor (`dependencies`, `parse_errors`, `todo_count`, `recursive_fns`, `unbounded_loops`, `swallowed_errors`, `usize_count` = 0), the rest are `fixed`, `vacuous_asserts` (9) cannot yet gate at `<= 0`, and the analyzer emits no mutation metric — a mutation gate needs code, not a threshold. | n/a |
| `factory/lessons.md` | Unchanged (128/150 lines) — both faults are role-specific and went into the role's own Guidance. | n/a |

## Proposals

1. **Make `mutation-score` real** (`factory/lib.sh`): `run_fitness` runs `env -i` and never sets
   `FITNESS_MUTATION_BASE`, so the row prints `-` and no `fitness/history.jsonl` entry carries the
   number, while three ~500 s mutation runs happen per task regardless. Set it to the task's base
   revision, and make `agent_watch` not read a long foreground measurement as a stall (reset
   `stable_since` while the child has a running command, or raise `STALL_S`). Then the retro can
   ratchet the score, which is the trend this task was about.
2. **Do not let a non-product path violation suppress the evaluator.** T-022 round 1: all gates
   green, `src/` correct, the only violation a journal file → `first_round_fitness_pass: false` and
   a whole round with an empty diff. Suggest: revert + note + continue, and fail the round only for
   violations under `src/ tests/ bench/ build.zig`; likewise run the evaluator when an implementer
   stalls with a compiling diff instead of consuming a round.
3. **Backlog task, asked for by both the plan (§9) and the implementer:** "open a two-shard model
   built by `gguf_builder` from a temp directory". 9–11 of the 18 remaining survivors sit in
   `open`/`open_shard` (mmap options, path ceiling, the sibling-opening loop, `allow_directory`),
   and per the evaluator's nit 1 three of them need only an `std.Io` and *no file on disk*, so the
   cheap part is small.
4. **`main.zig:230` (`argv.len == 0`) is a permanent survivor** until `main` gains a testable front
   (`run(io, args)`) — a product change this task forbade. Human call: accept the survivor in every
   future mutation run, or schedule the split.
