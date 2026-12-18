# Retro T-146 — A session: the whole model for one token at the next position

## Outcome

Approved in round 3: `src/model/session.zig` (775 lines) now owns every per-sequence state,
`src/cli/forward.zig` shrank 438 lines into it, and the acceptance tests live in
`src/cli/forward_session_test.zig`. Both extra rounds were factory discipline, not product:
round 1 failed `no-surviving-mutants` (3 survivors), round 2 failed `line-length` (105 columns
on a line the round added). One nit merged (a false "one positions" header sentence); the
plan shipped without its `fitness-prediction` block (`plan_problems: 1`, `plan_prediction: null`).

## What went well

- Round 2's deviation — moving `reset()` into `Session.init` so the two unkillable
  `statement-delete` survivors of the CLI call sites became killable at the session level — was
  disclosed, argued from a measured probe (allocator fill `0xAAAAAAAA`), and every claim of it
  verified green by the evaluator's hand plants.
- Round 3's implementer looped `MUTANTS_OFFSET` itself (batches 0/36/61/101, all 128 mutants),
  found 13 survivors the gate's 59-mutant window never plants, killed 2 with targeted tests and
  claimed 11 with reachability reasons; the evaluator planted 8 of 9 claims green.
- The move was audited as a move by three roles independently (byte-identical bodies, `pub`
  stripped), and the real-model forward rows stayed at the base values.

## What went wrong

- Round 1's FAIL traced to window discipline, twice: the mutation pass ran one slice (35 of 127),
  then the implementer edited the tree four more times and did not re-run; the third survivor,
  the `session.zig:622` boundary mutant, sat at an offset no implementer call had planted. The
  implementer's own lesson even said run the pass "once"; the slice-until-last-mutant rule lived
  only in `builder.md`'s guidance. Why no re-run: the report treated the first pass as done work.
- Round 2's FAIL: the implementer skipped the full `run.sh` (self-inflicted time pressure after
  its 620 s mutation pass) and replaced it with a monotonicity argument — "tests count and
  assert-density can only grow". `line-length` is not monotone under added lines, and round 3
  proved `timeout 840 run.sh` fits one call. Ordering failure, not knowledge: the gate numbers
  reported predated the last edits.
- The missing `fitness-prediction` block is T-145 proposal 2 recurring a third time (T-156,
  T-158, T-146 all pair `plan_problems: 1` with `plan_prediction: null`): the document check
  fires at 06:56 and the run proceeds unchanged. The builder's contract and guidance already
  demand the fence in detail, so no prompt fix remains — only the human teeth decision.
- The mutation gate itself is a budget on this diff size: all three rounds printed "51 of 51
  killed … Only the first 59 of 128 ran". On the approved round, half of the diff's mutants were
  never gated by the factory; the pass's completeness rests on the implementer volunteering
  slices. T-104 proposal 2 was done halfway (the slices exist); the unattempted-visibility half
  is open.
- `zig build test` flaked: round 2 saw `failed command:` (test binary, seeded) 2 of ~20 harness
  runs with a green direct run, round 3 attributed panic traces at exit 0 to
  `src/ops/vec_dot_float.zig`'s fork-based panic-refusal helper. Both implementers spent session
  time on it; no role can fix it.
- The merged nit ("sized for one positions", false for every session the CLI opens) is the whole
  residue of the approved tree; existing comment lessons cover it and `nits_followup` carries it.
  No change.

## Changes made

- `factory/lessons.md`, Implementer bullet 1: replaced "run the mutation pass once" with
  slice-with-`MUTANTS_OFFSET`-until-the-last-mutant (prevents round 1's shape: the survivor past
  the implementer's slice), and added "report fitness only from a `run.sh` run after your last
  edit" (prevents round 2's: gates reasoned "can only grow" instead of re-measured). Three
  example clauses were compressed to their task ids (T-145's `build_conv_state_at` citation,
  T-145's `zero_state` nit, T-144's `PositionOutOfOrder`) to stay at the 1800-word limit.
- `factory/agents/*.md`: no change — builder guidance already carries the slice rule, and the
  implementer now gets it through lessons.
- `fitness/manifest.json`: no change — this run ended two gate failures short of any tightening
  margin, and the mutation row is not trustworthy at 128 generated against 59 planted.

## Proposals

1. **Gate the mutation window, not just its survivors** (the open half of T-104 proposal 2).
   Have `run.sh`/`mutate.sh` loop `MUTANTS_OFFSET` to `mutants_generated`, or track and then gate
   `mutants_unattempted = generated − planted − invalid` (all three already printed). T-146: every
   round's gate planted offsets 0–58 of 128; the agent's batches found 13 survivors past it, 2 of
   them killable. Today an approved "no surviving mutants" record covers under half the diff
   unless an agent volunteers the slices.
2. **Give the plan document check teeth — T-145 proposal 2 again, third recurrence.** T-146's
   note `no ```fitness-prediction block` fired and the run proceeded with
   `plan_prediction/actual/off` all null (as in T-156, T-158). Either reject `plan.md` and ask
   its author for one `run.sh` paste when the check fires, or re-run the check on the final
   `plan.md` before the implementer starts.
3. **Stabilize the fork-based panic-refusal test helper in `src/ops/vec_dot_float.zig`.** It
   prints `failed command:` lines and panic traces from an otherwise green `zig build test`
   (T-146 round 2: 2 of ~20 runs, unreproducible; round 3: traces at exit 0). It consumed
   investigation time in both implementer sessions and makes any red `test_ok` ambiguous; worth
   a backlog task.
