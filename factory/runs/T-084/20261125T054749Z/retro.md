# Retro T-084 — Golden data for gated dense attention, one query token

## Outcome

Approved in 4 rounds (9 files, 1,770 product diff lines, 399 tests, `tests/golden/ops/dense_attn.bin`
307,380 bytes, byte-reproducible under `run.sh`). Two of the four implementer attempts hit the 4,800 s
cap without a report and one attempt changed nothing, so the run spent 14,759 s of implementer wall
clock — roughly two-thirds of it wasted — against 2,687 s of planning and 4,654 s of evaluation.
The product itself is right: round 4's APPROVE verified the acceptance items end to end, and the round's
only nit is one false sentence in the generated README.

## What went well

- One planner attempt, `plan_problems` 0, and a plan that measured the hard facts: the head mapping
  (`ggml_mul_mat` broadcasting), the non-flash branch selection with its `llama-graph.cpp` lines, the
  serve profile's `--kv int8` and its flash consequence, and the `.bin` byte arithmetic — all of which
  round 4 re-verified independently.
- The round-1 evaluator did the work no gate could: it compiled the new generator in a scratch copy and
  found it aborting at three `GGML_ASSERT`s, with the `.bin`, the regenerated README and the whole Zig
  test absent while every gate was green.
- Round 4's evaluator ran the task's acceptance item cheaply (23 s for a full `run.sh` in a copy of
  `tests/` plus `diff -rq` over the generated tree) and caught the README sentence that is false about
  its own set.
- Round 3's implementer fixed all four round-2 gate failures honestly and reported them; round 4's fixed
  the registration and nothing else.

## What went wrong

1. **The plan dictated 184 fenced lines for a change that shipped 1,770, and said so.** Appendix A is 106
   fenced lines of C under a §3 row reading `new, ~430 lines`, with the header sentence "Not compiled in
   this session — §6 steps 1 and 3 compile and run it"; Appendix B is 61 fenced lines under `new, ~330`.
   The shipped files are 739 and 778 lines. So ~1,500 lines of C and Zig were invented by a role with a
   wall clock, which is what the two timeouts are: round 1 reached its generator's first compile at
   second 4,500 and died there, and round 2's attempt 2 produced the invented test file and then failed
   four gates inside that same invented file (`dense_attn_test.zig:519` at 110 columns, 6 vacuous
   asserts, 1 surviving mutant, `fmt_ok` 0). Compare T-077, the same golden-data shape, approved in one
   round with 6,584 fenced appendix lines: length is not the problem, undelegated invention is.
   `plan_problems` reported 0; it has no coverage or compile check for appendices.
2. **The plan's §3 row for `tests/golden/ops_test.zig` was skipped in rounds 2 and 3.** The session of the
   round-2 attempt that hit the cap shows the implementer opening that file at 09:51:51, 37 s before the
   4,800 s kill. Round 3 received a feedback file that begins "The evaluator did not run: fix these
   first" and contains only the fitness table — the round-2 evaluation's numbered items are not in it —
   so the missing registration surfaced only when round 3's evaluator re-derived it. Two rounds, one
   six-line plan snippet (Appendix C).
3. **Nothing in the gate table can see a golden generator.** Round 1 was all-green with `mutants_planted 0`
   (no changed Zig lines) and `tests`, `loc`, `line_length_max`, `assert_density` all unchanged: the diff
   was a `.c` file and `run.sh`, and the generator had never run. The task's own acceptance item ("run.sh
   reproduces every file byte for byte") is measurable in 23 s and is measured by nobody but an evaluator
   who happens to think of it.
4. **Registration of a golden `.bin` has three owners, and the repo's worst hotspot.**
   `hotspots.sh` puts `tests/golden/ops_test.zig` first: 12 of the last 20 merged tasks, 1,385 lines
   changed, score 7,296, coupled to `build.zig` in 8 tasks and to `run.sh`, `sample.zig` and the golden
   README in others. Every new `.bin` needs an `@embedFile`, a length assert, a byte-budget term, README
   needles and a `build.zig` module row by hand, and the README's byte total is a *fourth* copy of a
   number the C generator prints — which is where this run's nit came from ("the eight `.bin` files this
   run writes cost 2,391,716 bytes" is false about the set: `run.sh` writes 21 `.bin` files).
5. **Round 2's attempt 1 ended with a `<tool_call>` written as text** (status 1, 1,233 s, nothing
   changed). Already covered by the implementer's existing "every turn ends in a tool call" guidance; no
   prompt change, and the retry's whole cost was re-reading, not re-planning.
6. The plan's §3 row `build.zig | unchanged` is false in this tree (golden modules are listed by hand at
   `build.zig:77-88`); the implementer added the row anyway and the `registered-files`/`referenced-files`
   gates would have caught it. No change.

## Changes made

- `factory/agents/planner.md` (Guidance, whole-file-appendix bullet): a `.c`/`.h` fence gets `cc -c` with
  `run.sh`'s include flags and `-Werror=implicit-function-declaration` (headers only, seconds) because the
  mutation pass and every Zig gate are blind to C; a §3 `new, ~N lines` row must be matched by a fence of
  that size, so write the file in the scratch tree, compile it there and paste `cat`; never write "not
  compiled in this session"; §6 runs the generator (`bash tests/golden/gen/run.sh`, `wc -c` the `.bin`)
  before any step writes README prose or Zig constants. Prevents: cause 1 (both timeouts, round 2's four
  gate failures) and round 1's never-run generator.
- `factory/agents/implementer.md` (Guidance, new bullet): a golden-data round has no inputs until its
  generator has run standalone; `run.sh` truncates `tests/golden/ops/README.md` before its generator loop,
  so a dying generator damages a committed file — check `git status --short tests/golden/ops/`. Build only
  the graph nodes the record holds (two of round 1's three aborts were in a flash node listing the plan
  never asked for). Prevents: the round-1 shape.
- `factory/agents/implementer.md` (Guidance, new bullet): before reporting, diff §3's file table against
  `git diff --name-only <base>`, and in any round whose feedback starts "The evaluator did not run: fix
  these first", read the last `round-N/evaluation.md` and finish its numbered items too, because a
  failed-gates round's feedback carries only the fitness table. Prevents: cause 2, the rounds-3-and-4 loss.
- `factory/agents/implementer.md` (Guidance): the cap **is** printed in the prompt (`TIMEOUT_IMPLEMENTER_S`
  plus the stop-editing second) — the old line said it was not and told the role to read a clock; and a
  `/* plan §4.1 */` left in a shipped file names a document no reader has (this run's
  `tests/golden/gen/dense_attn.c:157,411`).
- `factory/agents/evaluator.md` (Guidance): on a golden round whose diff is a `.c` generator, a `.bin` and a
  regenerated README, every Zig metric and the mutation pass are unchanged, so a green table proves only
  that the old tree still builds; the evidence is the acceptance item itself — `run.sh` in a `$TMPDIR` copy
  of `tests/` plus `diff -rq`, 23 s warm, never in the worktree because an aborting generator truncates the
  committed README. Prevents: cause 3 costing an evaluator-less round.
- `factory/lessons.md` (same 150 lines, 4 lines rewritten): a count must name the set it counted by a noun
  that covers it — "the eight `.bin` files of this directory" holds, "this run writes" is 21 (T-084's nit);
  sharpens the existing count-over-set lesson rather than adding one.
- `fitness/manifest.json`: unchanged. Every failure in this run was a file nobody registered, a generator
  nobody ran and text nobody measured; no existing threshold had slack that would have caught one, and
  gating `tests` (387 in round 1 against 399 now) would have replaced round 1's valuable evaluation with a
  fitness table and broken every future test-free task.

## Proposals

1. **Fitness function `golden_regen_ok`** (needs a new measurement, so a human call): copy `tests/` to a
   scratch dir, run `bash tests/golden/gen/run.sh`, and gate on `diff -rq` against the committed tree being
   empty. It is the acceptance item of every golden task, it costs 23 s once the ggml objects are cached
   (measured this run), and it would have failed round 1's gate table instead of letting a generator that
   aborts at three `GGML_ASSERT`s pass every gate. Gate as `golden_regen_ok == 1`, first value 1.
2. **`plan_problems` coverage check** (analyzer/iterate.sh feature): flag a §3 row of `new, ~N lines` whose
   appendix fence holds under, say, N/2 lines, and flag any plan containing the words "not compiled". T-084's
   plan scored `plan_problems: 0` with 184 dictated lines against 1,770 shipped. The comparison task (T-077,
   6,584 fenced lines, one round) shows the threshold is cheap to meet.
3. **`iterate.sh` `fitness_step`: carry the previous round's open evaluation items into a failed-gates
   feedback**, the way `empty_round_feedback` already quotes the last evaluation. One-line change; it is the
   whole cause of round 3 repeating round 2's miss and of round 4 existing at all.
4. **Backlog task: one owner for the golden op set** (the refactoring the hotspot data asks for). Today a
   new `.bin` must be written into `tests/golden/gen/run.sh`, `build.zig`'s module list,
   `tests/golden/sample.zig` (its `op_id`), `tests/golden/ops_test.zig` (embed, length assert, byte total,
   README needles) and the byte total in `tests/golden/ops/README.md` (printed by `gen/gdn_step.c:396` as the
   string literal `"2 391 716 bytes"`). Put the op list in one table — a `tests/golden/ops/ops.zig` (or a generated list `run.sh`
   emits) holding name, `op_id` and expected byte length, consumed by `ops_test.zig` in a loop, with the
   README's total computed by the generator from the same table. That removes the `ops_test.zig`/`build.zig`
   registration churn (12 of 20 tasks, score 7,296), makes this task's four-round failure impossible, and
   kills the third and fourth copies of `2_391_716`.
5. No task for the nit: closing this run copies "the eight `.bin` files this run writes cost 2,391,716
   bytes" in `tests/golden/ops/README.md` into the nits backlog task, as usual.
