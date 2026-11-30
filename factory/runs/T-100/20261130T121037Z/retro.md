# Retro for T-100: The MoE FFN for one token (20261130T121037Z)

## Outcome

The planner read the entry, built the port's inputs, and answered `NEEDS_GUIDANCE` after 1 083 s of
one attempt: the acceptance clause "the experts chosen for layer 0 at position 0 equal the
reference's routing dump, given the reference's residual as input" cannot hold, because the M3
capture holds no layer's FFN input. No round ran and nothing in the tree changed;
`factory/questions/T-100.md` holds three numbered questions with a recommendation each, and
`BACKLOG.md` stamps T-100 `status: blocked`.

## What went well

The block is real, and this retro verified it independently of the report:
`fitness/holistic/m3/dump/dump.cpp:37-38` captures only `hc_init`, `l_last-`, `ffn_moe_topk-`,
`ffn_moe_weights*` and `result_output`, and `fitness/holistic/m3/README.md`'s file table says the
same — `hc_init.bin` is the residual *before* layer 0 and `l_last-N.bin` is *after* layer N, so no
captured tensor is layer 0's FFN input. The planner found it by running the clause's own command:
`$TMPDIR/routing_probe.zig`, built on the product's `gguf/model_files.zig`, `model/weights.zig`
`bind_layer(0)`, `ops/matvec.zig` and `ops/router.zig`, printed 0 of 10 matching slots, and it
explained why no rescaling of `hc_init` can change that (top-k over 512 logits is rank-only, and the
dump's weights are peaked at 0.269 while `hc_init`'s sit within 0.0025 of one tenth). That is the
T-115 rule ("run every acceptance clause's own command at the base") doing its job: T-026's block was
a confabulation, T-115's and this one are measurements. The orchestrator's 902 s nudge worked — the
file was on disk at 1 083 s with the probe's output pasted, and `plan_problems: null` is correct for
a `NEEDS_GUIDANCE` first line.

## What went wrong

- **The recommended answer to Q1 names a pin the implementer cannot build.** It says our ten ids and
  weights for `hc_init.bin`'s first stream would be "printed by `app forward` and byte-pinned in a
  test". AGENTS.md: "Tests never read the real model"; the reference is outside the repository and
  "must never be copied into it"; and the planner's own §3 allows only `src/ tests/ bench/ build.zig
  build.zig.zon`. The mechanism that does exist is the holistic one — `fitness/holistic/*.expected`
  plus a `run.sh` row, which the humans own (T-127's entry: "Once this lands, the humans pin the
  `--metadata` output as a second holistic file"). Root cause: a blocked report's recommendation is
  written under planning pressure, not under the implementer's constraints, and a human "yes" would
  have turned it into a plan that fails at its own §3 or at evaluation. Cost would have been a round,
  on top of the block.
- **Two of the three questions are not blockers.** Q2 is contingent on Q1, and Q3 (what the new
  `app forward` line prints) is a choice the task leaves open and §2 Assumptions exists for — it
  even has the answer the planner prefers. It cost nothing this run because Q1 blocks anyway, but a
  questions file that mixes one blocker with two preferences is a slower human reply, and T-115's
  retro already named the separation as the thing to do. Not changed: the defect above is the one
  that can cost a round.
- Not a role failure and not infrastructure: 1 attempt, 0 stalls, 0 timeouts, 0 compactions, 0 path
  violations. The upstream cause of the block is human-owned task text — the acceptance clause was
  written from `qwen4exp.cpp`'s graph, not from the capture's file table, which already says what was
  and was not captured. That is a `BACKLOG.md` fix, not a prompt fix.

## Changes made

- `factory/agents/planner.md`, "Write the plan early, on disk, in pieces": one new bullet — a block is
  a handover (the re-queued attempt gets a fresh `$TMPDIR`, `tmp/planner-<id>-<stamp>`, and re-derives
  any probe that was not left in the file), and every recommended answer is a mini-plan checked
  against the rules the implementer works under, with T-100's "byte-pinned in a test" as the example.
  Prevents: a human "yes" producing a plan whose pin lives outside the paths the implementer may
  write, and a next attempt spending minutes re-deriving Zig 0.17's `std.Io.Dir.cwd().readFileAlloc`
  to re-measure what this one already measured. Four long example clauses elsewhere in the same
  section were compressed to stay inside the 4 000-word cap (3 989 now).
- `factory/lessons.md`: unchanged — the rule is planner-specific and the file is at 1 796/1 800.
- `fitness/manifest.json`: unchanged. No round reached fitness, so there is no measured value to
  ratchet.

## Proposals

1. **Answer `factory/questions/T-100.md`, and fix T-100's acceptance clause in the same edit.**
   Q1: yes to the recommended shape, but the ten ids and weights are *not* a `tests/` pin — either
   move the equality to T-102 as recommended and leave T-100's real-model clause as a probe the plan
   pastes, or make it a holistic pin (a new `fitness/holistic/forward*.expected` written by the
   humans). Q2: no re-capture — an hour of model reads and a new `SHA256SUMS`, whose current digest
   `fitness/holistic/m3/README.md` pins by sha256, for a check T-102 makes without a new capture.
   Q3: any new `app forward` line should fit the checkpoint shape the file's own tests pin
   (`src/cli/forward.zig:253` `input max_abs 0e0 rel_l2 0e0 / layer 0 missing / logits missing`),
   not a new `ffn <N> route <id> x 10` grammar. Whichever way Q1 goes, re-word the clause to name a
   file the capture actually holds: `hc_init.bin` is layer 0's *input residual*, not its FFN input,
   and the table in `fitness/holistic/m3/README.md` is the source for that.
2. **Add a holistic `forward_check` fitness function** (advisory first, gate once T-102 gives it
   layer lines). `grep -c 'forward' fitness/run.sh` is 0: `app forward --check`, T-099's whole
   layer-by-layer comparison with the reference, is run by no fitness function today, so every round
   from here to T-102 can break it and no gate will say so. It is also the natural home for proposal 1's
   routing pin — the analyzer already has the shape in `inspect_real` (`fitness/run.sh:95-127`):
   build, run with a timeout, `cmp` with an expected file, diff to `$work/*.md`.
3. **Process, for the next M3 entry:** an acceptance clause that compares against the reference
   should quote a file from `fitness/holistic/m3/README.md`'s table. Every M3 task text
   (`grep -n 'fitness/holistic/m3' BACKLOG.md`) can be checked against that table in one reading;
   T-100's clause was the one that did not.
4. **No hotspot task from this run.** `factory/hotspots.sh report . 20` leads with
   `src/model/testing.zig` and `src/model/config.zig` (T-132 just split the latter) and puts
   `src/model/weights.zig` at 5 tasks/1 390 lines, which is where T-100..T-103's expert-row reading
   lands — but that churn is already tracked (T-109 proposal 2, T-120 done), and this run's trouble
   was a missing reference artifact, not a file that resists change.
