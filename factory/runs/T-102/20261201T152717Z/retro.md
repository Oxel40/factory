# Retro T-102 — blocked (rounds 3, cap 5)

## What happened

Round 1 ran in the **builder** pipeline (`task.md` has no `plan:` key, so `planner_attempts` and
`planner_seconds` are null and `implementer_attempts: 2` counts rounds 2 and 3). The builder
session opened 15:27:27 and was killed at the 7 200 s cap at 17:27:41 **with no report committed**:
its plan landed at 15:46:19 (1 132 s, well inside the third its prompt asks for), and its last edit
came at 17:23:37 — **1 570 s past the `Stop editing by T+5400s` line in its own prompt**, which it
had acknowledged aloud ("I'm at 5400 s … stopping edits now") and then ignored for another 26
minutes of `edit`s in `src/cli/forward.zig`. It ran `mutate.sh` at second 6 242, got the survivor
list ~130 s later, read it, and fixed none of it. Round 1's tree (`git show 9ce71e4 --stat`):
`src/model/layer.zig` +637 of which **511 lines before the first `test`**, `src/cli/forward.zig`
+532/−320, `src/model/reference.zig` +295 — and **no `src/model/layer_test.zig`**, the file its own
plan §3 and §4 name. The round then measured: one gate failing (`no-surviving-mutants`, 52 of 62
killed, 10 survivors), so no evaluator ran and round 2 spent its whole budget on those ten.
Rounds 2 and 3 were clean work: round 2 killed 8 and claimed 2 `errdefer` deletions (60 of 62), and
round 3 closed 3 of round 2's 4 feedback items, added 5 tests (661 → 666) and lowered
`comment_ratio` 0.305 → 0.302, with 82 mutants generated, 63 planted, 61 killed, 2 claimed and **0
survivors**. The verdict is `NEEDS_GUIDANCE` on two acceptance clauses that no implementation can
pass, and the task is blocked.

## What went well

- The builder's prose plan is real engineering: §4's composition of `Layer`, §5's report table
  pinned by literals, §6's build order, §7's eight mutation risks and §8's measured base table
  (`tests 661`, `mutation-mutants-planted 56`, `line-length 99/0`). Nothing was invented.
- The mutation record ends as well as it can: every survivor of round 1 got a fixture, and the two
  claims are argued (`errdefer gpa.free(expected)` on a failure path no test can reach).
- The evaluator's hand plants are exactly the two the tool cannot reach — the `arch.block_moe == 1 => 4`
  prong (killed) and the zero-expert `hc_pre_scan` (survived) — and it *correctly refused to charge
  the second to this round*: it re-ran that config on the task base, where M2's `route x 0` prints
  fine, so it is a carry item for the next `src/model/weights.zig` task, not a REVISE item.
- It filed the question instead of forcing a verdict, and its Notes separated the two blockers
  cleanly, with the numbers (`layer 0 max_abs 1.3507e-3 rel_l2 1.0236e-2`, the two id lists) that a
  human needs to answer.

## What went wrong

1. **The builder's clock is advice, not a gate.** Its prompt prints `Stop editing by T+5400s`
   (`iterate.sh:1268`) and the guidance already tells it to report unfinished rather than be taken
   at the cap. Nothing makes the line binding, and `agent_watch` (`factory/lib.sh`) has a working
   nudge/resume mechanism (`status=4`, used for planners) that is not armed for the builder. Cost:
   round 2 in full, and 6 gate failures. T-100 died the same way one task earlier (last edit 359 s
   past its deadline), so this is the second builder run in a row to be taken at the cap with no
   report — and `metrics.jsonl` shows none of it: `empty_rounds: 0`, because the diff was large.
2. **The plan deferred a number it was supposed to own.** `task.md` says "the plan states a
   tolerance with the measured numbers"; plan §Design wrote "A tolerance for a layer output is
   **measured below in §8**", and §8 is `Fitness risks` with no tolerance. A plan cannot defer a
   value to after itself: §8 is where the planner measures, and it measured errors for no verdict
   rule. Round 3 then had nothing to judge 1e-3 against, and could only report `NEEDS_GUIDANCE`.
   This run is the third blocked for it: `questions/T-100.md` records the same shape, and the
   tolerance was moved from T-100 to T-102, where it was deferred again.
3. **"exactly the reference's routing dump" has no semantics the arithmetic can meet.** The dump
   holds bf16 logits from another implementation; 130 and 309 are a few ulps apart in 10 logits, so
   *any* implementation with the reference's formulas can rank them either way, and
   `src/cli/forward.zig:526` compares with `std.mem.eql(u32, ids, expected)` — order-sensitive, so
   the pair transposed is a hard `differ`. The round lost on a clause written as if ordering were a
   property of correct arithmetic rather than of bit-identical rounding. Only the humans can say
   whether `top_k` must be a tie-broken order, a set, or a threshold-dependent comparison.
4. **The evaluator told a role to do something it may not do.** Round 2's item 2 ordered the
   implementer to "file `factory/questions/T-102.md` with the number you measured and the verdict
   you want" — a path outside its allowed writes, and the questions file is *the evaluator's own*
   `NEEDS_GUIDANCE` mechanism (`iterate.sh` sets `QUESTION_FILE` from the evaluation). The item was
   unfollowable, so the one number the round most needed went unasked until round 3.
5. **`assert_density` at exactly its floor rewards a bad assert.** Round 2's item 5 had the
   implementer delete four vacuous asserts to get off the `>= 2` floor, and round 3 read `2.000`
   flat — so deleting the assert that panics on a zero-expert layer (`read_route`, whose own doc
   comment says "never when the model says this block has no experts") would have failed a green
   gate. The tree kept an assert that turns a config a file may state into a panic, for a density
   number the manifest marks `fixed`.
6. **Round 1 put its tests in the worst file in the tree.** No `layer_test.zig`; the layer's
   capture fixtures went into `src/cli/forward.zig` (+532/−320 on a 1 986-line file that is the
   tree's worst churn/complexity hotspot — 3 tasks, 2 188 lines changed, churn 729, 50 compound
   statements, max 100 columns). T-103, T-104 and T-105 each add their own layer or head to that
   file, so the cost compounds. 511 non-test lines in one new file is also past the contract's
   ~300-line split trigger, with no `NEEDS_GUIDANCE` question raised for it.

## What to change

### Fitness

Nothing measured this run is ratchetable: nothing merged, so the base tree is unchanged
(`comment_ratio` 0.305 against a 0.315 cap with ~126 lines of headroom, `line_citations` pinned at
100 by `no_increase`, `assert_density` at 2 against a `>= 2` floor, `line-length` and
`assertion-density` `fixed`). The two numbers that moved on the unmerged tree (0.302 ratio, 666
tests) are not the tree's.

### Guidance

- `factory/agents/builder.md`: the clock in the prompt starts at the first turn — `date -u` once,
  add the seconds, and the stop-editing line is a hard stop where the gates, the mutation pass and
  the report come before the next case; `mutate.sh` names every survivor in ~130 s, so it runs when
  `zig build test` is green, not when the work feels finished (T-102 ran it at second 6 242 and
  fixed none of its list). Plus: the `fitness-prediction` fence may not be *empty* either — paste
  the base run's JSON at §8 and re-paste it from the last `run.sh`, or `plan_prediction` is null
  and the plan's numbers are never checked (T-100 and T-102, `plan_problems: 1` apiece).
- `factory/agents/evaluator.md`: every REVISE item and nit is an instruction to a role that may
  write only `src/ tests/ bench/ build.zig build.zig.zon` and its report — never order it to write
  a questions file (that is your own verdict); and an item that orders asserts *deleted* spends the
  `assert_density` margin, so read this round's headroom over the floor first.
- `factory/agents/implementer.md`: when an acceptance clause compares with a capture artifact, its
  command is the whole program — T-102 round 2 pasted a green gate table and never ran
  `app forward --check`, and the evaluator's run of it found the clause failing. (Net −4 words: the
  T-058 rewrite example is folded into the sentence next to it, which already states the rule.)

### Lessons

No change to `factory/lessons.md` (1 789 of 1 800 words): the one product-side mistake — an assert
that panics on a value a caller may hand over — is already there as T-007's lesson, and the
evaluator caught it precisely *because* of it.

### Proposals

1. **Arm the builder's stop-editing deadline as a nudge.** `iterate.sh:1268` computes
   `timeout_s*3/4` and prints it; `agent_watch`/`run_agent` in `factory/lib.sh` can already resume a
   live session (`status=4`, `AGENT_NUDGE_S`). Fire that nudge at the deadline for the builder with
   "stop editing: gates, mutation pass, report — now". Both builder runs (T-100, T-102) were killed
   at 7 200 s with no report, and the round went on measuring an unreported tree; `empty_rounds`
   counts only rounds with no diff, so the trend shows nothing. Either the nudge, or a
   `rounds_without_report` metric.
2. **Answer `factory/questions/T-102.md`, then set M3's tolerances once.** A build task must not
   carry an acceptance clause whose pass threshold is deferred to a later document: `task.md` said
   the plan states the tolerance and the plan postponed it past itself. Two decisions only the
   humans can take: a per-layer `max_abs`/`rel_l2` budget for layers 0–2 that admits bf16 reference
   error (measured: 1.35e-3 / 1.02e-2 for layer 0), and whether "exactly the reference's routing
   dump" means an order, a set, or an order only when the logits differ by more than a stated ulp
   count (the 130/309 pair differs by a few ulps in 10 bf16 logits; `forward.zig:526` compares with
   `std.mem.eql`). Then a backlog task to put that tolerance in `fitness/holistic/m3/README.md`
   before T-103, which will otherwise block the same way.
3. **Backlog task (hotspot-driven): split `src/cli/forward.zig`** — the token walk and its report
   apart from the synthetic model-image and capture fixtures, in the family of T-108, T-120, T-126
   and T-132. At the task base it is 1 986 lines; over the last 10 merged tasks it is the tree's
   worst joint hotspot (3 tasks, 2 188 lines changed, churn 729, 50 compound statements, longest
   function 65 lines, max 100 columns), and T-102's round 1 added 532 lines to it *instead of* the
   `src/model/layer_test.zig` its plan named. T-103, T-104 and T-105 each add to it next.
4. **An assert kept by a density floor.** `assertion-density` is `fixed: true`, so this is yours
   alone: at `2.000` over a `>= 2` floor, deleting an assert that can never fire fails a green gate,
   and in T-102 round 3 that is why the tree keeps `assert(expert_used_count > 0)` in a function
   whose doc comment says it is never called when the model states zero experts — a config a file
   may state, which M2's own report prints (`ffn 0 route x 0`). Either the `vacuous-asserts`
   analyzer learns that class (an assert a guard a few lines above already implies), or the floor
   needs an exemption for asserts a reviewer has called harmful.

### Manifest

No change: nothing in this run merged, so no threshold has new headroom to ratchet, and the two
style limits the run pushed (`comment_ratio`, `assert_density`) are respectively within 0.005 of
its cap and exactly at its floor.
