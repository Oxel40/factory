# Retro: T-109 — One `Config.validate` that every consumer of a `Config` can rely on

## Outcome

Approved in one round, first_round_fitness_pass, no revise, no stall, no timeout, no path violation, one
planner attempt, all three appendices applied (`plan_files_applied: 3`). 478 product diff lines over
`src/model/config.zig`, `src/model/config_test.zig`, `src/model/weights.zig` and
`tests/equivalent_mutants.jsonl`; 19 mutants planted, 18 killed, 1 claimed equivalent and accepted.
The whole signal left is the evaluation's two nits — both false sentences, from two different hands —
and its Notes.

## What went well

- The plan was measurable code: its three whole-file appendices were applied verbatim and its §6
  `wc -l` predictions match their fences exactly (609 / 1520 / 1533).
- The implementer ran an eight-comment audit over plan-dictated prose and every one of its seven
  rewrites is true — the evaluator re-checked each against the `plan.md` line it replaced. That is the
  shape the lessons ask for, done at scale, in the round it was asked.
- Deviation 1 is load-bearing and measured: deleting the `if (config.ple.head_count != 0)` marker in
  `derived()` fails `a config with no PLE heads binds no per-layer table`, and the plan's unconditional
  pricing really does regress a model with no `qwen4exp.ple.layers` key. Deviation 2 (the fixture set to
  what `read_ple` actually returns) is what exposed it — a stronger fixture finding a plan bug.
- The mutation pass reached the change (19 planted, 0 invalid), and the evaluator's five hand plants —
  a guard *reorder*, three deleted calls, the marker guard — all died. Those are the plants the
  operators cannot reach, and they are what proves the new tests pin an order rather than a presence.
- `validate` is now the one place the relations live, and both T-097 nits (`ple_dim`,
  `ple_conv_kernel` priced with a bare `@intCast`) closed inside this task, as the acceptance asked.

## What went wrong

1. **Nit 1 is the plan's, and the plan refutes it.** `config_test.zig:1271`
   (`config.ple.heads_per_ngram = 3; // the count `read_ple` would derive 6 heads from`) is
   `plan.md:2164` copied verbatim. The same plan's Appendix A pastes `check_ple_counts` deriving
   `(ngram_size - 1) * heads_per_ngram` (`config.zig:478`), so at that fixture's `ngram_size = 4` the
   derive is 9, not the 6 the helper sets two lines below. Why: the planner checks a dictated comment
   against the text around it, and a fixture comment two appendices away from the formula it invokes
   never gets the formula evaluated on the fixture's own literals. No scratch copy would have been
   needed — the plan holds both sides.
2. **Nit 2 is the implementer's, and it is the *reason*, not the claim.**
   `tests/equivalent_mutants.jsonl:22` says "`ple_rows_min` seeds least to `maxInt(u64)`" where
   `weights.zig:697` is `var least: u64 = 0;`. The equivalence is real and was accepted — but the
   argument that makes it equivalent (a running-max write of an equal value writes what is already
   there) is stated correctly by an earlier claim in the same file, so this one was reasoned from the
   bound instead of read from the line, and a false premise shipped into a file the next task and
   /steer read.
3. **A deviation reason carried an invented number.** Deviation 3 justified dropping the plan's
   `@intCast` with "`derived` measures 74 lines and `fn_lines_max` fails at `<= 70`". Measured by the
   evaluator on both variants: `fn_lines_max` is 69 either way; the break is `line_length_max` 101, the
   `dimension_range(@intCast(…))` call at indent 12 with `zig fmt` wrapping nothing. The deviation was
   right for a reason the report did not give, and `derived()` now sits at 69 of the fixed 70-line cap.
4. **§9 forbade the file the task's acceptance and the mutation gate both need.** `plan.md` §9 says
   "`tests/` … untouched"; the plan's own task text lists `tests/equivalent_mutants.jsonl`, and
   `no-surviving-mutants` requires a claim written there. This is the second run (T-106 forced the same
   deviation); this time the implementer appended the line *without listing a deviation*, so only the
   evaluator noticed, and what it corrected was the plan sentence, not the tree.
5. **Three hand-counted numbers in one plan.** §6 step 3 predicts `grep -c '^test '
   src/model/config_test.zig -> 42` (`plan.md:160`) for a fence holding 53 and a shipped tree holding
   53; §7's header says "13 new tests in `config_test.zig`" where its list and fence hold 12 (Deviation
   6). The `wc -l` sides were measured; the count sides were arithmetic. Downstream paid an audit of
   each.
6. Two product gaps the Notes name, neither a factory fault (they are Proposals): `validate` still does
   not check the derived relation `head_count == (ngram_size - 1) * heads_per_ngram`, and the public
   `check_ple_head_ranges` opens with `assert(ple.head_count <= ple.head_offsets.len)`
   (`config.zig:401`) — a caller that skips `validate` meets the panic this task exists to end.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner, "a comment the plan dictates is a claim") | The list of plan-refuted shapes grows from eight to nine: a **producer's own arithmetic** claim — a comment saying a fixture is what some producer would build is refuted by that producer's formula, which the plan pastes in another appendix (T-109's `derive 6 heads` against `(ngram_size - 1) * heads_per_ngram` = 9). | Nit 1, and every fixture comment that claims to be a producer's output. |
| `factory/lessons.md` (Planner, §6 `Check:` predictions) | Where a file has a whole-file appendix, that fence *is* the tree for a text check: grep it. Names T-109's exact match on `wc -l` (609/1520/1533) beside its hand-computed `grep -c '^test ' -> 42` against a fence of 53. | A §6 check the implementer cannot satisfy and must stop to arbitrate. |
| `factory/lessons.md` (Planner, §9 exclusions) | Made prescriptive: write "`tests/**` except `tests/equivalent_mutants.jsonl`, where a claimed-equivalent mutant line may be appended", naming the T-106 and T-109 recurrences. | A §9 that outlaws the file the mutation gate requires. |
| `factory/lessons.md` (Implementer) | A claimed-equivalent mutant's *reason* is graded like its JSON: every fact about the code comes from the line that writes it (`maxInt(u64)` vs `var least: u64 = 0;`), and a number in `Deviations` is a command run on both variants, never an impression (the 74-line claim; measured 69 and `line_length_max` 101). | Nit 2's false premise shipping into a file later tasks read; a deviation justified by a number no tool printed. |
| `factory/agents/retro.md` (Guidance) | When a report calls one of the plan's counts wrong, count it in the appendix fence first — that awk is the check, and the missing `plan_problems` rule over it is a Proposal, not a lesson. | The retro repeating an audit it can do in one command. |

No `fitness/manifest.json` change: every threshold this run sits near is `fixed` (function length, line
length, assertion density) or temporal, and `citations_bad` is 9 in the tree, so nothing current could
tighten with margin. T-110, already accepted by the humans, is what lets that one gate at 0.

## Proposals

1. **Backlog: check the derived relation in `validate`.** `head_count == (ngram_size - 1) *
   heads_per_ngram` is unchecked, so a hand-built `Config` may carry an inconsistent pair — this run's
   own baseline fixture does, harmlessly, because `weights.zig` walks `head_count` and
   `src/ops/ple_rows.zig:88-89` re-derives its own count. T-100…T-103 index arrays by these counts, so
   settle it before them. (From the evaluation's Notes; §9 of the plan put `check_ple_counts` out of
   scope, so no role could close it.)
2. **Backlog: `check_ple_head_ranges` is `pub` and preconditions on an `assert`**
   (`src/model/config.zig:401`): a caller that reaches it without `validate` meets `index out of
   bounds`, the exact class T-109 exists to end. Answer an error, or take it off the public surface.
   (From the implementer's Concerns.)
3. **`plan_problems` rule over the plan's own text counts.** For a whole-file appendix, compare the
   fence to what the plan says about it: `wc -l` of the fence against the heading's "(whole file, N
   lines)", and `grep -c` of every pattern a §6/§7 `Check:` quotes over that same fence. T-109's three
   `wc -l` matched and its test count did not, so one rule sees both; it needs no new product metric
   and no new analyzer measurement.
4. **Hotspots: no new refactor task from this run.** `src/model/config.zig` is down to 612 lines
   because T-108 moved its fixtures out (it was the #1 hotspot at 2 383). `src/model/weights.zig` is now
   #3 (2 tasks, 1 611 lines changed) and its `derived()` sits at **69 lines against the fixed 70-line
   cap**, so the next consumer task that prices one more tensor breaks a gate no agent may tune. That is
   evidence for the split the T-108 retro already proposed (its proposal 2), not a new task.
5. Optional, low value: the evaluator's Notes record that `validate`'s three postcondition asserts
   (`config.zig:570-572`) restate the guards a few lines above and deleting all three leaves `zig build
   test` exit 0 — a family `vacuous_asserts` cannot see. It is the house pattern and TigerStyle's own
   example, so if it is ever measured it must be advisory, never a gate.

The two nits need no decision here: they carry into the nits backlog of their own.
