# Retro T-139 — `softmax.zig`: softmax's `@exp` versus `expf`, measured and gated

## Outcome

The product was right in both rounds and is now merged (`0389688`, `tests` 973, `loc` 21 547,
`mutation_score` 46/46, `citations_bad` 0, `gates_failing` 0 in round 1 and round 2), but the loop
recorded the run **Blocked (the evaluator needs guidance)**. Round 1 was Approved with one nit whose
second bullet ordered a README edit resting on a number nobody measured ("Zig `@exp` ≈200 ulp versus
glibc `expf` ≈800 ulp"); round 2 — which had already disproved that number with five commands —
reported Approved implementation, Blocked verdict, because its only open item was that false bullet.
3 082 s and two full role sessions bought a sentence that was never written.

## What went well

- The plan measured its own subject and the prediction was exact: `plan_prediction` and
  `plan_actual` agree on all seven entries (`tests` 973, `loc` 21 547, `asserts` 2 351,
  `assert_density` 2.315, `functions` 1 056, `mutation_score` 46, `line_citations` 0),
  `plan_files_applied: 3` of 3, `plan_problems: 0`.
- Round 1's implementer met every gate (`mutation_score` 1.0, 46/46, 0 equivalent claims) and, under
  a directive it could not verify, chose correctly: it measured its own branch (`@exp` 274 ulp Debug,
  240 ulp ReleaseSafe, pinned by equality at 240), left the 31-line `## ULP reference` block in place
  rather than add a misleading tail, and wrote the conflict into Deviations instead of inventing a
  number ("the one input that would settle it — a `@exp`-versus-C-libm sweep of this session's
  `@expf` — is the one input this session cannot run"). It also kept `expf` referenced with `_ = &expf;`
  so the mutation pass could reach the new prong.
- Round 2's evaluator measured rather than obeyed. It ran the plan's own Appendix D tooling
  (`/tmp/t138r2sweep/exp_sweep.c`, `ulp.c`) across all four f32 softmax inputs, both branches and both
  release modes; found `zig_f32_exp_vs_glibc_expf | 100` in this task's own `plan.md:226` and the same
  100 in the committed `ops/README.md:92` table T-118 merged; planted the one mutant the tool cannot
  move (`+ 0.0f` on the expf prong at `src/ops/softmax.zig:316` = 118 + 198, exactly) and it died;
  46/46 with 0 surviving.
- Nothing regressed: `fmt_ok`, `line-length`, `line_citations` 0, `citations_bad` 0, `referenced-files`,
  `registered-files`, both test gates, 42→44 tests.

## What went wrong

1. **`## Nits` is an authoring channel with no measurement duty and a compulsion attached.** Round 1's
   evaluator wrote an imperative with numbers it had not measured, in the same section where it
   reproduced the ulp table it *had* measured, and its own text shows it knew the check was cheap: "it
   is the one thing here that could mislead a reader, and it is a fact question… easy to check." That
   bullet then drove a whole round: the implementer's 1 838 s was spent on the other bullet, and the
   round-2 implementer's 1 718 s changed 19 lines with nothing left to fix. The same shape as T-083's
   "restore 102" nit — that run's retro put the fix under Proposals, and nothing was built.
2. **The correction was in the journal the evaluator read.** `plan.md:226` prints
   `zig_f32_exp_vs_glibc_expf | 100` (a C-versus-Zig comparison over 65 536 inputs), the merged README
   table says 100, and `ops/README.md`'s `## ULP reference` says 100. A nit that contradicts a measured
   value in the plan of the task being judged is the one nit class a machine can catch; there is no
   such check, and round 1's evaluation contains no measurement of it — it offers a citation to
   `fitness/run.sh:138-142` instead of a command output.
3. **A Blocked verdict cannot be separated from an unapproved product.** The blocked branch in
   `iterate.sh` records the outcome, increments the round and re-asks: there is no path that says
   "approve the code, escalate the fact question." So the loop spent 3 549 s of role time on a round
   whose product was already approved twice, and it ended where it started — the `## ULP reference`
   section stands, T-118's 31 lines are untouched, and the merged tree is the tree round 1 approved.
   `BACKLOG.md:999` now reads `The task is done. Two deviations, both plan-side…` under a Blocked round.
4. **`nits_followup` will make a human do the false edit.** The mechanism copies `## Nits` bullets
   verbatim into a `Follow up the evaluator nits from T-NNN` backlog task — that is what `BACKLOG.md`
   now holds for T-138, including its "the plan's Appendix D … measured it" framing. As built, T-139
   will contribute a task whose entire job is to insert a false sentence into `ops/README.md`.
5. **`citations_bad` stayed 0 by luck of phrasing.** The proposed tail cites `gemma3_mlp_down_proj_lw`
   and `gemma3_mlp_down_proj_w`, both real in the tree; the false part is the *cross-language* claim
   (`@exp` against C `expf`), which no checker in the factory can see — the README-needle tests pin the
   block as it is, so the missing 31 lines are protected and the false ones would not have been.

## Changes made

- `factory/lessons.md`, `>All roles >Facts`, new bullet: a fix handed to you by another role — a prior
  run's nit included — is a claim you now author, so measure it before it goes in the tree, with
  T-139's "200 ulp versus the C libm's 800" against a path the next task measured at 100 as the
  example. This is the role-neutral rule that both the round-1 evaluator (author) and the round-2
  implementer (applier) needed; only the latter had it available. Prevents: a false number entering the
  tree through a nit, and a run blocking on it.
- No `fitness/manifest.json` change: this run failed no gate, and the numbers it does move
  (`tests` 973, `mutation_score` 1.0, `citations_bad` 0) are already at their thresholds — nothing to
  ratchet with margin. No `factory/agents/*.md` change: the failure was not a role's knowledge but the
  verdict mechanism and a missing checker, both human-owned (`factory/prompt-orchestrator.md` is not in
  my write set). `factory/lessons.md` stayed within its word limit (1 799) by merging two `>Facts`
  bullets and deleting the `zig fmt` line, which the fixed `line-length` gate already enforces.

## Proposals

1. **`nits_followup`: measure every number in a nit before it becomes a task, and flag the ones that
   contradict the task's own plan.** Cheapest form: for each `## Nits` bullet containing a digit, run
   `grep -F` of the quoted literal over `plan.md` and `fitness/summary.json` of the same run, and mark
   the bullet `unverified` when nothing matches. Today T-138's nit task is in `BACKLOG.md` with the
   same defect T-083's "restore 102" nit had, so a human's batch will contain at least two false
   sentences.
2. **Add a `nits_bad`-style checker to `plan_problems`/`fitness`: a fact claim in a *report*, not in the
   tree, that contradicts a measured value in the plan's own tables or a gate's output.** Concretely,
   round 1's evaluation says "≈200 ulp" for `@exp` while `plan.md:226` prints
   `zig_f32_exp_vs_glibc_expf | 100`; that comparison costs one grep pair at the run directory, and
   `metrics.jsonl` already carries both artifacts. Without it this recurs on every golden-README and
   ulp-shaped task, which is what my Guidance says has already happened four times.
3. **Give the loop a verdict that separates the product from the question.** When a round reports an
   Approved implementation with `gates_failing: 0` and blocks only on an unresolvable fact, the run
   should merge the code and open the question under `factory/questions/` — T-139's product is in
   `main` anyway, merged by hand at 05:27, three hours after the loop declared itself blocked; the
   verdict and the tree now disagree (`BACKLOG.md:999` says "The task is done" under a Blocked round).
   Related: today's other blocked run, T-138 (metrics line 107), also ended with an approved-shaped
   round and no gate failing, and its journal at `$FACTORY_STATE/runs/T-138/20261214T022902Z/` has no
   round directories committed — its orchestrator prints its own paths as
   `worktrees/retro-T-139/factory/runs/T-138/...` while `iterate.sh:137` creates `worktrees/$ID`, and
   `worktree_create` deletes whatever already lives at that path. Worth a look for the same reason
   T-158's six `-` rows were: the run was not looking at the tree it thought it was.
4. **Backlog (small, product):** `ops/README.md`'s `## ULP reference` table has no row for softmax,
   although `tests/golden/softmax_test.zig:198` now pins `ulp_at_most=240` and `:209` pins
   `ulp_at_most=50` per branch. T-139's own constraint forbade touching that section, so the follow-up
   is a README row plus the needle in the golden block — say whether that is its own task or folded
   into the next `ops/README.md` sweep (`BACKLOG.md:598`'s nit 1 already edits that block).
