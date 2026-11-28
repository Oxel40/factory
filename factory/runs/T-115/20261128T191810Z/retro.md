# Retro for T-115: Comments in the golden test harness, part 1 (the shared harness)

attempt `20261128T191810Z`, base `4e659bf`, approved in 1 round on 2026-11-28.

## Outcome

A comment-only sweep of `tests/golden/{compare,sample,ops_table,framing_test}.zig`: 411 comment-only
lines to 198, every `path:N` citation in comments gone (1 left, in a string literal, by the reworded
acceptance), `line_citations` 123 → 122, `comment_ratio` 0.341 → 0.336, and every file byte-identical
with comments stripped. All gates green in round 1, verdict APPROVE, `## Nits` empty. The only break
was before the code: planner attempt 1 wrote a complete 81 446-byte plan and was rejected for one
`fitness-prediction` key the orchestrator's whitelist does not know.

## What went well

- The human split of the backlog entry (T-115/T-129/T-130, answered 13:05Z after the blocked
  attempt) is what bought the one round: 1 479 base lines and 411 comment lines against T-114's
  4 496 and 995. One planner write, 3 003 s, `plan_files_applied` 4 of 4, and none of T-114's fence
  defects — I `awk`'d all four applied fences and no comment block ends mid-sentence (T-114 had 36).
- Every acceptance clause is an identity check the roles ran themselves: the per-file md5 of the
  comment-stripped file (base = tree) proves "change no code" *and* that the README needle tables
  are untouched; the evaluator first checked no literal in these files holds `//`, so the strip
  cannot hide an edit. It measured deletion rather than reflow — lines carrying a comment fell
  554 → 336, comment *words* 8 054 → 4 542 — which is how a "half the comments" claim is shown.
- The implementer refused three sentences its plan dictated and reported each with the command that
  shows the fence wrong. Those three deviations are the reason the approved tree holds no false line.
- The evaluator did not read the vacuous mutation gate as evidence (0 planted, 3 invalid, all of them
  the tool's own parse failures on comment text) and hand-planted three instead, each shown failing:
  a golden constant bumped, a mask mutation (`bits ^ 0x7FFF_FFFF`) the operator set cannot plant on a
  line the diff never touched, and a `self.rest = progress.rest;` deletion in an
  advance-a-then-validate walk.

## What went wrong

- **The factory rejected a good plan over its own stale key list.** `plan_problems` builds the legal
  prediction keys from `tail -n 1 fitness/history.jsonl | jq '.metrics|keys'` (`iterate.sh:334`), and
  `pub_undocumented` — a manifest metric the humans added as T-114's proposal 4, advisory, first
  recorded when *this* run merged — was in no earlier history row. So predicting a number the round's
  own gate table printed became `fitness-prediction keys that the analyzer does not measure`, and the
  whole plan was retried: `diff plan-attempt-1.md plan.md` is one changed line, the retry 124 s and
  81 KB of plan re-emitted. Why did nothing catch it? No role is told which key names are legal, and
  the message it gets is false about the analyzer. Same shape as T-107's unparseable appendix
  heading: a plan check keyed to data that lags the thing it checks.
- **The plan's fences broke the plan's own rule, three times.** §5 says "everything the sweep keeps is
  the base sentence with whole clauses removed, never reworded", and three of the four whole-file
  fences reworded a kept base sentence into a falsehood: `ops_test.zig` "concatenates them" over three
  embedded goldens of which only `matvec_bin` is ever a `++` operand; `Cases most files of this
  framing hold` with `most` dropped (5 of 6, `dense_attn` holds 3); "the tests walk this table for
  everything" over a table whose ten rows are embedded a second time in four files, each op test
  keeping its own case table. Root cause is the plan's shape, not the prose: in a comment sweep the
  fence *is* the product, so the rule is enforced only when the planner diffs each fence against the
  base text — and this is the fourth run with that shape (T-113's three compressions, T-114's carried
  `hc_dim wide`, T-120's reworded comment), which makes it a checker, not a longer paragraph.
- **The mutation gate cannot measure a comment sweep**, in `tests/golden/` or anywhere: it plants only
  on changed lines, and a comment edit yields mutants that do not compile (3 here, 6 s). Reported
  honestly by both roles, and the identity check stood in for it — but the next eight sweeps will each
  rediscover that `mutation_ok 1 / 0 of 0 killed / limits_ok true` says nothing. Not a role failure.
- Cost of the three plan-authored sentences: zero rounds here, because the implementer checked the
  fences against the base. That is luck-shaped: the same three sentences went unchallenged in T-113 and
  T-120 and cost a round each.

## Changes made

- `factory/lessons.md` (Planner, the fence-diff lesson, not a new one): recorded the recurrence — in a
  sweep the fence *is* the product, and T-115's three false kept sentences were reworded base text
  inside its fences. Prevents: a fifth sweep re-wording a kept sentence while the rule that forbids it
  sits in §5 prose the fences don't obey.
- `fitness/manifest.json` (ratchet, tighten only): `comment-ratio` `<= 0.35` → `<= 0.34`. The tree
  measures 0.336 — 8 550 commented lines over 25 473 non-blank, 166 comment lines of headroom — and
  eight more sweeps (T-116…T-130) are queued, each removing hundreds. Prevents: comment density
  climbing back in areas no sweep has reached.
- No prompt change. `factory/agents/{planner,implementer,evaluator}.md` already said what this run
  needed — the planner's sweep-fence rules including the ~2 000-base-line split cap, the implementer's
  diff-each-fence-against-the-base, the evaluator's "a comment/rename-only diff plants nothing; run the
  inverse check and say the gate was vacuous" — and all three were followed. Editing a role that
  performed would be a change for its own sake.

## Proposals

1. **Make the plan validator's key list follow the manifest** (`factory/iterate.sh:334`): take `known`
   as the union of the last `fitness/history.jsonl` row's metric keys and
   `jq -r '.functions[].metric' fitness/manifest.json` — or downgrade a manifest metric to a warning
   instead of calling the plan incomplete. This run lost a complete plan over `pub_undocumented`, which
   entered `history.jsonl` when the run merged. It fires every time the humans add a fitness function
   (T-114's proposal 4 was exactly that), and the planner cannot see the list or argue with it.
2. **Put the kept-sentence rule in `appendix_problems`**: for a whole-file appendix whose heading names
   a file in §3's list, `diff` the fenced block against that file at the task base and report every
   changed line that is a comment line, so a reworded kept sentence is named before any role has to
   find it. Fourth recurrence (T-113, T-114, T-120, T-115); the implementer caught all three here and
   nothing else would have. Build it next to T-114's still-open proposal 2 (a fenced comment block that
   ends mid-sentence) — this run needed neither, which is worth measuring over `factory/runs/` first.
3. **Nothing queued for the two `## Notes` sentences** (`sample.zig:225-227` names three case kinds
   where `read_op_case` prices six at that constant; `ops_table.zig:4-6` drops the case-kinding
   readers). Both are true, `## Nits` is `None` so `nits_followup` queues nothing, and the sweeps of
   those files (T-116, T-129, T-130) edit that prose anyway.
4. **No hotspot task from this run.** `factory/hotspots.sh report . 20` still leads with
   `src/model/config_test.zig` (4 tasks, 1 832 lines changed), already T-119's proposal 3; its two
   `tests/golden/` rows (`hc_mix_test.zig`, `gdn_step_test.zig`) and `tests/golden/ops/README.md` are
   sweep targets, and the coupling that would make a sweep local is T-086 proposal 2 / T-088 proposal 3,
   which the humans deferred to M3. The stale `(sample.zig:355)` in `hc_mix_test.zig` (93 lines off
   after this sweep) is T-116's by the human's own answer, and `citations_bad` cannot see it.
