# Retro for T-129: Comments in the golden test harness, part 2

attempt `20261128T210453Z`, base `5e0ef74`, approved in 1 round on 2026-11-28.

## Outcome

A comment-only sweep of `tests/golden/{ops,conv1d,gdn_step}_test.zig`: comment-only lines 373 → 179
(165→65, 82→38, 126→76), no `path:N` citation left in a comment (9 remain inside the README needle
literals, which are test data), every file byte-identical to the base with comments stripped, and
`comment_ratio` 0.336 → 0.330, `line_citations` 122 → 117. All gates green in round 1, verdict
APPROVE, `## Nits` None. The only break was one implementer attempt that ended with no report
(977 s, status 1: it emitted tool-call markup as text) and was retried.

## What went well

- The human's three-way split of the old eight-file entry (T-115 / T-129 / T-130) is what bought the
  round: 1 976 base lines and 373 comment lines, just under the ~2 000 the planner's rule caps a sweep
  at, against T-114's 4 496 and 995. One planner attempt, 2 537 s, `plan_problems` 0,
  `plan_files_applied` 3 of 3 — every appendix heading parsed, so the implementer never typed a file.
- Both roles treated every sentence the fences carried as a claim. Four deviations, each with the
  command that showed the fence or base sentence false (`the byte budget … read from that table`;
  `the nine programs' ten stdouts` — measured ten programs, eleven stdouts at `gen/run.sh:272,275,278`;
  a conv1d header sentence about four tests of which one reads one case; a `// the three the shared
  harness holds` with no three in sight), plus three plan-side errors recorded and *not* acted on.
  The evaluator re-ran all seven and agreed with each. That is the T-114/T-115 lesson — in a sweep the
  fence is the product and a copied base sentence becomes the sweep's claim — and the tree shipped no
  false line: `## Nits` empty after a 414-line comment diff.
- The vacuous mutation gate was not read as evidence. 0 mutants planted (correct for a comment-only
  diff), and the evaluator hand-planted three changes and showed the check that *does* carry the
  evidence failing on each: a flipped `file_checksum` literal, a needle `qwen4exp.cpp:920` → `:921`,
  and a deleted `const decay = @exp(…)`.
- The plan's prediction was near exact: `line_citations` 117 predicted / 117 measured,
  `comment_ratio` 0.333 / 0.330, `loc` off by 5 lines, the deletions its own deviations made.

## What went wrong

- **The plan quoted literals it never grepped.** §7 item 4 lists the needles it says must not be
  cleaned — `rms_norm.bin:27-32`, `q4_0.bin:54`, `q4_K_65536.bin:11500-11505`, `ops/conv1d.bin:26`,
  `ops/conv1d.bin:21` — and `git grep -nE '[a-z0-9_]+\.bin:[0-9]'` finds none of them anywhere in the
  repository, at the base or now; `q4_0.bin` and `q4_K_65536.bin` are not this project's fixtures at
  all. Next to them, §4.2's "the four copies of `// 4 097, one past the bound`" (the base holds five,
  in two wordings) and §4.3's "measured worst (11 ulps in case 1's state section, 8 in case 0)" against
  the `measured_ulp = {8, 4_096}` inside its own Appendix C. Nothing shipped because the *fences* were
  right and the implementer checked them, so the cost was attention, not a round — but this is the
  third plan to quote text from memory (T-110's two false §9 exemptions, T-120's six of twelve §7
  items, T-129's five invented needles), which makes it a checker, not a fourth paragraph.
- **A false claim about what no gate can see, made once and repeated by the evaluator.** The report's
  third Concern and the evaluation's Notes both say the 9 surviving needle literals have "no gate that
  says they must move with a generator's printed citation". They do: `conv1d_test.zig:612-641` greps
  the `@embedFile`d `ops/README.md` for each needle and fails the moment one stops matching, and
  `golden_regen_ok` regenerates it. The lesson that misled is the one two lines up — "a `path:N` inside
  a string literal … no gate sees it go" is true only for deleting a needle *from the list*, and the
  report read it as "these literals are ungated". Had it stood, `nits_followup`-adjacent machinery
  would have queued a fitness function for a pin that already exists as a test in the file the run
  just swept.
- **One engine event, not a role failure.** The attempt-1 session died at 977 s with
  `exited on its own: </tool_call>`: its last message is a ~40-line nested-quote command assembling its own
  report, emitted as text, `stopReason: stop`. All its measurements were done and nothing was in the
  tree to lose (the orchestrator had already committed the three fences as `f4448ec`); the retry
  re-measured the acceptance set from scratch, which is the 1 591 s of the implementer's 2 568.
  Second occurrence after T-064; no prompt was changed for it.
- Prediction noise, noted not fixed: `fuzz_edges` 868 predicted against 843 measured, although the
  planner's own guidance says that key moves between runs of one tree (T-120: 867 → 819).

## Changes made

- `factory/lessons.md`, Comments (the existing string-literal lesson, corrected not extended): the
  needle pin runs one way only — dropping a needle from the list is invisible, a citation a generator
  stops printing fails the README test — so no role may call those literals unguarded (T-129).
  Prevents: a report, an evaluation and a proposal all asserting a gate that exists. Trimmed three
  unrelated sentences to stay inside the word cap (1 798).
- `factory/agents/retro.md`, Guidance: (a) before proposing a fitness function over a value, grep the
  tree for the assert that already pins it; (b) `git grep -F` every literal and count §4/§7 *quote*
  against the base tree and the plan's own fences, and treat it as the checker proposal now that it
  has recurred three times; (c) the `exited on its own: </tool_call>` shape recorded as a second engine event —
  a third is a harness proposal, and no role prompt fixes malformed tool markup.
- `fitness/manifest.json` (ratchet, tighten only): `comment-ratio` `<= 0.34` → `<= 0.335`. The tree
  measures 0.330 — 8 343 commented lines over 25 279 non-blank, ~125 comment lines of headroom — and
  T-116…T-130 each remove multiples of that. Prevents: comment density climbing back in areas no
  sweep has reached.

## Proposals

1. **Add a plan check that greps the plan's own quoted text** (next to `appendix_problems`,
   `factory/iterate.sh:386`): every backticked literal, `path:N` or count that §4 and §7 assert is in
   the tree or in a fence, run through `git grep -F` at the task base and through the fenced blocks.
   T-129 named five literals no file holds, one count off by one and one measured ulp that its own
   Appendix C contradicts; T-110 and T-120 each shipped a round over the same shape. Build it together
   with T-115's still-open proposal 2 (diff each whole-file fence against the base and report every
   changed comment line) — one pass over fence and prose, not two.
2. **Stop scoring plans on metrics that move between runs of one tree** (same place as T-115's open
   proposal 1, `factory/iterate.sh:334`, which still builds the legal key list from
   `history.jsonl` alone): drop `fuzz_edges` and the mutant keys from the `fitness-prediction`
   comparison, or reject them at validation. T-129 predicted 868 and the gate measured 843; T-120
   predicted 867 and measured 819; the planner prompt already says to leave them out, so the
   orchestrator should stop rewarding the guess.
3. **No hotspot task from this run.** `factory/hotspots.sh report . 20` still leads with
   `src/model/config_test.zig` (4 tasks, 1 832 lines) — already T-119's proposal 3 — and this run's
   three files are its only `tests/golden/` rows (`gdn_step_test.zig` 3 tasks, `ops_test.zig` 2), i.e.
   sweep targets, two of them now swept and T-130's `dense_attn_test.zig` next. The coupling that
   would make such a change local (one owner per generator's printed citations, one op table) is
   T-086 proposal 2 and T-088 proposal 3, which the humans deferred to M3. Do not open a third.
4. **Nothing queued from the evaluation**: `## Nits` is None, so `nits_followup` has no task to build,
   and the two dangling-referent sentences it Notes (`gdn_step_test.zig:238-239` "neither reads a
   second case", `ops_test.zig:7-8` "those files") are true wording in files T-130 edits anyway.
