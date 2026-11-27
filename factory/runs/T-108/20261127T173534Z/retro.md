# Retro — T-108: Move the config fixture and tests out of `src/model/config.zig`

attempt `20261127T173534Z`, base `f548bffcb671`, outcome **APPROVE after 1 round**.

## Outcome

The move landed exactly as planned: all five appendix fences were applied by the orchestrator
(`plan_files_applied: 5` of 5), the implementer changed nothing and spent its round verifying the
move by counts, and every gate was green first time (`tests` 524 unchanged, `config.zig` 2 383 →
582 lines, `mutation_ok` with 3 planted / 2 killed / 1 claimed, 0 survivors). One planner attempt
was lost to an unfinished document (402 lines, §1–§9 citing Appendices A–E that were never
written); the retry cost 577 s and added 2 512 lines without changing one line of the head.
The whole signal of the approved round is the evaluator's single nit: a false quantifier in the
`//!` header the plan wrote for the new test file.

## What went well

- The task closed the factory's own worst hotspot. `src/model/config.zig` went from the #1 churn
  file (2 383 lines, ~600 of them product) to 582, and the acceptance that motivated it is now
  measured rather than assumed: `mutate.sh … src/model/config.zig` plants 88 mutants in *product*
  lines and kills 87 of them; the two new test-only files generate 1 and 0.
- The `/// Test helper` markers were placed deliberately (15 in `testing.zig`, including the two
  shared helpers) and the evaluator confirmed the blindness is not over-permissiveness: 7
  hand-plants inside that helper code, 6 killed, and the one claim (`fixture_buffer_bytes` 3 072 →
  3 073) verified by hand in a scratch copy.
- Fence-first design held: every file was byte-identical to its appendix (`unified_diff` empty for
  all four), and where plan prose and fence disagreed the implementer took the fence and *said so*
  — seven deviations, each one line of the plan contradicted by its own text (585 vs 582 lines,
  "15 `pub`" vs 13, `rope_section_count: u64` vs the fence's `u32`, "36 aliases, 18 and 18" vs 33,
  "88 generated / `:402`" vs 95 generated, 88 planted, `:399`, `loc` 28 534 vs 28 531). The
  evaluator audited all seven against the plan by grep. All of them were free.
- `plan_prediction` matched `plan_actual` on every key except `loc` by 3 lines — the same fence
  gap — so the plan-quality signal stayed clean.
- The retry shape was the cheap one the metrics ask for: `diff plan-attempt-1.md plan.md` is
  2 512 added, 0 changed, and attempt 2 reopened the *same* `$TMPDIR/scratch` tree attempt 1 had
  already built and measured rather than re-deriving it.

## What went wrong

- **The round's only nit is a plan-authored sentence, and its shape was not covered.** The header
  of the new `src/model/config_test.zig` says "every one builds a metadata-only GGUF with the
  fixture of `testing.zig` … Each test declares its own `fixture_buffer_bytes` buffer": true for 39
  of the 41 moved tests, false for `:185` (compares the two read tables, builds no GGUF) and
  `:1198` (hands a hand-assembled `Ple` to `check_ple_head_ranges`). Why: the move lessons cover a
  header that *re-flows a base banner* (T-067), and the plan's own self-reference rule says to
  grep the noun in the appendix that is that file — but the set this sentence quantifies is the
  41 bodies sitting in the same fenced block, so the count was available for free and was never
  taken. §9 then froze every moved comment, so no other role was allowed to fix it and the false
  line shipped into an approved tree.
- **The lost planner attempt was context exhaustion, not an unplannable task, and the metrics say
  neither.** Attempt 1 ran two `compaction` events (17:50:41, 18:17:52) while iterating a
  hand-written scratch generator (`build_move.py`, four rewrites, two of them failing on
  `IndentationError`), wrote the §1–§9 head at exactly its midpoint (18:10, 30 KB — the rule in
  its prompt), and ended after four more calls with the five appendices never pasted, even though
  every one of those files already existed in `$TMPDIR/scratch`. The document checker caught it
  (`plan_problems` named all five missing headings), so the failure mode is the designed one — but
  the row reads `planner_attempts: 2, timeouts: 0, plan_problems: 0` with a note that says only
  "wrote an incomplete plan", which is indistinguishable from a planner that ran out of care.
- **The stale head is why seven deviations were needed.** The head was written at 18:10 against a
  scratch tree that then changed (a `const` line split after `=` when `pub` pushed it past 100
  columns, three `pub` lines re-aliased, the equivalent-mutant line re-homed). Attempt 2 appended
  the fences and never re-derived the head's counts from them. The planner's rule says to re-derive
  §3/§6/§8 "after the last appendix lands"; what it does not say is that a *retry* starts with a
  head written against a tree that has already moved, which is the case here.
- The evaluator's Notes record two more plan fictions the tree ignored correctly (a `//!` sentence
  §3 and §4.1 say was "re-flowed" where base lines 1-20 are byte-identical; §4.3 placing the two
  helpers "after the imports" where they sit between tests 38 and 39), and one weak measurement:
  §2's "all 41 test declarations name a name of the fixture block, or call the two helpers" rests
  on a *prose* mention in the one fixture-free test, not a code reference. Cost: prose in the
  evaluation only; the planner's decision to move all 41 was right, so no lesson was written for
  it.

## Changes made

Both in `factory/lessons.md`, merged into existing lessons (file stays at its 150-line limit; no
other file touched — `factory/agents/*` are at their word limits and these lessons refine rules
already there).

1. **Planner, the comment-claims lesson (move-task sentence).** Extended: a `//!` header written
   *fresh* for a new file is a claim about the *moved* set, and that set lives in the plan's own
   fence — grep every `test` body in the block for the calls the sentence names and write the
   exceptions into it, because a §9 that freezes the moved comments leaves no other hand to fix it.
   Prevents: this run's only nit (an approved tree shipping "every one builds a metadata-only
   GGUF" for 39 of 41 tests), and the same false header in the next move task (`weights.zig`).
2. **Planner, the "take every paste from the scratch state you last built" lesson.** Added: a retry
   that only *appends* fences inherits the head's stale counts, so re-derive §3's line counts, §4's
   pasted sweeps and §6's `git diff --numstat` from the fences it just wrote. Prevents: the seven
   deviations above and the evaluator's seven-audit section, on a run that otherwise had nothing
   to fix.

`fitness/manifest.json`: **unchanged**. Nothing in this tree is ratchetable — `line_length_max`
sits at 100, exactly the fixed style limit; `assert_density` 2.0358 is against the fixed 2.0;
`fn_lines_max` 66 against the fixed 70; `citations_bad` is 9 in the tree and already carries the
`no_increase` gate, so tightening it would fail on pre-existing debt (queued as T-110).

## Proposals

1. **`metrics.jsonl` / `orchestrator.md`: record a `compactions` count per role session.** The
   session files already carry `compaction` entries; a role that ends with an incomplete or absent
   artifact after two of them is out of *context*, not out of care, and today the row reads
   `planner_attempts: 2, timeouts: 0, plan_problems: 0` with the note "wrote an incomplete plan".
   T-108's attempt 1 compacted at 17:50 and 18:17 and left five appendices unwritten while their
   files sat measured in `$TMPDIR/scratch`; T-040, T-058, T-061, T-068–T-076, T-096 and T-097 were
   all reported as plain timeouts for what may be the same cause. The count costs one grep over the
   session and would tell a human whether the fix is a prompt, a plan-split, or a larger context
   budget — three different decisions, currently indistinguishable.
2. **Hotspots: no new refactor task from this run.** It *is* the fix for the old #1 hotspot
   (`src/model/config.zig`, score 2 328 and 2 383 lines, now 582). The new top two —
   `tests/golden/dense_attn_test.zig` (6 tasks, 1 473 lines) and `tests/golden/hc_mix_test.zig`
   (6 tasks, 1 116) — churn on the shared case-record scaffolding already weighed in the T-087 and
   T-094 proposals (partly built as T-095), and `build.zig` still couples with seven files across
   five tasks; nothing in this task touched them. The next move of this same shape is
   `src/model/weights.zig`, already named as a later task in `task.md`.
3. The one nit (`config_test.zig:1-6`, header scoped to "all but two tests", with the plan's §9
   freeze named as the reason it needs an amendment) carries into the nits backlog by itself; it
   needs no task decision here.
