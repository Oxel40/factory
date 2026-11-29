# Retro T-128 — `error.ShapeOutOfRange` names the quantity that is out of range

## Outcome

Approved in one round. `Trace.out_of_range` plus `comptime quantity: []const u8` on the two leaf
guards `dimension_range` and `product`, 28 call sites passing their name, 10 new tests; 276 product
diff lines across `src/model/weights.zig` (+61) and `src/model/weights_test.zig` (+215). Every gate
green on the first round (31 mutants generated, 4 rejected by the build, 27 planted and 27 killed;
`assert_density` 2.0305 over 693 asserts, `line_citations` 100, `usize_count` 0), planner 1 attempt
and 1 038 s with `plan_problems: 0`, implementer 1 attempt, 1 680 s and 1 compaction. One role failure: the evaluator's first attempt wrote no verdict and "exited on its own",
so the round's evaluation was re-measured by a second 1 431 s attempt.

## What went well

- `plan_prediction` matched `plan_actual` on every gate; only `loc` was wrong (27 458, the base's
  number, against 27 640) and `comment_ratio` was out by 0.001. The plan's prediction block is the
  one place a typed number shows up in metrics, and this one was pasted.
- The plan reasoned to a load-bearing negative and the tree confirmed it: "no PLE count can leave
  its range, so no test can reach a PLE `ShapeOutOfRange`" — the implementer's `ple_outer_dimension`
  and `ple_inner_product` fixtures hit `InvalidShape` as the plan said they would, and the
  evaluator probed the other candidates (`n_kv = 1` with `n_r == 1` → `MissingTensor` because the
  tensor's own dims price before the binder looks at the count).
- Six deviations, all six real, and the first is the plan's own miscount: §3 says "all 27 call
  sites" while §4's list holds 28 — `product(..., "hc_columns")` at `weights.zig:491` is a call
  site §3 never counted. The evaluator re-grepped the fences and confirmed it, and its mutation
  audit independently counted "28 sites with the quantity argument".
- The implementer ran the mutation pass as one call (227 s) and reported the reach it did *not*
  get ("11 guards that write the trace are not reached") instead of claiming coverage; the
  evaluator's `scratch-weights/` copies ran the gate for itself with fresh `ZIG_*_CACHE_DIR`s and
  got the same 27 of 27.

## What went wrong

1. **The test set was sized per group, not per entry.** The change's entire new semantic content is
   27 distinct name strings, and §7 dictated one fixture per pricing group, so 4 of 27 are pinned:
   swapping two adjacent names (the evaluator planted `"attn_kv_columns"` ↔ `"attn_v_columns"`)
   passes build, `zig build test` and the whole gate set. Why no gate saw it: the operator list at
   the head of `fitness/analyzer/src/mutants.zig` (`arithmetic_boundary`, `comparison_operator`,
   `logical_operator`, `bitwise_operator`, `arithmetic_operator`, `numeric_literal`, `return_value`)
   moves no string literal, so a green `27 of 27` is blind to the only new data. Nobody measured
   reach. That is the third run where the thing the tool cannot plant was the thing left unpinned
   (T-061's counter inside a test body, T-080's comparison helper, T-128's 27 literals) — so it is a
   merged lesson, and the countable half of it is a proposal.
2. **One false comment shipped, in the last sweep of the most-churned file.** `weights.zig:718-719`
   now reads `a single count is refused by being zero, and validate refuses that first` — true of the
   two PLE counts alone. `price_inner_dim`/`price_row_count` take `n_head`, whose range
   `2..0xFFFF` excludes 1: `n_head = 1` reaches `dimension_range`, writes `"head_dim"`, and the
   trace's last entry is `ShapeOutOfRange`, not the `validate` refusal the sentence promises
   (evaluator's probe). The plan's §2 scoped the claim to PLE and marked its evidence
   "Measured: not run yet"; the implementer's comment generalised it. The Comments lesson already
   covers a quantifier that was not measured; the example is new, so it went into the lesson, not a
   new rule.
3. **The plan held no appendix, and said it did.** `plan.md` has 0 `## Appendix` headings and cites
   no letter, yet §6 step 2 tells the implementer to "awk each appendix out of the plan" and §3/§7
   twice defer evidence with "not run yet" — the §3 row even promises a fence whose only difference
   from the base is the `comptime quantity` parameter. So `plan_files_applied: 0`: the implementer
   typed 276 lines from §4's prose. Zero cost this time (approved first round); second instance of
   the T-111 shape, so it is priced in the existing guidance rather than a new lesson.
4. **A plan that contradicts itself, again.** §3's "27 call sites" against §4's 28-name list, and
   §2's naming rule ("the config count for a single count") against §4's `"ple_conv_kernel"` for
   `kernel_size`, a derived quantity (the implementer asked; either is admissible, task acceptance
   names neither). Caught by the roles, cost zero rounds — but it is the fourth plan quoting its own
   counts from memory (T-110's two §9 exemptions, T-120's six of twelve §7 items, T-129's five
   phantom `*.bin:N` needles), and this instance is checkable *inside* `plan.md` with no base tree.
   That is the checker proposal, not a fifth planner paragraph.
5. **Evaluator attempt 1 wrote no verdict.** Its journal (`$FACTORY_STATE/sessions/
   2026-11-29T08-11-38-6a7b…jsonl`, last entry: text only, `I have what I need. Writing the
   verdict.`) spends its final ~10 minutes reasoning about `keys.zig`, `naturalKeys`, `keys_read`,
   `keys.zig:192` and plant files it calls `keys_101.jsonl` under `factory/mutants/T-128/` — no
   such source file exists in the tree or in T-127's diff, `naturalKeys` exists nowhere, and the
   gate writes plants to `$work/mutants.jsonl`, not to `factory/mutants/`. So the model left the
   task, and the turn that announced the write was the last one. Third "exited on its own" in twelve
   runs (T-064 and T-129 were malformed tool markup; this one is a plain text turn). Engine, not
   diligence: no prompt fixes it, and the retry reused `$TMPDIR/scratch-weights/`, so nothing was
   lost but ~7 minutes and one re-measure.

## Changes made

- `factory/lessons.md`, "Tests that kill mutants": the tool-blindness lesson now names **string
  literals** and everything the code only *reports* (a name per guard, a needle per message), with
  the rule — one input per entry that can reach it, and record the entries no input can — and
  T-128's `28 names, 4 pinned` example. Prevents: a green mutation gate read as pinning reported
  text.
- `factory/lessons.md`, Comments: added `only` to the list of quantifiers that must be measured, and
  T-128's `validate refuses that first` as the example (scoped in the plan, generalised in the
  comment). Prevents: a claim true of one group shipping as a claim about the guard.
- `factory/lessons.md`, compression (the file is capped at 1 800 words; it was at 1 798 *before*
  these two additions): merged the needle-table citation into the string-literal lesson's ground,
  and shortened four over-long examples (the `zig build test` exit-code trap, the T-119 sentinel,
  the T-114 bounded-window fact, the T-120 fence hunk). Now **1 798 words**. Nothing was dropped
  that is not restated elsewhere.
- `factory/agents/retro.md` Guidance: (a) a third `exited on its own` event with its new shape, and
  the rule that three events across three shapes is a harness proposal, never a role paragraph;
  (b) T-128's §3-vs-§4 count added to the plan-quoting-from-memory recurrence; (c) the no-appendix
  sentence now names T-128 (0 headings, 0 citations, a §6 step still reading "awk each appendix out
  of the plan") and prices it by the diff size. Now 4 000 words, at the cap.
- `fitness/manifest.json`: `comment-ratio` `<= 0.32` → `<= 0.315`, measured in this tree at
  **0.310** (7 888 commented lines over 25 443 non-blank, 126 lines of headroom), same ratchet the
  description already records. `factory/ratchet.sh` reports clean against `HEAD`.

## Proposals

1. **A `plan_problems` rule for counts the plan itself contradicts.** A number stated in prose
   against the items the plan's own §4/§7 lists or fences hold: T-128 §3 "the 27 call sites" over
   the 28 names §4 lists; T-080's "three guards" over four. Needs no base tree and no re-measure —
   it is a comparison inside `plan.md`. Fourth recurrence (T-110, T-120, T-129, T-128); no planner
   paragraph has moved this.
2. **A fitness function over literals the mutation tool cannot plant.** The analyzer already parses
   both sides of what this needs: for each string literal on a changed product line that a trace or
   report field carries, is there a test in the tree that compares against it? T-128's only nit is
   exactly that count — 23 of 27 unpinned — and `mutation_score: 1` cannot ever see it, because no
   operator in `fitness/analyzer/src/mutants.zig` touches a literal. Start as a tracked metric
   (`literals_unpinned`), gate it once the analyzer's number matches a hand count.
3. **Orchestrator: resume a session that announced its own write.** When a role's session ends with
   a text turn that names writing its result file and that file is absent, send one resume
   ("write the file now, then stop") before the cold retry the loop does today: the retry re-reads
   and re-measures everything (evaluator attempt 2: 1 431 s, and its own scratch copy already sat in
   `$TMPDIR/scratch-weights/`). Three such exits in twelve runs — T-064 and T-129 wrote tool markup
   as text, T-128 wrote plain text. If there is a fourth, that is an engine bug to report
   (`the model's output became non-finite (NaN) twice in a row (#879)` is the other engine fault
   already known), not a factory habit.
4. **Backlog, from `factory/hotspots.sh`: split `src/model/weights_test.zig`** (919 lines, 3 of the
   last 20 tasks, 1 168 lines churned; this task's nit adds ~19 more fixtures) into the pricing
   tests and the binding tests, the way T-126 split `config_test.zig`, and register the new file in
   `src/model.zig`'s test block. **Do not split `src/model/weights.zig`** in the same task, even
   though it is the top hotspot (6 tasks, 2 297 lines churned): the five `price_*` functions write
   `Binder.trace` through the two guards that hold the names, so moving them moves the coupling
   rather than removing it.
