# Retro T-102, attempt 20261201T203446Z

## Outcome

Approved in 3 rounds (builder pipeline: `task.md` carries no `plan:` key), after the humans'
guidance closed the previous attempt's `NEEDS_GUIDANCE` by fixing the M3 tolerance and the route
rule. Every gate was green in all three rounds (`first_round_fitness_pass: true`,
`fitness_fail_rounds: 0`); both REVISEs came from the evaluator's hand plants, not a gate: round 1
an unpinned length guard in `keeps_same_experts`, one assert that can never fire, three deviation
quotes `plan.md` does not hold, an incomplete doc comment; round 2 the unpinned **argument
direction** of that same helper plus a wrong figure in a `layer.zig` comment. Final tree: 668
static tests / `820/820 passed` in the evaluator's copy, 70 mutants planted, 68 killed, 0 survived,
2 claimed, `app forward --check` at `layer 0 max_abs 1.35e-3 rel_l2 1.02e-2` inside the humans'
`5e-3 / 2e-2`, block 0 `route … reordered`. 2 304 product lines over 5 files; role time builder
3 003 s (3 compactions), implementer 1 592 s, evaluator 2 749 s.

## What went well

- The guidance did its job in one attempt: `README.md:61` (tolerance) and `:63` (the `reordered`
  rule) are quoted by name in the plan and re-checked by the evaluator, which ran the whole
  acceptance itself in a ReleaseSafe copy rather than trusting the report's gate table.
- The evaluator planted what the tool cannot reach, one plant per call with a verified restore:
  `if (used != 0)` deleted → 498/499; `.match`/`.reordered` arms swapped → 497/499; the helper's
  test-argument swap → 498/499; and it read both `errdefer` paths line by line instead of accepting
  the two equivalence claims. Round 2's `{1,1}` capture fixture, run green first and then with the
  swap planted (499/500, the new test failing), is the whole gap measured.
- The `fitness-prediction` block was pasted with `jq` from `fitness-final.json`, so
  `plan_prediction` differs from `plan_actual` in two fields only (`tests` 667 → 668,
  `loc` 34 145 → 34 178), both the round-2 test the evaluator ordered.
- Both equivalence claims were **appended** to `tests/equivalent_mutants.jsonl` (33 → 35 lines),
  as the lesson requires, and the evaluator confirmed it.
- Round 3's Notes weigh the two asserts T-140 exists to remove and say why they are not ordered
  deleted: `assert_density` is `2.0022` = 895/447, exactly one assert above the `>= 2` floor.

## What went wrong

1. **Both REVISE rounds are one cause: the plan's §7 case list was written from what the code does,
   not from what a plant would change.** Every case it dictates hands `keeps_same_experts` a
   *longer* `ids` than `expected` (`{0,1}` against `{0}`), where the helper's own `findScalar` loop
   answers false with or without the length guard — so the guard did no work in any shipped case and
   deleting the line kept 31/31 steps green. Round 2 is the same class one level up: no case gives
   the two same-typed `[]const u32` arguments values whose *directions* answer differently.
2. **The mutation tool cannot see either shape, so `mutants_survived: 0` was true and silent.**
   `fitness/analyzer/src/mutants.zig`'s `guard-delete` disarms only `if (…) return error.X;`
   (lines 357–373) and `deletable` (~437) deletes never an `if` statement, and no operator swaps a
   call's arguments. A gate that reports 70 planted and 0 survived said nothing about the two lines
   that cost the two rounds. That is an analyzer gap (Proposals 1–2), not a role's character — but
   the plan could have closed it by itself (1).
3. **The builder rewrote its own plan after the build, in place.** `plan.md` was written at 20:47 and
   patched three times at 21:09–21:10, after the tree was built. The report's `Deviations` then
   quoted pre-patch sentences, `grep -n` found no hit, and one of round 1's four items was three
   deviations that were real but had vanished from the document they judge. The same patches typed
   their numbers: §2's true paste `892 asserts over 446 functions` (= exactly 2.0) became
   `919 … 446`, §8 `922 / 447` — the raw `asserts` metric, not `assert_density`'s numerator 895 —
   and none reproduces 2.0022. The report repeated it into a false headroom claim ("removing an
   assert from these files fails that gate": 894/447 = 2.0 meets it).
4. **Round 1's Notes shipped a false claim to round 2**: the call-site argument swap is "unpinable
   and provably equivalent" because the gate's ids are distinct. Argued, not planted.
   `src/model/reference.zig:158` refuses a negative id and nothing else, so a capture list may
   repeat; `{1,1}` against the gate's `{0,1}` answers `reordered` where the shipped direction
   answers `differ`. The round-2 report's Concerns carried the same sentence.
5. **Report assembly by string substitution corrupted the record.** `tpl.replace("MUT", …)` also
   matched inside `FITNESS_MUTATION_BASE`, so round 1's report reads
   `env FITNESS_### Mutation: 68 of 70 … ATION_BASE=426d27f…`: the mutation summary is pasted into
   the middle of the command line that was meant to record it (six insertions, two commands
   wrecked). No gate sees that, and the command a later retro needs to re-run is unreadable.
6. **The run's only `plan_problems` line is a false one.** `prediction_problems`
   (`factory/iterate.sh:354-363`) compares each predicted metric with the base tree's value within
   a quarter: it rejected `doc_lines_deleted` 52 against the base's 10. That metric counts the
   *diff's* deleted doc lines, so the base value is the previous task's number, not a state — and
   the prediction was exactly right (52 = actual).

## Changes made

- `factory/agents/builder.md` (Guidance):
  - Keep the sentence you depart from, with a `Revised during the build:` line, instead of
    overwriting it. Prevents: real deviations that `grep -n` cannot find in the plan they judge
    (round 1, item 3).
  - A patch to your own plan re-pastes from the command, never retypes a ratio; quote the float the
    run prints or say nothing. Prevents: §2/§8's `919 … 446` / `922 / 447` and the report's false
    assert-density headroom claim.
  - A report template's placeholder must not occur inside a word. Prevents: `replace("MUT", …)`
    pasting the mutation summary into `env FITNESS_MUTATION_BASE=…` (six insertions, two command
    lines wrecked).
  - Tests: pin a length/count guard on **both** sides of its comparison; give a two-list helper a
    fixture where the two argument directions answer differently, and scope any equivalence claim to
    what the code checks on each side. Prevents: both rounds' leading items, in the role that writes
    the case list.
- `factory/agents/evaluator.md` (Guidance): an equivalence or "unpinable" verdict in Notes gets the
  same plant as a survivor verdict — swap it and paste the build. Prevents: round 1's argued
  equivalence reaching the approved record and the next round's Concerns.
- `factory/lessons.md`: "Two same-typed arguments need a fixture where they differ, and one where
  *swapping* them answers differently (T-102: a capture list that repeats an id). An equivalence
  claim about that swap covers only what the code validates on each input."; the vacuous-assert
  lesson refreshed against what `vacuous.zig` actually flags now (self-comparison, restated
  assignment or guard, comptime twin, `*const [N]T` length) so only the truly unseen shapes are
  listed; three older lessons compressed to stay under 1 800 words (1 794 now).
- `fitness/manifest.json` (tightening only): `comment-ratio` `<= 0.315` → `<= 0.307`. The merged
  tree measures 0.302 — 9 500 commented lines over 31 429 non-blank, 148 lines of headroom — and
  six tasks have run 0.311 → 0.302 as `src/model/` grew. This is the ratchet that function's own
  description prescribes.

## Proposals

1. **analyzer: reach a `return false;` guard.** `guard-delete` disarms only
   `if (…) return error.X;` and `deletable` never deletes an `if` statement, so T-102's only
   product item of round 1 — a length guard whose deletion left `31/31 steps succeeded; 499/499
   tests passed`, exit 0 — is invisible to both operators. Widen both to any single-line
   `if (cond) return <expr>;` whose removal still
   compiles. The doc comment's rationale ("`return`, `break` and `continue` are control flow the
   guard operators already reach") is what is false: they reach only the error-returning ones.
2. **analyzer: a call-argument-swap operator** for a call whose two arguments share a type
   (`keeps_same_experts(expected, ids)`): green over the whole tree today. T-102's round 2 exists
   because no operator plants it; `call-swap` already does this for float builtins, so the shape
   exists.
3. **analyzer: emit `density_asserts`**, the numerator of `assert_density`. Today only `asserts`
   (922, raw), `density_functions` (447) and `assert_density` (2.0022) are printed, so a plan or
   report that claims "919 over 446" or "922 / 447" cannot be checked by any gate or by the
   `plan_prediction` comparison; the evaluator had to derive 895 by hand in two rounds.
4. **orchestrator: exempt diff-shaped `track` metrics from `prediction_problems`'
   quarter-of-base rule** (`iterate.sh:354-363`) — `doc_lines_deleted` at least. Its history value
   is the previous task's deletion count, not a state, so T-102's one `plan_problems` line was a
   false alarm on a prediction that matched the tree exactly, and `plan_prediction_off` already
   catches the two predictions that were off.
5. **Backlog: nothing new, and keep the order.** The hotspot evidence (this run's
   `src/cli/forward.zig`: 4 of 20 tasks, 3 551 lines changed, `block_checkpoint` now the tree's
   longest at 65 of the 70-line cap, T-103/T-104/T-105 next) is already paid for by T-133, which
   the retros of T-100, T-101 and T-102 asked for and which heads the `todo` queue ahead of T-103.
   One line to carry from round 3's Notes, which `nits_followup` will never see:
   `assert(checkpoints.len <= 48)` (`src/cli/forward.zig:170`) panics on a model-file value; the
   evaluator weighed it and left it, and T-133 or T-139 should turn it into a config error when the
   walk reads more than 48 blocks. T-140 already carries the other Notes finding (two of the three
   new asserts restate the five lines above them).
