# Retro: T-104 — The attention mixer for one token

## Outcome

Approved in 3 rounds. Round 1 failed one gate, `no-surviving-mutants`, on a `guard-swap` at
`src/model/attention.zig:394` that the builder's own mutation pass had never attempted; round 2
passed every gate and went to REVISE on four items (a refusal in only one direction, a false value
count in a comment, a garbled doc sentence, four asserts restating guards in the same function);
round 3 fixed all four and was APPROVED with three nits, already copied into the backlog by
`nits_followup`. The change stayed local: 2 files, one new, `product_diff_lines` 1 223,
`plan_problems` 0, `plan_prediction_off` 4 (exactly the four asserts round 3 deleted).

## What went well

- The plan and the diff agree: `git diff --numstat` is §3's two rows, `src/cli/`, `layer.zig` and
  `forward.zig` untouched, so `forward_layers` 36 and the task's "No change to `src/cli/`" are real
  (checked by both evaluators, not taken from the report).
- §7's twelve test names shipped verbatim, §4's two `Revised during the build:` notes are true
  (`@memcpy` refuses aliasing, so `q` needed the eleventh view), and the `fitness-prediction` fence
  was re-pasted: only the four round-3 deletions separate it from `plan_actual`.
- Both later rounds hand-planted what the tool cannot reach (16 plants in round 2, 10 in round 3),
  round 3's evaluator enumerated all 144 generated mutants with `analyzer --mutants` and closed the
  tail the budget cut, and it re-planted round 1's survivor to check the fix rather than reading the
  round-2 claim.
- Round 2's evaluator grepped every deviation citation and called one of five false — the same false
  line I chase below.

## What went wrong

1. **The round-1 gate failure was an unproven *list*, not an unknown class.** The guard-pair rule is
   already in `factory/lessons.md` ("a chain of n guards needs n−1 inputs that each trip two adjacent
   guards"), and the mutant was already in the builder's own output: `analyzer --mutants` prints all
   141 in the order `mutate.sh` runs them, and the builder's pass (600 s, 840 s call ceiling) ran the
   first 48 and reported "No mutant survived". It hand-planted nine classes from memory and missed
   the pair the tool plants itself. Root cause: the guidance says "hand-plant in the classes it did
   not reach", which reads as guesswork when the tool has already printed the exact mutants.
2. **A Deviation about the tree, checked only against the plan, hid the round-2 gap.** §7 asked for
   `BufferLengthMismatch` "for one value short and one long"; the test handed `[42]` and `[44]`
   against a price of 47 — both short — and round 1's Deviation 5 said every refusal §7 names,
   including "one value short and one long", "is still asserted". `deviation_problems` (accepted in
   T-135) greps the *plan* for quotes attributed to it, and those words are in the plan, so a claim
   about what the *test file* contains sails through. The false sentence cost the round; the missing
   input is four lines.
3. **Three claims written without the check already sitting in the tree.** `43 values` in a comment
   under a test that asserts `total_elements` is 47 three lines above; `no record that function
   returns breaks one` while `src/model/weights_test.zig` binds `attention_key_length 4` and
   `attention_value_length 6` green, which is the counterexample; `every row the mixer has not
   written is one the caller's mask hides` while a NaN row plus a `-inf` mask makes the softmax sum
   NaN and trips `src/ops/attention.zig:102`. The first two the evaluator had to measure by hand;
   the tree held the disproof of both.
4. **Two tool ceilings, named in `## Notes` in both rounds.** `fitness/analyzer/src/mutants.zig:160`
   maps `bang_equal` to `==` only, so no one-sided length guard is ever planted: `!=` → `<` at
   `:157` survived `564/564, exit 0` and the evaluator wrote that the `<`/`>` plants are hand work
   "forever, for every length guard". And every role's pass ran the *same* first 48-49 of 144
   (`MUTATION_BUDGET_S=600`) while the gate's 1 207 s pass ran 125 — third task in a row (T-136
   198/226, T-137 108/300) — so the gate can fail a round on a mutant no role has ever run.
5. **Deleting restating asserts costs headroom arithmetic, and only four of five went.** The four
   round-2 asserts restate a guard or an earlier assert in the same function, the shape
   `guarded_asserts` cannot see (it matches only the exact complement of the adjacent guard). The
   evaluator capped the item at "at most those four" from `assert_density`'s 17 asserts of headroom,
   and round 3 found the fifth identical one as a nit. T-140 was a whole task for four of the same
   shape.

## Changes made

- `factory/agents/builder.md`, mutation bullet: a truncated pass's tail is a list, not a guess —
  hand-plant from `analyzer --mutants <file>` output, which prints every mutant in the order the pass
  runs them, `guard-swap` first, and it cites T-104's numbers. Prevents: a round lost to a mutant
  already sitting in the role's own command output.
- `factory/agents/builder.md`, Tests, length-guard bullet: when §7 promises both sides of a
  comparison the test must *ship* both, and before reporting the builder greps the shipped test for
  the literal input each §7 refusal names. Prevents: round 2 item 1, and the Deviation that claimed
  a tree fact the plan happened to contain.
- `factory/agents/builder.md`, Tests, new bullet: a chain of guards needs one input that trips two
  adjacent ones and expects the earlier error, because `guard-swap` is planted on that pair.
  Prevents: round 1's `no-surviving-mutants` failure.
- `fitness/manifest.json`, `pub-documented`: advisory → gate at `no_increase` (the count has been 20
  for every merged task from T-102 to T-104, including this one, which added a file with every `pub`
  item documented). Prevents: a new undocumented public declaration, or a sweep deleting a doc
  comment (T-114's `Fixture`), passing a round on an advisory row.
- `factory/lessons.md`: unchanged. It is at 1 796 of its 1 800 words, and both rules T-104 broke
  already live there; what was missing was a checkable form, which is now in the builder's prompt.
- No hotspot proposal: this task's locality was 2 files in 1 area, and the two refactor hotspots the
  table names (`src/cli/forward.zig`, `src/model/testing.zig`) are already covered by T-133's split
  and T-141.

## Proposals

1. **analyzer: one-sided comparison mutants.** `fitness/analyzer/src/mutants.zig:160` turns `!=` only
   into `==`, so a length guard relaxed to one side is never planted. Measured cost: `!=` → `<` at
   `src/model/attention.zig:157` survived `564/564, exit 0` in round 2 and drove the REVISE; the
   same plant was hand-run again in round 3, at `:157`, `:225`, `:392` and `:393`. Add `!=` → `<` and
   `!=` → `>` (and the relaxations `<` → `<=`, `>` → `>=`, `>=` → `>`, `<` → `>` if they compile
   often enough to be worth it). Both compile here, so they cost two mutants per `!=`.
2. **`fitness/mutate.sh`: let the passes cover different mutants, and make the cut visible.**
   T-104's three role passes ran 48, 48 and 49 of 144 (`MUTATION_BUDGET_S=600` under the 840 s call
   ceiling, always the same first slice) and the gate's 1 207 s pass ran 125 — and found the survivor
   in the tail, which cost round 2 (~3 000 s of implementer plus evaluation). T-137 proposal 1 was
   accepted and measured (a warm cache saves about one second), so the open decision is *which*
   mutants run, not how fast: an offset or operator filter so a second pass covers a different slice;
   or a reported `mutants_unattempted` = `mutants_generated − mutants_planted − mutants_invalid`
   (all three already emitted) as a tracked row and then a gate; or more mutants in parallel inside
   the same budget.
3. **analyzer (`vacuous.zig`): an assert that repeats an earlier assert or guard in the same
   function.** `guarded_asserts` matches only the exact complement of the adjacent guard, so
   `attention.zig:285, 320, 369, 427` and the fifth at `:336` were all invisible: 4 deleted over a
   round, 1 shipped as a nit, and T-140 was a whole task for the four the tree held. A new metric
   (name it beside `guarded_asserts`) would let it become a gate at 0 the same way.
4. **BACKLOG T-139: settle `cache_elements`'s panic.** Both evaluations' `## Notes` name it and
   decline to nit it, so no mechanism carries it: `cache_elements` is `pub`, returns `u64` and
   asserts `rows >= 1`, so a caller handing it 0 stops the process; `Cache.from_slice:223` guards
   that case first, and plan §4 dictated the signature. Either T-139 turns the assert into an error
   when it calls it with a caller-chosen row count, or the backlog records that it stays internal to
   `attention.zig` and `pub` goes away.
