# Retro — T-003: GGUF metadata entries (attempt 20261118T230446Z)

## Outcome

Approved in round 1. Every fitness gate passed first try (all 13 metrics equalled the plan's
`fitness-prediction` exactly), the diff was exactly the two planned files, and
`src/gguf/metadata.zig` was byte-identical to plan §5. The evaluator approved with five nits after
a 25-mutant mutation run (19 killed); the surviving defects are two test gaps and three asserts
that cannot fail.

## What went well

- **The plan was compiled before it was written.** §5 says "measured: this file, compiled and run"
  in a scratch tree, so the implementer's job was transcription: 300 s, no deviation that mattered,
  and `plan_prediction` == `plan_actual` on all 16 metrics — the first task to do it (T-001 loc
  341 → 380, T-002 647 → 642, T-003 1254 → 1254). Plan-time buys round-time.
- **Zig 0.17 unknowns were settled in the plan, not in code.** Assumptions 1, 7 and 8 pinned `||`
  for error sets, `@backingInt`, and the absence of checked int→enum (hence the `switch` over ids
  instead of `@enumFromInt`, which the evaluator independently confirmed as the correct call). No
  guessed-signature round.
- **The evaluator's mutation evidence is the real gate.** It named all 25 mutants, killed the ones
  that mattered (limit removal, guard position, rewind removal, wrong width, wrong variant), and
  still approved rather than burning a round on non-blocking items — the right judgment call.
- The implementer reported the unused constant and the two plan-wording mismatches instead of
  quietly fixing them.

## What went wrong

- **Three unfalsifiable asserts in `parse_array` (`metadata.zig:231-233`) — third task in a row with
  this class** (T-001 nit 1, T-002 nits 1–2, T-003 nits 1–2). Two restate
  `bytes = cursor.bytes[first..cursor.position]` two lines above; one restates the
  `count > array_count_max` guard above it. Why didn't the existing lesson stop it? Its example was
  an *arithmetic* restatement; these are "an assert about a local that follows from how the local
  was built" and "an assert restating a guard" — the lesson was too narrow to be recognised. And the
  pressure is structural: `assertion-density >= 2.2` counts asserts, and the plan authors the
  asserts in §Design, so a plan that must average two per function pads the slot with the cheapest
  unfalsifiable one, which the implementer then copies verbatim as instructed.
- **Two test claims their inputs do not distinguish.** The nesting test says the refusal happens
  "whatever its count says", but both cases hand the cursor a complete 8-byte count, so moving the
  `NestedArray` check after `read_u64` survives. The width test's comment says bool elements are not
  validated while feeding `@splat(0)`, which a validating implementation also accepts. Root cause:
  the plan wrote the claim as a comment instead of as an input that fails the wrong implementation —
  which is also why §7's "13 planted defects, all 13 killed" was true of its own mutant list and
  still missed what the evaluator found. Cost this time: zero rounds (both gaps are low-impact), but
  the next one of these is a wrong guard order shipped with a comment saying it is pinned.
- Not a problem, and no lesson: plan step 2 described the `src/main.zig` anchor as
  `test { _ = "gguf"; }` when the file has one `test {}` block per area file; the implementer
  improvised correctly and said so.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles) | Rewrote the assert lesson around a mechanical test — "name the edit to the lines above that would make it fire" — and named both shapes that slipped through: asserting a local's construction, and asserting a guard from above. Merged, not appended. | The three dead asserts in `parse_array`, planned in §Design and copied verbatim. |
| `factory/lessons.md` (Planner, new section) | A test comment is a claim the input must distinguish (guard-order needs input where the other guard would error differently; "not validated" needs data a validating implementation rejects), and nothing the plan declares may be inert (`array_header_size_bytes` read by nobody). | §7's overstated kill claim, the two surviving mutants, and a dead constant transcribed into `src/`. |
| `fitness/manifest.json` | **No change, deliberately.** `assert_density` 2.72 vs a 2.2 gate looks like a free ratchet, but the run's only quality failure was assert *vacuity*: raising the threshold adds pressure toward exactly the filler asserts the nits list. `fn_lines_max` 40 vs 50 and `line_length_max` 98 vs 100 have no tighter value that isn't arbitrary, and `usize_count` stays advisory for the reason the manifest already states (std boundaries force it). | — |

## Proposals

1. **T-002 proposal 2 is confirmed by a third task: `assertion-density` rewards the thing it should
   catch.** It needs a metric that separates an assert whose operands are independent from one that
   restates a local or a guard above it (textual-independence over the assert and the preceding
   statements would catch all six vacuous asserts found so far). Until such a metric exists, please
   do not let the retro raise this gate — the ratchet makes it worse.
2. **Measure the mutation run.** The evaluator's manual mutation pass is the highest-signal check in
   the loop, and its result lives only in prose ("25 planted, 19 killed"). Add
   `mutants_planted`/`mutants_killed` to the analyzer or the metrics line, and only then think about
   a gate. A gate needs a defined mutant set to be comparable across tasks.
3. **Planner wall time is now the whole cost: 1020 → 841 → 1785 s, ~69% of agent seconds for this
   attempt**, and the plan will only grow. It is paying for itself (three first-round approvals,
   exact predictions), so I changed nothing. If you want it back, the cheap lever is a scratch tree
   plus Zig build cache that persists across tasks instead of a fresh copy per plan.
4. The five nits are already tracked: `BACKLOG.md` has T-013 "Follow up the evaluator nits from
   T-003", so nothing to file. The `@splat(0)` → `0xff` nit and the truncated-nesting case are the
   two worth keeping; the three assert nits are the same class as proposal 1.
