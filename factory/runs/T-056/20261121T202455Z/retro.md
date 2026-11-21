# Retro — T-056 (RMSNorm, the first reference op), 20261121T202455Z

## Outcome

Approved in one round: every one of the 31 fitness rows passed, the tool's 9 planted mutants were all
killed, and every metric the plan predicted matched the measured value (`loc` 13483, `tests` 257,
`assert_density` 2.137, `line_length_max` 100). The product cost nothing; the plan document cost a
planner attempt — attempt 1 stopped with `Appendix C` unwritten (499 of the eventual 685 lines), and
a second attempt appended the missing 183 lines of wiring (~30 min of the run's 5 944 planner
seconds). The single evaluation nit is a fixture constant the tests cannot pin.

## What went well

- The plan's Appendices were pasted, not retyped: the three modified files reproduced Appendix C's
  post-image blob hashes (`4e9a4c5`, `5337d61`, `5cf7374`), and all eight §6 `Check:` lines came out
  as the plan predicted (84, 31, 20, `16:pub const rms_norm`, build.zig 82/97, 686, the numstat).
- The implementer caught a false plan claim at the right role and proved the fix: Appendix B cited
  `ops.cpp:3959` and `:3977`, and `grep -n` in the checkout `tests/golden/gen/run.sh:12` names
  prints 3960 and 3978. It reported the deviation with the command output, exactly as the citation
  lesson asks, and no round went on it.
- Hygiene held: the sensitivity probe ran under `$TMPDIR`, not the worktree; no whole-tree mutation
  pass; and the plan's mutation prediction (11 generated, 2 invalid, 9 planted, 9 killed, 0
  equivalent) was reproduced exactly, so `no-surviving-mutants` carried information this round.
- The evaluator planted the five things the tool cannot reach (accumulator *type*, the two same-typed
  arguments swapped, two `.little`→`.big` endianness flips, the multiply order), and each plant that
  killed confirmed a different claim — including the doc comment's "moves 919 of the 2 560 values".

## What went wrong

- **The plan's tail went unwritten, and the checker could not see it.** Attempt 1 wrote §1–§9 and
  Appendices A and B and stopped; §3, §4.3 and §6 cite `Appendix C` five times and the file never
  contains it. Why the factory did not report that gap: `plan_problems` fills `have_appendix` from
  *any* heading containing the string `Appendix X`, and §4.3's own heading is
  `### 4.3 … — the golden comparison (Appendix C)`, so the citation satisfied its own check. The only
  thing the retry prompt named was `sections that have no heading: §2.2` — a two-word citation typo
  under a flat §2 — and the missing 183 lines were found only because the retry planner re-read its
  own text. Had the plan written "§2, assumption 2" (as attempt 2 did), it would have passed
  `plan_complete`, `agent_watch` would have armed its grace, and the implementer would have received
  a plan whose step 4 says "Wire `build.zig` as Appendix C" with no Appendix C: the T-054/T-049
  shape, one round gone. Only luck separated this run from that one, so the fix is the checker
  (Proposals 1) plus the planner verifying the disk itself (guidance).
- **The nit: a fixture parameter no input pins.** Appendix C dictated
  `const rms_norm_epsilon = 9.99999997e-07;` in `tests/golden/ops_test.zig`, and the comment above it
  reads as if the golden validated it. It cannot: for that row `epsilon / mean = 3e-12`, and the
  evaluator's plant of `1.0e-4` — 100× — left `246/246 tests passed`. Root cause is not the
  implementer following the plan; it is that neither §Tests nor a gate asks whether an assertion is
  *sensitive* to a fixture value before treating that value as checked. Same family as the
  vacuous-assert shapes the lessons already list, so it is a lesson, not a new task (the nit itself
  becomes a nits-follow-up backlog entry as usual).
- Nothing else moved: 0 path violations, 0 stalls, 0 timeouts, 0 empty rounds, and no gate failed.

## Changes made

| File | Change | Failure it prevents |
| --- | --- | --- |
| `factory/lessons.md` (All roles, assert/fixture bullet) | A sixth shape the `no-vacuous-asserts` gate cannot see: a fixture *parameter* the output is blind to — perturb it in scratch, and where nothing changes (T-056's `rms_norm_epsilon`, 100×), pin it to the artifact's own record (its README's `Epsilon:` line). Trimmed two redundant clauses in the same bullet to stay at 150 lines. | The matvec and swiglu golden cases carrying the same unchecked epsilon (and any fixture constant whose value only "looks measured"). |
| `factory/agents/planner.md` (Guidance, read-the-disk bullet) | Verify against the disk with `grep -o 'Appendix [A-Z0-9]+' plan.md \| sort -u` beside `grep -n '^## Appendix' plan.md`, and every `§N.M` citation beside a heading of that exact number (a flat §2 has no §2.2); the plan is not finished until the *last* cited appendix is on disk. | A session ending with a cited appendix unwritten (T-056 attempt 1, T-054, T-049), and a citation the checker rejects for a two-word typo while the real gap goes unnamed. |
| `factory/agents/retro.md` (Guidance) | On `planner_attempts: 2`, `diff plan-attempt-1.md plan.md` — the added-line count is what the retry cost (T-056: 192 added, 6 changed: one missing appendix, not a bad plan). Corrected the claim that `plan_problems` reports a missing appendix: its `have_appendix` set is filled by any heading naming it. | A future retro accepting a clean checker over a plan missing its wiring, or treating a cheap continuation-retry as a planning failure. |
| `fitness/manifest.json` | Unchanged. No gate failed, and everything this run met with margin is either `fixed` style contract (`line-length`, `function-length`, `assertion-density`, `explicit-int-sizes`) or legitimately noisy (`fuzz_edges` measured 614/615/618/642 across runs). | Nothing — a ratchet here would be a change "just because". |

Hotspots checked: `tests/golden/ops_test.zig` (686 lines, 3 tasks, +88 here) is the file this area
keeps changing, and each further op case will add ~90 lines to it, but no trouble in this run came
from it, so no refactoring task is proposed.

## Proposals

1. **`factory/iterate.sh`, `plan_problems`: stop a heading that merely *mentions* an appendix from
   counting as that appendix.** In the awk, `have_appendix` is filled for every heading matching
   `/Appendix [A-Z0-9]+/` anywhere in the line; restrict it to headings whose title *starts* with it,
   e.g. `/^#+[ \t]*Appendix [A-Z0-9]+/`. Reproduction on the committed artifact: the checker over
   `factory/runs/T-056/20261121T202455Z/plan-attempt-1.md` prints one line,
   `sections that have no heading: §2.2`, while §3, §4.3 and §6 cite an `Appendix C` the file never
   writes — in the final plan that appendix is 183 lines of `build.zig`, `src/main.zig` and
   `tests/golden/ops_test.zig` wiring. `plan_problems` is what `plan_complete` arms `agent_watch`
   with and what the retry prompt is built from, so this is the difference between a retry that names
   a 183-line gap and an implementer handed a plan whose steps point at nothing. Nothing else in the
   checker changes.

No other proposals: the epsilon nit is already the evaluator's, and no product change, threshold or
backlog decision outside a role's reach came up in this run.
