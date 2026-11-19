# Retro — T-009 Model configuration (attempt 20261119T060232Z)

## Outcome

Approved after 2 rounds. Round 1 passed every fitness gate and its implementation was already
correct — the evaluator ran 33 mutants and killed all 33 — but it still found two defects, both
authored by §4 of the plan: the test helper `parse_fixture` returned a `gguf.File` viewing the
helper's own dead stack frame (a use-after-free across 20 call sites, one `MissingKey` test passing
for the wrong reason), and four container-scope asserts that compare a constant with its own value.
Round 2 was test-only and approved (47 mutants, every non-equivalent one died). Wall clock 2 h 12 m:
planner 2205 s, implementer 3256 s (the largest of the nine tasks), evaluator 2460 s.

## What went well

- The `fitness-prediction` block was accurate for the first time since T-003: predicted
  `fn_lines_max 42 / line_length_max 98 / assert_density 2.54 / tests 94 / loc 4346`, measured
  `40 / 98 / 2.5538 / 95 / 4370`.
- The plan's independence rule — the fixture table spells its keys as literal strings, never the
  `key_*` constants — held through both rounds and is what killed two typo'd key constants in the
  evaluator's mutation runs.
- The implementer corrected the plan's byte arithmetic (entries end at 1202, not the plan's 1194),
  dropped one tautological §4 assert on its own, and added two test cases for mutants its own run
  found surviving (the widest value per integer type; zero/negative/inf/NaN floats).
- The evaluator's evidence was experimental, not rhetorical: it reproduced the dangling-`File` bug
  (94 pass, 1 fail) in a scratch copy, and round 2's regression test kills that same mutant.

## What went wrong

1. **A borrowed buffer with no owner (cost the round).** `gguf.parse` copies nothing, so the
   `File` it returns views the bytes it was handed; §4's `parse_fixture(allocator, fixture)` builds
   those bytes in its own frame and hands the `File` back. Nobody in plan → implement → evaluate
   asked "who owns the memory this returned view points into?" The plan even shipped a doc comment
   asserting the invariant its signature broke ("a caller keeps `buffer` alive"), and the caller has
   no buffer. Root cause: the planner contract asks for exact signatures but never for the *lifetime*
   of what a signature returns, so a helper that returns slices/pointers is specified by shape only.
2. **Unfireable asserts, fourth recurrence (T-004, T-005, T-007, now T-009).** The planner guidance
   told it to use "`comptime` byte maps" as fireable asserts — it did, and produced
   `assert(maxInt(u32) == 4_294_967_295)` (a std constant against its own value, the exact T-004
   shape the lessons already name) plus two asserts on local constants *with the wrong numbers*.
   Because §4 quotes asserts verbatim, the implementer copied them and only the evaluator removed
   them — feedback item 2 and half of round 2.
3. **A measured number that was not measured.** The plan claimed all numbers came from the scratch
   copy, but the fixture size came from a hand-summed per-entry formula
   (`8 + key.len + 4 + value_width`) that omits a string value's own 8-byte length prefix — stated
   in `docs/GGUF.md`. Caught in round 1, so it cost re-derivation rather than a round; the same
   wrongness is what made item 2's asserts doubly useless.
4. **A settled policy that was only half applied.** ef93708 moved mutation runs to the evaluator
   (planner guidance + lessons) but left `factory/agents/implementer.md` saying "Kill your own
   operand mutants before reporting", and the plan's §6 step 7 ordered a mutant campaign. The
   implementer ran 32 mutants (3256 s) and the evaluator re-ran 33, then 47 — the same work three
   times. Not harmful in the outcome, but it is the slowest implement so far, and the plan step and
   the lesson flatly contradict each other.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/agents/planner.md` (Guidance) | new bullet: name the owner of every buffer a returned value borrows; §4 takes the buffer as a parameter, states the contract in the doc comment, and §Tests names the bounds check that fails if the buffer moves back into the callee | the round-1 dangling `File` (feedback item 1, whole of round 2) |
| `factory/agents/planner.md` (Guidance) | rewrote the assert bullet: dropped "`comptime` byte maps" as a suggested shape, fireable only against a derived quantity (`fixture_entry_count == fixture_specs.len`), byte *sizes* pinned on built bytes (`builder.position`, `bytes.len`) — which is also how the number comes out right | the four unfireable asserts (item 2) and the 1194-vs-1202 byte count |
| `factory/agents/planner.md` (Guidance) | §6 Steps must not assign a mutant run to the implementer; §Tests names the case instead | 54-minute implement spent on the evaluator's job |
| `factory/agents/implementer.md` (Guidance) | replaced "kill your own operand mutants" with the settled rule: write every §Tests case including the wrong-operand ones; the evaluator mutates the real code; report a plan step that contradicts this | the plan-vs-lesson contradiction that produced the 32-mutant campaign |
| `factory/lessons.md` (All roles) | merged into the assert lesson: constant-compared-with-its-own-value and runtime-twin-of-a-comptime-assert are the two shapes that still pass every role; byte arithmetic goes on built bytes; a fixture's keys are literals, not the constants under test | items 2 and 3 reaching code again; keeps the fixture-keys rule where every role reads it |
| `fitness/manifest.json` | **no change** | every non-fixed gate already sits at its tightest value (`build/test/fmt == 1`, `parse_errors 0`, `todo_count 0`, `tests` no_decrease) and the style limits are `fixed`, so there is nothing to ratchet in current code (density 2.5538 vs floor 2.0, `fn_lines_max` 40 vs 70) |

## Proposals

1. **The contract's "~300 changed lines" split signal is now routinely exceeded by tasks whose bulk
   is tests.** T-009 added ~760 lines in one file, roughly half of it the GGUF fixture and its 13
   tests; the plan noticed, offered a split, and shipped whole — approved in 2 rounds. Decide: count
   product lines only, raise the number, or drop the test-only escape so plans stop offering splits
   the orchestrator never takes.
2. **The run was judged against a manifest that changed mid-run.** The worktree branched at
   `149977f`, before `365c006` (function-length 70, assertion-density 2.0, both `fixed`) and
   `77e1d3f` (new metrics), so both rounds were evaluated at `fn_lines_max <= 45` and
   `assert_density >= 2.5` while `fitness.json` compares values recorded under the old and new
   definitions. Decide: have the orchestrator rebase each attempt onto current `main` before
   implementing, or stamp the manifest version into `fitness.json`/`history.jsonl` so history stays
   comparable.
3. **Roadmap work-queue item 7 (an automated mutation fitness function) is the way to stop paying
   for mutation three times per task.** Until it exists, the implementer and the evaluator each burn
   20–40 minutes building scratch copies of the same mutants; prioritizing it is a human call.
