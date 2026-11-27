# Retro for T-096: Adding a `Config` field changes one table, not four pinned counts

## Outcome

Approved in one round, every gate green, two product paths and 405 diff lines: `key_reads`,
`fixture_specs` and `config_print_fields` now own the counts and the printed field list that
`src/model/config.zig` and `src/cli/inspect.zig` used to hand-pin. Planner 3 273 s, implementer
1 577 s, evaluator 1 306 s, one planner attempt, `plan_problems` 0, `plan_files_applied` 2,
mutation 6 planted / 6 killed / 0 survived, no timeout, no stall, no path violation. The
implementer's round went almost entirely to auditing the plan: 11 Deviations, ten of them a plan
claim that is false or contradicted by another part of the same plan, and `## Nits: None`.

This is the third attempt at T-096. The first two ended "the planner produced no plan" after
10 818 s and two timeouts; the humans' answer split the task (fields deferred to T-106 and T-107)
and added the resume-a-planner-with-no-`plan.md`-at-half-timeout mechanism. This attempt planned
in 55 minutes and shipped in one round.

## What went well

- **The split bought the whole run.** The task now adds no field and no key, so the plan is two
  files and three tables, and its appendices are the change: `src/cli/inspect.zig` came out of
  Appendix B byte-identical, and `src/model/config.zig` differs from the verbatim-applied fence by
  15 insertions / 17 deletions in 9 hunks — exactly the ones the report lists, per the evaluator's
  independent `patch -p1` rebuild.
- **The acceptance probe measured the acceptance criterion.** One `Config` field, one `key_reads`
  row, one `fixture_specs` row and *no* `config_print_fields` row: `29/29 steps; 301/301 tests`,
  exit 0, and the evaluator re-ran that same probe in its own copy. `real-model-inspect` stayed
  byte-identical to `fitness/holistic/inspect.expected`, and the derived fixture literals sum to the
  base's pinned `1 202` / `1 216`, so nothing moved. No probe line survived (`grep -c
  dual_hidden_size src/model/config.zig` → 0).
- **The implementer treated every dictated comment as a claim and probed each one**, pasting the
  compile errors and exit codes: three compilation errors for the short-table postcondition, a
  hand-planted prong change that dies in `build_fixture`, the 48-byte pin that only adds up as 8 +
  20 + 4 + 8 + 8. It added no product line the plan had not written and left `inspect.zig` alone.
- **The evaluator measured everything, including the plan's own arithmetic**: it rebuilt the
  appendix tree to audit scope, recomputed the 25/25/26/25 table facts by hand, and hand-planted
  what the tool's operators cannot reach (a row permutation, a row swap, `=> 4` → `=> 2`) — all
  died. Its `## Nits` is empty and its Notes are honest about the three asserts no input can reach.
- `plan_prediction` matched `plan_actual` on nine of eleven keys; the two that differ are `loc`
  (+4) and `asserts` (−2), both consequences of the nine appendix repairs the plan could not foresee.

## What went wrong

- **The plan contradicted itself in four places and no checker saw it.** §9: "no
  `@setEvalBranchQuota`" while Appendix A ships `@setEvalBranchQuota(100_000);` (the implementer
  deleted it and measured the 26-row walk compiling without it). §8: "25×26 at the base and 26×27 in
  the probe, both of which compile (measured)" — the same appendix then asks for a quota. §7
  describes §7.4's expectation as derived from `config_print_fields` while Appendix B ships a
  literal block (the shipped form is the better one: a derived expectation survives a permutation of
  two equal-valued names). And `task.md` puts the probe in `$TMPDIR` while §6 step 4 applies
  Appendix C in the tree and reverts it. Each cost an arbitration paragraph; the §9 one decided what
  code shipped.
- **A task whose whole point is one owner per count was given a second owner by its own plan.** §4
  dictates `const fixture_header_bytes: u64 = 24;` ("Signatures are exact") while
  `src/gguf/header.zig:34` already owns `header_size_bytes: u64 = 4 + 4 + 8 + 8` and `:47` asserts
  it is 24. The grep that catches this is of the *value*, which no rule asked the planner to run.
- **Five dictated comments were false, and the sixth was a false claim about the factory's own
  tool.** "The three tags the fixture never writes" (its first row writes `.string = "qwen4exp"`,
  and §7.2's next sentence pins that row to 48); "the value a 9-byte name" (`"qwen4exp"` is 8, and
  the same test's 48 only adds up as 8); "`@field` refuses a row naming no field at compile time"
  (product code reads `read.key`, never `read.field`); a postcondition comment describing an assert a
  shorter table would trip (a shorter table never reaches it — `error: non-matching for loop
  lengths`, three compilation errors); and §4's "the mutation tool moves a prong (`=> 4` -> `=> 2`)
  and §7 item 2 catches it", which no operator in `fitness/analyzer/src/mutants.zig` can plant, so
  the only real evidence was the evaluator's hand plant. Four of these were one grep over a block
  the plan already held.
- **The task's enumeration was copied rather than checked.** `task.md` names "four pinned counts"
  and §2 lists those four, while a fifth bare count — `an implementation that read the 25 keys` — sat
  in a test comment in the file being rewritten and would have gone false with T-106's first field.
  The implementer found it by grepping the *shape* (`grep -nE "\b(2[0-9])\b"`), not the list.
- **§6's counts were labelled measured and are wrong by three lines**: `235 116` / `wc -l 1031`
  against `232 116` / `1028` and `560`, measured independently by the implementer and the evaluator;
  and step 3's "the test count is lower by the probe's rows" is unfalsifiable, because the probe adds
  no test declaration (both cold runs print `610/610`). `plan_problems` reported 0: it compares a
  fence with its own heading, not the plan's §3/§6 claims with the tree the fences produce.

## Changes made

- `factory/lessons.md` (Planner, sweep lesson): a task that *enumerates* its own instances is a
  sweep too — grep the shape over every file in scope, never the list. Prevents: Deviation 7, a
  hand-written count shipping inside the file the task rewrites, false the first time a field is added.
- `factory/lessons.md` (Planner, dictated-comment lesson): a comment naming where an input fails
  must quote the error the build actually prints. Prevents: Deviation 3 and the Notes' three asserts
  that no input can reach — the comment described a runtime state a comptime front-run makes
  unreachable (`non-matching for loop lengths` fires first).
- `factory/agents/planner.md` (the arithmetic/ownership bullet): before dictating a literal, grep
  its *value* among `pub const`; if it has an owner, name that constant or say why the copy is
  independent. Prevents: Deviation 2, the second owner of 24 in a one-owner task.
- `factory/agents/planner.md` (the §9 bullet): §9 is graded against the plan's own fences — grep
  each name a §9 line bans through the fenced blocks. Prevents: Deviation 1, where the implementer
  had to choose which half of the plan to obey.
- `factory/agents/planner.md` (the §7 kill-claim bullet): a claim about **what the tool plants** is
  a claim about `fitness/analyzer/src/mutants.zig`'s operator list, and that list touches no `switch`
  prong and nothing inside a `test` body. Prevents: Deviation 10 and the Notes' second bullet — a §4
  promise of protection that only the evaluator's hand plant delivered.
- `factory/agents/retro.md` (Guidance): one bullet — read `mutants.zig` before accepting a plan's
  mutation promise, and `git apply --numstat` the plan's own fences before accepting its §6 `Check:`
  lines. Prevents: a retro taking "the mutation tool catches this" and "1031 (measured)" on trust.
- `factory/lessons.md` is back to exactly 150 lines: the mutation-pass cost lesson is merged into the
  Implementer's mutation lesson rather than kept as a separate paragraph. `factory/agents/planner.md`
  is at 9 095 words against its 9 100 cap, paid for by deleting six dated passages (the T-056 retry
  cost, the ggml bit-paste, the `alloc_sites` typo, T-084's wall-clock detail, T-077's §7 items 7–8,
  and one duplicated golden-test citation). No implementer or evaluator prompt changed: this run's
  only implementer-side work was repairing plan claims, which is the planner's failure.
- `fitness/manifest.json`: unchanged. Every numeric gate that is not a fixed TigerStyle number is
  already at 0 or 1, `tests-never-shrink` and `fuzz-tests-never-shrink` already ratchet temporally,
  and `citations_bad` (9) cannot become a gate without loosening anything. Nothing was tightened
  because this run's numbers had no margin to ratchet on.

## Proposals

1. **`plan_problems` should check the plan's line-count claims against the tree its appendices
   produce.** The orchestrator is the only role that holds both: it applies the fences
   (`plan_files_applied: 2`) before the implementer starts, so one command pair —
   `git diff --numstat <base>` and `wc -l` per touched path, compared with §3's table rows and every
   §6 `Check:` line that names that path — would have reported the mismatch at plan time. T-096's §6
   step 1 promised `235 116` and `wc -l 1031`; applying Appendix A and B verbatim gives `232 116` and
   `1028` / `560`, measured twice (implementer `$TMPDIR/base`, evaluator `patch -p1`), with
   `plan_problems` 0. The checker today compares a fence with its own heading and with §3's `+N`,
   which is how T-058 and T-065 got caught; this is the case where §3 and the fence *agree* and §6's
   absolute `wc -l` does not.
2. **T-106 needs a decision on who owns the field↔row pairing.** The shipped design pairs each
   `Config` field with its `key_reads` row by *index*, and `Key_read.field` exists only so that one
   test (§7.1's name comparisons) owns that pairing — the evaluator's row-swap plant is the only
   thing that would notice a mis-ordered row. §4 justifies the index by saying a comptime name
   lookup was "measured to be unreliable here", and the evaluator could not reproduce that
   measurement. T-106 adds the first new fields, so decide then: either its plan reproduces that
   measurement in the open, or the pairing becomes a compile-time check and the invariant stops
   having a single test as its sole owner. The evaluator's words: "that is a plan question, not a
   defect in this change."
