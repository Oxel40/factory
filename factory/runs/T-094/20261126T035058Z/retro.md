# Retro for T-094: Explicit integer sizes in the golden test files

## Outcome

Approved in one round, every gate green, no path violation, stall or timeout, and
`plan_prediction` equal to `plan_actual` on every key: the planner wrote the whole change as three
`git apply` fences (1 502 patch lines, `plan_files_applied: 3`), the orchestrator applied them, and
the implementer spent 915 s verifying that and deleting four inert casts the fences had missed.
`usize_count` 183 → 0, the task's first acceptance branch, with no std-forced survivor. Everything
this run produced was in plan *prose*: four Deviations and three discounted §5/§7 claims, all
numbers or file-content descriptions the plan never re-measured, and all caught by a grep.

## What went well

- Plan-as-patch for a sweep task is the cheap shape: planner 2 897 s, implementer 915 s, evaluator
  1 440 s, one round, 612 product lines. The implementer proved conformance mechanically
  (`git apply -R --check` of each fence) instead of reading the diff, and the evaluator proved it
  the other way (`git apply` of the same fences onto a fresh base export, then `diff -r`): the four
  lines that differed were exactly the four declared Deviations. Nobody argued about scope.
- The implementer applied the plan's *rule* over the plan's *fence* and disclosed it. §4.3 says
  inert casts are deleted; Appendices A and B do that and Appendix C left five. Four of those were
  identity casts, the implementer deleted them, named the fifth (operand now `u64`) and showed the
  mutation pass unchanged after the edit. That is the right resolution of a plan/fence clash, and
  the alternative — copying the fence verbatim — would have shipped dead casts into an approved file.
- The evaluator's 10 hand plants are what carried this round: the tool planted 4 of 17 generated
  mutants (13 did not compile) because the diff is inside `test` blocks. Its plant 9 (`head_count =
  25` → `error: reached unreachable code`) is the evidence for §7 item 3's comptime-anchor claim,
  and its "no value moved" proof is the multiset of numeric literals and `for` iterables per file,
  independent of the suite. It also flagged its own over-strong sentence in plant 8 rather than
  filing a nit for it, and filed `## Nits: None` honestly.

## What went wrong

- **§4.3's site list was a recollection, not a sweep over §3's own file set.** It counted 8 inert
  `@as(u32, @intCast(x))` sites ("5 dense, 3 gdn"); the base holds 13 (5 / 3 / 5). The rule was
  right and the fences applied it to two of the three files §3 names — so the run's only real code
  consequence was four dead casts Appendix C shipped, and it survived only because the implementer
  chose the rule over the fence. Why no gate: no checker reads a prose count against the tree.
- **A §6 Check line and a §7 test line dictated a command output no command produces.** Both say
  `27/27 steps succeeded; 53/53 tests passed` for a `zig build test --summary all` that prints
  `549/549` cold and `27/27` warm, in the base tree as well as this one. Same shape as T-035's "180
  in the main step": a number typed instead of pasted, now repeated in two sections, so it reads as
  corroborated. Cost: one Deviation, one Notes paragraph, and a §7 "all 439 pass" item whose quoted
  evidence is false even though the claim is true. T-093's proposal 2 (run the plan's `Check:` lines
  before round 1) is exactly the missing machinery, and this is its second case.
- **The `fitness-prediction` block was retyped, not pasted**: `assert_density`
  `2.080971659919029` where the analyzer prints `…19028`. Harmless, but it makes every other number
  in that block unauditable by eye, and it cost Deviation 4.
- **§5 and §7 describe files they did not re-read.** §5 offers `tests/golden/conv1d_test.zig` as the
  "`u32` for element counts" template; conv1d writes `window_values: u64`, `channel_count: u64`,
  `taps: u64` and `fn value(bytes, index: u64)`. §7 item 2 cites "dense's per-case `input_checksum`"
  — `dense_attn_test.zig` contains no `checksum` — and labels `readme_worst_ulp = 3984` "FNV-1a",
  though it is a ulp count compared against the generated README's text. Nothing shipped from these,
  because the landed rule matched `sample.zig`/`compare.zig` (the better anchor) and the evaluator
  re-grepped each. But the plan's exemplar was wrong, and an implementer that followed §5 literally
  would have written `u64` counts.

## Changes made

- `factory/agents/planner.md`, the `fitness-prediction` bullet: added T-094's doubled `53/53`
  build-summary line beside T-035's "180 in the main step", and the retyped block float. Prevents: a
  §6 Check/§7 evidence line that no command can satisfy, and a metrics block that cannot be audited.
- `factory/agents/planner.md`, "a table's rows come from a command" bullet: `grep -c` for *how many
  sites a pattern has* runs over **every** file §3 names. Prevents: the §4.3 8-vs-13 site list, and
  the fence that quietly keeps the sites a rule never enumerated.
- `factory/lessons.md` (Planner, merged into the existing "what another file contains is grepped
  here, never recalled" sentence): a §5 named template's convention and a §7 cited field are that
  same claim. Prevents: an exemplar the implementer follows into the wrong width, and evidence
  sentences naming a field the file does not have.
- `fitness/manifest.json`: nothing. The only gate this task touched, `explicit-int-sizes`, is marked
  `fixed: true` (so the retro may not change it in either direction), and with the previous history
  entry at 0 its `no_increase` already behaves as a hard zero — any new `usize` fails the round,
  which is what the backlog entry asked for. Every other non-zero-margin row is `fixed` or
  human-owned (`unlisted_areas`, `fuzz_edges`, `allocation_sites`).

## Proposals

1. **Build T-093's proposal 2 now: the orchestrator runs the plan's own `Check:` lines before round
   1.** It already applies the plan's fences and records `plan_files_applied`, so it can parse the
   `command → expected` pairs in §6 and report a mismatch as a plan problem. T-094 supplies the
   second case and a sharper one: its §6 step 6 and §7 item 1 expect `53/53 tests passed` from
   `zig build test --summary all`, which prints `549/549` cold. Two of this run's four Deviations
   were that Check never running.
2. **Make `mutants_invalid` a tracked metric row.** `fitness/mutate.sh` already computes it
   (`mutants_invalid 13` here, out of 17 generated against 612 changed lines) but only the fitness
   prose carries it, so the table shows `mutants_planted 4, survived 0, pass`. On an all-test diff
   that row reads as evidence when it is the *invalid* count that says where the tool could not
   reach. Related to T-092's proposal 2 (a data-declaration operator; mark `no-surviving-mutants`
   vacuous when `mutants_generated == 0`) — same operator family, one metric wider.
3. **Backlog candidate: one case-record type for the golden op harnesses.** The churn×size table's
   top rows are these three files (`dense_attn_test.zig` 5 tasks / 1 431 lines, `hc_mix_test.zig`
   5 / 1 095, `gdn_step_test.zig` 5 / 951), and T-094's 612 lines are one edit typed three times:
   each file declares its own `const Case` with the same `first_byte: u64, last_byte: u64` prefix
   (dense `:143`, gdn `:72`, hc `:103`) plus op-specific fields, while `tests/golden/compare.zig`
   already exports a `Case` with those two fields and `sample.zig` owns `OpCase`. Hoisting the
   shared fields there would have made this a one-file change — and the 189 `usize` this task swept
   came out of the same copy-a-sibling chain. The humans decide whether three op-specific structs
   are worth a shared one; it interacts with T-092's proposal 4 (`build.zig`'s golden module list).
4. **Standing `citations_bad` checker (accepted in T-079, T-080, T-083, T-087, T-092) — note the
   scope.** This run shipped no line-number citation nit, but three more claims about *named files*
   went uncaught by any checker: §5's conv1d width convention, §7's dense `input_checksum`, and the
   FNV-1a label on a ulp count. If the checker only validates `path:NNN`, it would not have seen
   these; a rule that greps a symbol or convention a section attributes to a named file would.
