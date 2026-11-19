# Retro T-008: Model shard names and tensor lookup (attempt 2)

Run: `factory/runs/T-008/20261119T082330Z` — approved after 2 rounds.
planner 1427 s, implementer 2026 s, evaluator 1141 s (4594 s ≈ 77 min). Fitness gates passed in
both rounds; `first_round_fitness_pass` true, so the revise round was bought entirely with
*tests*, not with build or style.

## Outcome

The split T-008 (shard-name derivation plus `find_tensor` over an in-memory `ModelFiles`) landed in
one file, and the code itself was right the first time — round 2 changed no production line, only
tests, fixtures and comments. The evaluator's round-1 pass planted 27 mutants and found two
survivors plus two unfireable asserts and one stale fixture literal; those four items were the
whole revise round.

## What went well

- The human split (memory mapping → T-018) turned the task that timed out at 3197 s into one the
  planner finished in 1427 s with a full prototype and a `fitness-prediction` that came true to
  four decimals (`assert_density` 2.5915 predicted, 2.591549 measured; `tests` 106/106, `loc` 5019
  vs 4928 predicted).
- Plan conformance was complete and deviations were all repairs, each with a diff-level rationale;
  round 1's deviations 3–5 each closed a mutant the plan's §7 had missed (unregistered-slot bound,
  the 25-byte wrong-extension name, both same-error orderings for `index < 1`).
- `find_tensor`'s `catch unreachable` — the one judgment call — was challenged in round 1, then
  *verified* in round 2 against `tensor_info.zig:99` and `file.zig:151-165` rather than accepted.
  That is the evaluator reading code, not reports.

## What went wrong

1. **The plan claimed a guard chain was pinned and had pinned only part of it.** §Assumption 5 said
   the order `TooManyShards → InvalidShardIndex → PathTooLong → name` is "each pinned by a test that
   trips two guards at once", but the two `InvalidShardIndex` conditions are separate lines: the
   capacity-guard case ran only for `index < 1`, so moving `if (index > count)` below the capacity
   guard answered `PathTooLong` and all 83 tests passed. *Why was the case missing?* §7 tested each
   index guard against a well-formed name and full buffer, and the ordering case was written once
   per error value rather than once per condition. The existing lesson ("two guards need an input
   that trips both") was followed literally for the pair it names and missed the sibling.
2. **The plan authored two unfireable asserts and the implementer copied them** —
   `assert(first_data_bytes == first_shared_offset + first_shared_bytes)` restates the line that
   defines it. *Why, after T-007 (six vacuous) and T-009 (four)?* The planner Guidance the T-009
   retro wrote says a `comptime` byte map "is fireable only against something **derived**"; the
   planner derived it from the very constants being defined. The factory's own wording asked for the
   shape the factory then spent a feedback item deleting.
3. **The fixture overlapped and its own prototype was green.** §7 wrote `embd_bytes = 72 // 4 x 18`
   and, on the next line, `second_shared_offset = 64`. `builder.add_tensor` accepts any offset and
   `parse` only checks alignment, so the plan's claim that 64 "is refused" was wrong, and the
   compiled prototype passed because no assert related the two ranges. The consequence (item 3: a
   `// 98` comment left stale when the implementer moved the offset to 96) is the symptom; the cause
   is a fixture that checks its own totals but not its own layout.
4. **`count == 0` was untested**, so `index > count` survived as `index > count and count != 0`.
   The plan tested both *ends* of the index range and never the degenerate value of the other
   operand.
5. Cost side: 83 mutants were planted by hand this run (22 implementer, 27 + 34 evaluator) — three
   roles building the same scratch copies. The implementer did it against §6 step 8 and the
   implementer lesson, and it paid (three of its survivors would otherwise have been round-2
   feedback), which is evidence about the process, not against it.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles, assert lesson) | added the shape "a constant compared with the sum of the constants that *define* it", with T-008's two asserts and the stale `// 98` | item 2/3, and the same shape in the next task |
| `factory/lessons.md` (Planner, claims lesson) | in a guard chain, one both-guards input **per condition**, not per pair; and no order is "impossible to pin" (well-formed name + 4-byte buffer) | item 1 (`index > count` mutant) |
| `factory/lessons.md` (Planner, operand lesson) | a caller-supplied bound needs its degenerate value too (`count == 0` against a weakened `index > count`) | item 4 |
| `factory/agents/planner.md` (Guidance) | replaced "a `comptime` byte map is fireable only against something **derived**" with "against a measured *literal* or something from another source — never the sum of the constants it defines" | item 2 at its source: the sentence that requested the vacuous assert |
| `factory/agents/planner.md` (Guidance) | a green prototype only catches arithmetic that *fails* a test, so §Tests' `comptime` block must assert the fixture layout (`assert(embd_bytes < second_shared_offset)`) | item 3 caught in the planning round instead of a revise round |

No fitness change: every non-fixed gate is already at the tightest value the tree meets with margin
(`tests` no-decrease, `todo_count` 0, `parse_errors` 0) and the rest are `fixed` style limits. The
two real gaps this run — an unpinned guard order and a self-referential assert — are not measurable
by the current analyzer.

## Proposals

1. **Automated mutation check (roadmap work-queue item 7; re-raised with numbers).** This run
   planted 83 mutants by hand across three roles (implementer 22, evaluator 27 then 34), roughly a
   third of the 77-minute wall clock, and the *same* two survivors still needed a second round.
   A mutation fitness function over `shard_path`-class pure functions would remove the duplication
   and, more importantly, stop plans asserting kill claims they never verified.
2. **Vacuous-assert detector in the analyzer.** New metric (e.g. `vacuous_asserts`, `<= 0` as a
   gate): flag `assert(x == <expression built only from the constants in x's own definition>)`,
   a constant compared with its own value, and a runtime twin of a `comptime` assert. It recurs:
   T-007 six, T-009 four, T-008 two — four of the last five tasks spent round-1 feedback deleting
   asserts, and `assertion-density` is fixed at 2.0 so the metric cannot catch them.
3. **Planner contract: §Tests must carry a guard-order table** — one row per *adjacent pair of
   conditions*, each naming the input that trips both and the expected first error. §Assumption 5
   of this plan asserted a four-guard chain was pinned from three cases; a table makes the missing
   row visible before implementation. This is a contract change (the planner's Contract section),
   so it needs a human decision.
