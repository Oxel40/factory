# Retro T-001 (GGUF byte cursor) — attempt 20261118T220112Z

## Outcome

Approved in 1 round with zero revise rounds, zero path violations, zero stalls. All fitness gates
passed on the first try, and the plan's `fitness-prediction` matched actuals on 7 of 8 metrics
(the `loc` miss was scope, not error: the plan predicted the new file, the analyzer counts the
whole tree). Total ~30 min: planner 1020 s, implementer 420 s, evaluator 420 s.

## What went well

- The planner **built and measured its sketch** in `$TMPDIR/proto` (plan §5, §8) before writing
  the plan: exact metric predictions, every Zig 0.17 signature verified by compiling, and an
  implementer that mostly copied working code. The planner's 17 minutes bought the one-round
  approval; this is the factory's best lever, not waste.
- The evaluator did not trust green tests: it mutated the implementation 11 ways in a scratch
  copy and killed all 11. That is real evidence for the APPROVE.
- Both implementer deviations were declared, tiny, and coverage-equivalent; the concerns section
  flagged the u64-index assumption before anyone had to find it.

## What went wrong

Nothing failed. Two frictions, both minor:

1. Zig 0.17 gotchas (`**` array repeat, `@typeInfo` tag casing, `readInt`'s fixed-array pointer,
   container-scope `comptime` form) were discovered by sketching — good — but the discoveries
   lived only in this run's plan and die there. Next task's planner would rediscover them.
   Root cause: no place where discovered facts accumulate. (The lessons file now carries them.)
2. `loc` predicted 341, actual 380: the plan measured its new file while the analyzer measures
   all of `src/`. Root cause: the prediction recipe never says which scope to measure.

Considered and rejected: tightening `assertion-density` 2.0 → 2.25. Actual is 2.375, margin
0.125 on a ratio over only 8 functions; the plan itself noted naive code lands at ~2.0, so the
existing gate is already pulling its weight and 2.25 would risk false failures on future parser
tasks with fewer assert-able functions.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` | Extended the Zig 0.17 lesson with the four gotchas this run verified (`@splat`, lowercase `@typeInfo` tags, `readInt` `*const [N]u8`, container-scope `comptime { }`). | Re-sketching already-known API facts; guessed signatures costing a round. |
| `factory/agents/planner.md` (Guidance) | "Build the plan before writing it": compile the sketch in `$TMPDIR`, run `fitness/run.sh` there, and put **measured** numbers in `fitness-prediction` over the **whole tree**. | Ungrounded predictions and revise rounds; the `loc` scope mismatch (341 vs 380). |
| `factory/agents/evaluator.md` (Guidance) | Mutation-kill the tests before approving (mutate bounds/endianness/validate-order in a copy; each mutant must fail a test). | APPROVE resting on "tests pass" instead of "tests fail when the code is wrong". |
| `fitness/manifest.json` | `function-length` gate tightened `fn_lines_max <= 70` → `<= 50` (measured 15; ratchet.sh passes). | Long functions creeping to the style cap on later tasks; wide-unused gate. |

## Proposals

1. **T-002 plan must handle file-driven `position`.** `Cursor.available()` asserts
   `position <= bytes.len`; that is correct today but becomes a panic path the moment a parser
   sets `position` from an offset read out of the file (evaluator nit 2). T-002's plan should
   validate before setting position, or give the cursor a validated seek. Backlog note for the
   T-002 task text — I cannot edit `BACKLOG.md`.
2. **Gate `todo-markers`?** `todo_count` is 0 and advisory; turning it into a gate would force
   deferrals into the backlog instead of code comments. Human call, since it constrains how
   plans defer work.
3. **Revisit `assertion-density` after 2–3 merged tasks.** One data point is not enough to
   ratchet a ratio gate; if it settles ≥ 2.25 across tasks, raise it then.
