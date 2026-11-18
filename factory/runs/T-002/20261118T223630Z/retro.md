# Retro T-002 (GGUF header) — attempt 20261118T223630Z

## Outcome

Approved in 1 round: all fitness gates passed first try, zero revise rounds, zero path violations,
zero stalls. 21 tests (12 → 21), 17/17 evaluator mutants killed. The plan's `fitness-prediction`
matched every measured metric except `loc` (647 predicted vs 642 actual, test line-count drift).
Total ~24 min: planner 841 s (58 %), implementer 285 s, evaluator 316 s.

## What went well

- The planner's scratch-tree habit paid again: §5 was a **verified** sketch (compiled, gated) that
  the implementer copied, and the Zig 0.17 facts it needed (`||` for error-set union, not `++`;
  `expectError` with a payload) were settled by compiling, not guessing. Two rounds saved for one
  unknown API.
- The plan carried T-001's evaluator nit 2 forward as a design constraint (one `errdefer` rewind
  makes `parse` all-or-nothing) instead of re-opening the cursor. Nits now cross tasks.
- The plan predicted its own fitness risks and pre-solved the real one (`zig fmt` will not wrap a
  long call): the implementer hit exactly that, used named locals, and declared the deviation.
- Prediction quality is now good enough to be a signal: 15 of 16 metrics exact.

## What went wrong

Nothing blocked the run. Two defects shipped, both authored by the plan's template and copied
verbatim into the product (evaluator nits 1 and 2):

1. `assert(header_size_bytes == 4 + 4 + 8 + 8)` restates the constant's own definition, so it is
   textually a tautology; it only caught the off-by-one mutant because the mutation rewrote one
   of the two sites. Root cause: no rule saying an assert must pin a value that is not the
   definition it is checking — the plan writes the asserts and the implementer copies them, so a
   weak assert in §5 becomes permanent code.
2. `write_header`'s round-trip assert re-decodes with the same `writeInt`/`readInt` pair it just
   encoded, so it tests std, not the layout. Same root cause: "add two asserts per function"
   (the plan contract) is satisfied by both of these without adding any protection.
3. Minor, and it needs no fix: both tasks measured `line_length_max` exactly 98 — the plan keeps
   lines under the 100 gate by hand and the implementer restructures when a planned line is too
   long. It worked twice; the fact was only in this run's plan, so it is now a lesson.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles) | New assertion-quality rule: an assert must pin something independent (`assert(n == 24)`, not `n == 4 + 4 + 8 + 8`); a round-trip that re-decodes with the primitives it encoded checks std, not your layout — assert the literal bytes. | Tautological asserts passing the density gate while protecting nothing (nits 1 and 2, both from the plan's own template). |
| `factory/lessons.md` (All roles, Zig bullet) | Added: `zig fmt` never wraps long calls or trailing comments — keep every line ≤ 98 by hand, split a long call's arguments into named locals. | An implementer discovering the line-length wall only after the first `zig fmt`, per task. |
| `fitness/manifest.json` | `assertion-density` gate raised `>= 2.0` → `>= 2.2` (ratchet.sh passes). T-001 was 2.375, T-002 2.6 — this is the condition the T-001 retro set for revisiting it. | Assertion density drifting down as assert-poor production code grows under a gate 0.4 below actual. |

No prompt guidance changed: both plans' habits (verify by compiling, mutate before approving) came
from the previous retro and produced two consecutive one-round approvals. Adding more guidance
would dilute it.

## Proposals

1. **Two merged nits need a human-sized home.** `src/gguf/header.zig:46` (tautological size assert)
   and `:110` (round-trip assert that tests std's `readInt`/`writeInt`, not the byte layout) are
   already on `main` and no future task touches those lines. The retro may not edit `src/`.
   Suggest folding both into the existing T-011 nit task, or a one-line backlog task.
2. **`assertion-density` may now be the wrong shape of gate.** It counts asserts, so it rewards the
   two vacuous asserts above. If it is going to stay a gate, a measurement that distinguishes an
   assert whose operands are textually independent would be worth building — that is a new
   analyzer metric, so it needs a human decision.
3. **Cursor position from file data is still open** (T-001 proposal 1, unchanged by this task).
   `Cursor.available()` asserts `position <= bytes.len`; the moment T-009 seeks to a tensor-data
   offset read from the file, an unvalidated seek becomes a panic path. Needs a task or a
   backlog note; T-002's `errdefer` only covers in-parse rewinds.
