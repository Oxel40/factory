# Retro T-004 (GGUF tensor types) — attempt 20261118T235500Z

## Outcome

Approved in round 1: every fitness gate passed first try, the diff was exactly the two planned
files, and the plan's `fitness-prediction` matched the measured tree on 12 of 13 metrics (`loc`
1524 → 1526, two comment lines). Cheapest attempt so far: 1950 agent seconds (planner 930,
implementer 600, evaluator 420) against T-003's 2580. The evaluator approved after a 14-mutant
run with two survivors, one of them a real test gap that I reproduced myself.

## What went well

- **The plan was compiled before it was written** (plan §7 "compiled and run in a scratch copy",
  §8 measured), so implementer time went to transcription and verification, not discovery: 600 s,
  no Zig signature guessing, all gates green first pass. Four consecutive one-round approvals.
- **The implementer repaired a plan hole instead of copying it.** Plan §4's constants table claimed
  `tensor_type_id_max` was read by a `from_u32` postcondition that §4's own code did not contain;
  the implementer kept the function bodies verbatim (so density stayed at the predicted 58/22) and
  made the constant's reader real at comptime scope with an assert that can actually fire. Declared,
  argued, and endorsed by the evaluator. It also falsified its own new test by perturbing an
  expected literal, which is the only way to catch a test file that never gets compiled.
- **The evaluator's mutation pass is doing the work no metric can.** 14 named mutants, 2 survived,
  and the survivor it cared about came with the exact one-line fix. It approved rather than burning
  a round on a non-blocking gap, which is the right call: the nit is already scheduled as T-014.
- Scope discipline on both sides: no error-set constant, no extra tensor types, no decoders; the one
  addition beyond the task text (`TooManyElements`) was argued in the plan as an overflow guard and
  re-argued by the evaluator's arithmetic.

## What went wrong

1. **A guard-order claim with no input that distinguishes the order — second task in a row.** Plan
   §4 made "order matters (limit, then divisor, then remainder)" a design point, and test 6 was
   written to prove the limit is what refuses: every over-limit input was deliberately
   block-aligned (`aligned_max = maxInt(u64) - 31`, `row_elements_max + 256`, and F32 whose block is
   one element). That is exactly what makes the order unobservable. I reproduced it in a `$TMPDIR`
   copy: with `if (elements > row_elements_max)` moved below the `%` check, all 42 tests still pass;
   adding `row_bytes(.q4_k, row_elements_max + 1)` → `error.TooManyElements` fails the mutant
   (41/42). So why did the existing lesson not stop it? It is phrased as *"a test comment makes a
   claim"*; here the claim lived in §Design prose, and the plan's own cleverness — inputs crafted so
   only one guard can possibly fire — removed the discriminating input rather than supplying it.
   Cost zero rounds this time; T-005 multiplies `row_bytes(dims[0])` by the other dimensions and
   will reorder this code, where it stops being cheap.
2. **An unfireable assert and an inert declaration shipped from the plan — fourth task in a row with
   this class** (T-001 nit 1, T-002 nits 1–2, T-003 nits 1–2, T-004 nit via the constants table).
   `assert(tensor_type_id_max == 42)` compares a constant with its own definition; the lesson that
   forbids it exists, so the gap is mechanical: the plan writes a prose table of constants with a
   "read by" column and never checks that column against the code it wrote underneath. Only the
   implementer's judgement kept it out of the product.
3. Nothing else. No path violations, stalls, timeouts, revise rounds, or fitness failures; planner
   wall time fell from 1785 s to 930 s while its predictions stayed exact.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner) | Rewrote the test-claim lesson to cover **any** plan claim, including §Design prose about guard order, and added the shape that recurred: two guards on one input need an input that trips both and expects the first guard's error (`row_bytes(.q4_k, row_elements_max + 1)` → `TooManyElements`, verified to kill the reordered-guard mutant); an input crafted so only one guard can fire pins the guard's existence, never its position. Merged, not appended. | The surviving mutant the evaluator found and I reproduced: a shipped guard order that no test can break, about to be reordered by T-005. |
| `factory/lessons.md` (Planner) | Extended the "nothing the plan declares may be inert" lesson with the mechanical check: cross-check the constants table's "read by" column against the §4 code below it, and never pair a limit with its own literal (`assert(tensor_type_id_max == 42)`); pair it with something independent (`@backingInt(TensorType.q2_0) == tensor_type_id_max`). | A limit whose only reader is an assert that cannot fire, planned in §Design and copied verbatim into `src/`. |
| `factory/lessons.md` (All roles) | Zig bullet: "all three tasks so far sat at exactly 98" → four. Keeps the fact the line-length decision below rests on current. | — |
| `fitness/manifest.json` | **No change, deliberately.** `assert_density` 2.636 vs a 2.2 gate looks free, but T-003's open proposal 1 stands and this run planned another unfireable assert: raising a gate that counts asserts pushes toward exactly that filler. `fn_lines_max` has sat at 40 for two tasks and 45 is no less arbitrary than 50 while the implementer contract forbids splitting to dodge it. `line_length_max` 98 vs 100: 98 is the plan's hand-practice, `zig fmt` can legitimately emit a 100-column line, so the gate is not the binding constraint. | — |

## Proposals

1. **Measure the mutation run (T-003 proposal 2, now with a price tag).** The evaluator's
   planted/killed counts live only in prose. To write a lesson about this run's surviving mutant I
   had to re-run the mutation by hand in `$TMPDIR` to confirm the claim was true before acting on
   it. Add `mutants_planted` / `mutants_killed` to the analyzer or the `metrics.jsonl` line; a gate
   on it needs a defined mutant set, so measure first.
2. **Put the guard-order test in T-005, not T-014.** `BACKLOG.md` is human-owned, so: add to T-005's
   acceptance one line — an element count that is *both* over `row_elements_max` and not a multiple
   of `block_elements` must yield `TooManyElements`, not `NotBlockAligned`. T-005's `byte_count`
   reorders and reuses `row_bytes`; pinning the order in the task that changes it is cheaper than a
   later nit task, and it makes the next evaluator's mutant die by construction.
3. **`assertion-density` still measures count, not independence** (T-003 proposal 1, open, now
   confirmed by a fourth task). A textual-independence measurement over an assert and the statements
   above it would have caught all seven vacuous asserts found so far, including this run's
   `assert(tensor_type_id_max == 42)`. Until it exists, please do not let the retro raise this gate.
