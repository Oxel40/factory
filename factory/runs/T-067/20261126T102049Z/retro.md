# Retro for T-067: Move the quant test fixture out of `src/quant/dequantize.zig`

## Outcome

Approved in one round: all 32 gates green on the first fitness run, the plan applied 3/3, and the
implementer changed no line of the tree at all — its 841 s went to running the plan's own §6/§7
checks against the applied files and both mutation runs. `plan_prediction` equals `plan_actual` on
every metric. 915 diff lines over three files (`src/quant.zig` +1, `src/quant/dequantize.zig` −452,
new `src/quant/testing.zig` 462), planner 2 312 s, implementer 841 s, evaluator 1 171 s; no retry,
timeout, stall or path violation. The task closed the hotspot `task.md` named: `dequantize.zig` went
841 → 389 lines and is off the churn×size top ten.

## What went well

- A move was *proved* as a move rather than asserted: §3's line arithmetic (`new_line = base_line −
  379`), and the two byte-diffs of §6 step 4 print nothing. The evaluator did not stop at the plan's
  four sample points — it diffed all 439 moved lines and the retained 389, and counted the 13 dropped
  lines one by one.
- plan-apply did its job: the plan's Appendix A compiled, so round 1 was verification, not typing.
  The implementer's report is all measurements, and `## Deviations: None` was true — the evaluator
  audited it against §3, §4.1, §4.5, §6 steps 4/5/7/8/9 and §7 items 9/11/12 rather than trusting it.
- The evaluator refused the green mutation table and went and got evidence: the round run planted 1
  mutant in a 915-line diff with 6 invalid, so it hand-planted five things the tool cannot reach
  (delete the area root's `_ = @import(...)` and watch 6 tests stop compiling; a statement-delete in
  a `/// Test helper` body; a `defer` inside a `test` block; a `.little` → `.big`; the two
  `add_tensor` offsets swapped), 5 of 5 killed, each preceded by a passing unchanged copy. It also
  re-ran the acceptance's own file-named run and the analyzer census (33 → 26 mutants, the seven
  fixture-constant `limit` mutants moved out of the product file rather than disappearing).
- The implementer reported the one thing the plan got wrong *with the mechanism that resolved it*
  (`fitness/mutate.sh`'s header: a named file "is mutated whole, as if every line had changed"),
  instead of quietly re-running something else.

## What went wrong

- The plan's §2 assumption "The change is unstaged/untracked while the acceptance's `HEAD`-based
  mutation command runs" is a claim about the *factory*, and it has been false since a human added
  `plan_apply`: the orchestrator writes and applies the plan's appendices and **commits** them
  (`0d075c8`) before round 1, so `HEAD` is the moved tree. Left uncaught, two of the plan's own
  invariants misfire silently: §4.4's I1 (`git show HEAD:… | sed -n '1,389p'` against the new file)
  diffs the moved file against itself and passes, and §6 step 9's `mutate.sh … HEAD` plants nothing,
  so `no-surviving-mutants` goes green on an empty run. Root cause is not the planner's arithmetic:
  no prompt tells it the apply is a commit — the planner prompt says the orchestrator "writes into the
  tree" and "applies every ```diff fence", and says nothing about `HEAD` moving. Lesson added; the
  durable fix is orchestrator-side (Proposal 1).
- The one false line this run shipped: `src/quant/testing.zig:5-8` says "Every tensor these tests hand
  to `dequantize_rows` is read back out of a whole GGUF built here and parsed by `gguf/file.zig` …
  looked up by name through that file's `find_tensor`". Two of the six tests hand a `Tensor` assembled
  over those bytes — `:416-417` rewrites `info.dimensions[0]`, `:445` and `:454` window `data` — and
  test 5 exists precisely because `gguf/file.zig`'s `check_data` cannot produce them. The planner did
  not invent the sentence: it re-flowed the base file's section banner (base 391-398), which was
  already false. But §4.1 names lines 1-10 as the new file's *only* non-verbatim text, so this was the
  one place a move authored a claim, and the plan's own rules cover it — a quantifier over a set whose
  refuting member sits 300 lines below in the same Appendix A fence. What cost extra was the
  aftermath: the evaluator weighed it, declined to make it a nit, and `iterate.sh:nits_followup`
  reads only `## Nits`, so an approved run's single false sentence reached no queue and no backlog
  entry. Retro-side fix added; the wording fix is Proposal 3.
- Structural, not a role's: on a byte-for-byte move of test code the mutation pass is empty by
  construction — the tool plants nothing inside `test` blocks or `/// Test helper` bodies, which is
  where 439 of the 462 new lines live, so 7 generated, 1 planted, 6 invalid. Third run running where
  the round's mutation row carries less weight than anything else in the round (T-092 0 planted,
  T-093 nothing, T-067 1), and the table does not say so (Proposal 2).
- No backlog proposal from `factory/hotspots.sh`: this task *was* the refactor its own hotspot entry
  asked for, and the remaining top rows are the golden op test files, whose shared case-record
  refactor T-094's proposal 3 already filed.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (Planner) | once `plan_files_applied`, `HEAD` *is* the changed tree: every "before" command names the task base hash, `git show HEAD:path` diffs a move against itself, `mutate.sh … HEAD` plants nothing, and "the change is still uncommitted" is a plan claim about the factory to check | an invariant that passes vacuously (I1) and a mutation gate that passes on nothing (§6 step 9) |
| `factory/lessons.md` (Planner) | the quantifier lesson extended to a *move* task's one new text: a `//!` header that re-flows an inherited section banner re-authors its claims | a shipped header sentence contradicted by code inside the same appendix fence |
| `factory/lessons.md` (Evaluator) | what to plant on a move: delete the area root's `_ = @import(...)` and count the tests that stop compiling, swap the two offsets the fixture writer passes, drop one `defer` inside a `test` block | reading a 1-mutant green `no-surviving-mutants` as evidence on a test-code move |
| `factory/agents/retro.md` (Guidance) | a `## Notes` bullet that names a false line and declines to nit it reaches no follow-up mechanism (`nits_followup` reads only `## Nits`): its exact fix goes under Proposals | an approved run's false sentence disappearing from every queue |
| `fitness/manifest.json` | unchanged — every gate is at its fixed TigerStyle number or already at 0/1 with no margin; the rows that moved (`loc` +12, `fuzz_edges` 843 → 846) are advisory and cache-dependent | nothing to ratchet on a run this clean |

## Proposals

1. **Tell every role that plan-apply is a commit, and check the plan's `HEAD` commands.** `plan_apply`
   commits the applied appendices (`0d075c8`) before round 1, but the planner prompt only says the
   orchestrator "writes into the tree" and "applies every ```diff fence", and `plan.md`'s §6 commands
   and §4.4 invariants keep spelling the before-state as `HEAD`. Two changes: (a) `plan_apply`'s note,
   and the implementer's and evaluator's prompts, print both the task base and the apply commit as the
   "before" revision; (b) `plan_problems` (or the note) flags a plan that dictates `git show HEAD:` or
   `mutate.sh … HEAD` while its own appendices were just committed — T-067 has three such commands and
   one of them is silently vacuous. This is T-094's proposal 1 (run the plan's own `Check:` lines
   before round 1) from the other side: that run would have printed "lines changed since `HEAD`" for a
   Check that expected the same string and got an empty plant.
2. **Make a thin mutation run visible in the table** (extends T-094's proposal 2, `mutants_invalid`
   as a row). Add an analyzer metric for changed lines that are byte-identical to a line at the task
   base (`moved_lines`), and mark `no-surviving-mutants` vacuous when `mutants_planted` is at or near
   zero. On this diff the tool generated 7, planted 1, invalidated 6, and could not reach 439 of the
   462 new lines because they sit inside `test` blocks and `/// Test helper` bodies — a move of test
   code is structurally mutation-blind, and the round's gate row reads `pass`.
3. **One word, in the next task that edits `src/quant/testing.zig`** (product text, outside T-067's
   scope, and queued nowhere because the evaluator declined to nit it): `:5-8` "Every tensor these
   tests hand to `dequantize_rows` is read back out of a whole GGUF built here and parsed by
   `gguf/file.zig`" is false for the assembled tensors at `:416-417` (rewritten
   `info.dimensions[0]`) and `:445`/`:454` (windowed `data`). The evaluator's wording: "The bytes
   every test hands".
