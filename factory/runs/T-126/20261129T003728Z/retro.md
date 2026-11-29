# Retro T-126 — Split `src/model/config_test.zig` in two (20261129T003728Z)

## Outcome

Approved in one round, every gate green on the first pass. `src/model/config_test.zig` (1 446 lines,
54 blocks, the hotspot `factory/hotspots.sh` still led with) became `config_test.zig` 664 lines /
25 blocks and `config_validate_test.zig` 795 / 29, with the two shared fixture helpers promoted to
`pub` in `src/model/testing.zig` and the new file registered in `src/model.zig`. All four committed
files are byte-identical to the plan's four appendices (`plan_files_applied: 4`, `plan_problems: 0`),
and the change is local: 4 files, one area, 1 599 diff lines.

## What went well

- The plan decided everything: §4 fixed the split by **base line range** with the `awk` command that
  made the three cut pieces pasted, so the implementer had no classification to invent, and its own
  `diff moved.zig`/`diff kept.zig` pair is the acceptance clause for byte identity.
- The implementer did not retype a line of a move: it re-cut the base file with the plan's `awk` and
  diffed, then ran one hand-plant table because the tool planted nothing. `git status --short` showed
  one modified file; no scratch cut piece in the tree.
- Both roles saw that the mutation rows carried no information (`mutants_generated 0`, both mutation
  gates reported `vacuous: no mutant planted`) and said so in words, then produced evidence by hand —
  7 plants each, all killed by a named test.
- The evaluator did the move **in reverse** (every top-level `test`/`fn` body of the two base files
  looked for verbatim in the reviewed tree: 0 missing, 2 changed, both only `fn` → `pub fn`) and
  proved the run count — `683/683 tests passed` in the reviewed tree and the same 683 at base. That
  is the check task.md's "the `tests` metric is unchanged" cannot make, because `tests` is a static
  declaration count.
- The deviation was the right one and was priced: the plan's §2 rule and §3 count disagreed about
  which aliases die, the implementer followed the rule, and the two deleted lines were reported with
  their consequences (`wc -l` 664 against the plan's 666, `loc` 27 338 against 27 340 — tracked rows,
  not gates).

## What went wrong

One false line shipped, and the plan wrote it: `src/model/testing.zig:551-553`, `/// ... The caller
owns the buffer.` over `pub fn config_of(fixture)`, which takes no buffer — it declares its own
`[fixture_buffer_bytes]u8` on the stack and deinits the `gguf.File` before returning. Root chain:

1. §5 Template chose a model for the two moved helpers and described that model as "a `/// Test
   helper:` doc comment naming what it builds **and who owns the buffer**". The Template section made
   the sibling's ownership clause a requirement.
2. Appendix C — the fence, the thing that lands — then carried `parse_fixture`'s clause over verbatim
   into a function whose buffer is its own. The plan's own §4 prose states the true invariant
   ("hands back a `Config` that borrows nothing"), so §4 and the fence contradict each other: the
   self-contradiction shape of T-080, one level lower, and invisible to `plan_problems` (0).
3. Nothing checks a doc comment's clauses against the body under it. `plan_problems`' comment rule
   sees only a block cut off at the width; `pub-documented` sees only that a `///` exists, and it
   stayed at 20 because the marker was there.

Secondary, at zero cost: §2's rule ("an alias no line of that file names is dropped") and §3's
enumeration ("minus the 8 aliases") are two owners of one fact, and the fence shipped the two aliases
the rule kills (`Fixture`, `array_specs`). Only the implementer's `grep` over the base stood between
that and the tree. `fuzz_edges` was again predicted (877) and measured lower (823); T-129 proposal 2
still covers it and is not repeated here.

## Changes made

- `factory/agents/planner.md`, Guidance → *Comments the plan dictates*: new bullet — a `///` written
  for a declaration the move promotes or relocates is read clause by clause against the body, and a
  §5 `Template:` naming a sibling makes that sibling's clauses your claim (T-126's `The caller owns
  the buffer.`, §5's wording quoted, §4's prose contradicting the fence). Prevents: a plan Template
  dictating a sibling's ownership/parameter clause into a declaration it is false at.
- `factory/agents/planner.md`, Guidance → *Appendices are the code*, "the fence is the single owner of
  its code": a rule's derived list is the same fact — T-126's §3 `8` aliases against §2's rule giving
  10, Appendix B shipping the two dead ones; the drop list comes from `diff` of the fence against the
  base. Prevents: a fence carrying dead declarations and a §3 line count its own tree contradicts
  (second recurrence after the three dead golden-harness aliases T-113 named).
- `fitness/manifest.json`: **unchanged.** This task added no margin to ratchet on — `comment_ratio`
  is 0.326 against the 0.33 T-130 set with ~100 comment lines of headroom, and 0.325 would have
  failed this very run (9 comment lines added). `line_citations` 110 and `symbols_bad` 1 sit at their
  sweep-down values. No new fitness function: the number this run needed (the *run* count of tests,
  683) is not one the analyzer measures.

## Proposals

1. **Measure the mutation claim a move task makes instead of paying for it twice by hand.** task.md's
   "the mutation score of `src/model/config.zig` does not fall" is unmeasurable by the current pass on
   a test-only diff: it plants on changed lines only, so `mutants_generated 0` and both mutation gates
   read `vacuous`. The implementer and the evaluator each spent part of their session hand-planting
   overlapping `config.zig` mutants (7 and 7). Proposal: when a task's acceptance names a product
   file's mutation score, the orchestrator runs `fitness/mutate.sh <tree> <out> <task base> <those
   files>` once, with its own budget, and puts the row in `fitness.json`. A role can already run that
   command; the humans decide who should, since each mutant costs a whole `zig build test` — the
   implementer wrote `not run` for exactly that reason.
2. **Hotspot backlog, order is the humans'.** `factory/hotspots.sh report . 20` now leads with
   `src/model/config.zig` (7 tasks, 4 060 lines changed, 500 lines) with `config_test.zig` down to
   664 — this task bought the split its backlog entry named. The next files whose *whole-file
   appendix* cost is larger than the change are `tests/golden/dense_attn_test.zig` (924) and
   `hc_mix_test.zig` (830), both in T-116's/T-121's sweep lists: a T-126-style split before those
   sweeps would keep them under the ~2 000-base-line split threshold the planner guidance uses.
   `src/model/config.zig` itself is the #1 churn×size row, and T-126's own seam — the metadata read
   apart from `validate` and the derived values, which is how its tests now split — is the split that
   would make a future change there local. Decide the order; no new coupling proposal, since T-086
   proposal 2 and T-088 proposal 3 were deferred to M3 and stand.
3. **No carrier gaps.** The round's nit goes to a follow-up task through `nits_followup`. The two
   Notes items need nothing: `src/cli/inspect.zig:134 dual_hidden_size` (`symbols_bad` 1) is listed in
   todo task T-125's file list, and `config_test.zig`'s kept base header was weighed and left by both
   roles as "no more false than before".
