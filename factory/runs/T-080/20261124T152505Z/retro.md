# Retro T-080 — MoE router top-k reference op

## Outcome

Approved in one round with every gate green: `tests` 345 → 357, `loc` 18 352 → 18 951, 612 product
diff lines over 4 files, 58 of 58 tool mutants killed and 0 equivalence claims, one planner attempt
and `plan_problems` 0. Nothing about the run's mechanics went wrong; all of its cost is in text the
plan dictated into the shipped tree — five false or dead lines, each of which is now a nits task —
plus four places where `plan.md` contradicts its own appendices, which no checker saw.

## What went well

- The appendices were real bytes and the plan's own arithmetic held: Appendix A's fence is 288 lines
  and §6 step 1's `wc -l` Check says 288, so the deviation that made the file 314 was the
  implementer's three added tests and rewritten header, not a stale paste. Seven of eight unit tests
  and all four golden tests are byte-identical to the fences; the evaluator's diff is empty.
- The implementer ran the prompt's mutation pass with the task base (56/58 first, 58/58 after the two
  tests it wrote for the survivors), hand-planted three shapes the tool does not reach, and *dropped*
  the plan's inert `test { _ = &route; }` anchor rather than keeping a declaration that asserts
  nothing — the honest `tests` 357 against a predicted 358. Deviation 1 refuted a plan comment by
  measuring both group-sum shapes (0 of 512 probabilities move), and the evaluator reproduced that
  plant and confirmed the rewritten comment is true.
- The one thing `task.md` refused to assume — the tie order — was read out of the reference and
  pinned: expert 9 kept, expert 10 absent, and the `>` → `>=` plant dies at `ids[9] == 9`.
- The evaluator's pass is the model for a golden-op round: 14 hand plants outside the tool's reach,
  one survivor found and killed by a measured one-line pin, and every one of the five Deviations
  grepped and re-planted rather than accepted.

## What went wrong

1. **Every nit is a plan-dictated line, and each is a number the plan could have read off the tree
   instead of recalling.** `src/ops/router.zig:15-16` says "`expert_groups` is 1
   (`tests/golden/gen/ops.c:820`)": :809 assigns 0, :820 only asserts `<= 1u`, and
   `tests/golden/ops/README.md:162` records `expert_group_count: 0` — a value claim citing a line
   that proves a *bound*, when the artifact states the value. `vec.cpp:549` is wrong in both
   appendices, and the implementer fixed the `src/` copy and shipped the test copy, because the same
   sentence sits in two fenced blocks. `0x3E28_5107` in a comment names a different f32 from the
   `0.164161116` on the line above it. Root cause for all three: the plan wrote the fact rather than
   printing it, and nothing in the factory greps a dictated citation or hex pattern against the tree.
2. **A dead branch came back from the template.** `moe_router_test.zig:109-115` prints a diagnostic
   under `if (report.worst_ulp > router_ulp_max)`, which `add_weight`'s own
   `assert(within_ulp_bound(apart))` refutes — measured: an out-of-bound weight panics first and the
   block is silent. T-079's retro named this exact block and the planner's Guidance says so; the
   defect is still live in `rope_test.zig:134` and `swiglu_test.zig:81`, so copying that golden test's
   shape re-imported it a task later. The mutation tool plants nothing inside a test body and the
   analyzer counts no dead code there, so no gate can see it.
3. **A weak pin the plan dictated, invisible to the round's green mutation section.** The outranking
   loop compares every dropped logit against `logit_at(case.input, ids[experts_used - 1])`; planting
   that index to `ids[0]` — the *strongest* kept logit — survives all 357 tests. The tool plants no
   index inside a test body, so `mutants_survived 0` said nothing about it.
4. **`plan.md` contradicts its own fences in four places and the checker reports 0.** §4.2's `top_k`
   signature, argument order, `left`-front swap and its pre/postconditions are not what Appendix A
   ships; §4.3's asserts are not Appendix A's; §4.4's caption says three guards above a listing of
   four; §7.5 promises "the fixture's own shape is asserted: `logits[9] == logits[10]` …" which
   neither the fence nor the file writes. Following the fence was right, so the code is fine — but
   prose restating a fence is a second owner of that code, it drifted, only two of the four were
   disclosed, and the §7.5 gap is a real missing fixture-shape assert that other pins happen to
   cover.
5. **One false measurement in the report.** The Concerns bullet says `awk 'length > 98'` "prints
   those 16 pre-existing lines and none of mine": the command prints 7 lines of `router.zig` and 20
   of `moe_router_test.zig`, both new, max exactly 100 — the claim was scoped to the change and
   measured over the tree, and this change's prose is now what sets `line_length_max` at its ceiling.

## Changes made

- `factory/lessons.md` (two existing planner rules extended, no lesson removed): the cited line must
  *write* the value the sentence states, with the value taken from the artifact's own record, and a
  citation inside a `#if`/`#elif` chain names a branch; a corrected citation is a *token* to grep
  over every file the plan dictates it into; and a comment giving the bit pattern of a constant the
  same fence declares is a second owner of that constant — print `{x:0>8}` of `@bitCast` or drop the
  hex. Prevents: nit 1, nit 2, nit 4. (The file was re-wrapped at its own width to stay at 148 of the
  150-line cap; the text is otherwise word-for-word unchanged.)
- `factory/agents/planner.md` (Guidance, three additions): a *copied sibling* re-imports the defect
  the last retro named, so trace every `if` the copy brings and grep the tree for the block before
  copying it; the appendix fence is the single owner of the code it holds, so `grep -F` every
  expression §Design and §Tests quote against the fences and put any assert §Tests promises *in* the
  fence; an index inside a dictated test assertion is load-bearing and the tool cannot plant there,
  so pin a computed threshold with a second literal assert. Prevents: nit 3's recurrence, the four
  prose/fence contradictions, nit 5.
- `factory/agents/implementer.md` (Guidance, three additions): grep a corrected citation token over
  the whole finished diff, not the file where it was noticed; a report claim scoped to "my change" is
  measured over the files the change wrote; a §Tests promise the fence does not keep is a gap in the
  fence to fill and list, and each `if` a copied golden-test harness brings needs the input that
  takes it. Prevents: nit 2, the false Concerns bullet, §7.5's dropped assert, nit 3's recurrence.
- `factory/agents/retro.md` (my own Guidance): a named nit stays live in the tree until a human runs
  the nits task, so a repeat means unify the copied code rather than add another rule; and grep a
  plan's prose against its own fences before writing that the plan was followed.
- `fitness/manifest.json`: **unchanged.** Every function that passed did so at its threshold or is
  `fixed`; `mutants_survived` is already a hard gate at 0, and the two advisory numbers that moved
  would ratchet the wrong way (`fuzz_edges` 844 → 842, `line_length_max` pinned at the fixed 100).

## Proposals

1. **Orchestrator: a plan self-consistency check in `plan_problems`.** Every backticked expression
   §Design or §Tests quotes — a signature with its argument order, an `assert(...)`, a comparison a
   fixture is said to make — must appear in one of the plan's fenced appendix blocks. T-080 had four
   such contradictions, `plan_problems` printed 0, the implementation was right, and the evaluator
   spent a Notes section on it. `grep -F` over the fences is the whole feature, and unlike the
   existing appendix/heading checks it can also run while the planner works (T-079's proposal 1).
2. **Backlog: put the golden-op ULP harness in one file.** `ulp_order` / `ulp_difference` /
   `within_ulp_bound` / the moved-slot-and-worst-slot `Report` are copied through
   `tests/golden/swiglu_test.zig`, `rope_test.zig` and `moe_router_test.zig`, and the dead print this
   round re-imported now lives in two of them — one fix cannot reach them all. `tests/golden/compare.zig`
   already exports `f32_at`, `f32_values`, `unwritten` and `count_differences`, so lifting the rest
   makes the next op's golden test a table of needles. `factory/hotspots.sh` shows the same shape:
   `build.zig` is in every coupling pair (11 tasks; 7 with `ops_test.zig` and `sample.zig`, 4 with
   `gen/ops.c`, `gen/run.sh` and `ops/README.md`), and each new op adds a 280-620-line near-duplicate
   test file plus 15 lines of `build.zig` wiring.
3. **Prioritize the citation checker T-079's retro proposed (`citations_bad`).** T-080 adds six more
   wrong `path:NN[-MM]` citations, five of them into shipped comments and one into the reference
   branch the generator's own `run.sh` refuses to build; the metric is the same one that retro
   described, and this run is the strongest evidence for it so far.
4. **No backlog task from this run's nits** — the two citations, the dead print, the hex comment and
   the `ids[0]` pin go to the "Fix the evaluator nits of recent tasks" entry, where a human batches
   them.
