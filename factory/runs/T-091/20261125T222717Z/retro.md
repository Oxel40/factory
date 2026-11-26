# Retro T-091 — One ULP comparison harness for every golden op test

## Outcome

Approved in one round, every gate green: 7 files, all `tests/golden`, 677 product diff lines, 438
tests, `mutation_score` 1 (4/4 killed), `vacuous_asserts` 0, `usize_count` 189 → 183,
`assert_density` 2.081. `planner_attempts` 1, `plan_problems` 0, no stalls, timeouts or path
violations; 1936 s planner, 1471 s implementer, 1816 s evaluator.

## What went well

The plan's appendices were whole-file pastes that parsed, and the implementer applied them
verbatim, catching two plan defects before reporting: the two dictated comments naming `T-091`
(`history_refs` 2 on its first fitness run — fixed and re-run inside the same round, so the round
never went red) and §6 step 5's wording contradicting Appendix A. The evaluator measured the one
false claim itself instead of quoting it (`unwritten`, 0xFFFF_FFFF, is **8 388 608** steps from
`-std.math.floatMax(f32)`, not "over two billion") and reproduced §6 step 10's flipped-bit sweep
independently. `plan_prediction` was close (`tests` exact, `usize_count` 186 predicted against 183
measured — the plan under-credited its own deletions, the safe direction), and the refactor moved
`usize_count` the right way for the first time since T-086 froze it.

## What went wrong

1. **The plan authored text its own gate greps for** — `plan.md:588` and `:1236` dictated comments
   naming `T-091` ("the one step the order T-091 introduced"). Root cause: §6's `Check:` greps run
   against the tree *after* the step, so the plan only greps for what §7 lists; nothing ever runs
   `fitness/manifest.json`'s fixed patterns over the plan's own fenced blocks. Provenance is exactly
   the history `no-history-comments` forbids, so the sentence read as documentation to its author and
   as a violation to the gate. Cost: one fitness re-run, no round.
2. **Three dead alias lines shipped in an approved run** — `compare.zig:11` `expect`,
   `swiglu_test.zig:21` `Report`, `hc_mix_test.zig:24` `ulp_difference`, each dictated by an alias
   comment counting "the shared three" in a file that reads two. Root cause: §3's table and §4's
   prose track *functions*; an alias is a declaration that no table row, no §4 code and no metric
   reads — the inert-declaration failure the lessons already name for constants, in a new guise. Only
   the evaluator's `## Nits` saw it, so it is a nits task rather than a fixed line.
3. **A consolidation task copies prose without comparing the copies.** The merged `ulp_difference`
   doc says a quiet NaN sits "over two billion steps from any finite value" — text inherited from the
   base, refuted by `ulp_order(@bitCast(-std.math.floatMax(f32)))` computed in the *same file* at
   :280. The six base copies disagreed with each other ("two billion" in three, "four billion"
   elsewhere); the plan diffed the code and never diffed the comments, and that disagreement was both
   the tell and the list of claims to re-measure. No gate reads prose.
4. Not a role failure, and worth recording: the mutation pass was thin here (4 mutants, all on
   `dense_attn`'s constants), and the harness's `std.debug.print` is unpinnable by any test in this
   design — the evaluator measured `if (false)` for its guard at 438/438 green. That is a design
   property, so it goes under Proposals, not into a prompt.

## Changes made

- `factory/lessons.md` (Planner, "Nothing the plan declares may be inert"): added the file-scope
  alias to the inert-declaration rule and required the alias lines to be checked against the calls in
  the file they are pasted into. Prevents: three unread `const X = mod.X;` lines shipping again from a
  "the shared three" comment.
- `factory/lessons.md` (Planner, the `Check:`/forbidden-string sentence): the forbidden greps are a
  fixed set — the manifest's own patterns plus §7's — with T-091's `no-history-comments` re-run as
  the second case. Prevents: a plan dictating text the gate greps for, twice in one document.
- `factory/lessons.md` (Planner, the false-fact shapes, now seven): the **domain** claim — a
  distance quoted over "any value of class C" is refuted by the extreme member of C, which the same
  file often already computes — plus the rule that a merge task `diff`s the duplicated prose first,
  because the copies disagree and both sides may be false. Prevents: the "two billion steps" sentence
  surviving the change that gave it one home.
- No agent `Guidance` change: the planner's existing split/move bullet already covers alias *wording*,
  and both real defects are truth-of-prose and inertness, which live in the lessons.
- No `fitness/manifest.json` change: every gate that exists passed, and the two defects (a false prose
  claim, an unread declaration) are measured by nothing, so tightening a threshold would be false
  precision. The two checks that would see them are analyzer features, below.

## Proposals

1. **Analyzer: `unreferenced_consts`** — file-scope `const`/aliases in `src/` and `tests/` that no
   code in that file reads, the declaration twin of `unreferenced_files`; then gate it at 0.
   `fitness/analyzer/src/main.zig` already resolves calls by name, so this is one pass over
   declarations it parses. One class, three sightings: T-018's never-compiled `pub fn`, T-035's
   anchor-written-as-a-test, T-091's three unread aliases.
2. **Run the manifest's `history_refs` patterns over `plan.md`'s fenced blocks** in `plan_problems`
   (`factory/iterate.sh`). The patterns are already strings in the manifest; the check would have
   rejected `plan.md:588` and `:1236` before an implementer spent a fitness re-run on them.
3. **Human decision on the harness's diagnostic print.** `compare.worst_ulp_difference` prints to the
   test binary's real stderr, so no test in the tree can pin it (`if (false)` for its guard leaves
   438/438 green, measured by the evaluator). Either give it an injectable writer, or accept that its
   only pin is the manual flipped-bit sweep a plan dictates in §6.
4. **Backlog bookkeeping.** T-087's proposal 3 ("one home for the golden comparison scaffolding") is
   now implemented by this task — close it. The standing `citations_bad` checker (T-079, T-080, T-083)
   is still unbuilt; this run shipped no citation nit, so there is no new evidence for it either way.
5. **No refactoring task from hotspots.** `factory/hotspots.sh` puts `tests/golden/ops_test.zig`,
   `sample.zig` and `router_test.zig` top of churn, with `build.zig` coupled to each, but this run's
   friction was prose and inert lines, not a hotspot — and `compare.zig` is now the one home those
   files share (7 files, 1 area), which is what that coupling proposal asked for.
