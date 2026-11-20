VERDICT: APPROVE

Every number the plan and the implementer report was reproduced by me in scratch copies under
`$TMPDIR` (fresh `ZIG_LOCAL_CACHE_DIR` per run). Nothing in the change is outside the four `src/`
paths, and the change does what the task and plan ask.

## Plan conformance

- `git diff --name-status 9a1946e` touches `src/gguf.zig` (A), `src/main.zig` (M), `src/model.zig`
  (A), `src/quant.zig` (M) and nothing in `tests/ bench/ build.zig build.zig.zon fitness/` — the
  only other paths in the diff are the run journals under `factory/runs/`.
- `src/gguf.zig` is byte-identical to plan §10.1 (`python3` fence-vs-file compare: `identical: True`,
  962 bytes each). §10.1's label "38 lines" is the plan's own arithmetic slip; the pasted file is 39,
  as the implementer reported.
- §6/§7 checks reproduced by me: `wc -l` = 680 / 35 / 39 / 9; `git diff --numstat` = `3 46
  src/main.zig`, `16 1 src/quant.zig`; `git diff HEAD -- src/main.zig` has one hunk,
  `@@ -674,50 +674,7 @@`; `grep -n '_ = @import' src/main.zig` = 677/678/679 naming `"gguf.zig"`,
  `"model.zig"`, `"quant.zig"` and the count is 3; per-root `_ = @import` counts 8 / 10 / 1 equal
  `find src/<area> -name '*.zig' | wc -l` (8 / 10 / 1); `zig fmt --check src` exit 0; `awk
  'length>100'` over `src/*.zig src/*/*.zig` printed nothing; the file ends `}\n`.
- Registration parity: the set of `@import` targets in the base `src/main.zig` is 19 files; the three
  roots now name exactly those 19 (`comm -23` base/new empty), plus the three root files themselves.
  Named test declarations in the tree: 183 in `src/`, 17 in `tests/` = 200; 211 = 200 + 11 anchors,
  194 = 183 + 11, and 9 + 8 = the 17 golden tests. So no previously-running test disappeared.
- `src/gguf.zig`/`src/model.zig`/`src/quant.zig` are classified as areas `gguf`/`model`/`quant` by
  `fitness/analyzer/src/layers.zig` (`area()` strips `.zig` off the component after `src`, and the
  analyzer's own test pins `src/quant.zig` → `quant`), so the roots really are inside the layering
  gate. No `comptime` anchor, no `test { _ = &x; }`, no assert, no new constant in any root.

## Counts I re-measured

- Task base tree (`git archive 9a1946e`): `210/210 tests passed`, split `193 / 9 / 8`.
- This tree: `211/211 tests passed`, split `194 / 9 / 8`. (A reused cache dir printed `+- run test
  cached` for the 9-test step and a total of 202 — the plan's warning is real; every count above is
  from a fresh cache.)

## Task acceptance, run by me (copies of the finished tree, never the worktree)

- `src/quant/added.zig` with `expectEqual(@as(u8,1), 2)`, referenced from nothing: exit **0**,
  `194 pass (194 total)`, file never compiled.
- Same file referenced only by one line in `src/quant.zig`'s block: exit **1**,
  `194 pass, 1 fail (195 total)`, log line `…/src/quant/added.zig:4:5: … in test.the file the
  evaluator adds (main.zig)`.
- `src/gguf/added.zig` referenced only from `src/gguf.zig` and `src/model/added.zig` only from
  `src/model.zig`: exit **1**, `194 pass, 2 fail (196 total)`, both files named.
- Negative control (plan §7.5): deleting `src/main.zig`'s three-line block → `101 pass (101 total)`
  in the main binary and exit **0**. The block carries 93 registrations; forgetting it is silent.

## Mutants (counts from this session only)

`fitness/mutate.sh` planted 0 (`no mutable src/ line changed since 9a1946e`) — every changed `src/`
line is an `@import` string, a brace or a doc-comment line, so that is the tool working, and no
equivalent-mutant claim exists to judge. Hand-planted, each with whether anything notices:

1. `src/model.zig`: delete the `model/config.zig` line → main binary 194 → **178** (−16). Load-bearing;
   `src/model.zig`'s doc comment ("the tests of `src/model/` run because of it") is true.
2. `src/quant.zig`: delete the whole block → 194 → **127** (−67), exit still 0. Load-bearing.
3. `src/gguf.zig`: delete all eight blocks → 194 → **186** (−8): only `builder.zig`'s 8 declarations
   are lost, the other 82 still run through `main.zig`'s product imports and the area's own imports.
   See nit 2.
4. `src/gguf.zig`: delete only the `gguf/cursor.zig` line → `211/211` unchanged, exit 0.
5. `src/quant.zig`: swap `quant/float.zig` for a duplicate `quant/q2_0.zig` → `211/211` unchanged,
   `_ = @import` count still 10, exit 0.

Items 4 and 5 are not equivalent mutants: a root that omits or misspells one of its area's files is a
real defect that no test in the suite can see. Only plan §7.3's grep (a review-time command) and, for
an omitted file whose tests nothing else registers, the `tests-never-shrink` gate catch it. Plan §9
rules out the guard that would close this, so it is a gap in the fitness functions, not in this change
(see Notes).

## Nits (non-blocking)

1. `src/quant.zig:4` — "`main.zig` imports the same files directly" is false from this change on:
   at the base `main.zig` named all ten `src/quant/` files (its anchor block, `9a1946e:src/main.zig` lines 693–702); now it names only `quant/dequantize.zig` plus `quant.zig`. The clause is
   dangerous in the safe-looking direction: an implementer who deletes this file's block sees a green
   build (measured: 194 → 127 declarations, exit 0). Fix: drop the clause, or restate it as what is
   true now — `main.zig` imports `quant/dequantize.zig` for its product code and this root for the
   tests of the area. Put no counts in the replacement.
2. `src/gguf.zig:4-5` — "and the tests of `src/gguf/` run because of them" over-claims: with all
   eight blocks deleted only 8 of the 90 test declarations under `src/gguf/` disappear; the rest reach
   the build through `main.zig`'s product imports and the area's own imports. Fix: scope the sentence
   to the case the preceding clause names ("a file no other file names"), as `src/quant.zig:6-7` and
   `src/model.zig:3-4` already do, so the three roots make the same claim.

## Notes

- `plan.md` is truncated: `grep -n '^### 10\.'` finds only `284:### 10.1 …` and the file ends with
  §10.1's closing fence, so §10.2–§10.4 have no text at all. The implementer built those three regions
  from §2.3/§3/§6/§7 and hit every stated number; a plan-completeness check on the plan itself is a
  factory matter, not a product one.
- Task text asks for one `test { … }` block per root and an unchanged `tests` metric; the plan (§2.1,
  §8.1) documents why the literal shape gives 204 and fails `tests-never-shrink`, and relocates the
  base's ten blocks instead (11 anchors, 210 → 211). I confirmed the alternative is not reachable
  without touching an existing named test: the roots are only analyzed when imported from a test block
  (deleting `main.zig`'s block silently drops 93 registrations), so the count cannot stay at exactly
  210 with the structure the task asks for.
- Gap for the fitness functions, not for this change: nothing enforces "each root names every file of
  its area". My mutants 4 and 5 (an omitted path, a duplicated path) leave `zig build test` at
  211/211, exit 0, and `layering` would not see a wrong path either — `layers.zig` only rejects
  *upward* imports, so plan §4.3.1's "a root that names a file outside its area breaks the layering
  gate" holds only for higher areas: `src/model.zig` may name a `src/gguf/` file with no violation.
  The check belongs in `fitness/analyzer/` (compare each root's `_ = @import` set against
  `src/<area>/`), not in a test — plan §9's reason for excluding a filesystem-walking test is sound.
