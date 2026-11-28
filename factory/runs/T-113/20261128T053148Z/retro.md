# Retro for T-113 (Comments in `src/ops/`, part 2), attempt 20261128T053148Z

## Outcome

Approved after 2 rounds. The comment-only sweep itself was clean from round 1: all eight files
byte-identical with comments stripped, `path:N` citations 93 → 0 in those files, comment-only lines
651 → 301, every gate green, 27 of 27 mutants killed plus four evaluator hand plants killed. The
round it lost was authored by the plan: every false comment in the run — the round-1 REVISE item and
two of the APPROVE's three nits — sits in a fence of `plan.md`, each one a true hedged base sentence
compressed into a false unqualified one.

## What went well

- The implementer treated the plan as a defect source and won: it applied the six fences the
  orchestrator had not written, hand-wrote the two files §3 gave no fence for, and **corrected three
  plan-dicated false facts before they shipped** (`expert_groups is 1` against
  `tests/golden/ops/README.md:169-170`, `router_sum_minimum of tests/golden/gen/ops.c` and
  `hidden_size of gen/ops.c`, both naming a file no revision of `tests/golden/gen/` holds — the
  macro is `router.c:39`, `hidden_size` is `ops_common.h`).
- Both evaluators measured instead of trusting: per-file citation and comment counts re-grepped, the
  comment-strip diff run per file, four hand plants for the orders and index arithmetic the operator
  set cannot reach, and every plan claim in the Deviations checked at the source. Round 2 also
  settled the implementer's push-back on the quoted clause by reading both revisions of the header.
- `fitness-prediction` was close (`comment_ratio` 0.353 predicted / 0.354 measured,
  `line_citations` 158 / 155), and the plan's `symbols_bad` scope was right — the two remaining bad
  names are outside the eight files.

## What went wrong

1. **A sweep fence that "shortens" a comment writes a new claim.** The task says *shorten what you
   keep*, and the fences shortened by dropping the hedge that made the base true:
   `no input of any case produces a NaN or an infinity while the operands are finite` → `finite
   operands give no NaN and no infinity` (`1e38 × 1e38 = inf`); `the 1.0 a saturating gate reaches`
   → `past the 1.0 a saturating gate stops at` (a sigmoid never reaches 1.0); `src/ops.zig`'s true
   reach sentence → "`src/model/` reaches every op through this file, and the `cli/` area is the only
   thing above it", false against `fitness/analyzer/src/layers.zig:89` and against the clause before
   it. The hedge is the claim, and neither role measured it. Same lesson text has failed before
   (T-063, T-086, T-119, T-120) — three times inside one run this time, so the prose stops here and
   the checker goes under Proposals.
2. **Two §3 rows named appendices the plan never wrote, and that cost the six appendices it did
   write.** Attempt 2 hit 3 planner compactions and stopped after Appendix F (989 fenced lines), so
   `matvec.zig` (102 comment lines) and `ple_rows.zig` (171), the two largest, had no fence.
   `plan_problems` reported both missing headings — good — and `appendix_apply` (`iterate.sh:570`)
   then refused to write **any** appendix, giving `plan_files_applied: 0`: the implementer retyped
   989 lines instead of copying them, and the round's §7.3 pressure came from re-typing rather than
   from applying.
3. **The plan's own caps contradicted its own fences**, for the second sweep in a row: §7.3 allowed
   8/20/22/34/42/46/52/78 while the fences held 10/20/22/45/62/63 (T-112's fences overshot §7.3 by
   32 lines and §3 carried `SEEATTN` placeholders). The implementer spent round time cutting fence
   prose to numbers the plan never produced.
4. **A comment sweep silently invalidates line citations that point *into* the swept files from
   outside them.** `src/model/weights_test.zig:813` cited `src/ops/ple_rows.zig:27` for
   `head_count_max`; deleting 94 comment lines above it moved that declaration, and
   `fitness/citations.sh` passes the citation because the new line 27 exists and is not blank. The
   task's "no file outside the list changes" clause forbade fixing it, and no §9 line listed it.
   One such citation exists in the tree today — one grep finds it.
5. Two small ones: the planner's attempt 1 ended its session with the prose "Now I'll put the head
   and §1–§9 of the plan on disk as insurance" and no tool call (20 min, nothing on disk); and round
   1 added one line to `factory/runs/<run>/orchestrator.md`, the whole of `path_violations: 1`, then
   the report denied writing a line its own `git diff --numstat` had pasted.

## Changes made

- `factory/agents/planner.md`, Guidance:
  - New `### A comment sweep's fences`: a kept comment is the base's words or a claim measured this
    session and shortening deletes whole clauses, never a hedge (the three false lines above); §3 and
    §7's per-file comment caps come from `grep -c '^[[:space:]]*//'` of each fence; before §9, grep
    the tree for `path:N` citations pointing **into** a swept file. Prevents: the round-1 REVISE,
    both APPROVE nits, the `weights_test.zig` citation, and a third round of implementer prose-cutting.
  - `Appendix` heading bullet: name an appendix in §3 only once its heading is on disk, and compare
    `grep -c '^## Appendix'` with the §3 rows that name one, because one document problem stops the
    orchestrator applying *any* appendix. Prevents: `plan_files_applied: 0` costing 989 retyped lines.
  - "The plan is the file, not your reply": announcing a write is not a write; a reply with no tool
    call ends the session (attempt 1). Prevents: a lost 20-minute attempt and a retry clock.
- `factory/agents/implementer.md`, Guidance: in a comment sweep, a hedge in the base sentence is part
  of the claim — shorten by deleting clauses, never the hedge (T-113's three unhedged fences); and
  the orchestrator's journal is not a report path (one line there = `path_violations: 1`).
- `factory/lessons.md`, Comments: the list of comment claims that must come from a command now
  includes which area sits above which and what imports what, with the commands that answer it
  (`fitness/analyzer/src/layers.zig`, `grep` of `@import`).
- `factory/agents/retro.md`, Guidance: corrected the stale claim that
  `plan_problems` cannot see a cited appendix with no heading (it reports it — T-113's note names
  both); the retro's job on such a run is to price the gap, not re-detect it. Added the second cause
  of `plan_files_applied: 0` (`iterate.sh:570` all-or-nothing).
- `fitness/manifest.json`, tightened: `comment-ratio` `<= 0.38` → `<= 0.36` (T-112 merged 0.363,
  T-113 measured 0.354 = 9 291 comment lines over 26 212 non-blank, 145 lines of headroom).
  `ratchet.sh` passes. Nothing else tightened: `line_citations` still holds 155 hits, so `<= 0` waits
  for the sweep tasks to finish.

## Proposals

1. **`appendix_apply` should apply what parses.** `factory/iterate.sh:570` writes no appendix while
   `plan_problems` prints anything. T-113's only problems were two *missing* headings, which turned
   `plan_files_applied: 0`: six valid whole-file fences (989 lines) were retyped by the implementer.
   Apply the appendices that exist and parse, and put the unfenced files in the implementer's prompt.
2. **A measurement for citations a diff invalidated by moving lines** (`citations.sh` today only
   rejects a target line that is blank or past the end). Flag a `path:N` citation in file A whose
   target file B had lines added or removed above line N by this diff. T-113's third nit
   (`src/model/weights_test.zig:813` → `src/ops/ple_rows.zig:27`) is invisible to every gate, and
   five more comment sweeps (T-114 to T-118) will move lines in another ~1 500 comment lines.
3. **A plan check for the sweep tasks: list the comment lines a fence introduces that the base file
   does not hold**, per listed file (a diff of `grep -cE '^[[:space:]]*//'` sets between base and
   fence). Every false comment this run shipped is in that set; a plan that can name each new sentence
   is a plan that measured it.
4. **Split T-114 (`Comments in src/model/`)** — its six listed files total 4 496 lines, so its plan
   needs ~4.5× the 989 fenced lines that already cost this run's planner 3 compactions and 2 lost
   appendices. Two tasks (the three sources; then `config_test.zig`, `weights_test.zig`,
   `testing.zig`) keeps it under a planner's context. `factory/hotspots.sh` puts `config_test.zig`,
   `config.zig` and `weights.zig` at the top of the churn table, which is another reason to keep each
   change local rather than one 4 500-line whole-file paste.
