# Retro for T-089: PLE n-gram row lookup reference op

## Outcome

Approved in one round: every gate green on the first fitness run (32 rows, `first_round_fitness_pass`
true, `fitness_fail_rounds` 0), the plan applied 3/3, and a 643-line diff over five files
(`build.zig`, `src/ops.zig`, `src/ops/ple_rows.zig`, `tests/golden/ple_rows_test.zig`,
`tests/equivalent_mutants.jsonl`). Planner 4 142 s, implementer 1 456 s, evaluator 1 755 s; no
retry, no timeout, no stall, no path violation. The one shipped defect is a single wrong line
citation in a doc comment, and the whole run's other findings are journal-level.

## What went well

- The plan measured the tree. `plan_prediction` equals `plan_actual` on every metric except `loc`
  (24 422 against 24 439, exactly Deviation 1's 17 lines) — files, functions, tests, asserts,
  `assert_density`, `usize_count`, all the gates. That is the shape the §6/§8 "paste what the
  scratch tree prints" lessons were written for, and it held.
- The mutation loop closed a plan gap inside round 1, at no round cost. The implementer ran
  `mutate.sh` on the task base itself, found `vocab > row_index_max` → `>=` surviving, correctly
  traced it to §7 item 11 promising "each of the three range comparisons is killed on both sides"
  while Appendix A's fence had no case with `head_vocab_sizes == row_index_max`, added an
  accepted/refused pair with the row pinned at an independently computed
  `1_997_890_018_600_582_770 % 2_147_483_647 = 846_224_184`, re-ran, and shipped 61 of 64 killed
  with 0 survivors. T-082's lesson (run the pass yourself; on a test-scale diff it costs seconds)
  working exactly as intended.
- The evaluator measured rather than accepted: nine hand plants, including
  `predecessors[len - slot]` → `[slot - 1]` (a reversed read no operator reaches) and a byte flip
  in `tests/golden/ops/ple_rows.bin`; and plant 7 — the `vocab >= row_index_max` weakening with and
  without the 17 added lines, surviving 527/527 without them and dying with them — is the
  measurement that proves the deviation was load-bearing and not decoration. All three
  equivalent-mutant claims hold, and the `:142`/`:143` swap was *not* claimed, correctly: it dies
  on a `panic: integer overflow`, which is what keeps the width guard before the sum guard pinned.
- All five Deviations audited as real. After T-085 (six false deviations), T-087 and T-088, this
  report contains no invented sentence — the deviation machinery is no longer the main cost of a
  clean run.

## What went wrong

- The nit: `src/ops/ple_rows.zig:39` cites `src/models/qwen4exp.cpp:94` for
  `ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram`. Line 94 of that file is blank; the
  assignment is at :95. Root cause: the *plan* authored the number — `plan.md:14` and `plan.md:310`
  both carry `:94` — and the implementer copied the token verbatim into Appendix A's doc comment,
  so nobody ever read the reference at the cited line. The correct number was free to obtain
  **inside this repo**: `tests/golden/ple_rows_test.zig:40` already cites `qwen4exp.cpp:95` for the
  same formula. Two owners of one citation disagreed within the tree, and `grep`ing the formula
  rather than recalling the number would have shown it before a byte was written. That is the
  seventh shipped false `path:NNN` (T-035, T-059, T-080, T-083, T-087, T-088) and the standing
  accepted-but-unbuilt `citations_bad` checker is the fix; the role-side change is one clause about
  the in-tree sibling, not another paragraph.
- Three of the five deviations are §6 `Check:` lines the plan never ran: `grep -c ple_rows
  src/ops.zig → 3` against the tree's 4 (Appendix B's own patch adds four lines containing the
  word), and `Build Summary: 29/29 steps succeeded; 577/577 tests passed`, which no *passing*
  `zig build test --summary all` prints — a passing run prints only the `N/N steps succeeded` line,
  and test counts appear once a step fails. The lesson telling the planner to run §6's checks in
  the scratch copy and paste what they print already exists and was not followed, so the durable
  fix is the orchestrator-side one T-094 already filed, plus the Zig output fact now in lessons so
  the check at least predicts a line that can exist.
- Smallest real gap no gate sees: §7 item 5 promises "the fixture-shape assert that the four head
  ranges are pairwise disjoint" and the shipped test 5 has no such assert — the property is enforced
  by the fixture's literals (offsets 0, 500, 1 000, 0; moduli 7, 11, 13, 17) and by the
  `assert(offset <= value)` / `assert(value < offset + vocab)` pair, which plant 1 shows firing. §7
  promising an assert its fence never writes is the T-080 shape, already in lessons; the evaluator
  found no hole it hides today, so nothing is asked for.
- One journal hygiene point, no change asked: the evaluation's Notes quote
  `round-1/implementer.md` for "with the `offset + vocab` guard deleted, every test passes". That
  sentence is not in the report — `grep` the run directory and it appears only in
  `evaluation.md`/`feedback.md`. The underlying measurement is right and useful (plant 5 kills that
  guard-delete via Appendix A's own `:523` case; what the 17 lines actually kill is the `vocab >=`
  weakening), but a quotation in a journal is what the next retro reads, and this one is a
  paraphrase inside quotation marks.
- `tests/equivalent_mutants.jsonl` is absent from §3's file table, and the mutation gate forces it
  into any diff whose guard chain answers one error from several conditions (`hotspots.sh` now shows
  `build.zig` ↔ `tests/equivalent_mutants.jsonl` coupled in 3 tasks). The evaluator ruled it in
  scope, and it cost one deviation entry. No change: making §3 predict which claims the mutation
  pass will need is not knowable at plan time.

## Changes made

1. `factory/lessons.md` (All roles, Zig 0.17 output line): a *passing* `zig build test --summary
   all` prints no test counts, only `N/N steps succeeded` — so a §6 `Check:` line predicting
   `577/577 tests passed` quotes a line no tool prints. Prevents: a plan check whose expected text
   cannot be produced by any run, and the evaluator spending part of its pass proving the count
   wasn't suppressed output (T-089 Deviation 3; T-094's §6 predicted the same shape).
2. `factory/lessons.md` (Planner, the citation sentence): where this repo already cites that
   reference line elsewhere, grep the *formula* in this tree before copying a number — T-089's
   `qwen4exp.cpp:94` (a blank line) sits beside its own `ple_rows_test.zig:40` citing `:95` for the
   same formula. Prevents: a plan-dictated citation token copied verbatim into two appendices and
   then into the shipped doc comment, which is this run's only product nit.
3. `factory/lessons.md` re-wrapped at 150 columns: 154 → 138 lines, every word of every existing
   lesson preserved, so the two clauses above fit under the hard 150-line cap and the next retro
   has 12 lines of slack. No lesson was merged away or deleted.
- No agent Guidance edits: the run failed on nothing a role's diligence caused. No ratchet in
  `fitness/manifest.json`: this run's numbers sit *on* their thresholds, not above them
  (`line_length_max` 100 of a fixed 100, `fn_lines_max` 65 against a fixed 70, `assert_density`
  2.043 against a fixed 2), and the two advisory rows that moved are not trends to gate —
  `fuzz_edges` 845 → 843 with no fuzz target added and the op unreachable from the fuzzers, and
  `mutants_equivalent` 0 → 3 where all three claims survived hand plants.

## Proposals

1. **Build `citations_bad` now — seventh recurrence, and this run supplies the cheapest rule, which
   needs no reference checkout at all.** Accepted in T-079, T-080, T-083, T-087, T-092, T-088 (range
   support) and T-094 (scope: symbols and conventions, not only `path:NNN`); still unbuilt. Minimum
   version, in ascending cost: (a) *within-tree disagreement* — for each reference symbol or formula
   cited with a line number anywhere in the tree, collect every citation of it and report when two
   disagree. This run's nit dies there with no external file opened: `ple_rows.zig:39` says
   `qwen4exp.cpp:94`, `ple_rows_test.zig:40` says `:95`, same formula. (b) For every
   `path.ext:NN[-MM]` in the plan's fences and in the applied diff, `sed -n 'NNp'` the target
   (in-tree, or the host checkout at `/home/erik/Documents/gits/Strata/...` for
   `third_party/strata-llama/...`) and report when it is absent or blank — :94 is blank. Advisory
   first, per the earlier acceptances.
2. **T-094's proposal 1 (the orchestrator parses the plan's §6 `command → expected` pairs and runs
   them before round 1) — third supporting run, and now the only thing that closes this class.**
   Two of T-089's five deviations are §6 predictions that disagree with a tree nothing was wrong
   with: `grep -c ple_rows src/ops.zig → 3` against 4, and the `577/577 tests passed` line no
   passing run prints. The planner-side lesson exists and was not followed; the mismatch is
   mechanically detectable at the same point where `plan_files_applied` is already recorded.
3. **No hotspot refactoring from this run, and no new threshold.** `factory/hotspots.sh report . 20`
   is unchanged in shape (`tests/golden/router_test.zig`, `ops/README.md`, `dense_attn_test.zig`
   top of churn; `build.zig` coupled to `src/ops.zig` in 7 tasks and to `run.sh` and the generated
   README in 6). T-089's change was local — 5 files, and the one `tests/golden` file touched was
   its own new test — so its friction is prose, which is proposal 1, not structure. T-094's proposal
   3 (one shared case-record type for the golden harnesses) and T-088's proposal 3 (one owner per
   generator's reference citations) already cover the coupling those tables show; do not open a third.
4. **Backlog note, not a task: the PLE guard chain's order is unobservable by construction.** The
   four conditions of `check_head_ranges` all answer `HeadRangeInvalid`, mirroring the reference's
   single four-condition `if` (`qwen4exp.cpp:116-119`), so three of its 64 mutants are equivalent
   and one bound weakening (`offset >= row_index_max`) is shadowed by the sum guard. If a later task
   ever gives those heads distinct errors, that chain becomes testable and the `equivalent-mutants`
   count for this file should fall to zero. Today it is a property of the ported reference, and the
   claims carry the argument.
