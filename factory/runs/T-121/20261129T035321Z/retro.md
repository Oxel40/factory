# Retro for T-121: Comments in the remaining golden op tests, part 2

## Outcome

Approved in one round, every gate green, `## Nits` None. The four files (`mrope`, `ple_rows`,
`matvec`, `dequantize`) went from 449 to 215 comment-only lines, `line_citations` 108 → 100,
`comment_ratio` 0.319 → 0.313, and no line of code moved. Planner 3 260 s, implementer 871 s,
evaluator 1 020 s; one planner attempt, `plan_problems: 0`, `plan_files_applied: 4`, no retries,
stalls, timeouts or path violations.

## What went well

- The plan's fences **were** the tree: the evaluator extracted all four Appendix fences and diffed
  them — A, C, D byte-identical, B off only by a 5-line re-wrap §2 pre-authorizes ("a kept clause
  may be re-wrapped… no sentence is compressed"). And §8's `fitness-prediction` reproduced exactly:
  all 44 keys, `comment_ratio` 0.313, `line_citations` 100, `loc` 26 878, `tests` 538. That is the
  fifth sweep in a row where the §3/§8 numbers came out of the fences instead of arithmetic
  (T-116's §8 prediction had been a hedge).
- A comment-only diff makes the mutation gate vacuous (0 planted, mutate.sh says so itself), and the
  evaluator did not accept the table for it: it **falsified the guards** — `21_632` → `21_633`
  makes `zig build test` exit 1, a needle literal `qwen4exp.cpp:85` → `:86` fails the README-needles
  test, a planted `// ggml.c:4289` moves both the acceptance grep (3 → 4) and the gate's
  `line_citations` (100 → 104), and it checked both directions of the code-identity `sed`/`diff`
  plus that the `sed` cannot cut inside a string literal in these files. That is the right
  substitute for a mutation section that can plant nothing.
- The sweep deleted a base comment that was simply false (`dequantize_test.zig`: "The values alone
  are longer than the file") instead of rewording it — what the task asks for.

## What went wrong

1. **One defect shipped from a plan fence**: Appendix B wrapped `newest-first` across two `///`
   lines where the base held it whole (`ple_rows_test.zig:216` at the base), so the applied tree
   read `…predecessors newest-` / `/// first, …`. Cost: the run's only implementer edit, one
   Deviation, one evaluator audit; zero rounds. Root cause: the planner re-wrapped a kept clause to
   the column limit and never read its own fence's line breaks — the same blind spot as T-130's six
   danglers, and the orchestrator's `comment_cut` check cannot see a split word either (it reads the
   last line of blocks of two or more comment lines).
2. **The run's one false sentence was authored twice, and it is about the plan, not the product.**
   Deviation 2 reported that §3's `7 → 2` for `ple_rows_test.zig` disagrees with §6 step 3's `0`. It
   does not: §2 of the same plan states the acceptance grep (literals blanked) prints 3 and 5 at the
   base, the raw grep 3 and 7, and that the two surviving needle literals "keep counting in
   `line_citations`, which does not blank literals" — §3's column is the gate's counter and §6 step 3
   is the task's grep, exactly as defined. The evaluator grepped §3 and §6, confirmed "the
   discrepancy is in the plan's own two columns", and so the false claim landed in the approved
   record of a run with no nit. T-057's phantom-citation rule was followed in form (`grep -n` the
   cited sections) and missed in substance (nobody read the section that *defines* the counter).
3. Everything else in the record was factory noise, correctly resolved and needing no rule: the
   mutation gate "passing by having nothing to run", and a green `zig build test` printing
   `failed command: …/test --listen=-` — the implementer raised it as a Concern and the evaluator
   answered it by finding the distinguishing line (`+- run test w`, a warning after the golden
   harness's deliberate stderr; the planted false assertion does exit 1). Both are already in
   `factory/lessons.md`.
4. `factory/hotspots.sh report . 20` — the input this prompt asks for — printed nothing and exited
   141. Not a role's failure; see Proposals.

## Changes made

- `fitness/manifest.json`: `comment-ratio` gate `<= 0.33` → `<= 0.32` (measured here 0.313 = 7 737
  commented lines over 24 740 non-blank, 179 lines of headroom), description updated with T-116
  (0.319) and T-121 (0.313) and the remaining sweeps listed as T-117…T-125. Prevents: comment
  volume creeping back after five sweeps took it 0.372 → 0.313.
- `factory/agents/planner.md`, sweep-fence bullet: where §2 allows a re-wrap, keep words whole
  (T-121's Appendix B shipped `newest-` over `first`). Prevents: this run's only deviation and the
  report churn around it.
- `factory/agents/implementer.md`, report-claims bullet (the one that already governs
  `## Deviations from the plan`): a plan number you merely measured is not a deviation, and before
  calling two plan sections inconsistent, grep the section that defines the counter. Prevents:
  phantom deviations that put a false claim about the plan into an approved run.
- `factory/agents/evaluator.md`, deviation-audit bullet: the same rule from the audit side — a
  deviation alleging a plan inconsistency is checked against the plan's definition of the counter,
  and repeating the implementer's misattribution is what shipped the false line here.
- `factory/lessons.md`: unchanged (1 798 of 1 800 words; nothing here is a new principle — the two
  noise items are already lessons).

## Proposals

1. **`factory/hotspots.sh` silently prints nothing.** `report()` runs
   `counted=$(task_commits "$repo" "$tasks" | wc -l)`, and `task_commits` ends in `head -n "$2"` over
   a 597-line `git log`; under `set -euo pipefail` the SIGPIPE (exit 141) aborts the function, so the
   churn and coupling tables every retro is told to read are missing — `report . 3`, `. 10`, `. 20`
   all exit 141 with empty stdout. One-line fix: take the first N with `awk "NR<=$2"` or
   `sed -n "1,${2}p"` instead of `head`.
2. **Fix the end state of `line-citations-never-grow` before the `src/` sweeps run.** T-121's Notes
   says the counter "cannot go below 100 without regenerating `tests/golden/ops/README.md`" — true of
   its four files, wrong for the tree. Measured here: of the 100 hits, 14 are needle string literals
   in six `tests/golden/*_test.zig` files (the blanked-literal grep prints 0 for every one of them)
   and the other 86 occurrences are comments under `src/quant/` and in `src/gguf/model_files.zig`, which
   pending T-117 and T-118…T-125 will take out. So the sweeps' floor is ~14, and the manifest's
   stated end state (`the comment sweep tasks take the count to 0, and the retro then turns this into
   `<= 0``) can never happen: the 14 needles pin sentences the C generator prints into
   `tests/golden/ops/README.md`, which itself holds 76 `path:N` citations (T-115, T-116: a needle
   deleted is invisible in the code and only the README-grep test fails). Choose either (a) a task
   that rewords the generator's citations and the 14 needles together, or (b) amend that
   description so the end state is the literal needles, `<= 14`, not 0.
3. **Re-file T-116 proposal 2 — an advisory metric for doc-comment lines a diff deletes — second
   measured instance.** This run's Notes names three deleted `///` lines whose information the code
   does not restate: `mrope_test.zig:553` `compare_case` (now the file's only undocumented
   multi-line helper), `dequantize_test.zig:73` `compare_sample` (its `u32` return no longer named as
   the count of disagreeing elements), `ple_rows_test.zig:39` `ple_token_count_max`'s 4 096 (a fixture
   bound with no note and, unlike its two siblings, no reference name to cite). The evaluator weighed
   them and declined a nit — defensible, they are private declarations and TigerStyle asks for docs on
   public ones — but `pub_undocumented` covers `src/` only, so in a `tests/golden/` sweep a deleted
   doc line is invisible to every gate while the acceptance metric pays for deleting it, and no task
   still `todo` lists these four files (T-117…T-125 are `src/` sweeps), so nothing carries them.
4. **No hotspot task from this run.** Its four files are sweep targets and are now swept (over the
   last 20 merges: `mrope_test.zig` 159 lines, `ple_rows_test.zig` 109, `dequantize_test.zig` 68,
   `matvec_test.zig` 61, all in the `tests/golden` area alone); the churn leaders remain
   `src/model/config_test.zig` (already split by merged T-126), `src/model/weights.zig` and
   `src/model/config.zig`, and the cross-area coupling that would make a sweep local is the open
   T-086 proposal 2 / T-088 proposal 3, deferred by the humans to M3. Do not open a third. (Those
   numbers come from the script's own `changes()` data; its report tables are broken — proposal 1.)
5. **Nothing queued from the evaluation itself:** `## Nits` is None, so `nits_followup` has no task to
   build, and the Notes items are judgments about deleted text, not false lines sitting in the tree.
