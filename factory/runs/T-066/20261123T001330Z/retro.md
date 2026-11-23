# Retro T-066 — One golden test file per op

## Outcome

Approved in one round, every gate green, and `plan_prediction` equalled `plan_actual` on every key
(`tests` 279, `loc` 14509, `assert_density` 2.0645, `mutants_planted/killed` 13/13, no stalls, no
path violations, planner 2 567 s in one attempt). `tests/golden/ops_test.zig` went 1 073 → 531
lines and its comparison tests moved to `rms_norm_test.zig`, `swiglu_test.zig`, `matvec_test.zig`
plus a shared `compare.zig`, and the last unnamed section limit in the case header gained
`case_output_values_max` with its guard and a both-sides test.

## What went well

- The task itself came from `factory/hotspots.sh` (`ops_test.zig`, 6 tasks x 1 777 lines) and did
  what a hotspot fix should: the next op golden task (T-059, T-064, T-065) touches its own test
  file and at most `compare.zig`.
- Appendices A–F were pasted byte-for-byte: every §6 `Check` reproduced in the worktree, and the
  evaluator re-derived the split with a multiset `comm` — 23 base lines without a twin, all of them
  `pub`/import/doc lines, zero test bodies or case-table numbers touched.
- The implementer caught **four false lines the plan dictated** and fixed each by grepping the words
  in the finished tree, keeping every line count and `line_length_max` intact. That is the behaviour
  the lessons ask for, applied unprompted.
- The new bound test pins the guard's *position and value*: the evaluator's hand plants moved it
  below `TruncatedCase`, above `EmptyCase`, and one slot up, and changed its constant by a factor of
  two and by one — all five died, and the two order mutants around it are exactly what the tool
  could not plant (see Proposals).

## What went wrong

- The plan authored four false or incomplete claims, all inside its own appendices: the sentence
  "The bytes come from `@embedFile`" pasted into three new files that contain no `@embedFile`
  (their bytes arrive as `compare.files[…].bytes`); an alias comment "the helpers an op test file
  besides this one needs" where §4.3's own row says the only other caller is the framing file; a
  hand re-wrapped `//!` header that dropped the word `model.` and shipped "reads the" before a new
  sentence; and §4.3's "measured" call-count table missing one helper, `within_ulp_bound`, from the
  name set it measured. Root cause: in a split task the appendices are *new files whose prose the
  plan writes by hand*, so a self-referential claim ("here", "this file", "besides this one", a
  construct the file does or does not contain) has to be checked against the appendix that becomes
  that file, not the base file it was copied from — and a table's row set has to come from a
  command over the base, not from memory. Nothing cost a round here only because the implementer
  grepped the words; copy them verbatim and this is a round of false comments, the exact shape the
  lessons already call the plan's.
- Secondary, and not a role's fault: the mutation pass planted 13 mutants, 10 of them inside
  `fn matvec_sections` — a test helper — because the `/// Test helper:` marker at
  `tests/golden/matvec_test.zig:84-85` attaches to the `const MatvecSections` on line 86 and not to
  the `fn` below it, while `compare.zig`'s three helpers, which are the code the split actually
  exposed, got none. And `guard_mutants` needs *both* adjacent guard lines to be changed lines, so
  a guard newly inserted into a chain of unchanged guards gets zero order mutants from the pass.

## Changes made

- `factory/agents/planner.md` (Guidance, comment-claim bullet): a fifth false-comment shape, the
  **self-reference** in a split task — grep the noun the sentence names in the appendix that *is*
  that file, word each copy for the file it sits in, and make prose edits in the scratch copy then
  paste the file whole. Prevents: three `@embedFile` headers and the dropped `model.` word.
- `factory/agents/planner.md` (Guidance, new bullet): a table's **rows** come from a command too —
  build the name list from the base file's declarations and paste a row for each. Prevents: §4.3's
  missing `within_ulp_bound` and the implementer having to re-derive where a moved helper goes.
- `factory/agents/retro.md` (Guidance, clean-run bullet): when `## Nits` says None, read `## Notes`
  and the implementer's `Deviations` — four deviations that each replace a false plan sentence are a
  planner fix on an otherwise flawless run, and Notes' tool facts go under Proposals. Prevents: a
  green one-round run being retro'd as "nothing to learn".
- `fitness/manifest.json`: none. Every ratchet-able margin is in a `"fixed": true` style function
  (`fn_lines_max` 48/70, `line_length_max` 100/100, `assert_density`, `usize_count`), and
  `fuzz_edges` is too noisy to gate (below).

## Proposals

1. **Analyzer: plant `guard-swap` when one of the adjacent pair is a changed guard, not only when
   both are.** `fitness/analyzer/src/mutants.zig:265-269` requires `guard and previous_guard`, and
   `guard` means the line is in the diff. T-066 inserted `TooManyOutputValues` between two unchanged
   guards, so both order mutants were outside the pass and `no-surviving-mutants` passed without
   ever testing the new guard's order; only the evaluator's hand plants covered it. Any task that
   inserts one guard into an existing chain is invisible to that operator today.
2. **Analyzer: decide the `/// Test helper:` skip per declaration, and report planted counts per
   file.** The marker at `tests/golden/matvec_test.zig:84-85` attaches to `const MatvecSections`,
   so `fn matvec_sections` was mutated as product code (10 of this round's 13) while the real shared
   helpers in `tests/golden/compare.zig` were skipped. Pick one rule — marker on the declaration it
   documents, or skip helper bodies in `tests/` by role — and print the per-file planted counts, so a
   diff whose newly-exposed file got zero coverage is visible without an evaluator's manual pass.
3. **`build.zig`: add the golden test modules from a list, not from a block each.** Three
   near-identical 12-line modules now sit in `build.zig` (142 lines, in 6 of the last 20 hotspots,
   coupled to `tests/golden/*` in 4 tasks), and T-059/T-064/T-065 will add more; the trap that one
   file may live in one module (`addImport("ops", …)` and `addImport("quant", …)` both pointing at
   `ops_module`) is repeated per block. T-066 §9 explicitly forbade a loop, so this is a human call.
4. **`fuzz_edges`: make it comparable, or leave it ungated.** One tree with no `src/` change measured
   640 (history), 635 (this round) and 620 (the implementer's run) — corpus-cache warmth, as
   `fitness/run.sh`'s header says. Pin the corpus/cache directory per run (or the fuzz input count)
   before anyone ratchets it; a `>=` floor on a number that moves by 20 between runs of the same
   bytes would fail rounds at random.
