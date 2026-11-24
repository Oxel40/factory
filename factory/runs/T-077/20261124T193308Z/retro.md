# Retro for T-077: One golden generator file and one golden test file per op

## Outcome

Approved in one round, every gate green on the first pass: a pure refactor, 20 files and 5 670
product-diff lines, with every golden byte identical (`git diff --name-only <base> --
tests/golden/ops/ tests/golden/quant/` empty), `tests` 366 → 367 and 7 of 7 planted mutants killed.
The planner needed two attempts (7 474 s total; attempt 1 was a 470-line §1–§9 with none of its 18
appendices on disk); implementer 1 637 s, evaluator 1 516 s. `## Nits` is the whole signal: three
nits, all in the C generator, none of them visible to any gate.

## What went well

- Eighteen whole-file appendices (A–R, ~6 600 lines) that the implementer extracted with `sed`/`awk`
  instead of retyping: the evaluator's per-fence diff came back empty except the five disclosed
  deviations. That is why a 5 670-line move took the implementer 27 minutes and one round.
- The implementer did not paper over the plan's self-contradiction. Deviation 1 quotes `plan.md:246`
  against Appendix A and applies the code, not the prose; Deviation 2 *measures* §7 item 8's kill
  claim, finds it false (`zig build test` exit 0 with the README differing at byte 6148), adds the
  three-needle order assertion Appendix L omits, and plant-kills it. The evaluator re-measured both.
- The acceptance's own check was run by the role that had to prove it: `run.sh` into the tree, then
  `git status --porcelain tests/golden/ops/ tests/golden/quant/` empty and the README's sha256
  quoted. The byte-for-byte evidence is the only witness this diff has, and it is in the report.
- `build.zig`'s eleven hand-written golden-module blocks became a 16-row table with two capability
  flags, so the next op golden adds a row and two files. That closes T-080's proposal 2 and thins
  `hotspots.sh`'s strongest coupling (`build.zig` × `ops_test.zig`, 7 tasks together).
- The evaluator planted where the tool cannot reach: a `build.zig` table row (`takes_ops`), a
  comparison flipped inside a test body, a README reorder run from a cache-cold tree, and `!=` → `>`
  at a `sample.zig` guard whose constants had just moved out of that file.

## What went wrong

- **The plan wrote a rule in prose and a fence that does not implement it, and the fence wins.**
  §4.3 states "a program opens its own `<op>.bin` at its first case and closes it at its last" and
  "a run that carries `--accuracy` writes no `.bin` at all: `run_first_framing` opens its output file
  only when `!accuracy`". Appendix A opens `<op>.bin` with `fopen(…, "wb")` *before* the tensor-ref
  loop that can `return 1` at `:633` and `:641`. So the split silently changed *when* the file is
  opened: a run whose shard list cannot answer a tensor name now truncates `rms_norm.bin`,
  `matvec.bin` or `swiglu.bin` in the repo and skips `fclose`, and the accuracy re-run truncates a
  golden the first matvec run wrote correctly. Those are nits 1 and 2 — a behavior change inside a
  task whose acceptance is "no golden byte moves". Why nothing saw it: the byte check runs only on a
  successful run, `fitness/analyzer/src/mutants.zig` plants nothing in `.c`, `.h` or `run.sh`
  (`mutants_planted 7` on a 5 670-line diff that is mostly C), and the planner never diffed its own
  fence against the base text it replaces — an open moved 25 lines earlier is invisible inside an
  809-line paste.
- **Two §7 kill claims were false before the round started, and `plan_problems` printed 0.** Items 7
  and 8 assert that a mis-ordered `run.sh` breaks the per-file FNV-1a tests and the README test; the
  second matvec run writes byte-identical bytes and README needles pin *presence*, not order. The
  plan contradicts itself across §4, §7 and Appendix A with no checker for it. Harm: none to the
  product — the implementer caught it — but had it trusted the plan the append order would have
  shipped unpinned, and the round paid a Deviation plus 13 lines for an assert the plan should have
  dictated.
- planner attempt 1: 470 lines, §1–§9 only, citing Appendix A/H/I/J/K with none on disk, §7.8
  headingless, and `assert_count` in the prediction block. The checker caught every one of those, and
  the retry bought pure writing — `diff plan-attempt-1.md plan.md` is 7 030 added, 32 changed, 253
  removed, so the shared `$TMPDIR` meant it re-measured nothing. The existing guidance already orders
  "append the block the moment it compiles" and the two self-greps, so this changes no prompt; it cost
  roughly 50 of the 7 474 s. The `assert_count` key is the third repeat of the wrong-key class (T-035,
  T-022), so the exact wrong token now appears in that bullet.
- Not a fault and nothing changed for it: the five planner failures immediately before this attempt
  (T-072–T-076, 180 s each) are the engine outage `factory/questions/T-076.md`'s Answer names
  (Strata non-finite, #879, "retry unchanged"). Nothing is taken from those journals.

## Changes made

- `factory/agents/planner.md` (Guidance, appended to the "the appendix fence is the single owner of
  the code it holds" bullet): a **behavior** rule §4 prose states is drift of the same kind as a
  restated signature; for every file the change splits or moves, `diff` the fence against the base
  text it replaces and read every hunk that is not a move — a changed open mode, a check now sitting
  *after* the write it used to precede, a dropped `fclose`; where the prose's rule is right, put the
  code that implements it in the fence. Prevents: nits 1 and 2 and Deviation 1.
- `factory/agents/planner.md` (Guidance, appended to the "a document the program *prints*" bullet): a
  needle pins presence, not order, so a §7 claim that reordering the generator runs breaks a test
  must name an output the reorder changes, and an order in printed text is pinned by comparing the
  offsets of its headings — dictated in the fence. Prevents: §7 items 7 and 8 going false and an
  append order shipping unpinned.
- `factory/agents/planner.md` (Guidance, metric-key bullet): the key is `asserts`, never
  `assert_count`. Prevents: one rejected plan document over a key name.
- `factory/lessons.md`: unchanged, at 148 of its 150-line cap. Both new rules are plan-authoring
  detail, and the general forms ("a comment the plan dictates is a claim", "the appendix fence is the
  single owner") already live in the planner's Guidance where they get applied.
- `factory/agents/implementer.md`, `factory/agents/evaluator.md`: unchanged. Both did more than their
  contract: the implementer measured a plan claim and closed it with a plant, the evaluator audited
  all five deviations and read the C by hand, and the ordering failure the lessons warn about did not
  happen (`run.sh` and `zig build test` green after the last edit).
- `fitness/manifest.json`: **unchanged.** Everything that passed sits at its threshold or is `fixed`
  (`function-length` 65/70, `line-length` at the fixed 100, `assertion-density` fixed at 2), and the
  counters are already hard zeros (`vacuous_asserts`, `parse_errors`, `layer_violations`,
  `import_cycles`, `unreferenced_files`, `unregistered_files`, `history_refs`, `todo_count`,
  `alloc_untested_files`, `unbounded_loops`, `recursive_fns`, `mutants_survived`). The movers are
  noise or trends: `fuzz_edges` 819 → 821 is Zig's cache warmth, `loc` 19 313 → 19 299 fell (a
  refactor shrinking Zig is not something to ratchet down), `usize_count` 0 and `allocation_sites` 3
  unchanged, `mutation_score` advisory because `no-surviving-mutants` is the gate. Nothing in the
  measured set reaches the C generators; that gap is a proposal, not a threshold.

## Proposals

1. **A golden-regeneration fitness function (analyzer feature, not a threshold).** The one automated
   check that can reach the generators is `tests/golden/gen/run.sh` into a scratch output directory
   plus a digest comparison against the committed `tests/golden/ops/*.bin` and `README.md`. Today
   `mutants_planted 7` on a diff that is mostly C reads as coverage, and no gate regenerates a byte —
   the task text and the implementer's `git status` are the only check. It would also make the fix for
   these nits checkable ("a run whose shard list cannot answer a `case_spec.tensor` leaves
   `git status --porcelain tests/golden/ops/` empty"). Prerequisite the implementer named as a
   Concern: `run.sh` has no output-directory override (`out_ops=$root/tests/golden/ops` in base and
   new alike), so it must gain one before a gate may run it.
2. **Task text that cites artifacts this tree does not have.** T-077's acceptance names
   "`fitness/metrics.jsonl` records the sha256 of `tests/golden/gen/ops.c`" and "the two
   `tests/golden/gen/*.c` checksums in `src/` comments": there is no `fitness/metrics.jsonl`, and no
   key in `fitness/history.jsonl` records a generator hash, so the line is unimplementable and the
   plan had to spend §9 ruling it out. Worth a human pass over backlog entries that cite factory
   artifacts, checking each still exists.
3. `BACKLOG.md:2031` cites `tests/golden/rope_test.zig:134-139`, a file this task deletes. No role
   may edit `BACKLOG.md`, so the pointer to `tests/golden/mrope_test.zig` needs a human.
4. **Close T-080's proposal 2** (one `build.zig` table for the golden test modules) — this task
   implemented it. T-080's proposal 1 (a plan self-consistency check) stays open, and this run sharpens
   what it would have to compare: not only backticked expressions, but §4's behavior prose
   ("opens its output file only when `!accuracy`") against the fenced code's order of operations, and
   every §7 kill claim against the artifact the reordered step writes.
