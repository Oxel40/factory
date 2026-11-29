# T-132 round 1 — implementer

## Summary

The plan's three source files were already in the tree at `d8e365f` (the orchestrator wrote
Appendix A, B and C): this round changed nothing under `src/`, verified those files byte for byte
against the task base, made the one edit §6 left to the implementer (item 7, the appended
equivalent-mutant claim), and ran every §6/§7 check plus the gates and the mutation pass.

What this round wrote, in the worktree:

```
$ git status --short
 M tests/equivalent_mutants.jsonl
```

The diff of the whole task against its base (`git diff --numstat b8477c2`):

```
2	0	factory/runs/T-132/20261129T142341Z/orchestrator.md
874	0	factory/runs/T-132/20261129T142341Z/plan.md
25	0	factory/runs/T-132/20261129T142341Z/task.md
1	0	src/model.zig
24	212	src/model/config.zig
217	0	src/model/config_rules.zig
1	0	tests/equivalent_mutants.jsonl
```

The first three rows are the orchestrator's own run journal (the task, the plan, its one journal
line), not this round's work. The `src/` rows are `d8e365f`'s, unchanged by this round; the
`tests/` row is this round's.

Checks run, each with the output this session got:

- §6 step 4, the acceptance's first bullet — the plan's own `grep -qzF` loop over the 15 moved base
  ranges: `moved blocks byte-identical: 15, not found: 0`.
- §6 step 5 — same idea for what stayed: base lines 8..500 minus line 14 (the `ple_rows` import)
  minus the 15 moved ranges, split on blank lines, each block looked for contiguously in the new
  file: `kept items contiguous in config.zig: 25 of 25`.
- §6 step 6 — `zig fmt --check src build.zig` exit 0.
- §6 step 7 — the claim appended by the plan's `jq` pipeline (not retyped): it selected exactly 1
  line and `wc -l tests/equivalent_mutants.jsonl` went 27 → 28. The appended line is §7 item 10's
  text with only `.file` changed:

  ```
  {"file":"src/model/config_rules.zig","operator":"boundary","original":"if (size == 0 or offset > ple_head_range_max or size > ple_head_range_max or","mutated":"if (size == 0 or offset >= ple_head_range_max or size > ple_head_range_max or","reason":"The two comparisons differ only at `offset == ple_head_range_max`, and that pair is refused either way: with `size == 0` the guard's first conjunct holds, and with `size >= 1` the sum `offset + size` is at least `ple_head_range_max + 1`, so its fourth conjunct holds. Both forms answer the one error `PleHeadRangeInvalid`, with nothing observable between the conjuncts, so no input can tell them apart."}
  ```

- §6 step 8 / §7 item 7 — `git diff --name-only b8477c2 -- src/cli src/gguf src/ops src/quant tests`
  prints `tests/equivalent_mutants.jsonl` and nothing else.
- §7 item 5 — `grep -n '@import' src/model/config_rules.zig`:

  ```
  8:const std = @import("std");
  11:const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts
  ```

  (line 9 is `const assert = std.debug.assert;`, not an import). No `"config.zig"`, no `../model/`.
- §7 item 6 — `grep -rln 'config_rules\.zig"' src tests` prints `src/model/config.zig`,
  `src/model.zig`, and `tests/equivalent_mutants.jsonl` — the last is the appended claim's `.file`
  field, which that pattern also matches; the only two Zig importers are the two the plan names.
- §7 items 1–4 — the named tests were not touched and run: `grep -c '^test "'` gives 29 in
  `src/model/config_validate_test.zig` and 25 in `src/model/config_test.zig`, and `zig build test`
  exits 0 over them.
- §7 item 8 — analyzer: `"unregistered_files":0, "unreferenced_files":0`. Its negative space was
  measured too: deleting Appendix C's registration line from `src/model.zig` and re-running the
  analyzer prints `{"layer_violations":0,"import_cycles":0,"unregistered_files":1,"unreferenced_files":0}`.
- §7 item 9 — `awk 'length > 100' src/model/config_rules.zig src/model/config.zig` prints nothing;
  `fn_lines_max` 65.
- Extra to §7 item 7 ("drop any one of them from Appendix B and that file stops compiling") — each
  of the 12 re-export lines was deleted in turn and `zig build test` run; every one fails, and the
  file was restored (`md5sum` before and after: `d287993ccfe8c55a28e2494c27aeb47  src/model/config.zig`):

  ```
  Config               exit=1  src/model/config.zig:123:52: error: use of undeclared identifier 'Config'
  Error                exit=1  src/model/config.zig:123:46: error: use of undeclared identifier 'Error'
  Layer_kind           exit=1  src/model/config_validate_test.zig:14:33: error: root source file struct 'model.config' has no member named 'Layer_kind'
  Ple                  exit=1  src/model/config.zig:134:27: error: use of undeclared identifier 'Ple'
  injects_ple          exit=1  src/model/config_validate_test.zig:16:34: error: root source file struct 'model.config' has no member named 'injects_ple'
  is_full_attention    exit=1  src/model/config_validate_test.zig:18:40: error: root source file struct 'model.config' has no member named 'is_full_attention'
  layer_kind           exit=1  src/model/config_validate_test.zig:17:33: error: root source file struct 'model.config' has no member named 'layer_kind'
  validate             exit=1  src/model/config.zig:151:9: error: use of undeclared identifier 'validate'
  ple_head_count_max   exit=1  src/model/config.zig:204:30: error: use of undeclared identifier 'ple_head_count_max'
  ple_head_range_max   exit=1  src/model/config_validate_test.zig:24:41: error: root source file struct 'model.config' has no member named 'ple_head_range_max'
  ple_ngram_size_max   exit=1  src/model/config.zig:203:54: error: use of undeclared identifier 'ple_ngram_size_max'
  rope_section_count   exit=1  src/model/config.zig:127:28: error: use of undeclared identifier 'rope_section_count'
  ```

## Files changed

- `tests/equivalent_mutants.jsonl` — one line appended (§6 item 7), 27 → 28 lines. No existing line
  rewritten or deleted.
- `src/model/config_rules.zig` (217 lines), `src/model/config.zig` (312 lines, +24/-212),
  `src/model.zig` (+1) — the plan's Appendix A, B, C, in the tree from `d8e365f`. This round made
  no edit to them: `diff` of `$TMPDIR` copies of the three fences against the tree files printed
  nothing, and the md5s are `d287993ccfe8c55a28e2494c27aeb457`,
  `e74e3a7ff1e7ba7dfa2bb7a39e165474`, `0dce013434fd46ce4c99ce1b7d68a8d7`.
- Nothing under `bench/`, `build.zig`, `build.zig.zon`, or any test file.

## Deviations from the plan

None. Every §6 step ran, and the two `src/` proofs (§6 items 4 and 5) reproduce the plan's scratch
numbers exactly (15/15 moved blocks, 25 of 25 kept blocks).

## Fitness

```
zig fmt --check src build.zig   exit 0
zig build                       exit 0
zig build test                  exit 0
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness3"` → exit 0, header
`### Fitness: all gates pass`, 43 `| pass |` rows and 0 `| fail |` rows. The metrics §8 predicts,
as measured here: `loc 27912`, `tests 568`, `assert_density 2.02416918429003`,
`comment_ratio 0.310`, `line_citations 100`, `pub_undocumented 20`, `fn_lines_max 65`,
`line_length_max 100`, `layer_violations 0`, `import_cycles 0`, `unregistered_files 0`,
`unreferenced_files 0`, `citations_bad 0`, `symbols_bad 1`, `todo_count 0`, `usize_count 0`.
`fuzz_ok`, `golden_regen_ok`, `tests-releasesafe` and `real-model-inspect` all ran in that pass and
pass (the whole run took 23 s warm, 72 s cold). The three mutation rows print `-` in that table
because `FITNESS_MUTATION_BASE` was unset — those gates did not run there; the pass below is them.

`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh .
"$TMPDIR/mutation2" b8477c2c6cfb3cbf4445df300611e688f47feed7` → exit 0:

```
### Mutation: 51 of 52 mutants killed (lines changed since `b8477c2c6cfb`)

0 did not compile and count for nothing; 103 s.

No mutant survived.
```

`mutation2.json`: `"zig_files_changed":3,"mutants_generated":52,"mutants_truncated":false,
"mutants_planted":52,"mutants_killed":51,"mutants_survived":0,"mutants_equivalent":1,
"mutants_invalid":0,"seconds":103,"survivors":[],"mutation_score":1`. The one equivalent claim is
the ledger line above, planted at `src/model/config_rules.zig:129`; it is the plan's §6 item 7
claim, made from the existing line, not written here.

## Concerns

1. §7 item 11's second half is false as written. Replacing `config_rules.zig`'s
   `../ops/ple_rows.zig` import with a `src/model/` file does **not** move the `layering` gate —
   same-area imports are allowed. Measured with the fitness analyzer over the tree (each line is
   one analyzer run):

   ```
   BASELINE:  {"layer_violations":0,"import_cycles":0,"unregistered_files":0,"unreferenced_files":0}
   NO-REG:    {"layer_violations":0,"import_cycles":0,"unregistered_files":1,"unreferenced_files":0}
   MODEL-IMP: {"layer_violations":0,"import_cycles":3,"unregistered_files":0,"unreferenced_files":0}
   CLI-IMP:   {"layer_violations":1,"import_cycles":3,"unregistered_files":0,"unreferenced_files":0}
   CYCLE:     {"layer_violations":0,"import_cycles":2,"unregistered_files":0,"unreferenced_files":0}
   RESTORED:  {"layer_violations":0,"import_cycles":0,"unregistered_files":0,"unreferenced_files":0}
   ```

   `MODEL-IMP` imports `weights.zig`, `CLI-IMP` imports `../cli/inspect.zig` (an area above
   `model`), `CYCLE` imports `config.zig`. So a `src/model/` import is caught by
   `no-import-cycles`, and only an import from an area above catches `layering`. Nothing in the
   shipped tree needs changing — the actual import is `../ops/ple_rows.zig` and both counters are
   0 — and the tree was restored before any gate ran (`RESTORED` row above, md5s in *Files
   changed*, and `zig build test` exit 0 afterwards).
2. §7 item 11's first half — "`zig build test` fails if `config_rules.zig` is registered in a
   second module" — was not run; it needs a second module rooted at that file, which is a
   `build.zig` edit the plan puts out of scope. The registration is pinned instead by the
   `NO-REG` row above (`unregistered_files` 0 → 1) and by §7 item 8's 0/0 in the analyzer.
3. The base ledger line `{"file":"src/model/config.zig","operator":"boundary","original":"if
   (size == 0 or offset > ple_head_range_max ...}` is now stale: that guard no longer lives in
   `config.zig`. §9 says append and never rewrite, so it stays; the tool reports
   `mutants_invalid: 0`, and its claim now travels on the appended line under the new path. The
   evaluator may prefer the stale line dropped — that would be a rewrite §9 forbids.
4. `symbols_bad 1` is base's own, `src/cli/inspect.zig:142 dual_hidden_size`, listed by the fitness
   report and untouched by this task.
5. `doc_lines_deleted` printed `-` in my run because it needs `FITNESS_MUTATION_BASE`; the round
   run will fill it. The move carries every doc comment with its code: `config.zig`'s header goes
   7 `//!` lines → 6, `config_rules.zig` adds 6, and the 24 added lines of `config.zig` are those
   6 header lines, 2 blank, the import, the alias, its 2 comment lines and the 12 re-exports
   (pasted in *Files changed*' diff); no kept code or comment line of the reader was edited.
6. The plan's mutation risk (§8: "the pass now mutates **every** line of `config_rules.zig`") did
   not produce a survivor: 52 planted, 51 killed, the 52nd is the claimed equivalent. So no test
   was needed and none was added, which is what the acceptance's unchanged `tests` metric (568)
   asked for.
