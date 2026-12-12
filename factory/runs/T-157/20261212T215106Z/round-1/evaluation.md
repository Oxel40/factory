VERDICT: APPROVE

# T-157 round 1 — evaluation

## Plan conformance (all seven §6 steps, grepped)

- §3's four files are the four changed plus one extra (below); `src/cli/report.zig` is new and
  registered: `src/cli.zig:12` `_ = @import("cli/report.zig");` in its test block.
- §4's moved set is complete: all 20 named declarations are in `report.zig`, in the base's own
  order, plus `missing_checkpoint` (`src/cli/report.zig:286`) and the 4-line header (`:1-4`).
  `report.zig` imports only `model/ple.zig`, `model/reference.zig`, `ops/compare.zig` — no
  `forward.zig` edge, one direction only.
- §6.3's ceiling holds by the analyzer over this tree: longest in the two files is 52
  (`forward.zig:block_checkpoint`, `forward.zig:check_model`), `ple_stage_diffs` 49,
  `walk_and_report` 46. Tree `fn_lines_max` 65 (`src/ops/attention.zig:attention`), and no
  function outside the two files was touched (§9).
- §7 is kept literally: `git diff` on `src/cli/forward_test.zig` changes only the header sentence
  and seven import lines; no test body, name or assert moved, added or weakened — 28 test blocks
  there and 1 in `forward.zig`, as at the base; `tests` 761.
- Mutants: `tests/equivalent_mutants.jsonl` is not in the diff, so there is no equivalence claim of
  this change to judge. The `no-surviving-mutants` gate is **not** vacuous here:
  `analyzer --mutants src/cli/report.zig` run by me generates 51 mutants on the new file
  (31 `statement-delete`, 10 `negate`, 6 `boolean`, 2 `guard-delete`, 1 `arithmetic`, 1 `boundary`),
  and `fitness.json` carries `mutants_skipped_lines: 0`, `skipped: []`, `mutants_truncated: false`.
- Deviations 1-7 audited against the plan text: plan.md:50 does write
  `fn missing_checkpoint(block: u64) Checkpoint` without `pub`; plan.md:64-66 does say
  "`: 52 lines`" and "`: 51 lines`" and carries the in-place "Revised during the build" note at
  :67-69; plan.md:54 does say "a 5-line file header"; plan.md:124/126 hold the
  `checkAllAllocationFailures` sentence and its revision. Deviation 4's quoted base comment is the
  one in the diff, the base really declares five constants, `print_route` really prints no
  `max_abs`/`rel_l2`, and every `model_reference.ple_stage_names` entry starts with `ple`
  (`src/model/reference.zig:33-44`), so the rewritten comment is true of the text report.

## Correctness

I diffed the move mechanically instead of reading it: a per-declaration normalized diff (leading
`pub ` stripped) of the 20 moved declarations from base `src/cli/forward.zig` to
`src/cli/report.zig` shows exactly two text changes — the checkpoint-names doc comment and the new
`missing_checkpoint` — and nothing else. The declarations that stayed in `forward.zig` differ only
by `report.` qualification, `stages: *std.ArrayList(report.Stage)` / `!report.Checkpoint`, the
no-mixer return becoming `report.missing_checkpoint(block)` (whose body is the base's literal), the
dropped `const route: Route` annotation, and `check_model`'s doc sentence. So the printers, the
capture readers and the verdict chain are byte-for-byte the base's code, which is why the `cmp` of
the real-model pairs is credible; the gates' `forward-check-runs` step runs both modes
(`fitness/run.sh:149,153`) and reads `forward_layers 36` / `forward_routes_matched 3` from the
JSON, so both shapes ran on the real model this round.

State and cleanup across the split: `defer walk.deinit(gpa)` moved with the tail into
`walk_and_report`, so it still runs before `check_model`'s `runs.deinit` / `reference.deinit` /
`gguf_model.close` — the base's reverse-registration order is preserved — and `block_diffs` keeps
its `errdefer walk.deinit(gpa)` for the failure path. `runs: *Runs` keeps `residuals.residual` the
same buffer the blocks mutate, `reference` is passed as a pointer, and `ple_stage` still points into
`runs.ple`. Nothing in the split copies a residual or reorders a read after a free.

## Mutants I planted (one bash call each, in a copy at `$TMPDIR/T157-eval`, one shared cache dir)

Baseline in a fresh copy of `src tests build.zig build.zig.zon` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`: `31/31 steps succeeded; 913/913 tests passed`, exit 0
(the `failed command:` lines in that log are the CLI-usage tests writing to stderr).

| plant | result |
|---|---|
| swap `out`↔`refused` in the new `report.write_report` call (`forward.zig:468,474`) | killed — 10 tests failed |
| swap `runs.residuals.given`↔`runs.residuals.captured` in that call | killed — 3 tests failed |
| `missing_checkpoint`: `.verdict = .missing` → `.differ` (`report.zig:289`) | killed — 9 tests failed |
| delete `defer walk.deinit(gpa);` (`forward.zig:459`) | **invalid, not killed** — `error: local variable is never mutated`, so the tool's `statement-delete` here cannot be pinned |
| replace that same defer with `_ = &walk;` (frees nothing, compiles) | killed — `the walk reports the same PLE stages in JSON… leaked 4 allocations` |

4 killed, 1 invalid. The two same-`*Writer` and two same-slice argument orders at the new call site
are operators the tool does not plant, and both are pinned; the free that its deletion operator
cannot reach is pinned by the leak check. Together with 39 of 39 planted killed and 51 generated on
the new file, the moved code is covered, not merely compiled.

## Nits (non-blocking)

- None

## Notes (not for `src/`; for the retro and the record)

- `walk_and_report`'s two new asserts (dictated by plan.md:60-63) each restate an assert the callee
  writes on the same values one line later: `runs.residuals.residual.len ==
  runs.residuals.captured.len` is `block_diffs`'s `assert(wide.len == captured.len)` (`:523`) with the
  arguments it is handed at `forward.zig:446`, and
  `@as(u64, walk.checkpoints.items.len) == blocks` is `block_diffs`'s own
  `assert(walk.checkpoints.items.len == blocks)` at `:549` (which needs no `@as`). That is the
  "pair assertions" rule applied at a call boundary and both facts are true, so it is not a finding;
  density has headroom (2.0148 over the 2 floor; 1088/541 without them), so nothing was added to
  buy a metric.
- Unplanned file, unreported in the implementer's Files-changed table: `src/ops/compare.zig:3`
  re-points its doc comment from `cli/forward.zig` to `cli/report.zig`. `grep -n compare.zig
  plan.md` prints nothing, so §3's file list does not name it. I left it alone: after the split the
  new line is the true one (`print_checkpoint`/`print_route`/`print_stage` are in `report.zig`), and
  reverting it would file a false sentence.
- Two record numbers to correct, both outside `src/`:
  1. The Concerns bullet says "`Checkpoint`, `Stage`, `Route` and the checkpoint names are now `pub`
     in `report.zig`". They are not: `Route` is `const Route` (`src/cli/report.zig:75`) and the five
     names are `const checkpoint_input` … `const checkpoint_ple` (`:17-21`), exactly as at the base.
     Pub in the new file: `Route_verdict`, `print_route`, `write_report`, `read_residual`,
     `keeps_same_experts`, `Checkpoint`, `Stage`, `missing_checkpoint`, `route_checkpoint`,
     `ple_stage_diffs`.
  2. `fuzz_edges` this round is 840 (`round-1/fitness.json`, previous 824), not the 867 in the
     plan's fence and in the Fitness paragraph.
- Deviation 7's correction is itself imprecise, and it went into plan.md:126. `forward_test.zig`
  has three `checkAllAllocationFailures` calls — :637 runs `write_report` (now
  `report_module.write_report`), :1937 runs the command through `check_with_allocator`, and :1964
  runs `ple_run` via `ple_run_with_allocator` — so only *one* test calls it over the whole command,
  and §7's "the two rows" (the command and `write_report`) is not contradicted. Coverage is fine:
  the allocation-covered moved code (`write_report` → `read_residual`) keeps its checker at :637, and
  the analyzer measures `src/cli/report.zig` at `allocation_sites 0` while `forward.zig` keeps 9 sites
  with `alloc_failure_tests 1`.
- The re-point sweep is clean, and I re-ran it: `grep -rn "cli/forward.zig" src tests` prints
  `src/cli.zig:9`, `src/cli/report.zig:3`, `src/cli/run.zig:183`, `src/cli/forward_test.zig:753` and
  `src/model/forward.zig:2`; I read each sentence and all five are still true after the split
  (`model_path` and `mixer_run`'s allocation test really do stay in `forward.zig`;
  `init_wide_residual` is still called from `check_model`).
