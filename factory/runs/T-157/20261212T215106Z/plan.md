PLAN
## T-157: Split `src/cli/forward.zig`: the checkpoint report apart from the walk

### 1. Goal
Move the checkpoint comparison and the report's printing out of `src/cli/forward.zig` into a file of
its own, `src/cli/report.zig`, leaving the walk behind, and bring every function of both files to at
most 55 lines. No printed byte changes.

### 2. Assumptions
- The new file is named `report.zig`: the task names the concern ("the checkpoint report") and leaves
  the name to the plan.
- "and what only they use" covers the five checkpoint-name constants, the records the printers read
  (`Route_verdict`, `Route`, `Checkpoint`, `Stage`) and the capture side of a checkpoint
  (`read_residual`, `read_route`, `route_checkpoint`, `keeps_same_experts`, `ple_stage_diffs`).
  `Checkpoint`, `Stage` and `Route` are built by the walk and read by the printers, so they live in
  `report.zig` and `forward.zig` imports them: `report.zig` never imports `forward.zig`, which the
  `no-import-cycles` gate refuses.
- The comparison moves with the printing because `write_report` keeps its signature and reads
  `hc_init.bin` for its own input line: `read_residual` has to be reachable from `report.zig`.
- The split of `check_model` is at the binding: it opens the capture and the shard, reads the config
  and binds the weights; `walk_and_report` walks the blocks and writes the report.
- No test moves. All 28 test blocks of `src/cli/forward_test.zig` and the one of `forward.zig` stay
  where they are; the test file gains an import of the new module. `tests` stays 761.
- `ple_stage_diffs` moves with the rest of the checkpoint comparison and keeps writing into the
  caller's array; the `stages.append` loop stays in the walk, so `report.zig` holds no allocation
  site and the `allocation-failure-tests` gate is untouched.
- The reference for the behaviour check is the M3 capture at
  `/home/erik/.local/share/factory/reference/m3`, the model the same path `fitness/run.sh` uses.

### 3. Files
- `src/cli/report.zig` (new): the report's records, each checkpoint compared with the capture's file
  for it, and one printed line per checkpoint in text and in `--json`.
- `src/cli/forward.zig` (modified): the walk only -- the capture and shard opened, the runs, the
  blocks stepped in order, the command entry -- plus the import of `report.zig`.
- `src/cli.zig`: `_ = @import("cli/report.zig");` in its test block, the `registered-files` gate.
- `src/cli/forward_test.zig`: the moved names imported from `report.zig`; its header sentence names
  both files instead of one.

### 4. Design
Moved to `report.zig` with no line of their bodies edited: `checkpoint_input`, `checkpoint_layer`,
`checkpoint_ffn`, `checkpoint_logits`, `checkpoint_ple`; `Route_verdict`, `Route`, `Checkpoint`,
`Stage`; `print_checkpoint`, `print_route`, `print_stage`, `print_ids`, `write_report`,
`read_residual`, `read_route`, `keeps_same_experts`, `route_checkpoint`, `ple_stage_diffs`. Their
asserts move with them: the block number carried only by a `layer` line, a printed distance never
negative, two lists of one count whenever a comparison ran, `checkpoints.len <= 48` (the capture's
48 blocks), `expected.len > 0` on the routing window, `out.len == model_reference.ple_stage_count`
(one distance per name the capture holds) and one stage row per name.

New in `report.zig`:
- `fn missing_checkpoint(block: u64) Checkpoint` -- the checkpoint of a block this build runs no
  mixer over: `diff` null and a route of two empty lists under the `missing` verdict. Its body is
  that one constant, so it asserts nothing of its own; the invariants around it are the walk's own
  asserts on the `used` windows it never reaches.
- a 5-line file header saying what the module is for.

New in `forward.zig`:
- `fn walk_and_report(io: std.Io, gpa: std.mem.Allocator, reference: *model_reference.Reference,
  binder: *model_weights.Binder, blocks: u64, runs: *Runs, ple_stage: ?*model_ple.Run,
  json: bool, out: *Writer, refused: *Writer) !void` -- `block_diffs` over `blocks` blocks, then
  `write_report` over what it left, the two lists freed on every way out. Two asserts: the walk
  answered one checkpoint per block (`@as(u64, walk.checkpoints.items.len) == blocks`, paired with
  the same check inside `block_diffs`), and `runs.residuals.residual.len ==
  runs.residuals.captured.len` (both sides of every layer line are one wide residual).
- `check_model` keeps lines 1-33 of its body and ends in that call: 52 lines.
- `block_checkpoint`'s seven-line no-mixer return becomes
  `if (!runs_mixer(layer.kind)) return missing_checkpoint(block);`: 51 lines.
  Revised during the build: the awk over both files measures `check_model` and `block_checkpoint` at 52
  lines each and `walk_and_report` at 46; `missing_checkpoint`, `route_checkpoint` and
  `ple_stage_diffs` are marked `pub` because `block_checkpoint` in `forward.zig` calls them across the
  module boundary.

No numeric constant changes: the `48` of `write_report`'s assert, `".bin".len` in `print_stage`,
`model_reference.ple_stage_count`, `routing_name_bytes_max` and `residual_name_bytes_max` stay as
they are, and no `usize` is introduced.

### 5. Template
`src/cli/forward.zig` itself: the moved declarations keep their own order and bodies.
`missing_checkpoint` copies the `.route` literal it replaces in `block_checkpoint`.
`walk_and_report` copies the tail of `check_model` it takes over, defers included.

### 6. Steps
1. Write `src/cli/report.zig` with the moved declarations plus `missing_checkpoint`; register it in
   `src/cli.zig`. Check: `zig build test` is still green -- the copies in `forward.zig` are still
   there and the new module compiles on its own.
2. Delete the moved declarations from `forward.zig`, add `const report = @import("report.zig");` and
   qualify the uses (`report.Checkpoint`, `report.Stage`, `report.read_residual`,
   `report.ple_stage_diffs`, `report.route_checkpoint`, `report.missing_checkpoint`). Check:
   `zig build test` green, 761 tests.
3. Split `check_model` and trim `block_checkpoint`. Check: `zig build test` green, and no function of
   the two files over 55 lines (awk over both files).
4. Fix `src/cli/forward_test.zig`'s imports and header. Check: `zig build test` green.
5. `zig fmt src build.zig`; the analyzer over the tree for `vacuous_asserts`, `guarded_asserts`,
   `assert_density`, `pub_undocumented`, `unregistered_files`, `unreferenced_files`, `usize_count`.
6. Behaviour: rebuild and re-run both commands on the real model, and `cmp` each pair against the
   base capture taken before the first edit:
   `cmp "$TMPDIR/before-check.txt" "$TMPDIR/after-check.txt"` and the same for `--json`. Each run
   takes about 130 s. Paste both results.
7. `/home/erik/factory/fitness/run.sh`, then `fitness/mutate.sh` against the task base, one slice per
   call until every mutant has run, and kill what survives.

### 7. Tests
Nothing is deleted, renamed or weakened. What pins the moved code is already written, and this is the
assertion that pins each part of it:
- "the report of a two-block model: input, two layers, logits" and "the same report as one JSON
  object per line" -- every line of `write_report`, `print_checkpoint`, `print_route` and
  `print_ids`, text and `--json`, including the `missing` layer line and the `logits` line.
- "a block's line carries its numbers, and a block this build skips says missing" -- the numbers
  branch of `print_checkpoint` against its `missing` branch.
- "a route line names the block, every id in the gating's order, their count and the verdict",
  "a block whose gating kept no expert prints an empty route and a count of zero" and "a route no
  comparison ran prints no expected ids and no match either way" -- `print_route` on all four
  verdicts, both shapes, and the empty list through `print_ids`.
- "the ids of the experts a gate kept, against the ids the capture recorded", "a route the capture
  recorded in another order says reordered", "... for other experts says differ", "... with one
  expert twice says differ" -- `keeps_same_experts` and `route_checkpoint`'s verdict chain,
  including the equal-length negatives the `!=` guard needs.
- "the report reaches a file, and a match writes nothing to the error channel" and "a capture edited
  after it was opened is refused by name, after no report line" -- the two writers are real files, so
  the `flush()` calls of `write_report` and `read_residual` and the refusal text are pinned;
  "a capture file of the wrong size names the file it refused, and prints no report line" is the
  negative that keeps a refusal from mixing a half line into the report.
- "the command walks two blocks: ...", "two recurrent blocks walk, and each block's own ids meet its
  own capture", "a model whose file stops short of a block frees the walk's list of checkpoints" and
  the two `checkAllAllocationFailures` rows -- `check_model`, `walk_and_report` and `block_checkpoint`
  end to end, the free-list on the error path, and every allocation failed in turn.
  Revised during the build: three tests call `checkAllAllocationFailures` over this command, not two --
  "every allocation of the command's read is reported, and none of them leaks", "the command's walk
  frees everything it allocated when one of those allocations fails" and "every allocation of a PLE run
  failing is reported, and none of them leaks" -- and `forward.zig` keeps its own such test of
  `mixer_run`, which is what the `allocation-failure-tests` gate reads for that file.
- "the walk reports the same PLE stages in JSON, with its numbers and without them" and "a capture
  with the injecting block and no stage of it names every stage missing" -- `ple_stage_diffs` on a
  stage with a file and a stage without one.
No new test is planned: no moved line changes, so the mutants planted on them must die to the tests
above. If the mutation pass leaves a survivor, that survivor names the missing input and the test is
added for it.

### 8. Fitness risks
- `function-length` (`fn_lines_max <= 70`): 70 on the base, from `forward.zig:check_model`. After the
  split no function of the two files is over 55, so the tree's maximum falls to the next longest,
  `src/ops/attention.zig:attention`: the run measures `fn_lines_max` 65.
- `assertion-density` (`>= 2`): base 1088 asserts over 539 functions, 2.018552875695733. The split adds
  `walk_and_report`, which carries two asserts, and `missing_checkpoint`, which carries none: the run
  measures 1090 over 541, 2.014787430683919.
- `allocation-failure-tests` (`<= 0`): the walk's `stages.append` stays in `forward.zig`, which keeps
  its `checkAllAllocationFailures` test, and `report.zig` gets no allocation site.
- `registered-files`, `referenced-files`: `report.zig` is imported in `src/cli.zig`'s test block.
- `no-import-cycles`, `layering`: one direction only, `forward.zig` -> `report.zig`.
- `tests-never-shrink`, `fuzz-tests-never-shrink`: 761 and 6, unchanged.
- `explicit-int-sizes` (`usize_count no_increase`, 0): no `usize` in the new code.
- `comment-ratio` (`<= 0.307`): base 0.305; the new comments are the four-line module header, the two
  doc lines of `missing_checkpoint`, and the rewritten two-line comment on the checkpoint names.
  The run measures 0.305, unchanged.
- `line-citations-never-grow` (100), `pub-documented` (20): every moved declaration carries its doc
  comment and its citations verbatim.
- `forward-check-runs-gate`, `forward-layers-never-shrink` (36), `real-model-inspect`: unchanged by the
  run, and the printed bytes are the point of step 6's `cmp`, which printed nothing and exited 0 for
  the text pair (5689 bytes each side) and nothing, exit 0, for the `--json` pair (11723 bytes each
  side).
- `no-surviving-mutants`, `mutation-runs`: measured against the task base
  `271bbf3628335b3fc54123c8d7305ea95dd0cd89` with `MUTATION_JOBS=2 MUTATION_BUDGET_S=600`: 4 Zig files
  changed, 53 mutants generated, 39 planted, 39 killed, 0 survived, 14 invalid (did not compile), 544
  s, `"mutants_truncated": false`, so the tool named no further slice. `analyzer --mutants
  src/cli/report.zig` generates 51 of the 53 on its own: the new file is mutated whole.
- `doc-lines-deleted` (tracked): the moved doc comments are added back verbatim, and one base doc
  comment lost its second sentence, which counted numbers the lines it names do not print.

```fitness-prediction
{
  "files": 87,
  "functions": 683,
  "tests": 761,
  "loc": 41145,
  "fn_lines_max": 65,
  "line_length_max": 100,
  "asserts": 1119,
  "assert_density": 2.014787430683919,
  "density_asserts": 1090,
  "density_functions": 541,
  "recursive_fns": 0,
  "usize_count": 0,
  "todo_count": 0,
  "history_refs": 0,
  "parse_errors": 0,
  "unbounded_loops": 0,
  "swallowed_errors": 0,
  "allocation_sites": 16,
  "vacuous_asserts": 0,
  "guarded_asserts": 0,
  "layer_violations": 0,
  "import_cycles": 0,
  "unlisted_areas": 0,
  "alloc_untested_files": 0,
  "fuzz_tests": 6,
  "unreferenced_files": 0,
  "unregistered_files": 0,
  "build_ok": 1,
  "test_ok": 1,
  "test_releasesafe_ok": 1,
  "doc_lines_deleted": null,
  "fmt_ok": 1,
  "dependencies": 0,
  "inspect_real_ok": 1,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 867,
  "golden_regen_ok": 1,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.305,
  "pub_undocumented": 20,
  "forward_ok": 1,
  "forward_layers": 36,
  "forward_rel_l2_layer0": 7.955551070242233E-8,
  "forward_routes_matched": 3
}
```

### 9. Out of scope
- No change to what any command prints, to the CLI's argument parsing, or to
  `fitness/holistic/inspect.expected` and the M3 capture.
- `src/cli/forward_test.zig` is not split and its capture fixtures stay where they are; a second test
  file would copy them.
- No function outside the two files is shortened: `src/ops/attention.zig:attention` at 65 and
  `src/ops/rope.zig:mrope` at 62 stay as they are.
- `model_path`, `Request`, `check` and the run-allocation structs stay in `forward.zig`: they are the
  command and the walk's memory, not the report.
