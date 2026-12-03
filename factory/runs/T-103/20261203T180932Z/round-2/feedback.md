VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0176125244618395 | >= 2 | 2.004024144869215 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 739 | no_decrease - | 726 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 15 | track - | 14 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 0 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 0 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 0 | == 1 | 1 | yes | **FAIL** |
| forward-layers-never-shrink | forward_layers | 0 | no_decrease - | 36 | yes | **FAIL** |
| forward-check-layer0 | forward_rel_l2_layer0 | - | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | 0 | track - | 0 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.306 | <= 0.307 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 16 | track - | 35 | no | pass |
| fuzz-coverage | fuzz_edges | 825 | track - | 842 | no | pass |
| mutation-score | mutation_score | 0.984 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 1 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 16 | track - | 20 | no | pass |
| mutants-planted | mutants_planted | 64 | track - | 60 | no | pass |
| mutants-generated | mutants_generated | 80 | track - | 80 | no | pass |
| size | loc | 39038 | track - | 38077 | no | pass |

**no-surviving-mutants** offenders:
- `src/model/ple.zig:289 statement-delete survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
exit status 134
routes: 0, matching the capture in order: 0
/home/erik/.local/state/factory/worktrees/T-103/src/main.zig:20:37: 0x1224c1d in main (main.zig)
    std.process.exit(try cli_run.run(init.io, init.gpa, argv));
                                    ^
/usr/lib/zig/std/start.zig:827:30: 0x12256a8 in callMain (std.zig)
    return wrapMain(root.main(.{
                             ^
/usr/lib/zig/std/start.zig:248:5: 0x1204f01 in _start (std.zig)
    asm volatile (switch (native_arch) {
    ^
timeout: the monitored command dumped core
```
### Mutation: 62 of 64 mutants killed (lines changed since `b6efc0496bec`)

16 did not compile and count for nothing; 775 s. 35 of the lines are in `/// Test helper` functions, which are never mutated (`src/model/layer.zig` 6, `src/model/ple_test.zig` 28, `src/ops/ple_score.zig` 1): only a hand plant tests them.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/model/ple.zig:289` statement-delete: `try quant_dequantize.dequantize_rows(mix.norm_key, 0, b.gamma);` → `(line deleted)`

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:355` statement-delete: `errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it` → ``: `mixer_run` allocates `shape.total_elements` values on the line above, and hands that run and the same `Shape` to `Buffers.from_slice`, whose only refusals are `NoMemory` when `memory.len == 0` and `BufferLengthMismatch` when `memory.len` is other than the sum of `parts_of(s)` it asserts equals `s.total_elements`. `shape` sets that field to the sum of the same `parts_of(&s)` walk and asserts the sum exceeds `row_elements`, which `@max(@max(embd, value_dim), conv_taps)` puts at or above `conv_taps`, itself asserted at 1 or more. So the run `mixer_run` allocates is never of no elements and never of a length the carve refuses: the `errdefer` has no input that runs it, and no test can tell the deleted free from the written one. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed.
