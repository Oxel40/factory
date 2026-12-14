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
| assertion-density | assert_density | 2.005226480836237 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 784 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 22 | track - | 21 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | - | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | - | track - | 1 | no | pass |
| forward-check-layers | forward_layers | - | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | - | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | - | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | - | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | - | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | - | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.304 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 16 | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 843 | track - | 843 | no | pass |
| mutation-score | mutation_score | 0.647 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 6 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 4 | track - | 8 | no | pass |
| mutants-planted | mutants_planted | 17 | track - | 94 | no | pass |
| mutants-generated | mutants_generated | 21 | track - | 102 | no | pass |
| size | loc | 43313 | track - | 43130 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:54 boundary survives (Mutation section below)`
- `src/cli/forward.zig:376 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:54 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:367 statement-delete survives (Mutation section below)`
- `src/model/attention.zig:246 statement-delete survives (Mutation section below)`
- `src/model/reference.zig:25 limit survives (Mutation section below)`

### Mutation: 11 of 17 mutants killed (lines changed since `3e5c65805214`)

4 did not compile and count for nothing; 266 s. 26 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 26): only a hand plant tests them.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:54` boundary: `if (block_count <= model_reference.captured_block_count) return;` → `if (block_count < model_reference.captured_block_count) return;`
- `src/cli/forward.zig:376` arithmetic: `.scale = 1.0 / @sqrt(@as(f32, @floatFromInt(shape.head_elements))),` → `.scale = 1.0 * @sqrt(@as(f32, @floatFromInt(shape.head_elements))),`
- `src/cli/forward.zig:54` guard-delete: `if (block_count <= model_reference.captured_block_count) return;` → `if (block_count <= model_reference.captured_block_count) {}`
- `src/cli/forward.zig:367` statement-delete: `errdefer gpa.free(memory); // the carves are the last step, and nothing owns the run before them` → `(line deleted)`
- `src/model/attention.zig:246` statement-delete: `self.written = 0;` → `(line deleted)`
- `src/model/reference.zig:25` limit: `pub const captured_block_count: u64 = 48;` → `pub const captured_block_count: u64 = 49;`
