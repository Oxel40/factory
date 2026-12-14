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
| assertion-density | assert_density | 2.0067567567567566 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 807 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 28 | track - | 21 | no | pass |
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
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 13 | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 823 | track - | 843 | no | pass |
| mutation-score | mutation_score | 0.938 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 5 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 18 | track - | 8 | no | pass |
| mutants-planted | mutants_planted | 81 | track - | 94 | no | pass |
| mutants-generated | mutants_generated | 121 | track - | 102 | no | pass |
| size | loc | 44501 | track - | 43130 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:580 negate survives (Mutation section below)`
- `src/cli/forward.zig:581 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:581 operand survives (Mutation section below)`
- `src/cli/forward.zig:259 statement-delete survives (Mutation section below)`
- `src/model/output_head.zig:232 statement-delete survives (Mutation section below)`

### Mutation: 76 of 81 mutants killed (lines changed since `f1ad18561233`)

18 did not compile and count for nothing; 1207 s. 99 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 79, `src/model/output_head.zig` 20): only a hand plant tests them. Only the first 99 of 121 ran. Run the same command with `MUTANTS_OFFSET=99` for the rest.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:580` negate: `const block_ple: ?*model_ple.Run = if (layer.ple != null) ple_stage else null;` → `const block_ple: ?*model_ple.Run = if (layer.ple == null) ple_stage else null;`
- `src/cli/forward.zig:581` arithmetic: `const ids: []u32 = runs.layer.ids[block * used ..][0..used]; // this block's own window` → `const ids: []u32 = runs.layer.ids[block / used ..][0..used]; // this block's own window`
- `src/cli/forward.zig:581` operand: `const ids: []u32 = runs.layer.ids[block * used ..][0..used]; // this block's own window` → `const ids: []u32 = runs.layer.ids[block ..][0..used]; // this block's own window`
- `src/cli/forward.zig:259` statement-delete: `errdefer gpa.free(scratch);` → `(line deleted)`
- `src/model/output_head.zig:232` statement-delete: `previous = logits[id];` → `(line deleted)`
