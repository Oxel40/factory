VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 103 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 2.0051150895140664 | >= 2 | 2.0056338028169014 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 1 | <= 0 | 0 | yes | **FAIL** |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 628 | no_decrease - | 610 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 9 | track - | 6 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.315 | 0.307 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 4 | track - | 13 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 844 | no | pass |
| mutation-score | mutation_score | 0.972 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 2 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 30 | track - | 17 | no | pass |
| mutants-planted | mutants_planted | 72 | track - | 102 | no | pass |
| size | loc | 31457 | track - | 29665 | no | pass |

**line-length** offenders:
- `src/cli/forward.zig:195 is 103 columns`

**no-vacuous-asserts** offenders:
- `src/cli/forward.zig:1462 assert can never fire (own_definition)`

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:1383 limit survives (Mutation section below)`
- `src/cli/forward.zig:164 statement-delete survives (Mutation section below)`

### Mutation: 70 of 72 mutants killed (lines changed since `c80206dc4e80`)

30 did not compile and count for nothing; 164 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:1383` limit: `const image_file_bytes_max: u64 = 12288;` → `const image_file_bytes_max: u64 = 12289;`
- `src/cli/forward.zig:164` statement-delete: `errdefer gpa.free(memory); // the carve refuses, and the run was never handed to the caller` → `(line deleted)`
