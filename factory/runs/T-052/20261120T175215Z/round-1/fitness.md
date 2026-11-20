### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.15 | >= 2 | 2.1666666666666665 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 211 | no_decrease - | 210 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | - | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | - | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | - | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 2 | no_increase - | - | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 0 | no_decrease - | - | yes | pass |
| fuzz | fuzz_ok | - | == 1 | - | yes | pass |
| mutation-score | mutation_score | - | track - | 0.944 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | - | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 1 | yes | pass |
| equivalent-mutants | mutants_equivalent | 0 | track - | - | no | pass |
| size | loc | 11233 | track - | 11213 | no | pass |

### Mutation: not applicable (no mutable src/ line changed since `9a1946e784dc`)
