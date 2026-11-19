### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 40 | <= 70 | 40 | yes | pass |
| line-length | line_length_max | 98 | <= 100 | 98 | yes | pass |
| assertion-density | assert_density | 2.4302325581395348 | >= 2 | 2.4642857142857144 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 131 | no_decrease - | 124 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 7 | no_increase - | - | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | - | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | - | no | pass |
| size | loc | 6406 | track - | 6023 | no | pass |

### Mutation: 0 of 0 mutants killed (lines changed since `8c55beb29a5b`)

0 did not compile and count for nothing; 0 s.

No mutant survived.
