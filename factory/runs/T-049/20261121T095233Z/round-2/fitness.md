### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.158273381294964 | >= 2 | 2.1285714285714286 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 238 | no_decrease - | 237 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| mutation-score | mutation_score | 1 | track - | - | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| size | loc | 12502 | track - | 12472 | no | pass |

### Mutation: 38 of 39 mutants killed (lines changed since `8545c7d16359`)

4 did not compile and count for nothing; 39 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `tests/golden/sample.zig:77` guard-swap: `if (element_count == 0) return error.EmptySample; ⏎ if (element_count > element_count_max) return error.TooManyElements; // before any multiply` → `if (element_count > element_count_max) return error.TooManyElements; // before any multiply ⏎ if (element_count == 0) return error.EmptySample;`: The two predicates are disjoint over every u32 the header can hold: an element count of 0 is never above element_count_max = 4_096, and a count above 4_096 is never 0, so at most one guard can fire and both orders answer the same error. Nothing observable sits between them either: no assert, allocation or slice happens before the second line, and the errors reach the caller unchanged, so no input - 0, 4_096, 4_097 or maxInt(u32) - tells the two orders apart.
