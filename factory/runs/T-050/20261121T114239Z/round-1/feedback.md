VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1188811188811187 | >= 2 | 2.158273381294964 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 251 | no_decrease - | 238 | yes | pass |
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
| mutation-score | mutation_score | 0.942 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 3 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 1 | no | pass |
| size | loc | 13196 | track - | 12502 | no | pass |

**no-surviving-mutants** offenders:
- `tests/golden/ops_test.zig:24 limit survives (Mutation section below)`
- `tests/golden/sample.zig:193 guard-swap survives (Mutation section below)`
- `tests/golden/sample.zig:194 guard-swap survives (Mutation section below)`

### Mutation: 49 of 52 mutants killed (lines changed since `7630a8d2654b`)

2 did not compile and count for nothing; 39 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `tests/golden/ops_test.zig:24` limit: `const op_file_bytes_max: u64 = 1_048_576;` → `const op_file_bytes_max: u64 = 1048577;`
- `tests/golden/sample.zig:193` guard-swap: `if (vector_elements == 0 or row_count == 0 or output_values == 0) return error.EmptyCase; ⏎ if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price` → `if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price ⏎ if (vector_elements == 0 or row_count == 0 or output_values == 0) return error.EmptyCase;`
- `tests/golden/sample.zig:194` guard-swap: `if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price ⏎ if (row_count > case_row_count_max) return error.TooManyRows;` → `if (row_count > case_row_count_max) return error.TooManyRows; ⏎ if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price`
