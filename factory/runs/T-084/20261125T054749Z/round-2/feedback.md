VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 110 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 2.0084745762711864 | >= 2 | 2.0223214285714284 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 6 | <= 0 | 0 | yes | **FAIL** |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 398 | no_decrease - | 387 | yes | pass |
| explicit-int-sizes | usize_count | 119 | no_increase - | 44 | no | warn |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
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
| fuzz-coverage | fuzz_edges | 843 | track - | 821 | no | pass |
| mutation-score | mutation_score | 0.889 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| size | loc | 21158 | track - | 20429 | no | pass |

**line-length** offenders:
- `tests/golden/dense_attn_test.zig:519 is 110 columns`

**no-vacuous-asserts** offenders:
- `tests/golden/dense_attn_test.zig:124 assert can never fire (own_definition)`
- `tests/golden/dense_attn_test.zig:137 assert can never fire (own_definition)`
- `tests/golden/dense_attn_test.zig:138 assert can never fire (own_definition)`
- `tests/golden/dense_attn_test.zig:140 assert can never fire (own_definition)`
- `tests/golden/dense_attn_test.zig:158 assert can never fire (own_definition)`
- `tests/golden/dense_attn_test.zig:159 assert can never fire (own_definition)`

**no-surviving-mutants** offenders:
- `tests/golden/dense_attn_test.zig:96 limit survives (Mutation section below)`

**zig fmt --check** wants to reformat:
```
tests/golden/dense_attn_test.zig

```
### Mutation: 8 of 9 mutants killed (lines changed since `3aa3e3e0c33a`)

8 did not compile and count for nothing; 8 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `tests/golden/dense_attn_test.zig:96` limit: `const wrong_mapping_ulp_min: u32 = 20_000;` → `const wrong_mapping_ulp_min: u32 = 20001;`
