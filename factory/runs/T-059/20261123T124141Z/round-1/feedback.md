VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0573248407643314 | >= 2 | 2.064516129032258 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 291 | no_decrease - | 279 | yes | pass |
| explicit-int-sizes | usize_count | 1 | no_increase - | 0 | no | warn |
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
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 638 | track - | 635 | no | pass |
| mutation-score | mutation_score | 0.885 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 7 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| size | loc | 15094 | track - | 14509 | no | pass |

**no-surviving-mutants** offenders:
- `tests/golden/sample.zig:325 endian survives (Mutation section below)`
- `tests/golden/sample.zig:338 boundary survives (Mutation section below)`
- `tests/golden/sample.zig:336 guard-swap survives (Mutation section below)`
- `tests/golden/sample.zig:337 guard-swap survives (Mutation section below)`
- `tests/golden/sample.zig:338 guard-swap survives (Mutation section below)`
- `tests/golden/sample.zig:381 guard-delete survives (Mutation section below)`
- `tests/golden/sample.zig:283 limit survives (Mutation section below)`

**zig fmt --check** wants to reformat:
```
tests/golden/mrope_test.zig

```
### Mutation: 54 of 61 mutants killed (lines changed since `366428d7af71`)

5 did not compile and count for nothing; 60 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `tests/golden/sample.zig:325` endian: `const op_id = std.mem.readInt(u32, bytes[0..4], .little);` → `const op_id = std.mem.readInt(u32, bytes[0..4], .big);`
- `tests/golden/sample.zig:338` boundary: `if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;` → `if (aux_count >= op_aux_count_max) return error.TooManyOpAuxValues;`
- `tests/golden/sample.zig:336` guard-swap: `if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase; ⏎ if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price` → `if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price ⏎ if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;`
- `tests/golden/sample.zig:337` guard-swap: `if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price ⏎ if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;` → `if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues; ⏎ if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price`
- `tests/golden/sample.zig:338` guard-swap: `if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues; ⏎ if (output_count > op_output_count_max) return error.TooManyOpOutputValues;` → `if (output_count > op_output_count_max) return error.TooManyOpOutputValues; ⏎ if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;`
- `tests/golden/sample.zig:381` guard-delete: `if (all.len == 0) return error.TruncatedOpCase; // an empty file holds no case` → `if (all.len == 0) {} // an empty file holds no case`
- `tests/golden/sample.zig:283` limit: `pub const op_aux_count_max: u32 = 128;` → `pub const op_aux_count_max: u32 = 129;`
