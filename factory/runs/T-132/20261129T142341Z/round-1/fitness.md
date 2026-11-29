### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02416918429003 | >= 2 | 2.02416918429003 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 568 | no_decrease - | 568 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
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
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.310 | <= 0.315 | 0.310 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 56 | track - | 20 | no | pass |
| fuzz-coverage | fuzz_edges | 821 | track - | 846 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 0 | track - | 3 | no | pass |
| mutants-planted | mutants_planted | 52 | track - | 41 | no | pass |
| size | loc | 27912 | track - | 27881 | no | pass |

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/inspect.zig:142	dual_hidden_size
```
### Mutation: 51 of 52 mutants killed (lines changed since `b8477c2c6cfb`)

0 did not compile and count for nothing; 104 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/config_rules.zig:129` boundary: `if (size == 0 or offset > ple_head_range_max or size > ple_head_range_max or` → `if (size == 0 or offset >= ple_head_range_max or size > ple_head_range_max or`: The two comparisons differ only at `offset == ple_head_range_max`, and that pair is refused either way: with `size == 0` the guard's first conjunct holds, and with `size >= 1` the sum `offset + size` is at least `ple_head_range_max + 1`, so its fourth conjunct holds. Both forms answer the one error `PleHeadRangeInvalid`, with nothing observable between the conjuncts, so no input can tell them apart.
