### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0418410041841004 | >= 2 | 2.0084745762711864 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 408 | no_decrease - | 399 | yes | pass |
| explicit-int-sizes | usize_count | 135 | no_increase - | 123 | no | warn |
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
| fuzz-coverage | fuzz_edges | 842 | track - | 844 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| size | loc | 21978 | track - | 21241 | no | pass |

### Mutation: 46 of 47 mutants killed (lines changed since `fc86e675f77f`)

8 did not compile and count for nothing; 144 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/attention.zig:90` guard-swap: `if (keys == 0) return error.NoCachedKeys; // with no key the sum below is 0 and its assert fires ⏎ if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key` → `if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key ⏎ if (keys == 0) return error.NoCachedKeys; // with no key the sum below is 0 and its assert fires`: No input can reach both guards, so the two orders answer alike. With `keys == 0` the other guard compares `@as(u64, scores.len)` with 0 and is false for every length `scores` can have, so the swapped order still reaches `NoCachedKeys`; with `keys != 0` this guard is false in either order. Nothing between the two lines writes, prints or allocates, so no observable state differs. Measured on this tree: with the two lines exchanged by hand, `zig build test` exits 0.
