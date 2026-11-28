### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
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
| symbols-never-grow | symbols_bad | 2 | no_increase - | 2 | yes | pass |
| line-citations-never-grow | line_citations | 251 | no_increase - | 347 | yes | pass |
| comment-ratio | comment_ratio | 0.363 | <= 0.38 | 0.372 | yes | pass |
| fuzz-coverage | fuzz_edges | 842 | track - | 819 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 13 | track - | 2 | no | pass |
| mutants-planted | mutants_planted | 53 | track - | 19 | no | pass |
| size | loc | 28701 | track - | 29084 | no | pass |

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/inspect.zig:134	dual_hidden_size
src/model/testing.zig:248	ple_n_head
```
### Mutation: 52 of 53 mutants killed (lines changed since `9af7d5f766b6`)

13 did not compile and count for nothing; 277 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/delta_net_gates.zig:57` boundary: `if (x > softplus_linear_min) return x; // the guarded branch` → `if (x >= softplus_linear_min) return x; // the guarded branch`: The two comparisons pick different branches at one input only, x exactly equal to softplus_linear_min = 20.0, and there both branches hand back the same f32: measured on this tree, `@log(1.0 + @exp(20.0))` answers 20.0 with bits 41a00000, the bits `return x` returns, and the test 'the threshold at 20 and one below it both answer the value itself' already pins 0x41A0_0000 for that input through `decay_gate`. Every other x takes the same branch in both forms, so no input can tell the two comparisons apart.
