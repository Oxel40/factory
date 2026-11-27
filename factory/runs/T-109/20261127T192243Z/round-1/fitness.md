### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1298701298701297 | >= 2 | 2.035830618892508 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 537 | no_decrease - | 524 | yes | pass |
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
| citations-bad | citations_bad | 9 | track - | 9 | no | pass |
| citations-never-grow | citations_bad | 9 | no_increase - | 9 | yes | pass |
| fuzz-coverage | fuzz_edges | 842 | track - | 822 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 0 | track - | 0 | no | pass |
| mutants-planted | mutants_planted | 19 | track - | 3 | no | pass |
| size | loc | 28918 | track - | 28531 | no | pass |

### Citations that point at no code (advisory)

Each cites a line that is blank or past the end of every file it can name. Open the file, and cite the lines that hold what the sentence says.

```
src/ops/delta_net.zig:43	ggml/src/ggml-cpu/ops.cpp:1479-1488	line 1479 is blank
src/ops/hyper.zig:15	qwen4exp.cpp:284	line 284 is blank
src/ops/ple_rows.zig:39	src/models/qwen4exp.cpp:94	line 94 is blank
src/ops/rope.zig:119	ops.cpp:6063-6080	line 6080 is blank
tests/golden/gdn_step_test.zig:173	ggml/src/ggml-cpu/ops.cpp:1479-1488	line 1479 is blank
tests/golden/gen/dense_attn.c:334	ggml/src/ggml-cpu/ops.cpp:5645-5683	line 5645 is blank
tests/golden/gen/dense_attn.c:549	ggml/src/ggml-cpu/ops.cpp:5645-5657	line 5645 is blank
tests/golden/gen/gdn_step.c:100	src/models/qwen4exp.cpp:912-913	line 912 is blank
tests/golden/ops/README.md:428	ggml/src/ggml-cpu/ops.cpp:5645-5657	line 5645 is blank
```
### Mutation: 18 of 19 mutants killed (lines changed since `a62479bdb85a`)

0 did not compile and count for nothing; 23 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/weights.zig:701` boundary: `if (sum > least) least = sum;` → `if (sum >= least) least = sum;`: ple_rows_min seeds least to maxInt(u64), and validate has bounded every offset and every size the loop sums: check_ple_head_ranges refuses offset + size above ple_head_range_max, maxInt(i32) = 2147483647, so no sum equals that seed and the first head always takes the arm. In every later iteration a sum equal to least assigns least the value it already holds, and a head_count of 0 returns from ple_rows_min before the loop runs, so no input can tell the two apart.
