### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | - | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02416918429003 | >= 2 | 2.0304878048780486 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 568 | no_decrease - | 559 | yes | pass |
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
| doc-lines-deleted | doc_lines_deleted | 20 | track - | - | no | pass |
| fuzz-coverage | fuzz_edges | 846 | track - | 844 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 3 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 3 | track - | 4 | no | pass |
| mutants-planted | mutants_planted | 41 | track - | 27 | no | pass |
| size | loc | 27881 | track - | 27640 | no | pass |

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/inspect.zig:142	dual_hidden_size
```
### Mutation: 38 of 41 mutants killed (lines changed since `7ff270ed61c8`)

3 did not compile and count for nothing; 219 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/exp.zig:68` statement-delete: `@setFloatMode(.strict);` → ``: No input reaches a different bit: measured on this source, `expf` compiled with the line and without it is 30 instructions long either way in the Debug build the mutant runs in, its `objdump -d` listing differs only in the module prefix printed on its own symbol names, and it holds no fused-multiply-add instruction in either version. A probe that imports both versions side by side compares them value by value and prints `mismatches 0`: over every f32 with a biased exponent of 110 to 136 in both signs, every subnormal and the clamp and overflow edges, 469,762,065 inputs in ReleaseSafe and in ReleaseFast; over the same sweep narrowed to exponents 120 to 130, 201,326,609 inputs in Debug; and over exponents 1 to 109 and 137 to 254 sampled at a stride of 251, 15,173,134 inputs.
- `src/ops/exp.zig:78` statement-delete: `@setFloatMode(.strict);` → ``: No input reaches a different bit: measured on this source, `expf` compiled with the line and without it is 30 instructions long either way in the Debug build the mutant runs in, its `objdump -d` listing differs only in the module prefix printed on its own symbol names, and it holds no fused-multiply-add instruction in either version. A probe that imports both versions side by side compares them value by value and prints `mismatches 0`: over every f32 with a biased exponent of 110 to 136 in both signs, every subnormal and the clamp and overflow edges, 469,762,065 inputs in ReleaseSafe and in ReleaseFast; over the same sweep narrowed to exponents 120 to 130, 201,326,609 inputs in Debug; and over exponents 1 to 109 and 137 to 254 sampled at a stride of 251, 15,173,134 inputs.
- `src/ops/exp.zig:102` statement-delete: `@setFloatMode(.strict);` → ``: No input reaches a different bit: measured on this source, `expf` compiled with the line and without it is 30 instructions long either way in the Debug build the mutant runs in, its `objdump -d` listing differs only in the module prefix printed on its own symbol names, and it holds no fused-multiply-add instruction in either version. A probe that imports both versions side by side compares them value by value and prints `mismatches 0`: over every f32 with a biased exponent of 110 to 136 in both signs, every subnormal and the clamp and overflow edges, 469,762,065 inputs in ReleaseSafe and in ReleaseFast; over the same sweep narrowed to exponents 120 to 130, 201,326,609 inputs in Debug; and over exponents 1 to 109 and 137 to 254 sampled at a stride of 251, 15,173,134 inputs.
