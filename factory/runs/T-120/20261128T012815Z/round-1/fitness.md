### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 69 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.133116883116883 | yes | pass |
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
| line-citations-never-grow | line_citations | 347 | no_increase - | 347 | yes | pass |
| comment-ratio | comment_ratio | 0.372 | <= 0.38 | 0.373 | yes | pass |
| fuzz-coverage | fuzz_edges | 819 | track - | 846 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 2 | track - | 0 | no | pass |
| mutants-planted | mutants_planted | 19 | track - | 5 | no | pass |
| size | loc | 29084 | track - | 29014 | no | pass |

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/inspect.zig:134	dual_hidden_size
src/model/testing.zig:248	ple_n_head
```
### Mutation: 17 of 19 mutants killed (lines changed since `88a674423b95`)

2 did not compile and count for nothing; 19 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/weights_test.zig:164` limit: `const fix_eval_branch_quota = 100_000;` → `const fix_eval_branch_quota = 100001;`: The value is a `@setEvalBranchQuota` directive read at compile time by the three fixture helpers that walk the 63-row table, and no runtime path reads it. Measured on this tree: at a quota of 1000 the build fails with 4 sites of `error: evaluation exceeded 1000 backwards branches` inside those three helpers, and at 10000 it compiles, so both claimed numbers sit above what the walks take and neither gates anything a test can observe; fitness/mutate.sh plants 100001, runs `zig build test` on a copy of this tree, and reports no failure.
- `src/model/weights_test.zig:236` limit: `const fix_data_bytes: u64 = 16_384;` → `const fix_data_bytes: u64 = 16385;`: The value sizes the `data` array every fixture test declares and hands to `builder.finish`, and its only comparison is `fix_file`'s precondition `assert(cursor <= fix_data_bytes)`, which the row walk passes with room: measured on this tree the 63-row walk ends at cursor 12544, 3840 bytes inside the original 16384. The other fixture array is sized from the same constant (`fix_buffer_bytes: u64 = 24 + 8192 + fix_data_bytes`), so it grows too, and `finish` copies the whole data region into it and returns `buffer[0..position]`: measured with the mutant planted, the fixture's parsed file grows from 21440 to 21441 bytes and its data capacity from 16384 to 16385 while `data_start` stays 5056 and all 63 tensor records keep the same offset and the same four dimensions, so every tensor view keeps its pointer and length, `check_data` bounds each run by the same (larger) capacity, and the one extra byte lies past the last run, in no view.
