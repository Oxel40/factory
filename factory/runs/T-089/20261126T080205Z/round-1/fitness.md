### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.04296875 | >= 2 | 2.055776892430279 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 459 | no_decrease - | 448 | yes | pass |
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
| fuzz-coverage | fuzz_edges | 843 | track - | 845 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 3 | track - | 0 | no | pass |
| size | loc | 24439 | track - | 23868 | no | pass |

### Mutation: 61 of 64 mutants killed (lines changed since `eab755d10624`)

8 did not compile and count for nothing; 296 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/ple_rows.zig:141` boundary: `if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in` → `if (offset >= row_index_max) return error.HeadRangeInvalid; // the table it lands in`: The only input the two comparisons disagree on is an `offset` of exactly row_index_max = 2_147_483_647, and the original refuses that too, before any row is written: a head whose modulus is 0 returns the same `HeadRangeInvalid` two lines above, and any other modulus is at least 1, so `offset + vocab` is at least 2_147_483_648 and the sum guard one line below returns `HeadRangeInvalid`. Nothing observable sits in between - no write to `out`, no assert, no allocation - and the error reaches the caller unchanged, so no input can tell the two comparisons apart.
- `src/ops/ple_rows.zig:140` guard-swap: `if (vocab == 0) return error.HeadRangeInvalid; // a head with no rows of its own ⏎ if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in` → `if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in ⏎ if (vocab == 0) return error.HeadRangeInvalid; // a head with no rows of its own`: Both guards answer the same error, `HeadRangeInvalid`, and nothing observable sits between them: no write to `out`, no assert, no allocation, no print, and the error leaves `token_rows` unchanged through its `try`. So an input that trips one of them, or one that trips both (`vocab == 0` with an offset past row_index_max), answers identically in either order, and the guards after them read the same two values in both.
- `src/ops/ple_rows.zig:141` guard-swap: `if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in ⏎ if (vocab > row_index_max) return error.HeadRangeInvalid; // and its width` → `if (vocab > row_index_max) return error.HeadRangeInvalid; // and its width ⏎ if (offset > row_index_max) return error.HeadRangeInvalid; // the table it lands in`: Both guards answer the same error, `HeadRangeInvalid`, and nothing observable sits between them: no write to `out`, no assert, no allocation, no print. An input that trips only one of them answers `HeadRangeInvalid` in either order, an input that trips both (an offset and a modulus each past row_index_max) does the same, and the sum guard after them reads the same two unmodified values in both orders, so no input can tell the two orders apart.
