### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.03680981595092 | >= 2 | 2.0923566878980893 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 549 | no_decrease - | 538 | yes | pass |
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
| comment-ratio | comment_ratio | 0.311 | <= 0.32 | 0.313 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| fuzz-coverage | fuzz_edges | 842 | track - | 823 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 10 | track - | 0 | no | pass |
| mutants-planted | mutants_planted | 25 | track - | 0 | no | pass |
| size | loc | 27458 | track - | 26878 | no | pass |

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/inspect.zig:142	dual_hidden_size
```
### Mutation: 24 of 25 mutants killed (lines changed since `c34608067da6`)

10 did not compile and count for nothing; 31 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/cli/inspect.zig:719` limit: `const dump_buffer_bytes: u64 = 8192;` → `const dump_buffer_bytes: u64 = 8193;`: The constant is slack, never a bound: read the file for every use of its name and they are the two stack arrays a dump fixture is built into (`var shard_buffer: [dump_buffer_bytes]u8 = undefined`) and `ensureTotalCapacity` hints on the tests' `std.ArrayList(u8)`, which is a reservation an unmanaged ArrayList grows past rather than a limit. No comparison in the file mentions the name. The fixture those arrays hold is 960 bytes, now pinned by `expectEqual(@as(u64, 960), @as(u64, bytes.len))` in `build_dump_fixture`, so it sits 7232 bytes inside the original limit and one byte more holds the same 26 entries and the same padding, prints the same bytes, and answers the same errors.
