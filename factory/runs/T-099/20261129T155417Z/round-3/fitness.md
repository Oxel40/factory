### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0056338028169014 | >= 2 | 2.02416918429003 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 610 | no_decrease - | 568 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 6 | track - | 3 | no | pass |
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
| symbols-never-grow | symbols_bad | 0 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.307 | <= 0.315 | 0.310 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 13 | track - | 56 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 821 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 17 | track - | 0 | no | pass |
| mutants-planted | mutants_planted | 102 | track - | 52 | no | pass |
| size | loc | 29665 | track - | 27912 | no | pass |

### Mutation: 100 of 102 mutants killed (lines changed since `b85425499597`)

17 did not compile and count for nothing; 342 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/reference.zig:185` boundary: `if (line.len <= digest_hex_bytes + digest_name_separator_bytes) {` → `if (line.len < digest_hex_bytes + digest_name_separator_bytes) {`: The two comparisons disagree for one row length only, 66 = digest_hex_bytes + digest_name_separator_bytes. A row of that length is a digest and two spaces with no name after them, so under the planted `<` the walk falls through to the guards below, where `recorded` is `line[66..]`, which is empty, so `stripped.len == 0` answers the same `refuse(name, error.BadChecksumList)`: the same tag, the same name, nothing observable between the two refusals, and the postcondition assert after them is never reached. Every other row length takes the same branch in both forms, and the guard is reached the same way from `open`'s walk and from `read_bytes`. Measured on this tree: a probe fed 86 digest lists (row lengths 0, 1, 63, 64, 65, 66, 67, 68 and 90, each with a valid and an invalid digest and with 0 to 3 separator spaces) and printed the error each `open` answered; with `<` planted the printed answers diff empty against the written `<=`.
- `src/ops/compare.zig:42` boundary: `if (magnitude > worst) worst = magnitude;` → `if (magnitude >= worst) worst = magnitude;`: `worst` starts at 0 and `magnitude` is the only value ever assigned to it, so at the one input the two comparisons treat differently, `magnitude == worst`, the guarded statement assigns `worst` the value it already holds. A bit difference would need a magnitude equal in value but not in bits: `magnitude` is `@abs` of a difference of two values the `isFinite` guard above has already bounded, so it is never a NaN and never negative, and `@abs(-0.0)` is the `+0.0` `worst` starts at. Measured on this tree: one probe ran both scans side by side over 200,144 four-element arrays of finite f32 (both signs of zero, subnormals, the largest finite value, and an xorshift walk over bit patterns) and printed nothing, so no array leaves the two `worst` with different bits; with `>=` planted in a copy, the `max_abs` the function reports over the same 200,144 arrays hashes to 7b534644315f88b1, the same value as with `>`.
