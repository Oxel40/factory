VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 1.997175141242938 | >= 2 | 2.02416918429003 | yes | **FAIL** |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 609 | no_decrease - | 568 | yes | pass |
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
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.307 | <= 0.315 | 0.310 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 7 | track - | 56 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 821 | no | pass |
| mutation-score | mutation_score | 0.961 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 4 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 15 | track - | 0 | no | pass |
| mutants-planted | mutants_planted | 102 | track - | 52 | no | pass |
| size | loc | 29542 | track - | 27912 | no | pass |

**assertion-density** offenders:
- `src/cli/dequantize.zig:36 print_row() has 1 assertions`
- `src/cli/dequantize.zig:53 write_row() has 0 assertions`
- `src/cli/dequantize.zig:107 write_row_with_allocator() has 0 assertions`
- `src/cli/forward.zig:228 capture() has 1 assertions`
- `src/cli/forward.zig:521 write_report_with_allocator() has 0 assertions`
- `src/cli/inspect.zig:175 print_config() has 1 assertions`
- `src/cli/inspect.zig:209 inspect() has 1 assertions`
- `src/cli/inspect.zig:230 write_report() has 0 assertions`
- `src/cli/inspect.zig:260 type_name() has 0 assertions`
- `src/cli/inspect.zig:293 print_entry() has 0 assertions`
- `src/cli/inspect.zig:345 print_element() has 0 assertions`
- `src/cli/inspect.zig:728 add_dump_entries() has 0 assertions`
- `src/cli/inspect.zig:770 build_dump_fixture() has 1 assertions`
- `src/cli/inspect.zig:784 append_fixture_dump() has 0 assertions`
- `src/cli/inspect.zig:798 dump_line() has 1 assertions`

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:122 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:126 statement-delete survives (Mutation section below)`
- `src/model/reference.zig:185 boundary survives (Mutation section below)`
- `src/ops/compare.zig:42 boundary survives (Mutation section below)`

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/inspect.zig:142	dual_hidden_size
```
### Mutation: 98 of 102 mutants killed (lines changed since `b85425499597`)

15 did not compile and count for nothing; 344 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:122` statement-delete: `defer reference.deinit(gpa); // the digest list is the one allocation the reader holds` → `(line deleted)`
- `src/cli/forward.zig:126` statement-delete: `defer gguf_model.close(&files, io);` → `(line deleted)`
- `src/model/reference.zig:185` boundary: `if (line.len <= digest_hex_bytes + digest_name_separator_bytes) {` → `if (line.len < digest_hex_bytes + digest_name_separator_bytes) {`
- `src/ops/compare.zig:42` boundary: `if (magnitude > worst) worst = magnitude;` → `if (magnitude >= worst) worst = magnitude;`
