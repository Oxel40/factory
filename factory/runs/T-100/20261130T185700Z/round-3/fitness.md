### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.014423076923077 | >= 2 | 2.002557544757033 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 646 | no_decrease - | 630 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 13 | track - | 9 | no | pass |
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
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.305 | <= 0.315 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 10 | track - | 4 | no | pass |
| fuzz-coverage | fuzz_edges | 843 | track - | 845 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 25 | track - | 30 | no | pass |
| mutants-planted | mutants_planted | 84 | track - | 72 | no | pass |
| size | loc | 32606 | track - | 31498 | no | pass |

### Mutation: 82 of 84 mutants killed (lines changed since `bcc380aac8ce`)

25 did not compile and count for nothing; 111 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:245` statement-delete: `errdefer gpa.free(routes);` → ``: `ffn_run` allocates `memory`, then `routes`, and the only fallible call after `routes` is `model_ffn.Buffers.from_slice(memory, &shape)`, whose whole error set is `NoMemory`, returned when `memory.len == 0`, and `BufferLengthMismatch`, returned when `memory.len` is other than the sum of the same `parts_of(s)` walk. `from_slice` asserts `total == s.total_elements` before it compares the two lengths, and `total` is the sum of the carve this same function then takes: `expert_count` twice, `used`, `expert_ff` three times, `embd` twice, `shared_ff` three times, `row_elements`, and two views of one element each, so it is at least 2 and never 0. The run `ffn_run` hands that carve is therefore never empty and never of a length the carve refuses: no allocation-failure sequence and no config reaches that `errdefer`, and no test can tell the deleted free from the written one. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed, with the file's whole-command `checkAllAllocationFailures` test failing each allocation of the walk in turn.
- `src/cli/forward.zig:314` statement-delete: `errdefer gpa.free(memory); // no view of the run is the caller's until this returns` → ``: `residual_run` prices `width` from `model_forward.residual_width` (which refuses before it returns, never after), then allocates `memory` once, and every statement after that `errdefer` is a struct literal of three slices of `memory` and two `assert`s on `width`: there is no `try`, no call and no allocation left in the function, so the error branch the `errdefer` guards has no input that reaches it. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed, with the whole-command `checkAllAllocationFailures` test failing each allocation of the walk in turn.
