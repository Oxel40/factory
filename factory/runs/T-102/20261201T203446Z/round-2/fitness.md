### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0022371364653244 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 667 | no_decrease - | 646 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 13 | no | pass |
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
| comment-ratio | comment_ratio | 0.302 | <= 0.315 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 52 | track - | 10 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 871 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 19 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 70 | track - | 84 | no | pass |
| size | loc | 34147 | track - | 32611 | no | pass |

### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd037`)

19 did not compile and count for nothing; 122 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:326` statement-delete: `errdefer gpa.free(expected);` → ``: `layer_run` allocates `memory`, then `ids`, then `expected`, and the only fallible call after the third allocation is `model_layer.Buffers.from_slice(memory, &shape)`, whose whole error set is `NoMemory`, returned when `memory.len == 0`, and `BufferLengthMismatch`, returned when `memory.len` is other than the sum of the same `parts_of(s)` walk. `shape` is `model_layer.shape(derived)`, which asserts that sum exceeds `row_elements`, itself `@max(hc_dim, hc_lr)` over a `hc_dim` asserted equal to `embd * streams` with `streams` at least 1, so the run allocated one line above is never of no elements; and `from_slice` asserts that sum equals `s.total_elements` before it compares the two lengths, so it equals `memory.len` as well. No input therefore reaches that `errdefer`: the `gpa.alloc` of `expected` itself fails before it is registered, and the `errdefer gpa.free(ids)` above owns that path. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed, with the file's whole-command `checkAllAllocationFailures` test failing each allocation of the walk in turn.
- `src/cli/forward.zig:406` statement-delete: `errdefer layer.deinit(gpa); // and the layer's run with its two id lists` → ``: `walk_runs` registers this `errdefer` one line after the last `try` in its body: the four statements left before `return` each read a field of `mixer`, `ffn`, `layer` or `residuals` inside an `assert`, and the return is a struct literal of those same four values. There is no `try`, no call that can fail and no allocation after the `errdefer`, so no error path runs it and the layer's three allocations are freed by the caller's `Layer_run.deinit` or by the `errdefer` of the `try` that failed. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed, with the file's whole-command `checkAllAllocationFailures` test failing each allocation of the walk in turn.
