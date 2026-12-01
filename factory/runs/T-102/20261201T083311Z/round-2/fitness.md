### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0209302325581397 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 648 | no_decrease - | 646 | yes | pass |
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
| comment-ratio | comment_ratio | 0.305 | <= 0.315 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 12 | track - | 10 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 871 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 4 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 21 | track - | 84 | no | pass |
| size | loc | 33243 | track - | 32611 | no | pass |

### Mutation: 19 of 21 mutants killed (lines changed since `2215bc075fa7`)

4 did not compile and count for nothing; 31 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:230` statement-delete: `errdefer gpa.free(memory); // the carve is the last step, and nothing owns the run before it` → ``: `mixer_run` allocates `shape.total_elements` values on the line above, and hands that run and the same `Shape` to `Buffers.from_slice`, whose only refusals are `NoMemory` when `memory.len == 0` and `BufferLengthMismatch` when `memory.len` is other than the sum of `parts_of(s)` it asserts equals `s.total_elements`. `shape` sets that field to the sum of the same `parts_of(&s)` walk and asserts the sum exceeds `row_elements`, which `@max(@max(embd, value_dim), conv_taps)` puts at or above `conv_taps`, itself asserted at 1 or more. So the run `mixer_run` allocates is never of no elements and never of a length the carve refuses: the `errdefer` has no input that runs it, and no test can tell the deleted free from the written one. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed.
- `src/cli/forward.zig:328` statement-delete: `errdefer gpa.free(block.memory); // and the two mixes' scratch, which holds no list` → ``: `walk_runs` takes the block's run from `block_run_new` on the line above, and that function owns the same run up to this line: it allocates `shape.total_elements` values and carries its own `errdefer gpa.free(memory)` over the `Buffers.from_slice` carve that follows. Below this `errdefer` the body of `walk_runs` holds four `assert` calls -- `mixer.shape.embd == row`, `ffn.shape.embd == row`, `block.shape.hc_dim == row * streams`, `ffn.routes.len == blocks * ffn.shape.used` -- and then `return .{...}`; an `assert` panics instead of returning an error, and no fallible call sits between this line and the return. An `errdefer` runs only when control leaves the block at a point below it, so no input and no allocation-failure sequence reaches this free, and no test can tell the deleted free from the written one. Measured on this tree: `fitness/mutate.sh` planted the deletion at that line and `zig build test` on the copy passed.
