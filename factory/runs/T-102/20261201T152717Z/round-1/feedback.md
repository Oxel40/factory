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
| assertion-density | assert_density | 2.01131221719457 | >= 2 | 2.014423076923077 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 661 | no_decrease - | 646 | yes | pass |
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
| doc-lines-deleted | doc_lines_deleted | 40 | track - | 10 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 871 | no | pass |
| mutation-score | mutation_score | 0.839 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 10 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 18 | track - | 25 | no | pass |
| mutants-planted | mutants_planted | 62 | track - | 84 | no | pass |
| size | loc | 33757 | track - | 32611 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:451 boolean survives (Mutation section below)`
- `src/cli/forward.zig:504 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:504 operand survives (Mutation section below)`
- `src/cli/forward.zig:505 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:505 operand survives (Mutation section below)`
- `src/cli/forward.zig:321 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:403 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:509 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:297 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:298 statement-delete survives (Mutation section below)`

### Mutation: 52 of 62 mutants killed (lines changed since `e9eaa8da9e8e`)

18 did not compile and count for nothing; 96 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:451` boolean: `return false; // this capture records no routing for this block` → `return true; // this capture records no routing for this block`
- `src/cli/forward.zig:504` arithmetic: `const ids: []u32 = run.ids[block * used ..][0..used]; // this block's list, at its own offset` → `const ids: []u32 = run.ids[block / used ..][0..used]; // this block's list, at its own offset`
- `src/cli/forward.zig:504` operand: `const ids: []u32 = run.ids[block * used ..][0..used]; // this block's list, at its own offset` → `const ids: []u32 = run.ids[block ..][0..used]; // this block's list, at its own offset`
- `src/cli/forward.zig:505` arithmetic: `const expected: []u32 = run.expected[block * used ..][0..used];` → `const expected: []u32 = run.expected[block / used ..][0..used];`
- `src/cli/forward.zig:505` operand: `const expected: []u32 = run.expected[block * used ..][0..used];` → `const expected: []u32 = run.expected[block ..][0..used];`
- `src/cli/forward.zig:321` statement-delete: `errdefer gpa.free(expected);` → `(line deleted)`
- `src/cli/forward.zig:403` statement-delete: `errdefer layer.deinit(gpa); // and the layer's run with its two id lists` → `(line deleted)`
- `src/cli/forward.zig:509` statement-delete: `model_delta_net.zero_state(blocks.mixer);` → `(line deleted)`
- `src/model/layer.zig:297` statement-delete: `c.expert_feed_forward_length = 2;` → `(line deleted)`
- `src/model/layer.zig:298` statement-delete: `c.expert_shared_feed_forward_length = 1;` → `(line deleted)`
