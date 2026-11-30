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
| assertion-density | assert_density | 2.0078125 | >= 2 | 2.0056338028169014 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 623 | no_decrease - | 610 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 9 | track - | 6 | no | pass |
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
| comment-ratio | comment_ratio | 0.305 | <= 0.315 | 0.307 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 4 | track - | 13 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 844 | no | pass |
| mutation-score | mutation_score | 0.703 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 27 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 28 | track - | 17 | no | pass |
| mutants-planted | mutants_planted | 91 | track - | 102 | no | pass |
| size | loc | 30973 | track - | 29665 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:311 boundary survives (Mutation section below)`
- `src/cli/forward.zig:935 limit survives (Mutation section below)`
- `src/cli/forward.zig:160 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:268 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:273 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:309 statement-delete survives (Mutation section below)`
- `src/model/delta_net.zig:91 boundary survives (Mutation section below)`
- `src/model/delta_net.zig:92 boundary survives (Mutation section below)`
- `src/model/delta_net.zig:236 call-swap survives (Mutation section below)`
- `src/model/delta_net.zig:466 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:466 operand survives (Mutation section below)`
- `src/model/delta_net.zig:467 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:467 operand survives (Mutation section below)`
- `src/model/delta_net.zig:468 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:468 operand survives (Mutation section below)`
- `src/model/delta_net.zig:469 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:469 operand survives (Mutation section below)`
- `src/model/delta_net.zig:470 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:470 operand survives (Mutation section below)`
- `src/model/delta_net.zig:471 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:471 operand survives (Mutation section below)`
- `src/model/delta_net.zig:472 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:472 operand survives (Mutation section below)`
- `src/model/delta_net.zig:473 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:473 operand survives (Mutation section below)`
- `src/model/delta_net.zig:474 arithmetic survives (Mutation section below)`
- `src/model/delta_net.zig:474 operand survives (Mutation section below)`

### Mutation: 64 of 91 mutants killed (lines changed since `c80206dc4e80`)

28 did not compile and count for nothing; 164 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:311` boundary: `while (block < blocks) : (block += 1) {` → `while (block <= blocks) : (block += 1) {`
- `src/cli/forward.zig:935` limit: `const read_limit: u64 = 256; // the widest file a capture below holds` → `const read_limit: u64 = 257; // the widest file a capture below holds`
- `src/cli/forward.zig:160` statement-delete: `errdefer gpa.free(memory); // the carve refuses, and the run was never handed to the caller` → `(line deleted)`
- `src/cli/forward.zig:268` statement-delete: `@memcpy(residual, given); // block 0 steps over the row the input line compares` → `(line deleted)`
- `src/cli/forward.zig:273` statement-delete: `defer gpa.free(run.memory);` → `(line deleted)`
- `src/cli/forward.zig:309` statement-delete: `errdefer diffs.deinit(gpa);` → `(line deleted)`
- `src/model/delta_net.zig:91` boundary: `if (value_dim > row_elements) row_elements = value_dim; // `ssm_out.weight` reads a whole v row` → `if (value_dim >= row_elements) row_elements = value_dim; // `ssm_out.weight` reads a whole v row`
- `src/model/delta_net.zig:92` boundary: `if (conv_taps > row_elements) row_elements = conv_taps; // one channel's row of taps` → `if (conv_taps >= row_elements) row_elements = conv_taps; // one channel's row of taps`
- `src/model/delta_net.zig:236` call-swap: `const denominator: f32 = 1.0 + ops_exp.expf(-x); // e^-x is never negative` → `const denominator: f32 = 1.0 + @exp(-x); // e^-x is never negative`
- `src/model/delta_net.zig:466` arithmetic: `qkv: *const [qkv_weights.len * 4]u8,` → `qkv: *const [qkv_weights.len / 4]u8,`
- `src/model/delta_net.zig:466` operand: `qkv: *const [qkv_weights.len * 4]u8,` → `qkv: *const [qkv_weights.len]u8,`
- `src/model/delta_net.zig:467` arithmetic: `gate: *const [gate_weights.len * 4]u8,` → `gate: *const [gate_weights.len / 4]u8,`
- `src/model/delta_net.zig:467` operand: `gate: *const [gate_weights.len * 4]u8,` → `gate: *const [gate_weights.len]u8,`
- `src/model/delta_net.zig:468` arithmetic: `conv: *const [conv_weights.len * 4]u8,` → `conv: *const [conv_weights.len / 4]u8,`
- `src/model/delta_net.zig:468` operand: `conv: *const [conv_weights.len * 4]u8,` → `conv: *const [conv_weights.len]u8,`
- `src/model/delta_net.zig:469` arithmetic: `dt_bias: *const [dt_bias_weights.len * 4]u8,` → `dt_bias: *const [dt_bias_weights.len / 4]u8,`
- `src/model/delta_net.zig:469` operand: `dt_bias: *const [dt_bias_weights.len * 4]u8,` → `dt_bias: *const [dt_bias_weights.len]u8,`
- `src/model/delta_net.zig:470` arithmetic: `alpha: *const [alpha_weights.len * 4]u8,` → `alpha: *const [alpha_weights.len / 4]u8,`
- `src/model/delta_net.zig:470` operand: `alpha: *const [alpha_weights.len * 4]u8,` → `alpha: *const [alpha_weights.len]u8,`
- `src/model/delta_net.zig:471` arithmetic: `beta: *const [beta_weights.len * 4]u8,` → `beta: *const [beta_weights.len / 4]u8,`
- `src/model/delta_net.zig:471` operand: `beta: *const [beta_weights.len * 4]u8,` → `beta: *const [beta_weights.len]u8,`
- `src/model/delta_net.zig:472` arithmetic: `a: *const [a_weights.len * 4]u8,` → `a: *const [a_weights.len / 4]u8,`
- `src/model/delta_net.zig:472` operand: `a: *const [a_weights.len * 4]u8,` → `a: *const [a_weights.len]u8,`
- `src/model/delta_net.zig:473` arithmetic: `norm: *const [norm_weights.len * 4]u8,` → `norm: *const [norm_weights.len / 4]u8,`
- `src/model/delta_net.zig:473` operand: `norm: *const [norm_weights.len * 4]u8,` → `norm: *const [norm_weights.len]u8,`
- `src/model/delta_net.zig:474` arithmetic: `out: *const [out_weights.len * 4]u8,` → `out: *const [out_weights.len / 4]u8,`
- `src/model/delta_net.zig:474` operand: `out: *const [out_weights.len * 4]u8,` → `out: *const [out_weights.len]u8,`
