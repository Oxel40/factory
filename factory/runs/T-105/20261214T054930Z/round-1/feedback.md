VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0170068027210886 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 799 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 28 | track - | 21 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | - | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | - | track - | 1 | no | pass |
| forward-check-layers | forward_layers | - | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | - | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | - | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | - | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | - | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | - | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 13 | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 820 | track - | 843 | no | pass |
| mutation-score | mutation_score | 0.714 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 24 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 18 | track - | 8 | no | pass |
| mutants-planted | mutants_planted | 84 | track - | 94 | no | pass |
| mutants-generated | mutants_generated | 118 | track - | 102 | no | pass |
| size | loc | 44105 | track - | 43130 | no | pass |

**no-surviving-mutants** offenders:
- `src/cli/forward.zig:560 negate survives (Mutation section below)`
- `src/cli/forward.zig:577 boundary survives (Mutation section below)`
- `src/cli/forward.zig:580 negate survives (Mutation section below)`
- `src/cli/forward.zig:581 arithmetic survives (Mutation section below)`
- `src/cli/forward.zig:581 operand survives (Mutation section below)`
- `src/cli/forward.zig:597 boundary survives (Mutation section below)`
- `src/cli/forward.zig:39 limit survives (Mutation section below)`
- `src/cli/forward.zig:42 limit survives (Mutation section below)`
- `src/cli/forward.zig:259 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:288 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:297 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:298 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:582 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:547 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:559 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:561 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:567 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:595 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:606 statement-delete survives (Mutation section below)`
- `src/cli/report.zig:211 negate survives (Mutation section below)`
- `src/cli/report.zig:223 statement-delete survives (Mutation section below)`
- `src/cli/report.zig:235 statement-delete survives (Mutation section below)`
- `src/model/output_head.zig:232 statement-delete survives (Mutation section below)`
- `src/ops/compare.zig:72 call-swap survives (Mutation section below)`

### Mutation: 60 of 84 mutants killed (lines changed since `f1ad18561233`)

18 did not compile and count for nothing; 1208 s. 21 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 1, `src/model/output_head.zig` 20): only a hand plant tests them. Only the first 102 of 118 ran. Run the same command with `MUTANTS_OFFSET=102` for the rest.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/cli/forward.zig:560` negate: `if (derived.ple_dim != 0) runs.ple = try ple_run(gpa, &config, &derived);` → `if (derived.ple_dim == 0) runs.ple = try ple_run(gpa, &config, &derived);`
- `src/cli/forward.zig:577` boundary: `while (block < blocks) : (block += 1) {` → `while (block <= blocks) : (block += 1) {`
- `src/cli/forward.zig:580` negate: `const block_ple: ?*model_ple.Run = if (layer.ple != null) ple_stage else null;` → `const block_ple: ?*model_ple.Run = if (layer.ple == null) ple_stage else null;`
- `src/cli/forward.zig:581` arithmetic: `const ids: []u32 = runs.layer.ids[block * used ..][0..used]; // this block's own window` → `const ids: []u32 = runs.layer.ids[block / used ..][0..used]; // this block's own window`
- `src/cli/forward.zig:581` operand: `const ids: []u32 = runs.layer.ids[block * used ..][0..used]; // this block's own window` → `const ids: []u32 = runs.layer.ids[block ..][0..used]; // this block's own window`
- `src/cli/forward.zig:597` boundary: `while (rank < runs.head.ranks) : (rank += 1) {` → `while (rank <= runs.head.ranks) : (rank += 1) {`
- `src/cli/forward.zig:39` limit: `pub const reference_token: u64 = 760;` → `pub const reference_token: u64 = 761;`
- `src/cli/forward.zig:42` limit: `pub const top_count: u64 = 10;` → `pub const top_count: u64 = 11;`
- `src/cli/forward.zig:259` statement-delete: `errdefer gpa.free(scratch);` → `(line deleted)`
- `src/cli/forward.zig:288` statement-delete: `try model_output_head.mix( ⏎ &run.buffers, ⏎ &run.shape, ⏎ bound.hc_head_norm, ⏎ bound.hc_head_down, ⏎ bound.hc_head_up, ⏎ wide, ⏎ run.epsilon, ⏎ );` → `(line deleted)`
- `src/cli/forward.zig:297` statement-delete: `try model_output_head.project(run.logits, bound.output, run.buffers.mixed, run.scratch);` → `(line deleted)`
- `src/cli/forward.zig:298` statement-delete: `model_output_head.top_tokens(run.logits, run.ranks, run.ids, run.values);` → `(line deleted)`
- `src/cli/forward.zig:582` statement-delete: `model_delta_net.zero_state(&runs.mixer.buffers); // the capture is one token at position 0` → `(line deleted)`
- `src/cli/forward.zig:547` statement-delete: `defer gguf_model.close(&files, io);` → `(line deleted)`
- `src/cli/forward.zig:559` statement-delete: `defer runs.deinit(gpa); // the PLE stage's run joins this list just below, and leaves with it` → `(line deleted)`
- `src/cli/forward.zig:561` statement-delete: `try model_forward.init_wide_residual( ⏎ bound.token_embd, ⏎ reference_token, ⏎ streams, ⏎ runs.residuals.given, ⏎ );` → `(line deleted)`
- `src/cli/forward.zig:567` statement-delete: `@memcpy(runs.residuals.residual, runs.residuals.given); // block 0 reads the input line's row` → `(line deleted)`
- `src/cli/forward.zig:595` statement-delete: `try head_pass(&bound, &runs.head, runs.residuals.residual);` → `(line deleted)`
- `src/cli/forward.zig:606` statement-delete: `try out.flush(); // the rows are the command's whole answer, so they leave before the exit does` → `(line deleted)`
- `src/cli/report.zig:211` negate: `const agrees: bool = numbers.top1 == numbers.expected_top1; // M3's done-criterion` → `const agrees: bool = numbers.top1 != numbers.expected_top1; // M3's done-criterion`
- `src/cli/report.zig:223` statement-delete: `try out.writeAll("\n");` → `(line deleted)`
- `src/cli/report.zig:235` statement-delete: `try out.writeAll(if (agrees) "match\n" else "differ\n");` → `(line deleted)`
- `src/model/output_head.zig:232` statement-delete: `previous = logits[id];` → `(line deleted)`
- `src/ops/compare.zig:72` call-swap: `given_max = @max(given_max, value);` → `given_max = @min(given_max, value);`
