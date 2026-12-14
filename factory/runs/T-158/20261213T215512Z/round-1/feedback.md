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
| line-length | line_length_max | 103 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 2.007017543859649 | >= 2 | 2.007029876977153 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 783 | no_decrease - | 780 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 21 | track - | 21 | no | pass |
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
| symbols-never-grow | symbols_bad | 17 | <= 0 | 0 | yes | **FAIL** |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 25 | track - | 11 | no | pass |
| fuzz-coverage | fuzz_edges | 840 | track - | 845 | no | pass |
| mutation-score | mutation_score | 0.954 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 4 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 1 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 8 | track - | 15 | no | pass |
| mutants-planted | mutants_planted | 88 | track - | 84 | no | pass |
| mutants-generated | mutants_generated | 96 | track - | 100 | no | pass |
| size | loc | 43111 | track - | 42968 | no | pass |

**line-length** offenders:
- `src/ops/hyper.zig:277 is 103 columns`

**no-surviving-mutants** offenders:
- `src/ops/exp.zig:171 boundary survives (Mutation section below)`
- `src/ops/exp.zig:176 boundary survives (Mutation section below)`
- `src/ops/exp.zig:179 boundary survives (Mutation section below)`
- `src/ops/router.zig:63 call-swap survives (Mutation section below)`

### Cited names that exist nowhere

Each names, in a comment, a symbol no code of this project or of Strata holds. Grep the reference for the real name, or drop the name.

```
src/cli/forward.zig:522	build_inp_ple
src/cli/forward.zig:821	build_delta_net
src/model/attention.zig:87	n_embd_head_k
src/model/attention.zig:300	Qcur_full
src/model/config_rules.zig:41	rope_sections
src/model/config_rules.zig:80	is_recr_impl
src/model/config_rules.zig:138	n_layer_all
src/model/delta_net.zig:336	build_norm_gated
src/model/ffn.zig:3	build_layer_ffn
src/model/ffn.zig:10	weight_before_ffn
src/model/ffn.zig:237	build_layer_ffn
src/model/ple.zig:1	build_inp_ple
src/model/ple.zig:244	build_inp_ple
src/model/ple_test.zig:108	build_inp_ple
src/model/weights.zig:699	load_arch_tensors
src/ops/norm_gated.zig:16	LLM_NORM_RMS
tests/golden/ple_rows_test.zig:3	build_inp_ple
```
### Mutation: 83 of 88 mutants killed (lines changed since `e16780be8209`)

8 did not compile and count for nothing; 1025 s.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/ops/exp.zig:171` boundary: `const wide: bool = magnitude > vec_wide_limit;` → `const wide: bool = magnitude >= vec_wide_limit;`
- `src/ops/exp.zig:176` boundary: `const sign: u32 = if (n <= 0.0) vec_sign_bits else 0; // a negative n takes the reciprocal` → `const sign: u32 = if (n < 0.0) vec_sign_bits else 0; // a negative n takes the reciprocal`
- `src/ops/exp.zig:179` boundary: `if (magnitude > vec_huge_limit) return s1 * s1; // the whole overflow, and the whole underflow` → `if (magnitude >= vec_huge_limit) return s1 * s1; // the whole overflow, and the whole underflow`
- `src/ops/router.zig:63` call-swap: `const value = expf(logits[index] - top);` → `const value = @exp(logits[index] - top);`

Claimed equivalent (the evaluator judges each reason):

- `src/ops/exp.zig:162` statement-delete: `@setFloatMode(.strict);` → ``: No input reaches a different bit: measured on this source, `expf` compiled with the line and without it is 30 instructions long either way in the Debug build the mutant runs in, its `objdump -d` listing differs only in the module prefix printed on its own symbol names, and it holds no fused-multiply-add instruction in either version. A probe that imports both versions side by side compares them value by value and prints `mismatches 0`: over every f32 with a biased exponent of 110 to 136 in both signs, every subnormal and the clamp and overflow edges, 469,762,065 inputs in ReleaseSafe and in ReleaseFast; over the same sweep narrowed to exponents 120 to 130, 201,326,609 inputs in Debug; and over exponents 1 to 109 and 137 to 254 sampled at a stride of 251, 15,173,134 inputs.
