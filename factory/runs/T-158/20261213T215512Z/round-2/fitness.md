### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.007017543859649 | >= 2 | 2.007029876977153 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 784 | no_decrease - | 780 | yes | pass |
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
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 42 | track - | 11 | no | pass |
| fuzz-coverage | fuzz_edges | 843 | track - | 845 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 3 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 8 | track - | 15 | no | pass |
| mutants-planted | mutants_planted | 94 | track - | 84 | no | pass |
| mutants-generated | mutants_generated | 102 | track - | 100 | no | pass |
| size | loc | 43130 | track - | 42968 | no | pass |

### Mutation: 91 of 94 mutants killed (lines changed since `e16780be8209`)

8 did not compile and count for nothing; 908 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/exp.zig:176` boundary: `const sign: u32 = if (n <= 0.0) vec_sign_bits else 0; // at or below zero n, the reciprocal` → `const sign: u32 = if (n < 0.0) vec_sign_bits else 0; // at or below zero n, the reciprocal`: The two spellings answer differently for one value of `n` only, `n` exactly 0.0, and no input reaches this line with it: the `if (!wide) return series / k + k;` above returns first, and `wide` is `magnitude > vec_wide_limit` with `vec_wide_limit` 126, so a line that got past it has |n| of at least 127. Every input therefore takes the same branch here in both forms, and the bits it returns are the same. Measured, not argued from the shape: the SSE2 reference of ggml-cpu/vec.h was ported a second time with `n < 0.0` and compared with the written function over all 2^32 f32 bit patterns; the comparison printed `sign_lt: differing 0`.
- `src/ops/exp.zig:179` boundary: `if (magnitude > vec_huge_limit) return s1 * s1; // the scale squared is inf, or 0 for n below 0` → `if (magnitude >= vec_huge_limit) return s1 * s1; // the scale squared is inf, or 0 for n below 0`: The two spellings answer differently for one magnitude of `n` only, exactly 192, and there both give the same bits: `s1 * s1` is 2^252 for a positive `n` and 2^-252 for a negative one, which read as f32 are +inf and +0, and the fall-through path below answers the same -- at `x` = 0x4305_5555 and 0xC305_5555, where `n` is +192 and -192, both spellings print 7f800000 and 00000000. Measured over everything else as well: the SSE2 reference of ggml-cpu/vec.h was ported a second time with `>=` and compared with the written function over all 2^32 f32 bit patterns; the comparison printed `huge_ge: differing 0`, and the same port with the limit constant moved to 188, 190, 191, 193, 194 and 200 printed `differing 0` for each of them.
- `src/ops/exp.zig:162` statement-delete: `@setFloatMode(.strict);` → ``: No input reaches a different bit: measured on this source, `expf` compiled with the line and without it is 30 instructions long either way in the Debug build the mutant runs in, its `objdump -d` listing differs only in the module prefix printed on its own symbol names, and it holds no fused-multiply-add instruction in either version. A probe that imports both versions side by side compares them value by value and prints `mismatches 0`: over every f32 with a biased exponent of 110 to 136 in both signs, every subnormal and the clamp and overflow edges, 469,762,065 inputs in ReleaseSafe and in ReleaseFast; over the same sweep narrowed to exponents 120 to 130, 201,326,609 inputs in Debug; and over exponents 1 to 109 and 137 to 254 sampled at a stride of 251, 15,173,134 inputs.
