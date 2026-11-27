### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 66 | <= 70 | 66 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.006644518272425 | >= 2 | 2.0072202166064983 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 501 | no_decrease - | 491 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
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
| citations-bad | citations_bad | 9 | track - | 9 | no | pass |
| citations-never-grow | citations_bad | 9 | no_increase - | 9 | yes | pass |
| fuzz-coverage | fuzz_edges | 842 | track - | 844 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 4 | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | 11 | track - | 13 | no | pass |
| mutants-planted | mutants_planted | 66 | track - | 62 | no | pass |
| size | loc | 27735 | track - | 26256 | no | pass |

### Citations that point at no code (advisory)

Each cites a line that is blank or past the end of every file it can name. Open the file, and cite the lines that hold what the sentence says.

```
src/ops/delta_net.zig:43	ggml/src/ggml-cpu/ops.cpp:1479-1488	line 1479 is blank
src/ops/hyper.zig:15	qwen4exp.cpp:284	line 284 is blank
src/ops/ple_rows.zig:39	src/models/qwen4exp.cpp:94	line 94 is blank
src/ops/rope.zig:119	ops.cpp:6063-6080	line 6080 is blank
tests/golden/gdn_step_test.zig:173	ggml/src/ggml-cpu/ops.cpp:1479-1488	line 1479 is blank
tests/golden/gen/dense_attn.c:334	ggml/src/ggml-cpu/ops.cpp:5645-5683	line 5645 is blank
tests/golden/gen/dense_attn.c:549	ggml/src/ggml-cpu/ops.cpp:5645-5657	line 5645 is blank
tests/golden/gen/gdn_step.c:100	src/models/qwen4exp.cpp:912-913	line 912 is blank
tests/golden/ops/README.md:428	ggml/src/ggml-cpu/ops.cpp:5645-5657	line 5645 is blank
```
### Mutation: 62 of 66 mutants killed (lines changed since `28a700969359`)

11 did not compile and count for nothing; 87 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/weights.zig:688` boundary: `if (last > least) least = last;` → `if (last >= least) least = last;`: The guarded statement is the only write to `least`, and when `last == least` it assigns the value `least` already holds, so the two guards leave the same `least` and the function returns the same number.
- `src/model/weights.zig:35` limit: `const name_bytes_max: u64 = 64;` → `const name_bytes_max: u64 = 65;`: `name_of` builds `blk.` plus the block number (a `u32`, so at most 10 digits) plus a leaf literal, and the longest leaf this file names is `per_layer_token_embd.weight` at 27 bytes: at most 42 bytes for a block name and 27 for a model-level one. Both a 64- and a 65-byte buffer hold every name `refuse` copies out, so no input comes near either size and the trace reads back the same bytes.
- `src/model/weights.zig:822` limit: `const fix_eval_branch_quota = 100_000;` → `const fix_eval_branch_quota = 100001;`: A compile-time branch quota only has to exceed the branches the comptime walk over the 63 fixture rows takes; both numbers do, the same code is generated, and no runtime path reads the constant.
- `src/model/weights.zig:894` limit: `const fix_data_bytes: u64 = 16_384;` → `const fix_data_bytes: u64 = 16385;`: `fix_file` advances its cursor one aligned row at a time and asserts only that the running total stays inside the region, which the 63 rows of `fix_rows` do with slack past the last of them: every offset and length a fixture view carries comes from that row walk, so a region one byte longer leaves every view's pointer and length identical and the extra byte is unreachable slack.
