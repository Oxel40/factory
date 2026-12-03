### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0020964360587 | >= 2 | 2.008695652173913 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 711 | no_decrease - | 691 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 14 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 0.010235526084745088 | track - | 0.010235526084745088 | no | pass |
| forward-check-routes | forward_routes_matched | 0 | track - | 0 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 0 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 844 | no | pass |
| mutation-score | mutation_score | 0.993 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 3 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 47 | track - | 21 | no | pass |
| mutants-planted | mutants_planted | 151 | track - | 69 | no | pass |
| size | loc | 36735 | track - | 35617 | no | pass |

**no-surviving-mutants** offenders:
- `src/ops/vec_dot_k_quants.zig:311 limit survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 0.0013507455587387085 rel_l2 0.010235526084745088
layer 1 max_abs 0.24715515226125717 rel_l2 0.44245398798302865
layer 2 max_abs 0.2467614896595478 rel_l2 0.3694771612947334
layer 4 max_abs 0.24594102427363396 rel_l2 0.38899183648394353
layer 5 max_abs 0.31037235260009766 rel_l2 0.20251590523301227
layer 6 max_abs 0.31266355514526367 rel_l2 0.20454924159618923
layer 8 max_abs 0.28136491775512695 rel_l2 0.2868621969450045
layer 9 max_abs 0.28132009506225586 rel_l2 0.2859258630133625
layer 10 max_abs 0.2806670665740967 rel_l2 0.2768381884119749
layer 12 max_abs 0.22938651964068413 rel_l2 0.304393554523756
layer 13 max_abs 0.2293892540037632 rel_l2 0.3028485584456454
layer 14 max_abs 0.22935841605067253 rel_l2 0.2837125936035797
layer 16 max_abs 0.22885344550013542 rel_l2 0.2943894380338331
layer 17 max_abs 0.22862711548805237 rel_l2 0.2926477213498882
layer 18 max_abs 0.22863229736685753 rel_l2 0.29214284245204497
layer 20 max_abs 0.2473132610321045 rel_l2 0.29393895686467086
layer 21 max_abs 0.27858689427375793 rel_l2 0.29422202984854695
layer 22 max_abs 0.3071167767047882 rel_l2 0.2934630330479663
layer 24 max_abs 0.40244269371032715 rel_l2 0.2884059467278098
layer 25 max_abs 0.4068305492401123 rel_l2 0.29058525948722386
layer 26 max_abs 0.6091155409812927 rel_l2 0.2726559528191996
layer 28 max_abs 0.4929565191268921 rel_l2 0.3308820973608335
layer 29 max_abs 0.5738076269626617 rel_l2 0.33841910517111373
layer 30 max_abs 0.571570634841919 rel_l2 0.3215849929984337
layer 32 max_abs 0.6847457885742188 rel_l2 0.39750688604808565
layer 33 max_abs 0.7098541259765625 rel_l2 0.4074479429914737
layer 34 max_abs 0.711150050163269 rel_l2 0.4091699798499955
layer 36 max_abs 1.2877111434936523 rel_l2 0.38745521789187354
layer 37 max_abs 1.4405428171157837 rel_l2 0.3866987999976459
layer 38 max_abs 1.6019870042800903 rel_l2 0.42307200956383034
layer 40 max_abs 1.6240301132202148 rel_l2 0.49303455109266325
layer 41 max_abs 1.580674648284912 rel_l2 0.4880211815961351
layer 42 max_abs 1.5890446901321411 rel_l2 0.49007765116221463
layer 44 max_abs 3.73551607131958 rel_l2 0.4088370555457296
layer 45 max_abs 3.7374768257141113 rel_l2 0.4178145950519366
layer 46 max_abs 3.9277634620666504 rel_l2 0.4443072293711429
routes: 48, matching the capture in order: 0
```
### Mutation: 147 of 151 mutants killed (lines changed since `797251a97c4b`)

47 did not compile and count for nothing; 1205 s. 42 of the lines are in `/// Test helper` functions, which are never mutated (`src/ops/vec_dot_float.zig` 10, `src/ops/vec_dot_k_quants.zig` 14, `src/ops/vec_dot_q8_0.zig` 18): only a hand plant tests them. Only the first 198 of 226 ran.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/ops/vec_dot_k_quants.zig:311` limit: `const f16_zero: u16 = 0x0000; // f16 0.0` → `const f16_zero: u16 = 1; // f16 0.0`

Claimed equivalent (the evaluator judges each reason):

- `src/ops/vec_dot_k_quants.zig:147` arithmetic: `const quant_byte = row[at + q6_ql_at + half * 64 + (quarter % 2) * 32 + position];` → `const quant_byte = row[at - q6_ql_at + half * 64 + (quarter % 2) * 32 + position];`: q6_ql_at is 0: the ql run starts the Q6_K block, so at + q6_ql_at and at - q6_ql_at are the same offset as at, and every input reads the same byte.
- `src/ops/vec_dot_k_quants.zig:147` operand: `const quant_byte = row[at + q6_ql_at + half * 64 + (quarter % 2) * 32 + position];` → `const quant_byte = row[at + half * 64 + (quarter % 2) * 32 + position];`: q6_ql_at is 0, so dropping the operand leaves the same offset; every input reads the same byte.
- `src/ops/vec_dot_k_quants.zig:69` limit: `const q6_scale_max: i32 = 127;` → `const q6_scale_max: i32 = 128;`: The scale is read as @as(i8, @bitCast(byte)), so it is in -128..127 for every input and the guard's upper bound cannot be crossed; 127 and 128 answer the same for all inputs.
